"""A rung's Q-and-V network, its Q* beam search, and how it is trained (browser solving, 2026-12-19).

Why: the value-network search (core/search.py) runs the network once for every child of every beam state. The
Tangram Cube Extreme's rungs choose among 163 and 192 macros, so a 4,096-wide step values up to ~700,000 children.
On a CPU (a browser) that is ~5 minutes per solve, 99% of it in the network. A Q network gives the values of all of
a state's actions in one pass, so a step costs one pass per beam state (DeepCubeA's Q* search,
Agostinelli et al. 2024, "Q* search").

The network (``QVNet``) is the rung's ``ResnetFC`` trunk with 1 + A outputs: column 0 is V(s), the cost to go,
and column 1 + a is Q(s, a), the cost of action a plus the cost to go from where it leads. One file per rung
holds both, so the search can use Q to choose which children to make and, optionally, V to re-rank a wider
shortlist of them (``rerank``), which repairs most of what a Q head gets wrong about siblings
(memory: search-distribution-diagnosis, "rerank 8").

Training happens in two stages, both here (scripts/train_rung_q.py runs them):

1. ``labels="teacher"``: distillation from the rung's trained value network (core/davi.py). Every training state s
   is labelled V(s) = V_T(s) and Q(s, a) = c(a) + V_T(s . a) (0 where s . a is the goal). The states are random
   walks from the goal, and (from ``search_from`` minutes on) the states the student's own Q* search visits from
   the rung's start states, so the network is trained where its search goes (an on-policy replay buffer).
2. ``labels="self"``: fine-tuning by value iteration on the student's own target copy, V(s) = min_a Q(s, a) with
   Q(s, a) = c(a) + V_tgt(s . a), every target capped by the cost of the walk that made the state and by the cost
   a found solution still spent from it (path labels, true upper bounds). ``teacher_weight`` > 0 keeps a share of
   the teacher's labels as an anchor.

Losses: MSE of V, MSE of Q, and MSE of the centred Q (each state's actions against each other), all divided by
the mean action cost.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch

from core.davi import RungValue
from core.lhbl import goal_values
from core.nnet import ResnetFC
from core.quotient import Quotient, TorchQuotient
from core.search_schedule import SearchSchedule, SearchTimeout


# ----------------------------------------------------------------------------------------------------------------------
# network
# ----------------------------------------------------------------------------------------------------------------------
def make_qv_net(q: Quotient, res_dim: int, num_blocks: int, device) -> ResnetFC:
    return ResnetFC(q.n_slots, q.n_classes, res_dim=res_dim, num_blocks=num_blocks, out_dim=1 + q.n_actions,
                    batch_norm=True, scale=float(q.costs.mean())).to(device)


@torch.no_grad()
def qv_eval(net: torch.nn.Module, states: torch.Tensor, chunk: int = 1 << 15, amp: bool = True) -> torch.Tensor:
    """(N, 1 + A) outputs in eval mode, float32."""
    was = net.training
    net.eval()
    out = []
    use_amp = amp and states.is_cuda
    for s in range(0, states.shape[0], chunk):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            out.append(net(states[s:s + chunk]).float())
    net.train(was)
    return torch.cat(out) if out else torch.empty((0, 1), device=states.device)


# ----------------------------------------------------------------------------------------------------------------------
# Q* beam search
# ----------------------------------------------------------------------------------------------------------------------
QFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]   # (N, S) -> (V (N,), Q (N, A))


@torch.no_grad()
def q_beam_search(tq: TorchQuotient, qv_fn: QFn, start: torch.Tensor, width: int = 1024, max_steps: int = 200,
                  weight: float = 0.3, rerank: int = 1, deadline: float | None = None,
                  collect: list | None = None, stats: dict | None = None) -> tuple[list[int], float] | None:
    """Beam search to the rung's goal that makes only the children it keeps.

    Each step runs the network once on the beam: Q(s, a) for every (state, action) pair. A pair's score is
    f = weight * (g + c(a)) + (Q(s, a) - c(a)), the value search's f of the child it makes. The best
    ``width * rerank`` pairs make children; duplicates and states expanded before are dropped; with ``rerank`` > 1
    the children are scored again by V (one more pass, on ``width * rerank`` states) and the best ``width`` kept.
    Network passes per step: width (Q) + width * rerank (V) at most, against width * A for the value search.

    A child that is the goal is recognised when it is made; a solution can be beaten by a cheaper one later, so the
    search continues while some beam state could still beat it (as core/search.py does). ``collect`` receives every
    beam (the states a search visits, for training). ``stats`` receives the number of states valued."""
    dev = tq.device
    start = start.to(dev).reshape(1, -1)
    if bool(tq.is_goal(start)[0]):
        return [], 0.0
    n_act = tq.n_actions
    costs = tq.costs
    beam = start
    g = torch.zeros(1, device=dev)
    visited = tq.hash(beam)
    parents: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    best_cost = float("inf")
    best_path: tuple[int, int, int] | None = None
    valued = 0
    for step in range(max_steps):
        if deadline is not None and time.time() > deadline:
            if best_path is not None:
                break
            raise SearchTimeout
        if collect is not None:
            collect.append(beam)
        b = beam.shape[0]
        _v, qv = qv_fn(beam)                                              # (b, A)
        valued += b
        h = (qv - costs[None, :]).clamp_(min=0)
        kg = g[:, None] + costs[None, :]                                  # (b, A)
        f = weight * kg + h
        f = torch.where(kg < best_cost, f, torch.full_like(f, float("inf")))
        f = f.reshape(-1)
        k = min(f.shape[0], width * max(1, rerank) + width // 4)         # a little extra: some are duplicates
        top = torch.topk(f, k, largest=False)
        sel = top.indices[torch.isfinite(top.values)]
        if sel.shape[0] == 0:
            break
        par = torch.div(sel, n_act, rounding_mode="floor")
        act = sel - par * n_act
        kids = tq.step(beam[par], act)
        kgs = kg.reshape(-1)[sel]
        solved = tq.is_goal(kids)
        if bool(solved.any()):
            cand = torch.where(solved, kgs, torch.full_like(kgs, float("inf")))
            i = int(torch.argmin(cand))
            if float(kgs[i]) < best_cost:
                best_cost = float(kgs[i])
                best_path = (step, int(par[i]), int(act[i]))
        keep = ~solved
        kids, kgs, par, act, fsel = kids[keep], kgs[keep], par[keep], act[keep], f[sel][keep]
        if kids.shape[0] == 0:
            break
        hs_all = tq.hash(kids)
        order = torch.argsort(kgs, stable=True)
        order = order[torch.argsort(hs_all[order], stable=True)]
        hs = hs_all[order]
        first = torch.ones(hs.shape[0], dtype=torch.bool, device=dev)
        first[1:] = hs[1:] != hs[:-1]
        order, hs = order[first], hs[first]
        pos = torch.searchsorted(visited, hs).clamp_(max=visited.shape[0] - 1)
        order = order[visited[pos] != hs]
        if order.shape[0] == 0:
            break
        kids, kgs, par, act, fsel = kids[order], kgs[order], par[order], act[order], fsel[order]
        if rerank > 1 and kids.shape[0] > width:
            v, _q = qv_fn(kids)
            valued += kids.shape[0]
            score = weight * kgs + v
        else:
            score = fsel
        if score.shape[0] > width:
            t = torch.topk(score, width, largest=False).indices
            kids, kgs, par, act = kids[t], kgs[t], par[t], act[t]
        beam, g = kids, kgs
        parents.append(par.cpu()); actions.append(act.cpu())
        visited = torch.sort(torch.cat([visited, tq.hash(beam)]))[0]
        if best_path is not None and float(g.min()) + float(costs.min()) >= best_cost:
            break
    if stats is not None:
        stats["valued"] = stats.get("valued", 0) + valued
    if best_path is None:
        return None
    step, idx, action = best_path
    out = [action]
    for t in range(step - 1, -1, -1):
        out.append(int(actions[t][idx]))
        idx = int(parents[t][idx])
    out.reverse()
    return out, best_cost


# ----------------------------------------------------------------------------------------------------------------------
# the rung heuristic: drop-in for RungValue in core/ladder.py (same solve signature)
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class QRungConfig:
    res_dim: int = 512
    num_blocks: int = 4
    batch_size: int = 8192
    lr: float = 1e-3
    lr_min: float = 0.05            # cosine decay to lr * lr_min over the run's minutes
    walk_max: int = 40
    states_per_round: int = 400_000
    itrs_per_round: int = 200
    search_from: float = 5.0        # minutes of training before the student's searches feed the buffer
    search_starts: int = 24         # searches per round
    search_width: int = 1024
    search_rerank: int = 4
    search_seconds: float = 6.0
    search_share: float = 0.5       # share of each batch from the search buffer, once it is full enough
    buffer_size: int = 1_000_000
    walk_pool: int = 0              # > 0: labelled walk states are kept (FIFO, this many) and batches drawn from all
    labels: str = "teacher"         # "teacher" (distil) or "self" (value iteration on the student's target copy)
    teacher_weight: float = 0.0     # with labels="self": share of each batch labelled by the teacher instead
    sync_every: int = 1             # labels="self": rounds between target-copy updates
    centred_weight: float = 1.0
    v_weight: float = 1.0
    seed: int = 0


class QRung:
    """One rung's Q-and-V network with Q* search. ``solve`` matches ``RungValue.solve``, so a ladder rung can use it."""

    def __init__(self, quotient: Quotient, cfg: QRungConfig | None = None, device: str | None = None) -> None:
        self.q = quotient
        self.cfg = cfg or QRungConfig()
        self.tq = TorchQuotient(quotient, device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.device = self.tq.device
        torch.manual_seed(self.cfg.seed)
        self.net = make_qv_net(quotient, self.cfg.res_dim, self.cfg.num_blocks, self.device)
        self.scale = float(quotient.costs.mean())
        self.history: list[dict] = []
        self.trained_seconds = 0.0
        self.steps = 0
        self.width = 1024
        self.rerank = 4
        # second opinion: when a solution costs more than ``recheck`` times V(start), search once more with a 4x
        # longer shortlist (rerank) and keep the cheaper (None: off). ``recheck_log`` keeps (V, cost, cost after).
        self.recheck: float | None = None
        self.recheck_log: list[tuple[float, float, float]] = []
        self.amp = True
        self.goal_value = None

    # -- values --------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def qv(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(V (N,), Q (N, A)) of states; V is 0 at the goal and Q never below the action's cost."""
        out = qv_eval(self.net, states, amp=self.amp)
        v = out[:, 0].clamp(min=0)
        v = torch.where(self.tq.is_goal(states), torch.zeros_like(v), v)
        qv = torch.maximum(out[:, 1:], self.tq.costs[None, :])
        return v, qv

    def value(self, states: torch.Tensor) -> torch.Tensor:
        return self.qv(states)[0]

    # -- solving ----------------------------------------------------------------------------------------------------
    def solve(self, vec, width: int | None = None, weight: float = 0.3, max_steps: int | None = None,
              deadline: float | None = None, schedule: SearchSchedule | None = None) -> list[int] | None:
        """Q* searches of ``schedule`` in turn (each width capped at 4x ``self.width``); by default ``self.width``,
        then 4x it. The ladder passes its value-search schedule (4,096 first); a Q* search does not need that much,
        so the widths here are this rung's own."""
        start = torch.as_tensor(vec, dtype=torch.uint8, device=self.device)
        widths = [self.width, 4 * self.width] if width is None else [width, 4 * width]
        attempts = [(w, weight) for w in widths]
        steps = max(200, 6 * self.cfg.walk_max) if max_steps is None else max_steps
        for w, wt in attempts:
            found = q_beam_search(self.tq, self.qv, start, width=w, max_steps=steps, weight=wt, rerank=self.rerank,
                                  deadline=deadline)
            if found is not None:
                if self.recheck is not None:
                    v0 = float(self.qv(start.reshape(1, -1))[0][0])
                    first = float(found[1])
                    if first > self.recheck * v0:
                        try:
                            again = q_beam_search(self.tq, self.qv, start, width=w, max_steps=steps, weight=wt,
                                                  rerank=4 * self.rerank, deadline=deadline)
                        except SearchTimeout:
                            again = None
                        if again is not None and again[1] < found[1]:
                            found = again
                    self.recheck_log.append((v0, first, float(found[1])))
                return found[0]
        return None

    # -- persistence ----------------------------------------------------------------------------------------------------
    def save(self, path: str | Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save({"kind": "qrung/1", "net": self.net.state_dict(), "net_config": self.net.config,
                    "cfg": asdict(self.cfg), "history": self.history, "trained_seconds": self.trained_seconds,
                    "steps": self.steps, "n_actions": self.q.n_actions, "n_slots": self.q.n_slots,
                    "width": self.width, "rerank": self.rerank, **(extra or {})}, tmp)
        tmp.replace(path)

    @staticmethod
    def from_checkpoint(quotient: Quotient, path: str | Path, device: str | None = None) -> "QRung":
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        assert data["n_actions"] == quotient.n_actions and data["n_slots"] == quotient.n_slots, "checkpoint is for another rung"
        r = QRung(quotient, QRungConfig(**data["cfg"]), device)
        r.net.load_state_dict(data["net"])
        r.history = data.get("history", [])
        r.trained_seconds = float(data.get("trained_seconds", 0.0))
        r.steps = int(data.get("steps", 0))
        r.width = int(data.get("width", 1024))
        r.rerank = int(data.get("rerank", 4))
        return r


# ----------------------------------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------------------------------
class Buffer:
    """FIFO of (state, V label, Q labels): a ring buffer allocated once (no copies as it fills), Q labels in float16
    (a rung with 473 actions and 1.2M states would otherwise hold 2.3 GB of labels, and growing it by concatenation
    needed twice that: the 2026-12-19 out-of-memory crash). ``states``, ``v``, ``qv`` are the filled part, in no
    particular order."""

    def __init__(self, size: int) -> None:
        self.size = size
        self._s = self._v = self._q = None
        self.n = self.ptr = 0

    def add(self, s: torch.Tensor, v: torch.Tensor, qv: torch.Tensor) -> None:
        if self._s is None:
            dev = s.device
            self._s = torch.empty((self.size, s.shape[1]), dtype=s.dtype, device=dev)
            self._v = torch.empty(self.size, dtype=torch.float32, device=dev)
            self._q = torch.empty((self.size, qv.shape[1]), dtype=torch.float16, device=dev)
        m = s.shape[0]
        if m > self.size:
            s, v, qv, m = s[-self.size:], v[-self.size:], qv[-self.size:], self.size
        idx = (self.ptr + torch.arange(m, device=s.device)) % self.size
        self._s[idx] = s
        self._v[idx] = v.float()
        self._q[idx] = qv.half()
        self.ptr = (self.ptr + m) % self.size
        self.n = min(self.size, self.n + m)

    @property
    def states(self) -> torch.Tensor | None:
        return None if self._s is None else self._s[:self.n]

    @property
    def v(self) -> torch.Tensor | None:
        return None if self._v is None else self._v[:self.n]

    @property
    def qv(self) -> torch.Tensor | None:
        return None if self._q is None else self._q[:self.n]

    def __len__(self) -> int:
        return self.n


class QTrainer:
    """Trains a ``QRung`` against a teacher ``RungValue`` (or its own target copy, labels="self").

    ``starts`` are rung states as the ladder solver meets them (scrambles with the earlier rungs solved): the
    student's searches start from them and from deep walks, half each."""

    def __init__(self, student: QRung, teacher: RungValue | None, starts: torch.Tensor | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        self.s = student
        self.t = teacher
        self.tq = student.tq
        self.cfg = student.cfg
        self.starts = None if starts is None else starts.to(self.tq.device)
        self.log = log or (lambda m: print(m, flush=True))
        self.opt = torch.optim.Adam(student.net.parameters(), lr=self.cfg.lr, fused=self.tq.device.type == "cuda")
        self.buffer = Buffer(self.cfg.buffer_size)
        self.pool = Buffer(max(self.cfg.walk_pool, 1))
        self.target_net = copy.deepcopy(student.net).eval()
        self.rounds = 0
        if teacher is not None:
            from core.nnet import fuse
            self.t_fused = fuse(teacher.net) or teacher.net
        # path labels: cheapest known upper bound per state hash (labels="self")
        self.path_hash: torch.Tensor | None = None
        self.path_ub: torch.Tensor | None = None

    # -- helpers ---------------------------------------------------------------------------------------------------
    def walk_states(self, n: int, walk_min: int = 0, walk_max: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Random walks from the goal with the rung's actions (never undoing the previous one), and each walk's cost."""
        tq = self.tq
        wm = self.cfg.walk_max if walk_max is None else walk_max
        dev = tq.device
        states = tq.goal_batch(n)
        cost = torch.zeros(n, device=dev)
        length = torch.randint(min(walk_min, wm), wm + 1, (n,), device=dev)
        last = torch.full((n,), -1, dtype=torch.long, device=dev)
        for t in range(wm):
            a = torch.randint(0, tq.n_actions, (n,), device=dev)
            undo = (last >= 0) & (a == tq.inverse[last.clamp(min=0)])
            a = torch.where(undo, (a + 1) % tq.n_actions, a)
            active = t < length
            states = torch.where(active[:, None], tq.step(states, a), states)
            cost += torch.where(active, tq.costs[a], torch.zeros_like(cost))
            last = torch.where(active, a, last)
        return states, cost

    @torch.no_grad()
    def _child_values(self, states: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor], chunk: int = 4096) -> torch.Tensor:
        """(N, A) cost-to-go of every child by ``fn``; 0 at the goal."""
        tq = self.tq
        out = torch.empty((states.shape[0], tq.n_actions), device=tq.device)
        for s in range(0, states.shape[0], chunk):
            part = states[s:s + chunk]
            n = part.shape[0]
            flat = tq.step_all(part).reshape(n * tq.n_actions, -1)
            v = fn(flat).reshape(n, tq.n_actions).float().clamp_(min=0)
            v = torch.where(tq.is_goal(flat).reshape(n, tq.n_actions), torch.zeros_like(v), v)
            out[s:s + n] = v
        return out

    @torch.no_grad()
    def _teacher_v(self, x: torch.Tensor, chunk: int = 1 << 17) -> torch.Tensor:
        out = []
        for s in range(0, x.shape[0], chunk):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                out.append(self.t_fused(x[s:s + chunk]).float().reshape(-1))
        return torch.cat(out)

    @torch.no_grad()
    def _target_v(self, x: torch.Tensor) -> torch.Tensor:
        return qv_eval(self.target_net, x)[:, 0]

    @torch.no_grad()
    def label_teacher(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """V = V_T(s) (0 at the goal), Q = c + V_T(child)."""
        tq = self.tq
        qv = tq.costs[None, :] + self._child_values(states, self._teacher_v)
        v = self._teacher_v(states).clamp(min=0)
        v = torch.where(tq.is_goal(states), torch.zeros_like(v), v)
        return v, qv

    @torch.no_grad()
    def label_self(self, states: torch.Tensor, ub: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Q = c + V_tgt(child) (capped by path labels of the children), V = min_a Q (capped by ``ub``)."""
        tq = self.tq
        cv = self._child_values(states, self._target_v)
        if self.path_hash is not None:
            n = states.shape[0]
            flat_h = torch.empty((n, tq.n_actions), dtype=torch.int64, device=tq.device)
            for s in range(0, n, 4096):
                part = states[s:s + 4096]
                flat_h[s:s + part.shape[0]] = tq.hash(tq.step_all(part).reshape(-1, tq.n_slots)).reshape(-1, tq.n_actions)
            cv = torch.minimum(cv, self._path_lookup(flat_h.reshape(-1)).reshape(n, tq.n_actions))
        qv = tq.costs[None, :] + cv
        v = qv.min(dim=1).values
        if ub is not None:
            v = torch.minimum(v, ub)
        if self.path_hash is not None:
            v = torch.minimum(v, self._path_lookup(tq.hash(states)))
        v = torch.where(tq.is_goal(states), torch.zeros_like(v), v)
        return v, qv

    def _path_lookup(self, h: torch.Tensor) -> torch.Tensor:
        pos = torch.searchsorted(self.path_hash, h).clamp_(max=self.path_hash.shape[0] - 1)
        hit = self.path_hash[pos] == h
        return torch.where(hit, self.path_ub[pos], torch.full(h.shape, float("inf"), device=h.device))

    def _add_paths(self, paths: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        if not paths:
            return
        h = torch.cat([self.tq.hash(p) for p, _ in paths])
        ub = torch.cat([u for _, u in paths])
        if self.path_hash is not None:
            h, ub = torch.cat([self.path_hash, h]), torch.cat([self.path_ub, ub])
        order = torch.argsort(ub, stable=True)
        order = order[torch.argsort(h[order], stable=True)]
        hs = h[order]
        first = torch.ones(hs.shape[0], dtype=torch.bool, device=hs.device)
        first[1:] = hs[1:] != hs[:-1]
        self.path_hash, self.path_ub = hs[first], ub[order][first]
        if self.path_hash.shape[0] > 2_000_000:          # keep the most useful: the deepest labels are rarest
            keep = torch.topk(self.path_ub, 2_000_000).indices.sort().values
            self.path_hash, self.path_ub = self.path_hash[keep], self.path_ub[keep]

    def label(self, states: torch.Tensor, ub: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.labels == "teacher":
            return self.label_teacher(states)
        return self.label_self(states, ub)

    # -- the student's own searches -----------------------------------------------------------------------------
    @torch.no_grad()
    def search_round(self) -> dict:
        cfg = self.cfg
        n = cfg.search_starts
        half = n // 2 if self.starts is not None else 0
        starts = []
        if half:
            starts.append(self.starts[torch.randint(0, self.starts.shape[0], (half,), device=self.tq.device)])
        ws, _ = self.walk_states(n - half, walk_min=cfg.walk_max // 2, walk_max=cfg.walk_max)
        starts.append(ws)
        starts = torch.cat(starts)
        visited, solved, costs, paths = [], 0, [], []
        for i in range(starts.shape[0]):
            col: list = []
            try:
                found = q_beam_search(self.tq, self.s.qv, starts[i], width=cfg.search_width, rerank=cfg.search_rerank,
                                      max_steps=max(200, 6 * cfg.walk_max), deadline=time.time() + cfg.search_seconds,
                                      collect=col)
            except SearchTimeout:
                found = None
            if col:
                visited.append(torch.cat(col))
            if found is not None:
                solved += 1
                costs.append(found[1])
                acts = torch.as_tensor(found[0], dtype=torch.long, device=self.tq.device)
                path = [starts[i:i + 1]]
                for t in range(acts.shape[0]):
                    path.append(self.tq.step(path[-1], acts[t:t + 1]))
                c = self.tq.costs[acts]
                paths.append((torch.cat(path[:-1]), torch.flip(torch.cumsum(torch.flip(c, [0]), 0), [0])))
        self._add_paths(paths)
        if visited:
            x = torch.cat(visited)
            x = x[torch.randperm(x.shape[0], device=x.device)[:max(1, cfg.states_per_round // 2)]]
            v, qv = self.label(x)
            self.buffer.add(x, v, qv)
        return {"search_solved": solved / max(1, n), "search_cost": sum(costs) / len(costs) if costs else float("nan"),
                "buffer": len(self.buffer)}

    # -- one round ------------------------------------------------------------------------------------------------
    def train(self, minutes: float, checkpoint: str | Path, pause_file: str | Path | None = None,
              round_minutes: float = 2.0, eval_fn: Callable[[QRung], dict] | None = None,
              eval_every: int = 10) -> None:
        cfg, s, tq = self.cfg, self.s, self.tq
        t_start = time.time()
        base = s.trained_seconds
        total = 60.0 * minutes
        last_save = time.time()
        while True:
            now = time.time()
            s.trained_seconds = base + (now - t_start)
            if s.trained_seconds - base >= total:
                break
            if pause_file is not None and Path(pause_file).exists():
                self.log("  pause file found: saving and stopping")
                break
            t0 = time.time()
            frac = min(1.0, (s.trained_seconds - base) / total)
            lr = cfg.lr * (cfg.lr_min + (1 - cfg.lr_min) * 0.5 * (1 + math.cos(math.pi * frac)))
            for gp in self.opt.param_groups:
                gp["lr"] = lr
            # data: walk states, labelled now
            n_walk = cfg.states_per_round
            ws, wc = self.walk_states(n_walk)
            if cfg.labels == "self" and cfg.teacher_weight > 0:
                k = int(n_walk * cfg.teacher_weight)
                v1, q1 = self.label_teacher(ws[:k])
                v2, q2 = self.label_self(ws[k:], wc[k:])
                wv, wq = torch.cat([v1, v2]), torch.cat([q1, q2])
            else:
                wv, wq = self.label(ws, wc if cfg.labels == "self" else None)
            stats = {}
            if (s.trained_seconds - base) / 60.0 >= cfg.search_from and cfg.search_starts > 0:
                stats = self.search_round()
            t_data = time.time() - t0
            if cfg.walk_pool > 0:                    # labelled walk states are reused across rounds
                if cfg.labels == "self":          # own targets go stale as the network moves: relabel the pool
                    self.pool = Buffer(cfg.walk_pool)
                self.pool.add(ws, wv, wq)
                ws, wv, wq = self.pool.states, self.pool.v, self.pool.qv
            # train
            s.net.train()
            use_amp = tq.device.type == "cuda"
            n_buf = int(round(cfg.batch_size * cfg.search_share)) if len(self.buffer) >= cfg.batch_size else 0
            loss_sum = torch.zeros(3, device=tq.device)
            for _ in range(cfg.itrs_per_round):
                i = torch.randint(0, ws.shape[0], (cfg.batch_size - n_buf,), device=tq.device)
                xb, vb, qb = ws[i], wv[i].float(), wq[i].float()
                if n_buf:
                    j = torch.randint(0, len(self.buffer), (n_buf,), device=tq.device)
                    xb = torch.cat([xb, self.buffer.states[j]])
                    vb = torch.cat([vb, self.buffer.v[j].float()])
                    qb = torch.cat([qb, self.buffer.qv[j].float()])
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = s.net(xb)
                out = out.float() / s.scale
                pv, pq = out[:, 0], out[:, 1:]
                tv, tqv = vb / s.scale, qb / s.scale
                lv = torch.nn.functional.mse_loss(pv, tv)
                lq = torch.nn.functional.mse_loss(pq, tqv)
                lc = torch.nn.functional.mse_loss(pq - pq.mean(1, keepdim=True), tqv - tqv.mean(1, keepdim=True))
                loss = cfg.v_weight * lv + lq + cfg.centred_weight * lc
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                loss_sum += torch.stack([lv.detach(), lq.detach(), lc.detach()])
                s.steps += 1
            self.rounds += 1
            if cfg.labels == "self" and self.rounds % cfg.sync_every == 0:
                self.target_net.load_state_dict(s.net.state_dict())
            ls = (loss_sum / cfg.itrs_per_round).tolist()
            s.trained_seconds = base + (time.time() - t_start)
            row = {"round": self.rounds, "minutes": round(s.trained_seconds / 60, 2), "lr": lr, "loss_v": ls[0],
                   "loss_q": ls[1], "loss_c": ls[2], "target_mean": float(wv.mean()), "data_s": round(t_data, 1),
                   "round_s": round(time.time() - t0, 1), "labels": cfg.labels, **stats}
            if eval_fn is not None and self.rounds % eval_every == 0:
                row.update(eval_fn(s))
            s.history.append(row)
            extra = "".join(f"  {k} {v:.3g}" if isinstance(v, float) else f"  {k} {v}" for k, v in row.items()
                            if k not in ("round", "minutes", "lr", "loss_v", "loss_q", "loss_c", "labels"))
            self.log(f"  round {self.rounds:4d}  {row['minutes']:6.1f} min  lr {lr:.2e}  loss V {ls[0]:.4f} Q {ls[1]:.4f}"
                     f" centred {ls[2]:.4f}{extra}")
            if time.time() - last_save > 60.0 * round_minutes:
                s.save(checkpoint)
                last_save = time.time()
        s.save(checkpoint)
