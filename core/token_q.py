"""Q-learning for the token network on one puzzle, and the solver the acceptance test uses.

docs/universal_network.md, section 3.5. The network is ``core.token_net.TokenNet``: V(s) = H(s) + r(s), and
Q(s,a) = c(a) + H(child) + r(s) + A(s,a). Training states come from ``core.whole.PhaseSampler`` on paired
states (``core.tokens.TorchPair``).

**Targets.** Every update does the following:
- The online network scores every action of each training state's phase, in one pass.
- The update takes the ``top`` actions it ranks best and ``explore`` random ones.
- Each chosen child gets y(s,a) = c(a) + V_target(child): the target network's value of that one child, 0 at the
  goal. It is not a minimum over the child's own Q outputs: a minimum over hundreds of noisy outputs is biased
  low, and that bias sank the single Maltese network (docs/one_network.md).
- r(s) learns the least y among the online network's ``top`` choices, minus H(s) (``v_target = "min_top"``).
  This is a minimum over a few values, not hundreds. The pure double estimator (``"greedy"``: y at the online
  network's greedy action alone) is the other choice.
- Every rule is biased high while the online ranking is poor: its top choices miss the best action, so their
  least target is too high. On the toy (scripts/toy_target_bias.py, 4 minutes each), greedy and the top-4 minimum
  both ran about +2. The top-8 minimum ran +1.4. Gate B uses ``top=8, all_below=8``.
- Q(s,a) learns y(s,a) for the chosen actions.

**Target network.** It starts at zero, so V_target = H and the first targets are the shaped potential. It is
refreshed as in core/whole.py: when the fit loss (Q and r, without the ranking term) falls below ``loss_thresh``,
or after ``force_sync`` updates.

Training the sampled actions gives one target pass per chosen child, independent of the phase's number of
actions. DAVI needs one value pass per action.

**Ranking and learning rate (both off by default).**
- ``rank_weight`` adds ``rank_loss`` over each state's chosen actions. The regression losses weigh every action
  alike, but a search only needs the best few in the right order.
- ``TokenQ.lr_at`` sets the learning rate before every step, e.g. a cosine decay over a whole run
  (``cosine_factor``).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from core.fingerprint import digest
from core.ladder import Ladder, RungFailure
from core.search_schedule import SearchSchedule, SearchTimeout
from core.token_net import TokenNet, TokenNetConfig, TokenValue
from core.tokens import SPEC_VERSION, TorchPair
from core.whole import PhaseSampler, TorchBaseline, WholeConfig, phased_beam_search


@dataclass
class TokenQConfig:
    states_per_update: int = 32768
    top: int = 4                     # actions per state chosen as the online network's best ...
    explore: int = 4                 # ... and chosen at random among the phase's actions
    v_target: str = "min_top"        # r's target: the least target among the ``top`` chosen ("min_top"), or the
                                     # target of the online network's greedy action alone ("greedy")
    all_below: int = 0               # a phase with at most this many actions has every action chosen, so r's target is
                                     # the full one-step backup (DAVI's) there; 0 = never
    itrs_per_update: int = 64
    batch: int = 512
    batch_children: int = 1 << 17    # cap on batch x phase actions per training step
    lr: float = 3e-4
    loss_thresh: float = 0.05        # target refresh when the update's last loss is below this ...
    force_sync: int = 4              # ... or after this many updates without one
    grad_clip: float = 1.0
    rank_weight: float = 0.0         # weight of rank_loss over each state's chosen actions; 0 = off
    rank_tau: float = 0.15           # its temperature, in units of the mean action cost of the phase
    horizon: int = 1                 # 2: limited-horizon targets, a two-step lookahead (``TokenQ.lookahead``)
    h_top: int = 8                   # with horizon 2: children per state, the online network's best, that get the
                                     # valued second step ...
    h_inner: int = 4                 # ... over this many of their own actions, the online network's best for them
    seed: int = 0


def rank_loss(q: torch.Tensor, q_target: torch.Tensor, tau: float) -> torch.Tensor:
    """Listwise ranking loss over each row's actions (ListNet, as a KL divergence).

    It compares the teacher's softmax over -Q / tau with the student's, for (n, m) action values per row. The
    actions within a few tau of the best carry almost all the weight, so errors on actions a search would not take
    hardly count. The loss is 0 when the two rank the same with the same gaps, and it ignores a constant shift of a
    row.
    """
    target = torch.softmax(-q_target.float() / tau, dim=1)
    return F.kl_div(torch.log_softmax(-q.float() / tau, dim=1), target, reduction="batchmean")


def cosine_factor(frac: float, floor: float = 0.05) -> float:
    """Learning-rate factor: 1 at ``frac`` 0, falling along a half cosine to ``floor`` at ``frac`` 1 and after."""
    frac = min(max(frac, 0.0), 1.0)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * frac))


class TokenQ:
    """The online and target token networks of one puzzle, and their training."""

    def __init__(self, tp: TorchPair, net: TokenNet, baseline: TorchBaseline, sampler: PhaseSampler,
                 cfg: TokenQConfig | None = None, log: Callable[[str], None] | None = None,
                 target_net: TokenNet | None = None, opt: torch.optim.Optimizer | None = None) -> None:
        """``target_net`` and ``opt`` are shared when one network learns several puzzles (core/token_multi.py)."""
        self.tp, self.net, self.baseline, self.sampler = tp, net, baseline, sampler
        self.cfg = cfg or TokenQConfig()
        self.log = log or (lambda msg: print(msg, flush=True))
        self.online = TokenValue(net, tp, baseline)
        self.target_net = target_net if target_net is not None else copy.deepcopy(net).eval()
        self.target = TokenValue(self.target_net, tp, baseline)
        self.target_is_zero = True
        self.opt = opt if opt is not None else torch.optim.AdamW(net.parameters(), lr=self.cfg.lr, weight_decay=0.01)
        self.update = 0
        self.itr = 0
        self.since_sync = 0
        self.target_updates = 0
        self.history: list[dict] = []
        self.lr_at: Callable[[], float] | None = None    # learning rate before each step; None keeps cfg.lr

    def start_target_from_online(self) -> None:
        """Use the online network (e.g. a distilled or pretrained one) as the first target network."""
        self.target_net.load_state_dict(self.net.state_dict())
        self.target_is_zero = False

    # -- targets ---------------------------------------------------------------------------------------------
    @torch.no_grad()
    def child_values(self, states: torch.Tensor) -> torch.Tensor:
        """V_target of states: H alone while the target network is still zero."""
        if self.target_is_zero:
            v = self.online.potential(states).clamp(min=0)
            return torch.where(self.tp.tq.is_goal(states), torch.zeros_like(v), v)
        return self.target.value(states)

    @torch.no_grad()
    def targets(self, states: torch.Tensor, child_value: Callable[[torch.Tensor], torch.Tensor] | None = None,
                chunk: int = 2048) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Per phase k: (parents, chosen action positions (n, m), their targets y (n, m), and r's target before
        subtracting H (n,), see ``TokenQConfig.v_target``). Goal states are left out."""
        tp, cfg = self.tp, self.cfg
        value = child_value or self.child_values
        ph = tp.phase(states)
        out = {}
        for k in range(tp.K):
            rows = torch.nonzero(ph == k).reshape(-1)
            if rows.numel() == 0:
                continue
            n_act = tp.ids[k].shape[0]
            every = n_act <= cfg.all_below
            top = n_act if every else min(cfg.top, n_act)
            parts = []
            for s in range(0, rows.numel(), chunk):
                par = states[rows[s:s + chunk]]
                n = par.shape[0]
                q, _ = self.online.q_values(par, k)
                best = torch.topk(q, top, dim=1, largest=False).indices                   # (n, top); column 0 is greedy
                if every:
                    pos = best                                                             # every action, best first
                else:
                    rand = torch.randint(0, n_act, (n, cfg.explore), device=tp.device)
                    pos = torch.cat([best, rand], 1)                                       # (n, m)
                m = pos.shape[1]
                acts = tp.ids[k][pos]                                                       # global action ids
                kids = tp.tq.step(par.repeat_interleave(m, 0), acts.reshape(-1))
                y = tp.costs[k][pos] + value(kids).reshape(n, m)
                if cfg.horizon >= 2:
                    inner = self.lookahead(kids.reshape(n, m, -1), min(cfg.h_top, top), value)
                    y = torch.minimum(y, tp.costs[k][pos] + inner)
                y_v = y[:, :top].min(1).values if cfg.v_target == "min_top" else y[:, 0]
                parts.append((par, pos, y, y_v))
            out[k] = tuple(torch.cat([p[i] for p in parts]) for i in range(4))
        return out

    @torch.no_grad()
    def lookahead(self, kids: torch.Tensor, h_top: int, value: Callable[[torch.Tensor], torch.Tensor],
                  goal_chunk: int = 1 << 20, q_chunk: int = 1024) -> torch.Tensor:
        """The second step of a limited-horizon target, for children (n, m, W) of n parents, best first.

        Returns (n, m): the least cost-to-go of each child found one step further, or inf.
        - Every child: c(b) of each of its own actions b (its phase's, as the mask allows) that reaches the goal.
          Only stepping, no network, so the states two moves from the goal get exact targets.
        - The first ``h_top`` children of each parent: also c(b) + V_target(grandchild) over the ``h_inner`` actions
          the online network ranks best for that child. The online network picks and the target network values,
          as a double estimator, so the least of the few values is not a least over the target's own noise.
        A goal child gets inf: its target c(a) is already exact."""
        tp, cfg = self.tp, self.cfg
        n, m, W = kids.shape
        flat = kids.reshape(n * m, W)
        best = torch.full((n * m,), float("inf"), device=tp.device)
        ph = tp.phase(flat)
        valued = torch.zeros(n, m, dtype=torch.bool, device=tp.device)
        valued[:, :h_top] = True
        valued = valued.reshape(-1)
        for k2 in torch.unique(ph).tolist():
            if k2 >= tp.K:
                continue                                          # the goal: nothing to add
            rows = torch.nonzero(ph == k2).reshape(-1)
            a2 = tp.ids[k2].shape[0]
            c2 = tp.costs[k2].float()
            step = max(1, goal_chunk // a2)
            for s in range(0, rows.numel(), step):
                r = rows[s:s + step]
                g2 = tp.step_all_phase(flat[r], k2)
                hit = tp.tq.is_goal(g2.reshape(-1, W)).reshape(r.numel(), a2)
                inf = torch.full(hit.shape, float("inf"), device=tp.device)
                best[r] = torch.minimum(best[r], torch.where(hit, c2[None, :].expand_as(inf), inf).min(1).values)
            vrows = rows[valued[rows]]
            L = min(cfg.h_inner, a2)
            for s in range(0, vrows.numel(), q_chunk):
                r = vrows[s:s + q_chunk]
                q2, _ = self.online.q_values(flat[r], k2)
                pick = torch.topk(q2, L, dim=1, largest=False).indices                    # (c, L)
                gc = tp.tq.step(flat[r].repeat_interleave(L, 0), tp.ids[k2][pick].reshape(-1))
                v2 = (c2[pick] + value(gc).reshape(r.numel(), L)).min(1).values
                best[r] = torch.minimum(best[r], v2)
        return best.reshape(n, m)

    # -- training --------------------------------------------------------------------------------------------
    def train(self, max_updates: int, time_limit: float | None = None, checkpoint: str | Path | None = None,
              log_every: int = 1) -> None:
        cfg, tp = self.cfg, self.tp
        t_start = time.time()
        stop_at = self.update + max_updates
        while self.update < stop_at:
            t0 = time.time()
            data = self.targets(self.sampler.sample(cfg.states_per_update))
            t_data = time.time() - t0
            phases = sorted(data)
            w = np.array([data[k][0].shape[0] for k in phases], dtype=float)
            self.net.train()
            loss_sum, last, fit = 0.0, 0.0, 0.0
            for _ in range(cfg.itrs_per_update):
                k = phases[int(np.random.choice(len(phases), p=w / w.sum()))]
                par, pos, y, y_v = data[k]
                b = max(16, min(cfg.batch, cfg.batch_children // tp.ids[k].shape[0]))
                idx = torch.randint(0, par.shape[0], (b,), device=tp.device)
                q, r = self.online.q_values(par[idx], k, grad=True)
                h = self.online.potential(par[idx])
                sc = tp.scale
                q_c = q.gather(1, pos[idx])
                l_q = F.smooth_l1_loss(q_c / sc, y[idx] / sc)
                l_r = F.smooth_l1_loss(r / sc, (y_v[idx] - h) / sc)
                loss = l_q + l_r
                if cfg.rank_weight > 0:
                    tau = cfg.rank_tau * float(tp.costs[k].float().mean())
                    loss = loss + cfg.rank_weight * rank_loss(q_c, y[idx], tau)
                if self.lr_at is not None:
                    lr = self.lr_at()
                    for g in self.opt.param_groups:
                        g["lr"] = lr
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip)
                self.opt.step()
                last = float(loss.detach())
                fit = float((l_q + l_r).detach())            # the refresh test: the fit, without the ranking term
                loss_sum += last
                self.itr += 1
            self.update += 1
            self.since_sync += 1
            synced = False
            if fit < cfg.loss_thresh or self.since_sync >= cfg.force_sync:
                self.target_net.load_state_dict(self.net.state_dict())
                self.target_is_zero = False
                self.target_updates += 1
                self.since_sync = 0
                synced = True
            y_all = torch.cat([d[3] for d in data.values()])
            row = dict(update=self.update, itr=self.itr, loss=loss_sum / cfg.itrs_per_update, fit_loss=fit,
                       target_mean=float(y_all.mean()), target_max=float(y_all.max()), synced=synced,
                       target_updates=self.target_updates, seconds=time.time() - t0, data_seconds=t_data)
            self.history.append(row)
            if self.update % log_every == 0:
                self.log(f"    update {self.update:5d}  loss {row['loss']:.4f}  target mean {row['target_mean']:7.2f} "
                         f"max {row['target_max']:7.1f}  sync {self.target_updates:4d}{'*' if synced else ' '}  "
                         f"data {t_data:5.1f}s  total {row['seconds']:5.1f}s")
            if checkpoint is not None and self.update % 5 == 0:
                self.save(checkpoint)
            if time_limit is not None and time.time() - t_start > time_limit:
                break
        if checkpoint is not None:
            self.save(checkpoint)

    # -- persistence -------------------------------------------------------------------------------------------
    def fingerprint(self) -> str:
        return digest("token-q", SPEC_VERSION, self.tp.wp.fingerprint(), self.tp.spec.name)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"net": self.net.state_dict(), "target": self.target_net.state_dict(),
                    "opt": self.opt.state_dict(), "net_config": asdict(self.net.cfg), "cfg": asdict(self.cfg),
                    "update": self.update, "itr": self.itr, "since_sync": self.since_sync,
                    "target_updates": self.target_updates, "target_is_zero": self.target_is_zero,
                    "history": self.history, "fingerprint": self.fingerprint()}, tmp)
        tmp.replace(path)

    def load(self, path: str | Path) -> "TokenQ":
        data = torch.load(Path(path), map_location=self.tp.device, weights_only=False)
        if data.get("fingerprint") != self.fingerprint():
            raise ValueError(f"{path} was trained for another puzzle, ladder or token spec")
        self.net.load_state_dict(data["net"])
        self.target_net.load_state_dict(data["target"])
        self.opt.load_state_dict(data["opt"])
        self.update, self.itr = data["update"], data["itr"]
        self.since_sync, self.target_updates = data["since_sync"], data["target_updates"]
        self.target_is_zero = data["target_is_zero"]
        self.history = data["history"]
        return self

    @staticmethod
    def read_net_config(path: str | Path) -> TokenNetConfig:
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        return TokenNetConfig(**(data.get("net_config") or data.get("config")))


# -- the solver, as the acceptance test sees it -------------------------------------------------------------

class TokenSolver:
    """Solves visible states with a token network. Offers what core/acceptance.py uses of a ``Ladder``: ``ready``,
    ``fingerprint``, ``rungs`` (names only, for the per-phase costs) and ``solve``."""

    def __init__(self, ladder: Ladder, value: TokenValue, rerank: int = 2, max_steps: int = 400) -> None:
        self.ladder, self.value, self.tp = ladder, value, value.tp
        self.wp = self.tp.wp
        self.alg = ladder.alg
        self.rerank, self.max_steps = rerank, max_steps
        self.rungs = [SimpleNamespace(spec=SimpleNamespace(name=p.name)) for p in self.wp.phases]

    def ready(self) -> bool:
        return True

    def fingerprint(self) -> str:
        return digest("token-solver", self.wp.fingerprint(), self.rerank,
                      float(sum(p.detach().float().sum() for p in self.value.net.parameters())))

    def cost_by_phase(self, vec: np.ndarray, acts: Sequence[int]) -> list[int]:
        q = self.wp.quotient
        out = [0] * self.wp.n_phases
        cur = np.asarray(vec, dtype=np.uint8)
        for a in acts:
            out[int(self.wp.phase_of(cur)[0])] += int(q.costs[a])
            cur = q.step(cur[None], int(a))[0]
        return out

    def solve(self, state: np.ndarray, beam: int | None = None, weight: float = 0.3,
              time_limit: float | None = None, schedule: SearchSchedule | None = None) -> tuple[tuple[int, ...], list[int]]:
        """Solve a visible state. Returns the reduced primitive word and the cost spent per phase."""
        deadline = None if time_limit is None else time.time() + time_limit
        start = self.tp.pair_from_visible(state)
        schedule = schedule or SearchSchedule.standard(beam or 4096, weight)
        found = None
        try:
            for w, wt in schedule.attempts:
                found = phased_beam_search(self.tp, self.value.value, start, width=w, max_steps=self.max_steps,
                                           weight=wt, deadline=deadline, child_score=self.value.child_score,
                                           rerank=self.rerank)
                if found is not None:
                    break
        except SearchTimeout:
            raise RungFailure("tokens", "timeout", "out of time before a solution was found") from None
        if found is None:
            raise RungFailure("tokens", "search_exhausted", "search found no solution")
        acts, _ = found
        vec = start[:self.tp.n_slots].cpu().numpy()
        word = self.alg.simplify(self.alg.concat(*[self.wp.actions.words[a] for a in acts]))
        return word, self.cost_by_phase(vec, acts)


def default_whole_config(baseline: str, rung_costs: Sequence[float]) -> WholeConfig:
    """The sampler and potential settings a token run uses: whole.py's defaults with this shaping."""
    return WholeConfig(baseline=baseline, rung_costs=tuple(float(c) for c in rung_costs))
