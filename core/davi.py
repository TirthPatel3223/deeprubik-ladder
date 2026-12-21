"""Coset value iteration: learn a rung's cost-to-go by deep approximate value iteration.

This is the training loop of DeepCubeA / DeepXube (Agostinelli et al.; DeepXube is MIT
licensed, https://github.com/forestagostinelli/deepxube) applied to one rung's Schreier
coset graph instead of the whole puzzle. The structure follows DeepXube's
``Train.update_step``:

    repeat
        generate states by random walks from the goal            (updater: data generation)
        targets  y = 0                          if state is the goal
                 y = min_a cost(a) + V_target(state . a)   otherwise      (Bellman backup)
        train the network on (state, y) for some iterations             (trainer)
        if the loss is below a threshold, or it has not been for a while,
            copy the network into the target network                    (target update)

What is different here:

* States are feature vectors of the rung, so the network only ever sees the pieces this
  rung is responsible for. Walks start from the goal coset and use the rung's own actions,
  which keep all earlier rungs solved, so every training state is a state the solver can
  actually meet.
* Actions are macros with different costs; the backup uses each macro's length in
  primitive moves, so the value is a length in primitive moves.
* Everything runs on the GPU as tensors. DeepXube's worker processes, shared memory and
  per-state Python objects are not needed, because states are small uint8 vectors.
* ``ub_walk`` caps each target by the cost of the walk that produced the state, which is a
  true upper bound on its cost-to-go (DeepXube's ``ub_heur_solns`` idea). It makes early
  targets informative before the bootstrap has propagated.
* ``target_mode`` "lhbl" takes the targets from a limited-horizon best-first search instead of
  one step (core/lhbl.py).
* ``walk_curriculum`` (minutes) grows the longest walk from ``walk_min`` to ``walk_max`` over that much training
  time, so the values near the goal settle before the deep states come in. Off (0) by default.
* ``path_searches`` (2026-12-16) labels states by searches that reached the goal: each update, that many beam
  searches with the current network run from deep walk states, and every state on a solution path is labelled with
  the cost the path still spent from it, an upper bound on its cost-to-go. These are the states a search really
  walks through, including ones random walks never make (on the Maltese ring: few pieces wrong yet many macros from
  the goal, which the walk-trained network valued about 22 where they cost 108-240). The labels are kept in a buffer,
  the cheapest per state, and ``path_share`` of every training batch is drawn from it. Off (0) by default.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from core.lhbl import goal_values, limited_horizon_search
from core.nnet import ResnetFC, evaluate
from core.quotient import Quotient, TorchQuotient
from core.search import SearchSchedule, SearchTimeout, beam_search, greedy_rollout


@dataclass
class DaviConfig:
    res_dim: int = 1000
    num_blocks: int = 4
    batch_norm: bool = True
    batch_size: int = 8192
    states_per_update: int = 400_000     # states generated per update
    itrs_per_update: int = 100           # training iterations per update
    max_updates: int = 100
    lr: float = 1e-3
    lr_decay: float = 0.99995            # per training iteration, as in DeepXube
    walk_max: int = 30                   # longest random walk, in actions; must be long enough to mix
    loss_thresh: float = 0.06            # target update when the (scaled) loss is below this
    force_sync: int = 2                  # ... or after this many updates without one
    ub_walk: bool = True
    amp: bool = True
    target_chunk: int = 8192             # states per chunk when computing targets
    test_states: int = 500
    seed: int = 0
    # Where the training states and targets come from (core/lhbl.py).
    #   one_step         walk states; target = the best of one action (DeepCubeA's value iteration)
    #   lhbl             a best-first search from each walk state; every expanded node is a training state, its
    #                    target backed up from the search's frontier
    #   search_one_step  the states of that search with one-step targets
    target_mode: str = "one_step"
    search_expansions: int = 20          # nodes expanded from each start state (the horizon)
    search_weight: float = 0.3           # f = weight * g + h: 0 greedy best-first, 1 A*
    # Share of an update's states taken from searches; the rest are walk states with one-step targets. A search picks
    # the states the network values low, and with nothing else to hold the others the values drift high
    # (docs/lhbl.md): at 1.0 a short exact rung ended 2.3 moves too high, at 0.1 within 0.2.
    search_share: float = 0.2
    search_chunk: int = 1 << 17          # children valued per search step (starts searched together = this / actions)
    # Curriculum: the longest walk grows linearly from walk_min to walk_max over this many minutes of training (0: off).
    walk_curriculum: float = 0.0
    walk_min: int = 5
    # Path labels (module docstring): beam searches per update (0: off), their width and time limit, the share of each
    # training batch drawn from the labelled path states, and how many of them the buffer keeps (the newest).
    path_searches: int = 0
    path_width: int = 1024
    path_seconds: float = 2.0
    path_share: float = 0.15
    path_buffer: int = 100_000


TARGET_MODES = ("one_step", "lhbl", "search_one_step")


def add_target_arguments(ap) -> None:
    """The command line options of ``target_mode`` and its search; an option not given is left as it is."""
    ap.add_argument("--target-mode", choices=TARGET_MODES, default=None,
                    help="how training targets are made (core/lhbl.py); lhbl: backed up from a best-first search")
    ap.add_argument("--search-expansions", type=int, default=None, help="nodes expanded per search (default 20)")
    ap.add_argument("--search-weight", type=float, default=None,
                    help="weight on the cost so far in the search: 0 greedy best-first, 1 A* (default 0.3)")
    ap.add_argument("--search-share", type=float, default=None,
                    help="share of the training states taken from searches (default 0.2)")


def target_arguments(args) -> dict:
    """The options of ``add_target_arguments`` that were given, as ``DaviConfig`` fields."""
    keys = ("target_mode", "search_expansions", "search_weight", "search_share")
    return {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}


def default_device() -> str:
    """The GPU when there is one, otherwise the CPU (slow, but a trained ladder still loads and solves)."""
    return "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"


class RungValue:
    """A trained (or training) value network for one rung, with search on top."""

    def __init__(self, quotient: Quotient, cfg: DaviConfig | None = None, device: str | None = None) -> None:
        self.q = quotient
        self.cfg = cfg or DaviConfig()
        # every action can be undone at the same cost, so a walk or a search path is also an upper bound backwards
        inv = quotient.actions.inverse
        self.reversible = bool((inv >= 0).all() and (quotient.costs[inv] == quotient.costs).all())
        self.tq = TorchQuotient(quotient, device or default_device())
        self.device = self.tq.device
        torch.manual_seed(self.cfg.seed)
        self.scale = float(quotient.costs.mean())
        self.net = ResnetFC(quotient.n_slots, quotient.n_classes, res_dim=self.cfg.res_dim,
                            num_blocks=self.cfg.num_blocks, batch_norm=self.cfg.batch_norm,
                            scale=self.scale).to(self.device)
        self.target = copy.deepcopy(self.net).eval()
        self.target_is_zero = True       # as in DeepXube: the target returns 0 until its first update
        # fused: one kernel per step for all parameters (1.15-1.5x faster training steps on the GPU)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, fused=self.device.type == "cuda")
        self.itr = 0
        self.update = 0
        self.target_updates = 0
        self.since_sync = 0
        self.history: list[dict] = []
        self.beam_widths = (256, 4096, 32768)
        self.fingerprint: str | None = None   # the rung's actions it was trained for (core/fingerprint.py)
        self.trained_seconds = 0.0            # training time so far, across calls of train (the curriculum's clock)
        # path labels: states on solution paths, their cheapest known cost-to-go, hash, and the update that made them
        self.path_states: torch.Tensor | None = None
        self.path_labels: torch.Tensor | None = None
        self.path_hash: torch.Tensor | None = None
        self.path_age: torch.Tensor | None = None
        # The value of a goal state: None means 0 (a plain rung). core/landing.py sets it to the next rung's value of
        # where this rung ends, and _walk_starts to states with the next rung scrambled.
        self.goal_value: Callable[[torch.Tensor], torch.Tensor] | None = None

    def _walk_starts(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Where random walks start, and the value of each start: the goal, worth 0."""
        return self.tq.goal_batch(n), torch.zeros(n, device=self.device)

    # -- data generation -----------------------------------------------------------
    def walk_now(self) -> int:
        """The longest walk at this point of training: ``walk_max``, or the curriculum's value."""
        cfg = self.cfg
        if cfg.walk_curriculum <= 0:
            return cfg.walk_max
        f = min(1.0, self.trained_seconds / (60.0 * cfg.walk_curriculum))
        return int(round(min(cfg.walk_min, cfg.walk_max) + (cfg.walk_max - min(cfg.walk_min, cfg.walk_max)) * f))

    @torch.no_grad()
    def scramble(self, n: int, walk_max: int | None = None, walk_min: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """States reached by random walks from the goal, and the cost of each walk (plus the value of its start, 0 for
        a plain rung: so the cost bounds the state's cost-to-go from above, by walking back).
        Walk lengths are uniform on walk_min..walk_max (walk_max: ``walk_now()`` by default). A walk never undoes
        its previous action."""
        tq = self.tq
        walk_max = self.walk_now() if walk_max is None else walk_max
        states, cost = self._walk_starts(n)
        length = torch.randint(min(walk_min, walk_max), walk_max + 1, (n,), device=self.device)
        last = torch.full((n,), -1, dtype=torch.long, device=self.device)
        for t in range(walk_max):
            a = torch.randint(0, tq.n_actions, (n,), device=self.device)
            undo = (last >= 0) & (a == tq.inverse[last.clamp(min=0)])
            a = torch.where(undo, (a + 1) % tq.n_actions, a)
            active = t < length
            nxt = tq.step(states, a)
            states = torch.where(active[:, None], nxt, states)
            cost += torch.where(active, tq.costs[a], torch.zeros_like(cost))
            last = torch.where(active, a, last)
        return states, cost

    # -- targets ---------------------------------------------------------------------
    @torch.no_grad()
    def bellman_targets(self, states: torch.Tensor, net: torch.nn.Module | None = None) -> torch.Tensor:
        """min over actions of cost + value(child), 0 at the goal. Uses the target network."""
        net = self.target if net is None else net
        tq = self.tq
        out = torch.empty(states.shape[0], device=self.device)
        for s in range(0, states.shape[0], self.cfg.target_chunk):
            part = states[s:s + self.cfg.target_chunk]
            kids = tq.step_all(part)                                          # (n, A, S)
            n = part.shape[0]
            flat = kids.reshape(n * tq.n_actions, -1)
            if net is self.target and self.target_is_zero:
                v = torch.zeros((n, tq.n_actions), device=self.device)
            else:
                v = evaluate(net, flat, amp=self.cfg.amp).reshape(n, tq.n_actions).clamp_(min=0)
            at, gv = goal_values(tq, flat, self.goal_value)
            v = torch.where(at.reshape(n, tq.n_actions), gv.reshape(n, tq.n_actions), v)
            y = (tq.costs[None, :] + v).min(dim=1).values
            at, gv = goal_values(tq, part, self.goal_value)
            out[s:s + n] = torch.where(at, gv, y)
        return out

    def _target_value(self, states: torch.Tensor) -> torch.Tensor:
        """The target network's cost-to-go, never negative; 0 before its first update."""
        if self.target_is_zero:
            return torch.zeros(states.shape[0], device=self.device)
        return evaluate(self.target, states, amp=self.cfg.amp).reshape(-1).clamp_(min=0)

    @torch.no_grad()
    def search_examples(self, n: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """About ``n`` training states and targets for ``target_mode`` "lhbl" or "search_one_step": the nodes of a
        best-first search from walk states (core/lhbl.py), and walk states with one-step targets for the rest of
        ``search_share``. Also how far the backup moved the search nodes from their one-step targets."""
        cfg, N = self.cfg, self.cfg.search_expansions
        need = max(1, round(n * cfg.search_share))
        most = max(1, cfg.search_chunk // self.tq.n_actions)
        xs, ys, lifts = [], [], []
        got = searches = 0
        while got < need:                             # a search that reaches the goal early gives fewer states
            per_search = got / searches if searches else N
            k = min(most, max(64, math.ceil((need - got) / max(1.0, per_search))))
            starts, walk_cost = self.scramble(k)
            nodes = limited_horizon_search(self.tq, self._target_value, starts, N, cfg.search_weight,
                                           goal_value=self.goal_value)
            y = nodes.backed_up if cfg.target_mode == "lhbl" else nodes.one_step
            if cfg.ub_walk and self.reversible:      # back along the search path, then back along the walk
                y = torch.minimum(y, walk_cost[:, None] + nodes.g)
            take = nodes.valid.nonzero()
            if take.shape[0] > need - got:            # a random part, not the first searches' nodes
                take = take[torch.randperm(take.shape[0], device=self.device)[:need - got]]
            i, t = take[:, 0], take[:, 1]
            xs.append(nodes.states[i, t])
            ys.append(y[i, t])
            lifts.append((nodes.backed_up - nodes.one_step)[i, t])
            got += take.shape[0]
            searches += k
        n_plain = round(n * (1 - cfg.search_share))
        if n_plain > 0:
            plain, cost = self.scramble(n_plain)
            y = self.bellman_targets(plain)
            xs.append(plain)
            ys.append(torch.minimum(y, cost) if cfg.ub_walk else y)
        lift = torch.cat(lifts)
        stats = {"search_lift": float(lift.mean()), "search_raised": float((lift > 1e-3).float().mean())}
        return torch.cat(xs), torch.cat(ys), stats

    @torch.no_grad()
    def path_examples(self) -> dict:
        """``path_searches`` beam searches with the current network from walk states of length walk_now() / 2 to
        walk_now(); every state on each solution path is labelled with the cost the path still spent from it, and
        merged into the buffer (``_merge_paths``). Returns statistics of this round."""
        cfg, tq = self.cfg, self.tq
        k = self.walk_now()
        starts, _ = self.scramble(cfg.path_searches, walk_max=k, walk_min=max(1, k // 2))
        xs, ys, costs = [], [], []
        steps = max(200, 6 * cfg.walk_max)
        for i in range(starts.shape[0]):
            try:
                found = beam_search(tq, self.value, starts[i], width=cfg.path_width, max_steps=steps,
                                    weight=cfg.search_weight, deadline=time.time() + cfg.path_seconds,
                                    goal_value=self.goal_value)
            except SearchTimeout:
                found = None
            if found is None or not found[0]:
                continue
            acts = torch.as_tensor(found[0], dtype=torch.long, device=self.device)
            path = [starts[i:i + 1]]
            for t in range(acts.shape[0]):
                path.append(tq.step(path[-1], acts[t:t + 1]))
            c = tq.costs[acts].float()
            _, end_value = goal_values(tq, path[-1], self.goal_value)           # 0 for a plain rung
            xs.append(torch.cat(path[:-1]))                                  # the goal at the end is not needed
            ys.append(torch.flip(torch.cumsum(torch.flip(c, [0]), 0), [0]) + end_value)  # cost still spent from each
            costs.append(float(c.sum()))
        if xs:
            self._merge_paths(torch.cat(xs), torch.cat(ys))
        return {"path_solved": len(costs) / max(1, starts.shape[0]),
                "path_cost": sum(costs) / len(costs) if costs else float("nan"),
                "path_buffer": 0 if self.path_states is None else int(self.path_states.shape[0])}

    def _merge_paths(self, states: torch.Tensor, labels: torch.Tensor) -> None:
        """Add labelled path states to the buffer: one entry per state with its cheapest label, then the newest
        ``path_buffer`` entries (an entry's age is the last update that saw the state)."""
        h = self.tq.hash(states)
        age = torch.full(labels.shape, self.update, dtype=torch.long, device=self.device)
        if self.path_states is not None:
            states = torch.cat([self.path_states, states])
            labels = torch.cat([self.path_labels, labels])
            h = torch.cat([self.path_hash, h])
            age = torch.cat([self.path_age, age])
        order = torch.argsort(labels, stable=True)
        order = order[torch.argsort(h[order], stable=True)]            # by state, cheapest label first
        hs = h[order]
        first = torch.ones(hs.shape[0], dtype=torch.bool, device=self.device)
        first[1:] = hs[1:] != hs[:-1]
        group = torch.cumsum(first.long(), 0) - 1
        newest = torch.zeros(int(first.sum()), dtype=torch.long, device=self.device)
        newest = newest.scatter_reduce(0, group, age[order], reduce="amax", include_self=False)
        keep = order[first]
        states, labels, h, age = states[keep], labels[keep], h[keep], newest
        if states.shape[0] > self.cfg.path_buffer:
            top = torch.topk(age, self.cfg.path_buffer).indices
            states, labels, h, age = states[top], labels[top], h[top], age[top]
        self.path_states, self.path_labels, self.path_hash, self.path_age = states, labels, h, age

    # -- value function ----------------------------------------------------------------
    def value(self, states: torch.Tensor) -> torch.Tensor:
        """Estimated cost-to-go of states (N, S). Goal states are exactly 0 (or their ``goal_value``)."""
        v = evaluate(self.net, states, amp=self.cfg.amp).reshape(-1).clamp_(min=0)
        at, gv = goal_values(self.tq, states, self.goal_value)
        return torch.where(at, gv, v)

    # -- training ------------------------------------------------------------------------
    def train(self, max_updates: int | None = None, log: Callable[[str], None] | None = None,
              checkpoint: str | Path | None = None, time_limit: float | None = None) -> None:
        cfg = self.cfg
        if cfg.target_mode not in TARGET_MODES:
            raise ValueError(f"target_mode {cfg.target_mode!r} is not one of {TARGET_MODES}")
        log = log or (lambda msg: print(msg, flush=True))
        max_updates = cfg.max_updates if max_updates is None else max_updates
        use_amp = cfg.amp and self.device.type == "cuda"
        t_start = time.time()
        base_seconds = self.trained_seconds
        while self.update < max_updates:
            t0 = time.time()
            self.trained_seconds = base_seconds + (t0 - t_start)
            if cfg.target_mode == "one_step":
                states, walk_cost = self.scramble(cfg.states_per_update)
                y = self.bellman_targets(states)
                if cfg.ub_walk:
                    y = torch.minimum(y, walk_cost)
                stats = {}
            else:
                states, y, stats = self.search_examples(cfg.states_per_update)
            if cfg.path_searches > 0:
                stats = {**stats, **self.path_examples()}
            t_data = time.time() - t0

            self.net.train()
            # the loss is summed on the GPU and read once per update: reading it every iteration makes the CPU wait
            # for the GPU 100 times per update, which leaves a small network's GPU idle most of the time
            loss_sum, n_states = torch.zeros((), device=self.device), states.shape[0]
            # path labels join every batch once the buffer holds a batch's worth of states
            n_path = 0
            if cfg.path_searches > 0 and self.path_states is not None and self.path_states.shape[0] >= cfg.batch_size:
                n_path = int(round(cfg.batch_size * cfg.path_share))
            for _ in range(cfg.itrs_per_update):
                idx = torch.randint(0, n_states, (cfg.batch_size - n_path,), device=self.device)
                xb, yb = states[idx], y[idx]
                if n_path:
                    j = torch.randint(0, self.path_states.shape[0], (n_path,), device=self.device)
                    xb, yb = torch.cat([xb, self.path_states[j]]), torch.cat([yb, self.path_labels[j]])
                for group in self.opt.param_groups:
                    group["lr"] = cfg.lr * (cfg.lr_decay ** self.itr)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pred = self.net(xb).reshape(-1)
                loss = torch.nn.functional.mse_loss(pred.float() / self.scale, yb / self.scale)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                loss_sum += loss.detach()
                self.itr += 1
            loss_mean = float(loss_sum) / cfg.itrs_per_update
            last_loss = float(loss.detach())

            self.update += 1
            self.since_sync += 1
            synced = False
            if last_loss < cfg.loss_thresh or self.since_sync >= cfg.force_sync:
                self.target.load_state_dict(self.net.state_dict())
                self.target_is_zero = False
                self.target_updates += 1
                self.since_sync = 0
                synced = True
            row = dict(update=self.update, itr=self.itr, loss=loss_mean, target_mean=float(y.mean()),
                       target_max=float(y.max()), synced=synced, target_updates=self.target_updates,
                       seconds=time.time() - t0, walk=self.walk_now(), **stats)
            if n_path:
                row["path_label_mean"] = float(self.path_labels.mean())
            if self.update % 5 == 0 or self.update == max_updates:
                test, _ = self.scramble(cfg.test_states)
                solved, cost = greedy_rollout(self.tq, self.value, test, max_steps=4 * cfg.walk_max)
                row["greedy_solved"] = float(solved.float().mean())
                row["greedy_cost"] = float(cost[solved].mean()) if bool(solved.any()) else float("nan")
            self.history.append(row)
            extra = f"  greedy {100 * row['greedy_solved']:5.1f}% cost {row['greedy_cost']:.1f}" if "greedy_solved" in row else ""
            if "search_lift" in row:
                extra += f"  search lift {row['search_lift']:+.2f} ({100 * row['search_raised']:.0f}% raised)"
            if cfg.walk_curriculum > 0:
                extra += f"  walk {row['walk']}"
            if "path_solved" in row:
                extra += (f"  paths {100 * row['path_solved']:.0f}% cost {row['path_cost']:.1f} buffer {row['path_buffer']}"
                          + (f" label mean {row['path_label_mean']:.1f}" if n_path else ""))
            log(f"    update {self.update:4d}  loss {loss_mean:.4f}  target mean {row['target_mean']:6.2f} max {row['target_max']:6.1f}"
                f"  sync {self.target_updates:3d}{'*' if synced else ' '}  data {t_data:4.1f}s  total {row['seconds']:4.1f}s{extra}")
            self.trained_seconds = base_seconds + (time.time() - t_start)
            if checkpoint is not None and (self.update % 5 == 0 or self.update == max_updates):
                self.save(checkpoint)
            if time_limit is not None and time.time() - t_start > time_limit:
                log(f"    stopped at the time limit after {self.update} updates")
                break
        self.trained_seconds = base_seconds + (time.time() - t_start)
        if checkpoint is not None:
            self.save(checkpoint)

    # -- solving -------------------------------------------------------------------------
    def solve(self, vec, width: int | None = None, weight: float = 0.3, max_steps: int | None = None,
              deadline: float | None = None, schedule: SearchSchedule | None = None) -> list[int] | None:
        """Actions taking the feature vector ``vec`` to the rung's goal, or None.

        Tries the beam searches of ``schedule`` in turn. By default: the given width, and if it finds
        nothing the width multiplied by 8 (twice at most, never beyond 32,768); without ``width``, the
        widths in ``beam_widths``. ``weight`` scales the accumulated cost g in f = weight * g + h.
        Raises ``core.search.SearchTimeout`` if ``deadline`` (a ``time.time()`` value) passes first.
        """
        start = torch.as_tensor(vec, dtype=torch.uint8, device=self.device)
        if schedule is None:
            if width is None:
                schedule = SearchSchedule(tuple((w, weight) for w in self.beam_widths))
            else:
                schedule = SearchSchedule.standard(width, weight, max_width=self.beam_widths[-1])
        steps = max(200, 6 * self.cfg.walk_max) if max_steps is None else max_steps
        for w, wt in schedule.attempts:
            found = beam_search(self.tq, self.value, start, width=w, max_steps=steps, weight=wt, deadline=deadline,
                                goal_value=self.goal_value)
            if found is not None:
                return found[0]
        return None

    # -- persistence ---------------------------------------------------------------------
    @staticmethod
    def from_checkpoint(quotient: Quotient, path: str | Path, device: str | None = None) -> "RungValue":
        """Rebuild a trained rung value from its checkpoint (network size comes from the file)."""
        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        return RungValue(quotient, DaviConfig(**data["cfg"]), device).load(path)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict(), "target": self.target.state_dict(), "opt": self.opt.state_dict(),
                    "cfg": asdict(self.cfg), "itr": self.itr, "update": self.update,
                    "target_updates": self.target_updates, "since_sync": self.since_sync,
                    "target_is_zero": self.target_is_zero, "fingerprint": self.fingerprint,
                    "history": self.history, "n_actions": self.q.n_actions, "n_slots": self.q.n_slots,
                    "trained_seconds": self.trained_seconds,
                    "path": None if self.path_states is None else
                    {"states": self.path_states, "labels": self.path_labels, "hash": self.path_hash,
                     "age": self.path_age}}, path)

    def load(self, path: str | Path) -> "RungValue":
        data = torch.load(Path(path), map_location=self.device, weights_only=False)
        assert data["n_actions"] == self.q.n_actions and data["n_slots"] == self.q.n_slots, "checkpoint is for another rung"
        self.net.load_state_dict(data["net"])
        self.target.load_state_dict(data["target"])
        self.opt.load_state_dict(data["opt"])
        self.itr, self.update = data["itr"], data["update"]
        self.target_updates, self.since_sync = data["target_updates"], data["since_sync"]
        self.target_is_zero = data.get("target_is_zero", False)
        self.history = data["history"]
        self.fingerprint = data.get("fingerprint")
        self.trained_seconds = float(data.get("trained_seconds", 0.0))   # older checkpoints have neither
        path = data.get("path")
        if path is not None:
            self.path_states, self.path_labels = path["states"], path["labels"]
            self.path_hash, self.path_age = path["hash"], path["age"]
        return self

    @staticmethod
    def read_fingerprint(path: str | Path) -> str | None:
        """The fingerprint stored in a checkpoint (None for checkpoints from older builds)."""
        return torch.load(Path(path), map_location="cpu", weights_only=False).get("fingerprint")
