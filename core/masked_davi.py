"""Masked value iteration for a puzzle whose moves are not always legal (a bandaged puzzle's shape rung).

DAVI as in ``core/davi.py`` (DeepCubeA / DeepXube), with the user's rule for blocked moves (2026-12-03): the
Bellman backup takes the minimum over the *legal* children only, and the search expands only legal moves. A
blocked move is neither a self-loop nor penalised: it is not there. Legality comes from an oracle (for the
Curvy Copter Plus, ``puzzles/curvy/oracle.py``, the engine's own facts composed on the GPU).

The environment gives, for a batch of states (an integer tensor ``(B, n_pieces)``, a pose per piece):

* ``home(n)``: n copies of the solved state;
* ``resolve(states) -> (B, A)``: the move each token makes, negative where it is blocked;
* ``apply(states, moves) -> states``;
* ``is_goal(states) -> (B,)``: the rung's goal (for the shape rung: the cube shape, whatever the twists);
* ``inverse``: the inverse of each move, and ``n_poses``: the feature vocabulary.

The value network sums one learned vector per occupied pose (a linear layer on the occupancy bits, so it does not
care which of two look-alike pieces sits where), then residual blocks as DeepCubeA's.

Training states come from random walks of legal moves from home, recorded at every step: ``walkers`` walks of
``walk_max`` moves give ``walkers * walk_max`` states at depths 1..walk_max for ``walk_max`` resolutions of
``walkers`` states. A walk never undoes its last move when it has another choice. The walk's length bounds the
state's cost-to-go (every move can be undone: the user's property of jumbling puzzles), and caps its target.

Every run is stoppable without losing its network: the checkpoint is written every ``checkpoint_every``
updates and at a time limit.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

import torch
from torch import nn

from core.nnet import ResBlock


class Env(Protocol):
    n_poses: int
    n_pieces: int
    inverse: torch.Tensor
    device: torch.device

    def home(self, n: int) -> torch.Tensor: ...
    def resolve(self, states: torch.Tensor) -> torch.Tensor: ...
    def apply(self, states: torch.Tensor, moves: torch.Tensor) -> torch.Tensor: ...
    def is_goal(self, states: torch.Tensor) -> torch.Tensor: ...


class PoseSetNet(nn.Module):
    """Cost-to-go of a set of occupied poses: sum of one embedding per piece's pose, then residual blocks."""

    def __init__(self, n_poses: int, res_dim: int = 1000, num_blocks: int = 4, batch_norm: bool = True,
                 scale: float = 1.0) -> None:
        super().__init__()
        self.config = dict(n_poses=n_poses, res_dim=res_dim, num_blocks=num_blocks, batch_norm=batch_norm, scale=scale)
        self.embed = nn.EmbeddingBag(n_poses, res_dim, mode="sum")
        self.bias = nn.Parameter(torch.zeros(res_dim))
        self.bn0 = nn.BatchNorm1d(res_dim) if batch_norm else nn.Identity()
        self.blocks = nn.ModuleList([ResBlock(res_dim, batch_norm) for _ in range(num_blocks)])
        self.out = nn.Linear(res_dim, 1)
        self.scale = scale
        nn.init.normal_(self.embed.weight, std=(1.0 / 68) ** 0.5)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn0(self.embed(states.long()) + self.bias))
        for block in self.blocks:
            x = block(x)
        return self.out(x).float() * self.scale


@dataclass
class MaskedDaviConfig:
    res_dim: int = 1000
    num_blocks: int = 4
    batch_norm: bool = True
    batch_size: int = 8192
    walkers: int = 8000                  # walks per update; states per update = walkers * walk_max
    walk_max: int = 50
    itrs_per_update: int = 100
    lr: float = 1e-3
    lr_decay: float = 0.99995
    loss_thresh: float = 0.06
    force_sync: int = 2
    ub_walk: bool = True
    amp: bool = True
    target_chunk: int = 16384
    test_states: int = 1000
    test_every: int = 5
    checkpoint_every: int = 5
    seed: int = 0
    target_mode: str = "one_step"        # "one_step", or "lhbl": part of the states come from limited-horizon searches
    search_expansions: int = 20          # lhbl: nodes expanded per search
    search_weight: float = 0.3           # lhbl: weight on the cost so far in f (0 greedy best-first, 1 A*)
    search_share: float = 0.2            # lhbl: share of an update's states taken from searches
    search_chunk: int = 2000             # lhbl: searches run together


@torch.no_grad()
def evaluate(net: nn.Module, states: torch.Tensor, amp: bool = True, chunk: int = 1 << 16) -> torch.Tensor:
    was = net.training
    net.eval()
    out = []
    for s in range(0, states.shape[0], chunk):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and states.is_cuda):
            out.append(net(states[s:s + chunk]).float().reshape(-1))
    net.train(was)
    return torch.cat(out) if out else torch.empty(0, device=states.device)


@dataclass
class MaskedSearchNodes:
    """The nodes expanded by n masked searches of up to N expansions each, in the order of expansion."""
    states: torch.Tensor        # (n, N, n_pieces)
    valid: torch.Tensor         # (n, N) bool: False from the step at which a search ended
    g: torch.Tensor             # (n, N) moves from the start along the path the search took
    backed_up: torch.Tensor     # (n, N) the LHBL target; 0 at the goal


@torch.no_grad()
def masked_limited_horizon_search(env: Env, h_fn: Callable[[torch.Tensor], torch.Tensor], hash_table: torch.Tensor,
                                  starts: torch.Tensor, expansions: int, weight: float = 0.3) -> MaskedSearchNodes:
    """LHBL (core/lhbl.py) over legal moves only: best-first search from every state of ``starts`` (n, n_pieces), up
    to ``expansions`` nodes each, in the order of f = weight * g + h (weight 0 is greedy best-first, 1 is A*), ending
    when the goal is the next node; then every expanded node's target is the cheapest cost to a frontier node plus
    that node's h, 0 at the goal. A blocked move is not a child (its h is infinite). Every move costs 1. Duplicates
    are found by a 64-bit set hash (the sum of one random number per occupied pose, so look-alike pieces in either
    order are one state). ``h_fn`` must return 0 at the goal."""
    dev = env.device
    n, N = starts.shape[0], expansions
    A = env.resolve(starts[:1]).shape[1]
    inf = float("inf")
    rows = torch.arange(n, device=dev)
    sentinel = torch.iinfo(torch.int64).min

    def hash_of(x: torch.Tensor) -> torch.Tensor:
        return hash_table[x.long()].sum(dim=-1)

    states = torch.zeros((n, N, starts.shape[1]), dtype=starts.dtype, device=dev)
    node_moves = torch.zeros((n, N, A), dtype=torch.long, device=dev)
    node_hash = torch.zeros((n, N), dtype=torch.int64, device=dev)
    node_g = torch.zeros((n, N), device=dev)
    valid = torch.zeros((n, N), dtype=torch.bool, device=dev)
    goal = torch.zeros((n, N), dtype=torch.bool, device=dev)
    child_hash = torch.full((n, N * A), sentinel + 1, dtype=torch.int64, device=dev)
    child_h = torch.full((n, N * A), inf, device=dev)
    open_f = torch.full((n, N * A), inf, device=dev)

    cur = starts.to(dev)
    g = torch.zeros(n, device=dev)
    running = torch.ones(n, dtype=torch.bool, device=dev)
    for t in range(N):
        if t:
            f_best, pick = open_f[:, :t * A].min(dim=1)
            parent, action = pick // A, pick % A
            move = node_moves[rows, parent, action].clamp(min=0)          # junk where the search has ended
            cur = env.apply(states[rows, parent], move)
            g = node_g[rows, parent] + 1.0
            running = running & torch.isfinite(f_best) & ~env.is_goal(cur)
        at_goal = env.is_goal(cur)
        cur_hash = hash_of(cur)
        states[:, t], node_hash[:, t], node_g[:, t], valid[:, t] = cur, cur_hash, g, running
        goal[:, t] = at_goal
        if t:                                                              # closed now: no other copy waits any longer
            open_f[:, :t * A].masked_fill_((child_hash[:, :t * A] == cur_hash[:, None]) & running[:, None], inf)
        running = running & ~at_goal

        live = running.nonzero().reshape(-1)
        if live.numel() == 0:
            break
        m = live.numel()
        part = cur[live]
        moves = env.resolve(part)                                          # (m, A), negative where blocked
        node_moves[live, t] = moves
        r, k = torch.nonzero(moves >= 0, as_tuple=True)
        kids = env.apply(part[r], moves[r, k])
        h = torch.full((m, A), inf, device=dev)
        kid_hash = torch.full((m, A), sentinel + 1, dtype=torch.int64, device=dev)
        h[r, k] = h_fn(kids).reshape(-1).float()
        kid_hash[r, k] = hash_of(kids)
        slot = slice(t * A, (t + 1) * A)
        child_hash[live, slot], child_h[live, slot] = kid_hash, h
        closed = ((kid_hash[:, :, None] == node_hash[live, None, :t + 1]) & valid[live, None, :t + 1]).any(dim=2)
        f = weight * (g[live, None] + 1.0) + h
        open_f[live, slot] = torch.where(closed, torch.full_like(f, inf), f)

    def backup(child_value: torch.Tensor) -> torch.Tensor:
        y = (1.0 + child_value).reshape(n, N, A).min(dim=2).values
        return torch.where(goal, torch.zeros_like(y), y)

    one_step = backup(child_h)
    keys, order = torch.where(valid, node_hash, torch.full_like(node_hash, sentinel)).sort(dim=1)
    pos = torch.searchsorted(keys, child_hash).clamp_(max=N - 1)
    expanded = keys.gather(1, pos) == child_hash
    node_of = order.gather(1, pos)

    value = torch.where(goal, 0.0, inf)
    for _ in range(N + 1):
        new = backup(torch.where(expanded, value.gather(1, node_of), child_h))
        if torch.equal(new, value):
            break
        value = new
    backed_up = torch.where(torch.isfinite(value), value, one_step)
    return MaskedSearchNodes(states=states, valid=valid, g=node_g, backed_up=backed_up)


class MaskedDavi:
    def __init__(self, env: Env, cfg: MaskedDaviConfig | None = None) -> None:
        self.env = env
        self.cfg = cfg or MaskedDaviConfig()
        self.device = env.device
        torch.manual_seed(self.cfg.seed)
        self.gen = torch.Generator(device=self.device).manual_seed(self.cfg.seed)
        self.net = PoseSetNet(env.n_poses, self.cfg.res_dim, self.cfg.num_blocks, self.cfg.batch_norm).to(self.device)
        self.target = copy.deepcopy(self.net).eval()
        self.target_is_zero = True
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, fused=self.device.type == "cuda")
        self.itr = self.update = self.target_updates = self.since_sync = 0
        self.history: list[dict] = []
        table_gen = torch.Generator().manual_seed(1234567)
        self.hash_table = torch.randint(-2 ** 62, 2 ** 62, (env.n_poses,), generator=table_gen).to(self.device)

    # -- data ---------------------------------------------------------------------------------------------
    @torch.no_grad()
    def walks(self, walkers: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """States along random legal walks from home, every step recorded: (walkers * length, n_pieces), and the
        number of moves each took (an upper bound of its cost-to-go)."""
        env = self.env
        s = env.home(walkers)
        last = torch.full((walkers,), -1, dtype=torch.long, device=self.device)
        states, cost = [], []
        made = torch.zeros(walkers, device=self.device)
        rows = torch.arange(walkers, device=self.device)
        for _ in range(length):
            moves = env.resolve(s)                                                   # (W, A)
            legal = moves >= 0
            undo = legal & (moves == env.inverse[last.clamp(min=0)][:, None]) & (last >= 0)[:, None]
            choice = legal & ~undo
            choice = torch.where(choice.any(dim=1, keepdim=True), choice, legal)
            has = choice.any(dim=1)
            pick = torch.multinomial(choice.float() + (~has)[:, None].float(), 1, generator=self.gen).squeeze(1)
            m = torch.where(has, moves[rows, pick], torch.full_like(last, -1))
            s = env.apply(s, m)
            made += has.float()
            last = torch.where(has, m, last)
            states.append(s)
            cost.append(made.clone())
        return torch.cat(states), torch.cat(cost)

    @torch.no_grad()
    def bellman_targets(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """min over legal moves of 1 + V_target(child) (0 for a goal child), 0 at the goal. Also the number of
        legal moves per state."""
        env, cfg = self.env, self.cfg
        y = torch.empty(states.shape[0], device=self.device)
        n_legal = torch.empty(states.shape[0], device=self.device)
        for s in range(0, states.shape[0], cfg.target_chunk):
            part = states[s:s + cfg.target_chunk]
            moves = env.resolve(part)
            rows, toks = torch.nonzero(moves >= 0, as_tuple=True)
            kids = env.apply(part[rows], moves[rows, toks])
            if self.target_is_zero:
                v = torch.zeros(kids.shape[0], device=self.device)
            else:
                v = evaluate(self.target, kids, cfg.amp).clamp_(min=0)
            v = torch.where(env.is_goal(kids), torch.zeros_like(v), v)
            best = torch.full((part.shape[0],), float("inf"), device=self.device)
            best.scatter_reduce_(0, rows, 1.0 + v, reduce="amin")
            y[s:s + part.shape[0]] = torch.where(env.is_goal(part), torch.zeros_like(best), best)
            n_legal[s:s + part.shape[0]] = (moves >= 0).sum(dim=1).float()
        return y, n_legal

    @torch.no_grad()
    def target_value(self, states: torch.Tensor) -> torch.Tensor:
        """The target network's cost-to-go (0 at the goal, and everywhere until the first sync)."""
        if self.target_is_zero:
            return torch.zeros(states.shape[0], device=self.device)
        v = evaluate(self.target, states, self.cfg.amp).clamp_(min=0)
        return torch.where(self.env.is_goal(states), torch.zeros_like(v), v)

    @torch.no_grad()
    def lhbl_data(self, states: torch.Tensor, walk_cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """A training set of the same size as ``states`` where ``search_share`` of it is the nodes of limited-horizon
        searches from random walk states (LHBL targets), the rest random walk states with one-step targets. A search
        node x reached in g moves from a walk state of walk cost c lies within g + c of home (every move can be
        undone), which caps its target."""
        cfg = self.cfg
        total = states.shape[0]
        n_start = max(1, int(cfg.search_share * total) // cfg.search_expansions)
        keep = total - n_start * cfg.search_expansions
        pick = torch.randperm(total, device=self.device, generator=self.gen)[:keep]
        one_states = states[pick]
        y1, n_legal = self.bellman_targets(one_states)
        if cfg.ub_walk:
            y1 = torch.minimum(y1, walk_cost[pick])
        starts = torch.randint(0, total, (n_start,), device=self.device, generator=self.gen)
        s_states, s_y = [], []
        for c in range(0, n_start, cfg.search_chunk):
            idx = starts[c:c + cfg.search_chunk]
            res = masked_limited_horizon_search(self.env, self.target_value, self.hash_table, states[idx],
                                                cfg.search_expansions, cfg.search_weight)
            v = res.valid
            y = res.backed_up
            if cfg.ub_walk:
                y = torch.minimum(y, walk_cost[idx][:, None] + res.g)
            s_states.append(res.states[v])
            s_y.append(y[v])
        s_states, s_y = torch.cat(s_states), torch.cat(s_y)
        info = dict(search_nodes=int(s_states.shape[0]), search_starts=n_start)
        return torch.cat([one_states, s_states]), torch.cat([y1, s_y]), n_legal, info

    def value(self, states: torch.Tensor) -> torch.Tensor:
        v = evaluate(self.net, states, self.cfg.amp).clamp_(min=0)
        return torch.where(self.env.is_goal(states), torch.zeros_like(v), v)

    # -- training ------------------------------------------------------------------------------------------
    def train(self, max_updates: int, log: Callable[[str], None] | None = None, checkpoint: str | Path | None = None,
              time_limit: float | None = None, test: Callable[["MaskedDavi"], dict] | None = None,
              snapshots: dict[int, str | Path] | None = None) -> None:
        """``snapshots`` maps an update count to a path: the network is also saved there once that update is done."""
        cfg = self.cfg
        log = log or (lambda m: print(m, flush=True))
        use_amp = cfg.amp and self.device.type == "cuda"
        t_start = time.time()
        while self.update < max_updates:
            t0 = time.time()
            states, walk_cost = self.walks(cfg.walkers, cfg.walk_max)
            t_walk = time.time() - t0
            info: dict = {}
            if cfg.target_mode == "lhbl":
                states, y, n_legal, info = self.lhbl_data(states, walk_cost)
            else:
                y, n_legal = self.bellman_targets(states)
                if cfg.ub_walk:
                    y = torch.minimum(y, walk_cost)
            if bool(torch.isinf(y).any()):
                raise RuntimeError("a training state has no legal move")
            t_data = time.time() - t0
            self.net.train()
            loss_sum = torch.zeros((), device=self.device)
            n = states.shape[0]
            for _ in range(cfg.itrs_per_update):
                idx = torch.randint(0, n, (cfg.batch_size,), device=self.device, generator=self.gen)
                for g in self.opt.param_groups:
                    g["lr"] = cfg.lr * (cfg.lr_decay ** self.itr)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pred = self.net(states[idx]).reshape(-1)
                loss = nn.functional.mse_loss(pred.float(), y[idx])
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
                       target_max=float(y.max()), legal_mean=float(n_legal.mean()), synced=synced,
                       target_updates=self.target_updates, walk_seconds=t_walk, data_seconds=t_data,
                       seconds=time.time() - t0, elapsed=time.time() - t_start, **info)
            if test is not None and (self.update % cfg.test_every == 0 or self.update == max_updates):
                row.update(test(self))
            self.history.append(row)
            extra = "".join(f"  {k} {v:.3g}" if isinstance(v, float) else f"  {k} {v}"
                            for k, v in row.items() if k.startswith("test_"))
            log(f"update {self.update:4d}  loss {loss_mean:.4f}  target mean {row['target_mean']:6.2f} max "
                f"{row['target_max']:6.1f}  legal {row['legal_mean']:.2f}  sync {self.target_updates:3d}{'*' if synced else ' '}"
                f"  walk {t_walk:4.1f}s data {t_data:4.1f}s total {row['seconds']:5.1f}s"
                f"{'  search nodes ' + str(info['search_nodes']) if info else ''}{extra}")
            if checkpoint is not None and self.update % cfg.checkpoint_every == 0:
                self.save(checkpoint)
            if snapshots and self.update in snapshots:
                self.save(snapshots[self.update])
                log(f"snapshot at update {self.update}: {snapshots[self.update]}")
            if time_limit is not None and time.time() - t_start > time_limit:
                log(f"stopped at the time limit after {self.update} updates")
                break
        if checkpoint is not None:
            self.save(checkpoint)

    # -- search ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def greedy(self, states: torch.Tensor, max_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Follow the legal move to the child of least value. Returns solved flags and moves made."""
        env = self.env
        s = states.clone()
        done = env.is_goal(s)
        steps = torch.zeros(s.shape[0], device=self.device)
        for _ in range(max_steps):
            if bool(done.all()):
                break
            act = torch.nonzero(~done).flatten()
            moves = env.resolve(s[act])
            rows, toks = torch.nonzero(moves >= 0, as_tuple=True)
            kids = env.apply(s[act][rows], moves[rows, toks])
            v = self.value(kids)
            best = torch.full((act.shape[0],), float("inf"), device=self.device)
            best.scatter_reduce_(0, rows, v, reduce="amin")
            pick = torch.full((act.shape[0],), -1, dtype=torch.long, device=self.device)
            is_best = v <= best[rows]
            pick[rows[is_best]] = torch.nonzero(is_best).flatten()      # one of the best children
            s[act] = kids[pick]
            steps[act] += 1
            done = env.is_goal(s)
        return done, steps

    @torch.no_grad()
    def beam(self, start: torch.Tensor, width: int, max_steps: int, weight: float = 0.6) -> list[int] | None:
        """Beam search from one state with f = weight * g + h over legal moves; duplicate states are merged.
        Returns the moves of a path to the goal, or None."""
        env = self.env
        s = start.reshape(1, -1).to(self.device)
        if bool(env.is_goal(s)[0]):
            return []
        g = torch.zeros(1, device=self.device)
        parents: list[torch.Tensor] = []                 # per step: each beam state's parent in the step before
        made: list[torch.Tensor] = []                    # ... and the move that made it

        def path(step_rows: int, last_move: int) -> list[int]:
            out, r = [last_move], step_rows
            for p, m in zip(reversed(parents), reversed(made)):
                out.append(int(m[r]))
                r = int(p[r])
            return out[::-1]

        for _ in range(max_steps):
            moves = env.resolve(s)
            rows, toks = torch.nonzero(moves >= 0, as_tuple=True)
            if rows.numel() == 0:
                return None
            mv = moves[rows, toks]
            kids = env.apply(s[rows], mv)
            goal = env.is_goal(kids)
            if bool(goal.any()):
                i = int(torch.nonzero(goal)[0])
                return path(int(rows[i]), int(mv[i]))
            key = torch.sort(kids, dim=1).values
            _, first = _unique_rows(key)
            kids, rows, mv = kids[first], rows[first], mv[first]
            f = weight * (g[rows] + 1) + self.value(kids)
            keep = torch.topk(f, min(width, f.shape[0]), largest=False).indices
            s, g = kids[keep], g[rows[keep]] + 1
            parents.append(rows[keep].cpu())
            made.append(mv[keep].cpu())
        return None

    # -- persistence -------------------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save({"net": self.net.state_dict(), "target": self.target.state_dict(), "opt": self.opt.state_dict(),
                    "cfg": asdict(self.cfg), "net_config": self.net.config, "itr": self.itr, "update": self.update,
                    "target_updates": self.target_updates, "since_sync": self.since_sync,
                    "target_is_zero": self.target_is_zero, "history": self.history}, tmp)
        tmp.replace(path)

    def load(self, path: str | Path) -> "MaskedDavi":
        data = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.net.load_state_dict(data["net"])
        self.target.load_state_dict(data["target"])
        self.opt.load_state_dict(data["opt"])
        self.itr, self.update = data["itr"], data["update"]
        self.target_updates, self.since_sync = data["target_updates"], data["since_sync"]
        self.target_is_zero = data["target_is_zero"]
        self.history = data["history"]
        return self


def _unique_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unique rows of an integer matrix and the index of the first occurrence of each."""
    uniq, inv = torch.unique(x, dim=0, return_inverse=True)
    first = torch.full((uniq.shape[0],), x.shape[0], dtype=torch.long, device=x.device)
    first.scatter_reduce_(0, inv, torch.arange(x.shape[0], device=x.device), reduce="amin")
    return uniq, first
