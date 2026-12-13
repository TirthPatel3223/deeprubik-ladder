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

    def value(self, states: torch.Tensor) -> torch.Tensor:
        v = evaluate(self.net, states, self.cfg.amp).clamp_(min=0)
        return torch.where(self.env.is_goal(states), torch.zeros_like(v), v)

    # -- training ------------------------------------------------------------------------------------------
    def train(self, max_updates: int, log: Callable[[str], None] | None = None, checkpoint: str | Path | None = None,
              time_limit: float | None = None, test: Callable[["MaskedDavi"], dict] | None = None) -> None:
        cfg = self.cfg
        log = log or (lambda m: print(m, flush=True))
        use_amp = cfg.amp and self.device.type == "cuda"
        t_start = time.time()
        while self.update < max_updates:
            t0 = time.time()
            states, walk_cost = self.walks(cfg.walkers, cfg.walk_max)
            t_walk = time.time() - t0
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
                       seconds=time.time() - t0, elapsed=time.time() - t_start)
            if test is not None and (self.update % cfg.test_every == 0 or self.update == max_updates):
                row.update(test(self))
            self.history.append(row)
            extra = "".join(f"  {k} {v:.3g}" if isinstance(v, float) else f"  {k} {v}"
                            for k, v in row.items() if k.startswith("test_"))
            log(f"update {self.update:4d}  loss {loss_mean:.4f}  target mean {row['target_mean']:6.2f} max "
                f"{row['target_max']:6.1f}  legal {row['legal_mean']:.2f}  sync {self.target_updates:3d}{'*' if synced else ' '}"
                f"  walk {t_walk:4.1f}s data {t_data:4.1f}s total {row['seconds']:5.1f}s{extra}")
            if checkpoint is not None and self.update % cfg.checkpoint_every == 0:
                self.save(checkpoint)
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
