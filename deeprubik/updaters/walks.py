"""Random walks from the goal: where training states come from, and how long the walks must be."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from deeprubik.base.env import Env
from deeprubik.base.levers import lever


@dataclass
class WalkConfig:
    """The levers of walk states, shared by every updater that trains on them."""
    states_per_update: int = lever(400_000, "st", "training states made per update; more gives fresher, more varied "
                                                  "data and slower updates")
    walk_max: int = lever(30, "w", "longest random walk, in actions; must be long enough to mix the pieces, or the "
                                   "network's values flatten beyond it (the autopilot measures it)")
    walk_min: int = lever(5, "wmin", "longest walk at the start of a curriculum")
    walk_curriculum: float = lever(0.0, "cur", "minutes over which the longest walk grows from wmin to w, so values near "
                                               "the goal settle first; 0 is off")
    walkers: int = lever(0, "wk", "keep every state along this many walks of w moves instead of the last state of each "
                                  "walk: far cheaper where moves are slow to work out (bandaged puzzles); 0 is off")


@torch.no_grad()
def random_walk(env: Env, states: torch.Tensor, lengths: torch.Tensor, steps: int | None = None,
                gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``states`` after ``lengths[i]`` random moves each, never undoing the previous one, and what each walk cost.
    ``steps`` is the number of rounds to draw moves for (the longest length by default)."""
    n = states.shape[0]
    if steps is None:
        steps = int(lengths.max()) if n else 0
    cost = torch.zeros(n, device=env.device)
    last = torch.full((n,), -1, dtype=torch.long, device=env.device)
    for t in range(steps):
        move = env.random_moves(states, last, gen)
        go = (t < lengths) & (move >= 0)
        states = torch.where(go[:, None], env.step(states, move), states)
        cost += torch.where(go, env.move_costs(move.clamp(min=0)), torch.zeros_like(cost))
        last = torch.where(go, move, last)
    return states, cost


@torch.no_grad()
def walk_trails(env: Env, walkers: int, steps: int,
                gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Every state along ``walkers`` random walks of ``steps`` moves (walkers * steps rows, round by round), and the
    cost of each walk up to it."""
    states, cost = env.starts(walkers)
    last = torch.full((walkers,), -1, dtype=torch.long, device=env.device)
    all_states, all_costs = [], []
    for _ in range(steps):
        move = env.random_moves(states, last, gen)
        go = move >= 0
        states = env.step(states, move)                  # a blocked walk stays where it is
        cost = cost + torch.where(go, env.move_costs(move.clamp(min=0)), torch.zeros_like(cost))
        last = torch.where(go, move, last)
        all_states.append(states)
        all_costs.append(cost)
    return torch.cat(all_states), torch.cat(all_costs)


class WalkSampler:
    """Training states from random walks, with the curriculum's clock."""

    def __init__(self, env: Env, cfg: WalkConfig, gen: torch.Generator | None = None) -> None:
        self.env, self.cfg, self.gen = env, cfg, gen
        self.trained_seconds = 0.0                       # set by the trainer before every update

    def longest(self) -> int:
        """The longest walk at this point of training."""
        cfg = self.cfg
        if cfg.walk_curriculum <= 0:
            return cfg.walk_max
        first = min(cfg.walk_min, cfg.walk_max)
        done = min(1.0, self.trained_seconds / (60.0 * cfg.walk_curriculum))
        return int(round(first + (cfg.walk_max - first) * done))

    @torch.no_grad()
    def ends(self, n: int, longest: int | None = None, shortest: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """The end states of n walks of ``shortest`` .. ``longest`` moves (uniform), and an upper bound on each one's
        cost-to-go: the walk's cost plus what its start is worth, by walking back."""
        longest = self.longest() if longest is None else longest
        states, worth = self.env.starts(n)
        lengths = torch.randint(min(shortest, longest), longest + 1, (n,), device=self.env.device, generator=self.gen)
        states, cost = random_walk(self.env, states, lengths, steps=longest, gen=self.gen)
        return states, cost + worth

    @torch.no_grad()
    def update_states(self) -> tuple[torch.Tensor, torch.Tensor]:
        """One update's walk states and their upper bounds, by whichever way ``walkers`` chooses."""
        if self.cfg.walkers > 0:
            return walk_trails(self.env, self.cfg.walkers, self.longest(), self.gen)
        return self.ends(self.cfg.states_per_update)


@torch.no_grad()
def match_curve(env: Env, n_walks: int = 4096, max_len: int = 1000, seed: int | None = 0,
                slots: slice = slice(None)) -> np.ndarray:
    """Fraction of ``slots`` holding their goal value after 1 .. max_len random moves from the goal. ``seed`` None
    draws from torch's global generator."""
    gen = None if seed is None else torch.Generator(device=env.device).manual_seed(seed)
    states = env.goal_batch(n_walks)
    goal = states[0, slots].clone()
    last = torch.full((n_walks,), -1, dtype=torch.long, device=env.device)
    out = np.empty(max_len)
    for t in range(max_len):
        last = env.random_moves(states, last, gen)
        states = env.step(states, last)
        out[t] = float((states[:, slots] == goal).float().mean())
    return out


def mixing_length(curve: np.ndarray, tol: float = 0.02) -> int:
    """Walk length at which ``match_curve`` comes within ``tol`` (relative) of its well mixed value."""
    settled = float(curve[-max(1, len(curve) // 10):].mean())
    hit = np.flatnonzero(curve <= settled + tol * (1 - settled))
    return int(hit[0]) + 1 if len(hit) else len(curve)


def walk_for(mix: int, factor: float = 3.5, shortest: int = 10, longest: int = 400) -> int:
    """The longest training walk for an environment whose walks mix in ``mix`` moves. On the four rungs trained by hand 3.5 times
    gives 28, 38, 38 and 21, against the chosen 30, 30, 40 and 20."""
    return int(min(longest, max(shortest, math.ceil(factor * mix))))
