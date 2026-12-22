"""A domain as the oracle of a ``BlockedEnv``, so that any network of the package can be trained on it::

    env = BlockedEnv(DomainOracle(get_domain("cuboid-3x3x5"), goal="shape"))
    RungValue(env, up=DaviConfig(walkers=8000, walk_max=50)).train(minutes=30)

``goal="shape"`` is the first rung of a shape-shifting puzzle (back to the solved shape, whatever the colours);
``goal="solved"`` is the whole puzzle. Legality comes from the NumPy rules; states move on the trainer's device.
"""
from __future__ import annotations

import numpy as np
import torch

from deeprubik.base.env import default_device
from deeprubik.puzzles.domains.base import UNKNOWN, Domain


class DomainOracle:
    def __init__(self, domain: Domain, goal: str = "solved", device: str | torch.device | None = None) -> None:
        if goal not in ("solved", "shape"):
            raise ValueError("goal is 'solved' or 'shape'")
        self.domain, self.goal = domain, goal
        self.device = torch.device(device or default_device())
        self.n_pieces, self.n_poses = domain.n_pieces, domain.n_poses
        self.inverse = torch.as_tensor(domain.inverse, device=self.device)
        self._dest = torch.as_tensor(domain.dest.astype(np.int64), device=self.device)
        self._home = torch.as_tensor(domain.home_state.astype(np.int64), device=self.device)
        self._moves = torch.arange(domain.num_moves, device=self.device)

    def home(self, n: int) -> torch.Tensor:
        return self._home[None].repeat(n, 1)

    def resolve(self, states: torch.Tensor) -> torch.Tensor:
        """(B, moves): the move itself where it is legal, -1 where it is blocked."""
        ok = torch.as_tensor(self.domain.legal(states.cpu().numpy()), device=self.device)
        return torch.where(ok, self._moves, -1)

    def apply(self, states: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        """The states after one legal move each (a negative move leaves the state as it is)."""
        out = torch.where(moves[:, None] >= 0, self._dest[states, moves.clamp(min=0)[:, None]], states)
        if self.domain._has_unknown and bool((out == UNKNOWN).any()):
            raise RuntimeError(f"{self.domain.name}: play reached a pose outside the table the network was built for")
        return out

    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        s = states.cpu().numpy()
        done = self.domain.is_solved(s) if self.goal == "solved" else self.domain.is_home_shape(s)
        return torch.as_tensor(done, device=self.device)
