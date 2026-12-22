"""A bandaged puzzle's shape as an ``Env``: moves that are blocked in some states.

Legality comes from an oracle that works out, for a batch of states (``(B, n_pieces)``, the pose of every piece), the turn
each grip makes, or that it is blocked (for the Curvy and Skewby Copter Plus, the engine's own facts composed on the GPU:
``deeprubik/puzzles/curvy/oracle.py``, ``deeprubik/puzzles/skewby/oracle.py``). A blocked move is not a child: it is
neither a self-loop nor penalised (the user's rule, 2026-12-03). Every move costs 1 and can be undone.

A state is given to a network as a set of poses, and hashed as one, so which of two look-alike pieces sits where does not
matter.
"""
from __future__ import annotations

from typing import Protocol

import torch

from deeprubik.base.env import Encoding, Env, Expansion


class Oracle(Protocol):
    """What a bandaged puzzle must provide."""
    device: torch.device
    n_poses: int                      # poses a piece can have: the network's vocabulary
    n_pieces: int
    inverse: torch.Tensor             # the turn that undoes each turn

    def home(self, n: int) -> torch.Tensor: ...
    def resolve(self, states: torch.Tensor) -> torch.Tensor: ...
    def apply(self, states: torch.Tensor, moves: torch.Tensor) -> torch.Tensor: ...
    def is_goal(self, states: torch.Tensor) -> torch.Tensor: ...


class BlockedEnv(Env):
    can_block = True
    expand_chunk = 1 << 12             # working out which moves are possible takes far more memory than a table look-up

    def __init__(self, oracle: Oracle) -> None:
        self.oracle = oracle
        self.device = torch.device(oracle.device)
        self.encoding = Encoding(oracle.n_pieces, oracle.n_poses, one_hot=False)
        self.n_actions = int(oracle.resolve(oracle.home(1)).shape[1])
        self.costs = torch.ones(self.n_actions, device=self.device)
        random = torch.Generator().manual_seed(1234567)
        self._hash = torch.randint(-2 ** 62, 2 ** 62, (oracle.n_poses,), generator=random).to(self.device)

    def goal_batch(self, n: int) -> torch.Tensor:
        return self.oracle.home(n)

    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        return self.oracle.is_goal(states)

    def hash(self, states: torch.Tensor) -> torch.Tensor:
        return self._hash[states.long()].sum(dim=-1)

    def step(self, states: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        return self.oracle.apply(states, moves)

    def moves(self, states: torch.Tensor) -> torch.Tensor:
        return self.oracle.resolve(states)

    def move_costs(self, moves: torch.Tensor) -> torch.Tensor:
        return torch.ones(moves.shape, device=self.device)

    def expand(self, states: torch.Tensor) -> Expansion:
        moves = self.oracle.resolve(states)
        rows, actions = torch.nonzero(moves >= 0, as_tuple=True)
        made = moves[rows, actions]
        return Expansion(self.oracle.apply(states[rows], made), states.shape[0], self.costs, rows, actions, made)

    def random_moves(self, states: torch.Tensor, last: torch.Tensor,
                     gen: torch.Generator | None = None) -> torch.Tensor:
        """Uniform among the possible moves, undoing the last one only when nothing else is possible."""
        moves = self.oracle.resolve(states)
        legal = moves >= 0
        undo = legal & (moves == self.oracle.inverse[last.clamp(min=0)][:, None]) & (last >= 0)[:, None]
        choice = legal & ~undo
        choice = torch.where(choice.any(dim=1, keepdim=True), choice, legal)
        some = choice.any(dim=1)
        pick = torch.multinomial(choice.float() + (~some)[:, None].float(), 1, generator=gen).squeeze(1)
        return torch.where(some, moves[torch.arange(states.shape[0], device=self.device), pick], torch.full_like(last, -1))

    @property
    def reversible(self) -> bool:
        return True
