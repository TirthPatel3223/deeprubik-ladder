"""What every search here shares: one copy per state, the states already expanded, and the way back along a path."""
from __future__ import annotations

from typing import NamedTuple

import torch

INF = float("inf")


class Solution(NamedTuple):
    """A path a search found: the moves from the start, and what they cost (plus what its goal is worth)."""
    moves: list[int]
    cost: float


def cheapest_copy(hashes: torch.Tensor, cost: torch.Tensor) -> torch.Tensor:
    """Indices of one row per distinct hash, the cheapest of its copies (the first of equals), in order of hash."""
    order = torch.argsort(cost, stable=True)
    order = order[torch.argsort(hashes[order], stable=True)]
    sorted_hashes = hashes[order]
    first = torch.ones(order.shape[0], dtype=torch.bool, device=hashes.device)
    first[1:] = sorted_hashes[1:] != sorted_hashes[:-1]
    return order[first]


class Expanded:
    """The states a search has expanded, by hash."""

    def __init__(self, hashes: torch.Tensor) -> None:
        self._sorted = torch.sort(hashes)[0]

    def holds(self, hashes: torch.Tensor) -> torch.Tensor:
        at = torch.searchsorted(self._sorted, hashes).clamp_(max=self._sorted.shape[0] - 1)
        return self._sorted[at] == hashes

    def add(self, hashes: torch.Tensor) -> None:
        self._sorted = torch.sort(torch.cat([self._sorted, hashes]))[0]


class Trail:
    """The parent and the move of every state kept at every step, to read a path back. Kept in CPU memory."""

    def __init__(self) -> None:
        self._parents: list[torch.Tensor] = []
        self._moves: list[torch.Tensor] = []

    def add(self, parents: torch.Tensor, moves: torch.Tensor) -> None:
        self._parents.append(parents.cpu())
        self._moves.append(moves.cpu())

    def path(self, step: int, row: int, last_move: int) -> list[int]:
        """The moves to a child made at ``step`` from beam row ``row`` by ``last_move``."""
        out = [last_move]
        for t in range(step - 1, -1, -1):
            out.append(int(self._moves[t][row]))
            row = int(self._parents[t][row])
        return out[::-1]


class Best:
    """The cheapest solution seen so far: where it was made, not yet the path itself."""

    def __init__(self) -> None:
        self.cost = INF
        self._where: tuple[int, int, int] | None = None

    @property
    def found(self) -> bool:
        return self._where is not None

    def offer(self, step: int, solved: torch.Tensor, cost: torch.Tensor, parents: torch.Tensor,
              moves: torch.Tensor) -> None:
        """Keep the cheapest of the ``solved`` children if it beats the best so far."""
        if not bool(solved.any()):
            return
        i = int(torch.argmin(torch.where(solved, cost, torch.full_like(cost, INF))))
        if float(cost[i]) < self.cost:
            self.cost = float(cost[i])
            self._where = (step, int(parents[i]), int(moves[i]))

    def solution(self, trail: Trail) -> Solution | None:
        return None if self._where is None else Solution(trail.path(*self._where), self.cost)


def lowest(score: torch.Tensor, k: int) -> torch.Tensor | None:
    """Indices of the ``k`` lowest scores, or None when there are no more than ``k``."""
    return torch.topk(score, k, largest=False).indices if score.shape[0] > k else None
