"""Solvers that hold one network for the whole puzzle, as the acceptance test sees them.

They offer the parts of a ``Ladder`` that ``deeprubik.ladder.acceptance`` uses: ``ready``, ``fingerprint``, ``rungs`` (names only,
for the costs per phase) and ``solve``.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Protocol

import numpy as np
import torch

from deeprubik.base.search import RungFailure, SearchSchedule, SearchTimeout
from deeprubik.pathfinding.common import Solution
from deeprubik.pathfinding.searches import Guide
from deeprubik.utils.fingerprint import digest
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.search import PhasedBeamSearch
from deeprubik.whole.sources import PuzzleSource
from deeprubik.whole.value import WholeValue


class PhasedSolver(ABC):
    """Solves visible states of a puzzle by one search from the scramble to the goal."""
    name: str = "whole"

    def __init__(self, source: PuzzleSource) -> None:
        self.source, self.wp = source, source.wp
        self.rungs = [SimpleNamespace(spec=SimpleNamespace(name=p.name)) for p in self.wp.phases]

    def ready(self) -> bool:
        return True

    @abstractmethod
    def fingerprint(self) -> str:
        """What the answers depend on."""

    @abstractmethod
    def start(self, state: np.ndarray) -> torch.Tensor:
        """The search's state of a visible state; its first slots are the whole feature vector."""

    @abstractmethod
    def search(self, start: torch.Tensor, width: int | None, weight: float | None, deadline: float | None,
               schedule: SearchSchedule | None) -> Solution | None:
        """The network's search."""

    def cost_by_phase(self, vec: np.ndarray, actions: Sequence[int]) -> list[int]:
        """Cost spent in each phase along a path (the phase of the state each action was taken in)."""
        q = self.wp.quotient
        out = [0] * self.wp.n_phases
        now = np.asarray(vec, dtype=np.uint8)
        for a in actions:
            out[int(self.wp.phase_of(now)[0])] += int(q.costs[a])
            now = q.step(now[None], int(a))[0]
        return out

    def solve(self, state: np.ndarray, beam: int | None = None, weight: float | None = None, time_limit: float | None = None,
              schedule: SearchSchedule | None = None) -> tuple[tuple[int, ...], list[int]]:
        """The word of single moves (turns merged, as the ladder does) and the cost spent per phase. Raises ``RungFailure``."""
        deadline = None if time_limit is None else time.time() + time_limit
        start = self.start(state)
        try:
            found = self.search(start, beam, weight, deadline, schedule)
        except SearchTimeout:
            raise RungFailure(self.name, "timeout", "out of time before a solution was found") from None
        if found is None:
            raise RungFailure(self.name, "search_exhausted", "search found no solution")
        return self.source.word(found.moves), self.cost_by_phase(start[:self.wp.quotient.n_slots].cpu().numpy(), found.moves)


class WholeGuide(Guide, Protocol):
    """Values of whole states that know what they were made for: a trained network, or a teacher."""
    env: PhasedEnv
    fingerprint: str | None


class WholeSolver(PhasedSolver):
    """``search`` and ``max_steps`` are the network's own unless they are given (a teacher has none)."""

    def __init__(self, source: PuzzleSource, guide: WholeGuide, search: PhasedBeamSearch | None = None,
                 max_steps: int | None = None) -> None:
        super().__init__(source)
        self.guide = guide
        if search is None or max_steps is None:
            if not isinstance(guide, WholeValue):
                raise ValueError("a teacher is searched as it is told: give the search and its most steps")
            search, max_steps = search or guide.search, max_steps or guide.max_steps
        self.beam, self.max_steps = search, max_steps

    def fingerprint(self) -> str:
        trained = (self.guide.update, self.guide.itr) if isinstance(self.guide, WholeValue) else ()
        return digest("whole-solver", self.guide.fingerprint, *trained)

    def start(self, state: np.ndarray) -> torch.Tensor:
        vec = self.wp.project(self.source.ladder.structure.decode(state))
        return torch.as_tensor(np.asarray(vec), dtype=torch.uint8, device=self.guide.env.device)

    def search(self, start: torch.Tensor, width: int | None, weight: float | None, deadline: float | None,
               schedule: SearchSchedule | None) -> Solution | None:
        return self.beam.solve(self.guide, start, self.max_steps, width=width, weight=weight, deadline=deadline,
                               schedule=schedule)
