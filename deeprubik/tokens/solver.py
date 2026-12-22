"""The solver that uses a token network, as the acceptance test sees it."""
from __future__ import annotations

import numpy as np
import torch

from deeprubik.base.search import SearchSchedule
from deeprubik.pathfinding.common import Solution
from deeprubik.tokens.value import TokenValue
from deeprubik.utils.fingerprint import digest
from deeprubik.whole.search import PhasedBeamSearch
from deeprubik.whole.solver import PhasedSolver
from deeprubik.whole.sources import PuzzleSource


class TokenSolver(PhasedSolver):
    name = "tokens"

    def __init__(self, source: PuzzleSource, value: TokenValue, search: PhasedBeamSearch | None = None,
                 max_steps: int = 400) -> None:
        super().__init__(source)
        self.value, self.max_steps = value, max_steps
        self.beam = search or PhasedBeamSearch()

    def fingerprint(self) -> str:
        return digest("token-solver", self.wp.fingerprint(), self.beam.cfg.rerank,
                      float(sum(p.detach().float().sum() for p in self.value.net.parameters())))

    def start(self, state: np.ndarray) -> torch.Tensor:
        return self.value.env.from_visible(state)

    def search(self, start: torch.Tensor, width: int | None, weight: float | None, deadline: float | None,
               schedule: SearchSchedule | None) -> Solution | None:
        return self.beam.solve(self.value, start, self.max_steps, width=width, weight=weight, deadline=deadline,
                               schedule=schedule)
