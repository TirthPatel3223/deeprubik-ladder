"""Solving a bandaged puzzle in two learned stages: its shape first, then the home-shape puzzle.

1. **Shape.** A search with the shape network over legal moves only, until every piece is in a home placement, in any
   twist (``python -m deeprubik train shape``).
2. **Home puzzle.** The home-shape state as sticker colours, solved by the ladder that ``python -m deeprubik auto``
   designed and trained for the home-shape puzzle.
3. **Expansion.** Each home-puzzle move is the physical word it stands for (single turns and loops).
4. **Shortening**, physically safe only: a turn followed by its exact inverse is dropped (the states around the pair are
   equal, so everything else stays legal).
5. **Replay.** The whole word is played from the scrambled state with every move checked by the oracle, and the end must
   show one colour per face.

A blocked move or a wrong end is an error, never a result.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deeprubik.heuristics import Heuristic, RungValue, load_heuristic
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.saved import load_ladder
from deeprubik.pathfinding.searches import BeamConfig, BeamSearch
from deeprubik.puzzles.bandaged import BandagedPuzzle

SHAPE_BEAM = BeamConfig(width=2000, weight=0.6, first=0, widen=5, max_width=50_000)      # 2,000, then 5 and 25 times that


class SolveError(RuntimeError):
    """The solver has no solution it can vouch for."""


def load_shape_network(puzzle: BandagedPuzzle, oracle: Any, path: str | Path | None = None) -> Heuristic:
    """The trained network of the shape stage (a value network by default), with the search it is solved with."""
    net = load_heuristic(puzzle.shape_env(oracle), path or puzzle.shape_checkpoint)
    if isinstance(net, RungValue):
        net.search = BeamSearch(SHAPE_BEAM)
    net.net.eval()
    return net


def load_home_ladder(puzzle: BandagedPuzzle, ladder_dir: str | Path | None = None,
                     log: Callable[[str], None] | None = None) -> tuple[Ladder, list[list[int]]]:
    """The trained ladder of the home-shape puzzle, from an auto run's ``ladder.json`` and ``rungs/``, and the physical
    word of each of its moves."""
    home, words, _meta = puzzle.load_home()
    return load_ladder(home, ladder_dir or puzzle.ladder_dir, log), words


def shorten(word: list[int], inverse: np.ndarray) -> list[int]:
    """Drop every turn that is followed by its exact inverse (repeatedly)."""
    out: list[int] = []
    for m in word:
        if out and int(inverse[out[-1]]) == m:
            out.pop()
        else:
            out.append(m)
    return out


def replay(oracle: Any, state: np.ndarray, word: list[int]) -> tuple[np.ndarray, int]:
    """Play a word with every move checked; returns the end state and the index of the first blocked move (-1)."""
    s = torch.as_tensor(np.asarray(state)[None], device=oracle.device).long()
    for k, m in enumerate(word):
        if not bool((oracle.resolve(s)[0] == m).any()):
            return s[0].cpu().numpy(), k
        s = oracle.apply(s, torch.as_tensor([m], device=oracle.device))
    return s[0].cpu().numpy(), -1


@dataclass
class HomeShapeSolution:
    word: list[int]
    shape_moves: int
    home_moves: int           # physical moves of the expanded home-puzzle solution, before shortening
    seconds: float
    per_rung: list[int]


class HomeShapeSolver:
    """``shape`` is the shape stage's network; without a ``ladder`` the solver stops at the home shape."""

    def __init__(self, puzzle: BandagedPuzzle, oracle: Any, shape: Heuristic, ladder: Ladder | None = None,
                 words: list[list[int]] | None = None) -> None:
        if ladder is not None and words is None:
            raise ValueError("a home ladder comes with the physical words of its moves")
        self.puzzle, self.oracle, self.shape, self.ladder, self.words = puzzle, oracle, shape, ladder, words
        self.stickers = puzzle.stickers(oracle)
        self.inverse = oracle.turn_inverse.cpu().numpy()

    @classmethod
    def load(cls, puzzle: BandagedPuzzle, shape: str | Path | None = None, ladder_dir: str | Path | None = None,
             shape_only: bool = False) -> HomeShapeSolver:
        """The puzzle's solver from its trained networks."""
        oracle = puzzle.load_oracle()
        ladder, words = (None, None) if shape_only else load_home_ladder(puzzle, ladder_dir)
        if ladder is not None and not ladder.ready():
            raise SolveError(f"the home ladder in {ladder_dir or puzzle.ladder_dir} is not trained yet")
        return cls(puzzle, oracle, load_shape_network(puzzle, oracle, shape), ladder, words)

    def _at_home_shape(self, state: np.ndarray) -> bool:
        return bool(self.oracle.is_home_shape(torch.as_tensor(state[None], device=self.oracle.device))[0])

    def solve(self, state: np.ndarray, shape_steps: int = 150, beam: int | None = None, weight: float | None = None,
              time_limit: float | None = None) -> HomeShapeSolution:
        """Solve a state (a pose per piece). ``beam`` and ``weight`` are the home ladder's; ``time_limit`` holds for both stages
        together, and ``SearchTimeout`` is raised when it has passed."""
        t0 = time.time()
        deadline = None if time_limit is None else t0 + time_limit
        state = np.asarray(state)
        walk = self.shape.solve(state, max_steps=shape_steps, deadline=deadline)
        if walk is None:
            raise SolveError("shape: no search reached the home shape")
        cube, blocked = replay(self.oracle, state, walk)
        if blocked >= 0 or not self._at_home_shape(cube):
            raise SolveError("shape: the walk does not replay to the home shape")
        if self.ladder is None or self.words is None:
            return HomeShapeSolution(walk, len(walk), 0, time.time() - t0, [len(walk)])
        colours = self.stickers.colours(cube[None])[0]
        left = None if deadline is None else max(0.0, deadline - time.time())
        inner, per_rung = self.ladder.solve(colours, beam=beam, weight=weight, time_limit=left)
        physical = [m for h in inner for m in self.words[h]]
        word = shorten(walk + physical, self.inverse)
        end, blocked = replay(self.oracle, state, word)
        if blocked >= 0:
            raise SolveError(f"replay: move {blocked} of the solution is blocked")
        if not self._at_home_shape(end) or not np.array_equal(self.stickers.colours(end[None])[0], self.stickers.goal):
            raise SolveError("replay: the solution does not end solved")
        return HomeShapeSolution(word, len(walk), len(physical), time.time() - t0, [len(walk), *(int(c) for c in per_rung)])
