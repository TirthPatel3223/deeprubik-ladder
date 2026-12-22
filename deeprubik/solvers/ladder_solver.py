"""A puzzle with a built ladder, ready to solve and to be tested, however it was given.

    solver = LadderSolver.open("maltese:learned")                          # a registered ladder
    solver = LadderSolver.open("data/auto/tangram_cube/auto_r7")           # a run folder of ``python -m deeprubik auto``
    solved = solver.solve(state)                                           # replayed on the simulator before it is returned

A puzzle whose moves can be blocked has two parts: the shape graph brings a state to the home shape, and the ladder solves the
home-shape puzzle (``deeprubik/algebra/groupoid.py``). ``puzzle`` is always the real one.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deeprubik.algebra.groupoid import FrontEnd, prepare
from deeprubik.algebra.notation import Notation, PartialNotation
from deeprubik.base.search import RungFailure, SearchSchedule
from deeprubik.export.onnx import int8_path
from deeprubik.export.ort import OrtNetwork
from deeprubik.heuristics import RungQV, load_heuristic
from deeprubik.ladder.acceptance import AcceptanceConfig, deep_scrambles
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.saved import RUNGS_FOLDER, LadderDesign, WrongPuzzle, make_ladder
from deeprubik.pathfinding.searches import QBeamConfig, QBeamSearch
from deeprubik.puzzles.registry import LadderChoice, PuzzleEntry, find_ladder
from deeprubik.sim.gather import GatherPuzzle
from deeprubik.solvers.evaluate import Answer
from deeprubik.utils.fingerprint import puzzle_fingerprint
from deeprubik.utils.paths import DATA


@dataclass(frozen=True)
class Solved:
    """A solution that was replayed on the simulator. ``stages`` is the cost of each part, before turns are merged across them."""
    word: tuple[int, ...]
    stages: list[int]
    seconds: float


class LadderSolver:
    def __init__(self, entry: PuzzleEntry, puzzle: GatherPuzzle, ladder: Ladder, label: str, folder: Path,
                 front: FrontEnd | None = None) -> None:
        self.entry, self.puzzle, self.ladder, self.label, self.folder, self.front = entry, puzzle, ladder, label, folder, front
        self.engine = ladder if front is None else front.solver(ladder)
        self.notation: Notation | PartialNotation = (entry.notation(ladder.alg) if front is None else PartialNotation(puzzle))

    @classmethod
    def open(cls, which: str | LadderChoice, radius: int | None = None, cache: str | Path | None = None,
             build_log: Callable[[str], None] | None = None, log: Callable[[str], None] | None = None,
             upto: int | None = None) -> LadderSolver:
        """``which`` as ``deeprubik.puzzles.registry.find_ladder`` reads it. ``radius`` is for a registered ladder; a run
        knows its own. What is not built yet is built, into ``cache`` or where such a ladder is kept; only the first ``upto``
        rungs, if that is given."""
        choice = find_ladder(which, log=log) if isinstance(which, str) else which
        entry, folder = choice.entry, choice.run
        front_dir = (DATA / "auto" / entry.name if folder is None else folder.parent) / "front"
        full, puzzle, front = prepare(entry, cache_dir=front_dir, log=log)
        if folder is None:
            name, radius = choice.ladder or entry.default_ladder, 7 if radius is None else radius
            known = entry.ladders()
            if name not in known:
                raise KeyError(f"{entry.title} has no ladder {name!r} (it has {', '.join(sorted(known)) or 'none'}): give the "
                               "run folder of one that was designed automatically")
            specs, label = known[name], f"{name}_r{radius}"
            home, rungs = entry.cache_dir(name, radius), entry.cache_dir(name, radius)
        else:
            design = LadderDesign.read(folder)
            if design.puzzle_fingerprint not in (None, puzzle_fingerprint(puzzle)):
                raise WrongPuzzle(f"{design.path} was designed for another puzzle than {entry.title}")
            if radius not in (None, design.radius):              # the cache would not match it, and every rung be built again
                raise ValueError(f"the ladder in {design.path} was built with radius {design.radius}, not {radius}")
            specs, radius, label = design.specs, design.radius, folder.name
            home, rungs = folder, folder / RUNGS_FOLDER
        built = make_ladder(puzzle, specs, rungs if cache is None else cache, radius, build_log, upto)
        return cls(entry, full, built, label, home, front)

    # -- what it is made of ------------------------------------------------------------------------------------------
    @property
    def rung_names(self) -> list[str]:
        return [r.spec.name for r in self.ladder.rungs]

    @property
    def stage_names(self) -> list[str]:
        """What ``Solved.stages`` counts."""
        return [r.spec.name for r in self.engine.rungs]

    @property
    def metric(self) -> str:
        return self.notation.metrics[0][0]

    def rung(self, name: str) -> int:
        return rung_number(self.ladder, name)

    def untrained(self) -> list[str]:
        return [r.spec.name for r in self.ladder.rungs if r.table is None and r.heuristic is None]

    def require_ready(self) -> LadderSolver:
        if not self.ladder.ready():
            raise NotTrained(f"the ladder {self.label} is not complete; untrained rungs: {', '.join(self.untrained())}")
        return self

    # -- solving -----------------------------------------------------------------------------------------------------
    def scrambles(self, n: int, seed: int = 0, length: int | None = None) -> list[list[int]]:
        """Random words of ``length`` moves (by default the puzzle's own scramble length)."""
        length = length or self.entry.scramble_len
        if self.front is not None:                                           # its moves can be blocked: only possible ones
            return [w for _d, w in deep_scrambles(AcceptanceConfig(n, length, length, seed), self.puzzle)]
        rng = np.random.default_rng(seed)
        return [rng.integers(0, self.puzzle.num_moves, size=length).tolist() for _ in range(n)]

    def scrambled(self, word: Sequence[int]) -> np.ndarray:
        return self.puzzle.apply_word(self.puzzle.goal, list(word))

    def solve(self, state: np.ndarray, beam: int | None = None, weight: float | None = None, time_limit: float | None = None,
              schedule: SearchSchedule | None = None) -> Solved:
        """Solve a state and replay the solution. Raises ``RungFailure`` when there is none, and ``AssertionError`` when a
        solution does not solve the state, which is a bug, never a result."""
        began = time.time()
        word, stages = self.engine.solve(state, beam=beam, weight=weight, time_limit=time_limit, schedule=schedule)
        seconds = time.time() - began
        if not np.array_equal(self.puzzle.apply_word(state, list(word)), self.puzzle.goal):
            raise AssertionError("the solution does not solve the state on the reference simulator")
        return Solved(tuple(word), [int(c) for c in stages], seconds)

    def answer(self, state: np.ndarray, **search: Any) -> Answer:
        """``solve`` for ``deeprubik.solvers.evaluate``: the length in the puzzle's first metric."""
        solved = self.solve(state, **search)
        return Answer(int(self.notation.lengths(solved.word)[self.metric]), solved.stages)

    def use_network(self, rung: str, path: str | Path, search: QBeamConfig | None = None) -> RungQV:
        return use_network(self.ladder, rung, path, search)


def rung_number(ladder: Ladder, name: str) -> int:
    """The number of a rung, given by name or by number."""
    names = [r.spec.name for r in ladder.rungs]
    if name in names:
        return names.index(name)
    if name.isdigit() and int(name) < len(names):
        return int(name)
    raise KeyError(f"no rung {name!r} in this ladder; it has {', '.join(names)}")


def use_network(ladder: Ladder, rung: str, path: str | Path, search: QBeamConfig | None = None) -> RungQV:
    """Solve a rung with another Q-and-V network than the ladder's own, for this ladder object only."""
    index = rung_number(ladder, rung)
    network = load_heuristic(ladder.rung_env(index), path)
    if not isinstance(network, RungQV):
        raise TypeError(f"{path} is a {network.kind} network; a rung is given another one here to be solved with Q and V")
    if search is not None:
        network.search = QBeamSearch(search)
    ladder.rungs[index].heuristic = network
    return network


class NotTrained(RungFailure):
    """A ladder without all its networks was asked to solve."""

    def __init__(self, message: str) -> None:
        super().__init__("", "untrained", message)


def as_browser(network: RungQV, checkpoint: str | Path, int8: bool = False, threads: int = 4,
               folder: str | Path | None = None) -> OrtNetwork:
    """Evaluate a network as a browser does, from the ONNX file ``python -m deeprubik export`` wrote for its checkpoint."""
    checkpoint = Path(checkpoint)
    file = Path(folder or checkpoint.parent / "onnx") / f"{checkpoint.stem}.onnx"
    network.backend = OrtNetwork(int8_path(file) if int8 else file, threads)
    return network.backend
