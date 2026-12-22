"""Puzzles as a whole-puzzle network meets them: where each comes from, and its own simulator to make scrambles and check
solutions with.

A source is a puzzle with a ladder, whose rungs give the actions and the phases (``deeprubik.whole.puzzle``). It comes from the
registry with a hand-written ladder, from an autopilot run's folder, from the cubing.js corpus, or it is a sliding puzzle.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from deeprubik.algebra.notation import Notation, PlainNotation
from deeprubik.io.geometry import Placement, compile_geometry, load_geometry
from deeprubik.ladder.acceptance import AcceptanceConfig, deep_scrambles
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.saved import load_ladder
from deeprubik.puzzles import tiles
from deeprubik.puzzles.registry import LadderChoice, find_ladder, get_puzzle
from deeprubik.sim.gather import GatherPuzzle
from deeprubik.sim.legality import GapLegality
from deeprubik.utils.paths import CORPUS
from deeprubik.whole.puzzle import WholePuzzle
from deeprubik.whole.tiles import build_whole


class PuzzleSource:
    """See the module docstring. ``rung_costs`` are the measured mean costs of its ladder's rungs, if they are known; ``mask``
    and ``penalty`` say which actions a state may take (``WholePuzzle``)."""

    def __init__(self, name: str, family: str, puzzle: GatherPuzzle, ladder: Ladder, placement: Placement | None = None,
                 notation: Notation | None = None, legality: GapLegality | None = None, rung_costs: Sequence[float] = (),
                 mask: str = "rung", penalty: float = 0.0) -> None:
        self.name, self.family, self.puzzle, self.ladder = name, family, puzzle, ladder
        self.placement = placement or Placement()
        self.notation = notation or PlainNotation(ladder.alg)
        self.rung_costs = tuple(float(c) for c in rung_costs)
        self.wp = WholePuzzle(ladder, mask=mask, penalty=penalty)
        self.wp.legality = legality

    # -- where puzzles come from -------------------------------------------------------------------------------------
    @classmethod
    def of(cls, choice: LadderChoice, family: str | None = None, radius: int = 7, mask: str = "rung",
           penalty: float = 0.0) -> PuzzleSource:
        """A registered puzzle with one of its hand-written ladders, or any puzzle with the ladder an automatic run made."""
        entry = choice.entry
        if choice.run is None:
            built = entry.ladder(choice.ladder, radius)
            costs = entry.rung_costs.get(choice.ladder or entry.default_ladder, ())
        else:
            built, costs = load_ladder(entry.build(), choice.run), ()
        return cls(entry.name, family or entry.name, built.model.puzzle, built, entry.placement(), entry.notation(built.alg),
                   rung_costs=costs, mask=mask, penalty=penalty)

    @classmethod
    def registered(cls, name: str, family: str | None = None, ladder: str | None = None) -> PuzzleSource:
        """A puzzle of ``deeprubik.puzzles.registry`` with one of its hand-written ladders."""
        return cls.of(LadderChoice(get_puzzle(name), ladder), family)

    @classmethod
    def registered_run(cls, name: str, family: str, run_dir: str | Path) -> PuzzleSource:
        """A registered puzzle with the ladder an automatic run made for it."""
        return cls.of(LadderChoice(get_puzzle(name), run=Path(run_dir)), family)

    @classmethod
    def corpus(cls, name: str, family: str, root: str | Path = CORPUS) -> PuzzleSource:
        """A puzzle of the cubing.js corpus (``pg/<name>.json``, after ``deeprubik.io.goal_lock``) with the ladder an automatic
        run made in ``ladders/<name>``."""
        root = Path(root)
        compiled = compile_geometry(load_geometry(root / "pg" / f"{name}.json"))
        return cls(name, family, compiled.puzzle, load_ladder(compiled.puzzle, root / "ladders" / name), compiled.placement())

    def mean_costs(self) -> tuple[float, ...]:
        """The mean cost of every rung, which a potential needs: the measured ones, or those of its exact tables; () if a rung
        has neither."""
        if self.rung_costs:
            return self.rung_costs
        means = [rung.info.get("mean_cost") for rung in self.ladder.rungs]
        return tuple(float(m) for m in means) if all(m is not None for m in means) else ()

    # -- its simulator -----------------------------------------------------------------------------------------------
    @property
    def metric(self) -> str:
        """What ``length`` counts solutions in."""
        return self.notation.metrics[0][0]

    def scrambles(self, seed: int, n: int, min_depth: int = 2000, max_depth: int = 5000) -> list[np.ndarray]:
        """``n`` visible states, each ``min_depth`` to ``max_depth`` random moves from the goal."""
        cfg = AcceptanceConfig(n_states=n, seed=seed, min_depth=min_depth, max_depth=max_depth)
        return [self.puzzle.apply_word(self.puzzle.goal, moves) for _depth, moves in deep_scrambles(cfg, self.puzzle)]

    def word(self, actions: Sequence[int]) -> tuple[int, ...]:
        """The single moves of a path of actions, turns merged where two actions meet."""
        alg = self.ladder.alg
        return alg.simplify(alg.concat(*[self.wp.actions.words[a] for a in actions]))

    def length(self, state: np.ndarray, word: Sequence[int]) -> int:
        """The length of a solution in ``metric``, replayed on the simulator. Raises if it does not solve the state."""
        if not np.array_equal(self.puzzle.apply_word(state, list(word)), self.puzzle.goal):
            raise AssertionError(f"{self.name}: a solution does not reach the goal on the simulator")
        return int(self.notation.lengths(word)[self.metric])

    def check(self, state: np.ndarray, actions: Sequence[int]) -> int:
        """``length`` of a path of actions."""
        return self.length(state, self.word(actions))


class TileSource(PuzzleSource):
    """The n x n sliding puzzle (``deeprubik.puzzles.tiles``): scrambled and replayed by legal slides, whose words are never
    simplified."""

    def __init__(self, n: int, family: str = "tiles") -> None:
        puzzle, self.gap, _model, ladder, wp = build_whole(n)
        super().__init__(f"tiles_{n * n - 1}", family, puzzle, ladder, Placement(tiles.frames(n), None, {}), legality=wp.legality)
        self.n = n

    def scrambles(self, seed: int, n: int, min_depth: int = 2000, max_depth: int = 5000) -> list[np.ndarray]:
        return tiles.scrambles(self.puzzle, self.gap, n, seed=seed, min_depth=min_depth, max_depth=max_depth)

    def word(self, actions: Sequence[int]) -> tuple[int, ...]:
        return tuple(int(self.wp.actions.words[a][0]) for a in actions)

    def length(self, state: np.ndarray, word: Sequence[int]) -> int:
        if not np.array_equal(tiles.replay(self.puzzle, self.gap, state, word), self.puzzle.goal):
            raise AssertionError(f"{self.name}: a solution does not reach the goal")
        return len(word)


def open_source(text: str, puzzle: str | None = None, radius: int = 7, mask: str = "rung", penalty: float = 0.0) -> PuzzleSource:
    """The puzzle and ladder a user names: ``tiles_8`` or ``tiles_15`` for a sliding puzzle, anything else as
    ``deeprubik.puzzles.registry.find_ladder`` reads it."""
    found = re.fullmatch(r"tiles_(\d+)", text)
    if found is None:
        return PuzzleSource.of(find_ladder(text, puzzle), radius=radius, mask=mask, penalty=penalty)
    n = math.isqrt(int(found[1]) + 1)
    if n * n != int(found[1]) + 1 or n < 2:
        raise KeyError(f"no sliding puzzle {text!r}: they are tiles_8, tiles_15, tiles_24, ...")
    return TileSource(n)
