"""The puzzles a token network is distilled on, each with its ladder and its teacher."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from deeprubik.ladder.saved import DESIGN_FILE
from deeprubik.puzzles.registry import find_ladder
from deeprubik.tokens.tasks import DistilTask, Log, distil_task
from deeprubik.utils.paths import DATA
from deeprubik.whole.sources import PuzzleSource, TileSource


@dataclass(frozen=True)
class Lesson:
    """One puzzle to learn. ``walks_of``, ``network`` and ``budget`` are ``deeprubik.tokens.tasks.distil_task``'s."""
    source: Callable[[], PuzzleSource]
    walks_of: Path | None = None
    network: Path | None = None
    budget: float | None = None

    def task(self, device: str | torch.device | None = None, log: Log | None = None) -> DistilTask:
        return distil_task(self.source(), device, self.walks_of, self.network, budget=self.budget, log=log or (lambda _m: None))


def _corpus(name: str, family: str) -> Lesson:
    return Lesson(lambda: PuzzleSource.corpus(name, family))


LESSONS: dict[str, Lesson] = {
    "maltese": Lesson(lambda: PuzzleSource.registered("maltese", "gear"), DATA / "whole/maltese/distil_2000x4.best.pt",
                      budget=250.0),
    "davids_gear": Lesson(lambda: PuzzleSource.registered_run("davids_gear", "gear", DATA / "auto/davids_gear_cube/auto_r7")),
    "tangram_extreme": Lesson(lambda: PuzzleSource.registered("tangram_extreme", "shape-shifting")),
    "pg_5x5x5": _corpus("pg_5x5x5", "cube-face"),
    "pg_3x3x3": _corpus("pg_3x3x3", "cube-face"),
    "pg_2x2x2": _corpus("pg_2x2x2", "cube-face"),
    "pg_skewb": _corpus("pg_skewb", "cube-corner"),
    "pg_pyraminx": _corpus("pg_pyraminx", "tetrahedron-vertex"),
    "pg_helicopter": _corpus("pg_helicopter", "cube-edge"),
    "pg_little_chop": _corpus("pg_little_chop", "cube-edge"),
    "pg_pentultimate": _corpus("pg_pentultimate", "dodecahedron-face"),
    "tiles_8": Lesson(lambda: TileSource(3)),
    "tiles_15": Lesson(lambda: TileSource(4), network=DATA / "universal/teachers/tiles_15/teacher.best.pt"),
    "tangram_original": Lesson(lambda: PuzzleSource.registered("tangram_original", "shape-shifting")),
}

SETS = {
    "smoke": ["pg_2x2x2", "pg_skewb", "tiles_8"],
    "pilot": ["pg_2x2x2", "pg_skewb", "pg_pyraminx", "pg_3x3x3", "pg_helicopter", "tiles_8", "davids_gear", "tangram_extreme"],
    "full": ["maltese", "davids_gear", "tangram_extreme", "pg_5x5x5", "pg_3x3x3", "pg_2x2x2", "pg_skewb", "pg_pyraminx",
             "pg_helicopter", "pg_little_chop", "pg_pentultimate", "tiles_8", "tiles_15"],
    "holdout": ["tangram_original"],
}


def lesson(name: str) -> Lesson:
    """A puzzle of ``LESSONS``, or any puzzle of the collection with its shared ladder (docs/shared_ladders.md) for a teacher,
    once that is trained: ``4x4-mixup``, or ``maltese:shared`` where the plain name is another lesson."""
    if name in LESSONS:
        return LESSONS[name]
    try:
        choice = find_ladder(name)
        if choice.run is None or not (choice.run / DESIGN_FILE).exists():
            raise KeyError("no ladder was designed for it")
    except (KeyError, FileNotFoundError) as err:
        raise ValueError(f"unknown puzzle {name!r}: {err.args[0]}; the lessons are {', '.join(LESSONS)} and every puzzle of the "
                         f"collection that has a shared ladder, the sets {', '.join(SETS)}") from None
    return Lesson(lambda: PuzzleSource.of(choice))


def lesson_names(text: str) -> list[str]:
    """A comma-separated list of puzzles and sets, each puzzle once."""
    names: list[str] = []
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        for name in SETS.get(part, [part]):
            lesson(name)                                         # raises for one that is not known
            if name not in names:
                names.append(name)
    return names
