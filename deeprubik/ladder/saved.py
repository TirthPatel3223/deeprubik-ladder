"""A ladder kept in a run folder: its design in ``ladder.json``, its tables and networks in ``rungs/``."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.structure import analyse
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.specs import RungSpec, specs_from_json, specs_to_json
from deeprubik.sim.gather import GatherPuzzle
from deeprubik.utils.fingerprint import puzzle_fingerprint

DESIGN_FILE = "ladder.json"
RUNGS_FOLDER = "rungs"


class WrongPuzzle(ValueError):
    """The ladder was designed for another puzzle."""


@dataclass
class LadderDesign:
    """The rungs of a ladder, and what they were designed for."""
    specs: list[RungSpec]
    radius: int = 7                            # of the ball of short words the rungs' macros come from
    source: str = ""                           # who designed it: auto, subgroup or registered:<name>
    puzzle: str = ""
    puzzle_fingerprint: str | None = None
    path: Path | None = field(default=None, compare=False)

    @classmethod
    def read(cls, path: str | Path) -> LadderDesign:
        """From a ``ladder.json``, or a run folder that has one. A bare list of rungs is also read."""
        path = Path(path)
        path = path / DESIGN_FILE if path.is_dir() else path
        saved = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(saved, list):
            saved = {"specs": saved}
        return cls(specs_from_json(saved["specs"]), int(saved.get("radius") or 7), saved.get("source", ""),
                   saved.get("puzzle", ""), saved.get("puzzle_fingerprint"), path)

    def write(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"puzzle": self.puzzle, "puzzle_fingerprint": self.puzzle_fingerprint, "source": self.source,
                                    "radius": self.radius, "specs": specs_to_json(self.specs)}, indent=1), encoding="utf-8")


def make_ladder(puzzle: GatherPuzzle, specs: list[RungSpec], cache_dir: str | Path | None, radius: int = 7,
                log: Callable[[str], None] | None = None, upto: int | None = None) -> Ladder:
    """A ladder with its rungs (the first ``upto``) built, or read from ``cache_dir``. It says nothing unless it is given a
    ``log``."""
    model = build_point_model(puzzle)
    return Ladder(model, analyse(model), specs, mitm_radius=radius, log=log or (lambda _m: None)).build(cache_dir, upto)


def load_ladder(puzzle: GatherPuzzle, run_dir: str | Path, log: Callable[[str], None] | None = None) -> Ladder:
    """The ladder that ``python -m deeprubik auto`` designed and trained in ``run_dir`` for this puzzle."""
    design = LadderDesign.read(run_dir)
    if design.puzzle_fingerprint not in (None, puzzle_fingerprint(puzzle)):
        raise WrongPuzzle(f"{design.path} was designed for another puzzle than {puzzle.name}")
    return make_ladder(puzzle, design.specs, Path(run_dir) / RUNGS_FOLDER, design.radius, log)
