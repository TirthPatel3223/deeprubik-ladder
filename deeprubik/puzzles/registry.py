"""Every puzzle the commands know: its move tables, ladders, notation and defaults.

    from deeprubik.puzzles.registry import get_puzzle
    entry = get_puzzle("tangram_extreme")
    puzzle = entry.build()
    specs = entry.ladders()["learned"]

A puzzle can also be given as a file, with no code (``open_puzzle``): its ladder is then designed automatically by
``python -m deeprubik auto``. A run folder remembers where its puzzle came from (``source.json``). ``find_ladder`` reads what a
user types to name a puzzle together with a ladder.

To add a puzzle permanently, write its ``GatherPuzzle`` (by hand, like the Maltese Gear Cube, or compiled
from a 3D model with ``deeprubik/io/geometry.py``, like the Tangram Cube) and, optionally, hand-written ladders, then
add an entry here.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from deeprubik.algebra.notation import Notation, PartialNotation, PlainNotation, face_turns, steps, turns
from deeprubik.algebra.words import WordAlgebra
from deeprubik.io.engine import load_engine
from deeprubik.io.geometry import Placement, compile_geometry, load_geometry, rigid_axes
from deeprubik.io.tables import load_geometry_puzzle, load_tables
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.saved import DESIGN_FILE, LadderDesign, make_ladder
from deeprubik.puzzles.series import Series
from deeprubik.puzzles.solved_shape import FOLDER as COLLECTION
from deeprubik.puzzles.solved_shape import SolvedShape, is_solved_shape
from deeprubik.sim.gather import GatherPuzzle
from deeprubik.sim.partial import PartialPuzzle
from deeprubik.utils.paths import CORPUS, DATA, ROOT

LADDER_ROOT = DATA / "ladders"
SOURCE_FILE = "source.json"
SERIES = re.compile(r"(cube|minx)-([2-9]|[1-9][0-9]+)")          # cubes and minxes of any order
SOURCES = {"puzzle": "a registered puzzle", "tables": "gather tables, .npz or .json (deeprubik/io/tables.py)",
           "geometry": "a 3D model, puzzle-geometry/1 JSON (deeprubik/io/geometry.py)",
           "engine": "an export of its app's engine, puzzle-engine/1 folder (deeprubik/io/engine.py)",
           "solved": "the solved shape of a puzzle of the collection, .npz (deeprubik/puzzles/solved_shape.py)",
           "series": "a cube or dodecahedral puzzle by its order, cube-7 or minx-9 (deeprubik/puzzles/series.py)"}


@dataclass(frozen=True)
class PuzzleEntry:
    name: str
    title: str
    build: Callable[[], GatherPuzzle]
    ladders: Callable[[], dict]                   # ladder name -> list of RungSpec (imported lazily)
    notation: Callable[[WordAlgebra], Notation]
    default_ladder: str = "learned"
    scramble_len: int = 200
    legacy_cache: bool = False                    # caches directly under data/ladders/ (the Maltese runs)
    geometry_variant: str | None = None           # Tangram: the variant in the 3D model's notation
    placement: Callable[[], Placement] = Placement          # where its coordinates are in space, if it has a 3D model
    rung_costs: Mapping[str, tuple[float, ...]] = field(default_factory=dict)     # ladder name -> measured mean cost per rung
    source: Mapping[str, str] = field(default_factory=dict)      # one of SOURCES -> where; empty for a registered puzzle

    def write_source(self, folder: str | Path) -> None:
        """Note in a run folder where the puzzle came from, so that ``entry_of_run`` finds it again."""
        text = json.dumps(dict(self.source) or {"puzzle": self.name}, indent=1)
        (Path(folder) / SOURCE_FILE).write_text(text, encoding="utf-8")

    def cache_dir(self, ladder: str, radius: int) -> Path:
        leaf = f"{ladder}_r{radius}"
        return LADDER_ROOT / leaf if self.legacy_cache else LADDER_ROOT / self.name / leaf

    def ladder(self, name: str | None = None, radius: int = 7, log: Callable[[str], None] | None = None) -> Ladder:
        """One of its hand-written ladders, built or read from its cache."""
        name = name or self.default_ladder
        known = self.ladders()
        if name not in known:
            raise KeyError(f"{self.title} has no ladder {name!r}; it has {sorted(known) or 'none'}")
        return make_ladder(self.build(), known[name], self.cache_dir(name, radius), radius, log)


_MALTESE_LEGEND = ("`U`, `L`, `F` are clockwise quarter turns and `'` means counter-clockwise. A number repeats "
                   "the turn, so `U4` is four quarter turns of U and `L'3` is three counter-clockwise quarter "
                   "turns of L.")

_FLIPS = "`F`, `R` and `L` are 180° flips about three edges; each is its own inverse."

_TANGRAM_LEGENDS = {
    "extreme": ("`U` and `D` turn the top and bottom corner layers 60° clockwise, as seen from that corner, and `'` "
                "means anticlockwise. A number repeats the turn, so `U3` is a half turn and `U2'` is 120° "
                "anticlockwise. " + _FLIPS + " This is the notation of the puzzle's simulator."),
    "original": ("`U` and `D` turn the top and bottom corner layers 120° clockwise, as seen from that corner, and "
                 "`'` means anticlockwise. " + _FLIPS + " This is the notation of the puzzle's simulator."),
}


def _maltese_notation(alg: WordAlgebra) -> Notation:
    return Notation(alg, prime_then_count=True, metrics=[("quarter turns", steps), ("face turns", face_turns)],
                    legend=_MALTESE_LEGEND)


def _tangram_notation(variant: str) -> Callable[[WordAlgebra], Notation]:
    def notation(alg: WordAlgebra) -> Notation:
        return Notation(alg, prime_then_count=False, metrics=[("steps", steps), ("turns", turns)],
                        legend=_TANGRAM_LEGENDS[variant])
    return notation


def _maltese_build() -> GatherPuzzle:
    from deeprubik.puzzles.maltese_gear.puzzle import build_maltese_gear_puzzle
    return build_maltese_gear_puzzle()


def _maltese_ladders() -> dict:
    from deeprubik.puzzles.maltese_gear.ladder import LADDERS
    return LADDERS


def _maltese_placement() -> Placement:
    from deeprubik.puzzles.maltese_gear.geometry import maltese_placement
    return maltese_placement()


def _davids_gear_build() -> GatherPuzzle:
    from deeprubik.puzzles.davids_gear.puzzle import build_davids_gear
    return build_davids_gear()


def _davids_gear_placement() -> Placement:
    from deeprubik.puzzles.davids_gear.puzzle import davids_gear_placement
    return davids_gear_placement()


def _toy_build() -> GatherPuzzle:
    from deeprubik.puzzles.toy.two_face_corners import build_two_face_corners
    return build_two_face_corners()


def _toy_ladders() -> dict:
    from deeprubik.puzzles.toy.two_face_corners import LADDER
    return {"table": LADDER}


def _tangram_build(variant: str) -> Callable[[], GatherPuzzle]:
    def build() -> GatherPuzzle:
        from deeprubik.puzzles.tangram.puzzle import build_tangram_puzzle
        return build_tangram_puzzle(variant)
    return build


def _tangram_placement(variant: str) -> Callable[[], Placement]:
    def placement() -> Placement:
        from deeprubik.puzzles.tangram.puzzle import tangram_placement
        return tangram_placement(variant)
    return placement


def _tangram_ladders(variant: str) -> Callable[[], dict]:
    def ladders() -> dict:
        from deeprubik.puzzles.tangram import ladder
        return ladder.LADDERS if variant == "extreme" else ladder.ORIGINAL_LADDERS
    return ladders


def _curvy_build(name: str) -> Callable[[], GatherPuzzle]:
    """A jumbling puzzle compiled from the 3D model's shape-graph export (``deeprubik/puzzles/curvy/puzzle.py``). Raises
    ``deeprubik.io.partial.ExportMissing`` when the export is not on this machine."""
    def build():
        from deeprubik.puzzles.curvy.puzzle import build_curvy_puzzle
        return build_curvy_puzzle(name)
    return build


def _curvy_notation(name: str) -> Callable[[WordAlgebra], Notation]:
    """Moves written as made, by the simulator's tokens; the word algebra it is given is ignored (it belongs to
    the home-shape puzzle the solver works on, not to the physical moves)."""
    def notation(_alg: WordAlgebra | None = None) -> Notation:
        from deeprubik.puzzles.curvy.puzzle import NOTATION_LEGEND, build_curvy_puzzle
        return PartialNotation(build_curvy_puzzle(name), legend=NOTATION_LEGEND)
    return notation


def _curvy_plus_home_build() -> GatherPuzzle:
    """The Curvy Copter Plus's home-shape puzzle (``deeprubik/puzzles/curvy/plus_home.py``): the cube-shape states, with the
    half turns and the jumbling loops found from a ball of shapes as its moves, each costing its physical word.
    Its shape stage is learned (``python -m deeprubik train shape``); ``deeprubik/solvers/home_shape.py`` joins the two."""
    from deeprubik.puzzles.curvy.plus_home import load_home_puzzle
    return load_home_puzzle()[0]


def _skewby_plus_home_build() -> GatherPuzzle:
    """The MF8 Skewby Copter Plus's home-shape puzzle (``deeprubik/puzzles/skewby/home.py``): the cube-shape states, with the half
    turns, the skewb thirds and the jumbling loops found from a ball of shapes as its moves, each costing its word."""
    from deeprubik.puzzles.skewby.home import load_home_puzzle
    return load_home_puzzle()[0]


PUZZLES: dict[str, PuzzleEntry] = {
    "maltese": PuzzleEntry("maltese", "Maltese Gear Cube", _maltese_build, _maltese_ladders, _maltese_notation,
                           legacy_cache=True, placement=_maltese_placement,
                           rung_costs={"learned": (10.7, 27.5, 49.2, 86.9, 249.2)}),
    "tangram_extreme": PuzzleEntry("tangram_extreme", "Tangram Cube Extreme", _tangram_build("extreme"),
                                   _tangram_ladders("extreme"), _tangram_notation("extreme"),
                                   geometry_variant="extreme", placement=_tangram_placement("extreme"),
                                   rung_costs={"learned": (7.7, 47.4, 40.5)}),
    "tangram_original": PuzzleEntry("tangram_original", "Tangram Cube", _tangram_build("original"),
                                    _tangram_ladders("original"), _tangram_notation("original"), default_ladder="table",
                                    scramble_len=100, geometry_variant="original",
                                    placement=_tangram_placement("original")),
    "davids_gear": PuzzleEntry("davids_gear", "David's Gear Cube", _davids_gear_build, lambda: {}, PlainNotation,
                               default_ladder="auto", placement=_davids_gear_placement),
    "toy": PuzzleEntry("toy", "two-face corners (test puzzle)", _toy_build, _toy_ladders, _maltese_notation,
                       default_ladder="table", scramble_len=50),
    # jumbling puzzles: no hand-made ladder, the pipeline designs one (python -m deeprubik auto)
    "curvy_copter": PuzzleEntry("curvy_copter", "Curvy Copter", _curvy_build("curvy_copter"), lambda: {},
                                _curvy_notation("curvy_copter"), default_ladder="auto"),
    "curvy_copter_plus": PuzzleEntry("curvy_copter_plus", "Curvy Copter Plus", _curvy_build("curvy_copter_plus"),
                                     lambda: {}, _curvy_notation("curvy_copter_plus"), default_ladder="auto"),
    "curvy_copter_plus_home": PuzzleEntry("curvy_copter_plus_home", "Curvy Copter Plus, cube-shape states",
                                          _curvy_plus_home_build, lambda: {}, PlainNotation, default_ladder="auto"),
    "skewby_copter_plus_home": PuzzleEntry("skewby_copter_plus_home", "MF8 Skewby Copter Plus, cube-shape states",
                                           _skewby_plus_home_build, lambda: {}, PlainNotation, default_ladder="auto"),
}


def get_puzzle(name: str) -> PuzzleEntry:
    try:
        return PUZZLES[name]
    except KeyError:
        raise KeyError(f"unknown puzzle {name!r}; known puzzles: {', '.join(PUZZLES)}") from None


def file_entry(puzzle: GatherPuzzle, title: str | None = None, source: Mapping[str, str] | None = None,
               placement: Callable[[], Placement] = Placement) -> PuzzleEntry:
    """An entry for a puzzle read from a file: no hand-written ladders, notation by move name.

    A bandaged or jumbling puzzle (``deeprubik/sim/partial.py``) gets ``PartialNotation``, which writes moves as
    made; its ``notation`` ignores the word algebra it is given (that algebra belongs to the home-shape
    puzzle the solver works on, not to the physical moves)."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", puzzle.name).strip("_.") or "puzzle"
    if isinstance(puzzle, PartialPuzzle):
        def notation(_alg: WordAlgebra | None = None) -> Notation:
            return PartialNotation(puzzle)
    else:
        notation = PlainNotation
    return PuzzleEntry(name=name, title=title or puzzle.name, build=lambda: puzzle, ladders=lambda: {},
                       notation=notation, default_ladder="auto", source=source or {}, placement=placement)


def _series_ladders(name: str) -> dict:
    from deeprubik.ladder.series import ladder_of
    shape, _, n = name.partition("-")
    out = {"series": ladder_of(shape, int(n))}
    try:
        out["series_split"] = ladder_of(shape, int(n), split=True)
    except FileNotFoundError:                                    # the fallback is designed only when it is needed
        pass
    return out


def _series_entry(name: str) -> PuzzleEntry:
    """``cube-7`` or ``minx-9``: a cube or dodecahedral puzzle of any order (deeprubik/puzzles/series.py)."""
    shape, _, n = name.partition("-")
    s = Series(shape, int(n))
    puzzle, stickers = s.puzzle()
    known = {("minx", 2): "Kilominx", ("minx", 3): "Megaminx", ("minx", 4): "Master Kilominx", ("minx", 5): "Gigaminx",
             ("minx", 7): "Teraminx", ("minx", 9): "Petaminx"}.get((shape, int(n)))
    title = "x".join([n] * 3) if shape == "cube" else known or f"minx of order {n}"
    frames = np.concatenate([s.points[stickers], s.faces[s.face[stickers]]], axis=1)
    entry = file_entry(puzzle, title=title, source={"series": name}, placement=lambda: Placement(frames))
    return replace(entry, ladders=lambda: _series_ladders(name), default_ladder="series")


def source_kind(path: Path) -> str:
    """Which of ``SOURCES`` a file or folder is."""
    if path.is_dir():
        if (path / "header.json").exists():
            return "engine"
        raise ValueError(f"{path} is no puzzle: an engine export has a header.json")
    if path.suffix != ".json":
        return "solved" if is_solved_shape(path) else "tables"
    return "geometry" if '"puzzle-geometry/' in path.read_text(encoding="utf-8") else "tables"


def open_puzzle(text: str, kind: str | None = None, log: Callable[[str], None] | None = None) -> PuzzleEntry:
    """A puzzle by its registered name, by its order (``cube-7``, ``minx-9``), by its name in the corpus (``pg_3x3x3``) or
    in the collection (``4x4-mixup``: the states of its solved shape), or from a file or folder of one of the kinds in
    ``SOURCES``, which is looked for in the current folder and then in the project's."""
    log = log or (lambda _m: None)
    if text in PUZZLES and kind in (None, "puzzle"):
        return PUZZLES[text]
    if SERIES.fullmatch(text) and kind in (None, "series"):
        return _series_entry(text)
    path = next((p for p in (Path(text), ROOT / text, CORPUS / "pg" / f"{text}.json", COLLECTION / f"{text}.npz") if p.exists()),
                None)
    if path is None:
        raise KeyError(f"no puzzle {text!r}: it is neither a registered one ({', '.join(PUZZLES)}), nor one of the corpus or the "
                       "collection, nor a file")
    kind = kind or source_kind(path)
    source = {kind: _portable(path)}
    if kind == "tables":
        puzzle, added = load_tables(path)
        if added:
            log(f"{path}: appended the inverse moves {', '.join(added)} (the move set must contain every inverse)")
        return file_entry(puzzle, source=source)
    if kind == "solved":
        shape = SolvedShape.load(path)
        entry = file_entry(shape.puzzle, title=shape.title, source=source, placement=lambda: _collected_placement(shape))
        return replace(entry, name=shape.id)
    if kind == "geometry":
        return file_entry(load_geometry_puzzle(path), source=source,
                          placement=lambda: compile_geometry(load_geometry(path)).placement())
    loaded = load_engine(path)
    log(f"{path}: {loaded.header['title']}: {loaded.report}")
    return file_entry(loaded.puzzle, title=loaded.header.get("title"), source=source)


def _collected_placement(shape: SolvedShape) -> Placement:
    """Where its stickers are, and the axis of every move that is one rigid turn. A loop that leaves the solved shape and comes
    back is many turns and has none."""
    if shape.frames is None:
        return Placement()
    return Placement(shape.frames, None, rigid_axes(shape.puzzle, shape.frames[:, :3]))


def _portable(path: Path) -> str:
    """A path as ``source.json`` keeps it: from the project's folder where there is a way, else in full."""
    try:
        return Path(os.path.relpath(path.resolve(), ROOT)).as_posix()
    except ValueError:                                           # on another drive
        return str(path.resolve())


def entry_of_run(folder: str | Path, log: Callable[[str], None] | None = None) -> PuzzleEntry:
    """The puzzle that a run folder's ladder was made for."""
    folder = Path(folder)
    if (folder / SOURCE_FILE).exists():
        (kind, where), = json.loads((folder / SOURCE_FILE).read_text(encoding="utf-8")).items()
        return open_puzzle(where, kind, log)
    name = LadderDesign.read(folder).puzzle                      # a run from before source.json was written
    if name in PUZZLES:
        return PUZZLES[name]
    raise FileNotFoundError(f"{folder} does not say where its puzzle {name!r} came from ({SOURCE_FILE}): name the puzzle too")


@dataclass(frozen=True)
class LadderChoice:
    """A puzzle and one of its ladders: a registered one by name, or one kept in a run folder."""
    entry: PuzzleEntry
    ladder: str | None = None
    run: Path | None = None


def find_ladder(text: str, puzzle: str | None = None, log: Callable[[str], None] | None = None) -> LadderChoice:
    """The ladder a user names: ``maltese`` (a registered puzzle's default ladder), ``maltese:table`` (another of its ladders),
    ``minx-9`` (its ladder of docs/series.md), ``maltese:shared`` or ``4x4-mixup`` (the ladder of docs/shared_ladders.md, of
    any puzzle of the collection), a run folder of ``python -m deeprubik auto`` or its ``ladder.json``, or a puzzle of the
    corpus, ``pg_3x3x3``. ``puzzle`` says which puzzle a run folder is for when the folder does not."""
    name, _, ladder = text.partition(":")
    if (COLLECTION / f"{name}.npz").exists() and (ladder == "shared" or name not in PUZZLES and not name.startswith("pg_")):
        run = DATA / "auto" / name / "shared_r7"
        if not (run / DESIGN_FILE).exists():
            raise FileNotFoundError(f"{name} has no shared ladder yet: python -m deeprubik shared {name}")
        return LadderChoice(open_puzzle(name, log=log), run=run)
    if name in PUZZLES:
        return LadderChoice(PUZZLES[name], ladder or None)
    if SERIES.fullmatch(name):
        return LadderChoice(open_puzzle(name, log=log), ladder or None)
    if (CORPUS / "pg" / f"{text}.json").exists():
        return LadderChoice(open_puzzle(text, log=log), run=CORPUS / "ladders" / text)
    folder = next((p for p in (Path(text), ROOT / text) if p.exists()), None)
    if folder is None:
        raise KeyError(f"no ladder {text!r}: it is neither a registered puzzle ({', '.join(PUZZLES)}), nor one of the corpus, "
                       "nor a run folder")
    folder = folder.parent if folder.is_file() else folder
    if not (folder / DESIGN_FILE).exists():
        raise FileNotFoundError(f"{folder} has no {DESIGN_FILE}: it is not the folder of an automatic run")
    return LadderChoice(entry_of_run(folder, log) if puzzle is None else open_puzzle(puzzle, log=log), run=folder)
