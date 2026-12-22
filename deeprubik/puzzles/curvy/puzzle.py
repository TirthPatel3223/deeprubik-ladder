"""Meffert's Curvy Copter and Curvy Copter Plus, compiled from their 3D model.

Both puzzles jumble: an edge can turn part way, to an angle where other edges' cuts line up, and the puzzle
changes shape. Which moves are legal then depends on the shape, and only the model's own engine decides it
(``Cube_Modeling/src/curvy``, the app the user built). So nothing here is written by hand: the engine
enumerates every shape reachable from solved with every legal move of each, and exports them
(``Cube_Modeling/tools/export/partial/shapes.gen.ts``). ``deeprubik/io/partial.py`` verifies the export and turns
it into a ``PartialPuzzle`` whose legality rule is the exact ``ShapeGraph``.

Moves are fixed: an edge and an exact rotation about it. ``UF`` is a half turn of the UF edge; ``UF+@70.53``
turns it 70.53° clockwise (seen from outside, looking at the edge), ``UF-@38.94`` 38.94° anticlockwise. Each
is written by the token a person types in the simulator: ``UF+`` / ``UF-`` (turn to the next stop clockwise /
anticlockwise) or ``UF``. A move that only the exact reverse of an earlier turn reaches (the simulator's undo)
is written ``UF+⁻¹``.

State: the colour at every position a sticker can occupy, or ``EMPTY`` (6). A position is a sticker of a
*placement*: a piece kind at a pose, up to the kind's own symmetry. The edges never leave their slots, so the
frame is fixed and the solved state is unique.

Where the export is looked for, first found wins: ``$CURVY_EXPORT_DIR/<variant>/``,
``data/partial/<name>/export/``, then the Cube_Modeling checkout next to this repository
(``$CUBE_MODELING``, default ``../Cube_Modeling``) under ``tools/export/out/partial/<variant>/``. The
verified puzzle is cached in ``data/partial/<name>/verified.npz``.

``python -m puzzles.curvy.puzzle curvy_copter`` verifies an export and writes ``<variant>.summary.json``.
"""
from __future__ import annotations

import json
import os
import sys
from functools import cache
from pathlib import Path

from deeprubik.io.partial import ExportMissing, LoadedPartial, load_partial
from deeprubik.sim.partial import PartialPuzzle
from deeprubik.utils.paths import ROOT  # noqa: E402

VARIANTS = {"curvy_copter": "curvy-copter", "curvy_copter_plus": "curvy-copter-plus"}
TITLES = {"curvy_copter": "Curvy Copter", "curvy_copter_plus": "Curvy Copter Plus"}
EMPTY = 6

NOTATION_LEGEND = (
    "`UF` turns the UF edge 180°. `UF+` and `UF-` turn it clockwise and anticlockwise (seen from outside, "
    "looking at the edge) to its next jumble stop, where another edge's cut lines up; the angle depends on the "
    "shape (38.94°, 70.53° or 109.47° on the Curvy Copter). A move written `UF+⁻¹` is the exact reverse of a "
    "`UF+` turn (the simulator's undo) where `UF-` would stop somewhere else. This is the notation of the "
    "puzzle's simulator.")

__all__ = ["ExportMissing", "build_curvy_puzzle", "load_curvy", "export_dirs", "make_command", "summary"]


def _check(name: str) -> str:
    if name not in VARIANTS:
        raise ValueError(f"unknown Curvy Copter variant {name!r}; expected one of {tuple(VARIANTS)}")
    return VARIANTS[name]


def export_dirs(name: str) -> list[Path]:
    """Folders where the export of ``name`` is looked for, in order."""
    variant = _check(name)
    dirs = []
    if os.environ.get("CURVY_EXPORT_DIR"):
        dirs.append(Path(os.environ["CURVY_EXPORT_DIR"]) / variant)
    dirs.append(ROOT / "data" / "partial" / name / "export")
    model = Path(os.environ.get("CUBE_MODELING", ROOT.parent / "Cube_Modeling"))
    dirs.append(model / "tools" / "export" / "out" / "partial" / variant)
    return dirs


def cache_dir(name: str) -> Path:
    _check(name)
    return ROOT / "data" / "partial" / name


def make_command(name: str) -> str:
    """The command (Git Bash, in the Cube_Modeling checkout) that writes the export."""
    return f"cd Cube_Modeling && VARIANT={_check(name)} npx vitest run --config tools/export/partial/vitest.config.ts shapes"


@cache
def load_curvy(name: str = "curvy_copter") -> LoadedPartial:
    """The verified export of a variant: the puzzle, the export's header and what the verification measured."""
    return load_partial(name, export_dirs(name), cache_dir(name), make_command(name))


def build_curvy_puzzle(name: str = "curvy_copter") -> PartialPuzzle:
    """The Curvy Copter (``curvy_copter``) or Curvy Copter Plus (``curvy_copter_plus``) as a ``PartialPuzzle``.
    Raises ``ExportMissing`` (naming the exporter command) if the export is not on this machine."""
    return load_curvy(name).puzzle


def stopped_export(name: str) -> dict | None:
    """The header of an export that stopped at its budget (shapes per depth so far), when no complete export
    is found (the cache is not consulted: it only ever holds complete exports)."""
    stopped = None
    for d in export_dirs(name):
        path = d / "header.json"
        if path.is_file():
            header = json.loads(path.read_text(encoding="utf-8"))
            if header.get("complete"):
                return None
            stopped = stopped or header
    return stopped


def summary(name: str) -> dict:
    """The measured counts of a verified export, as kept in ``<variant>.summary.json``. For an export that
    stopped at its budget: the shapes per depth it reached, and why it stopped."""
    stopped = stopped_export(name)
    if stopped is not None:
        return {"name": name, "title": TITLES[name], "format": stopped["format"], "complete": False,
                "reason": stopped["reason"],
                "source": {k: stopped["source"][k] for k in ("project", "commit", "dirty", "variant")},
                "shapes_reached": stopped["counts"]["shapes_so_far"],
                "shapes_per_depth": [int(d["shapes"]) for d in stopped["depths"]],
                "seconds_per_depth": [round(float(d["seconds"]), 1) for d in stopped["depths"]],
                "rss_gb_per_depth": [round(float(d["rss_gb"]), 2) for d in stopped["depths"]],
                "findings": {"reverse_blocked": stopped["findings"]["blocked_reverse"]["count"],
                             "arrival_mismatches": stopped["findings"]["arrival_mismatch"]["count"],
                             "arrivals_checked": stopped["counts"].get("arrivals_checked", 0),
                             "arrivals_skipped": stopped["counts"].get("arrivals_skipped", 0),
                             "colour_blindness": {k: v["count"] for k, v in stopped["findings"]["colour_blindness"].items()}},
                "export_seconds": round(float(stopped["seconds"]), 1)}
    loaded = load_curvy(name)
    h, r = loaded.header, loaded.report
    c = h["counts"]
    f = h["findings"]
    return {
        "name": name, "title": TITLES[name], "format": h["format"], "complete": True, "export_hash": h["hash"],
        "source": {k: h["source"][k] for k in ("project", "commit", "dirty", "variant")},
        "engine": h["source"]["engine"],
        "counts": {k: c[k] for k in ("pieces", "stickers", "placements", "placements_by_kind", "positions", "moves",
                                     "shapes", "edges", "token_edges", "undo_edges", "max_depth", "legal_moves_min",
                                     "legal_moves_max", "dead_end_shapes")}
        | {"legal_moves_mean": round(c["legal_moves_mean"], 4)},
        "shapes_per_depth": [int(d["shapes"]) for d in h["depths"]],
        "moves": [m["name"] for m in h["moves"]],
        "findings": {"reverse_blocked": f["blocked_reverse"]["count"], "undo_edges": c["undo_edges"],
                     "arrival_mismatches": f["arrival_mismatch"]["count"],
                     "arrivals_checked": c.get("arrivals_checked", 0), "arrivals_skipped": c.get("arrivals_skipped", 0),
                     "colour_blindness": {k: v["count"] for k, v in f["colour_blindness"].items()},
                     "long_way_stops": f["long_way_stops"]["count"]},
        "verified": {k: r[k] for k in ("shapes", "edges", "max_depth", "check_walks", "check_steps", "undo_edges")},
        "export_seconds": round(h["timing"]["total_seconds"], 1),
    }


def summary_path(name: str) -> Path:
    return Path(__file__).with_name(f"{_check(name)}.summary.json")


def write_summary(name: str) -> Path:
    path = summary_path(name)
    path.write_text(json.dumps(summary(name), indent=1) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    for arg in sys.argv[1:] or list(VARIANTS):
        try:
            out = write_summary(arg)
        except ExportMissing as err:
            print(err)
            continue
        s = json.loads(out.read_text(encoding="utf-8"))
        if not s["complete"]:
            print(f"{s['title']}: stopped ({s['reason']}) after {s['shapes_reached']:,} shapes; per depth "
                  f"{s['shapes_per_depth']} -> {out}")
            continue
        print(f"{s['title']}: {s['counts']['shapes']:,} shapes, {s['counts']['edges']:,} edges, "
              f"{s['counts']['positions']} positions, {s['counts']['moves']} moves -> {out}")
