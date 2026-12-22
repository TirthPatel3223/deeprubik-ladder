"""The corpus of cubing.js puzzles: checking the exported models, locking their goals, and giving them ladders.

The models come from ``tools/pg_export`` and are kept in ``data/corpus/pg``. ``measure_corpus`` compiles each one, which proves
that no move cuts a piece and checks every move's order and inverse, and writes the manifest: sizes, orbits, group order, and
which puzzles are the same under another name, so that they never end up on both sides of a train and test split. ``unlock``
applies the goal-locking rule (``deeprubik/io/goal_lock.py``), and ``build_ladders`` designs and builds ladders, untrained.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from deeprubik.algebra.groupoid import group_order
from deeprubik.algebra.perm_model import build_point_model
from deeprubik.base.trainer import Log, print_log
from deeprubik.io.geometry import GeometryError, compile_geometry, load_geometry
from deeprubik.io.goal_lock import choose_lock
from deeprubik.ladder.auto import AutoConfig, run_auto
from deeprubik.puzzles.registry import open_puzzle
from deeprubik.sim.gather import bfs_level_sizes
from deeprubik.tokens.structure import coordinate_maps, coordinate_orbits, effects
from deeprubik.utils.paths import CORPUS

MANIFEST = "manifest.json"
SHAPES = {"c": "cube", "t": "tetrahedron", "o": "octahedron", "d": "dodecahedron", "i": "icosahedron"}

# Published counts with every sticker told apart and one piece held fixed (the corner the exporter fixes). They only check the
# compiler; the pipeline is never given them.
KNOWN_ORDERS = {
    "pg_2x2x2": 3_674_160,
    "pg_3x3x3": 43_252_003_274_489_856_000,
    "pg_skewb": 3_149_280,
    "pg_pyraminx": 75_582_720,
    "pg_megaminx": 100_669_616_553_523_347_122_516_032_313_645_505_168_688_116_411_019_768_627_200_000_000_000,
}


def family(description: str) -> dict:
    """The solid and the kinds of cut of a PuzzleGeometry description such as ``c f 0.333 v 0.5``."""
    parts = description.split()
    if not parts or parts[0] not in SHAPES:
        return {"family": "other", "shape": None, "cuts": []}
    cuts = [(parts[i], float(parts[i + 1])) for i in range(1, len(parts) - 1, 2) if parts[i] in "fve"]
    kinds = "+".join(sorted({kind for kind, _ in cuts}))
    return {"family": f"{SHAPES[parts[0]]}:{kinds}", "shape": SHAPES[parts[0]], "cuts": cuts}


def measure(path: Path, max_order_points: int = 400, ball: int = 3, max_stickers: int = 400) -> dict:
    """One puzzle's row of the manifest: ``ok``, or the reason it cannot be used."""
    geometry = load_geometry(path)
    description = geometry.source.get("description", "")
    row = {"name": geometry.name, "title": geometry.title, "file": path.name, "description": description, **family(description)}
    if geometry.n_stickers > max_stickers:
        return {**row, "ok": False, "skipped": True, "stickers": geometry.n_stickers,
                "reason": f"{geometry.n_stickers} stickers, more than {max_stickers}"}
    began = time.time()
    try:
        compiled = compile_geometry(geometry)
    except GeometryError as err:
        return {**row, "ok": False, "reason": str(err)[:300]}
    puzzle = compiled.puzzle
    model = build_point_model(puzzle)
    sizes = np.bincount(coordinate_orbits(effects(*coordinate_maps(model, model.gens))[0]))
    row.update(ok=True, positions=int(puzzle.dim), stickers=int(compiled.report["stickers"]),
               pieces=int(compiled.report["pieces"]), moves=int(puzzle.num_moves), orbits=len(sizes),
               orbit_sizes=sorted(sizes.tolist(), reverse=True), compile_seconds=round(time.time() - began, 2),
               ball=bfs_level_sizes(puzzle, puzzle.goal, ball))
    if puzzle.dim <= max_order_points:
        began = time.time()
        order = group_order(list(model.gens), model.n)
        row.update(order=str(order), log10_order=round(float(np.log10(float(order))), 2),
                   order_seconds=round(time.time() - began, 1))
    return row


def mark_duplicates(rows: Sequence[dict]) -> None:
    """Puzzles whose sizes, orbits, orders and numbers of states near the goal are all the same are one puzzle."""
    seen: dict[tuple, str] = {}
    for row in rows:
        if row["ok"]:
            key = (row["positions"], row["moves"], tuple(row["orbit_sizes"]), tuple(row["ball"]), row.get("order"))
            first = seen.setdefault(key, row["name"])
            if first != row["name"]:
                row["duplicate_of"] = first


def measure_corpus(root: str | Path = CORPUS, max_order_points: int = 400, ball: int = 3, max_stickers: int = 400,
                   log: Log = print_log) -> dict:
    """Compile and check every model, and write the manifest."""
    root, rows = Path(root), []
    for path in sorted((root / "pg").glob("*.json")):
        if path.name == "index.json" or path.name.endswith(".locked.json"):
            continue
        row = measure(path, max_order_points, ball, max_stickers)
        rows.append(row)
        log(f"{row['name']:40s} " + (f"{row['family']:20s} {row['positions']:5d} positions {row['moves']:3d} moves "
                                     f"{row['orbits']:3d} orbits  log10|G| {row.get('log10_order', '-')}" if row["ok"]
                                     else f"{'SKIPPED' if row.get('skipped') else 'FAILED'}: {row['reason'][:100]}"))
    mark_duplicates(rows)
    good = [r for r in rows if r["ok"]]
    unique = [r for r in good if "duplicate_of" not in r]
    wrong = [(r["name"], r["order"], KNOWN_ORDERS[r["name"]]) for r in good
             if r["name"] in KNOWN_ORDERS and r.get("order") is not None and int(r["order"]) != KNOWN_ORDERS[r["name"]]]
    skipped = sum(bool(r.get("skipped")) for r in rows)
    families = Counter(r["family"] for r in unique)
    summary = {"files": len(rows), "compiled": len(good), "skipped": skipped, "failed": len(rows) - len(good) - skipped,
               "unique": len(unique), "families": sorted(families), "per_family": dict(sorted(families.items())),
               "order_mismatches": wrong}
    manifest = {"summary": summary, "puzzles": rows}
    (root / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"{len(good)} of {len(rows)} compiled ({skipped} skipped as too large, {summary['failed']} failed), {len(unique)} "
        f"different, in {len(families)} families: {summary['per_family']}")
    for name, got, want in wrong:
        log(f"WRONG GROUP ORDER {name}: {got}, published {want}")
    return manifest


def read_manifest(root: str | Path = CORPUS) -> dict | None:
    path = Path(root) / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def unlock(names: Sequence[str], root: str | Path = CORPUS, log: Log = print_log) -> dict[str, dict]:
    """The exporter locks the piece farthest from the centre of every puzzle. Keep that lock only where the moves could otherwise
    turn the whole puzzle. The exporter's version of a rewritten model stays as ``<name>.locked.json``, and the choice is always
    made from it, so doing this twice changes nothing."""
    root, reports = Path(root), {}
    manifest = read_manifest(root)
    rows = {r["name"]: r for r in manifest["puzzles"]} if manifest else {}
    for name in names:
        path, locked = root / "pg" / f"{name}.json", root / "pg" / f"{name}.locked.json"
        data = json.loads((locked if locked.exists() else path).read_text(encoding="utf-8"))
        chosen, reports[name] = choose_lock(data, log=log)
        if reports[name]["lock"] == "none" and chosen is not data:
            if not locked.exists():
                locked.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            path.write_text(json.dumps(chosen), encoding="utf-8")
            if (root / "ladders" / name).exists():
                log(f"  {root / 'ladders' / name} was built for the locked version: build it again")
        if name in rows:
            rows[name]["goal_lock"] = {k: v for k, v in reports[name].items() if k != "through_centre"}
    if manifest:
        (root / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return reports


def select(manifest: dict, per_family: int = 3, max_positions: int = 150, min_log10: float = 4.0) -> list[dict]:
    """The smallest different puzzles of every family, without those of trivially few states."""
    rows = [r for r in manifest["puzzles"] if r.get("ok") and "duplicate_of" not in r and r["positions"] <= max_positions
            and (r.get("log10_order") is None or r["log10_order"] >= min_log10)]
    taken: dict[str, int] = defaultdict(int)
    out = []
    for row in sorted(rows, key=lambda r: (r["positions"], r["moves"], r["name"])):
        if taken[row["family"]] < per_family:
            taken[row["family"]] += 1
            out.append(row)
    return out


def build_ladders(rows: Sequence[dict], cfg: AutoConfig | None = None, root: str | Path = CORPUS,
                  run: Callable[..., dict] = run_auto, log: Log = print_log) -> dict[str, dict]:
    """Design a ladder for each puzzle and build its macros and exact tables, in ``ladders/<name>``. A puzzle the designer cannot
    take is noted with the reason, in ``ladders/status.json``; one that is built is not built again."""
    cfg, folder = cfg or AutoConfig(stop_after="build"), Path(root) / "ladders"
    status_file = folder / "status.json"
    status: dict[str, dict] = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
    for row in rows:
        name = row["name"]
        if status.get(name, {}).get("verdict") == "BUILT":
            continue
        began = time.time()
        entry = {"family": row["family"], "positions": row["positions"]}
        try:
            summary = run(open_puzzle(str(Path(root) / "pg" / row["file"])), folder / name, cfg, log=lambda _m: None)
            rungs = summary.get("stages", {}).get("build", {}).get("rungs", [])
            entry.update(verdict=summary.get("verdict"), rungs=[(r["name"], r["mode"], r["actions"]) for r in rungs])
        except Exception as err:                                        # whatever it is, the next puzzle is still wanted
            entry.update(verdict="ERROR", error=f"{type(err).__name__}: {str(err)[:300]}")
        entry["minutes"] = round((time.time() - began) / 60, 1)
        status[name] = entry
        log(f"  {name:36s} {entry['verdict']:6s} {entry.get('rungs', entry.get('error'))} ({entry['minutes']} min)")
        folder.mkdir(parents=True, exist_ok=True)
        status_file.write_text(json.dumps(status, indent=1), encoding="utf-8")
    return status
