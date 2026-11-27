"""Compile and check a corpus of exported puzzles, and write its manifest (docs/universal_network.md, Gate C).

    cd tools/pg_export && npm install && node export.mjs --named --grid --out ../../data/corpus/pg
    python scripts/build_corpus.py --src data/corpus/pg --orders 400

Every `puzzle-geometry/1` file in ``--src`` is compiled by core/geometry.py. The compiler closes the sticker frames
under the moves, proves that no move cuts a piece, and checks every move's order and inverse; a puzzle that fails
is recorded with the reason.

For each puzzle that compiles, the manifest records:
- its size: positions, stickers, pieces, moves;
- its orbits and orbit sizes (core/tokens.py);
- its group order, computed with sympy for puzzles of at most ``--orders`` positions;
- the sizes of its Cayley ball around the goal to ``--ball`` moves;
- its family, read from the description: the solid and its cut types.

Puzzles whose invariants all coincide (positions, moves, orbit sizes, ball sizes, order) are marked as duplicates of
the first, so they never end up on both sides of a train / held-out split. ``--check`` compares the orders with the
published counts of a few named puzzles.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.gather_engine import bfs_level_sizes  # noqa: E402
from core.geometry import GeometryError, compile_geometry, load_geometry  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.tokens import coordinate_maps, coordinate_orbits, effects  # noqa: E402

# Published counts, every sticker told apart, with one piece held fixed (the corner the exporter fixes). Test
# assertions only; the pipeline is never given them.
KNOWN_ORDERS = {
    "pg_2x2x2": 3_674_160,
    "pg_3x3x3": 43_252_003_274_489_856_000,
    "pg_skewb": 3_149_280,
    "pg_pyraminx": 75_582_720,
    "pg_megaminx": 100_669_616_553_523_347_122_516_032_313_645_505_168_688_116_411_019_768_627_200_000_000_000,
}

SHAPES = {"c": "cube", "t": "tetrahedron", "o": "octahedron", "d": "dodecahedron", "i": "icosahedron"}


def family(description: str) -> dict:
    """Solid and cut types of a PuzzleGeometry description such as 'c f 0.333 v 0.5'."""
    parts = description.split()
    if not parts or parts[0] not in SHAPES:
        return {"family": "other", "shape": None, "cuts": []}
    cuts = [(parts[i], float(parts[i + 1])) for i in range(1, len(parts) - 1, 2) if parts[i] in "fve"]
    kinds = "+".join(sorted({c for c, _ in cuts}))
    return {"family": f"{SHAPES[parts[0]]}:{kinds}", "shape": SHAPES[parts[0]], "cuts": cuts}


def group_order(puzzle) -> int:
    from sympy.combinatorics import Permutation, PermutationGroup

    m = build_point_model(puzzle)
    return int(PermutationGroup([Permutation(g.tolist()) for g in m.gens]).order())


def analyse_file(path: Path, max_order_points: int, ball: int, max_stickers: int) -> dict:
    geom = load_geometry(path)
    row = {"name": geom.name, "title": geom.title, "file": path.name,
           "description": geom.source.get("description", ""), **family(geom.source.get("description", ""))}
    if geom.n_stickers > max_stickers:
        row.update(ok=False, skipped=True, stickers=geom.n_stickers,
                   reason=f"skipped: {geom.n_stickers} stickers, more than --max-stickers {max_stickers}")
        return row
    t0 = time.time()
    try:
        compiled = compile_geometry(geom)
    except GeometryError as err:
        row.update(ok=False, reason=str(err)[:300])
        return row
    puzzle = compiled.puzzle
    model = build_point_model(puzzle)
    src, add = coordinate_maps(model, model.gens)
    dest, _ = effects(src, add)
    orbit = coordinate_orbits(dest)
    sizes = sorted(np.bincount(orbit).tolist(), reverse=True)
    row.update(ok=True, positions=int(puzzle.dim), stickers=int(compiled.report["stickers"]),
               pieces=int(compiled.report["pieces"]), moves=int(puzzle.num_moves), orbits=len(sizes),
               orbit_sizes=sizes, compile_seconds=round(time.time() - t0, 2))
    row["ball"] = bfs_level_sizes(puzzle, puzzle.goal, ball)
    if puzzle.dim <= max_order_points:
        t1 = time.time()
        order = group_order(puzzle)
        row.update(order=str(order), log10_order=round(float(np.log10(float(order))), 2),
                   order_seconds=round(time.time() - t1, 1))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/corpus/pg")
    ap.add_argument("--out", default="data/corpus/manifest.json")
    ap.add_argument("--orders", type=int, default=400, help="compute group orders for puzzles with at most this many positions")
    ap.add_argument("--ball", type=int, default=3, help="Cayley-ball depth of the invariant")
    ap.add_argument("--max-stickers", type=int, default=400,
                    help="skip larger puzzles (the token network is built for up to about 300 tokens; compiling a "
                         "40x40x40 needs gigabytes)")
    ap.add_argument("--check", action="store_true", help="compare orders with the published counts and fail on a mismatch")
    args = ap.parse_args()

    rows = []
    files = sorted(p for p in Path(args.src).glob("*.json") if p.name != "index.json")
    for path in files:
        t0 = time.time()
        row = analyse_file(path, args.orders, args.ball, args.max_stickers)
        rows.append(row)
        if row["ok"]:
            print(f"{row['name']:40s} {row['family']:20s} {row['positions']:5d} positions {row['moves']:3d} moves "
                  f"{row['orbits']:3d} orbits  log10|G| {row.get('log10_order', '-')}  ({time.time() - t0:.1f}s)", flush=True)
        else:
            kind = "SKIPPED" if row.get("skipped") else "FAILED"
            print(f"{row['name']:40s} {kind}: {row['reason'][:100]}", flush=True)

    seen: dict[tuple, str] = {}
    for row in rows:
        if not row["ok"]:
            continue
        key = (row["positions"], row["moves"], tuple(row["orbit_sizes"]), tuple(row["ball"]), row.get("order"))
        if key in seen:
            row["duplicate_of"] = seen[key]
        else:
            seen[key] = row["name"]

    mismatches = []
    for row in rows:
        want = KNOWN_ORDERS.get(row["name"])
        if want is not None and row.get("order") is not None and int(row["order"]) != want:
            mismatches.append((row["name"], row["order"], want))
    ok = [r for r in rows if r["ok"]]
    unique = [r for r in ok if "duplicate_of" not in r]
    families = sorted({r["family"] for r in unique})
    summary = {"files": len(rows), "compiled": len(ok), "skipped": sum(1 for r in rows if r.get("skipped")),
               "failed": sum(1 for r in rows if not r["ok"] and not r.get("skipped")),
               "unique": len(unique), "families": families,
               "per_family": {f: sum(1 for r in unique if r["family"] == f) for f in families},
               "order_mismatches": mismatches}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "puzzles": rows}, indent=1))
    print(f"\n{len(ok)} of {len(rows)} compiled ({summary['skipped']} skipped as too large, {summary['failed']} failed), "
          f"{len(unique)} unique, {len(families)} families: {summary['per_family']}")
    for name, got, want in mismatches:
        print(f"ORDER MISMATCH {name}: {got} != published {want}")
    if args.check and mismatches:
        sys.exit(1)


if __name__ == "__main__":
    main()
