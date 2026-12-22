"""Describe a puzzle's structure and propose a rung order, from its move tables alone.

    python scripts/analyse_puzzle.py --puzzle maltese
    python scripts/analyse_puzzle.py --puzzle toy --radius 4
    python scripts/analyse_puzzle.py --puzzle tangram_extreme --radius 6

Prints the orbits and pieces found, the features that could serve as rungs, and the rung
order chosen by the measured rules of core/discover.py (generator periods, shortest pure
macros, bits resolved per macro length).

A puzzle whose moves can be blocked (core/partial.py) is reduced first: its shape graph and the loops at
home are reported, and the analysis is of the home-shape puzzle the ladder would solve.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.discover import generator_periods, linked_orbits, propose_ladder  # noqa: E402
from core.groupoid import prepare  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.structure import analyse  # noqa: E402
from puzzles.registry import PUZZLES, get_puzzle  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", choices=sorted(PUZZLES), default="maltese")
    ap.add_argument("--radius", type=int, default=6, help="radius of the ball of primitive words searched for macros")
    ap.add_argument("--budget", type=int, default=10_000_000, help="largest coset count that gets an exact table")
    ap.add_argument("--no-order", action="store_true", help="only describe the structure")
    args = ap.parse_args()

    entry = get_puzzle(args.puzzle)
    full, puzzle, front = prepare(entry, cache_dir=Path("data") / "auto" / entry.name / "front",
                                  log=lambda msg: print(msg, flush=True))
    if front is not None:
        print(f"moves can be blocked: analysing the home-shape puzzle ({puzzle.num_moves} moves) of {full.name}")
    model = build_point_model(puzzle)
    structure = analyse(model)
    print(f"puzzle: {puzzle.name}, {puzzle.num_moves} moves ({' '.join(puzzle.move_names)}), state length {puzzle.dim}")
    print(structure.describe())
    print("orbits that move as the same pieces:", linked_orbits(model, structure))
    print("generator periods per orbit:", generator_periods(model, structure))
    print("candidate rung features (name, slots, values per slot):")
    for f in structure.candidate_features():
        print(f"  {f.name:18s} {f.n_slots:3d} slots, {sorted(set(f.radix.tolist()))} values")
    if args.no_order:
        return
    print("\nrung order by measurement:")
    t0 = time.time()
    specs, _ = propose_ladder(model, structure, radius=args.radius, table_budget=args.budget)
    print(f"\nproposed ladder ({time.time() - t0:.0f} s):")
    for i, spec in enumerate(specs):
        print(f"  rung {i}: {spec.name:18s} features {spec.features}  heuristic: {spec.mode}")


if __name__ == "__main__":
    main()
