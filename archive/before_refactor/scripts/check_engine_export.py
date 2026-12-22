"""Verify a puzzle-engine/1 export with the pipeline's loader (core/engine_io.py) and report what it is.

    python scripts/check_engine_export.py <export dir> [<export dir> ...] [--prepare]

Prints, per export, OK with the shapes / moves / positions / check walks replayed, or the verification error.
--prepare also reduces a puzzle with blocked moves to its home-shape group (core/groupoid.py) and prints the
group's order. Exit code 0 when every export verifies.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.engine_io import load_engine  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--prepare", action="store_true", help="also reduce to the home-shape group and print its order")
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()
    ok = True
    for d in args.dirs:
        t0 = time.time()
        try:
            loaded = load_engine(d, allow_incomplete=args.allow_incomplete)
            msg = f"OK  {Path(d).name}: {type(loaded.puzzle).__name__}, {loaded.report}"
            if args.prepare:
                from core.groupoid import prepare

                full, home, front = prepare(loaded.puzzle)
                order = front.report["group_order"] if front is not None else None
                if order is None:
                    from sympy.combinatorics import Permutation, PermutationGroup

                    order = PermutationGroup([Permutation([int(x) for x in row]) for row in home.idx]).order()
                msg += f", home group order {order:,} (10^{len(str(order)) - 1})"
            print(msg + f" ({time.time() - t0:.1f} s)", flush=True)
        except Exception as err:  # noqa: BLE001 - report every failure and go on
            ok = False
            print(f"BAD {Path(d).name}: {type(err).__name__}: {err}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
