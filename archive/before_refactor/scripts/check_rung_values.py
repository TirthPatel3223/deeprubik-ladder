"""Are a ladder's learned rungs fit to teach a student? Their values must have propagated, not only solve.

    python scripts/check_rung_values.py data/corpus/ladders/pg_5x5x5            # exit 0 if every learned rung passes
    python scripts/check_rung_values.py data/corpus/ladders/pg_5x5x5 --min 0.5

For every learned rung (rungs/*.train.json, written by core/autotrain.py) the calibration of the network it kept:
its mean value on the rung's test states over the mean cost of the solutions found from them. A wide beam still
solves with compressed values, but a student distilled from them cannot rank sibling moves: the 5x5x5's first
edge rung (2^118.9) solved every state at beam 4,096 with calibration 0.28, and its student never left that rung.
Converged rungs reach 0.8-0.98.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.autotrain import calibration  # noqa: E402


def rung_calibrations(run_dir: Path) -> list[tuple[str, float | None, str]]:
    """(rung file stem, calibration of the kept network or None, status) for every trained learned rung."""
    out = []
    for f in sorted((run_dir / "rungs").glob("rung*.train.json")):
        r = json.loads(f.read_text())
        kept = r["tests"][r["best"]["test_index"]] if r.get("best") else (r.get("final") or {})
        cal = r.get("calibration", calibration(kept) if kept else None)
        out.append((f.name.replace(".train.json", ""), cal, r.get("status", "?")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="the ladder's run directory (scripts/auto.py --out)")
    ap.add_argument("--min", type=float, default=0.5, help="least calibration a learned rung may have")
    args = ap.parse_args()
    rows = rung_calibrations(Path(args.run_dir))
    if not rows:
        print(f"{args.run_dir}: no trained learned rung")
        sys.exit(1)
    ok = True
    for name, cal, status in rows:
        good = cal is not None and cal >= args.min and status == "done"
        ok &= good
        print(f"  {name:40s} status {status:8s} values/cost {'-' if cal is None else f'{cal:.2f}'}  "
              f"{'ok' if good else 'NOT FIT TO TEACH'}")
    print("every learned rung passes" if ok else f"a learned rung is below {args.min} (or not done): no student on it")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
