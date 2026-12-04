"""Design a puzzle's ladder only (no build, no training): what scripts/auto.py would train, to review first.

    python scripts/design_ladder.py --geometry data/corpus/pg/pg_5x5x5.json --max-single-move-bits 64 --max-rung-mixing 64 \
        --out data/corpus/designs/pg_5x5x5_mix64

Writes <out>.log (every candidate with its size, macros and, with --max-rung-mixing, its measured mixing) and
<out>.json (the proposed rungs and the designer's measurements). The design rules are in core/discover.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.discover import propose_ladder  # noqa: E402
from core.ladder import specs_to_json  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.puzzle_io import load_geometry_puzzle  # noqa: E402
from core.structure import analyse  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True, help="path stem of the .log and .json written")
    ap.add_argument("--radius", type=int, default=6)
    ap.add_argument("--table-budget", type=int, default=10_000_000)
    ap.add_argument("--max-single-move-bits", type=float, default=None)
    ap.add_argument("--max-macro-rung-bits", type=float, default=None)
    ap.add_argument("--max-rung-mixing", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)
        out.with_suffix(".log").write_text("\n".join(lines) + "\n")

    model = build_point_model(load_geometry_puzzle(args.geometry))
    structure = analyse(model)
    log(structure.describe())
    log(f"design: radius {args.radius}, table budget {args.table_budget:,}, caps: single moves "
        f"{args.max_single_move_bits}, macros {args.max_macro_rung_bits}, mixing {args.max_rung_mixing}")
    t0 = time.time()
    specs, report = propose_ladder(
        model, structure, radius=args.radius, table_budget=args.table_budget, log=log,
        max_single_move_bits=math.inf if args.max_single_move_bits is None else args.max_single_move_bits,
        max_macro_bits=math.inf if args.max_macro_rung_bits is None else args.max_macro_rung_bits,
        max_mixing=args.max_rung_mixing)
    log(f"designed in {time.time() - t0:.0f} s")
    out.with_suffix(".json").write_text(json.dumps(
        {"geometry": args.geometry, "args": vars(args), "specs": specs_to_json(specs),
         "chosen": report.get("chosen"), "predicted_cost": report.get("predicted_cost")}, indent=1, default=str))


if __name__ == "__main__":
    main()
