"""Reuse a trained learned rung from one scripts/auto.py run in another, when both rungs are the same quotient puzzle.

    python scripts/reuse_rung.py --from data/auto/<id>/runA --rung h3_to_h4 --to data/auto/<id>/runB --as h2_to_h3

A rung's cache fingerprint includes its place in the ladder and the chain before it, so the same rung in another
ladder (two subgroup chains sharing a step) would be trained again. This checks that the two rungs are identical
(slots, classes, goal, every action's move tables and costs) and only then copies the network (.pt, .best.pt) and its
training record (.train.json) with the target ladder's fingerprint, so the target run loads it as trained. Both runs
need source.json (the puzzle, as scripts/train_rung_q.py reads it) and a built ladder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_rung_q import load_ladder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--rung", required=True)
    ap.add_argument("--to", dest="dst", required=True)
    ap.add_argument("--as", dest="as_name", required=True)
    args = ap.parse_args()

    _e, _p, la = load_ladder(args.src, "", 7)
    _e, _p, lb = load_ladder(args.dst, "", 7)
    ia = [r.spec.name for r in la.rungs].index(args.rung)
    ib = [r.spec.name for r in lb.rungs].index(args.as_name)
    ra, rb = la.rungs[ia], lb.rungs[ib]
    qa, qb = ra.quotient, rb.quotient
    same = (qa.n_slots == qb.n_slots and qa.n_classes == qb.n_classes and qa.n_actions == qb.n_actions
            and np.array_equal(qa.goal, qb.goal) and np.array_equal(qa.src, qb.src) and np.array_equal(qa.lut, qb.lut)
            and np.array_equal(qa.costs, qb.costs))
    if not same:
        raise SystemExit(f"{args.rung} and {args.as_name} are different quotient puzzles: not reused")
    fp = rb.info["fingerprint"]["actions"]
    sa, sb = f"rung{ia:02d}_{args.rung}", f"rung{ib:02d}_{args.as_name}"
    da, db = Path(args.src) / "rungs", Path(args.dst) / "rungs"
    record = json.loads((da / f"{sa}.train.json").read_text())
    if record.get("status") != "done":
        raise SystemExit(f"{sa} is not done training (status {record.get('status')})")
    for ext in (".pt", ".best.pt"):
        if (da / f"{sa}{ext}").exists():
            ck = torch.load(da / f"{sa}{ext}", map_location="cpu", weights_only=False)
            ck["fingerprint"] = fp
            torch.save(ck, db / f"{sb}{ext}")
    record["fingerprint"] = fp
    record["rung"] = args.as_name
    record["reused_from"] = str(da / sa)
    (db / f"{sb}.train.json").write_text(json.dumps(record, indent=1))
    print(f"reused {da / sa} as {db / sb} (identical quotient: {qa.n_slots} slots, {qa.n_classes} classes, "
          f"{qa.n_actions} actions)")


if __name__ == "__main__":
    main()
