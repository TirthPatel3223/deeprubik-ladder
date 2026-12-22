"""The teacher test of a sliding puzzle: 50 legal deep scrambles (2,000 to 5,000 random slides), every one solved by the
teacher's own search and replayed slide by slide (core/teacher_check.py).

    python scripts/accept_tiles.py --n 3        # the 8-puzzle's exact table
    python scripts/accept_tiles.py --n 4        # the 15-puzzle's network, data/universal/teachers/tiles_15/teacher.best.pt

The search is the one the student's screens and the teacher's own training test use: a beam search over legal slides
(core.whole.phased_beam_search) guided by the teacher's value, with beam ``--width``, then 8x wider if the first fails,
within ``--time-limit`` seconds per state. Verdict PASS when all states are solved, otherwise FAIL (exit code 1). For the
8-puzzle the table also gives each state's optimal length, so the report counts the optimal solutions.

The report (data/universal/teacher_tests/tiles_<N>.json) has the format of core/acceptance.py's, plus the teacher's
fingerprint (puzzles/tiles.py), and is rewritten after every state.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.search_schedule import SearchTimeout  # noqa: E402
from core.teacher_check import MAX_DEPTH, MIN_DEPTH, N_STATES, TEST_SEED, report_path  # noqa: E402
from core.whole import WholeValue, phased_beam_search  # noqa: E402
from puzzles import tiles  # noqa: E402


def stats(xs) -> dict:
    xs = np.asarray(xs, dtype=float)
    return {"mean": round(float(xs.mean()), 2), "sd": round(float(xs.std()), 2), "min": int(xs.min()), "max": int(xs.max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4, help="board size: 3 = the 8-puzzle, 4 = the 15-puzzle")
    ap.add_argument("--teacher", default=None,
                    help="network checkpoint (default: the exact table for n = 3, data/universal/teachers/tiles_15/"
                         "teacher.best.pt for n = 4)")
    ap.add_argument("--states", type=int, default=N_STATES)
    ap.add_argument("--min-depth", type=int, default=MIN_DEPTH)
    ap.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    ap.add_argument("--seed", type=int, default=TEST_SEED)
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--time-limit", type=float, default=60.0, help="seconds per state")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    name = f"tiles_{args.n * args.n - 1}"
    out = Path(args.out) if args.out else report_path(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    puzzle, gap, _model, ladder, wp = tiles.build_whole(args.n)
    table = tiles.TableTeacher(wp, dev) if args.n == 3 else None
    path = args.teacher or (None if args.n == 3 else f"data/universal/teachers/{name}/teacher.best.pt")
    if path is None:
        teacher, tw, value_fn, max_steps, label = table, table.tw, table.value, 200, "exact table (BFS)"
    else:
        teacher = WholeValue.from_checkpoint(wp, path, device=dev, log=lambda _m: None)
        tw, value_fn, max_steps, label = teacher.tw, teacher.value, teacher.max_steps(), path
    fp = tiles.teacher_fingerprint(teacher)
    print(f"{name}: teacher {label} ({fp}); {args.states} states, {args.min_depth}..{args.max_depth} legal slides, "
          f"seed {args.seed}, beam {args.width} then {8 * args.width}, {args.time_limit:.0f} s per state", flush=True)

    cases = tiles.scrambles(puzzle, gap, args.states, seed=args.seed, min_depth=args.min_depth, max_depth=args.max_depth)
    cfg = {"n_states": args.states, "min_depth": args.min_depth, "max_depth": args.max_depth, "seed": args.seed,
           "time_limit": args.time_limit, "beam": args.width, "max_width": 8 * args.width}
    rows: list[dict] = []

    def write(final: bool) -> dict:
        ok = [r for r in rows if r["solved"]]
        verdict = ("PASS" if len(ok) == args.states else "FAIL") if final else None
        summary = {"verdict": verdict, "states_run": len(rows), "states_planned": args.states, "solved_pass1": len(ok),
                   "solved": len(ok), "failures": [r["index"] for r in rows if not r["solved"]],
                   "lengths": {"slides": stats([r["length"] for r in ok])} if ok else {},
                   "time_s": {"mean": round(float(np.mean([r["seconds"] for r in rows])), 2),
                              "max": round(float(np.max([r["seconds"] for r in rows])), 2)} if rows else {}}
        if table is not None and ok:
            summary["optimal"] = sum(r["length"] == r["optimal"] for r in ok)
            summary["lengths"]["optimal slides"] = stats([r["optimal"] for r in ok])
        report = {"format": "tile-acceptance/1", "puzzle": name, "teacher": label, "teacher_fingerprint": fp,
                  "config": cfg, "verdict": verdict, "summary": summary, "states": rows}
        out.write_text(json.dumps(report, indent=1))
        return report

    for i, vis in enumerate(cases):
        vec = torch.as_tensor(wp.project(ladder.structure.decode(vis)), dtype=torch.uint8, device=tw.device)
        t0 = time.time()
        found = None
        for width in (args.width, 8 * args.width):
            try:
                found = phased_beam_search(tw, value_fn, vec, width=width, max_steps=max_steps, weight=0.3,
                                           deadline=t0 + args.time_limit)
            except SearchTimeout:
                found = None
                break
            if found is not None:
                break
        row = {"index": i, "solved": found is not None, "seconds": round(time.time() - t0, 2)}
        if found is not None:
            word = [int(wp.actions.words[a][0]) for a in found[0]]
            if not np.array_equal(tiles.replay(puzzle, gap, vis, word), puzzle.goal):     # raises on an illegal slide
                raise AssertionError(f"state {i}: the solution does not reach the goal")
            row["length"] = len(word)
        if table is not None:
            row["optimal"] = int(table.value(vec[None].clone())[0].item())
        rows.append(row)
        print(f"  {i + 1:3d}/{args.states}: " + (f"{row['length']} slides" if row["solved"] else "UNSOLVED")
              + (f" (optimal {row['optimal']})" if "optimal" in row else "") + f", {row['seconds']:.1f} s", flush=True)
        write(False)
    report = write(True)
    s = report["summary"]
    print(f"{name}: {report['verdict']}, solved {s['solved']}/{args.states}"
          + (f", mean {s['lengths']['slides']['mean']} slides" if s["lengths"] else "")
          + (f", {s['optimal']} optimal" if "optimal" in s else "") + f"; report {out}", flush=True)
    sys.exit(0 if report["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
