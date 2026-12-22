"""Test the MF8 Skewby Copter Plus solver on scrambles made by the simulator's own scramble generator.

    python scripts/test_skewby.py --shape-only --n 50            # the shape rung alone (to the cube shape)
    python scripts/test_skewby.py --n 200                         # the whole solver, every solution replayed

The scrambles come from the simulator's own generator in Cube_Modeling (``src/skewbycopter/scramble.ts``: flush
turns, cube-keeping algorithms in random orientations, middle turns and random stops), exported with the facts and
replayed turn by turn with the oracle's tables to exactly the simulator's poses (``scripts/check_skewby_oracle.py``).
They are test inputs only. The first 50 are the monitor set (used while training); the test is the other 150.
Results go to data/partial/skewby_copter_plus/test_<tag>.json, rewritten after every state.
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
from puzzles.skewby.oracle import load_oracle  # noqa: E402
from puzzles.skewby.solver import (LADDER_DIR, SHAPE_CHECKPOINT, SkewbySolver, SolveError,  # noqa: E402
                                   load_home_ladder, load_shape_rung)

OUT = Path(__file__).resolve().parents[1] / "data" / "partial" / "skewby_copter_plus"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--shape-only", action="store_true")
    ap.add_argument("--checkpoint", default=str(SHAPE_CHECKPOINT))
    ap.add_argument("--ladder-dir", default=str(LADDER_DIR))
    ap.add_argument("--width", type=int, default=2000, help="shape beam width")
    ap.add_argument("--steps", type=int, default=150, help="shape beam steps")
    ap.add_argument("--widen", type=int, default=2, help="retries of a failed shape beam, each 5 times as wide")
    ap.add_argument("--beam", type=int, default=None, help="beam width of the home ladder's learned rungs")
    ap.add_argument("--time-limit", type=float, default=None, help="seconds per state for the home ladder")
    ap.add_argument("--greedy", action="store_true", help="also report greedy descent to the cube shape")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--monitor", action="store_true", help="use the monitor set (the first 50) instead of the test set")
    args = ap.parse_args()

    oracle = load_oracle()
    scr = oracle.facts.scrambles()[50:] if not args.monitor else oracle.facts.scrambles()[:50]
    scr = scr[:args.n]
    sc = {"seeds": [x["seed"] for x in scr]}
    states = np.asarray([x["final"] for x in scr])
    print(f"{len(states)} simulator scrambles ({np.mean([len(x['moves']) for x in scr]):.1f} moves each), the "
          f"{'monitor' if args.monitor else 'test'} set", flush=True)
    davi = load_shape_rung(oracle, args.checkpoint)
    print(f"shape rung: {args.checkpoint}, update {davi.update}", flush=True)
    ladder = words = None
    if not args.shape_only:
        ladder, _home, words = load_home_ladder(args.ladder_dir)
        if not ladder.ready():
            sys.exit(f"the home ladder in {args.ladder_dir} is not trained yet")
    solver = SkewbySolver(oracle, davi, ladder, words)
    tag = args.tag or ("shape" if args.shape_only else "full")
    out = OUT / f"test_{tag}.json"
    report = {"n": len(states), "checkpoint": args.checkpoint, "update": davi.update, "width": args.width,
              "widen": args.widen, "steps": args.steps, "results": []}
    if args.greedy:
        solved, steps = davi.greedy(torch.as_tensor(states, device=oracle.device).long(), max_steps=3 * args.steps)
        report["greedy_solved"] = float(solved.float().mean())
        report["greedy_steps"] = float(steps[solved].float().mean()) if bool(solved.any()) else None
        print(f"greedy descent: {report['greedy_solved']:.3f} reach the cube shape, {report['greedy_steps']} steps",
              flush=True)
    for i, s in enumerate(states):
        t0 = time.time()
        try:
            sol = solver.solve(s, shape_width=args.width, shape_steps=args.steps, beam=args.beam,
                               time_limit=args.time_limit, widen=args.widen)
            r = {"seed": sc["seeds"][i], "solved": True, "moves": len(sol.word), "shape_moves": sol.shape_moves,
                 "home_moves": sol.home_moves, "per_rung": sol.per_rung, "seconds": round(sol.seconds, 1),
                 "shape_width": solver.last_shape_width,
                 "word": sol.word}
        except SolveError as e:
            r = {"seed": sc["seeds"][i], "solved": False, "error": str(e), "seconds": round(time.time() - t0, 1)}
        report["results"].append(r)
        ok = [x for x in report["results"] if x["solved"]]
        report["solved"] = len(ok)
        if ok:
            report["mean_moves"] = float(np.mean([x["moves"] for x in ok]))
            report["mean_shape_moves"] = float(np.mean([x["shape_moves"] for x in ok]))
            report["mean_seconds"] = float(np.mean([x["seconds"] for x in ok]))
        out.write_text(json.dumps(report, indent=1))
        print(f"{i + 1:4d}/{len(states)} seed {r['seed']}: " + (f"{r['moves']} moves (shape {r['shape_moves']}), "
              f"{r['seconds']} s" if r["solved"] else f"FAILED: {r['error']} ({r['seconds']} s)") +
              f"   [{len(ok)}/{i + 1} solved]", flush=True)
    print(f"done: {report['solved']}/{len(states)} solved; report {out}", flush=True)


if __name__ == "__main__":
    main()
