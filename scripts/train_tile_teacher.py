"""Train the 15-puzzle's teacher: one whole-puzzle value network (DAVI) under the slide rule.

    python scripts/train_tile_teacher.py --n 4 --minutes 180          # the 15-puzzle (the queue's job)
    python scripts/train_tile_teacher.py --n 3 --minutes 5            # the 8-puzzle, as a check (its teacher is a table)

The 8-puzzle's teacher is exact (puzzles/tiles.py TableTeacher, 181,440 states); the 15-puzzle's 1.05e13 states need a
network. It is core.whole.WholeValue on the tile puzzle's one-rung ladder of swaps (puzzles/tiles.py), with the legality
rule in its walks, its one-step targets and its search (core/legality.py). Size: the medium class of the rung sizing
rule (512 x 3; core/autotrain.py, ``size_classes``), since log2 of 1.05e13 is 43.

Every ``--round-minutes`` the network is saved and tested on ``--test-states`` legal deep scrambles (seed 1, 2,000 to
5,000 slides) with beam ``--width``; every solution is replayed slide by slide. The best network that solves every test
state (least mean length) is kept as teacher.best.pt. Training stops at ``--minutes``, or once every state has been
solved and ``--plateau`` tests in a row brought no gain of 1%. <out>/teacher.pause saves and exits; running the same
command again continues.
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
from core.whole import WholeConfig, WholeValue, phased_beam_search  # noqa: E402
from puzzles import tiles  # noqa: E402


def test(value: WholeValue, puzzle, gap, ladder, wp, cases, width: int, limit: float) -> dict:
    rows = []
    for vis in cases:
        vec = torch.as_tensor(wp.project(ladder.structure.decode(vis)), dtype=torch.uint8, device=value.device)
        t0 = time.time()
        try:
            found = phased_beam_search(value.tw, value.value, vec, width=width, max_steps=value.max_steps(),
                                       weight=0.3, deadline=t0 + limit)
        except SearchTimeout:
            found = None
        if found is None:
            rows.append({"solved": False, "seconds": time.time() - t0})
            continue
        word = [int(wp.actions.words[a][0]) for a in found[0]]
        if not np.array_equal(tiles.replay(puzzle, gap, vis, word), puzzle.goal):
            raise AssertionError("a solution does not reach the goal")
        rows.append({"solved": True, "length": len(word), "seconds": time.time() - t0})
    ok = [r for r in rows if r["solved"]]
    return {"solved": len(ok), "n": len(rows), "mean_length": float(np.mean([r["length"] for r in ok])) if ok else None,
            "seconds_per_state": float(np.mean([r["seconds"] for r in rows]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4, help="board size: 4 = the 15-puzzle")
    ap.add_argument("--minutes", type=float, default=180.0)
    ap.add_argument("--round-minutes", type=float, default=10.0)
    ap.add_argument("--res-dim", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--test-states", type=int, default=16)
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--time", type=float, default=60.0, help="seconds per test state")
    ap.add_argument("--plateau", type=int, default=3)
    ap.add_argument("--out", default=None, help="default data/universal/teachers/tiles_<n*n-1>")
    args = ap.parse_args()
    out = Path(args.out or f"data/universal/teachers/tiles_{args.n * args.n - 1}")
    out.mkdir(parents=True, exist_ok=True)
    ckpt, best_path, rec_path, pause = out / "teacher.pt", out / "teacher.best.pt", out / "teacher.json", out / "teacher.pause"
    if pause.exists():
        pause.unlink()
    puzzle, gap, model, ladder, wp = tiles.build_whole(args.n)
    cfg = WholeConfig(res_dim=args.res_dim, num_blocks=args.blocks, baseline="none")
    if ckpt.exists():
        value = WholeValue.from_checkpoint(wp, ckpt)
        print(f"resuming from {ckpt}: update {value.update}", flush=True)
    else:
        value = WholeValue(wp, cfg)
    record = json.loads(rec_path.read_text()) if rec_path.exists() else {"tests": [], "minutes": 0.0, "best": None}
    print(f"{args.n * args.n - 1}-puzzle teacher: {sum(p.numel() for p in value.net.parameters()) / 1e6:.2f} M "
          f"parameters ({value.cfg.res_dim} x {value.cfg.num_blocks}), walks {value.cfg.depths}", flush=True)
    cases = tiles.scrambles(puzzle, gap, args.test_states, seed=1)
    t_start = time.time() - 60 * record["minutes"]
    while time.time() - t_start < 60 * args.minutes:
        value.train(max_updates=10 ** 9, time_limit=60 * args.round_minutes, checkpoint=ckpt, log_every=10)
        record["minutes"] = (time.time() - t_start) / 60
        ev = test(value, puzzle, gap, ladder, wp, cases, args.width, args.time)
        ev.update(update=value.update, minutes=round(record["minutes"], 1))
        record["tests"].append(ev)
        print(f"  {ev['minutes']:6.1f} min, update {value.update}: solved {ev['solved']}/{ev['n']}, mean length "
              f"{ev['mean_length']}, {ev['seconds_per_state']:.1f} s per state", flush=True)
        if ev["solved"] == ev["n"] and (record["best"] is None or ev["mean_length"] < record["best"]["mean_length"]):
            value.save(best_path)
            record["best"] = ev
        rec_path.write_text(json.dumps(record, indent=1))
        full = [t["mean_length"] for t in record["tests"] if t["solved"] == t["n"]]
        if len(full) > args.plateau and min(full[-args.plateau:]) > min(full[:-args.plateau]) * 0.99:
            print("  no gain in the last tests: done", flush=True)
            break
        if pause.exists():
            print("  paused; run the same command to continue", flush=True)
            return
    print(f"best: {record['best']}", flush=True)


if __name__ == "__main__":
    main()
