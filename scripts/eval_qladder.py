"""Solve deep scrambles with a ladder whose learned rungs use Q-and-V networks (core/qrung.py), and compare.

    # the Q ladder on the GPU (PyTorch)
    python scripts/eval_qladder.py --puzzle tangram_extreme --q large=data/qrung/tangram_extreme/large.pt \\
        --q small=data/qrung/tangram_extreme/small.pt --n 50
    # the same, as a browser would run it: CPU only, ONNX Runtime with 4 threads, 8-bit weights
    CUDA_VISIBLE_DEVICES=-1 python scripts/eval_qladder.py ... --backend ort --int8 --threads 4
    # the ladder as it is (value networks, beam 4,096), for the reference numbers
    python scripts/eval_qladder.py --puzzle tangram_extreme --n 50 --baseline

The scrambles are the acceptance test's deep scrambles (seed 1 by default: 2,000-5,000 random moves). Every solution
is replayed on the puzzle's reference simulator; one that does not end solved counts as a failure. Results go to
--out (JSON): per scramble the length in the puzzle's first metric, the time, and the per-rung costs.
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

from core.acceptance import AcceptanceConfig, deep_scrambles  # noqa: E402
from core.ladder import RungFailure  # noqa: E402
from core.memstat import cuda_in_use, memory_summary, ram_mb, reset_gpu_peak  # noqa: E402
from core.qrung import QRung  # noqa: E402
from core.search_schedule import SearchSchedule, SearchTimeout  # noqa: E402
from scripts.train_rung_q import load_ladder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", default="tangram_extreme")
    ap.add_argument("--ladder", default="learned")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--q", action="append", default=[], help="rung=QRung checkpoint (repeat per rung)")
    ap.add_argument("--baseline", action="store_true", help="the ladder's own value networks (beam 4,096)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--rerank", type=int, default=4)
    ap.add_argument("--recheck", type=float, default=None,
                    help="search again with a 4x shortlist when a rung solution costs more than this times V(start)")
    ap.add_argument("--weight", type=float, default=0.3)
    ap.add_argument("--backend", choices=("torch", "ort"), default="torch")
    ap.add_argument("--int8", action="store_true", help="with --backend ort: the 8-bit model")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--onnx-dir", default=None, help="where the ONNX files are (default: next to each checkpoint)")
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    entry, puzzle, ladder = load_ladder(args.puzzle, args.ladder, args.radius)
    notation = entry.notation(ladder.alg)
    metric = notation.metrics[0][0]
    names = [r.spec.name for r in ladder.rungs]
    ort_fns = {}
    qrungs: dict[str, QRung] = {}
    for item in args.q:
        name, path = item.split("=", 1)
        rung = ladder.rungs[names.index(name)]
        rq = QRung.from_checkpoint(rung.quotient, path)
        rq.width, rq.rerank, rq.recheck = args.width, args.rerank, args.recheck
        qrungs[name] = rq
        if args.backend == "ort":
            from core.qrung_export import OrtQV
            p = Path(path)
            d = Path(args.onnx_dir) if args.onnx_dir else p.parent / "onnx"
            f = d / (p.stem + (".int8.onnx" if args.int8 else ".onnx"))
            rq.qv = OrtQV(f, rq.tq, threads=args.threads)
            ort_fns[name] = rq.qv
        rung.heuristic = rq
        print(f"rung {name}: Q network {path} ({rq.cfg.res_dim}x{rq.cfg.num_blocks}) on {rq.device}"
              + (f", ONNX Runtime {'int8' if args.int8 else 'fp32'} {args.threads} threads" if args.backend == "ort" else ""),
              flush=True)
    if not args.q and not args.baseline:
        sys.exit("give --q rung=checkpoint (one or more) or --baseline")

    scr = [list(m) for _d, m in deep_scrambles(AcceptanceConfig(n_states=args.n, seed=args.seed), puzzle.num_moves)]
    loaded_mb = ram_mb()
    reset_gpu_peak()
    schedule = None if args.q else SearchSchedule.standard()
    rows = []
    # warm-up (CUDA kernels, ONNX sessions): one solve not counted
    try:
        ladder.solve(puzzle.apply_word(puzzle.goal, scr[0]), schedule=schedule, time_limit=args.time_limit,
                     beam=None if not args.q else args.width)
    except (RungFailure, SearchTimeout):
        pass
    for k in ort_fns.values():
        k.seconds, k.rows, k.calls = 0.0, 0, 0
    for i, moves in enumerate(scr):
        state = puzzle.apply_word(puzzle.goal, moves)
        t0 = time.time()
        try:
            word, per = ladder.solve(state, schedule=schedule, time_limit=args.time_limit,
                                     beam=None if not args.q else args.width)
            ok = bool(np.array_equal(puzzle.apply_word(state, list(word)), puzzle.goal))
            length = int(notation.lengths(word)[metric]) if ok else None
        except (RungFailure, SearchTimeout) as err:
            ok, length, per = False, None, str(err)
        dt = time.time() - t0
        rows.append({"i": i, "ok": ok, "length": length, "seconds": round(dt, 3), "per_rung": per})
        print(f"  {i:3d}: {'ok ' if ok else 'FAIL'} {length} {metric}  {dt:6.2f} s  {per}", flush=True)
    ok = [r for r in rows if r["ok"]]
    summary = {"puzzle": args.puzzle, "n": len(rows), "solved": len(ok),
               "mean_length": float(np.mean([r["length"] for r in ok])) if ok else None,
               "median_length": float(np.median([r["length"] for r in ok])) if ok else None,
               "mean_seconds": float(np.mean([r["seconds"] for r in rows])),
               "max_seconds": float(np.max([r["seconds"] for r in rows])),
               "metric": metric, "q": args.q, "baseline": args.baseline, "width": args.width, "rerank": args.rerank,
               "backend": args.backend, "int8": args.int8, "threads": args.threads,
               "device": "cuda" if cuda_in_use() else "cpu", **memory_summary(loaded_mb)}
    if args.recheck is not None:
        summary["recheck"] = args.recheck
        summary["recheck_log"] = {n: [list(t) for t in r.recheck_log] for n, r in qrungs.items()}
    if ort_fns:
        summary["network_seconds_per_solve"] = sum(k.seconds for k in ort_fns.values()) / len(rows)
        summary["rows_per_solve"] = sum(k.rows for k in ort_fns.values()) / len(rows)
    print(json.dumps(summary, indent=1), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
