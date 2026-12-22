"""Solve Curvy Copter Plus simulator scrambles with Q-and-V networks on every learned stage, and compare.

    # Q networks (PyTorch, GPU)
    python scripts/eval_curvy_q.py --n 50
    # as a browser would: CPU only, ONNX Runtime 8-bit, 4 threads (exports the ONNX files first)
    CUDA_VISIBLE_DEVICES=-1 python scripts/eval_curvy_q.py --n 50 --backend ort --int8 --export
    # the solver as it is (value networks), for the reference numbers
    python scripts/eval_curvy_q.py --n 50 --baseline

Stages: the shape rung (core/qmasked.py, data/qrung/curvy_copter_plus/shape.pt), then the home-shape ladder whose
learned rungs orbit14_full and orbit13_full use core/qrung.py networks (data/qrung/curvy_copter_plus_home/), its
table rungs as they are. Every solution is replayed move by move through the legality oracle and must end solved
(puzzles/curvy/plus_solver.py does this). The scrambles are the final test set (scrambles.json, the simulator's own
generator), as scripts/test_curvy_plus.py uses them.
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

from core.qmasked import MaskedQRung, masked_q_beam  # noqa: E402
from core.memstat import memory_summary, ram_mb, reset_gpu_peak  # noqa: E402
from core.qrung import QRung  # noqa: E402
from puzzles.curvy.oracle import CurvyOracle, load_facts  # noqa: E402
from puzzles.curvy.plus_solver import PlusSolver, ShapeEnv, SolveError, load_home_ladder, load_shape_rung  # noqa: E402
from puzzles.curvy.scrambles import load_scrambles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / "data" / "qrung"


class QShape:
    """The ``beam`` that PlusSolver.shape_phase calls, by the masked Q search."""

    def __init__(self, rung: MaskedQRung, rerank: int, qv_fn=None) -> None:
        self.rung, self.rerank, self.qv_fn = rung, rerank, qv_fn

    def beam(self, start, width, max_steps, weight=0.6):
        return masked_q_beam(self.rung, start, width=width, max_steps=max_steps, weight=weight, rerank=self.rerank,
                             qv_fn=self.qv_fn)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--shape", default=str(QDIR / "curvy_copter_plus" / "shape.pt"))
    ap.add_argument("--home", action="append", default=None,
                    help="rung=checkpoint (default: orbit14_full and orbit13_full in data/qrung/curvy_copter_plus_home)")
    ap.add_argument("--shape-width", type=int, default=1000)
    ap.add_argument("--width", type=int, default=1024, help="home rungs' Q search width")
    ap.add_argument("--rerank", type=int, default=4)
    ap.add_argument("--backend", choices=("torch", "ort"), default="torch")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--export", action="store_true", help="write the ONNX files first (next to each checkpoint)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    oracle = CurvyOracle(load_facts("curvy_copter_plus"))
    ladder, _home, words = load_home_ladder()
    names = [r.spec.name for r in ladder.rungs]
    home = args.home or [f"{r}={QDIR / 'curvy_copter_plus_home' / (r + '.pt')}" for r in ("orbit14_full", "orbit13_full")]
    ort_fns = []
    if args.baseline:
        shape = load_shape_rung(oracle)
        shape_width = 2000
    else:
        env = ShapeEnv(oracle)
        srung = MaskedQRung.from_checkpoint(env, args.shape)
        srung.net.to(oracle.device)
        qv_fn = None
        if args.backend == "ort":
            from core.qrung_export import OrtMaskedQV, export_onnx
            p = Path(args.shape)
            f = p.parent / "onnx" / f"{p.stem}.onnx"
            if args.export:
                print("export shape:", export_onnx(srung.net.cpu(), f, pose_set=(oracle.n_pieces, oracle.n_poses)),
                      flush=True)
                srung.net.to(oracle.device)
            qv_fn = OrtMaskedQV(f.with_name(f.stem + ".int8.onnx") if args.int8 else f, env, args.threads)
            ort_fns.append(qv_fn)
        shape = QShape(srung, args.rerank, qv_fn)
        shape_width = args.shape_width
        for item in home:
            name, path = item.split("=", 1)
            rung = ladder.rungs[names.index(name)]
            rq = QRung.from_checkpoint(rung.quotient, path)
            rq.width, rq.rerank = args.width, args.rerank
            if args.backend == "ort":
                from core.qrung_export import OrtQV, export_onnx
                p = Path(path)
                f = p.parent / "onnx" / f"{p.stem}.onnx"
                if args.export:
                    print(f"export {name}:", export_onnx(rq.net, f), flush=True)
                rq.qv = OrtQV(f.with_name(f.stem + ".int8.onnx") if args.int8 else f, rq.tq, args.threads)
                ort_fns.append(rq.qv)
            rung.heuristic = rq
    solver = PlusSolver(oracle, shape, ladder, words)
    sc = load_scrambles(oracle)
    loaded_mb = ram_mb()
    reset_gpu_peak()
    states = sc["states"][:args.n]
    rows = []
    for i, s in enumerate(states):
        t0 = time.time()
        try:
            sol = solver.solve(s, shape_width=shape_width, beam=None if args.baseline else args.width, widen=2)
            r = {"i": i, "ok": True, "moves": len(sol.word), "shape_moves": sol.shape_moves,
                 "per_rung": sol.per_rung, "seconds": round(time.time() - t0, 2)}
        except SolveError as e:
            r = {"i": i, "ok": False, "error": str(e), "seconds": round(time.time() - t0, 2)}
        rows.append(r)
        print(f"  {i:3d}: " + (f"ok {r['moves']} moves (shape {r['shape_moves']}) {r['seconds']} s" if r["ok"]
                               else f"FAIL {r['error']} {r['seconds']} s"), flush=True)
    ok = [r for r in rows if r["ok"]]
    summary = {"n": len(rows), "solved": len(ok),
               "mean_moves": float(np.mean([r["moves"] for r in ok])) if ok else None,
               "mean_shape_moves": float(np.mean([r["shape_moves"] for r in ok])) if ok else None,
               "mean_seconds": float(np.mean([r["seconds"] for r in rows])),
               "max_seconds": float(np.max([r["seconds"] for r in rows])),
               "baseline": args.baseline, "backend": args.backend, "int8": args.int8, "threads": args.threads,
               "width": args.width, "shape_width": shape_width, "rerank": args.rerank, "device": str(oracle.device),
               **memory_summary(loaded_mb)}
    if ort_fns:
        summary["network_seconds_per_solve"] = sum(f.seconds for f in ort_fns) / len(rows)
    print(json.dumps(summary, indent=1), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
