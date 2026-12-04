"""Training speed of the token V network by size: states per second and peak GPU memory, per puzzle.

    python scripts/bench_token_net.py                                  # the laptop (results of 2026-11-30 below)
    python scripts/bench_token_net.py --compile --batches 2048         # Colab: with torch.compile, a true batch of 2048

Each configuration trains on real piece-token states of the Maltese (73 tokens) and the Tangram Cube Extreme (104,
close to the 5x5x5's 116) for ``--seconds``, at the largest of ``--batches`` that fits. Use it to choose a Colab GPU by
states per second per compute unit (docs/universal_network.md, multi-puzzle test).

Measured on the laptop's RTX 5070 Ti (12 GB), 2026-11-30, states/s (batch): 2.75 M 12,900 (2048) / 8,400 (2048);
7.5 M 7,000 (2048) / 4,600 (1024); 16.8 M 4,400 (1024) / 3,000 (1024); 22.7 M 3,300 (1024) / 2,200 (512);
40.3 M 2,300 (512) / 1,600 (512); 61.3 M 1,500 (512) / out of memory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def puzzle_pair(name: str, device: str):
    from core.ladder import Ladder
    from core.perm_model import build_point_model
    from core.pieces import build_piece_spec
    from core.structure import analyse
    from core.tokens import TorchPair, build_token_spec, geometry_for
    from core.whole import WholePuzzle
    from puzzles.registry import get_puzzle

    entry = get_puzzle(name)
    model = build_point_model(entry.build())
    ladder = Ladder(model, analyse(model), entry.ladders()["learned"], mitm_radius=7, log=lambda _m: None)
    ladder.build(cache_dir=entry.cache_dir("learned", 7))
    wp = WholePuzzle(ladder, mask="rung")
    frames, empty, axes = geometry_for(name)
    spec = build_token_spec(wp, frames, empty, name=name, axes=axes)
    return TorchPair(wp, spec, device, pieces=build_piece_spec(wp, frames, axes))


def main() -> None:
    from core.token_multi import STUDENT_CONFIG
    from core.token_net import TokenNet, TokenNetConfig, TokenValue

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="192x4,256x6,384x6,384x8,512x8,512x12")
    ap.add_argument("--puzzles", default="maltese,tangram_extreme")
    ap.add_argument("--batches", default="2048,1024,512")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", default=None, help="write the results as JSON here")
    args = ap.parse_args()
    dev = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}", flush=True)
    results = {"gpu": gpu, "compile": args.compile, "rows": []}
    for name in args.puzzles.split(","):
        tp = puzzle_pair(name, dev)
        x = tp.tq.goal_batch(8192)
        for _ in range(80):
            x = tp.tq.step(x, torch.randint(0, len(tp.wp.actions), (x.shape[0],), device=dev))
        print(f"== {name}: {tp.pview.D} piece tokens", flush=True)
        for cfg_s in args.configs.split(","):
            d, layers = (int(v) for v in cfg_s.split("x"))
            for batch in (int(b) for b in args.batches.split(",")):
                net = opt = None
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    net = TokenNet(TokenNetConfig(**{**STUDENT_CONFIG, "d": d, "layers": layers})).to(dev)
                    if args.compile:
                        net.encode = torch.compile(net.encode, dynamic=True)
                    tv = TokenValue(net, tp, None)
                    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
                    params = sum(p.numel() for p in net.parameters()) / 1e6

                    def step() -> None:
                        idx = torch.randint(0, x.shape[0], (batch,), device=dev)
                        view, vis = tv.inputs(x[idx])
                        with tv._autocast():
                            _, _, r = net.encode(view, vis)
                        opt.zero_grad(set_to_none=True)
                        r.float().pow(2).mean().backward()
                        opt.step()

                    for _ in range(3 if not args.compile else 10):
                        step()
                    torch.cuda.synchronize()
                    t, n = time.time(), 0
                    while time.time() - t < args.seconds:
                        step()
                        n += 1
                    torch.cuda.synchronize()
                    rate = n * batch / (time.time() - t)
                    peak = torch.cuda.max_memory_allocated() / 2 ** 30
                    print(f"  {d:4d} x {layers:2d}: {params:6.2f} M  batch {batch:5d}  {rate:8.0f} states/s  peak {peak:5.2f} GB",
                          flush=True)
                    results["rows"].append({"puzzle": name, "d": d, "layers": layers, "params_m": round(params, 2),
                                            "batch": batch, "states_per_s": round(rate), "peak_gb": round(peak, 2)})
                    break
                except torch.OutOfMemoryError:
                    print(f"  {d:4d} x {layers:2d}: out of memory at batch {batch}", flush=True)
                finally:
                    del net, opt
                    torch.cuda.empty_cache()
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
