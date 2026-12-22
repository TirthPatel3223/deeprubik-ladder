"""Training speed of the token network by size: states per second and peak GPU memory, per puzzle.

    python tools/colab/bench_token_net.py                                  # the laptop (results of 2026-11-30 below)
    python tools/colab/bench_token_net.py --compile --batches 2048         # Colab: with torch.compile, a true batch of 2048

Each size trains on real piece-token states of the Maltese (73 tokens) and the Tangram Cube Extreme (104, close to the
5x5x5's 116) for ``--seconds``, at the largest of ``--batches`` that fits. Use it to choose a Colab GPU by states per second
per compute unit (docs/universal_network.md, multi-puzzle test).

Measured on the laptop's RTX 5070 Ti (12 GB), 2026-11-30, states/s (batch): 2.75 M 12,900 (2048) / 8,400 (2048);
7.5 M 7,000 (2048) / 4,600 (1024); 16.8 M 4,400 (1024) / 3,000 (1024); 22.7 M 3,300 (1024) / 2,200 (512);
40.3 M 2,300 (512) / 1,600 (512); 61.3 M 1,500 (512) / out of memory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deeprubik.tokens.distil.config import STUDENT  # noqa: E402
from deeprubik.tokens.env import PairedEnv  # noqa: E402
from deeprubik.tokens.net import TokenNet, TokenNetConfig  # noqa: E402
from deeprubik.tokens.tasks import paired_env  # noqa: E402
from deeprubik.tokens.value import TokenValue  # noqa: E402
from deeprubik.whole.shaping import Baseline, ShapingConfig  # noqa: E402
from deeprubik.whole.sources import open_source  # noqa: E402


def measure(env: PairedEnv, states: torch.Tensor, cfg: TokenNetConfig, batch: int, seconds: float, compiled: bool) -> dict:
    """Train a new network of this size for a while. Raises ``torch.OutOfMemoryError`` if the batch does not fit."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net = TokenNet(cfg).to(env.device)
    if compiled:
        net.encode = torch.compile(net.encode, dynamic=True)
    value = TokenValue(net, env, Baseline(ShapingConfig(), env))
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-4)

    def step() -> None:
        some = states[torch.randint(0, states.shape[0], (batch,), device=env.device)]
        with value.autocast():
            r = value.encode(some).r
        optimiser.zero_grad(set_to_none=True)
        r.float().pow(2).mean().backward()
        optimiser.step()

    for _ in range(10 if compiled else 3):                     # kernels are compiled and memory is set up
        step()
    torch.cuda.synchronize()
    began, steps = time.time(), 0
    while time.time() - began < seconds:
        step()
        steps += 1
    torch.cuda.synchronize()
    return {"d": cfg.d, "layers": cfg.layers, "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
            "batch": batch, "states_per_s": round(steps * batch / (time.time() - began)),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="192x4,256x6,384x6,384x8,512x8,512x12", help="width x layers, joined by commas")
    ap.add_argument("--puzzles", default="maltese,tangram_extreme")
    ap.add_argument("--batches", default="2048,1024,512", help="tried in turn until one fits")
    ap.add_argument("--seconds", type=float, default=8.0, help="per size")
    ap.add_argument("--compile", action="store_true", help="torch.compile the encoder (Linux)")
    ap.add_argument("--out", default=None, help="write the results as JSON here")
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}", flush=True)
    rows = []
    for name in args.puzzles.split(","):
        env = paired_env(open_source(name), "cuda", pieces=True)
        states = env.goal_batch(8192)
        for _ in range(80):
            states = env.step(states, torch.randint(0, env.n_actions, (states.shape[0],), device=env.device))
        print(f"== {name}: {env.pieces.D} piece tokens", flush=True)
        for size in args.sizes.split(","):
            d, layers = (int(v) for v in size.split("x"))
            for batch in (int(b) for b in args.batches.split(",")):
                try:
                    row = measure(env, states, replace(STUDENT, d=d, layers=layers), batch, args.seconds, args.compile)
                except torch.OutOfMemoryError:
                    print(f"  {size:>7s}: out of memory at batch {batch}", flush=True)
                    continue
                rows.append({"puzzle": name, **row})
                print(f"  {size:>7s}: {row['params_m']:6.2f} M  batch {batch:5d}  {row['states_per_s']:8d} states/s  peak "
                      f"{row['peak_gb']:5.2f} GB", flush=True)
                break
    if args.out:
        Path(args.out).write_text(json.dumps({"gpu": gpu, "compile": args.compile, "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
