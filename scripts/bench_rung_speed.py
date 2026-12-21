"""Training speed of one learned rung on this machine: updates per minute with the autopilot's settings, and how an
update's time splits between making data (walks + one-step targets) and the network's training iterations.

    python scripts/bench_rung_speed.py --run data/auto/megaminx-faces/subgroup_m12_45 --rung 2 --res-dim 512 --blocks 3 \
        --walk 400 --seconds 180

Compares machines on equal work (the autopilot itself is budgeted by wall-clock minutes)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.autotrain import AutoTrainConfig  # noqa: E402
from core.davi import DaviConfig, RungValue  # noqa: E402
from train_rung_q import load_ladder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="a scripts/auto.py run folder")
    ap.add_argument("--rung", type=int, required=True, help="rung index")
    ap.add_argument("--res-dim", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--walk", type=int, default=400)
    ap.add_argument("--seconds", type=float, default=180.0)
    args = ap.parse_args()

    t = AutoTrainConfig()
    _entry, _puzzle, ladder = load_ladder(args.run, "", 7)
    q = ladder.rungs[args.rung].quotient
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {torch.cuda.get_device_name() if dev == 'cuda' else 'cpu'}; rung {args.rung} "
          f"[{ladder.rungs[args.rung].spec.name}]: {q.n_slots} slots, {q.n_actions} actions", flush=True)
    value = RungValue(q, DaviConfig(res_dim=args.res_dim, num_blocks=args.blocks, batch_size=t.batch_size,
                                    states_per_update=t.states_per_update, itrs_per_update=t.itrs_per_update,
                                    walk_max=args.walk, lr=t.lr, loss_thresh=t.loss_thresh, force_sync=t.force_sync),
                      dev)

    def sync() -> None:
        if dev == "cuda":
            torch.cuda.synchronize()

    value.train(max_updates=2, log=lambda _m: None)          # warm-up (kernels, allocator)
    sync()
    # the split of one update
    t0 = time.time(); states, cost = value.scramble(t.states_per_update); sync(); t_walk = time.time() - t0
    t0 = time.time(); value.bellman_targets(states); sync(); t_targets = time.time() - t0
    start_updates, t0 = value.update, time.time()
    value.train(max_updates=10**9, log=lambda _m: None, time_limit=args.seconds)
    sync()
    minutes = (time.time() - t0) / 60
    n = value.update - start_updates
    per = minutes * 60 / n
    print(f"walks {t_walk:.2f} s + targets {t_targets:.2f} s per update; whole update {per:.2f} s "
          f"(so ~{max(0.0, per - t_walk - t_targets):.2f} s of training iterations)")
    print(f"RESULT {n / minutes:.1f} updates per minute ({n} in {minutes:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
