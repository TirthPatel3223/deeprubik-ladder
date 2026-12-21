"""Train a FRESH value network for one learned rung with the 2026-12-16 options (walk curriculum, LHBL targets,
search-path labels), next to the ladder's own network, which is never touched.

    python scripts/bootstrap_rung.py --rung ring --tag B --target-mode lhbl --curriculum 18
    python scripts/bootstrap_rung.py --rung ring --tag C --target-mode lhbl --curriculum 18 --path-searches 16

Writes data/experiments/rung_bootstrap/<puzzle>_<rung>/<tag>.pt (saved every 5 updates and at the end), a copy at
``--snapshot`` minutes of training (<tag>_<snapshot>min.pt) and <tag>.log. Started again with the same tag it continues
from <tag>.pt (``--fresh`` starts over). The network's size and data settings default to those of the Maltese ladder's
ring network (data/ladders/learned_r7/rung04_ring.pt: 1000 x 3, 200,000 states and 100 iterations per update, walks
up to 35, target copy at loss 0.06 or every 4 updates), so only the new options differ.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from core.davi import DaviConfig, RungValue, add_target_arguments, target_arguments  # noqa: E402
from core.ladder import Ladder  # noqa: E402
from core.landing import LandingValue, joint_quotients  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.structure import analyse  # noqa: E402
from puzzles.registry import get_puzzle  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", default="maltese")
    ap.add_argument("--ladder", default="learned")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--rung", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--minutes", type=float, default=45.0, help="training time in all")
    ap.add_argument("--snapshot", type=float, default=28.5, help="also keep the network at this much training time")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--res-dim", type=int, default=1000)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--states", type=int, default=200_000)
    ap.add_argument("--itrs", type=int, default=100)
    ap.add_argument("--walk", type=int, default=35)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss-thresh", type=float, default=0.06)
    ap.add_argument("--force-sync", type=int, default=4)
    ap.add_argument("--curriculum", type=float, default=0.0, help="minutes over which walks grow to --walk (0: off)")
    ap.add_argument("--walk-min", type=int, default=5)
    ap.add_argument("--path-searches", type=int, default=0, help="search-path label searches per update (0: off)")
    ap.add_argument("--path-width", type=int, default=1024)
    ap.add_argument("--path-seconds", type=float, default=2.0)
    ap.add_argument("--path-share", type=float, default=0.15)
    ap.add_argument("--path-buffer", type=int, default=100_000)
    ap.add_argument("--landing-next", default=None,
                    help="checkpoint of the NEXT rung's network: train a landing-aware value (core/landing.py)")
    ap.add_argument("--next-solved-share", type=float, default=0.25,
                    help="landing: share of training walks that start with the next rung solved")
    add_target_arguments(ap)
    args = ap.parse_args()

    entry = get_puzzle(args.puzzle)
    specs = entry.ladders()[args.ladder]
    names = [s.name for s in specs]
    index = names.index(args.rung)
    puzzle = entry.build()
    model = build_point_model(puzzle)
    ladder = Ladder(model, analyse(model), specs, mitm_radius=args.radius, log=lambda _m: None)
    ladder.build(cache_dir=entry.cache_dir(args.ladder, args.radius), upto=index + 2 if args.landing_next else index + 1)
    rung = ladder.rungs[index]
    q = rung.quotient
    make = lambda cfg: RungValue(q, cfg)  # noqa: E731
    if args.landing_next:
        # core/landing.py: this rung's pieces and the next rung's, this rung's actions, the goal worth V_next
        nxt = ladder.rungs[index + 1]
        joint, joint_next = joint_quotients(rung.features, rung.actions, nxt.features, nxt.actions)
        lab = ladder.structure.decode(puzzle.apply_word(puzzle.goal, [int(m) for m in np.random.default_rng(0).integers(
            0, puzzle.num_moves, 200)]))
        assert np.array_equal(joint.project(lab)[q.n_slots:], nxt.quotient.project(lab)), "next rung's slots differ"
        next_value = RungValue.from_checkpoint(nxt.quotient, args.landing_next)
        q = joint
        make = lambda cfg: LandingValue(joint, joint_next, rung.quotient.n_slots, next_value, cfg,  # noqa: E731
                                        next_solved_share=args.next_solved_share)

    out_dir = Path("data/experiments/rung_bootstrap") / f"{args.puzzle}_{args.rung}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{args.tag}.pt"
    log_file = (out_dir / f"{args.tag}.log").open("a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    if ckpt.exists() and not args.fresh:
        value = make(DaviConfig(**torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"])).load(ckpt)
        log(f"continuing {ckpt} at update {value.update}, {value.trained_seconds / 60:.1f} min trained")
    else:
        cfg = DaviConfig(res_dim=args.res_dim, num_blocks=args.blocks, batch_size=args.batch,
                         states_per_update=args.states, itrs_per_update=args.itrs, walk_max=args.walk, lr=args.lr,
                         loss_thresh=args.loss_thresh, force_sync=args.force_sync, max_updates=1_000_000,
                         walk_curriculum=args.curriculum, walk_min=args.walk_min,
                         path_searches=args.path_searches, path_width=args.path_width, path_seconds=args.path_seconds,
                         path_share=args.path_share, path_buffer=args.path_buffer, **target_arguments(args))
        value = make(cfg)
        log(f"fresh network for rung {index} [{args.rung}] of {entry.title}: {q.n_slots} slots, {q.n_actions} actions"
            + (f", landing on {args.landing_next} ({q.n_slots - rung.quotient.n_slots} next-rung slots, "
               f"{100 * args.next_solved_share:.0f}% of starts with it solved)" if args.landing_next else "")
            + f"; config {cfg}")
    value.fingerprint = rung.info["fingerprint"]["actions"]
    for stop in sorted({args.snapshot, args.minutes}):
        if stop <= 0 or stop > args.minutes:
            continue
        left = 60 * stop - value.trained_seconds
        if left > 0:
            value.train(max_updates=1_000_000, log=log, checkpoint=ckpt, time_limit=left)
        if stop == args.snapshot and stop < args.minutes:
            snap = out_dir / f"{args.tag}_{args.snapshot:g}min.pt"
            if not snap.exists():
                shutil.copyfile(ckpt, snap)
                log(f"snapshot {snap} at update {value.update}, {value.trained_seconds / 60:.1f} min trained")
    log(f"done: update {value.update}, {value.trained_seconds / 60:.1f} min trained, {ckpt}")


if __name__ == "__main__":
    main()
