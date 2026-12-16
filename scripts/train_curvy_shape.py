"""Train the Curvy Copter Plus shape rung by masked DAVI (core/masked_davi.py) on the batched legality oracle.

The rung's goal is the cube shape (every piece in a home placement, any twist). Legality, moves and the goal all
come from the engine's exported facts (puzzles/curvy/oracle.py); nothing about the puzzle is written here.

    python scripts/train_curvy_shape.py --minutes 120 [--walk-max 50] [--resume]

Every ``test_every`` updates it reports greedy descent on fresh walks of every length, and a beam search from a
few deep scrambles (40,000 proposed tokens each, the acceptance convention). The checkpoint
(data/partial/curvy_copter_plus/shape_davi.pt) is written every few updates and at the end, so the run can be
stopped at any time without losing its network.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.masked_davi import MaskedDavi, MaskedDaviConfig  # noqa: E402
from puzzles.curvy.oracle import NTOK, CurvyOracle, load_facts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class ShapeEnv:
    """The oracle as a masked-DAVI environment: the goal is the cube shape. Walks start at home, or, given a pool,
    at random cube-shape states drawn from it (the goal set in its spread of twists and arrangements)."""

    def __init__(self, oracle: CurvyOracle, pool: torch.Tensor | None = None, seed: int = 0) -> None:
        self.o = oracle
        self.device = oracle.device
        self.n_poses, self.n_pieces = oracle.n_poses, oracle.n_pieces
        self.inverse = oracle.turn_inverse
        self.pool = pool
        self.gen = torch.Generator(device=oracle.device).manual_seed(seed + 7)

    def home(self, n: int) -> torch.Tensor:
        if self.pool is None:
            return self.o.home(n)
        idx = torch.randint(0, self.pool.shape[0], (n,), generator=self.gen, device=self.device)
        return self.pool[idx]

    def resolve(self, states: torch.Tensor) -> torch.Tensor:
        return self.o.resolve(states)

    def apply(self, states: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        return self.o.apply(states, moves)

    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        return self.o.is_home_shape(states)


def deep_scrambles(oracle: CurvyOracle, n: int, proposals: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=oracle.device).manual_seed(seed)
    return oracle.walk(n, proposals, generator=gen)


def make_test(env: ShapeEnv, deep: torch.Tensor, walk_max: int, beam_width: int, beam_steps: int,
              sim: torch.Tensor | None = None):
    def test(davi: MaskedDavi) -> dict:
        out = {}
        t0 = time.time()
        states, cost = davi.walks(200, walk_max)                      # 200 walks, every depth 1..walk_max
        solved, steps = davi.greedy(states, max_steps=3 * walk_max)
        out["test_greedy_solved"] = float(solved.float().mean())
        if bool(solved.any()):
            out["test_greedy_steps_over_walk"] = float((steps[solved] / cost[solved].clamp(min=1)).mean())
        deepest = cost >= walk_max - 5
        out["test_greedy_solved_deepest"] = float(solved[deepest].float().mean())
        lengths = []
        for s in deep:
            path = davi.beam(s, beam_width, beam_steps)
            lengths.append(len(path) if path is not None else None)
        found = [x for x in lengths if x is not None]
        out["test_deep_solved"] = f"{len(found)}/{len(lengths)}"
        if found:
            out["test_deep_mean_moves"] = float(sum(found) / len(found))
        if sim is not None:                                            # the simulator's own scrambles
            got = [davi.beam(s, beam_width, beam_steps) for s in sim]
            ok = [len(p) for p in got if p is not None]
            out["test_sim_solved"] = f"{len(ok)}/{len(got)}"
            if ok:
                out["test_sim_mean_moves"] = round(float(sum(ok) / len(ok)), 2)
        out["test_seconds"] = time.time() - t0
        return out
    return test


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--max-updates", type=int, default=100_000)
    ap.add_argument("--walk-max", type=int, default=50)
    ap.add_argument("--walkers", type=int, default=8000)
    ap.add_argument("--res-dim", type=int, default=1000)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--deep", type=int, default=8, help="deep scrambles for the beam test")
    ap.add_argument("--deep-proposals", type=int, default=40_000)
    ap.add_argument("--beam-width", type=int, default=2000)
    ap.add_argument("--beam-steps", type=int, default=150)
    ap.add_argument("--checkpoint", default=str(ROOT / "data" / "partial" / "curvy_copter_plus" / "shape_davi.pt"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--test-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-pool", type=int, default=0,
                    help="walks start at this many random cube-shape states (home-puzzle moves from home); 0: at home")
    ap.add_argument("--start-rounds", type=int, default=30, help="random home-puzzle moves per pool state")
    ap.add_argument("--sim-test", type=int, default=0,
                    help="also test the beam on this many simulator scrambles from scrambles_monitor.json (seeds apart from the "
                         "final test's scrambles.json)")
    ap.add_argument("--lr", type=float, default=None, help="base learning rate (default: the config's); it decays with the iteration count, which --resume keeps")
    ap.add_argument("--target-mode", choices=("one_step", "lhbl"), default="one_step",
                    help="lhbl: part of the states come from limited-horizon searches (core/lhbl.py, masked)")
    ap.add_argument("--search-expansions", type=int, default=20)
    ap.add_argument("--search-weight", type=float, default=0.3, help="0 is greedy best-first search, 1 is A*")
    ap.add_argument("--search-share", type=float, default=0.2)
    ap.add_argument("--snapshot-at", type=int, default=0, help="also save the network, apart from the checkpoint, at this update")
    args = ap.parse_args()

    oracle = CurvyOracle(load_facts("curvy_copter_plus"))
    pool = None
    if args.start_pool:
        from puzzles.curvy.plus_home import cube_shape_pool
        t0 = time.time()
        pool = cube_shape_pool(oracle, args.start_pool, rounds=args.start_rounds, seed=args.seed)
        print(f"start pool: {args.start_pool:,} cube-shape states, {args.start_rounds} home moves each "
              f"({time.time() - t0:.0f} s)", flush=True)
    env = ShapeEnv(oracle, pool, seed=args.seed)
    cfg = MaskedDaviConfig(res_dim=args.res_dim, num_blocks=args.blocks, walk_max=args.walk_max,
                           walkers=args.walkers, seed=args.seed, test_every=args.test_every,
                           target_mode=args.target_mode, search_expansions=args.search_expansions,
                           search_weight=args.search_weight, search_share=args.search_share,
                           **({"lr": args.lr} if args.lr is not None else {}))
    davi = MaskedDavi(env, cfg)
    if args.resume and Path(args.checkpoint).is_file():
        davi.load(args.checkpoint)
    log_path = Path(args.checkpoint).with_suffix(".log.txt")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    deep = deep_scrambles(oracle, args.deep, args.deep_proposals, seed=12345)
    log(f"Curvy Copter Plus shape rung, masked DAVI on {oracle.device}: {oracle.n_poses} poses, {NTOK} tokens; "
        f"walks start at {'home' if pool is None else f'{pool.shape[0]:,} random cube-shape states'}; "
        f"config {json.dumps(cfg.__dict__)}; {args.deep} deep scrambles of {args.deep_proposals} proposals "
        f"({int((~oracle.is_home_shape(deep)).sum())} off the cube shape)")
    sim = None
    if args.sim_test:
        from puzzles.curvy.scrambles import load_scrambles, scrambles_path
        monitor = scrambles_path(oracle.name).with_name("scrambles_monitor.json")      # not the final test's set
        sim = torch.as_tensor(load_scrambles(oracle, monitor)["states"][:args.sim_test], device=oracle.device).long()
    test = make_test(env, deep, args.walk_max, args.beam_width, args.beam_steps, sim)
    snaps = {args.snapshot_at: Path(args.checkpoint).with_name(Path(args.checkpoint).stem + f"_u{args.snapshot_at}.pt")} \
        if args.snapshot_at else None
    davi.train(args.max_updates, log=log, checkpoint=args.checkpoint, time_limit=args.minutes * 60, test=test,
               snapshots=snaps)
    log(f"done: {davi.update} updates; checkpoint {args.checkpoint}")


if __name__ == "__main__":
    main()
