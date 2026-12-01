"""Train the token network on one puzzle by Q-learning (core/token_q.py), testing it as it goes.

    python scripts/train_tokens.py --puzzle tangram_extreme --minutes 180
    python scripts/train_tokens.py --puzzle tangram_extreme --init data/universal/probe/tangram_extreme/gateA.pt

docs/universal_network.md, Gate B. The ladder supplies the macros, the phases (rung mask) and the potential H.
The network sees only tokens. Every ``--round-minutes`` the network solves the test states (deep scrambles, seed 1,
as in scripts/train_whole.py) with the Q-ranked search, and the best network so far is kept beside the checkpoint.
Training stops at ``--minutes``, or once every test state is solved and three tests in a row have not shortened the
solutions by 1%.

``--init`` starts from a distilled or pretrained network (a probe's .pt or another run's checkpoint). Its weights
become both the online and the first target network.

Rerunning with the same ``--out`` (without ``--fresh``) resumes. The checkpoint's training time counts, including any
after the record's last save. An interrupted round is finished first, or only tested if its training was done.

The target rule (``--v-target``, ``--top``, ``--explore``, ``--all-below``), the ranking loss (``--rank-weight``) and
the learning-rate decay over the whole run (``--lr-decay cosine``) are the options of core/token_q.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import AcceptanceConfig, deep_scrambles, solve_time_limit  # noqa: E402
from core.ladder import Ladder  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.structure import analyse  # noqa: E402
from core.token_net import TokenNet, TokenNetConfig  # noqa: E402
from core.token_q import TokenQ, TokenQConfig, TokenSolver, cosine_factor  # noqa: E402
from core.pieces import build_piece_spec  # noqa: E402
from core.tokens import TorchPair, build_token_spec, geometry_for  # noqa: E402
from core.whole import PhaseSampler, TorchBaseline, WholeConfig, WholePuzzle  # noqa: E402
from puzzles.registry import get_puzzle  # noqa: E402
from scripts.train_whole import MEASURED_RUNG_COSTS, better, run_tests  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", default="tangram_extreme")
    ap.add_argument("--ladder", default="learned")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--baseline", default="gated", choices=("none", "pieces", "gated", "smooth"))
    ap.add_argument("--rung-costs", default=None, help="comma-separated mean cost per rung (default: measured)")
    ap.add_argument("--init", default=None, help="start from this network (probe .pt or a run's checkpoint)")
    ap.add_argument("--minutes", type=float, default=180.0)
    ap.add_argument("--round-minutes", type=float, default=15.0)
    ap.add_argument("--test-states", type=int, default=16)
    ap.add_argument("--test-time", type=float, default=None, help="seconds per test state (default: 60 s scaled by the puzzle's size, core.acceptance.solve_time_limit)")
    ap.add_argument("--beam", type=int, default=4096)
    ap.add_argument("--weight", type=float, default=0.3)
    ap.add_argument("--rerank", type=int, default=2)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-effect", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--home", action="store_true", help="also give the network the home distances (core/tokens.py)")
    ap.add_argument("--generators", action="store_true", help="group 2: generator tokens in the encoder (core/token_net.py)")
    ap.add_argument("--dec-layers", type=int, default=0, help="group 3: action-token decoder blocks (0 = the MLP advantage head)")
    ap.add_argument("--d-dec", type=int, default=96, help="width of the action tokens")
    ap.add_argument("--dec-heads", type=int, default=4)
    ap.add_argument("--pieces", action="store_true", help="group 1 as piece tokens (core/pieces.py) instead of stickers")
    ap.add_argument("--states", type=int, default=TokenQConfig.states_per_update)
    ap.add_argument("--itrs", type=int, default=TokenQConfig.itrs_per_update)
    ap.add_argument("--lr", type=float, default=TokenQConfig.lr)
    ap.add_argument("--lr-decay", choices=("none", "cosine"), default="none",
                    help="cosine: decay the learning rate over --minutes of training to --lr-min x --lr")
    ap.add_argument("--lr-min", type=float, default=0.05)
    ap.add_argument("--rank-weight", type=float, default=TokenQConfig.rank_weight)
    ap.add_argument("--rank-tau", type=float, default=TokenQConfig.rank_tau)
    ap.add_argument("--v-target", choices=("min_top", "greedy"), default=TokenQConfig.v_target)
    ap.add_argument("--top", type=int, default=TokenQConfig.top)
    ap.add_argument("--explore", type=int, default=TokenQConfig.explore)
    ap.add_argument("--all-below", type=int, default=TokenQConfig.all_below)
    ap.add_argument("--loss-thresh", type=float, default=TokenQConfig.loss_thresh)
    ap.add_argument("--horizon", type=int, default=TokenQConfig.horizon, help="2: two-step limited-horizon targets")
    ap.add_argument("--h-top", type=int, default=TokenQConfig.h_top, help="children per state with the valued second step")
    ap.add_argument("--h-inner", type=int, default=TokenQConfig.h_inner, help="their actions valued in the second step")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    entry = get_puzzle(args.puzzle)
    puzzle = entry.build()
    model = build_point_model(puzzle)
    ladder = Ladder(model, analyse(model), entry.ladders()[args.ladder], mitm_radius=args.radius, log=lambda _m: None)
    ladder.build(cache_dir=entry.cache_dir(args.ladder, args.radius))
    notation = entry.notation(ladder.alg)
    metric = notation.metrics[0][0]
    test_time = args.test_time if args.test_time is not None else solve_time_limit(puzzle)
    wp = WholePuzzle(ladder, mask="rung")
    frames, empty, axes = geometry_for(entry.name)
    spec = build_token_spec(wp, frames, empty, name=entry.name, axes=axes)
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    tp = TorchPair(wp, spec, dev, pieces=build_piece_spec(wp, frames, axes) if args.pieces else None)
    out = Path(args.out) if args.out else Path("data") / "universal" / "tokens" / entry.name / f"{args.ladder}_{args.baseline}.pt"
    best_path = out.with_name(out.stem + ".best.pt")
    record_path = out.with_name(out.stem + ".train.json")
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    costs = (tuple(float(x) for x in args.rung_costs.split(",")) if args.rung_costs
             else MEASURED_RUNG_COSTS.get((entry.name, args.ladder), ()))
    wcfg = WholeConfig(baseline=args.baseline, rung_costs=costs)
    sampler = PhaseSampler(tp, wcfg, log)
    sampler.measure_walks()
    if args.baseline == "smooth":
        wcfg.mixed_unsolved = tuple(sampler.mixed_unsolved(k) for k in range(tp.K))
    d = np.asarray(wcfg.depths, dtype=float)
    wcfg.phase_weights = tuple((d / d.sum()).tolist())
    baseline = TorchBaseline(wcfg.baseline, wcfg.rung_costs, tp.tw, wcfg.mixed_unsolved)

    if args.init:
        net_cfg = TokenQ.read_net_config(args.init)
    else:
        net_cfg = TokenNetConfig(d=args.d, layers=args.layers, heads=args.heads, d_effect=args.d_effect,
                                 hidden=args.hidden, home=args.home,
                             generators=args.generators, dec_layers=args.dec_layers, d_dec=args.d_dec,
                             dec_heads=args.dec_heads, pieces=args.pieces)
    net = TokenNet(net_cfg).to(dev)
    qcfg = TokenQConfig(states_per_update=args.states, itrs_per_update=args.itrs, lr=args.lr, loss_thresh=args.loss_thresh,
                        rank_weight=args.rank_weight, rank_tau=args.rank_tau, v_target=args.v_target, top=args.top,
                        explore=args.explore, all_below=args.all_below, horizon=args.horizon, h_top=args.h_top,
                        h_inner=args.h_inner)
    trainer = TokenQ(tp, net, baseline, sampler, qcfg, log=log)
    record = None
    if out.exists() and not args.fresh:
        trainer.load(out)
        record = json.loads(record_path.read_text()) if record_path.exists() else None
        log(f"resumed {out} at update {trainer.update}")
        if record is not None:
            lines[:0] = record.get("log", [])          # keep the earlier runs' log in the record
            trained = sum(h["seconds"] for h in trainer.history)
            if trained > record["train_seconds"] + 1:  # stopped after the record's last save: count that training too
                after = record["tests"][-1]["update"] if record["tests"] else 0
                log(f"counted the {(trained - record['train_seconds']) / 60:.1f} min of training after the record's "
                    f"last save (updates {after + 1}-{trainer.update})")
                record["train_seconds"] = trained
    elif args.init:
        data = torch.load(Path(args.init), map_location=dev, weights_only=False)
        net.load_state_dict(data["net"])
        trainer.start_target_from_online()
        log(f"started from {args.init}")
    log(f"{entry.title}: {spec.n_tokens} tokens, {spec.n_actions} actions, phases "
        + ", ".join(f"{p.name} {len(p.actions)}" for p in wp.phases)
        + f"; network {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters {asdict(net_cfg)}; "
        f"baseline {args.baseline} {costs}; walks {wcfg.depths}, mixing {wcfg.mix_walks}; tests {test_time:g} s per state")

    max_steps = int(max(200, 4 * sum(wcfg.depths)))
    solver = TokenSolver(ladder, trainer.online, rerank=args.rerank, max_steps=max_steps)
    scrambles = deep_scrambles(AcceptanceConfig(n_states=args.test_states, seed=1), puzzle.num_moves)

    def token_solve(state, limit):
        return solver.solve(state, beam=args.beam, weight=args.weight, time_limit=limit)

    record = record or {"puzzle": entry.name, "ladder": args.ladder, "baseline": args.baseline, "metric": metric,
                        "net": asdict(net_cfg), "q": asdict(qcfg), "init": args.init, "tests": [],
                        "train_seconds": 0.0, "best": None}

    def save_record() -> None:
        record["log"] = lines[-200:]
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record, indent=1))

    round_start = [time.time()]
    if args.lr_decay == "cosine":                  # over the whole run, carried across rounds and resumes
        trainer.lr_at = lambda: args.lr * cosine_factor(
            (record["train_seconds"] + time.time() - round_start[0]) / (60 * args.minutes), args.lr_min)

    while record["train_seconds"] < 60 * args.minutes - 30:
        since_test = record["train_seconds"] - (60 * record["tests"][-1]["minutes"] if record["tests"] else 0.0)
        span = min(60 * args.round_minutes - since_test, 60 * args.minutes - record["train_seconds"])
        if span > 30:                              # else a resumed round's training was done: only its test is left
            t0 = round_start[0] = time.time()
            trainer.train(max_updates=10**9, time_limit=span, checkpoint=out, log_every=5)
            record["train_seconds"] += time.time() - t0
        test = run_tests(token_solve, puzzle, scrambles, notation.lengths, metric, test_time)
        test.update(update=trainer.update, minutes=round(record["train_seconds"] / 60, 1))
        record["tests"].append(test)
        line = f"test after {test['minutes']:.0f} min (update {trainer.update}): solved {test['solved']:.0%} of {test['tested']}/{test['n']}"
        if test["mean_length"] is not None:
            line += (f", mean {test['mean_length']:.1f} {metric} (cost {test['mean_cost']:.1f}, per phase "
                     f"{test['per_phase']}), {test['seconds_per_state']:.1f} s per state")
        if better(test, record["best"]):
            shutil.copyfile(out, best_path)
            record["best"] = test
            line += "  [best so far, kept]"
        log(line)
        save_record()
        full = [t for t in record["tests"] if t["complete"] and t["solved"] >= 1.0]
        if len(full) > 3 and min(t["mean_length"] for t in full[-3:]) > min(t["mean_length"] for t in full[:-3]) * 0.99:
            log("every test state solved and the last three tests did not shorten the solutions by 1%: stopping")
            break
    save_record()


if __name__ == "__main__":
    main()
