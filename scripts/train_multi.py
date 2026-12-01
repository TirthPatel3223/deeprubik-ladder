"""Train one token network on many puzzles (core/token_multi.py), screening every puzzle as it goes.

    # ladders for corpus puzzles first (no training): python scripts/auto.py --geometry F --stop-after build --out D
    python scripts/train_multi.py --registered toy:table --corpus pg_2x2x2,pg_skewb,pg_dino --minutes 60

docs/universal_network.md, Gate D.
- ``--registered NAME:LADDER`` puzzles use their hand-written ladders.
- ``--corpus NAME`` puzzles use the ladders that ``scripts/auto.py --stop-after build`` wrote to
  ``--ladders/NAME`` from ``--src/NAME.json``.

Every ``--round-minutes`` each puzzle is screened on ``--test-states`` deep scrambles (seed 1) with the Q-ranked
search. Task weights then follow progress (``core.token_multi.progress_weights``). The record is written next to
the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import AcceptanceConfig, deep_scrambles, solve_time_limit  # noqa: E402
from core.ladder import RungFailure  # noqa: E402
from core.token_multi import MultiTokenQ, corpus_task, progress_weights, registered_task, size_weights  # noqa: E402
from core.token_net import TokenNet, TokenNetConfig  # noqa: E402
from core.token_q import TokenQConfig, TokenSolver  # noqa: E402


def screen(task, value, n_states: int, beam: int, rerank: int, time_limit: float) -> dict:
    """Solve ``n_states`` deep scrambles with ``value`` (the task's TokenValue); every solution is replayed on the
    puzzle's simulator."""
    puzzle = task.ladder.model.puzzle
    solver = TokenSolver(task.ladder, value, rerank=rerank, max_steps=task.max_steps)
    rows = []
    for _depth, moves in deep_scrambles(AcceptanceConfig(n_states=n_states, seed=1), puzzle.num_moves):
        state = puzzle.apply_word(puzzle.goal, moves)
        t0 = time.time()
        try:
            word, per_phase = solver.solve(state, beam=beam, time_limit=time_limit)
        except RungFailure:
            rows.append({"solved": False, "seconds": time.time() - t0})
            continue
        if not np.array_equal(puzzle.apply_word(state, list(word)), puzzle.goal):
            raise AssertionError(f"{task.name}: a solution does not reach the goal on the simulator")
        rows.append({"solved": True, "cost": int(sum(per_phase)), "length": len(word), "seconds": time.time() - t0})
    ok = [r for r in rows if r["solved"]]
    return {"solved": len(ok) / max(1, len(rows)), "n": len(rows),
            "mean_cost": float(np.mean([r["cost"] for r in ok])) if ok else None,
            "seconds_per_state": float(np.mean([r["seconds"] for r in rows]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registered", default="", help="comma-separated NAME:LADDER of registered puzzles")
    ap.add_argument("--corpus", default="", help="comma-separated corpus puzzle names")
    ap.add_argument("--src", default="data/corpus/pg")
    ap.add_argument("--ladders", default="data/corpus/ladders")
    ap.add_argument("--manifest", default="data/corpus/manifest.json")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--round-minutes", type=float, default=10.0)
    ap.add_argument("--puzzles-per-update", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--test-states", type=int, default=8)
    ap.add_argument("--test-time", type=float, default=None,
                    help="seconds per screening state (default: 30 s scaled by each puzzle's size)")
    ap.add_argument("--beam", type=int, default=1024)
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
    ap.add_argument("--states", type=int, default=32768)
    ap.add_argument("--itrs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init", default=None, help="start from this multi-puzzle checkpoint (new puzzles start fresh)")
    ap.add_argument("--stop-when-solved", action="store_true",
                    help="stop at the first round in which every puzzle solves every test state, and record the minutes "
                         "(the adaptation measure: --init a pretrained network on an unseen puzzle, against no --init)")
    ap.add_argument("--out", default="data/universal/multi/run.pt")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    out = Path(args.out)
    record_path = out.with_name(out.stem + ".train.json")
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    families = {}
    if Path(args.manifest).exists():
        families = {r["name"]: r["family"] for r in json.loads(Path(args.manifest).read_text())["puzzles"] if r.get("ok")}
    tasks = []
    for item in [x for x in args.registered.split(",") if x]:
        name, ladder = item.split(":")
        tasks.append(registered_task(name, ladder, dev))
    for name in [x for x in args.corpus.split(",") if x]:
        tasks.append(corpus_task(Path(args.src) / f"{name}.json", Path(args.ladders) / name, families.get(name, "other"), dev))
    size_weights(tasks, args.temperature)
    for t in tasks:
        log(f"  {t.name:30s} {t.family:20s} {t.tp.D:4d} tokens, {len(t.tp.wp.actions):4d} actions, phases "
            f"{[int(i.shape[0]) for i in t.tp.ids]}, potential {t.baseline.kind}, weight {t.weight:.2f}")

    net_cfg = TokenNetConfig(d=args.d, layers=args.layers, heads=args.heads, d_effect=args.d_effect,
                             hidden=args.hidden, home=args.home,
                             generators=args.generators, dec_layers=args.dec_layers, d_dec=args.d_dec,
                             dec_heads=args.dec_heads)
    net = TokenNet(net_cfg).to(dev)
    qcfg = TokenQConfig(states_per_update=args.states, itrs_per_update=args.itrs, lr=args.lr)
    trainer = MultiTokenQ(net, tasks, qcfg, log=log)
    if args.init:
        trainer.load(args.init)
        log(f"started from {args.init} (update {trainer.update})")
    log(f"one network for {len(tasks)} puzzles: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters {asdict(net_cfg)}")

    record = {"tasks": [t.name for t in tasks], "net": asdict(net_cfg), "q": asdict(qcfg), "args": vars(args),
              "rounds": [], "train_seconds": 0.0}
    while record["train_seconds"] < 60 * args.minutes:
        t0 = time.time()
        span = min(60 * args.round_minutes, 60 * args.minutes - record["train_seconds"])
        trainer.train(max_updates=10**9, time_limit=span, puzzles_per_update=args.puzzles_per_update,
                      checkpoint=out, log_every=5)
        record["train_seconds"] += time.time() - t0
        tests = {}
        for t in tasks:
            limit = args.test_time if args.test_time is not None else solve_time_limit(t.ladder.model.puzzle, 30.0)
            res = screen(t, trainer.q[t.name].online, args.test_states, args.beam, args.rerank, limit)
            tests[t.name] = res
            t.record["last_test"] = res
            if res["solved"] >= 1.0 and res["mean_cost"] is not None:
                t.record["best_cost"] = min(t.record.get("best_cost") or 1e18, res["mean_cost"])
        progress_weights(tasks)
        record["rounds"].append({"minutes": round(record["train_seconds"] / 60, 1), "update": trainer.update,
                                 "tests": tests, "weights": {t.name: t.weight for t in tasks}})
        log(f"round after {record['train_seconds'] / 60:.0f} min (update {trainer.update}): "
            + "; ".join(f"{n} {r['solved']:.0%} cost {r['mean_cost'] if r['mean_cost'] is None else round(r['mean_cost'], 1)}"
                        for n, r in tests.items()))
        trainer.save(out)
        solved_all = all(r["solved"] >= 1.0 for r in tests.values())
        if solved_all and record.get("minutes_to_solve_all") is None:
            record["minutes_to_solve_all"] = round(record["train_seconds"] / 60, 1)
        record["log"] = lines[-300:]
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record, indent=1))
        if solved_all and args.stop_when_solved:
            log(f"every puzzle solves every test state after {record['minutes_to_solve_all']} min: stopping")
            break


if __name__ == "__main__":
    main()
