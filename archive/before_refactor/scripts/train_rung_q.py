"""Train a rung's Q-and-V network (core/qrung.py) for browser solving: distil it from the rung's value network, then
fine-tune it on its own targets.

    # stage 1: distillation from the ladder's trained value network
    python scripts/train_rung_q.py --puzzle tangram_extreme --rung large --minutes 30
    # stage 2: fine-tuning on its own targets (value iteration + path labels), from stage 1
    python scripts/train_rung_q.py --puzzle tangram_extreme --rung large --minutes 20 --labels self \\
        --init data/qrung/tangram_extreme/large.pt --tag large_ft

Writes data/qrung/<puzzle>/<tag>.pt (saved every few minutes; ``<tag>.pause`` next to it stops the run cleanly and
keeps the network) and <tag>.log.jsonl. Every ``--eval-every`` rounds the student's Q* search (width 1024, V
re-rank 4) runs on 16 held-out rung start states (deep scrambles of seed 1 with the earlier rungs solved, the
acceptance test's states) and is compared with the teacher's value search at 4,096 on the same states.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import AcceptanceConfig, deep_scrambles  # noqa: E402
from core.davi import RungValue  # noqa: E402
from core.ladder import Ladder  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.qrung import QRung, QRungConfig, QTrainer, q_beam_search  # noqa: E402
from core.search import beam_search  # noqa: E402
from core.search_schedule import SearchSchedule, SearchTimeout  # noqa: E402
from core.structure import analyse  # noqa: E402
from puzzles.registry import get_puzzle  # noqa: E402


def load_ladder(puzzle_name: str, ladder_name: str, radius: int):
    if puzzle_name == "curvy_copter_plus_home":          # the Curvy Copter Plus's cube-shape ladder (plus_solver.py)
        from puzzles.curvy.plus_solver import load_home_ladder
        ladder, home, _words = load_home_ladder()
        return get_puzzle(puzzle_name), home, ladder
    run = Path(puzzle_name)
    if (run / "ladder.json").exists():                   # a scripts/auto.py run folder; its puzzle in source.json
        import argparse

        from core.ladder import specs_from_json
        from puzzles.registry import entry_from_args

        src = json.loads((run / "source.json").read_text())
        entry = entry_from_args(argparse.Namespace(**src), log=lambda _m: None)
        puzzle = entry.build()
        model = build_point_model(puzzle)
        saved = json.loads((run / "ladder.json").read_text())
        ladder = Ladder(model, analyse(model), specs_from_json(saved["specs"]), mitm_radius=int(saved.get("radius", 7)),
                        log=lambda _m: None)
        ladder.build(cache_dir=run / "rungs")
        return entry, puzzle, ladder
    entry = get_puzzle(puzzle_name)
    puzzle = entry.build()
    model = build_point_model(puzzle)
    ladder = Ladder(model, analyse(model), entry.ladders()[ladder_name], mitm_radius=radius, log=lambda _m: None)
    ladder.build(cache_dir=entry.cache_dir(ladder_name, radius))
    return entry, puzzle, ladder


def rung_starts(ladder, puzzle, index: int, scrambles: list[list[int]], cache: Path) -> torch.Tensor:
    """The rung's state as the solver meets it, for each scramble (earlier rungs solved by the ladder as it is)."""
    if cache.exists():
        return torch.load(cache, weights_only=False)
    q = ladder.rungs[index].quotient
    out = []
    for moves in scrambles:
        lab = ladder.structure.decode(puzzle.apply_word(puzzle.goal, moves))
        lab, _p, _c = ladder.descend(lab, upto=index, schedule=SearchSchedule.standard())
        out.append(torch.as_tensor(np.asarray(q.project(lab)), dtype=torch.uint8))
    x = torch.stack(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(x, cache)
    return x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", default="tangram_extreme")
    ap.add_argument("--ladder", default="learned")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--rung", required=True, help="rung name, e.g. large")
    ap.add_argument("--teacher", default=None, help="teacher checkpoint (default: the ladder's network for the rung)")
    ap.add_argument("--init", default=None, help="start from this QRung checkpoint")
    ap.add_argument("--tag", default=None, help="output name (default: the rung name)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--train-starts", type=int, default=96, help="solver-met start states for the student's searches")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-states", type=int, default=16)
    for f in fields(QRungConfig):
        if f.name in ("labels",):
            continue
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=None)
    ap.add_argument("--labels", choices=("teacher", "self"), default="teacher")
    args = ap.parse_args()

    entry, puzzle, ladder = load_ladder(args.puzzle, args.ladder, args.radius)
    names = [r.spec.name for r in ladder.rungs]
    index = names.index(args.rung)
    rung = ladder.rungs[index]
    q = rung.quotient
    out_dir = Path(args.out_dir or f"data/qrung/{args.puzzle}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.rung
    ckpt = out_dir / f"{tag}.pt"
    log_path = out_dir / f"{tag}.log.jsonl"

    teacher = rung.heuristic
    if args.teacher:
        teacher = RungValue.from_checkpoint(q, args.teacher)
    assert isinstance(teacher, RungValue), f"rung {args.rung} has no value network to learn from"
    print(f"rung {args.rung}: {q.n_slots} slots, {q.n_classes} classes, {q.n_actions} actions, teacher "
          f"{teacher.cfg.res_dim}x{teacher.cfg.num_blocks}", flush=True)

    # start states: training (seed 100+) and held-out (the acceptance test's seed-1 deep scrambles)
    acc = AcceptanceConfig(n_states=args.eval_states, seed=1)
    test_scr = [list(m) for _d, m in deep_scrambles(acc, puzzle.num_moves)]
    train_scr = [list(m) for _d, m in deep_scrambles(AcceptanceConfig(n_states=args.train_starts, seed=100),
                                                    puzzle.num_moves)]
    t0 = time.time()
    test_starts = rung_starts(ladder, puzzle, index, test_scr, out_dir / f"starts_{args.rung}_test{args.eval_states}.pt")
    train_starts = rung_starts(ladder, puzzle, index, train_scr, out_dir / f"starts_{args.rung}_train{args.train_starts}.pt")
    print(f"start states: {train_starts.shape[0]} train, {test_starts.shape[0]} test ({time.time() - t0:.0f} s)", flush=True)

    # the teacher's searches on the test states, once
    tref_path = out_dir / f"teacher_{args.rung}_test{args.eval_states}.json"
    if tref_path.exists():
        tref = json.loads(tref_path.read_text())
    else:
        tref = []
        for i in range(test_starts.shape[0]):
            t1 = time.time()
            found = beam_search(teacher.tq, teacher.value, test_starts[i], width=4096, max_steps=400, weight=0.3)
            tref.append({"cost": None if found is None else found[1], "seconds": round(time.time() - t1, 2)})
        tref_path.write_text(json.dumps(tref))
    tc = [r["cost"] for r in tref if r["cost"] is not None]
    print(f"teacher value search (4096): {len(tc)}/{len(tref)} solved, mean cost {np.mean(tc):.1f}, "
          f"{np.mean([r['seconds'] for r in tref]):.2f} s each (GPU)", flush=True)

    over = {f.name: getattr(args, f.name) for f in fields(QRungConfig)
            if f.name != "labels" and getattr(args, f.name, None) is not None}
    if args.init:
        student = QRung.from_checkpoint(q, args.init)
        for k, v in over.items():
            setattr(student.cfg, k, v)
        student.cfg.labels = args.labels
        student.history.append({"event": "init", "from": args.init, "labels": args.labels})
    else:
        cfg = QRungConfig(walk_max=teacher.cfg.walk_max, labels=args.labels, **over)
        student = QRung(q, cfg)
    n_params = sum(p.numel() for p in student.net.parameters())
    print(f"student {student.cfg.res_dim}x{student.cfg.num_blocks}, {n_params / 1e6:.2f} M parameters, labels "
          f"{student.cfg.labels}", flush=True)

    def eval_fn(s: QRung) -> dict:
        costs, secs, valued = [], [], []
        for i in range(test_starts.shape[0]):
            st: dict = {}
            t1 = time.time()
            try:
                found = q_beam_search(s.tq, s.qv, test_starts[i], width=1024, rerank=s.cfg.search_rerank, max_steps=400,
                                      deadline=time.time() + 20, stats=st)
            except SearchTimeout:
                found = None
            secs.append(time.time() - t1)
            valued.append(st.get("valued", 0))
            costs.append(None if found is None else found[1])
        ok = [c for c in costs if c is not None]
        paired = [c / r["cost"] for c, r in zip(costs, tref) if c is not None and r["cost"]]
        return {"eval_solved": len(ok) / len(costs), "eval_cost": float(np.mean(ok)) if ok else float("nan"),
                "eval_vs_teacher": float(np.mean(paired)) if paired else float("nan"),
                "eval_s": float(np.mean(secs)), "eval_valued": float(np.mean(valued))}

    trainer = QTrainer(student, teacher, starts=train_starts,
                       log=lambda m: print(m, flush=True))

    class JsonLog:
        def __init__(self) -> None:
            self.n = len(student.history)

        def flush(self) -> None:
            with log_path.open("a", encoding="utf-8") as fh:
                for row in student.history[self.n:]:
                    fh.write(json.dumps(row) + "\n")
            self.n = len(student.history)

    jl = JsonLog()
    orig_log = trainer.log

    def log(m: str) -> None:
        orig_log(m)
        jl.flush()
    trainer.log = log
    print("initial:", eval_fn(student), flush=True)
    trainer.train(args.minutes, ckpt, pause_file=out_dir / f"{tag}.pause", eval_fn=eval_fn, eval_every=args.eval_every)
    final = eval_fn(student)
    student.history.append({"event": "final", **final})
    student.save(ckpt)
    jl.flush()
    print("final:", final, flush=True)
    print(f"saved {ckpt}", flush=True)


if __name__ == "__main__":
    main()
