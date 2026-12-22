"""Distil the Curvy Copter Plus shape rung's value network into a masked Q-and-V network (core/qmasked.py).

    python scripts/train_curvy_shape_q.py --minutes 30
    python scripts/train_curvy_shape_q.py --eval-only --n 50          # the saved network on the final test set

Teacher: data/partial/curvy_copter_plus/shape_davi.pt (the network the app ships). Output:
data/qrung/curvy_copter_plus/shape.pt (+ .log.jsonl; a file shape.pause stops the run and keeps the network).
Every --eval-every rounds: the student's search (width 1000, re-rank 4) on 16 simulator scrambles of
scrambles_monitor.json, against the teacher's beam (width 2000, as plus_solver.py) on the same scrambles.
--eval-only runs both on the first --n scrambles of the final test set (scrambles.json).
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

from core.qmasked import MaskedQConfig, MaskedQRung, MaskedQTrainer, masked_q_beam  # noqa: E402
from puzzles.curvy.oracle import CurvyOracle, load_facts  # noqa: E402
from puzzles.curvy.plus_solver import SHAPE_CHECKPOINT, ShapeEnv, load_shape_rung  # noqa: E402
from puzzles.curvy.scrambles import load_scrambles, scrambles_path  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "qrung" / "curvy_copter_plus"


def run_set(student, teacher, states, tref, width, rerank, seconds=30.0):
    lens, secs, valued, ref = [], [], [], []
    for i, s in enumerate(states):
        st: dict = {}
        t0 = time.time()
        p = masked_q_beam(student, s, width=width, rerank=rerank, deadline=time.time() + seconds, stats=st)
        secs.append(time.time() - t0)
        valued.append(st.get("valued", 0))
        lens.append(None if p is None else len(p))
    ok = [x for x in lens if x is not None]
    paired = [a / b for a, b in zip(lens, tref) if a is not None and b]
    return {"eval_solved": len(ok) / len(lens), "eval_len": float(np.mean(ok)) if ok else float("nan"),
            "eval_vs_teacher": float(np.mean(paired)) if paired else float("nan"), "eval_s": float(np.mean(secs)),
            "eval_valued": float(np.mean(valued))}, lens


def teacher_ref(teacher, states, path: Path) -> list:
    if path.exists():
        return json.loads(path.read_text())
    out = []
    for s in states:
        p = teacher.beam(s, 2000, 150, weight=0.6)
        if p is None:
            p = teacher.beam(s, 10000, 150, weight=0.6)
        out.append(None if p is None else len(p))
    path.write_text(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--tag", default="shape")
    ap.add_argument("--init", default=None)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--width", type=int, default=1000)
    ap.add_argument("--rerank", type=int, default=4)
    ap.add_argument("--starts", choices=("walks", "deep"), default="walks",
                    help="where the student's searches start: legal walks of walk_max moves from home (the teacher's "
                         "training depth), or deep proposal walks (far harder than the simulator's scrambles)")
    for f in fields(MaskedQConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = OUT / f"{args.tag}.pt"

    oracle = CurvyOracle(load_facts("curvy_copter_plus"))
    teacher = load_shape_rung(oracle, SHAPE_CHECKPOINT)
    env = ShapeEnv(oracle)
    over = {f.name: getattr(args, f.name) for f in fields(MaskedQConfig) if getattr(args, f.name) is not None}
    if args.init or args.eval_only:
        student = MaskedQRung.from_checkpoint(env, args.init or ckpt)
        for k, v in over.items():
            setattr(student.cfg, k, v)
    else:
        student = MaskedQRung(env, MaskedQConfig(walk_max=teacher.cfg.walk_max, **over))
    n_params = sum(p.numel() for p in student.net.parameters())
    print(f"shape rung: {oracle.n_poses} poses, {student.net.n_tokens} tokens; student {student.cfg.res_dim}x"
          f"{student.cfg.num_blocks} ({n_params / 1e6:.2f} M), teacher {teacher.cfg.res_dim}x{teacher.cfg.num_blocks}",
          flush=True)

    if args.eval_only:
        sc = load_scrambles(oracle)
        states = torch.as_tensor(sc["states"][:args.n], device=oracle.device).long()
        tref = teacher_ref(teacher, states, OUT / f"teacher_shape_final{args.n}.json")
        res, lens = run_set(student, teacher, states, tref, args.width, args.rerank)
        tl = [x for x in tref if x is not None]
        print(f"teacher (beam 2000): {len(tl)}/{len(tref)} solved, mean {np.mean(tl):.2f} moves", flush=True)
        print(json.dumps(res, indent=1), flush=True)
        (OUT / f"{args.tag}_eval_final{args.n}_w{args.width}r{args.rerank}.json").write_text(
            json.dumps({"summary": res, "lengths": lens, "teacher": tref}, indent=1))
        return

    monitor = scrambles_path(oracle.name).with_name("scrambles_monitor.json")
    mon = torch.as_tensor(load_scrambles(oracle, monitor)["states"][:16], device=oracle.device).long()
    tref = teacher_ref(teacher, mon, OUT / "teacher_shape_monitor16.json")
    tl = [x for x in tref if x is not None]
    print(f"teacher (beam 2000) on 16 monitor scrambles: {len(tl)}/16, mean {np.mean(tl):.2f} moves", flush=True)
    # deep scrambles for the student's searches: one batched walk (a walk costs the same for 1 or 256 states), cached
    pool_path = OUT / f"train_starts_{student.cfg.search_proposals}.pt"
    start_pool = None
    if args.starts == "walks":
        pass
    elif pool_path.exists():
        start_pool = torch.load(pool_path, weights_only=False).to(oracle.device)
    else:
        t0 = time.time()
        gen = torch.Generator(device=oracle.device).manual_seed(4242)
        start_pool = oracle.walk(256, student.cfg.search_proposals, generator=gen)
        start_pool = start_pool[~oracle.is_home_shape(start_pool)]
        torch.save(start_pool.cpu(), pool_path)
        print(f"made {start_pool.shape[0]} deep training starts in {time.time() - t0:.0f} s", flush=True)

    def starts_fn(n: int) -> torch.Tensor:
        if args.starts == "walks":
            w = student.cfg.walk_max
            states, _ = teacher.walks(n, w)
            last = states[-n:]                                     # the end of each walk
            return last[~oracle.is_home_shape(last)] if bool((~oracle.is_home_shape(last)).any()) else last
        return start_pool[torch.randint(0, start_pool.shape[0], (n,), device=oracle.device)]

    def eval_fn(s):
        return run_set(s, teacher, mon, tref, 1000, 4)[0]

    log_path = OUT / f"{args.tag}.log.jsonl"

    def log(m: str) -> None:
        print(m, flush=True)
        if student.history:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(student.history[-1]) + "\n")

    trainer = MaskedQTrainer(student, teacher, starts_fn, log=log)
    print("initial:", eval_fn(student), flush=True)
    trainer.train(args.minutes, ckpt, pause_file=OUT / f"{args.tag}.pause", eval_fn=eval_fn, eval_every=args.eval_every)
    print("final:", eval_fn(student), flush=True)
    student.save(ckpt)
    print(f"saved {ckpt}", flush=True)


if __name__ == "__main__":
    main()
