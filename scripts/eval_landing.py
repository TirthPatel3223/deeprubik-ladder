"""Whole-ladder test of gear-colour networks: plain (rung-local) against landing-aware (core/landing.py).

    python scripts/eval_landing.py --variant current=old:old --variant B=GC_B.pt:RING_B.pt \\
        --variant L=GC_L.pt@landing:RING_B.pt --out data/experiments/rung_bootstrap/maltese_gear_col/landing_eval.jsonl

A variant is NAME=GEARCOL:RING. GEARCOL is "old" (the ladder's own network) or a checkpoint, with "@landing" for a
landing-aware one (its goal is worth the ring network given as RING). RING is "old" or a checkpoint. The earlier rungs
are tables and are solved once per scramble; every variant then solves gear colour and ring from the same state with the
acceptance test's search schedule. Scrambles: 3 of each short length (the 2026-12-16 short-scramble test's) and the 16
deep ones of seed 1. One JSON line per scramble and variant, written as it finishes; a summary at the end.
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

from core.acceptance import AcceptanceConfig, deep_scrambles  # noqa: E402
from core.davi import DaviConfig, RungValue  # noqa: E402
from core.ladder import Ladder  # noqa: E402
from core.landing import LandingValue, joint_quotients  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.search_schedule import SearchSchedule, SearchTimeout  # noqa: E402
from core.structure import analyse  # noqa: E402
from puzzles.registry import get_puzzle  # noqa: E402

SHORT_LENGTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]


def short_scrambles(keep: set[int], seed: int = 20261216) -> list[tuple[str, list[int]]]:
    rng = np.random.default_rng(seed)
    out = []
    for n in SHORT_LENGTHS:
        for rep in range(3):
            moves: list[int] = []
            while len(moves) < n:
                m = int(rng.integers(0, 6))
                if moves and m == (moves[-1] ^ 1):
                    continue
                moves.append(m)
            if n in keep:
                out.append((f"short {n}-{rep}", moves))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--short", default="8,10,12,15,20", help="short scramble lengths to test")
    ap.add_argument("--deep", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=120.0, help="time limit of each rung's search")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    entry = get_puzzle("maltese")
    puzzle = entry.build()
    model = build_point_model(puzzle)
    ladder = Ladder(model, analyse(model), entry.ladders()["learned"], mitm_radius=7, log=lambda _m: None)
    ladder.build(cache_dir=entry.cache_dir("learned", 7))
    notation = entry.notation(ladder.alg)
    metric = notation.metrics[0][0]
    gc, ring = ladder.rungs[3], ladder.rungs[4]
    assert gc.spec.name == "gear_col" and ring.spec.name == "ring"
    joint, joint_next = joint_quotients(gc.features, gc.actions, ring.features, ring.actions)
    schedule = SearchSchedule.standard()

    rings: dict[str, RungValue] = {}

    def ring_net(spec: str) -> RungValue:
        if spec not in rings:
            rings[spec] = ring.heuristic if spec == "old" else RungValue.from_checkpoint(ring.quotient, spec)
        return rings[spec]

    variants = []
    for item in args.variant:
        name, rest = item.split("=", 1)
        gspec, rspec = rest.rsplit(":", 1)
        rv = ring_net(rspec)
        if gspec == "old":
            gv, landing = gc.heuristic, False
        elif gspec.endswith("@landing"):
            path = gspec[:-len("@landing")]
            cfg = DaviConfig(**torch.load(path, map_location="cpu", weights_only=False)["cfg"])
            gv = LandingValue(joint, joint_next, gc.quotient.n_slots, rv, cfg).load(path)
            landing = True
        else:
            gv, landing = RungValue.from_checkpoint(gc.quotient, gspec), False
        variants.append((name, gv, landing, rv))
        print(f"variant {name}: gear colour {gspec} ({'landing-aware' if landing else 'plain'}), ring {rspec}", flush=True)

    keep = {int(x) for x in args.short.split(",") if x}
    tests = short_scrambles(keep) + [(f"deep-{i}", list(m)) for i, (_d, m) in
                                     enumerate(deep_scrambles(AcceptanceConfig(n_states=args.deep, seed=1),
                                                              puzzle.num_moves))]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("a", encoding="utf-8") as fh:
        for tag, moves in tests:
            lab0 = ladder.structure.decode(puzzle.apply_word(puzzle.goal, moves))
            lab3, pieces3, per3 = ladder.descend(lab0, upto=3)
            for name, gv, landing, rv in variants:
                t0 = time.time()
                rec = {"state": tag, "variant": name, "scramble": len(moves), "tables": int(sum(per3))}
                try:
                    vec = (joint if landing else gc.quotient).project(lab3)
                    acts = gv.solve(vec, schedule=schedule, deadline=time.time() + args.seconds)
                    if acts is None:
                        raise SearchTimeout
                    lab, pieces = lab3, list(pieces3)
                    for a in acts:
                        lab = lab[gc.actions.tables[a]]
                        pieces.append(gc.actions.words[a])
                    rec["gear_col"] = int(sum(int(gc.actions.costs[a]) for a in acts))
                    rec["gc_seconds"] = round(time.time() - t0, 1)
                    rvec = ring.quotient.project(lab)
                    rec["ring_start_wrong"] = int((rvec != ring.quotient.goal).sum())
                    t1 = time.time()
                    racts = rv.solve(rvec, schedule=schedule, deadline=time.time() + args.seconds)
                    if racts is None:
                        raise SearchTimeout
                    for a in racts:
                        lab = lab[ring.actions.tables[a]]
                        pieces.append(ring.actions.words[a])
                    rec["ring"] = int(sum(int(ring.actions.costs[a]) for a in racts))
                    rec["ring_seconds"] = round(time.time() - t1, 1)
                    assert all(bool(r.quotient.is_goal(r.quotient.project(lab)[None])[0]) for r in ladder.rungs)
                    word = ladder.alg.simplify(ladder.alg.concat(*pieces))
                    rec["total"] = int(notation.lengths(word)[metric])
                except SearchTimeout:
                    rec["total"] = None
                rec["seconds"] = round(time.time() - t0, 1)
                rows.append(rec)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(json.dumps(rec), flush=True)

    print("\nvariant   short (8-20): mean total  solved | deep: mean total  solved | mean gear_col  ring  seconds", flush=True)
    for name, *_ in variants:
        mine = [r for r in rows if r["variant"] == name]
        sh = [r for r in mine if r["state"].startswith("short")]
        dp = [r for r in mine if r["state"].startswith("deep")]

        def m(rs, k):
            v = [r[k] for r in rs if r.get(k) is not None]
            return f"{np.mean(v):7.1f}" if v else "      -"
        print(f"{name:9s} {m(sh, 'total')}  {sum(r['total'] is not None for r in sh):2d}/{len(sh)}      | "
              f"{m(dp, 'total')}  {sum(r['total'] is not None for r in dp):2d}/{len(dp)} | {m(mine, 'gear_col')} "
              f"{m(mine, 'ring')} {m(mine, 'seconds')}", flush=True)


if __name__ == "__main__":
    main()
