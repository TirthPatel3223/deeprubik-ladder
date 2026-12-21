"""Compare value networks of one learned rung on fixed states (2026-12-16 ring experiment).

    python scripts/eval_rung_nets.py --rung ring --net A=data/ladders/learned_r7/rung04_ring.pt \\
        --net B=data/experiments/rung_bootstrap/maltese_ring/B.pt --ladder-test A,B

The states are made once and kept in <out dir>/eval_states.pt:
- rung starts: the rung's state as the ladder solver meets it (earlier rungs solved with the acceptance test's search
  schedule), for 12 short scrambles of 10-20 quarter turns (the scrambles of the 2026-12-16 short-scramble test) and the
  16 deep scrambles of seed 1;
- probes: states with 1-11 of the rung's slots wrong on the long width-256 search paths of the FIRST network given
  (the "false near" states: few pieces wrong, yet many actions from the goal), 3 per path longer than 40 actions.

Per network: its value on every state; the cost of a width-256 beam search from each start (narrow beams expose values
that are wrong in places) and the share of its steps in states with 1-11 slots wrong; the cost of width-4096 searches from
starts and probes. The reference cost of a state is the cheapest solution any network found at any width, an upper
bound on its true cost. With --ladder-test, the whole ladder solves the 16 deep scrambles with that network on the rung
(the acceptance schedule). Everything goes to <out dir>/eval.json.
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
from core.davi import RungValue  # noqa: E402
from core.ladder import Ladder, RungFailure  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.search import beam_search  # noqa: E402
from core.search_schedule import SearchSchedule, SearchTimeout  # noqa: E402
from core.structure import analyse  # noqa: E402
from puzzles.registry import get_puzzle  # noqa: E402

FEW = 11                       # "few slots wrong": at most this many
SHORT_LENGTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]   # the short-scramble test's loop, for the same random stream


def short_scrambles(seed: int = 20261216) -> list[tuple[str, list[int]]]:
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
            if n >= 10:
                out.append((f"short {n}-{rep}", moves))
    return out


def search(value: RungValue, start: torch.Tensor, width: int, seconds: float) -> dict:
    t0 = time.time()
    try:
        found = beam_search(value.tq, value.value, start, width=width, max_steps=max(200, 6 * value.cfg.walk_max),
                            weight=0.3, deadline=t0 + seconds)
    except SearchTimeout:
        found = None
    if found is None:
        return {"cost": None, "seconds": round(time.time() - t0, 1)}
    acts = found[0]
    path = [start.to(value.device)[None]]
    for a in acts:
        path.append(value.tq.step(path[-1], torch.tensor([a], device=value.device)))
    wrong = (torch.cat(path) != value.tq.goal[None]).sum(1)
    few = int(((wrong > 0) & (wrong <= FEW)).sum())
    return {"cost": float(found[1]), "steps": len(acts), "few_steps": few, "seconds": round(time.time() - t0, 1),
            "path": torch.cat(path).cpu()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", default="maltese")
    ap.add_argument("--ladder", default="learned")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--rung", required=True)
    ap.add_argument("--net", action="append", required=True, help="name=checkpoint path (the first one makes the probes)")
    ap.add_argument("--ladder-test", default="", help="comma list of network names to run the whole ladder with")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    entry = get_puzzle(args.puzzle)
    puzzle = entry.build()
    model = build_point_model(puzzle)
    ladder = Ladder(model, analyse(model), entry.ladders()[args.ladder], mitm_radius=args.radius, log=lambda _m: None)
    ladder.build(cache_dir=entry.cache_dir(args.ladder, args.radius))
    notation = entry.notation(ladder.alg)
    metric = notation.metrics[0][0]
    index = [r.spec.name for r in ladder.rungs].index(args.rung)
    rung = ladder.rungs[index]
    q = rung.quotient
    out_dir = Path(args.out) if args.out else Path("data/experiments/rung_bootstrap") / f"{args.puzzle}_{args.rung}"
    out_dir.mkdir(parents=True, exist_ok=True)
    nets = []
    for item in args.net:
        name, path = item.split("=", 1)
        nets.append((name, RungValue.from_checkpoint(q, path), path))
    standard = SearchSchedule.standard()
    deep = [(f"deep-{i}", list(m)) for i, (_d, m) in
            enumerate(deep_scrambles(AcceptanceConfig(n_states=16, seed=1), puzzle.num_moves))]

    states_file = out_dir / "eval_states.pt"
    if states_file.exists():
        st = torch.load(states_file, weights_only=False)
        print(f"eval states from {states_file}: {len(st['start_tags'])} starts, {len(st['probe_tags'])} probes", flush=True)
    else:
        starts, tags = [], []
        for tag, moves in short_scrambles() + deep:
            lab = ladder.structure.decode(puzzle.apply_word(puzzle.goal, moves))
            lab, _p, _c = ladder.descend(lab, upto=index, schedule=standard)
            vec = torch.as_tensor(np.asarray(q.project(lab)), dtype=torch.uint8)
            if bool((vec.to(nets[0][1].device) != nets[0][1].tq.goal).any()):
                starts.append(vec)
                tags.append(tag)
        probes, ptags = [], []
        first = nets[0][1]
        for vec, tag in zip(starts, tags):
            r = search(first, vec, 256, 60.0)
            if r["cost"] is None or r["steps"] <= 40:
                continue
            path = r["path"]
            wrong = (path.to(first.device) != first.tq.goal[None]).sum(1).cpu()
            few = torch.nonzero((wrong > 0) & (wrong <= FEW)).reshape(-1)
            for k in np.linspace(len(few) // 4, len(few) - 1, 3).astype(int) if len(few) >= 3 else []:
                probes.append(path[few[k]])
                ptags.append(f"{tag} step {int(few[k])}")
        st = {"starts": torch.stack(starts), "start_tags": tags, "probes": torch.stack(probes) if probes else
              torch.empty((0, q.n_slots), dtype=torch.uint8), "probe_tags": ptags}
        torch.save(st, states_file)
        print(f"made {len(tags)} starts and {len(ptags)} probes -> {states_file}", flush=True)

    res = {"starts": st["start_tags"], "probes": st["probe_tags"], "nets": {}}
    for name, value, path in nets:
        t0 = time.time()
        S, P = st["starts"].to(value.device), st["probes"].to(value.device)
        with torch.no_grad():
            pv_s = value.value(S).cpu().tolist()
            pv_p = value.value(P).cpu().tolist() if P.shape[0] else []
        n256 = [search(value, S[i], 256, 60.0) for i in range(S.shape[0])]
        n4096 = [search(value, S[i], 4096, 90.0) for i in range(S.shape[0])]
        p4096 = [search(value, P[i], 4096, 90.0) for i in range(P.shape[0])]
        strip = lambda rows: [{k: v for k, v in r.items() if k != "path"} for r in rows]  # noqa: E731
        rec = {"path": path, "trained_minutes": round(value.trained_seconds / 60, 1), "updates": value.update,
               "pred_starts": pv_s, "pred_probes": pv_p, "w256": strip(n256), "w4096": strip(n4096),
               "probe_w4096": strip(p4096)}
        if name in args.ladder_test.split(","):
            old = rung.heuristic
            rung.heuristic = value
            lengths = []
            for tag, moves in deep:
                t1 = time.time()
                try:
                    word, _per = ladder.solve(puzzle.apply_word(puzzle.goal, moves), schedule=standard, time_limit=300)
                    lengths.append(int(notation.lengths(word)[metric]))
                except (RungFailure, SearchTimeout):
                    lengths.append(None)
                print(f"  {name} ladder {tag}: {lengths[-1]} moves, {time.time() - t1:.0f} s", flush=True)
            rung.heuristic = old
            rec["ladder_deep16"] = lengths
        res["nets"][name] = rec
        print(f"{name}: evaluated in {time.time() - t0:.0f} s", flush=True)
        (out_dir / "eval_partial.json").write_text(json.dumps(res))   # a stopped run keeps what it has

    # reference: the cheapest solution found for each state by any network at any width
    def ref(kind: str, i: int) -> float | None:
        keys = ("w256", "w4096") if kind == "starts" else ("probe_w4096",)
        c = [r[k][i]["cost"] for r in res["nets"].values() for k in keys if r[k][i]["cost"] is not None]
        return min(c) if c else None
    res["ref_starts"] = [ref("starts", i) for i in range(len(res["starts"]))]
    res["ref_probes"] = [ref("probes", i) for i in range(len(res["probes"]))]

    def med(x):
        x = [v for v in x if v is not None]
        return round(float(np.median(x)), 1) if x else None

    print("\nnet      min  upd | starts: pred  ref  pred/ref  w256 (few-wrong steps)  w4096 | probes: pred  ref  pred/ref"
          "  w4096 | ladder deep 16", flush=True)
    for name, r in res["nets"].items():
        rs, rp = res["ref_starts"], res["ref_probes"]
        ratio_s = [p / f for p, f in zip(r["pred_starts"], rs) if f]
        ratio_p = [p / f for p, f in zip(r["pred_probes"], rp) if f]
        few = [x.get("few_steps", 0) / max(1, x.get("steps", 1)) for x in r["w256"] if x["cost"] is not None]
        lad = r.get("ladder_deep16")
        lad_s = (f"{np.mean([x for x in lad if x is not None]):.1f} ({sum(x is not None for x in lad)}/16)"
                 if lad else "-")
        print(f"{name:7s} {r['trained_minutes']:5.1f} {r['updates']:4d} | {med(r['pred_starts']):6} {med(rs):6} "
              f"{med(ratio_s):5}  {med([x['cost'] for x in r['w256']]):6} ({100 * float(np.mean(few)) if few else 0:3.0f}%)"
              f"  {med([x['cost'] for x in r['w4096']]):6} | {med(r['pred_probes']):6} {med(rp):6} {med(ratio_p):5}"
              f"  {med([x['cost'] for x in r['probe_w4096']]):6} | {lad_s}", flush=True)
    (out_dir / "eval.json").write_text(json.dumps(res))
    print(f"wrote {out_dir / 'eval.json'}", flush=True)


if __name__ == "__main__":
    main()
