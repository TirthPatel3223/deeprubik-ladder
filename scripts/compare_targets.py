"""Compare how one rung learns under different training targets (core/lhbl.py), without touching the teacher.

    # a rung with an exact table: a new network per mode, its errors against the true distances
    python scripts/compare_targets.py --puzzle maltese --rung 0 --minutes 3
    # a learned rung: every mode continues its own copy of the teacher's network
    python scripts/compare_targets.py --tables puzzles/davids_gear/tables.json \\
        --run data/auto/davids_gear_cube/auto_r7 --rung 2 --minutes 30

Each mode of --modes gets the same training time and the same seed. The rung files are copied to --out and the ladder
is built from the copy, so nothing of the teacher is written. Every --every minutes:
- exact rung: the value minus the true distance (negative = underestimate) on fixed uniform states and walk states,
  and a narrow beam search from some of the uniform ones (how much longer than optimal);
- learned rung: beam search at --width from the rung's test states: solved, mean cost, and values/cost.
Costs found by a search are upper bounds, so values/cost below 1 is partly the search's own detour.
``<out>/STOP`` ends the run after the current round. Networks and results.json stay in --out.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.autotrain import (AutoTrainConfig, calibration, evaluate, match_curve, mixing_length,  # noqa: E402
                            time_per_test_state)
from core.davi import TARGET_MODES, DaviConfig, RungValue, add_target_arguments, target_arguments  # noqa: E402
from core.ladder import Ladder  # noqa: E402
from core.search import SearchTimeout, beam_search  # noqa: E402
from core.structure import analyse  # noqa: E402
from retrain_rung import add_ladder_arguments, ladder_source, rung_test_states  # noqa: E402


def copy_rung_files(cache: Path, to: Path, upto: int) -> None:
    to.mkdir(parents=True, exist_ok=True)
    for i in range(upto + 1):
        for f in cache.glob(f"rung{i:02d}_*"):
            if not any(part in f.name for part in (".bak", ".best.", ".retrain", ".stale")) and not (to / f.name).exists():
                shutil.copy2(f, to / f.name)


class ExactProbe:
    """Fixed states with their true distances: uniform over the cosets, and as the training walks make them."""

    def __init__(self, rung, value: RungValue, n: int = 20_000, n_search: int = 32) -> None:
        q, table = rung.quotient, rung.table
        rng = np.random.default_rng(0)
        torch.manual_seed(12345)
        uniform = torch.as_tensor(q.unpack(table.keys[rng.integers(0, len(table), n)]), device=value.device)
        walks, _ = value.scramble(n)
        self.sets = {}
        for name, states in (("uniform", uniform), ("walk", walks)):
            pos, _ = table.lookup(q.pack(states.cpu().numpy()))
            self.sets[name] = (states, torch.as_tensor(table.dist[pos], dtype=torch.float32, device=value.device))
        self.n_search = n_search

    def __call__(self, value: RungValue, width: int, cap: float) -> dict:
        out = {}
        for name, (states, d) in self.sets.items():
            err = value.value(states) - d
            deep = d >= torch.quantile(d, 0.75)
            out[f"{name}_error"] = float(err.mean())
            out[f"{name}_abs_error"] = float(err.abs().mean())
            out[f"{name}_deep_error"] = float(err[deep].mean())
        states, d = self.sets["uniform"]
        excess, solved = [], 0
        for i in range(self.n_search):
            try:
                found = beam_search(value.tq, value.value, states[i], width=width, max_steps=200, weight=0.3,
                                    deadline=time.time() + cap)
            except SearchTimeout:
                found = None
            if found is not None:
                solved += 1
                excess.append(found[1] - float(d[i]))
        out["solved"] = solved / self.n_search
        out["excess_moves"] = float(np.mean(excess)) if excess else None
        return out

    @staticmethod
    def line(r: dict) -> str:
        excess = "-" if r["excess_moves"] is None else f"{r['excess_moves']:+.2f}"
        return (f"error uniform {r['uniform_error']:+6.2f} (abs {r['uniform_abs_error']:.2f}, deep quarter "
                f"{r['uniform_deep_error']:+6.2f}), walks {r['walk_error']:+6.2f}; search solved "
                f"{100 * r['solved']:3.0f}%, {excess} moves over optimal")


class SearchProbe:
    """The rung's test states, searched as the solver would."""

    def __init__(self, states: np.ndarray) -> None:
        self.states = states

    def __call__(self, value: RungValue, width: int, cap: float) -> dict:
        r = evaluate(value, self.states, width, AutoTrainConfig().eval_weight, cap, give_up=len(self.states))
        r["values_per_cost"] = calibration(r)
        return r

    @staticmethod
    def line(r: dict) -> str:
        cost = "-" if r["mean_cost"] is None else f"{r['mean_cost']:.1f}"
        ratio = "-" if r["values_per_cost"] is None else f"{r['values_per_cost']:.2f}"
        return (f"solved {100 * r['solved']:5.1f}% of {r['tested']}, mean cost {cost}, mean value "
                f"{r['mean_value']:.1f}, values/cost {ratio}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_ladder_arguments(ap)
    ap.add_argument("--rung", type=int, default=0)
    ap.add_argument("--modes", default="one_step,lhbl,search_one_step")
    ap.add_argument("--minutes", type=float, default=3.0, help="training time per mode")
    ap.add_argument("--every", type=float, default=1.0, help="minutes between measurements")
    ap.add_argument("--width", type=int, default=None, help="beam width (default: 64 exact, 1024 learned)")
    ap.add_argument("--test-states", type=int, default=32, help="learned rung: how many of its test states")
    ap.add_argument("--res-dim", type=int, default=256, help="exact rung: the new networks' width")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--states", type=int, default=None, help="training states per update (default 200,000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default runs/compare_targets/<puzzle>_rung<k>")
    add_target_arguments(ap)
    args = ap.parse_args()
    modes = [m.strip() for m in args.modes.split(",")]
    if any(m not in TARGET_MODES for m in modes):
        ap.error(f"--modes takes {TARGET_MODES}")

    name = Path(args.run).parent.name if args.run else args.puzzle
    out = Path(args.out or f"runs/compare_targets/{name}_rung{args.rung}")
    model, specs, radius, cache = ladder_source(args)
    copy_rung_files(Path(cache), out / "rungs", args.rung)
    ladder = Ladder(model, analyse(model), specs, mitm_radius=radius, log=lambda _m: None)
    ladder.build(cache_dir=out / "rungs", upto=args.rung + 1)
    rung = ladder.rungs[args.rung]
    q = rung.quotient
    stem = f"rung{args.rung:02d}_{rung.spec.name}"
    exact = rung.table is not None
    if not exact and rung.heuristic is None:
        raise SystemExit(f"rung {args.rung} ({rung.spec.name}) has neither a table nor a trained network")
    width = args.width or (64 if exact else 1024)
    cap = time_per_test_state(AutoTrainConfig(), q.n_actions)
    settings = {k: v for k, v in target_arguments(args).items() if k != "target_mode"}

    def new_value(mode: str) -> RungValue:
        torch.manual_seed(args.seed)
        if exact:
            value = RungValue(q, DaviConfig(res_dim=args.res_dim, num_blocks=args.blocks, walk_max=walk,
                                            states_per_update=args.states or 200_000, force_sync=4, seed=args.seed))
        else:
            value = RungValue.from_checkpoint(q, out / "rungs" / f"{stem}.pt")
            if args.states:
                value.cfg.states_per_update = args.states
        value.cfg.target_mode, value.cfg.test_states = mode, 64
        for key, setting in settings.items():
            setattr(value.cfg, key, setting)
        return value

    if exact:
        tq_walk = RungValue(q, DaviConfig(res_dim=16, num_blocks=1)).tq
        walk = int(max(10, math.ceil(3.5 * mixing_length(match_curve(tq_walk)))))
        probe = ExactProbe(rung, new_value(modes[0]))
        print(f"{name} rung {args.rung} [{rung.spec.name}]: exact, {len(rung.table):,} cosets, {q.n_actions} actions, "
              f"mean distance {rung.table.dist.mean():.1f}; walks of up to {walk}; beam {width}", flush=True)
    else:
        test, _ = rung_test_states(ladder, args.rung, [Path(cache) / f"{stem}.states.npz"], out / "states.npz")
        probe = SearchProbe(test[:args.test_states])
        print(f"{name} rung {args.rung} [{rung.spec.name}]: learned, {q.n_actions} actions, network at update "
              f"{rung.heuristic.update}; {len(probe.states)} test states at beam {width}", flush=True)

    results: dict = {"args": vars(args), "modes": {}}
    for mode in modes:
        value = new_value(mode)
        rows = results["modes"][mode] = []
        print(f"-- {mode}", flush=True)
        if not exact:
            torch.manual_seed(args.seed)
            rows.append({"minutes": 0.0, "update": value.update, **probe(value, width, cap)})
            print(f"   before      : {probe.line(rows[-1])}", flush=True)
        trained = 0.0
        while trained < args.minutes - 1e-9 and not (out / "STOP").exists():
            t0 = time.time()
            value.train(max_updates=value.update + 10 ** 6, log=lambda _m: None, checkpoint=out / f"{mode}.pt",
                        time_limit=60 * min(args.every, args.minutes - trained))
            trained += (time.time() - t0) / 60
            hist = value.history[-1]
            row = {"minutes": round(trained, 2), "update": value.update, "target_copies": value.target_updates,
                   "search_lift": hist.get("search_lift"), **probe(value, width, cap)}
            rows.append(row)
            lift = "" if row["search_lift"] is None else f"; search lift {row['search_lift']:+.2f}"
            print(f"   {trained:5.1f} min u{value.update:4d}: {probe.line(row)}{lift}", flush=True)
            (out / "results.json").write_text(json.dumps(results, indent=1))
        if (out / "STOP").exists():
            print("stopped", flush=True)
            break

    print("\nat the end of each mode:", flush=True)
    for mode, rows in results["modes"].items():
        if rows:
            print(f"  {mode:16s} u{rows[-1]['update']:4d}: {probe.line(rows[-1])}", flush=True)


if __name__ == "__main__":
    main()
