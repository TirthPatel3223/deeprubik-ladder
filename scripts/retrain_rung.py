"""Continue training a learned rung whose value network stopped too early, and judge it at a narrow beam.

    python scripts/retrain_rung.py --puzzle pg_5x5x5 --rung 0 --minutes 180
    python scripts/retrain_rung.py --tables puzzles/davids_gear/tables.json \\
        --run data/auto/davids_gear_cube/auto_r7 --rung 2 --target-mode lhbl --stop values
    python scripts/retrain_rung.py --puzzle tangram_extreme --rung 1 --target-mode lhbl

Why (the 5x5x5's edge rung, 2026-12-01): a rung of single moves (cost 1) gains about one move of reach per target-network
copy, since a Bellman target is one move plus the target network's value of the child. The autopilot copies the network
when the loss is under its threshold or every 4 updates, and stops a rung when its solutions at beam 4,096 stop getting
shorter. The 5x5x5's edge rung (~2^119 cosets, 24 single moves) stopped after 81 kept updates and 30 copies: its targets
reached a mean of 11 (max 18) while real states need ~54 moves, and the wide beam hid it. At the students' beam of
1,024 its teacher failed 4 of 16 states, all in this rung.

What it changes, on the rung's own network (continuing from it):
- the target network is copied after every update (``--force-sync 1``), so the targets reach further every update;
- walks ``--walk-factor`` times longer (1.5, the autopilot's walk repair);
- every ``--round-minutes`` a test of the rung's 32 test states at beam ``--width`` (the students' 1,024);
- it stops once a test solves every state at that width and the mean training target grew less than ``--target-gain``
  over the last ``--patience`` rounds, and the solutions stopped getting shorter; or at ``--minutes``.
- ``--stop values`` (the autopilot's rule since 2026-12-01) instead stops once every state is solved, the solutions
  stopped getting shorter and values/cost (the network's mean value on the test states over the mean cost of the
  solutions found, core.autotrain.calibration) rose less than ``--calib-gain`` over the last ``--patience`` rounds.
  Used for the Pentultimate's corner rung (2^84.3 macros, values/cost 0.19), which the designer cannot split: no word
  of up to 14 moves twists corners with their places fixed.

The best network that solves every test state at ``--width`` (least mean cost; with ``--stop values`` the latest within
2% of it) replaces the rung's network only if, on the rung's 64 final states at ``--width``, it solves more than the old
one, or as many with lower mean cost, or as many within 2% of its cost with values/cost higher by at least 0.05. The old one
is kept as ``<stem>.pt.before_retrain.bak``. The ladder's fingerprint then changes, so the puzzle's 50-state teacher test
must be run again. ``<stem>.retrain.pause`` saves and exits; the same command continues.

``--target-mode lhbl`` takes the training targets from a best-first search instead of one step (core/lhbl.py);
``search_one_step`` keeps one-step targets on the states of that search. Both raise values even where solutions get
no shorter (docs/lhbl.md), so with them a higher values/cost does not count towards replacing the rung. To compare the modes without touching the
rung, use scripts/compare_targets.py.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.autotrain import AutoTrainConfig, calibration, evaluate, time_per_test_state  # noqa: E402
from core.davi import RungValue, add_target_arguments, target_arguments  # noqa: E402
from core.geometry import compile_geometry, load_geometry  # noqa: E402
from core.ladder import Ladder, specs_from_json  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.puzzle_io import load_tables  # noqa: E402
from core.structure import analyse  # noqa: E402
from puzzles.registry import PUZZLES, get_puzzle  # noqa: E402


def add_ladder_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--puzzle", default="pg_5x5x5", help="a corpus puzzle (pg_...) or a registered one")
    ap.add_argument("--tables", default=None, help="a puzzle given as gather tables, with --run")
    ap.add_argument("--run", default=None, help="folder with the ladder scripts/auto.py built (ladder.json, rungs/)")
    ap.add_argument("--root", default="data/corpus")


def ladder_source(args):
    """(point model, rung specs, meet-in-the-middle radius, rung cache folder) of the teacher's ladder: the one in
    ``--run``; else a registered puzzle's hand-written "learned" ladder; else a corpus puzzle's."""
    run = Path(args.run) if args.run else None
    if args.tables:
        if run is None:
            raise SystemExit("--tables needs --run")
        puzzle = load_tables(args.tables)[0]
    elif args.puzzle in PUZZLES:
        entry = get_puzzle(args.puzzle)
        puzzle = entry.build()
        if run is None:
            return build_point_model(puzzle), entry.ladders()["learned"], 7, entry.cache_dir("learned", 7)
    else:
        puzzle = compile_geometry(load_geometry(Path(args.root) / "pg" / f"{args.puzzle}.json")).puzzle
        run = run or Path(args.root) / "ladders" / args.puzzle
    saved = json.loads((run / "ladder.json").read_text())
    return build_point_model(puzzle), specs_from_json(saved["specs"]), int(saved.get("radius", 7)), run / "rungs"


def rung_test_states(ladder: Ladder, index: int, files: list[Path], save_to: Path | None) -> tuple:
    """The rung's test and final states: from the autopilot's file, else sampled the way it samples them (and kept
    in ``save_to``)."""
    for f in files + ([save_to] if save_to else []):
        if f.exists():
            with np.load(f) as z:
                return z["test"], z["final"]
    cfg = AutoTrainConfig()
    test = ladder.sample_rung_states(index, cfg.test_states, seed=cfg.seed, min_depth=cfg.min_depth,
                                     max_depth=cfg.max_depth)
    final = ladder.sample_rung_states(index, cfg.final_states, seed=cfg.seed + 1000, min_depth=cfg.min_depth,
                                      max_depth=cfg.max_depth)
    if save_to:
        np.savez(save_to, test=test, final=final)
    return test, final


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_ladder_arguments(ap)
    ap.add_argument("--rung", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=180.0)
    ap.add_argument("--round-minutes", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--force-sync", type=int, default=1)
    ap.add_argument("--walk-factor", type=float, default=1.5)
    ap.add_argument("--target-gain", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--stop", choices=("targets", "values"), default="targets",
                    help="targets: training targets settled; values: values/cost settled (the autopilot's rule)")
    ap.add_argument("--calib-gain", type=float, default=0.02)
    add_target_arguments(ap)
    args = ap.parse_args()

    model, specs, radius, cache = ladder_source(args)
    ladder = Ladder(model, analyse(model), specs, mitm_radius=radius, log=lambda _m: None).build(cache_dir=cache)
    rung = ladder.rungs[args.rung]
    if rung.spec.mode != "learned" or rung.heuristic is None:
        raise SystemExit(f"rung {args.rung} ({rung.spec.name}) is not a trained learned rung")
    stem = f"rung{args.rung:02d}_{rung.spec.name}"
    net_file, rec_file = cache / f"{stem}.pt", cache / f"{stem}.train.json"
    work, best_file, pause = cache / f"{stem}.retrain.pt", cache / f"{stem}.retrain.best.pt", cache / f"{stem}.retrain.pause"
    log_file = cache / f"{stem}.retrain.json"
    backup = cache / f"{stem}.pt.before_retrain.bak"
    if pause.exists():
        pause.unlink()
    if not backup.exists():
        shutil.copy2(net_file, backup)
    test, final = rung_test_states(ladder, args.rung, [cache / f"{stem}.states.npz"], cache / f"{stem}.retrain.states.npz")
    acfg = AutoTrainConfig()
    cap = time_per_test_state(acfg, rung.quotient.n_actions)

    value: RungValue = rung.heuristic
    rec = json.loads(log_file.read_text()) if log_file.exists() else None
    if rec is not None and work.exists():
        value.load(work)
        print(f"continuing the retraining: update {value.update}, {rec['minutes']:.1f} min done", flush=True)
    else:
        walk0 = value.cfg.walk_max
        rec = {"rung": rung.spec.name, "start_update": value.update, "start_target_updates": value.target_updates,
               "config": vars(args), "walk_max": {"from": walk0, "to": int(min(acfg.walk_cap, math.ceil(walk0 * args.walk_factor)))},
               "minutes": 0.0, "tests": []}
        print(f"{args.puzzle} rung {args.rung} [{rung.spec.name}]: {rung.quotient.n_slots} slots, "
              f"{rung.quotient.n_actions} actions; network {value.cfg.res_dim} x {value.cfg.num_blocks} at update "
              f"{value.update} ({value.target_updates} target copies); walks {walk0} -> {rec['walk_max']['to']}; "
              f"target copied every {args.force_sync} update(s); tests at beam {args.width}, {cap:.0f} s per state", flush=True)
        t0 = time.time()
        for name, states in (("test", test), ("final", final)):
            ev = evaluate(value, states, args.width, acfg.eval_weight, cap, give_up=len(states))
            rec[f"before_{name}"] = ev
            print(f"  before, {name} states at beam {args.width}: solved {100 * ev['solved']:.1f}% of {ev['tested']}, "
                  f"mean cost {ev['mean_cost']}, {ev['seconds_per_state']:.1f} s each", flush=True)
        print(f"  ({time.time() - t0:.0f} s)", flush=True)
    value.cfg.walk_max = rec["walk_max"]["to"]
    value.cfg.force_sync = args.force_sync
    for key, setting in target_arguments(args).items():
        setattr(value.cfg, key, setting)
    print(f"  targets: {value.cfg.target_mode}" + ("" if value.cfg.target_mode == "one_step" else
          f", {value.cfg.search_expansions} nodes per search, weight {value.cfg.search_weight:g}, "
          f"share {value.cfg.search_share:g}"), flush=True)

    def save_rec() -> None:
        log_file.write_text(json.dumps(rec, indent=1))

    t_start = time.time() - 60 * rec["minutes"]
    while time.time() - t_start < 60 * args.minutes:
        n0 = len(value.history)
        value.train(max_updates=value.update + 10 ** 6, time_limit=60 * args.round_minutes, checkpoint=work,
                    log=lambda _m: None)
        rows = value.history[n0:]
        rec["minutes"] = (time.time() - t_start) / 60
        ev = evaluate(value, test, args.width, acfg.eval_weight, cap, give_up=acfg.eval_give_up,
                      budget=acfg.eval_budget * 60 * args.round_minutes)
        row = {"update": value.update, "minutes": round(rec["minutes"], 1), "target_copies": value.target_updates,
               "target_mean": float(np.mean([r["target_mean"] for r in rows])) if rows else None,
               "target_max": float(np.max([r["target_max"] for r in rows])) if rows else None,
               "loss": float(np.mean([r["loss"] for r in rows])) if rows else None,
               "target_mode": value.cfg.target_mode,
               "search_lift": float(np.mean([r["search_lift"] for r in rows])) if rows and "search_lift" in rows[0] else None,
               **ev}
        rec["tests"].append(row)
        full = ev["solved"] >= 1.0 and ev["complete"] and ev["mean_cost"] is not None
        row["calibration"] = calibration(ev)
        if args.stop == "values":
            if full:
                seen = min(rec.get("best_cost_seen", math.inf), ev["mean_cost"])
                rec["best_cost_seen"] = seen
                if ev["mean_cost"] <= seen * 1.02:       # the latest within 2% of the best: values propagated further
                    value.save(best_file)
                    rec["best"] = {"update": value.update, "mean_cost": ev["mean_cost"]}
        elif full and ev["mean_cost"] < rec.get("best", {}).get("mean_cost", math.inf):
            value.save(best_file)
            rec["best"] = {"update": value.update, "mean_cost": ev["mean_cost"]}
        save_rec()
        cal = row["calibration"]
        print(f"  {row['minutes']:6.1f} min, update {value.update}: copies {value.target_updates}, targets mean "
              f"{row['target_mean']:.1f} max {row['target_max']:.1f}, loss {row['loss']:.3f}; beam {args.width}: solved "
              f"{100 * ev['solved']:.1f}% of {ev['tested']}, mean cost {ev['mean_cost']}, {ev['seconds_per_state']:.1f} s each"
              + ("" if cal is None else f"; values/cost {cal:.2f}"), flush=True)
        t = rec["tests"]
        if args.stop == "values" and full and len(t) > args.patience:
            done_full = [x for x in t if x["solved"] >= 1.0 and x["complete"] and x["mean_cost"]]
            if len(done_full) > args.patience:
                costs = [x["mean_cost"] for x in done_full]
                cals = [x["calibration"] for x in done_full if x.get("calibration") is not None]
                shorter = min(costs[-args.patience:]) < min(costs[:-args.patience]) * 0.99
                rising = len(cals) > args.patience and max(cals[-args.patience:]) > max(cals[:-args.patience]) + args.calib_gain
                if not shorter and not rising:
                    print(f"  done: every test state solved at beam {args.width}; solutions stopped getting shorter and "
                          f"values/cost rose less than {args.calib_gain:g} in the last {args.patience} rounds", flush=True)
                    break
        elif full and len(t) > args.patience:
            grew = t[-1]["target_mean"] / max(1e-9, t[-1 - args.patience]["target_mean"]) - 1
            done_full = [x["mean_cost"] for x in t if x["solved"] >= 1.0 and x["complete"] and x["mean_cost"]]
            shorter = len(done_full) > args.patience and min(done_full[-args.patience:]) < min(done_full[:-args.patience]) * 0.99
            if grew < args.target_gain and not shorter:
                print(f"  done: every test state solved at beam {args.width}; targets grew {100 * grew:.1f}% in the last "
                      f"{args.patience} rounds and solutions stopped getting shorter", flush=True)
                break
        if pause.exists():
            print("  paused; run the same command to continue", flush=True)
            return

    # -- keep it only if it is better at the narrow beam ----------------------------------------------------------
    if "best" not in rec:
        print(f"no network solved every test state at beam {args.width}; the rung keeps its old network", flush=True)
        rec["result"] = "kept old"
        save_rec()
        sys.exit(1)
    value.load(best_file)
    ev = evaluate(value, final, args.width, acfg.eval_weight, cap, give_up=len(final))
    rec["after_final"] = ev
    old = rec["before_final"]
    new_c, old_c = (ev["mean_cost"] or math.inf), (old["mean_cost"] or math.inf)
    new_cal, old_cal = calibration(ev) or 0.0, calibration(old) or 0.0
    # higher values are a sign of progress only from one-step training: search targets raise them by themselves
    by_values = args.stop == "values" and value.cfg.target_mode == "one_step"
    better = ev["solved"] > old["solved"] or (ev["solved"] == old["solved"] and (
        new_c < old_c or (by_values and new_c <= old_c * 1.02 and new_cal >= old_cal + 0.05)))
    print(f"  final states at beam {args.width}: before {100 * old['solved']:.1f}% (mean cost {old['mean_cost']}, "
          f"values/cost {old_cal:.2f}), after {100 * ev['solved']:.1f}% (mean cost {ev['mean_cost']}, values/cost "
          f"{new_cal:.2f})", flush=True)
    if better:
        value.save(net_file)
        if rec_file.exists():                      # hand-trained rungs have no training record
            r = json.loads(rec_file.read_text())
            r["retrain"] = {"file": log_file.name, "update": value.update, "final_at_width": ev, "width": args.width}
            rec_file.write_text(json.dumps(r, indent=1))
        rec["result"] = "replaced"
        print(f"  the rung's network is replaced by update {value.update} (old one: {backup.name}); run the puzzle's "
              f"50-state teacher test again", flush=True)
    else:
        rec["result"] = "kept old"
        print("  not better than the old network at this beam: the rung keeps its old network", flush=True)
    save_rec()
    sys.exit(0 if better and ev["solved"] >= 1.0 else 1)


if __name__ == "__main__":
    main()
