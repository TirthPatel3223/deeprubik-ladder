"""Teach one network the whole puzzle from its ladder: the ladder's tables and rung networks are the teacher
(core/ladder_teacher.py), and the network alone solves.

    python scripts/distil_whole.py --puzzle maltese --res-dim 2000 --blocks 4 --minutes 240

docs/one_network.md, "Distilled from the ladder". Each update:
- draws training states by the stratified walks of core/whole.py (``PhaseSampler``);
- adds, for each, the child the teacher rates cheapest (cost + V_T) and ``--kids`` random children, so that the
  network learns the differences between siblings, which is what the search ranks;
- fits V = H + r to the teacher's V_T on all of them. H is the ``smooth`` potential with the teacher's mixed means
  as rung costs, so r stays small.

Every ``--round-minutes`` it measures, on held-out states of each phase, what a pick by the network's V costs over
the teacher's best (regret, in the teacher's values) and the spread of its errors among siblings. Then it searches
the 16 test states (seed 1) with the network alone. ``--teacher-test`` first searches them with V_T itself, the
level the network is taught.

The checkpoint is a ``WholeValue`` (core/whole.py), so scripts/accept_whole.py takes it as it is.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import AcceptanceConfig, deep_scrambles, solve_time_limit  # noqa: E402
from core.ladder import Ladder  # noqa: E402
from core.ladder_teacher import LadderTeacher  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.structure import analyse  # noqa: E402
from core.whole import PhaseSampler, TorchBaseline, TorchWhole, WholeConfig, WholePuzzle, WholeSolver, WholeValue  # noqa: E402
from puzzles.registry import get_puzzle  # noqa: E402
from scripts.train_whole import better, run_tests  # noqa: E402


class DistilledValue(WholeValue):
    """A ``WholeValue`` whose training states include children and whose targets are the teacher's V_T."""

    teacher: LadderTeacher
    kids_per_state: int = 4

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        n_par = max(1, n // (2 + self.kids_per_state))
        parents = self.sampler.sample(n_par)
        ph = self.tw.phase(parents)
        parts = [parents]
        for k in range(self.tw.K):
            rows = torch.nonzero(ph == k).reshape(-1)
            for i in range(0, rows.numel(), 2048):
                kids, q = self.teacher.child_values(parents[rows[i:i + 2048]], k)
                m, n_act = q.shape
                ar = torch.arange(m, device=self.device)
                parts.append(kids[ar, q.argmin(1)])
                pick = torch.randint(0, n_act, (m, self.kids_per_state), device=self.device)
                parts.append(kids[ar[:, None], pick].reshape(-1, kids.shape[-1]))
        states = torch.cat(parts)
        return states[torch.randperm(states.shape[0], device=self.device)]

    @torch.no_grad()
    def training_targets(self, states: torch.Tensor) -> torch.Tensor:
        return self.teacher.value(states)


@torch.no_grad()
def held_out(teacher: LadderTeacher, sampler: PhaseSampler, tw: TorchWhole, per_phase: int, seed: int = 7) -> dict:
    """Fixed parents of each phase, their children and the teacher's cost + V_T of every child."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = {}
    pool = sampler.sample(per_phase * tw.K * 4)
    ph = tw.phase(pool)
    for k in range(tw.K):
        par = pool[ph == k][:per_phase]
        kids, q = teacher.child_values(par, k)
        out[k] = (par, kids, q)
    return out


@torch.no_grad()
def diagnose(value: WholeValue, teacher: LadderTeacher, held: dict) -> dict:
    """Per phase: the teacher's cost of the network's pick over its own best (regret), the RMS of the network's
    child errors about their per-state mean (centred), the signed error on the parents, and how often the network
    picks the teacher's best child."""
    tw = value.tw
    out = {}
    for k, (par, kids, q_t) in held.items():
        if par.shape[0] == 0:
            continue
        v = value.value(kids.reshape(-1, kids.shape[-1])).reshape(q_t.shape)
        q_s = tw.costs[k][None, :] + v
        pick = q_s.argmin(1)
        regret = q_t.gather(1, pick[:, None]).squeeze(1) - q_t.min(1).values
        err = q_s - q_t
        out[tw.wp.phases[k].name] = {
            "regret": float(regret.mean()), "agree": float((pick == q_t.argmin(1)).float().mean()),
            "centred": float((err - err.mean(1, keepdim=True)).pow(2).mean().sqrt()),
            "signed": float((value.value(par) - teacher.value(par)).mean()),
            "move_cost": float(tw.costs[k].mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", default="maltese")
    ap.add_argument("--ladder", default="learned")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--res-dim", type=int, default=2000)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--states", type=int, default=200_000, help="training states per update, children included")
    ap.add_argument("--kids", type=int, default=4, help="random children per sampled state, besides the best one")
    ap.add_argument("--itrs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-decay", type=float, default=0.99998, help="per training iteration")
    ap.add_argument("--minutes", type=float, default=240.0)
    ap.add_argument("--round-minutes", type=float, default=30.0)
    ap.add_argument("--held-out", type=int, default=512, help="held-out states per phase for the diagnostics")
    ap.add_argument("--test-states", type=int, default=16)
    ap.add_argument("--test-time", type=float, default=None, help="seconds per test state (default: the puzzle's scaled limit)")
    ap.add_argument("--beam", type=int, default=4096)
    ap.add_argument("--weight", type=float, default=0.3)
    ap.add_argument("--budget", type=float, default=250.0, help="test searches: children per beam state per step")
    ap.add_argument("--rung-keys", action="store_true",
                    help="test searches: duplicates by the phase's own slots, as the ladder's rung search")
    ap.add_argument("--teacher-test", action="store_true", help="first search the test states with the teacher's V_T")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fresh", action="store_true", help="start over instead of resuming")
    args = ap.parse_args()

    entry = get_puzzle(args.puzzle)
    puzzle = entry.build()
    model = build_point_model(puzzle)
    ladder = Ladder(model, analyse(model), entry.ladders()[args.ladder], mitm_radius=args.radius, log=lambda _m: None)
    ladder.build(cache_dir=entry.cache_dir(args.ladder, args.radius))
    notation = entry.notation(ladder.alg)
    metric = notation.metrics[0][0]
    test_time = args.test_time if args.test_time is not None else solve_time_limit(puzzle)
    out = Path(args.out) if args.out else Path("data") / "whole" / entry.name / f"distil_{args.res_dim}x{args.blocks}.pt"
    best_path = out.with_name(out.stem + ".best.pt")
    record_path = out.with_name(out.stem + ".train.json")
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wp = WholePuzzle(ladder, mask="rung")
    cfg = WholeConfig(res_dim=args.res_dim, num_blocks=args.blocks, batch_size=args.batch, states_per_update=args.states,
                      itrs_per_update=args.itrs, lr=args.lr, lr_decay=args.lr_decay, baseline="smooth")
    tw = TorchWhole(wp, dev)
    sampler = PhaseSampler(tw, cfg, log)
    resume = out.exists() and not args.fresh
    if resume:
        saved = WholeValue.read_config(out)
        cfg.depths, cfg.mix_walks, cfg.phase_weights = saved.depths, saved.mix_walks, saved.phase_weights
    else:
        sampler.measure_walks()
        d = np.asarray(cfg.depths, dtype=float)
        cfg.phase_weights = tuple((d / d.sum()).tolist())
    teacher = LadderTeacher(ladder, tw, sampler, log=log)
    if resume and record_path.exists():
        teacher.set_mixed(json.loads(record_path.read_text())["teacher"]["mixed"])
    cfg.rung_costs = tuple(round(m, 3) for m in teacher.mixed)

    DistilledValue.teacher = teacher
    DistilledValue.kids_per_state = args.kids
    if resume:
        value = DistilledValue(wp, WholeValue.read_config(out), dev, log=log).load(out)
        log(f"resumed {out} at update {value.update}")
    else:
        value = DistilledValue(wp, cfg, dev, log=log)
    value.search_budget = args.budget
    value.search_rung_keys = args.rung_keys
    n_par = sum(p.numel() for p in value.net.parameters())
    log(f"{entry.title}: whole state of {wp.quotient.n_slots} slots, actions per phase "
        + ", ".join(f"{p.name} {len(p.actions)}" for p in wp.phases)
        + f"; one network {value.cfg.res_dim} x {value.cfg.num_blocks} blocks, {n_par / 1e6:.1f} M parameters; "
        f"potential {value.cfg.baseline} {list(value.cfg.rung_costs)}; walks {list(value.cfg.depths)}, mixing "
        f"{list(value.cfg.mix_walks)}; {args.kids} random children + the best per state; tests {test_time:g} s per state")

    held = held_out(teacher, sampler, tw, args.held_out)
    scrambles = deep_scrambles(AcceptanceConfig(n_states=args.test_states, seed=1), puzzle.num_moves)
    solver = WholeSolver(ladder, value)

    def whole_solve(state, limit):
        return solver.solve(state, beam=args.beam, weight=args.weight, time_limit=limit)

    record = json.loads(record_path.read_text()) if resume and record_path.exists() else {
        "puzzle": entry.name, "ladder": args.ladder, "args": vars(args), "metric": metric,
        "teacher": {"kinds": teacher.kinds, "mixed": teacher.mixed}, "rounds": [], "train_seconds": 0.0,
        "best": None, "teacher_test": None}

    def save_record() -> None:
        record["log"] = lines[-300:]
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record, indent=1))

    def describe(test: dict) -> str:
        line = f"solved {test['solved']:.0%} of {test['tested']}/{test['n']}"
        if test["mean_length"] is not None:
            line += (f", mean {test['mean_length']:.1f} {metric} (cost {test['mean_cost']:.1f}, per phase "
                     f"{test['per_phase']}), {test['seconds_per_state']:.1f} s per state")
        return line

    if args.teacher_test and record.get("teacher_test") is None:
        value.value = teacher.value                  # the search reads self.value: V_T itself
        t0 = time.time()
        test = run_tests(whole_solve, puzzle, scrambles, notation.lengths, metric, test_time)
        del value.value
        record["teacher_test"] = {k: v for k, v in test.items() if k != "rows"}
        log(f"the teacher's V_T, searched as the network will be: {describe(test)} ({(time.time() - t0) / 60:.1f} min); "
            f"table misses {teacher.misses}")
        save_record()

    while record["train_seconds"] < 60 * args.minutes:
        t0 = time.time()
        span = min(60 * args.round_minutes, 60 * args.minutes - record["train_seconds"])
        value.train(max_updates=10**9, time_limit=span, checkpoint=out, log_every=10)
        record["train_seconds"] += time.time() - t0
        diag = diagnose(value, teacher, held)
        log(f"after {record['train_seconds'] / 60:.0f} min (update {value.update}): " + "; ".join(
            f"{name} regret {d['regret']:.2f} (move {d['move_cost']:.1f}), agree {d['agree']:.0%}, centred "
            f"{d['centred']:.2f}, signed {d['signed']:+.2f}" for name, d in diag.items()))
        test = run_tests(whole_solve, puzzle, scrambles, notation.lengths, metric, test_time)
        test.update(update=value.update, minutes=round(record["train_seconds"] / 60, 1))
        line = f"test after {test['minutes']:.0f} min (update {value.update}): {describe(test)}"
        if better(test, record["best"]):
            shutil.copyfile(out, best_path)
            record["best"] = {k: v for k, v in test.items() if k != "rows"}
            line += "  [best so far, kept]"
        log(line)
        record["rounds"].append({"minutes": test["minutes"], "update": value.update, "diagnostics": diag,
                                 "test": {k: v for k, v in test.items() if k != "rows"}})
        save_record()
    save_record()


if __name__ == "__main__":
    main()
