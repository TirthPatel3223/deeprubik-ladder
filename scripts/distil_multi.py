"""One token V network, many puzzles: multi-teacher distillation (docs/universal_network.md, the multi-puzzle test).

    python scripts/distil_multi.py --tasks pilot --minutes 120 --tag pilot_192x4
    python scripts/distil_multi.py --tasks pilot --minutes 120 --d 384 --layers 6 --micro-tokens 80000 --tag pilot_384x6
    python scripts/distil_multi.py --tasks full --minutes 2400 --tag full_384x6 --d 384 --layers 6   # on Colab

Every puzzle is built by ``core.token_multi.build_distil_task``, so each is seen exactly as the network that solved the
Maltese saw it (piece tokens, 3D frames and axes, goal only through equality, no puzzle id), and is labelled by its own
teacher: its ladder (tables + rung networks, core/ladder_teacher.py), an exact table, or a whole-puzzle network.

**Training** is the Maltese V-only recipe (scripts/probe_qhead.py --no-q), shared by every puzzle:
- per puzzle, a pool of stratified walk states (core.whole.PhaseSampler) plus the states its teacher's own search
  visits on 4 scrambles (seed 11), labelled with V_T, its best child and that child's V_T; relabelled every round;
- each step fits V on ``--v-batch`` states: half pool states, half a child of a pool state (the teacher's best one in
  four times, else a random legal action), Huber loss on r = V - H in the puzzle's own cost units (``tp.scale``);
- **gradient accumulation**: a step is several micro-batches whose sizes add up to ``--v-batch`` (2,048 as in the
  Maltese run), each from one puzzle (no padding), the losses weighted by their share of the batch. The network has no
  batch statistics, so this is the same update as one batch of 2,048, whatever the network size;
- the puzzle of each micro-batch is drawn by weight: uniform at first, then by progress after each periodic screen
  (the share not solved plus the excess length over the teacher on the states both solved, between ``--floor`` and
  ``--weight-cap``), so no puzzle is starved or forgotten and none takes most of the training. A gate screen's few
  states do not change the weights; a resumed run recomputes them from the last periodic screen by these rules;
- learning rate 5e-4 with a 300-step warm-up and cosine decay to 5% over ``--minutes``.

**Measuring**:
- diagnostics every ``--diag-minutes``: per puzzle and phase, the regret of V on every child against the teacher, on
  held-out states the teacher's search visits (seed 7);
- screens every ``--screen-minutes``: per puzzle, V on every child searches ``--screen-states`` deep scrambles
  (seed 1) at beam ``--width``, with 3x the puzzle's scaled time limit; each of ``--slow-puzzles`` (default the
  Maltese) gets ``--screen-slow`` states at the screens between full ones (with ``--stop plateau``: every periodic screen;
  the final screen is always full). On the laptop pilot David's Gear and Tangram Extreme searches took ~90 s a state,
  48 of the 60 minutes of a 16-state screen; the Maltese's take ~160 s. Each puzzle's teacher searches the same states once
  (cached), for the length comparison. Every solution is replayed on the puzzle's own simulator.

**Stopping** (``--stop``):
- ``clock`` (default): train ``--minutes``, cosine learning rate over them.
- ``plateau``: train until learning stops paying, whatever the puzzle; ``--minutes`` is only a safety cap. After
  ``--min-minutes``, every diagnostic scores the network by its *waste*: per puzzle and phase, the regret of its
  greedy move over the phase's mean move cost (moves wasted per move of cost), averaged over phases and puzzles. When
  ``--plateau-diags`` diagnostics in a row have not lowered the best waste by ``--plateau-gain``, a gate screen runs
  (``--gate-states`` per puzzle): if every puzzle solves all of them within ``--gate-excess`` of its teacher's length,
  training ends. Otherwise the learning rate drops by ``--lr-drop`` (at most ``--lr-drops`` times) and training goes
  on; a plateau after the last drop ends training (diminishing returns). The learning rate is constant after the
  warm-up between drops. A fixed clock fits no puzzle set: the Maltese specialist needed 382 min, Tangram Extreme
  and the 15-puzzle were done well inside 60.

**Pausing**: <tag>.pause saves and exits; running the same command again continues (``--fresh`` starts over);
<tag>.stop ends the training early and runs the final screens. A round's checkpoint (<tag>.pt and <tag>.resume.pt) is
written every ``--round-minutes``. Everything goes to ``--out``/<tag>.* (default data/universal/multi).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.distill import Paused, diagnostics, label, log, run_searches, search_states  # noqa: E402
from core import teacher_check  # noqa: E402
from core.token_multi import (STUDENT_CONFIG, corpus_distil_task, registry_distil_task, tables_distil_task,  # noqa: E402
                              tile_distil_task)
from core.token_net import TokenNet, TokenNetConfig, TokenValue  # noqa: E402
from core.token_q import cosine_factor  # noqa: E402

# name -> (family, loader(device, log)). The training set of the plan of 2026-11-30, and the held-out puzzle.
TASKS = {
    "maltese": ("gear", lambda dev, lg: registry_distil_task(
        "maltese", dev, "gear", teacher_config="data/whole/maltese/distil_2000x4.best.pt", log=lg)),
    "davids_gear": ("gear", lambda dev, lg: tables_distil_task(
        "davids_gear", "puzzles/davids_gear/tables.json", "data/auto/davids_gear_cube/auto_r7", dev, "gear", log=lg)),
    "tangram_extreme": ("shape-shifting", lambda dev, lg: registry_distil_task(
        "tangram_extreme", dev, "shape-shifting", log=lg)),
    "pg_5x5x5": ("cube-face", lambda dev, lg: corpus_distil_task("pg_5x5x5", dev, "cube-face", log=lg)),
    "pg_3x3x3": ("cube-face", lambda dev, lg: corpus_distil_task("pg_3x3x3", dev, "cube-face", log=lg)),
    "pg_2x2x2": ("cube-face", lambda dev, lg: corpus_distil_task("pg_2x2x2", dev, "cube-face", log=lg)),
    "pg_skewb": ("cube-corner", lambda dev, lg: corpus_distil_task("pg_skewb", dev, "cube-corner", log=lg)),
    "pg_pyraminx": ("tetrahedron-vertex", lambda dev, lg: corpus_distil_task("pg_pyraminx", dev, "tetrahedron-vertex",
                                                                             log=lg)),
    "pg_helicopter": ("cube-edge", lambda dev, lg: corpus_distil_task("pg_helicopter", dev, "cube-edge", log=lg)),
    "pg_little_chop": ("cube-edge", lambda dev, lg: corpus_distil_task("pg_little_chop", dev, "cube-edge", log=lg)),
    "pg_pentultimate": ("dodecahedron-face", lambda dev, lg: corpus_distil_task("pg_pentultimate", dev,
                                                                                "dodecahedron-face", log=lg)),
    "tiles_8": ("tiles", lambda dev, lg: tile_distil_task(3, dev, log=lg)),
    "tiles_15": ("tiles", lambda dev, lg: tile_distil_task(
        4, dev, teacher_path="data/universal/teachers/tiles_15/teacher.best.pt", log=lg)),
    "tangram_original": ("shape-shifting", lambda dev, lg: registry_distil_task(
        "tangram_original", dev, "shape-shifting", ladder_name="table", log=lg)),
}
SETS = {
    "smoke": ["pg_2x2x2", "pg_skewb", "tiles_8"],
    "pilot": ["pg_2x2x2", "pg_skewb", "pg_pyraminx", "pg_3x3x3", "pg_helicopter", "tiles_8", "davids_gear",
              "tangram_extreme"],
    "full": ["maltese", "davids_gear", "tangram_extreme", "pg_5x5x5", "pg_3x3x3", "pg_2x2x2", "pg_skewb",
             "pg_pyraminx", "pg_helicopter", "pg_little_chop", "pg_pentultimate", "tiles_8", "tiles_15"],
    "holdout": ["tangram_original"],
}
SEARCH_BUDGET = {"maltese": 250.0}      # children per beam state per step, as the Maltese evaluation ran
CHILD_BEST_SHARE = 0.25                 # the Maltese recipe: the teacher's best child one time in four


def parse_tasks(text: str) -> list[str]:
    names: list[str] = []
    for part in [p for p in text.split(",") if p]:
        for name in SETS.get(part, [part]):
            if name not in TASKS:
                raise SystemExit(f"unknown task {name!r}; known: {', '.join(TASKS)} or sets {', '.join(SETS)}")
            if name not in names:
                names.append(name)
    return names


# -- pools ---------------------------------------------------------------------------------------------------------

@torch.no_grad()
def phase_costs(tp) -> list[float]:
    """Mean move cost of each phase's actions (1 for single moves, 6-10 for a rung of macros)."""
    costs = np.asarray(tp.wp.actions.costs, dtype=float)
    return [float(costs[np.asarray(ph.actions)].mean()) for ph in tp.wp.phases]


def waste(costs: list[float], diag: dict) -> float:
    """Moves wasted per move of cost by the student's greedy choice: each phase's regret over its mean move cost,
    averaged over the phases (``diag``: phase index -> the diagnostics' v_children row)."""
    vals = [float(v["regret"]) / costs[int(k)] for k, v in diag.items() if v.get("regret") is not None]
    return float(np.mean(vals)) if vals else 0.0


def screen_progress(student_rows: list[dict], teacher_rows: list[dict]) -> tuple[float, float | None]:
    """A puzzle's (share of test states not solved, excess length over the teacher) from one screen. The excess
    compares only the states both solved: the mean over the student's solved states against the teacher's over all
    of them mixes two sets (on the pilot's 119-min screen, David's Gear 153.1 on 14 states against 77.3 on 16)."""
    n = len(student_rows)
    unsolved = 1.0 - sum(1 for r in student_rows if r["solved"]) / max(1, n)
    pairs = [(s["length"], t["length"]) for s, t in zip(student_rows, teacher_rows) if s["solved"] and t["solved"]]
    if not pairs:
        return unsolved, None
    return unsolved, max(0.0, sum(s for s, _ in pairs) / sum(t for _, t in pairs) - 1.0)


def puzzle_weight(unsolved: float, excess: float | None, floor: float, cap: float) -> float:
    """A puzzle's sampling weight after a screen: what is left to learn (unsolved share + excess length), at least
    ``floor`` so a learned puzzle is not forgotten, at most ``cap`` so one puzzle cannot take most of the training
    (pilot 1: David's Gear took 59% from one screen while the 3x3x3, 10% over its teacher, sat at the floor)."""
    return min(cap, max(floor, unsolved + (excess or 0.0)))


def row_weight(stats: dict, floor: float, cap: float) -> float:
    """``puzzle_weight`` of one puzzle's screen entry; entries written before per-state rows were kept fall back to
    the mean lengths."""
    if "unsolved" in stats:
        return puzzle_weight(stats["unsolved"], stats["excess"], floor, cap)
    unsolved = 1.0 - stats["solved"] / max(1, stats["n"])
    m, t = stats.get("mean_length"), stats.get("teacher_length")
    return puzzle_weight(unsolved, None if (m is None or not t) else max(0.0, m / t - 1.0), floor, cap)


def make_pool(task, n: int, extra: torch.Tensor | None) -> dict:
    """``n`` sampled states (plus ``extra``, the teacher's search states), with V_T, the teacher's best child
    action and that child's V_T. Goal states are left out (they have no actions; V = 0 there by construction)."""
    tp = task.tp
    x = task.sampler.sample(n)
    if extra is not None and extra.numel():
        x = torch.cat([x, extra.to(x.device)])
    lab = label(tp, task.teacher, x, children=1 << 20)
    parts = {"states": [], "v": [], "best": [], "best_v": []}
    for k, (s, v, q) in lab.items():
        a = q.argmin(1)
        parts["states"].append(s)
        parts["v"].append(v)
        parts["best"].append(tp.ids[k][a])
        parts["best_v"].append(q.gather(1, a[:, None]).squeeze(1) - tp.costs[k][a].float())
    pool = {key: torch.cat(val) for key, val in parts.items()}
    return pool


def v_loss(task, tv: TokenValue, pool: dict, n: int) -> torch.Tensor:
    """V's Huber loss on n states of one puzzle: half pool states, half a child of a pool state (module docstring)."""
    tp = task.tp
    dev = pool["states"].device
    m = pool["states"].shape[0]
    idx = torch.randint(0, m, (n,), device=dev)
    half = n // 2
    x1, y1 = pool["states"][idx[:half]], pool["v"][idx[:half]]
    ci = idx[half:]
    parents = pool["states"][ci]
    best = torch.rand(ci.numel(), device=dev) < CHILD_BEST_SHARE
    acts = pool["best"][ci].clone()
    ph = tp.phase(parents)
    rnd = torch.nonzero(~best).reshape(-1)
    if rnd.numel():
        for k in torch.unique(ph[rnd]).tolist():
            rows = rnd[ph[rnd] == k]
            legal = tp.legal_all_phase(parents[rows], k)
            if legal is None:
                a = torch.randint(0, tp.ids[k].shape[0], (rows.numel(),), device=dev)
            else:
                a = torch.multinomial(legal.float(), 1).reshape(-1)
            acts[rows] = tp.ids[k][a]
    kids = tp.tq.step(parents, acts)
    with torch.no_grad():
        y_rand = task.teacher(kids[~best]) if bool((~best).any()) else torch.empty(0, device=dev)
    y2 = torch.empty(ci.numel(), device=dev)
    y2[best] = pool["best_v"][ci][best]
    y2[~best] = y_rand
    x, y = torch.cat([x1, kids]), torch.cat([y1, y2])
    view, vis = tv.inputs(x)
    with tv._autocast():
        _, _, r = tv.net.encode(view, vis)
    y = torch.where(tp.tq.is_goal(x), torch.zeros_like(y), y)
    u = tp.scale
    return F.smooth_l1_loss(r.float() / u, (y - tv.potential(x)) / u)


# -- the run ----------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="pilot", help=f"comma list of puzzles and/or sets ({', '.join(SETS)})")
    ap.add_argument("--minutes", type=float, default=120.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="data/universal/multi")
    ap.add_argument("--root", default=None, help="run from this directory (the repository with its data; on Colab)")
    ap.add_argument("--d", type=int, default=STUDENT_CONFIG["d"])
    ap.add_argument("--layers", type=int, default=STUDENT_CONFIG["layers"])
    ap.add_argument("--heads", type=int, default=STUDENT_CONFIG["heads"])
    ap.add_argument("--init", default=None, help="start from this network's weights (same input features)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-min", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--v-batch", type=int, default=2048, help="effective batch per optimizer step")
    ap.add_argument("--micro-tokens", type=int, default=200_000,
                    help="largest states x piece tokens in one micro-batch (GPU memory; the laptop: 200k at 2.75 M, "
                         "about 80k at 16.8 M)")
    ap.add_argument("--pool", type=int, default=200_000, help="sampled states per puzzle per round")
    ap.add_argument("--round-minutes", type=float, default=10.0)
    ap.add_argument("--diag-minutes", type=float, default=30.0)
    ap.add_argument("--screen-minutes", type=float, default=120.0)
    ap.add_argument("--screen-states", type=int, default=16)
    ap.add_argument("--screen-maltese", "--screen-slow", dest="screen_maltese", type=int, default=4,
                    help="states of each --slow-puzzles puzzle at the screens between the last (the final is full)")
    ap.add_argument("--slow-puzzles", default="maltese",
                    help="comma list: puzzles whose searches are slow (~90-160 s a state), screened on --screen-slow "
                         "states between full screens; with --stop plateau every periodic screen is such an interim one")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--time-factor", type=float, default=3.0, help="x each puzzle's scaled time limit per test state")
    ap.add_argument("--search-scrambles", type=int, default=4)
    ap.add_argument("--search-keep", type=float, default=0.02)
    ap.add_argument("--search-cap", type=int, default=200_000)
    ap.add_argument("--eval-states", type=int, default=300, help="held-out states per phase in the diagnostics")
    ap.add_argument("--floor", type=float, default=0.03, help="least weight of a puzzle after a screen")
    ap.add_argument("--weight-cap", type=float, default=0.5, help="largest weight of a puzzle after a screen")
    ap.add_argument("--compile", action="store_true", help="torch.compile the encoder (Linux / Colab: needs Triton)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="no training: the final screens of the saved network")
    ap.add_argument("--stop", choices=("clock", "plateau"), default="clock",
                    help="clock: train --minutes; plateau: until the waste stops falling (module docstring)")
    ap.add_argument("--min-minutes", type=float, default=60.0, help="plateau: no stop before this much training")
    ap.add_argument("--plateau-diags", type=int, default=2, help="plateau: diagnostics without a gain before acting")
    ap.add_argument("--plateau-gain", type=float, default=0.05, help="plateau: least relative drop of the best waste")
    ap.add_argument("--lr-drops", type=int, default=2, help="plateau: learning-rate drops before a plateau stops")
    ap.add_argument("--lr-drop", type=float, default=0.3, help="plateau: factor of each learning-rate drop")
    ap.add_argument("--gate-states", type=int, default=4, help="plateau: states per puzzle in a gate screen")
    ap.add_argument("--gate-excess", type=float, default=0.05, help="plateau: largest excess length over the teacher")
    ap.add_argument("--require-teachers", action="store_true",
                    help="exit unless every teacher passed its test of 50 deep scrambles (core/teacher_check.py)")
    args = ap.parse_args()
    if args.root:
        os.chdir(args.root)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    names = parse_tasks(args.tasks)
    slow = {x.strip() for x in args.slow_puzzles.split(",") if x.strip()}
    tag = args.tag or f"multi_{args.d}x{args.layers}_{int(args.minutes)}min"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stop_file, pause_file = out / f"{tag}.stop", out / f"{tag}.pause"
    resume_path, progress_path, log_path = out / f"{tag}.resume.pt", out / f"{tag}.progress.json", out / f"{tag}.log"
    if pause_file.exists():
        pause_file.unlink()
    if args.fresh:
        for f in (resume_path, progress_path):
            f.unlink(missing_ok=True)

    # -- puzzles ----------------------------------------------------------------------------------------------------
    tasks = {}
    for name in names:
        t0 = time.time()
        task = TASKS[name][1](dev, lambda _m: None)
        tp = task.tp
        tasks[name] = task
        log(f"{name}: {tp.pview.D} piece tokens, {tp.spec.n_generators} generators, phases "
            + ", ".join(f"{p.name} {len(p.actions)}" for p in tp.wp.phases)
            + f"; teacher {task.teacher_kind}; walks {task.cfg.depths}; {task.time_limit:.0f} s per test state "
              f"({time.time() - t0:.0f} s to build)")

    if args.require_teachers:
        ok, lines = teacher_check.verify(names, {n: t.teacher_fingerprint for n, t in tasks.items()})
        log("teacher tests (50 states, 2,000-5,000 random moves each):\n" + "\n".join(lines))
        if not ok:
            log("a teacher has not passed its test: not training on it (scripts/check_teachers.py)")
            sys.exit(1)

    net_cfg = TokenNetConfig(**{**STUDENT_CONFIG, "d": args.d, "layers": args.layers, "heads": args.heads})
    net = TokenNet(net_cfg).to(dev)
    if args.init:
        saved = torch.load(args.init, map_location=dev, weights_only=False)
        missing, unexpected = net.load_state_dict(saved["net"], strict=False)
        log(f"started from {args.init}: {len(missing)} new tensors, {len(unexpected)} unused")
    tvs = {name: TokenValue(net, t.tp, t.baseline) for name, t in tasks.items()}
    if args.compile:
        net.encode = torch.compile(net.encode, dynamic=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, fused=dev == "cuda")
    n_params = sum(p.numel() for p in net.parameters())
    log(f"student: {n_params / 1e6:.2f} M parameters, {asdict(net_cfg)}; effective batch {args.v_batch}")

    # -- resume -----------------------------------------------------------------------------------------------------
    step, elapsed0, weights, seen = 0, 0.0, {n: 1.0 for n in names}, {n: 0 for n in names}
    search: dict[str, torch.Tensor] = {}
    held: dict[str, torch.Tensor] = {}
    done = False
    if resume_path.exists():
        r = torch.load(resume_path, map_location=dev, weights_only=False)
        if r["config"] != asdict(net_cfg) or r["tasks"] != names:
            raise SystemExit(f"{resume_path} is for another network or task list; use --fresh or another --tag")
        net.load_state_dict(r["net"])
        opt.load_state_dict(r["opt"])
        step, elapsed0, weights, seen, done = r["step"], r["elapsed"], r["weights"], r["seen"], r.get("done", False)
        search = {k: v.to(dev) for k, v in r["search"].items()}
        held = {k: v.to(dev) for k, v in r["held"].items()}
        torch.set_rng_state(r["rng_torch"].cpu())
        np.random.set_state(r["rng_numpy"])
        log(f"resuming {tag}: step {step}, {elapsed0 / 60:.1f} of {args.minutes} min trained"
            + (", training finished" if done else ""))
    done = done or args.eval_only
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"screens": [], "diagnostics": []}
    steering = [s for s in progress["screens"]
                if s.get("reweight", not s["label"].startswith("gate")) and set(names) <= set(s["tasks"])]
    if steering:        # resumed: the weights by the current rules from the last screen that steers training
        weights = {n: row_weight(steering[-1]["tasks"][n], args.floor, args.weight_cap) for n in names}
        total = sum(weights.values())
        log(f"weights from the {steering[-1]['label']} screen: "
            + ", ".join(f"{n} {100 * weights[n] / total:.0f}%" for n in names))

    def write_progress() -> None:
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(progress, indent=1))
        tmp.replace(progress_path)

    def check_pause() -> None:
        if pause_file.exists():
            raise Paused()

    t0 = time.time()
    for name, task in tasks.items():                   # the teachers' own search states: training and held out
        if name in search:
            continue
        tp = task.tp
        budget = SEARCH_BUDGET.get(name)
        s_train = search_states(tp, task.teacher, [tp.pair_from_visible(v) for v in task.cases(11, args.search_scrambles)],
                                args.search_keep, args.search_cap, 4096, task.max_steps, task.time_limit, True, budget)
        s_held = search_states(tp, task.teacher, [tp.pair_from_visible(v) for v in task.cases(7, 2)],
                               args.search_keep, 4 * args.eval_states * tp.K, 4096, task.max_steps, task.time_limit,
                               True, budget)
        search[name], held[name] = s_train, s_held
        log(f"  {name}: {s_train.shape[0]} search states for training, {s_held.shape[0]} held out")
    eval_pools = {name: label(t.tp, t.teacher, held[name]) for name, t in tasks.items()}
    phase_cost = {name: phase_costs(t.tp) for name, t in tasks.items()}
    log(f"search states ready ({time.time() - t0:.0f} s)")

    t_start = time.time() - elapsed0

    def save(finished: bool = False) -> None:
        torch.save({"net": net.state_dict(), "config": asdict(net_cfg), "tasks": names, "steps": step}, out / f"{tag}.pt")
        tmp = resume_path.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "config": asdict(net_cfg), "tasks": names,
                    "step": step, "elapsed": time.time() - t_start, "weights": weights, "seen": seen, "done": finished,
                    "search": {k: v.cpu() for k, v in search.items()}, "held": {k: v.cpu() for k, v in held.items()},
                    "rng_torch": torch.get_rng_state(), "rng_numpy": np.random.get_state()}, tmp)
        tmp.replace(resume_path)

    def screen(full: bool, label_: str, n_states: int | None = None, reweight: bool = True) -> dict:
        """V on every child searches each puzzle's test states; its teacher's searches of the same states once.
        ``reweight``: set the puzzles' sampling weights from the result (the periodic screens; not the gate's few
        states, too few to steer training)."""
        row = {"label": label_, "step": step, "minutes": round((time.time() - t_start) / 60, 1), "tasks": {},
               "reweight": reweight}
        for name, task in tasks.items():
            n = args.screen_states if (full or name not in slow) else args.screen_maltese
            n = n if n_states is None else min(n, n_states)
            cases = task.cases(1, n)
            budget = SEARCH_BUDGET.get(name)
            limit = task.time_limit * args.time_factor
            tcache = out / f"teacher_{name}_w{args.width}.json"
            store = json.loads(tcache.read_text()) if tcache.exists() else {}
            trows = store.get("rows", [])
            if len(trows) < n:
                def tsave(rs: list) -> None:
                    tcache.write_text(json.dumps({"rows": rs}, indent=1))
                teacher = run_searches(f"{name} teacher", task.tp, task.teacher, None, 1, cases, task.check,
                                       args.width, task.max_steps, limit, True, budget, rows=trows, save=tsave,
                                       pause=check_pause, metric=task.metric)
                trows = teacher["rows"]
            student = run_searches(f"{name} student", task.tp, tvs[name].value, None, 1, cases, task.check,
                                   args.width, task.max_steps, limit, True, budget, pause=check_pause,
                                   metric=task.metric)
            t_ok = [r for r in trows[:n] if r["solved"]]
            t_len = float(np.mean([r["length"] for r in t_ok])) if t_ok else None
            unsolved, excess = screen_progress(student["rows"], trows[:n])
            row["tasks"][name] = {"solved": student["solved"], "n": student["n"], "mean_length": student["mean_length"],
                                  "teacher_length": t_len, "seconds_per_state": student["seconds_per_state"],
                                  "unsolved": unsolved, "excess": excess,
                                  "rows": [{"solved": r["solved"], "length": r.get("length"),
                                            "seconds": round(r["seconds"], 1)} for r in student["rows"]]}
            if reweight:
                weights[name] = row_weight(row["tasks"][name], args.floor, args.weight_cap)
        row["weights"] = dict(weights)
        progress["screens"].append(row)
        write_progress()
        log(f"  screen {label_}: " + "; ".join(f"{k} {v['solved']}/{v['n']} {v['mean_length']} (teacher {v['teacher_length']})"
                                              for k, v in row["tasks"].items()))
        if reweight:
            log_weights("after the screen")
        return row

    def log_weights(when: str) -> None:
        total = sum(weights.values())
        log(f"  training shares {when}: " + ", ".join(f"{n} {100 * weights[n] / total:.0f}%" for n in names))

    stopping = progress.setdefault("stopping", {"mode": args.stop, "drops": 0, "waste": [], "events": []})
    stop_now = False

    def judge(row: dict) -> bool:
        """--stop plateau, after a diagnostic: True when training should end (module docstring)."""
        nonlocal_waste = float(np.mean([waste(phase_cost[n], row["tasks"][n]) for n in names]))
        stopping["waste"].append(nonlocal_waste)
        trained = (time.time() - t_start) / 60
        log(f"  waste {nonlocal_waste:.3f} moves per move of cost (best before {min(stopping['waste'][:-1], default=None)});"
            f" learning rate x{args.lr_drop ** stopping['drops']:.2g}")
        hist, k = stopping["waste"], args.plateau_diags
        if trained < args.min_minutes or len(hist) <= k or min(hist[-k:]) < min(hist[:-k]) * (1 - args.plateau_gain):
            return False
        gate = screen(full=True, label_=f"gate {trained:.0f} min", n_states=args.gate_states, reweight=False)
        met = all(v["solved"] == v["n"] and v["teacher_length"] and v["mean_length"] is not None
                  and v["mean_length"] <= v["teacher_length"] * (1 + args.gate_excess) for v in gate["tasks"].values())
        event = {"minutes": round(trained, 1), "step": step, "waste": nonlocal_waste, "gate_met": met}
        if met:
            event["action"] = "stop: gate met"
        elif stopping["drops"] < args.lr_drops:
            stopping["drops"] += 1
            stopping["waste"] = [nonlocal_waste]          # the next plateau is judged from here
            event["action"] = f"learning rate x{args.lr_drop ** stopping['drops']:.2g}"
        else:
            event["action"] = "stop: diminishing returns after the last learning-rate drop"
        stopping["events"].append(event)
        write_progress()
        log(f"  plateau at {trained:.0f} min: gate {'met' if met else 'not met'} -> {event['action']}")
        return event["action"].startswith("stop")

    pools: dict[str, dict] = {}
    pool_t = diag_t = -1e9
    screen_t = checked_t = time.time()
    sums: dict[str, list] = {n: [] for n in names}
    try:
        while not done and time.time() - t_start < 60 * args.minutes:
            if time.time() - pool_t > 60 * args.round_minutes:
                if step:
                    save()
                pools = {}
                if dev == "cuda":
                    torch.cuda.empty_cache()
                t0 = time.time()
                for name, task in tasks.items():
                    pools[name] = make_pool(task, args.pool, search[name])
                pool_t = time.time()
                log(f"  pools: " + ", ".join(f"{k} {v['states'].shape[0]}" for k, v in pools.items())
                    + f" labelled in {pool_t - t0:.0f} s")
            # Diagnostics and screens are evaluation, not training: their time is taken off the training clock (the
            # clock that ends the run and drives the learning-rate schedule), so --minutes is training time as in the
            # Maltese specialist, and network sizes whose searches differ in speed get equal training time.
            if time.time() - diag_t > 60 * args.diag_minutes:
                t_eval = time.time()
                row = {"step": step, "minutes": round((time.time() - t_start) / 60, 1), "tasks": {}}
                for name, task in tasks.items():
                    d = diagnostics(task.tp, tvs[name], eval_pools[name], args.eval_states, children=True, q_head=False)
                    row["tasks"][name] = {str(k): v["v_children"] for k, v in d.items()}
                    log(f"  diag {name}: " + "; ".join(f"{task.tp.wp.phases[k].name} regret {v['v_children']['regret']:.2f}"
                                                      for k, v in d.items()))
                progress["diagnostics"].append(row)
                write_progress()
                if args.stop == "plateau" and step:
                    stop_now = judge(row)
                diag_t = time.time()
                t_start += diag_t - t_eval
                if stop_now:
                    log(f"  training ends at step {step} ({(time.time() - t_start) / 60:.1f} min)")
                    break
            if time.time() - screen_t > 60 * args.screen_minutes:
                t_eval = time.time()
                save()
                screen(full=args.stop == "clock" and len(progress["screens"]) % 2 == 1,
                       label_=f"{(time.time() - t_start) / 60:.0f} min")
                screen_t = time.time()
                t_start += screen_t - t_eval
                log(f"  screen took {(screen_t - t_eval) / 60:.1f} min (not counted as training time)")
            # -- one optimizer step: micro-batches adding up to --v-batch, one puzzle each -----------------------
            net.train()
            opt.zero_grad(set_to_none=True)
            w = np.array([weights[n] for n in names], dtype=float)
            left = args.v_batch
            while left > 0:
                name = names[int(np.random.choice(len(names), p=w / w.sum()))]
                task = tasks[name]
                n = int(min(left, max(64, args.micro_tokens // max(1, task.tp.pview.D))))
                loss = v_loss(task, tvs[name], pools[name], n)
                (loss * (n / args.v_batch)).backward()
                sums[name].append(loss.detach())                  # read when logged: no GPU stall per micro-batch
                seen[name] += n
                left -= n
            frac = (time.time() - t_start) / (60 * args.minutes)
            lr = args.lr * min(1.0, (step + 1) / args.warmup) * (
                args.lr_drop ** stopping["drops"] if args.stop == "plateau" else cosine_factor(frac, args.lr_min))
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 500 == 0:
                log(f"  step {step:6d}  {(time.time() - t_start) / 60:6.1f} min  lr {lr:.2e}  "
                    + "  ".join(f"{k} {float(torch.stack(v).mean()):.4f}" for k, v in sums.items() if v))
                sums = {n: [] for n in names}
            if step % 500 == 0 or time.time() - checked_t > 30:      # the pause and stop files, at least every 30 s
                checked_t = time.time()
                check_pause()
                if stop_file.exists():
                    log(f"  {stop_file.name} found: training ends at step {step}")
                    break
    except (Paused, KeyboardInterrupt):
        save()
        log(f"paused at step {step} after {(time.time() - t_start) / 60:.1f} min; run the same command to continue")
        return
    if not done:
        log(f"trained {step} steps in {(time.time() - t_start) / 60:.1f} min; samples per puzzle {seen}")
        save(finished=True)
    pools = {}
    if dev == "cuda":
        torch.cuda.empty_cache()
    try:
        screen(full=True, label_="final")
    except (Paused, KeyboardInterrupt):
        log("paused during the final screens; run the same command again to continue")
        return
    record = {"tasks": names, "config": asdict(net_cfg), "parameters": n_params, "steps": step, "seen": seen,
              "args": vars(args), "screens": progress["screens"], "diagnostics": progress["diagnostics"]}
    (out / f"{tag}.json").write_text(json.dumps(record, indent=1))
    log(f"written {out / (tag + '.json')}")
    _ = math


if __name__ == "__main__":
    main()
