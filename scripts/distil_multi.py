"""One token V network, many puzzles: multi-teacher distillation (docs/universal_network.md, the multi-puzzle test).

    python scripts/distil_multi.py --tasks pilot --minutes 120 --tag pilot_192x4
    python scripts/distil_multi.py --tasks pilot --minutes 120 --d 384 --layers 6 --micro-tokens 80000 --tag pilot_384x6
    python scripts/distil_multi.py --tasks full --minutes 2400 --tag full_384x6 --d 384 --layers 6   # on Colab

Every puzzle is built by ``core.token_multi.build_distil_task``, so each is seen exactly as the network that solved the
Maltese saw it (piece tokens, 3D frames and axes, goal only through equality, no puzzle id), and is labelled by its own
teacher: its ladder (tables + rung networks, core/ladder_teacher.py), an exact table, or a whole-puzzle network.

**Training** is the Maltese V-only recipe (scripts/probe_qhead.py --no-q), shared by every puzzle:
- per puzzle, a pool of stratified walk states (core.whole.PhaseSampler) plus the states its teacher's own search
  visits on 4 scrambles (seed 11), labelled with V_T, its best child and that child's V_T; relabelled every round.
  The teacher's states are collected once, when the run starts, and kept in <tag>.resume.pt. Each phase takes the
  first states that arrive, which on David's Gear all came from the first scramble;
- ``--search-pool both`` (off by default): the teacher's states are shared equally among the 4 scrambles and sampled
  over the whole of each search (a resumed run collects them again), and every round the **network being trained**
  searches fresh scrambles (beam ``--student-width``, at most ``--student-seconds`` per puzzle). The states its search
  keeps are labelled by the teacher, and ``--student-share`` of the pool states trained on are drawn from them
  (DAgger: the learner chooses the states, the teacher labels them). The searches count as training time. Each
  round logs, and keeps in the progress file, the student's V minus the teacher's on its new search states.
  ``--student-search q`` searches with the Q head instead (it picks the children, V cuts them: far cheaper, so a wide
  beam fits), and ``--keep-teacher-states`` leaves a resumed run's teacher states as they are;
- ``--search-pool frontier`` (off by default; docs/search_distribution.md): the teacher's states as with ``both``, and
  every round, once ``--student-start`` minutes are trained, the network being trained runs its own search (the fast
  one with ``--student-search q``: the Q head shortlists, V cuts) on fresh scrambles of each ``--student-puzzles``
  puzzle, for that puzzle's ``--student-budget`` seconds, each search at most ``--student-search-seconds``. At every
  step it records ``--student-per-step`` kept states, one random child of each (unselected: the region the search
  chooses from) and as many of the states it valued (the shortlist). They go into the puzzle's **replay buffer**, the
  last ``--own-buffer`` states, kept over rounds (DAgger aggregates; one round's states alone did not help,
  2026-12-07) and saved with the run. Each round ``--own-pool`` of them are labelled by the teacher (V_T, and Q_T of
  every action) and, once the buffer holds ``--own-min``, take ``--student-share`` of the puzzle's pool draws, for
  V and the Q head alike. Before training on a round's new states, the log gives per phase the student's V minus
  the teacher's on the kept, shortlisted and unselected states, and how much of a kept state's error its child
  shares (the measures of docs/search_distribution.md);
- ``--q-weight W`` (off by default) also trains the Q head (one pass over a parent estimates every child), jointly
  with V: on the pool states of each micro-batch, from the same encoder pass, against the teacher's value of every
  child (``q_loss``: Huber on the centred and, at half weight, the absolute Q, and the listwise ranking loss at 0.2,
  as scripts/probe_qhead.py). The labels cost nothing extra. Diagnostics then report the Q head's regret beside V's;
- ``--dec-layers N`` gives the Q head the action decoder (group 3 of docs/universal_network.md) in place of the MLP
  advantage head. From an ``--init`` network without one, every trained tensor loads, the decoder's start fresh and
  A(s,a) starts at 0 (``init_from``); ``--new-lr-mult`` sets their learning rate against the rest, and
  ``--init-buffer`` carries over a frontier run's replay buffers and the teacher's search states (step 2 of
  docs/search_distribution.md);
- each step fits V on ``--v-batch`` states: half pool states, half a child of a pool state (the teacher's best one in
  four times, else a random legal action), Huber loss on r = V - H in the puzzle's own cost units (``tp.scale``);
- **gradient accumulation**: a step is several micro-batches whose sizes add up to ``--v-batch`` (2,048 as in the
  Maltese run), each from one puzzle (no padding), the losses weighted by their share of the batch. The network has no
  batch statistics, so this is the same update as one batch of 2,048, whatever the network size;
- the puzzle of each micro-batch is drawn by weight: uniform at first, then by progress after each periodic screen
  (the share not solved plus the excess length over the teacher on the states both solved, between ``--floor`` and
  ``--weight-cap``), so no puzzle is starved or forgotten and none takes most of the training. A gate screen's few
  states do not change the weights; a resumed run recomputes them from the last periodic screen by these rules.
  Caveat: a puzzle of few piece tokens fills a whole step in one draw (at 80k micro-tokens, any of 39 tokens or
  fewer), so the states each puzzle gets are not its weight (pilot 2, 28% each: 3x3x3 36%, David's Gear 31%,
  Tangram Extreme 16%) and most steps hold one puzzle. ``--mix quota`` gives every step each puzzle's share of
  the states instead (tiny shares join a step with ``--min-micro`` states, by chance in proportion);
- ``--steer regret`` (no search): after every diagnostic, puzzle *and rung* weights from each rung's held-out
  regret above a reference run's (``--ref-progress``, e.g. pilot 1) or above its own best so far, less
  ``--regret-noise``; ``--uniform-share`` of the training is spread as pilot 1 did (``steer_weights``). The pool
  states of a puzzle are then drawn per phase by its rung weights (``pool_rows``);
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

**Pausing**: <tag>.pause saves and exits, as does reaching ``--pause-at`` minutes of training (the learning-rate
schedule still runs over ``--minutes``); running the same command again continues (``--fresh`` starts over);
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

from core.distill import (Paused, beam_states, diagnostics, frontier_states, label, log, run_searches,  # noqa: E402
                          search_states)
from core import teacher_check  # noqa: E402
from core.token_multi import (STUDENT_CONFIG, corpus_distil_task, registry_distil_task, tables_distil_task,  # noqa: E402
                              tile_distil_task)
from core.token_net import TokenNet, TokenNetConfig, TokenValue  # noqa: E402
from core.token_q import cosine_factor, rank_loss  # noqa: E402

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
STUDENT_SEED = 1_000_000                # + the step: the student's scrambles, apart from seeds 1, 7 and 11
Q_RANK_WEIGHT, Q_RANK_TAU = 0.2, 0.15   # the ranking loss and its temperature (x the phase's mean move cost)
Q_CHILDREN = 1 << 17                    # most Q outputs (parents x actions) of one phase in a micro-batch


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


def mean_regrets(diags: list[dict], window: int) -> dict:
    """Each puzzle's and phase's held-out regret, averaged over the last ``window`` diagnostics that measured it:
    puzzle -> phase (str) -> regret."""
    out: dict = {}
    for row in diags[-window:]:
        for name, phases in row["tasks"].items():
            for k, v in phases.items():
                if v.get("regret") is not None:
                    out.setdefault(name, {}).setdefault(k, []).append(float(v["regret"]))
    return {name: {k: float(np.mean(v)) for k, v in phases.items()} for name, phases in out.items()}


def cap_shares(w: dict, cap: float) -> dict:
    """Shares (summing to 1) with none above ``cap``: the excess goes to the others in proportion, until none is
    over (``--weight-cap``: pilot 1's David's Gear took 59% from one screen)."""
    w = dict(w)
    for _ in range(len(w)):
        over = {n for n, v in w.items() if v > cap + 1e-12}
        if not over:
            break
        extra = sum(w[n] - cap for n in over)
        rest = sum(v for n, v in w.items() if n not in over and v < cap)
        for n in over:
            w[n] = cap
        for n in w:
            if n not in over and w[n] < cap and rest > 0:
                w[n] += extra * w[n] / rest
    return w


def steer_weights(diags: list[dict], ref: dict | None, names: list[str], depths: dict, uniform: float, noise: float,
                  window: int, cap: float = 1.0) -> tuple[dict, dict, dict]:
    """``--steer regret``: puzzle and rung sampling weights from the diagnostics, no search. Each rung's score is
    the larger of its held-out regret (mean of the last ``window`` diagnostics) above its reference (``ref``, e.g.
    pilot 1's final regrets; none: 0) and its rise over its own best mean so far (forgetting), less ``noise``,
    clipped at 0 (RHO-LOSS / DoReMi: excess over what is achievable, not raw error, which would favour the
    8-puzzle and the 2x2x2: high regret, yet solved at the teacher's length). ``1 - uniform`` of the training goes to the rungs in proportion to their scores; ``uniform`` is spread
    as pilot 1 did (every puzzle equal, its rungs in proportion to their walk depths), which also feeds rungs with
    no measurement. Returns (puzzle weights, rung weights per puzzle summing to 1, scores)."""
    base = {}
    for name in names:
        d = np.asarray(depths[name], dtype=float)
        for k in range(len(d)):
            base[(name, k)] = float(d[k] / d.sum()) / len(names)
    cur = mean_regrets(diags, window)
    best: dict = {}
    for i in range(1, len(diags) + 1):                   # each rung's best windowed mean so far
        for name, phases in mean_regrets(diags[:i], window).items():
            for k, v in phases.items():
                best[(name, k)] = min(v, best.get((name, k), v))
    scores = {}
    for name in names:
        for k in range(len(depths[name])):
            c = cur.get(name, {}).get(str(k))
            if c is None:
                continue
            r = (ref or {}).get(name, {}).get(str(k), 0.0)
            excess = max(c - r, c - best.get((name, str(k)), c))
            scores[(name, k)] = max(0.0, excess - noise)
    total = sum(scores.values())
    w = {a: uniform * b + ((1 - uniform) * scores.get(a, 0.0) / total if total > 0 else (1 - uniform) * b)
         for a, b in base.items()}
    puzzle = {n: sum(v for (m, _), v in w.items() if m == n) for n in names}
    rungs = {n: np.asarray([w[(n, k)] for k in range(len(depths[n]))]) / puzzle[n] for n in names}
    return cap_shares(puzzle, cap), rungs, scores


def make_pool(task, n: int, extra: torch.Tensor | None, own: torch.Tensor | None = None,
              own_share: float = 0.0, keep_q: bool = False) -> dict:
    """``n`` sampled states (plus ``extra``, the teacher's search states), with V_T, the teacher's best child
    action and that child's V_T. Goal states are left out (they have no actions; V = 0 there by construction).

    ``own``, the states the student's own search kept, are labelled the same way and put after the others, in rows
    ``pool["own"]``; ``own_share`` of the pool states a batch draws then come from them (``pool_rows``).

    ``keep_q`` also keeps Q_T of every child, in ``pool["q"]``: (phase, first row, end row, Q_T (rows, A_k))."""
    x = task.sampler.sample(n)
    if extra is not None and extra.numel():
        x = torch.cat([x, extra.to(x.device)])
    pool = _labelled(task, x, keep_q)
    ranges = list(pool["slices"])
    if own is not None and own.numel() and own_share > 0:
        mine = _labelled(task, own.to(x.device), keep_q)
        a = pool["states"].shape[0]
        for key in ("states", "v", "best", "best_v"):
            pool[key] = torch.cat([pool[key], mine[key]])
        if keep_q:
            pool["q"] += [(k, a + lo, a + hi, q) for k, lo, hi, q in mine["q"]]
        ranges += [(k, a + lo, a + hi) for k, lo, hi in mine["slices"]]
        pool["own"], pool["own_share"] = (a, pool["states"].shape[0]), own_share
    pool["row_phase"] = np.zeros(pool["states"].shape[0], dtype=np.int16)      # on the host: no GPU read to find it
    for k, lo, hi in ranges:
        pool["row_phase"][lo:hi] = k
    return pool


def _labelled(task, x: torch.Tensor, keep_q: bool = False) -> dict:
    tp = task.tp
    lab = label(tp, task.teacher, x, children=1 << 20)
    parts = {"states": [], "v": [], "best": [], "best_v": []}
    slices, start, q_all = [], 0, []
    for k, (s, v, q) in lab.items():
        a = q.argmin(1)
        parts["states"].append(s)
        parts["v"].append(v)
        parts["best"].append(tp.ids[k][a])
        parts["best_v"].append(q.gather(1, a[:, None]).squeeze(1) - tp.costs[k][a].float())
        slices.append((k, start, start + s.shape[0]))
        if keep_q:                                 # half precision: 0.06 moves at values below 128
            q_all.append((k, start, start + s.shape[0], q.half()))
        start += s.shape[0]
    pool = {key: torch.cat(val) for key, val in parts.items()}
    pool["slices"] = slices                        # (phase, first row, end row): the pool is grouped by phase
    if keep_q:
        pool["q"] = q_all
    return pool


def student_states(task, tv: TokenValue, step: int, scrambles: int, width: int, seconds: float,
                   cap: int, head: str = "v", rerank: int = 2) -> tuple[torch.Tensor, dict, str]:
    """The states the student's own beam search keeps on this round's scrambles (``--search-pool both``), a record
    and a log line: searches run and solved, and per phase the states and the student's mean V minus the teacher's on
    them. The scrambles are new, so that gap is measured before the network has trained on any of these states.
    ``head`` "v" values every child; "q" lets the Q head pick ``rerank`` x ``width`` children from their parents,
    which V then values and cuts to ``width`` (``rerank`` 1: the Q head alone)."""
    tp = task.tp
    starts = [tp.pair_from_visible(v) for v in task.cases(STUDENT_SEED + step, scrambles)]
    by_q = head == "q"
    states, info = beam_states(tp, tv.value, starts, width, task.max_steps, seconds, cap, True,
                               SEARCH_BUDGET.get(task.name), tv.child_score if by_q else None,
                               rerank if by_q else 1)
    phases, per = {}, []
    if states.numel():
        ph = tp.phase(states)
        with torch.no_grad():
            gap = tv.value(states) - task.teacher(states)
        for k, p in enumerate(tp.wp.phases):
            m = ph == k
            if bool(m.any()):
                phases[str(k)] = {"states": int(m.sum()), "gap": float(gap[m].mean())}
                per.append(f"{p.name} {phases[str(k)]['states']} ({phases[str(k)]['gap']:+.1f})")
    return states, {**info, "phases": phases}, (
        f"{info['solved']}/{info['searched']} solved, {info['seconds']:.0f} s, {states.shape[0]} states; "
        f"per phase, states (V - teacher): {', '.join(per) or 'none'}")


@torch.no_grad()
def frontier_round(task, tv: TokenValue, step: int, seconds: float, cap: float, width: int, per_step: int,
                   head: str = "q", rerank: int = 2, scrambles: int = 48) -> tuple[torch.Tensor, dict, str]:
    """``--search-pool frontier``: one round of the student's own searches of one puzzle (``frontier_states``), on
    fresh scrambles (seed ``STUDENT_SEED`` + step). Returns the states for the replay buffer (kept, unselected
    children and shortlist, on the CPU), a record and a log line. The record has, per phase (of the kept parent),
    the student's V minus the teacher's on each set, measured before the network trains on any of them, and the
    correlation between a kept state's gap and its unselected child's (near 1: the search sits in a region the
    network misjudges as a whole; near 0: independent errors per state)."""
    tp = task.tp
    starts = [tp.pair_from_visible(v) for v in task.cases(STUDENT_SEED + step, scrambles)]
    by_q = head == "q"
    sets, info = frontier_states(tp, tv.value, starts, width, task.max_steps, seconds, cap, per_step, True,
                                 SEARCH_BUDGET.get(task.name), tv.child_score if by_q else None,
                                 rerank if by_q else 1)
    gaps = {}
    for key, x in sets.items():
        gaps[key] = (tv.value(x) - task.teacher(x)) if x.numel() else torch.empty(0, device=tp.device)
    phases, per = {}, []
    if sets["kept"].numel():
        ph = tp.phase(sets["kept"])
        ph_short = tp.phase(sets["short"]) if sets["short"].numel() else None
        for k, p in enumerate(tp.wp.phases):
            m = ph == k
            if not bool(m.any()):
                continue
            row = {"states": int(m.sum())}
            for key in ("kept", "free"):
                g = gaps[key][m]
                row[key] = float(g.mean())
                row[key + "_sd"] = float(g.std()) if g.numel() > 1 else 0.0
            if ph_short is not None and bool((ph_short == k).any()):
                row["short"] = float(gaps["short"][ph_short == k].mean())
            if int(m.sum()) > 2:
                a, b = gaps["kept"][m].double(), gaps["free"][m].double()
                c = torch.corrcoef(torch.stack([a, b]))[0, 1]
                row["corr"] = float(c) if bool(torch.isfinite(c)) else None
            phases[str(k)] = row
            per.append(f"{p.name} kept {row['kept']:+.1f} short {row.get('short', float('nan')):+.1f} "
                       f"free {row['free']:+.1f} (sd {row['free_sd']:.1f}, corr {row.get('corr') or 0:.2f})")
    states = torch.cat([x for x in sets.values() if x.numel()]) if any(x.numel() for x in sets.values()) \
        else torch.empty(0, dtype=torch.uint8)
    return states.cpu(), {**info, "states": int(states.shape[0]), "phases": phases}, (
        f"{info['solved']}/{info['searched']} solved, {info['capped']} capped, {info['seconds']:.0f} s, "
        f"{states.shape[0]} states; V - teacher per phase: {'; '.join(per) or 'none'}")


def buffer_add(buf: torch.Tensor | None, new: torch.Tensor, size: int) -> torch.Tensor:
    """The replay buffer after ``new`` states arrive: the last ``size`` states, oldest dropped first (CPU)."""
    new = new.cpu()
    if buf is None or not buf.numel():
        return new[-size:].clone()
    return torch.cat([buf, new])[-size:].clone()


def buffer_sample(buf: torch.Tensor | None, n: int, dev) -> torch.Tensor | None:
    """``n`` states of the buffer, uniformly without repeats (all of them if it holds fewer), on ``dev``."""
    if buf is None or not buf.numel():
        return None
    idx = torch.randperm(buf.shape[0])[:n]
    return buf[idx].to(dev)


def parse_budget(text: str, names: list[str], default: float) -> dict[str, float]:
    """``--student-budget`` "name:seconds,..." -> seconds per puzzle (others ``default``)."""
    out = {n: default for n in names}
    for part in [x.strip() for x in text.split(",") if x.strip()]:
        n, sec = part.split(":")
        if n not in out:
            raise SystemExit(f"--student-budget: {n!r} is not one of the tasks")
        out[n] = float(sec)
    return out


def to_dev(a: np.ndarray, dev) -> torch.Tensor:
    """Host indices on ``dev`` without making the CPU wait for the GPU: copied from pinned memory, asynchronously. A
    copy from ordinary memory first waits for everything queued on the GPU."""
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))
    return t.pin_memory().to(dev, non_blocking=True) if torch.device(dev).type == "cuda" else t.to(dev)


def pool_rows(pool: dict, n: int, rung_w: np.ndarray | None, dev) -> torch.Tensor:
    """``rows_host`` on ``dev``."""
    return to_dev(rows_host(pool, n, rung_w), dev)


def rows_host(pool: dict, n: int, rung_w: np.ndarray | None) -> np.ndarray:
    """n row indices of a pool, drawn on the host (numpy's generator), so that what each row is (its phase,
    ``pool["row_phase"]``) is known without reading the GPU: uniform over its rows, or (``rung_w``, one weight per
    phase) so many from each phase's rows, shuffled (the first half of a batch are pool states, the second half
    parents of children). With states of the student's own search (``pool["own"]``), ``own_share`` of the n are
    drawn uniformly from those and the rest as above from the others. (Until 2026-12-08 they were drawn on the GPU;
    finding their phases there made the CPU wait for the GPU dozens of times a step.)"""
    own = pool.get("own")
    if own is None:
        return _draw_rows(pool, pool["states"].shape[0], n, rung_w)
    a, b = own
    k = int(round(n * pool["own_share"]))
    idx = np.concatenate([_draw_rows(pool, a, n - k, rung_w), np.random.randint(a, b, k)])
    return idx[np.random.permutation(idx.size)]


def _draw_rows(pool: dict, m: int, n: int, rung_w: np.ndarray | None) -> np.ndarray:
    """``rows_host`` among the first ``m`` rows (walk and teacher states)."""
    if rung_w is None:
        return np.random.randint(0, m, n)
    sl = [(k, a, b) for k, a, b in pool["slices"] if b > a and k < len(rung_w) and rung_w[k] > 0]
    if not sl:
        return np.random.randint(0, m, n)
    p = np.asarray([rung_w[k] for k, _, _ in sl], dtype=float)
    counts = np.random.multinomial(n, p / p.sum())
    idx = np.concatenate([np.random.randint(a, b, int(c)) for (_, a, b), c in zip(sl, counts) if c])
    return idx[np.random.permutation(idx.size)]


def cost_mean(tp, k: int) -> float:
    """Phase k's mean action cost, read from the GPU once per puzzle (the ranking loss's temperature)."""
    means = tp.__dict__.setdefault("_cost_means", {})
    if k not in means:
        means[k] = float(tp.costs[k].float().mean())
    return means[k]


def q_loss(task, tv: TokenValue, pool: dict, rows: np.ndarray, parents: torch.Tensor, encoded: tuple,
           abs_weight: float = 0.5) -> torch.Tensor:
    """The Q head's loss on ``parents`` (the pool rows ``rows``, host indices) against Q_T of every legal child, in the puzzle's
    cost units: Huber on the centred Q (siblings against each other) and, at half weight, on the absolute Q, plus the
    listwise ranking loss. ``encoded`` = (view, vis, h, pooled, r) of the parents. Averaged over the parents used.
    ``abs_weight`` (``--q-abs-weight``) weighs the absolute term: the fast search compares children of different
    parents, so the level matters there as well as the order of siblings."""
    tp = task.tp
    view, vis, h, pooled, r = encoded
    sc = tp.scale
    total, used = 0.0, 0
    dev = parents.device
    for k, a, b, qt_all in pool["q"]:
        here = np.flatnonzero((rows >= a) & (rows < b))
        if here.size == 0:
            continue
        here = here[:max(1, Q_CHILDREN // qt_all.shape[1])]          # the rows are shuffled: a random part
        qt = qt_all[to_dev(rows[here] - a, dev)].float()
        hd = to_dev(here, dev)
        q, _ = tv.q_values(parents[hd], k, grad=True, encoded=(view, vis[hd], h[hd], pooled[hd], r[hd]))
        legal = torch.isfinite(qt)
        count = legal.sum()
        per_row = legal.sum(1, keepdim=True).clamp(min=1)
        qz = torch.where(legal, q, torch.zeros_like(q))
        tz = torch.where(legal, qt, torch.zeros_like(qt))
        dq = torch.where(legal, qz - qz.sum(1, keepdim=True) / per_row, torch.zeros_like(q))
        dt = torch.where(legal, tz - tz.sum(1, keepdim=True) / per_row, torch.zeros_like(q))
        centred = F.smooth_l1_loss(dq / sc, dt / sc, reduction="sum") / count
        absolute = F.smooth_l1_loss(qz / sc, tz / sc, reduction="sum") / count
        far = torch.full_like(q, 1e4)                                # an illegal action: no weight in either softmax
        rank = rank_loss(torch.where(legal, q, far), torch.where(legal, qt, far),
                         Q_RANK_TAU * cost_mean(tp, k))
        total = total + here.size * (centred + abs_weight * absolute + Q_RANK_WEIGHT * rank)
        used += here.size
    return total / max(1, used)


def v_loss(task, tv: TokenValue, pool: dict, n: int, rung_w: np.ndarray | None = None, q_weight: float = 0.0,
           parts: dict | None = None, q_abs: float = 0.5) -> torch.Tensor:
    """V's Huber loss on n states of one puzzle: half pool states, half a child of a pool state (module docstring);
    with ``rung_w`` the pool states are drawn per phase by those weights (``--steer regret``). With ``q_weight`` the
    Q head's loss on the pool-state half is added (``q_loss``); ``parts`` then receives the two losses apart."""
    # Which rows, which of their children are random, and each parent's phase are decided on the host, so nothing
    # here makes the CPU wait for the GPU (2026-12-08: 166 waits a step before, the GPU about 60% busy).
    tp = task.tp
    dev = pool["states"].device
    idx_h = rows_host(pool, n, rung_w)
    idx = to_dev(idx_h, dev)
    half = n // 2
    x1, y1 = pool["states"][idx[:half]], pool["v"][idx[:half]]
    ci_h, ci = idx_h[half:], idx[half:]
    parents = pool["states"][ci]
    best_h = np.random.random_sample(ci_h.size) < CHILD_BEST_SHARE
    acts = pool["best"][ci].clone()
    ph_h = pool["row_phase"][ci_h]
    rnd_h = np.flatnonzero(~best_h)
    for k in np.unique(ph_h[rnd_h]).tolist():
        rows = to_dev(rnd_h[ph_h[rnd_h] == k], dev)
        legal = tp.legal_all_phase(parents[rows], k)
        if legal is None:
            a = torch.randint(0, tp.ids[k].shape[0], (rows.numel(),), device=dev)
        else:
            a = torch.multinomial(legal.float(), 1).reshape(-1)
        acts[rows] = tp.ids[k][a]
    kids = tp.tq.step(parents, acts)
    y2 = pool["best_v"][ci].clone()                 # the teacher's best child: its value is in the pool
    if rnd_h.size:
        rnd = to_dev(rnd_h, dev)
        with torch.no_grad():
            y2.index_copy_(0, rnd, task.teacher(kids[rnd]).to(y2.dtype))
    x, y = torch.cat([x1, kids]), torch.cat([y1, y2])
    view, vis = tv.inputs(x)
    with tv._autocast():
        h, pooled, r = tv.net.encode(view, vis)
    y = torch.where(tp.tq.is_goal(x), torch.zeros_like(y), y)
    u = tp.scale
    loss = F.smooth_l1_loss(r.float() / u, (y - tv.potential(x)) / u)
    if q_weight <= 0:
        return loss
    m = x1.shape[0]                                # the pool states come first in x: their encodings serve Q too
    q = q_loss(task, tv, pool, idx_h[:half], x1, (view, vis[:m], h[:m], pooled[:m], r[:m]), q_abs)
    if parts is not None:
        parts["v"], parts["q"] = loss.detach(), q.detach()
    return loss + q_weight * q


def init_from(net: TokenNet, path, dev) -> tuple[set[str], list[str]]:
    """Load a saved network's weights into ``net`` where the names match: (``net``'s tensors it did not have, its
    tensors ``net`` does not use). When the Q head changes form (the MLP advantage head <-> the action decoder),
    the shared output layer ``a_out`` starts at zero again, so A(s,a) = 0 at first rather than a layer trained on
    other features reading new ones."""
    saved = torch.load(path, map_location=dev, weights_only=False)
    state = saved["net"]
    if saved.get("config", {}).get("dec_layers", 0) != net.cfg.dec_layers:
        state = {k: v for k, v in state.items() if not k.startswith("a_out.")}
    missing, unexpected = net.load_state_dict(state, strict=False)
    return set(missing), list(unexpected)


def param_groups(net: TokenNet, new_names: set[str], mult: float) -> list[dict]:
    """The optimizer's groups: tensors in ``new_names`` learn at ``mult`` times the learning rate (``lr_mult``,
    applied with the schedule), the rest at 1x."""
    named = list(net.named_parameters())
    if not new_names or mult == 1.0:
        return [{"params": [p for _, p in named], "lr_mult": 1.0}]
    return [{"params": [p for n, p in named if n not in new_names], "lr_mult": 1.0},
            {"params": [p for n, p in named if n in new_names], "lr_mult": mult}]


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
    ap.add_argument("--dec-layers", type=int, default=STUDENT_CONFIG["dec_layers"],
                    help="the action decoder's cross-attention blocks for the Q head (0: the MLP advantage head; "
                         "docs/universal_network.md, group 3)")
    ap.add_argument("--d-dec", type=int, default=96, help="width of the action decoder's tokens")
    ap.add_argument("--dec-heads", type=int, default=4)
    ap.add_argument("--new-lr-mult", type=float, default=1.0,
                    help="--init: learning rate of the tensors the --init network did not have (a new decoder), as a "
                         "multiple of --lr")
    ap.add_argument("--init-buffer", default=None,
                    help="--search-pool frontier, new tag: start with this resume file's replay buffers and the "
                         "teacher's search states (training and held out), so the diagnostics stay comparable")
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
    ap.add_argument("--search-pool", choices=("teacher", "both", "frontier"), default="teacher",
                    help="teacher: the teacher's search states, collected once at the start; both: those shared "
                         "equally among the scrambles, plus every round the states of the student's own search on "
                         "fresh scrambles, labelled by the teacher; frontier: as both, but the student's searches "
                         "record what they keep, shortlist and choose from, into a replay buffer kept over rounds "
                         "(module docstring)")
    ap.add_argument("--student-start", type=float, default=0.0,
                    help="--search-pool frontier: training minutes before the student's own searches start (a "
                         "network trained from scratch searches nothing useful at first)")
    ap.add_argument("--student-puzzles", default="",
                    help="--search-pool frontier: comma list of the puzzles the student searches (empty: all)")
    ap.add_argument("--student-budget", default="",
                    help="--search-pool frontier: seconds per round per puzzle, 'name:seconds,...' (others: "
                         "--student-seconds)")
    ap.add_argument("--student-search-seconds", type=float, default=8.0,
                    help="--search-pool frontier: most seconds of one search (a lost search stops there)")
    ap.add_argument("--student-per-step", type=int, default=64,
                    help="--search-pool frontier: kept states (and as many unselected children and shortlisted "
                         "states) recorded per search step")
    ap.add_argument("--own-buffer", type=int, default=500_000,
                    help="--search-pool frontier: states kept per puzzle in the replay buffer (oldest dropped)")
    ap.add_argument("--own-pool", type=int, default=100_000,
                    help="--search-pool frontier: buffer states labelled into each round's pool")
    ap.add_argument("--own-min", type=int, default=50_000,
                    help="--search-pool frontier: buffer states needed before they are trained on")
    ap.add_argument("--student-share", type=float, default=0.2,
                    help="--search-pool both: share of the pool states drawn from the student's search")
    ap.add_argument("--student-width", type=int, default=64, help="--search-pool both: beam of the student's search")
    ap.add_argument("--student-seconds", type=float, default=15.0,
                    help="--search-pool both: most seconds per puzzle per round for the student's searches")
    ap.add_argument("--student-scrambles", type=int, default=2,
                    help="--search-pool both: most scrambles per puzzle per round")
    ap.add_argument("--student-cap", type=int, default=20_000,
                    help="--search-pool both: most states per puzzle per round from the student's search")
    ap.add_argument("--student-search", choices=("v", "q"), default="v",
                    help="--search-pool both: v values every child; q lets the Q head pick the children (needs "
                         "--q-weight above 0)")
    ap.add_argument("--student-rerank", type=int, default=2,
                    help="--student-search q: the Q head keeps this many times the width, which V then cuts to it")
    ap.add_argument("--keep-teacher-states", action="store_true",
                    help="--search-pool both: a resumed run keeps the teacher's states it has, so only the student's "
                         "search states are new")
    ap.add_argument("--q-weight", type=float, default=0.0,
                    help="also train the Q head, with this weight on its loss (0: V only)")
    ap.add_argument("--q-abs-weight", type=float, default=0.5,
                    help="weight of the Q head's absolute term (the order of siblings has weight 1)")
    ap.add_argument("--screen-search", choices=("v", "q"), default="v",
                    help="screens: v values every child; q is the fast search (the Q head shortlists "
                         "--screen-rerank x width children, V cuts them); needs --q-weight above 0")
    ap.add_argument("--screen-rerank", type=int, default=2)
    ap.add_argument("--pause-at", type=float, default=0.0,
                    help="save and exit once this many minutes are trained (0: no); the schedule keeps --minutes")
    ap.add_argument("--eval-states", type=int, default=300, help="held-out states per phase in the diagnostics")
    ap.add_argument("--mix", choices=("draw", "quota"), default="draw",
                    help="draw: each micro-batch's puzzle drawn by weight (a puzzle of few tokens fills a whole step "
                         "in one draw, so the shares in states are not the weights); quota: every step holds each "
                         "puzzle's share of --v-batch states")
    ap.add_argument("--min-micro", type=int, default=128,
                    help="--mix quota: a puzzle whose quota is smaller joins a step with this many states, with "
                         "probability quota / min-micro (its share is kept, without many tiny micro-batches)")
    ap.add_argument("--steer", choices=("screen", "regret", "bits"), default="screen",
                    help="screen: puzzle weights from the periodic screens (search); regret: puzzle and rung weights "
                         "from every diagnostic's held-out regret above --ref-progress (no search; steer_weights); "
                         "bits: fixed puzzle and rung shares in proportion to log2 of each rung's size (rung_bits)")
    ap.add_argument("--ref-progress", default=None,
                    help="--steer regret: a run's progress.json; the mean of its last --steer-window diagnostics is "
                         "each rung's reference regret (none: 0)")
    ap.add_argument("--uniform-share", type=float, default=0.3,
                    help="--steer regret: share of training spread as pilot 1 did (puzzles equal, rungs by depth)")
    ap.add_argument("--regret-noise", type=float, default=0.1,
                    help="--steer regret: excess regret up to this counts as none (diagnostic noise)")
    ap.add_argument("--steer-window", type=int, default=3, help="--steer regret: diagnostics averaged per rung")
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
    if not 0.0 <= args.student_share < 1.0:
        ap.error("--student-share is a share of the pool states, at least 0 and below 1")
    both = args.search_pool in ("both", "frontier")
    frontier = args.search_pool == "frontier"
    if both and args.student_search == "q" and args.q_weight <= 0:
        ap.error("--student-search q searches with the Q head: train it with --q-weight above 0")
    if args.screen_search == "q" and args.q_weight <= 0:
        ap.error("--screen-search q searches with the Q head: train it with --q-weight above 0")
    if args.init_buffer and not frontier:
        ap.error("--init-buffer starts the replay buffers of --search-pool frontier")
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

    net_cfg = TokenNetConfig(**{**STUDENT_CONFIG, "d": args.d, "layers": args.layers, "heads": args.heads,
                                "dec_layers": args.dec_layers, "d_dec": args.d_dec, "dec_heads": args.dec_heads})
    net = TokenNet(net_cfg).to(dev)
    new_names: set[str] = set()
    if args.init:
        new_names, unexpected = init_from(net, args.init, dev)
        log(f"started from {args.init}: {len(new_names)} new tensors, {len(unexpected)} unused"
            + (f"; the new ones learn at {args.new_lr_mult:g}x the learning rate" if new_names and
               args.new_lr_mult != 1.0 else ""))
    tvs = {name: TokenValue(net, t.tp, t.baseline) for name, t in tasks.items()}
    if args.compile:
        net.encode = torch.compile(net.encode, dynamic=True)
    opt = torch.optim.AdamW(param_groups(net, new_names, args.new_lr_mult), lr=args.lr, weight_decay=0.01,
                            fused=dev == "cuda")
    n_params = sum(p.numel() for p in net.parameters())
    log(f"student: {n_params / 1e6:.2f} M parameters, {asdict(net_cfg)}; effective batch {args.v_batch}")

    # -- resume -----------------------------------------------------------------------------------------------------
    step, elapsed0, weights, seen = 0, 0.0, {n: 1.0 for n in names}, {n: 0 for n in names}
    search: dict[str, torch.Tensor] = {}
    held: dict[str, torch.Tensor] = {}
    own_buf: dict[str, torch.Tensor] = {}     # --search-pool frontier: the replay buffers (CPU)
    search_even = False                 # were the teacher's training states shared equally among the scrambles?
    done = False
    resumed = resume_path.exists()
    if resumed:
        r = torch.load(resume_path, map_location=dev, weights_only=False)
        if r["config"] != asdict(net_cfg) or r["tasks"] != names:
            raise SystemExit(f"{resume_path} is for another network or task list; use --fresh or another --tag")
        net.load_state_dict(r["net"])
        opt.load_state_dict(r["opt"])
        step, elapsed0, weights, seen, done = r["step"], r["elapsed"], r["weights"], r["seen"], r.get("done", False)
        search = {k: v.to(dev) for k, v in r["search"].items()}
        held = {k: v.to(dev) for k, v in r["held"].items()}
        search_even = r.get("search_even", False)
        own_buf = {k: v.cpu() for k, v in r.get("own_buffer", {}).items()}
        torch.set_rng_state(r["rng_torch"].cpu())
        np.random.set_state(r["rng_numpy"])
        log(f"resuming {tag}: step {step}, {elapsed0 / 60:.1f} of {args.minutes} min trained"
            + (", training finished" if done else ""))
    elif args.init_buffer:
        b = torch.load(args.init_buffer, map_location="cpu", weights_only=False)
        if b["tasks"] != names:
            raise SystemExit(f"{args.init_buffer} is for another task list")
        own_buf = {k: v.cpu() for k, v in b.get("own_buffer", {}).items()}
        search = {k: v.to(dev) for k, v in b["search"].items()}
        held = {k: v.to(dev) for k, v in b["held"].items()}
        search_even = b.get("search_even", False)
        del b
        log(f"replay buffers and the teacher's search states from {args.init_buffer}: "
            + ", ".join(f"{k} {v.shape[0]:,}" for k, v in own_buf.items()))
    done = done or args.eval_only
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"screens": [], "diagnostics": []}
    steering = [s for s in progress["screens"]
                if s.get("reweight", not s["label"].startswith("gate")) and set(names) <= set(s["tasks"])]
    rung_weights: dict[str, np.ndarray] = {}
    depths: dict = {}
    ref_regrets = None
    if args.steer == "regret":
        depths = {n: list(tasks[n].sampler.cfg.depths) for n in names}
        if args.ref_progress:
            ref_regrets = mean_regrets(json.loads(Path(args.ref_progress).read_text())["diagnostics"],
                                       args.steer_window)
            log(f"reference regrets from {args.ref_progress}: " + "; ".join(
                f"{n} " + " ".join(f"{k}:{v:.2f}" for k, v in sorted(ref_regrets.get(n, {}).items())) for n in names))
        steering = []

    def steer(when: str) -> None:
        """--steer regret: puzzle and rung weights from the diagnostics so far (steer_weights)."""
        nonlocal weights, rung_weights
        weights, rung_weights, scores = steer_weights(progress["diagnostics"], ref_regrets, names, depths,
                                                      args.uniform_share, args.regret_noise, args.steer_window,
                                                      args.weight_cap)
        total = sum(weights.values())
        log(f"  steering {when}: " + "; ".join(
            f"{n} {100 * weights[n] / total:.0f}% (" + " ".join(f"{100 * x:.0f}" for x in rung_weights[n]) + ")"
            for n in names))
        top = sorted(scores.items(), key=lambda kv: -kv[1])[:6]
        log("  excess regret scores: " + ", ".join(f"{n}[{k}] {v:.2f}" for (n, k), v in top if v > 0))

    if args.steer == "regret":
        steer("from the diagnostics so far" if progress["diagnostics"] else "at the start (no diagnostics yet)")
    if args.steer == "bits":            # fixed shares: every rung of every puzzle in proportion to log2 of its size
        from core.autotrain import rung_bits
        steering = []
        arms = {}
        for n in names:
            wp_ = tasks[n].tp.wp
            b = [rung_bits(wp_.ladder, r) for r in wp_.ladder.rungs]
            if len(b) != len(wp_.phases) or any(x is None for x in b):
                raise SystemExit(f"--steer bits: no size for every rung of {n}: {b}")
            arms[n] = np.maximum(np.asarray(b, dtype=float), 0.0)
        total_bits = sum(float(a.sum()) for a in arms.values())
        weights = {n: float(arms[n].sum() / total_bits) for n in names}
        rung_weights = {n: arms[n] / arms[n].sum() for n in names}
        log("fixed shares by log2 rung size (--steer bits): " + "; ".join(
            f"{n} {100 * weights[n]:.1f}% (" + ", ".join(f"{tasks[n].tp.wp.phases[k].name} {b:.1f} bits"
                                                      for k, b in enumerate(arms[n])) + ")" for n in names))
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

    student_names = [x.strip() for x in args.student_puzzles.split(",") if x.strip()] or list(names)
    for n in student_names:
        if n not in names:
            raise SystemExit(f"--student-puzzles: {n!r} is not one of the tasks")
    budgets = parse_budget(args.student_budget, names, args.student_seconds)
    if frontier:
        log("frontier searches: " + ", ".join(f"{n} {budgets[n]:g} s" for n in student_names)
            + f" per round from {args.student_start:g} training min, at most {args.student_search_seconds:g} s a search, "
              f"width {args.student_width}, {'Q head shortlists' if args.student_search == 'q' else 'V on every child'}"
            + f"; buffer {args.own_buffer:,} states, {args.own_pool:,} a round from {args.own_min:,}, "
              f"share {args.student_share}"
            + (" (resumed: " + ", ".join(f"{k} {v.shape[0]:,}" for k, v in own_buf.items()) + ")" if own_buf else ""))

    t0 = time.time()
    recollect = both and not search_even and not args.keep_teacher_states
    even_now = recollect or (both and not search)      # collected evenly in this start (or not touched)
    for name, task in tasks.items():                   # the teachers' own search states: training and held out
        collect = name not in search or recollect
        if not collect and name in held:
            continue
        tp = task.tp
        budget = SEARCH_BUDGET.get(name)
        if collect:
            search[name] = search_states(
                tp, task.teacher, [tp.pair_from_visible(v) for v in task.cases(11, args.search_scrambles)],
                args.search_keep, args.search_cap, 4096, task.max_steps, task.time_limit, True, budget, even=both)
        if name not in held:                           # kept as first collected, so diagnostics stay comparable
            held[name] = search_states(tp, task.teacher, [tp.pair_from_visible(v) for v in task.cases(7, 2)],
                                       args.search_keep, 4 * args.eval_states * tp.K, 4096, task.max_steps,
                                       task.time_limit, True, budget)
        log(f"  {name}: {search[name].shape[0]} search states for training, {held[name].shape[0]} held out")
    search_even = search_even or even_now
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
                    "search_even": search_even, "own_buffer": own_buf,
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
            fast = args.screen_search == "q"
            student = run_searches(f"{name} student", task.tp, tvs[name].value,
                                   tvs[name].child_score if fast else None, args.screen_rerank if fast else 1,
                                   cases, task.check, args.width, task.max_steps, limit, True, budget,
                                   pause=check_pause, metric=task.metric)
            t_ok = [r for r in trows[:n] if r["solved"]]
            t_len = float(np.mean([r["length"] for r in t_ok])) if t_ok else None
            unsolved, excess = screen_progress(student["rows"], trows[:n])
            row["tasks"][name] = {"solved": student["solved"], "n": student["n"], "mean_length": student["mean_length"],
                                  "teacher_length": t_len, "seconds_per_state": student["seconds_per_state"],
                                  "unsolved": unsolved, "excess": excess,
                                  "rows": [{"solved": r["solved"], "length": r.get("length"),
                                            "seconds": round(r["seconds"], 1)} for r in student["rows"]]}
            if reweight and args.steer == "screen":
                weights[name] = row_weight(row["tasks"][name], args.floor, args.weight_cap)
        row["weights"] = dict(weights)
        progress["screens"].append(row)
        write_progress()
        log(f"  screen {label_}: " + "; ".join(f"{k} {v['solved']}/{v['n']} {v['mean_length']} (teacher {v['teacher_length']})"
                                              for k, v in row["tasks"].items()))
        if reweight and args.steer == "screen":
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
    pool_logged = False
    seen_logged = dict(seen)
    pool_t = diag_t = -1e9
    screen_t = checked_t = time.time()
    sums: dict[str, list] = {n: [] for n in names}
    q_sums: dict[str, list] = {n: [] for n in names}

    def train_micro(name: str, n: int, share: float) -> None:
        """One micro-batch of ``name``: n states, its loss weighted by ``share`` of the step."""
        parts: dict = {}
        loss = v_loss(tasks[name], tvs[name], pools[name], n, rung_weights.get(name), args.q_weight, parts,
                      args.q_abs_weight)
        (loss * share).backward()
        sums[name].append(parts.get("v", loss.detach()))      # read when logged: no GPU stall per micro-batch
        if "q" in parts:
            q_sums[name].append(parts["q"])
        seen[name] += n

    try:
        while not done and time.time() - t_start < 60 * args.minutes:
            if time.time() - pool_t > 60 * args.round_minutes:
                if step:
                    save()
                pools = {}
                if dev == "cuda":
                    torch.cuda.empty_cache()
                mine: dict[str, torch.Tensor] = {}
                trained_min = (time.time() - t_start) / 60
                if frontier and (step or args.init) and trained_min >= args.student_start:
                    t0 = time.time()
                    row = {"step": step, "minutes": round(trained_min, 1), "head": args.student_search,
                           "width": args.student_width, "tasks": {}}
                    for name in student_names:
                        check_pause()
                        got, row["tasks"][name], line = frontier_round(
                            tasks[name], tvs[name], step, budgets[name], args.student_search_seconds, args.student_width,
                            args.student_per_step, args.student_search, args.student_rerank)
                        own_buf[name] = buffer_add(own_buf.get(name), got, args.own_buffer)
                        row["tasks"][name]["buffer"] = int(own_buf[name].shape[0])
                        log(f"  frontier {name}: {line}; buffer {own_buf[name].shape[0]:,}")
                    progress.setdefault("student_search", []).append(row)
                    write_progress()
                    log(f"  frontier searches took {time.time() - t0:.0f} s (counted as training time)")
                if frontier:
                    for name in student_names:
                        if name in own_buf and own_buf[name].shape[0] >= args.own_min:
                            mine[name] = buffer_sample(own_buf[name], args.own_pool, dev)
                elif both and (step or args.init):       # not from an untrained network
                    t0 = time.time()
                    row = {"step": step, "minutes": round((time.time() - t_start) / 60, 1), "head": args.student_search,
                           "width": args.student_width, "tasks": {}}
                    for name, task in tasks.items():
                        check_pause()
                        mine[name], row["tasks"][name], line = student_states(
                            task, tvs[name], step, args.student_scrambles, args.student_width, args.student_seconds,
                            args.student_cap, args.student_search, args.student_rerank)
                        log(f"  student search {name}: {line}")
                    progress.setdefault("student_search", []).append(row)
                    write_progress()
                    log(f"  student searches ({'the Q head picks' if args.student_search == 'q' else 'V on every child'}, "
                        f"width {args.student_width}) took {time.time() - t0:.0f} s (counted as training time)")
                t0 = time.time()
                for name, task in tasks.items():
                    pools[name] = make_pool(task, args.pool, search[name], mine.get(name), args.student_share,
                                            args.q_weight > 0)
                pool_t = time.time()
                log(f"  pools: " + ", ".join(f"{k} {v['states'].shape[0]}" for k, v in pools.items())
                    + f" labelled in {pool_t - t0:.0f} s")
                if args.steer == "regret" and not pool_logged:
                    pool_logged = True
                    log("  pool states per phase (walks and the teacher's search states): " + "; ".join(
                        f"{k} " + " ".join(f"{p}:{b - a}" for p, a, b in v["slices"]) for k, v in pools.items()))
            # Diagnostics and screens are evaluation, not training: their time is taken off the training clock (the
            # clock that ends the run and drives the learning-rate schedule), so --minutes is training time as in the
            # Maltese specialist, and network sizes whose searches differ in speed get equal training time.
            if time.time() - diag_t > 60 * args.diag_minutes:
                t_eval = time.time()
                row = {"step": step, "minutes": round((time.time() - t_start) / 60, 1), "tasks": {}}
                for name, task in tasks.items():
                    with_q = args.q_weight > 0
                    d = diagnostics(task.tp, tvs[name], eval_pools[name], args.eval_states, children=True, q_head=with_q)
                    row["tasks"][name] = {str(k): v["v_children"] for k, v in d.items()}
                    if with_q:
                        row.setdefault("q_head", {})[name] = {str(k): v["q_head"] for k, v in d.items()}
                    log(f"  diag {name}: " + "; ".join(
                        f"{task.tp.wp.phases[k].name} regret {v['v_children']['regret']:.2f}"
                        + (f" (Q head {v['q_head']['regret']:.2f})" if with_q else "") for k, v in d.items()))
                progress["diagnostics"].append(row)
                write_progress()
                if args.steer == "regret":
                    steer(f"after the diagnostic at step {step}")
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
            if args.mix == "quota":            # every puzzle's share of the step's states, in its own micro-batches
                plan = []
                for i, name in enumerate(names):
                    q = w[i] / w.sum() * args.v_batch
                    if q >= args.min_micro:
                        plan.append((name, int(round(q))))
                    elif q > 0 and np.random.rand() < q / args.min_micro:
                        plan.append((name, args.min_micro))
                plan = plan or [(names[int(np.argmax(w))], args.v_batch)]
                total = sum(m for _, m in plan)
                for name, m in plan:
                    task = tasks[name]
                    cap = int(max(64, args.micro_tokens // max(1, task.tp.pview.D)))
                    while m > 0:
                        n = min(m, cap)
                        train_micro(name, n, n / total)
                        m -= n
            else:
                left = args.v_batch
                while left > 0:
                    name = names[int(np.random.choice(len(names), p=w / w.sum()))]
                    task = tasks[name]
                    n = int(min(left, max(64, args.micro_tokens // max(1, task.tp.pview.D))))
                    train_micro(name, n, n / args.v_batch)
                    left -= n
            frac = (time.time() - t_start) / (60 * args.minutes)
            lr = args.lr * min(1.0, (step + 1) / args.warmup) * (
                args.lr_drop ** stopping["drops"] if args.stop == "plateau" else cosine_factor(frac, args.lr_min))
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_mult", 1.0)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 500 == 0:
                log(f"  step {step:6d}  {(time.time() - t_start) / 60:6.1f} min  lr {lr:.2e}  "
                    + "  ".join(f"{k} {float(torch.stack(v).mean()):.4f}" for k, v in sums.items() if v))
                sums = {n: [] for n in names}
                if args.q_weight > 0:
                    log("               Q head loss  "
                        + "  ".join(f"{k} {float(torch.stack(v).mean()):.4f}" for k, v in q_sums.items() if v))
                    q_sums.update({n: [] for n in names})
                if step % 2000 == 0 and (args.mix != "draw" or args.steer != "screen"):
                    got = {n: seen[n] - seen_logged.get(n, 0) for n in names}
                    seen_logged.update(seen)
                    tot = max(1, sum(got.values()))
                    log("  states trained per puzzle, last 2,000 steps: "
                        + ", ".join(f"{n} {100 * got[n] / tot:.1f}%" for n in names))
            if args.pause_at > 0 and time.time() - t_start >= 60 * args.pause_at:
                log(f"  --pause-at {args.pause_at:g} min reached")
                raise Paused()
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
