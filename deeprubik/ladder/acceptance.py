"""The acceptance test: does the solver solve deep scrambles, every one of them, in time?

The protocol (every number is a field of ``AcceptanceConfig``):

1. 100 states, each a random scramble whose depth is uniform in 2000..5000 moves (seed 42). Scrambles this deep are
   effectively uniform random states, so every part of the state space the ladder has to cover is represented.
2. One untimed warm-up solve, so one-time GPU set-up is not charged to the first state.
3. Pass 1: each state gets 60 s x ``time_scale(puzzle)`` with the standard search schedule, and every solution
   is replayed on the reference simulator. Once more than 10 states have failed the verdict is decided and the
   pass stops.
4. All 100 solved: PASS. At least 90 solved: pass 2 gives each unsolved state 300 s x ``time_scale(puzzle)``
   with the extended schedule (a greedier search, then wider beams: the same search given more time would
   fail the same way). All of them solved then: PASS_SLOW, otherwise FAIL. Fewer than 90 solved: FAIL.

**The time limits scale with the puzzle** (``time_scale``). 60 s was set on the Tangram Cube Extreme, which has
120 coordinates and 10^28.7 states. Any other puzzle gets 60 s times the following, never less than 60 s:
- its number of coordinates over 120: the work per state, since a search values every sticker or token of
  every state;
- the digits of its state count over 28.7: roughly the length of a solution.

So the Tangram keeps 60 s and the Maltese Gear Cube (144 coordinates, 10^70.0 states) gets 176 s. A limit given
explicitly is used as it is.
5. A state outside a table rung is a coverage gap that no search can fix, so pass 2 skips it; a solution
   that does not replay is a bug. Either one makes the verdict FAIL.

What it can show: if a fraction p of random states falls in a part of the state space the solver never
solves, 100 states all miss it with probability (1 - p)^100, under 5% once p >= 3%. Rarer gaps need an exact
check on the group: ``deeprubik.ladder.certify`` (``python -m deeprubik certify``) proves or refutes coverage exactly
(docs/certificate.md).

The report is a JSON file rewritten after every state, so an interrupted run resumes where it stopped (as
long as the puzzle, the ladder and the settings are unchanged).
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from deeprubik.algebra.groupoid import group_order, proposals_per_move
from deeprubik.algebra.perm_model import build_point_model
from deeprubik.base.checkpoint import retire
from deeprubik.base.levers import lever
from deeprubik.base.search import RungFailure, SearchSchedule
from deeprubik.ladder.ladder import Ladder
from deeprubik.sim.gather import GatherPuzzle
from deeprubik.sim.partial import IllegalMove, PartialPuzzle
from deeprubik.utils.fingerprint import puzzle_fingerprint
from deeprubik.utils.paths import DATA

FORMAT = "acceptance/1"

BASE_TIME_LIMIT = 60.0              # pass 1, seconds per state on the reference puzzle
BASE_EXTENDED_TIME_LIMIT = 300.0    # pass 2
REFERENCE_COORDINATES = 120         # the Tangram Cube Extreme, on which 60 s was set ...
REFERENCE_DIGITS = 28.68            # ... and log10 of its 4.75 x 10^28 states
STATE_SPACE_CACHE = DATA / "cache" / "state_space.json"


def log10_states(puzzle) -> float | None:
    """log10 of the number of states the moves reach, with every piece told apart.

    This is the order of the group the moves generate on the labelled points of deeprubik/algebra/perm_model.py, computed
    exactly by Schreier-Sims (``deeprubik.algebra.groupoid.group_order``). It takes 0.6 s on the Tangram Cube Extreme
    (10^28.7) and 28 s on the Maltese Gear Cube (10^70.0), so results are cached by the puzzle's fingerprint in
    ``STATE_SPACE_CACHE``. Returns None for a puzzle whose moves can be blocked (deeprubik/sim/partial.py), which has no
    such group."""
    if isinstance(puzzle, PartialPuzzle):
        return None
    key = puzzle_fingerprint(puzzle)
    try:
        cache = json.loads(STATE_SPACE_CACHE.read_text()) if STATE_SPACE_CACHE.exists() else {}
    except (OSError, ValueError):
        cache = {}
    if key not in cache:
        model = build_point_model(puzzle)
        cache[key] = math.log10(group_order(list(model.gens), model.n))
        try:
            STATE_SPACE_CACHE.parent.mkdir(parents=True, exist_ok=True)
            STATE_SPACE_CACHE.write_text(json.dumps(cache, indent=1))
        except OSError:
            pass
    return float(cache[key])


def time_scale(puzzle) -> float:
    """How much longer than on the reference puzzle a solve of this puzzle may take (module docstring): its
    coordinates over 120 times the digits of its state count over 28.68, at least 1. A puzzle without a state
    count (a bandaged one) is scaled by its coordinates alone."""
    scale = len(np.asarray(puzzle.goal).reshape(-1)) / REFERENCE_COORDINATES
    digits = log10_states(puzzle)
    if digits is not None:
        scale *= digits / REFERENCE_DIGITS
    return max(1.0, scale)


def solve_time_limit(puzzle, base: float = BASE_TIME_LIMIT) -> float:
    """``base`` seconds per state, scaled by ``time_scale``: the limit of the test searches during training."""
    return round(base * time_scale(puzzle), 1)


def resolve_time_limits(cfg: "AcceptanceConfig", puzzle) -> "AcceptanceConfig":
    """``cfg`` with each unset time limit replaced by its base value scaled by ``time_scale``."""
    if cfg.time_limit is not None and cfg.extended_time_limit is not None:
        return cfg
    return replace(cfg, time_limit=cfg.time_limit if cfg.time_limit is not None else solve_time_limit(puzzle),
                   extended_time_limit=(cfg.extended_time_limit if cfg.extended_time_limit is not None
                                        else solve_time_limit(puzzle, BASE_EXTENDED_TIME_LIMIT)))


@dataclass
class AcceptanceConfig:
    """The protocol's numbers. Two reports compare only if these are the same."""
    n_states: int = lever(100, "n", "deep scrambles to solve")
    min_depth: int = lever(2000, "dmin", "shortest scramble, in moves")
    max_depth: int = lever(5000, "dmax", "longest scramble, in moves")
    seed: int = lever(42, "seed", "seed of the scrambles")
    time_limit: float | None = lever(None, "sec", "pass 1: seconds per state; by default 60 s scaled by the puzzle's size")
    pass_fraction: float = lever(0.90, "pass", "share solved in pass 1 that earns a second pass")
    extended_time_limit: float | None = lever(None, "sec2", "pass 2: seconds per state still unsolved; by default 300 s scaled")
    beam: int = lever(4096, "B", "first beam width of a search; it is widened 8 times when it finds nothing")
    weight: float = lever(0.3, "W", "weight on the cost so far in the searches")
    max_width: int = lever(32768, "max", "pass 1: widest beam")
    extended_max_width: int = lever(131072, "max2", "pass 2: widest beam")
    greedy_weight: float = lever(0.1, "gw", "pass 2: weight of its first, greedier search")
    fail_fast: bool = lever(True, "ff", "end pass 1 once too many states have failed for a pass")
    warmup: bool = lever(True, "warm", "one solve that is not timed first, so one-time GPU set-up is not charged to a state")

    @property
    def allowed_failures(self) -> int:
        """Pass-1 failures that still earn a second pass (10 of 100 by default)."""
        return self.n_states - math.ceil(self.pass_fraction * self.n_states - 1e-9)

    def schedules(self) -> tuple[SearchSchedule, SearchSchedule]:
        return (SearchSchedule.standard(self.beam, self.weight, self.max_width),
                SearchSchedule.extended(self.max_width, self.weight, self.extended_max_width, self.greedy_weight))


def deep_scrambles(cfg: AcceptanceConfig, puzzle) -> list[tuple[int, list[int]]]:
    """(depth, moves) of every test state.

    ``puzzle`` is a puzzle or its number of moves. For an ordinary puzzle (every move always legal) the
    depths and the moves come from one generator. For a puzzle whose moves can
    be blocked (``deeprubik/sim/partial.py``) each state is a walk of proposals of which the blocked ones are skipped
    (``PartialPuzzle.legal_walk``): a symmetric walk, so deep scrambles are close to uniform over the
    reachable states. It makes as many proposals as, once mixed, make ``depth`` moves on average (``depth``
    times ``groupoid.proposals_per_move``), so it is as long as an ordinary scramble. Stopping after
    ``depth`` moves made instead would favour the shapes with many legal moves. State k's walk has its own
    generator, seeded by (seed, k)."""
    rng = np.random.default_rng(cfg.seed)
    out = []
    if isinstance(puzzle, PartialPuzzle):

        scale = proposals_per_move(puzzle)
        for k in range(cfg.n_states):
            depth = int(rng.integers(cfg.min_depth, cfg.max_depth + 1))
            out.append((depth, puzzle.legal_walk(np.random.default_rng((cfg.seed, k)), round(depth * scale))))
        return out
    num_moves = puzzle if isinstance(puzzle, (int, np.integer)) else puzzle.num_moves
    for _ in range(cfg.n_states):
        depth = int(rng.integers(cfg.min_depth, cfg.max_depth + 1))
        out.append((depth, rng.integers(0, num_moves, size=depth).tolist()))
    return out


def _free_gpu() -> None:
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def attempt(ladder: Ladder, puzzle: GatherPuzzle, state: np.ndarray, time_limit: float, schedule: SearchSchedule,
            lengths: Callable[[Sequence[int]], dict]) -> dict:
    """One timed solve of a visible state, replayed on the simulator. Returns a JSON-ready record."""
    t0 = time.time()
    rec: dict = {"solved": False, "reason": None, "rung": None}
    try:
        word, per_rung = ladder.solve(state, time_limit=time_limit, schedule=schedule)
    except RungFailure as err:
        rec.update(reason=err.reason, rung=err.rung, error=str(err))
    except IllegalMove as err:
        rec.update(reason="illegal_move", error=f"the solver made a blocked move: {err}")
    else:
        try:
            end = puzzle.apply_word(state, list(word))              # a bandaged puzzle checks every move
        except IllegalMove as err:
            rec.update(reason="illegal_move", error=f"the solution makes a blocked move: {err}")
        else:
            if np.array_equal(end, puzzle.goal):
                rec.update(solved=True, lengths=lengths(word), per_rung=[int(c) for c in per_rung])
            else:
                rec.update(reason="replay_mismatch",
                           error="the solution does not reach the goal on the reference simulator")
    rec["time_s"] = round(time.time() - t0, 3)
    return rec


def _describe(rec: dict) -> str:
    if rec["solved"]:
        lengths = ", ".join(f"{v} {k}" for k, v in rec["lengths"].items())
        return f"solved in {rec['time_s']:6.1f} s | {lengths}"
    where = f" in rung {rec['rung']}" if rec.get("rung") else ""
    return f"FAILED after {rec['time_s']:6.1f} s | {rec['reason']}{where}"


def run_acceptance(ladder: Ladder, puzzle: GatherPuzzle, cfg: AcceptanceConfig | None = None,
                   report_path: str | Path | None = None, notation=None, rerun: bool = False,
                   log: Callable[[str], None] | None = None) -> dict:
    """Run the protocol in the module docstring. Returns the report: per-state records, ``verdict`` (PASS,
    PASS_SLOW or FAIL) and ``summary``."""
    cfg = resolve_time_limits(cfg or AcceptanceConfig(), puzzle)
    log = log or (lambda msg: print(msg, flush=True))
    if not ladder.ready():
        raise RuntimeError("the ladder is not complete: build it and train its learned rungs first")
    lengths = notation.lengths if notation is not None else (lambda w: {"moves": len(w)})
    header = {"format": FORMAT, "puzzle": puzzle.name, "puzzle_fingerprint": puzzle_fingerprint(puzzle),
              "ladder_fingerprint": ladder.fingerprint(), "rungs": [r.spec.name for r in ladder.rungs],
              "config": asdict(cfg)}
    path = Path(report_path) if report_path is not None else None
    report: dict | None = None
    if path is not None and path.exists():
        old = json.loads(path.read_text())
        if not rerun and all(old.get(k) == v for k, v in header.items()):
            report = old
            if report.get("verdict"):
                log(f"acceptance: {report['verdict']} (already decided in {path})")
                return report
            log(f"acceptance: resuming {path} after {len(report['states'])} states")
        else:
            log(f"acceptance: {path} was for another ladder or other settings: set aside as {retire(path, None).name}")
    if report is None:
        report = {**header, "states": [], "verdict": None, "summary": None}

    def save() -> None:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=1))

    standard, extended = cfg.schedules()
    scrambles = deep_scrambles(cfg, puzzle)
    allowed = cfg.allowed_failures
    if cfg.warmup:
        try:
            ladder.solve(puzzle.apply_word(puzzle.goal, scrambles[0][1][:60]), schedule=standard)
        except (RungFailure, RuntimeError):
            pass

    # -- pass 1 ------------------------------------------------------------------------------------------------------
    log(f"acceptance pass 1: {cfg.n_states} states of {cfg.min_depth}..{cfg.max_depth} random moves, "
        f"{cfg.time_limit:g} s each (beams {[w for w, _ in standard.attempts]}, weight {cfg.weight:g})")
    done = {s["index"] for s in report["states"]}
    for k, (depth, scramble) in enumerate(scrambles):
        if k in done:
            continue
        failures = sum(not s["pass1"]["solved"] for s in report["states"])
        if cfg.fail_fast and failures > allowed:
            log(f"acceptance: {failures} failures, more than the {allowed} a second pass allows: stopping pass 1")
            break
        rec = attempt(ladder, puzzle, puzzle.apply_word(puzzle.goal, scramble), cfg.time_limit, standard, lengths)
        report["states"].append({"index": k, "depth": depth, "pass1": rec})
        solved = sum(s["pass1"]["solved"] for s in report["states"])
        log(f"  [{k + 1:3d}/{cfg.n_states}] depth {depth:4d} | {_describe(rec)} | {solved}/{len(report['states'])} solved")
        save()
        _free_gpu()

    # -- the decision, with pass 2 when it is allowed ----------------------------------------------------------------
    states = report["states"]
    failed = [s for s in states if not s["pass1"]["solved"]]
    bug = any(s["pass1"]["reason"] in ("replay_mismatch", "illegal_move") for s in states)
    if len(states) < cfg.n_states or len(failed) > allowed or bug:
        verdict = "FAIL"
    elif not failed:
        verdict = "PASS"
    else:
        log(f"acceptance pass 2: {len(failed)} unsolved states, {cfg.extended_time_limit:g} s each "
            f"(searches {list(extended.attempts)})")
        for s in failed:
            if "pass2" in s:
                continue
            if s["pass1"]["reason"] == "outside_table":
                s["pass2"] = {"solved": False, "reason": "outside_table", "rung": s["pass1"]["rung"],
                              "skipped": "the state is outside an exact table: no search can solve it", "time_s": 0.0}
            else:
                state = puzzle.apply_word(puzzle.goal, scrambles[s["index"]][1])
                s["pass2"] = attempt(ladder, puzzle, state, cfg.extended_time_limit, extended, lengths)
            log(f"  state {s['index'] + 1:3d}: {_describe(s['pass2'])}")
            save()
            _free_gpu()
        verdict = "PASS_SLOW" if all(s["pass2"]["solved"] for s in failed) else "FAIL"
    report["verdict"] = verdict
    report["summary"] = summarize(report)
    save()
    log(format_summary(report))
    return report


def final_record(s: dict) -> dict:
    """The record that decides a state: pass 2 if it ran, else pass 1."""
    return s.get("pass2") or s["pass1"]


def summarize(report: dict) -> dict:
    states = report["states"]
    cfg = report["config"]
    solved = [final_record(s) for s in states if final_record(s)["solved"]]
    out: dict = {
        "verdict": report["verdict"], "states_run": len(states), "states_planned": cfg["n_states"],
        "solved_pass1": sum(s["pass1"]["solved"] for s in states), "solved": len(solved),
        "slow_states": [{"index": s["index"], "depth": s["depth"], "time_s": s["pass2"]["time_s"]}
                        for s in states if s.get("pass2", {}).get("solved")],
        "failures": [{"index": s["index"], "depth": s["depth"], "rung": final_record(s).get("rung"),
                      "reason": final_record(s).get("reason")} for s in states if not final_record(s)["solved"]],
    }
    out["failures_by_rung"] = dict(Counter(f"{f['rung']}: {f['reason']}" for f in out["failures"]))
    if solved:
        metrics = list(solved[0]["lengths"])
        out["lengths"] = {}
        for m in metrics:
            v = np.array([r["lengths"][m] for r in solved], dtype=float)
            out["lengths"][m] = {"mean": round(float(v.mean()), 1), "sd": round(float(v.std()), 1),
                                 "min": int(v.min()), "max": int(v.max())}
        t = np.array([r["time_s"] for r in solved])
        out["time_s"] = {"mean": round(float(t.mean()), 2), "max": round(float(t.max()), 2)}
        per_rung = np.array([r["per_rung"] for r in solved], dtype=float)
        out["per_rung_mean"] = dict(zip(report["rungs"], [round(float(x), 1) for x in per_rung.mean(0)]))
    return out


def format_summary(report: dict) -> str:
    s = report["summary"]
    lines = [f"acceptance verdict: {s['verdict']}  ({s['solved']}/{s['states_planned']} solved; "
             f"{s['solved_pass1']} within the first time limit; {s['states_run']} states run)"]
    for m, st in s.get("lengths", {}).items():
        lines.append(f"  length in {m}: mean {st['mean']}, sd {st['sd']}, min {st['min']}, max {st['max']}")
    if "time_s" in s:
        lines.append(f"  time per solved state: mean {s['time_s']['mean']} s, max {s['time_s']['max']} s")
    if s.get("per_rung_mean"):
        lines.append("  mean cost per rung: " + ", ".join(f"{k} {v}" for k, v in s["per_rung_mean"].items()))
    if s["slow_states"]:
        slow = ", ".join(f"#{x['index'] + 1} ({x['time_s']} s)" for x in s["slow_states"])
        lines.append(f"  solved only with more time: {slow}")
    if s["failures_by_rung"]:
        lines.append("  unsolved, by rung and reason: " + ", ".join(f"{k} x{v}" for k, v in s["failures_by_rung"].items()))
    return "\n".join(lines)
