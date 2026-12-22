"""Has a teacher passed its test? The gate before a student learns from it.

The test: 50 random states, each scrambled by 2,000 to 5,000 random moves (for tiles, legal slides), solved by the teacher's own
search, every solution replayed on the puzzle's simulator. A teacher passes when every state is solved: verdict PASS or PASS_SLOW
of ``deeprubik.ladder.acceptance``, whose second pass gives at most 10% of the states more time and wider beams. The teacher of a
sliding puzzle is tested here (``accept_tiles``) and writes a report of the same form.

A report counts only for the teacher it tested: its fingerprint must be the teacher's now (a ladder's: every rung's actions, table
and training updates; a sliding puzzle's: ``tile_fingerprint``). A teacher retrained or rebuilt after its test has to be tested
again.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from deeprubik.base.trainer import Log, print_log
from deeprubik.utils.paths import DATA, ROOT
from deeprubik.whole.rounds import run_tests
from deeprubik.whole.search import PhasedBeamConfig, PhasedBeamSearch
from deeprubik.whole.solver import WholeSolver
from deeprubik.whole.sources import TileSource
from deeprubik.whole.tiles import TableTeacher
from deeprubik.whole.value import WholeValue

N_STATES = 50
MIN_DEPTH = 2000
MAX_DEPTH = 5000
PASSING = ("PASS", "PASS_SLOW")
TEST_SEED = 2026                                # of the teachers' test scrambles
TILE_FORMAT = "tile-acceptance/1"


def report_path(name: str) -> Path:
    """Where the test of puzzle ``name``'s teacher is kept: a corpus puzzle's beside its ladder (the autopilot's
    ``acceptance.json``), every other one in data/universal/teacher_tests."""
    if name.startswith("pg_"):
        return DATA / "corpus" / "ladders" / name / "acceptance.json"
    return DATA / "universal" / "teacher_tests" / f"{name}.json"


def check_report(report: dict | None, fingerprint: str | None = None) -> tuple[bool, str]:
    """(passed, why) for one report. ``fingerprint`` None skips the check that the report is about this teacher."""
    if report is None:
        return False, "no test report"
    cfg, summary = report.get("config", {}), report.get("summary", {})
    n, least, most = (int(cfg.get(key, 0)) for key in ("n_states", "min_depth", "max_depth"))
    if n < N_STATES:
        return False, f"tested on {n} states, not {N_STATES}"
    if not MIN_DEPTH <= least <= most <= MAX_DEPTH:
        return False, f"scramble depths {cfg.get('min_depth')}..{cfg.get('max_depth')}, not {MIN_DEPTH}..{MAX_DEPTH}"
    verdict = report.get("verdict") or summary.get("verdict")
    if verdict not in PASSING:
        return False, f"verdict {verdict}"
    if int(summary.get("states_run", 0)) != n or int(summary.get("solved", 0)) != n:
        return False, f"solved {summary.get('solved')} of {n} ({summary.get('states_run')} run)"
    tested = report.get("ladder_fingerprint") or report.get("teacher_fingerprint")
    if fingerprint is not None and tested != fingerprint:
        return False, "the report is for another version of this teacher (retrained or rebuilt since): test it again"
    return True, verdict


def read_report(name: str) -> dict | None:
    path = report_path(name)
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except ValueError:
        return None


def summary_line(name: str, report: dict | None, ok: bool, why: str) -> str:
    path = report_path(name)
    where = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    if report is None:
        return f"  {name:18s} FAIL  {why} ({where})"
    summary, cfg = report.get("summary", {}), report.get("config", {})
    metric, lengths = next(iter((summary.get("lengths") or {}).items()), ("", None))
    length = f"{lengths['mean']:.1f} {metric}" if isinstance(lengths, dict) else "-"
    return (f"  {name:18s} {'ok  ' if ok else 'FAIL'}  {why:9s} solved {summary.get('solved')}/{cfg.get('n_states')}, depths "
            f"{cfg.get('min_depth')}..{cfg.get('max_depth')}, seed {cfg.get('seed')}, mean {length}, "
            f"{(summary.get('time_s') or {}).get('mean', float('nan')):.1f} s/state" + ("" if ok else f"  <- {where}"))


def verify(names: Iterable[str], fingerprints: Mapping[str, str | None] | None = None) -> tuple[bool, list[str]]:
    """(all passed, one line per teacher). ``fingerprints`` maps a puzzle to its teacher's fingerprint now
    (``DistilTask.teacher_fingerprint``); a puzzle missing from it is checked without one."""
    lines, all_ok = [], True
    for name in names:
        report = read_report(name)
        ok, why = check_report(report, (fingerprints or {}).get(name))
        all_ok &= ok
        lines.append(summary_line(name, report, ok, why))
    return all_ok, lines


# -- the test of a sliding puzzle's teacher --------------------------------------------------------------------------

def tile_fingerprint(teacher: TableTeacher | WholeValue) -> str:
    """The exact table by its size, a network by its size and its training updates."""
    if isinstance(teacher, TableTeacher):
        return teacher.fingerprint
    return f"tiles-network/{teacher.net_cfg.res_dim}x{teacher.net_cfg.num_blocks}/{teacher.update}"


def _stats(values: list[int]) -> dict[str, float]:
    return {"mean": round(float(np.mean(values)), 2), "sd": round(float(np.std(values)), 2), "min": min(values),
            "max": max(values)}


def accept_tiles(source: TileSource, teacher: TableTeacher | WholeValue, path: str | Path | None = None,
                 n_states: int = N_STATES, seed: int = TEST_SEED, width: int = 4096, time_limit: float = 60.0,
                 log: Log | None = None) -> dict:
    """Test a sliding puzzle's teacher, and write the report to ``path`` (by default where the gate reads it). An exact table
    also says how many solutions are optimal."""
    log, path = log or print_log, Path(path) if path is not None else report_path(source.name)
    search = PhasedBeamSearch(PhasedBeamConfig(width=width, max_width=8 * width))
    solver = WholeSolver(source, teacher, search, max_steps=200 if isinstance(teacher, TableTeacher) else teacher.max_steps)
    rows: list[dict] = []
    for i, state in enumerate(source.scrambles(seed, n_states, MIN_DEPTH, MAX_DEPTH)):
        row = {"index": i, **run_tests(solver, source, [state], time_limit)["rows"][0]}
        if isinstance(teacher, TableTeacher):
            row["optimal"] = int(teacher.value(solver.start(state)[None])[0])
        rows.append(row)
        log(f"  {i + 1:3d}/{n_states}: " + (f"{row['length']} slides" if row["solved"] else "UNSOLVED")
            + (f" (optimal {row['optimal']})" if "optimal" in row else "") + f", {row['seconds']:.1f} s")
    solved = [r for r in rows if r["solved"]]
    seconds = [r["seconds"] for r in rows]
    verdict = "PASS" if len(solved) == n_states else "FAIL"
    summary = {"verdict": verdict, "states_run": len(rows), "states_planned": n_states, "solved_pass1": len(solved),
               "solved": len(solved), "failures": [r["index"] for r in rows if not r["solved"]],
               "lengths": {"slides": _stats([r["length"] for r in solved])} if solved else {},
               "time_s": {"mean": round(float(np.mean(seconds)), 2), "max": round(max(seconds), 2)}}
    if solved and "optimal" in solved[0]:
        summary["optimal"] = sum(r["length"] == r["optimal"] for r in solved)
        summary["lengths"]["optimal slides"] = _stats([r["optimal"] for r in solved])
    report = {"format": TILE_FORMAT, "puzzle": source.name, "teacher_fingerprint": tile_fingerprint(teacher),
              "config": {"n_states": n_states, "min_depth": MIN_DEPTH, "max_depth": MAX_DEPTH, "seed": seed,
                         "time_limit": time_limit, "beam": width, "max_width": 8 * width},
              "verdict": verdict, "summary": summary, "states": rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"{source.name}: {verdict}, solved {len(solved)}/{n_states}"
        + (f", mean {summary['lengths']['slides']['mean']} slides" if solved else "")
        + (f", {summary['optimal']} optimal" if "optimal" in summary else "") + f"; report {path}")
    return report
