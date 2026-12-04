"""Has a teacher passed its test? The gate before a student learns from it (scripts/distil_multi.py --require-teachers).

The test (the user's rule of 2026-11-30): 50 random states, each scrambled by 2,000 to 5,000 random moves (for tiles,
legal slides), solved by the teacher's own search, every solution replayed on the puzzle's simulator. A teacher passes
when every state is solved: verdict PASS or PASS_SLOW of core/acceptance.py, whose second pass gives at most 10% of the
states more time and wider beams. Ladder teachers are tested by core/acceptance.py (scripts/auto.py for a new teacher,
scripts/accept.py for an existing one); tile teachers by scripts/accept_tiles.py, which writes the same report format.

A report counts only for the teacher it tested: its ``ladder_fingerprint`` (a ladder: every rung's actions, table and
training updates, core/ladder.py) or ``teacher_fingerprint`` (a tile teacher: puzzles/tiles.py) must equal the
teacher's now. A teacher retrained or rebuilt after its test has to be tested again.
"""
from __future__ import annotations

import json
from pathlib import Path

N_STATES = 50
MIN_DEPTH = 2000
MAX_DEPTH = 5000
PASSING = ("PASS", "PASS_SLOW")
TEST_SEED = 2026            # the queue's teacher tests (scripts/runs/multi_queue)


def report_path(name: str) -> Path:
    """Where task ``name``'s teacher test is written (relative to the repository): a corpus puzzle's next to its
    ladder (scripts/auto.py's acceptance.json), every other one in data/universal/teacher_tests."""
    if name.startswith("pg_"):
        return Path("data/corpus/ladders") / name / "acceptance.json"
    return Path("data/universal/teacher_tests") / f"{name}.json"


def check_report(report: dict | None, fingerprint: str | None = None) -> tuple[bool, str]:
    """(passed, why) for one report. ``fingerprint`` None skips the check that the report is about this teacher."""
    if report is None:
        return False, "no test report"
    cfg = report.get("config", {})
    summary = report.get("summary", {})
    n = int(cfg.get("n_states", 0))
    if n < N_STATES:
        return False, f"tested on {n} states, not {N_STATES}"
    if int(cfg.get("min_depth", 0)) < MIN_DEPTH or int(cfg.get("max_depth", 0)) > MAX_DEPTH \
            or int(cfg.get("max_depth", 0)) < int(cfg.get("min_depth", 0)):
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


def read_report(name: str, root: str | Path = ".") -> dict | None:
    path = Path(root) / report_path(name)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except ValueError:
        return None


def summary_line(name: str, report: dict | None, ok: bool, why: str) -> str:
    if report is None:
        return f"  {name:18s} FAIL  {why} ({report_path(name)})"
    s = report.get("summary", {})
    cfg = report.get("config", {})
    lengths = s.get("lengths") or {}
    first = next(iter(lengths.items()), None)
    length = f"{first[1]['mean']:.1f} {first[0]}" if first and isinstance(first[1], dict) else "-"
    times = s.get("time_s") or {}
    return (f"  {name:18s} {'ok  ' if ok else 'FAIL'}  {why:9s} solved {s.get('solved')}/{cfg.get('n_states')}, "
            f"depths {cfg.get('min_depth')}..{cfg.get('max_depth')}, seed {cfg.get('seed')}, mean {length}, "
            f"{times.get('mean', float('nan')):.1f} s/state" + ("" if ok else f"  <- {report_path(name)}"))


def verify(names, fingerprints: dict[str, str | None] | None = None, root: str | Path = ".") -> tuple[bool, list[str]]:
    """(all passed, one line per teacher). ``fingerprints`` maps a task to its teacher's fingerprint now (from the
    built task, DistilTask.teacher_fingerprint); a task missing from it is checked without one."""
    fingerprints = fingerprints or {}
    lines, all_ok = [], True
    for name in names:
        report = read_report(name, root)
        ok, why = check_report(report, fingerprints.get(name))
        all_ok &= ok
        lines.append(summary_line(name, report, ok, why))
    return all_ok, lines
