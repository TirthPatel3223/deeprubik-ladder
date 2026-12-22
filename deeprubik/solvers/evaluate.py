"""Solving many scrambles with a solver, and saying how well it did: solution lengths, times, and the memory it took.

It is the measurement behind every comparison: the ladder with its value networks, the same ladder with Q-and-V networks, on the
GPU or as a browser would run it. It gives no verdict; that is the acceptance test's (``deeprubik/ladder/acceptance.py``).
"""
from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deeprubik.base.search import RungFailure, SearchTimeout
from deeprubik.base.trainer import Log, print_log
from deeprubik.export.ort import OrtNetwork
from deeprubik.ladder.acceptance import final_record
from deeprubik.solvers.home_shape import SolveError
from deeprubik.utils.memstat import cuda_in_use, memory_summary, ram_mb, reset_gpu_peak

FAILURES = (RungFailure, SearchTimeout, SolveError)


@dataclass(frozen=True)
class Answer:
    """One solution: its length in the metric reported, and the cost of each stage."""
    length: int
    stages: Sequence[int]
    detail: dict[str, Any] | None = None


def evaluate(solve: Callable[[np.ndarray], Answer], states: Sequence[np.ndarray], metric: str, stages: Sequence[str],
             backends: Sequence[OrtNetwork] = (), warm_up: bool = True, about: dict[str, Any] | None = None,
             out: str | Path | None = None, log: Log = print_log) -> dict:
    """``solve`` raises one of ``FAILURES`` for a state it has no solution for. One uncounted solve comes first, which loads
    kernels and sessions (``warm_up``). ``backends`` are the ONNX networks whose own time is reported. The report, also written to
    ``out`` after every state, is ``{"summary", "rows"}``."""
    loaded = ram_mb()
    reset_gpu_peak()
    if warm_up and len(states):
        began = time.time()
        with contextlib.suppress(*FAILURES):
            solve(states[0])
        log(f"  first solve, not counted: {time.time() - began:.1f} s")
    for backend in backends:
        backend.calls, backend.rows, backend.seconds = 0, 0, 0.0
    rows: list[dict] = []
    report: dict = {}
    for i, state in enumerate(states):
        began = time.time()
        try:
            answer = solve(state)
            row = {"i": i, "ok": True, "length": answer.length, "stages": [int(c) for c in answer.stages],
                   **(answer.detail or {})}
        except FAILURES as err:
            row = {"i": i, "ok": False, "error": "out of time" if isinstance(err, SearchTimeout) else str(err)}
        row["seconds"] = round(time.time() - began, 3)
        rows.append(row)
        log(f"  {i + 1:3d}/{len(states)}: " + (f"{row['length']} {metric}, stages {row['stages']}" if row["ok"]
                                              else f"FAILED: {row['error']}") + f", {row['seconds']:.2f} s")
        report = {"summary": {**(about or {}), **summarise(rows, metric, stages), "device": "cuda" if cuda_in_use() else "cpu",
                              **memory_summary(loaded)}, "rows": rows}
        if backends:
            report["summary"]["network_seconds_per_solve"] = sum(b.seconds for b in backends) / len(rows)
            report["summary"]["network_rows_per_solve"] = sum(b.rows for b in backends) / len(rows)
        if out is not None:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def summarise(rows: Sequence[dict], metric: str, stages: Sequence[str]) -> dict[str, Any]:
    solved = [r for r in rows if r["ok"]]
    seconds = [r["seconds"] for r in rows]
    out: dict[str, Any] = {"n": len(rows), "solved": len(solved), "metric": metric}
    if solved:
        lengths = np.array([r["length"] for r in solved], dtype=float)
        out.update(mean_length=float(lengths.mean()), sd_length=float(lengths.std()), median_length=float(np.median(lengths)),
                   min_length=int(lengths.min()), max_length=int(lengths.max()))
        if all(len(r["stages"]) == len(stages) for r in solved):
            means = np.array([r["stages"] for r in solved], dtype=float).mean(0)
            out["mean_per_stage"] = dict(zip(stages, means.round(2).tolist()))
    out.update(mean_seconds=float(np.mean(seconds)), max_seconds=float(np.max(seconds)))
    return out


def describe(summary: dict[str, Any]) -> str:
    """A summary as a few lines for a person."""
    metric = summary["metric"]
    lines = [f"solved {summary['solved']}/{summary['n']}; time per state: mean {summary['mean_seconds']:.2f} s, most "
             f"{summary['max_seconds']:.2f} s"]
    if summary["solved"]:
        lines.append(f"length in {metric}: mean {summary['mean_length']:.1f}, sd {summary['sd_length']:.1f}, median "
                     f"{summary['median_length']:.1f}, {summary['min_length']} to {summary['max_length']}")
    for name, mean in summary.get("mean_per_stage", {}).items():
        lines.append(f"  {name:20s} {mean:7.1f}")
    memory = f"memory: {summary['ram_loaded_mb']:.0f} MB loaded, {summary['ram_peak_mb']:.0f} MB at most"
    if "gpu_peak_allocated_mb" in summary:
        memory += f"; GPU {summary['gpu_peak_allocated_mb']:.0f} MB"
    if "network_seconds_per_solve" in summary:
        memory += (f"; the networks took {summary['network_seconds_per_solve']:.2f} s and "
                   f"{summary['network_rows_per_solve']:,.0f} rows per solve")
    return "\n".join([*lines, memory])


@dataclass(frozen=True)
class Paired:
    """Two solvers on the states both solved."""
    n: int
    mean_a: float
    mean_b: float
    standard_error: float                    # of the difference
    shorter: int
    equal: int
    longer: int

    def describe(self, a: str, b: str, metric: str) -> str:
        if not self.n:
            return "no state was solved by both"
        return (f"on the {self.n} states both solved: {a} {self.mean_a:.1f} {metric}, {b} {self.mean_b:.1f}; difference "
                f"{self.mean_a - self.mean_b:+.1f} (standard error {self.standard_error:.1f}); shorter on {self.shorter}, equal "
                f"on {self.equal}, longer on {self.longer}")


def paired(a: dict[int, float], b: dict[int, float]) -> Paired:
    """Compare lengths by state number (``lengths_of``)."""
    both = sorted(set(a) & set(b))
    if not both:
        return Paired(0, float("nan"), float("nan"), float("nan"), 0, 0, 0)
    x, y = np.array([a[i] for i in both], dtype=float), np.array([b[i] for i in both], dtype=float)
    d = x - y
    error = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    return Paired(len(both), float(x.mean()), float(y.mean()), error, int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum()))


def lengths_of(path: str | Path) -> tuple[dict[int, float], str, tuple]:
    """(state number -> solution length, metric, what the scrambles were made from) of an evaluation's or an acceptance test's
    report."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if "rows" in report:
        summary = report["summary"]
        return ({r["i"]: r["length"] for r in report["rows"] if r["ok"]}, summary["metric"],
                tuple(summary.get(key) for key in ("puzzle", "seed", "min_depth", "max_depth")))
    solved: dict[int, float] = {}
    metric = ""
    for state in report["states"]:
        final = final_record(state)
        if final["solved"]:
            metric = metric or next(iter(final["lengths"]))
            solved[state["index"]] = final["lengths"][metric]
    cfg = report["config"]
    return solved, metric, (report.get("puzzle"), cfg["seed"], cfg["min_depth"], cfg["max_depth"])
