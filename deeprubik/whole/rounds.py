"""Training a whole-puzzle network in rounds (``deeprubik.heuristics.rounds``), tested on deep scrambles.

Every solution is replayed on the puzzle's own simulator. The same class trains the networks of ``deeprubik.whole.value`` and of
``deeprubik.tokens``: it needs a learner to train and a solver to test.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from deeprubik.base.search import RungFailure
from deeprubik.base.trainer import Log
from deeprubik.heuristics.base import Learner
from deeprubik.heuristics.rounds import RoundConfig, Rounds
from deeprubik.ladder.acceptance import solve_time_limit
from deeprubik.whole.sources import PuzzleSource


class Solver(Protocol):
    def solve(self, state: np.ndarray, *, time_limit: float | None = None) -> tuple[Sequence[int], Sequence[int]]:
        """(the word, its cost per phase), or ``RungFailure``."""


def run_tests(solver: Solver, source: PuzzleSource, states: Sequence[np.ndarray], time_limit: float, give_up: int = 0) -> dict:
    """Solve every state and measure the solutions. With ``give_up``, end after that many states if none was solved."""
    rows: list[dict] = []
    for state in states:
        if give_up and len(rows) >= give_up and not any(r["solved"] for r in rows):
            break
        began = time.time()
        try:
            word, per_phase = solver.solve(state, time_limit=time_limit)
        except RungFailure as failure:
            rows.append({"solved": False, "reason": failure.reason, "seconds": time.time() - began})
            continue
        rows.append({"solved": True, "length": source.length(state, word), "cost": int(sum(per_phase)),
                     "per_phase": [int(c) for c in per_phase], "seconds": time.time() - began})
    solved = [r for r in rows if r["solved"]]

    def mean(key: str) -> float | None:
        return float(np.mean([r[key] for r in solved])) if solved else None

    return {"tested": len(rows), "n": len(states), "complete": len(rows) == len(states),
            "solved": len(solved) / max(1, len(rows)), "mean_length": mean("length"), "mean_cost": mean("cost"),
            "per_phase": np.mean([r["per_phase"] for r in solved], 0).round(1).tolist() if solved else None,
            "seconds_per_state": float(np.mean([r["seconds"] for r in rows])) if rows else None,
            "lengths": [r.get("length") for r in rows], "rows": rows}


def describe_test(test: dict, metric: str) -> str:
    line = f"solved {test['solved']:.0%} of {test['tested']}/{test['n']}"
    if test["mean_length"] is not None:
        line += (f", mean {test['mean_length']:.1f} {metric} (cost {test['mean_cost']:.1f}, per phase {test['per_phase']}), "
                 f"{test['seconds_per_state']:.1f} s per state")
    return line


def better(new: dict, old: dict | None) -> bool:
    """More states solved, then a shorter mean solution. A test that was not finished, or solved nothing, is never better."""
    if not new["complete"] or new["mean_length"] is None:
        return False
    return old is None or (new["solved"], -new["mean_length"]) > (old["solved"], -old["mean_length"])


class PuzzleRounds(Rounds):
    """One puzzle. ``diagnose`` returns more numbers for every test."""

    def __init__(self, source: PuzzleSource, learner: Learner, solver: Solver, checkpoint: str | Path, cfg: RoundConfig,
                 about: dict[str, Any] | None = None, diagnose: Callable[[], dict] | None = None, log: Log | None = None) -> None:
        super().__init__(learner, checkpoint, cfg, {"puzzle": source.name, "metric": source.metric, **(about or {})}, log)
        self.source, self.solver, self.diagnose = source, solver, diagnose
        self.time_limit = cfg.test_seconds if cfg.test_seconds is not None else solve_time_limit(source.puzzle)
        self.states = source.scrambles(cfg.test_seed, cfg.test_states)

    def test(self) -> dict:
        test = run_tests(self.solver, self.source, self.states, self.time_limit, self.cfg.give_up)
        return test if self.diagnose is None else {**test, "diagnostics": self.diagnose()}

    def describe(self, test: dict) -> str:
        return describe_test(test, self.source.metric)

    def better(self, new: dict, old: dict | None) -> bool:
        return better(new, old)

    def settled(self) -> str | None:
        n = self.cfg.plateau
        full = [t["mean_length"] for t in self.record["tests"] if t["complete"] and t["solved"] >= 1.0]
        if n > 0 and len(full) > n and min(full[-n:]) > (1 - self.cfg.gain) * min(full[:-n]):
            return f"every test state is solved, and {n} tests in a row were no {self.cfg.gain:.0%} shorter"
        return None

    def reference(self, name: str, solver: Solver) -> dict:
        """What another solver does on the test states (the ladder, or a teacher's own values), measured once per run."""
        if self.record.get(name) is None:
            self.record[name] = run_tests(solver, self.source, self.states, self.time_limit)
            self.save_record()
        self.log(f"{name.replace('_', ' ')}: {self.describe(self.record[name])}")
        return self.record[name]
