"""Training one token network on several puzzles in rounds: after each one every puzzle is tested, and those with more left to
learn get more of the next (``deeprubik.tokens.tasks.progress_weights``)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deeprubik.base.levers import lever
from deeprubik.base.trainer import Log
from deeprubik.heuristics.rounds import RoundConfig, Rounds
from deeprubik.ladder.acceptance import solve_time_limit
from deeprubik.tokens.heuristic import TokenQ
from deeprubik.tokens.solver import TokenSolver
from deeprubik.tokens.tasks import Task, progress_weights
from deeprubik.whole.rounds import run_tests
from deeprubik.whole.search import PhasedBeamSearch


@dataclass
class ManyRoundsConfig(RoundConfig):
    """The same for token networks, which may be tested on many puzzles."""
    until_solved: bool = lever(False, "until", "stop at the first test in which every puzzle solves every state, and note the "
                                               "minutes: how fast a pretrained network adapts, against a fresh one")


def token_solver(learner: TokenQ, task: Task, search: PhasedBeamSearch | None = None) -> TokenSolver:
    """The network being trained, as a solver of one of its puzzles."""
    return TokenSolver(task.source, learner.value_of(task.name), search, max_steps=task.max_steps)


class ManyRounds(Rounds):
    """The best network is the one that solves the most states over all puzzles, then the one with the lowest mean of
    (solution cost / the least cost seen on that puzzle)."""
    cfg: ManyRoundsConfig

    def __init__(self, tasks: Sequence[Task], learner: TokenQ, search: PhasedBeamSearch, checkpoint: str | Path,
                 cfg: ManyRoundsConfig, about: dict[str, Any] | None = None, log: Log | None = None) -> None:
        super().__init__(learner, checkpoint, cfg, {"puzzles": [t.name for t in tasks], **(about or {})}, log)
        self.tasks = list(tasks)
        self.solvers = {t.name: token_solver(learner, t, search) for t in tasks}
        self.states = {t.name: t.source.scrambles(cfg.test_seed, cfg.test_states) for t in tasks}
        self.limits = {t.name: cfg.test_seconds if cfg.test_seconds is not None else solve_time_limit(t.source.puzzle, 30.0)
                       for t in tasks}

    def test(self) -> dict:
        tests, excess = {}, []
        for task in self.tasks:
            name, seen = task.name, task.record
            result = tests[name] = run_tests(self.solvers[name], task.source, self.states[name], self.limits[name],
                                             self.cfg.give_up)
            seen["last_test"] = {k: result[k] for k in ("solved", "n", "mean_cost", "seconds_per_state")}
            if result["solved"] >= 1.0:
                seen["best_cost"] = min(seen.get("best_cost") or float("inf"), result["mean_cost"])
            if result["mean_cost"] is not None:
                excess.append(result["mean_cost"] / (seen.get("best_cost") or result["mean_cost"]))
        progress_weights(self.tasks)
        solved = sum(t["solved"] for t in tests.values()) / len(tests)
        if solved >= 1.0:
            self.record.setdefault("minutes_to_solve_all", round(self.seconds / 60, 1))
        return {"tests": tests, "weights": {t.name: t.weight for t in self.tasks}, "solved": solved,
                "excess": sum(excess) / len(excess) if excess else None}

    def describe(self, test: dict) -> str:
        return "; ".join(f"{name} {t['solved']:.0%}" + (f" cost {t['mean_cost']:.1f}" if t["mean_cost"] is not None else "")
                         for name, t in test["tests"].items())

    def better(self, new: dict, old: dict | None) -> bool:
        if new["excess"] is None:
            return False
        return old is None or (new["solved"], -new["excess"]) >= (old["solved"], -old["excess"])

    def settled(self) -> str | None:
        if self.cfg.until_solved and self.record["tests"][-1]["solved"] >= 1.0:
            return f"every puzzle solves every test state after {self.record['minutes_to_solve_all']} min"
        return None
