"""Training in rounds: train, test, keep the best network, stop when it gets no better.

A run is one checkpoint, ``<name>.pt``, with these files beside it:

``<name>.best.pt``      the network of the best complete test
``<name>.train.json``   every test so far, the best one, and what the run was about
``<name>.<N>min.pt``    the network after N minutes, when ``keep`` asks for copies along the way
``<name>.pause``        create it to save and stop; so does Ctrl+C. The same command continues, in the middle of a round

The loop needs a ``Learner``. What a test is, which network is better and when to stop early belong to the subclasses:
``SearchRounds`` here, for a network of one environment (a rung, ``deeprubik.ladder.rung_training``, or the shape of a bandaged
puzzle, ``deeprubik.solvers.shape_training``), and those for a whole puzzle (``deeprubik.whole.rounds``) and for many
(``deeprubik.tokens.rounds``).
"""
from __future__ import annotations

import json
import shutil
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deeprubik.base.levers import lever
from deeprubik.base.trainer import Log, print_log
from deeprubik.heuristics.base import Heuristic, Learner
from deeprubik.heuristics.testing import calibration, plateaued, solve_states, solved_all, time_per_state, values_settled


@dataclass
class RoundConfig:
    """How long a run is, how it is tested, and when it stops early."""
    minutes: float = lever(180.0, "min", "training time, over every start of the run; tests do not count")
    round_minutes: float = lever(10.0, "round", "training between two tests")
    test_states: int = lever(16, "n", "deep scrambles each test solves, always the same ones")
    test_seconds: float | None = lever(None, "sec", "longest a test state may take; by default worked out from the puzzle's size")
    give_up: int = lever(4, "gu", "end a test once this many states were tried and none was solved")
    plateau: int = lever(3, "pl", "stop when every test state is solved and this many tests in a row brought no gain; 0: never")
    gain: float = lever(0.01, "gain", "how much shorter the mean solution must get to count as a gain")
    keep_every: float = lever(0.0, "keep", "also keep a copy of the network every this many minutes, to compare networks of "
                                           "equal training time; 0 is off")
    test_seed: int = lever(1, "seed", "of the test scrambles")


class Rounds(ABC):
    """The loop and its files. ``about`` is kept in the record; subclasses say what a test is."""

    def __init__(self, learner: Learner, checkpoint: str | Path, cfg: RoundConfig, about: dict[str, Any],
                 log: Log | None = None) -> None:
        self.learner, self.cfg, self.log = learner, cfg, log or print_log
        self.checkpoint = Path(checkpoint)
        self.best_file, self.record_file, self.pause_file = (
            self.checkpoint.with_name(self.checkpoint.stem + ending) for ending in (".best.pt", ".train.json", ".pause"))
        self.pause_file.unlink(missing_ok=True)
        self.record: dict[str, Any] = {**about, "rounds": asdict(cfg), "tests": [], "train_seconds": 0.0, "best": None}
        if learner.update > 0 and self.record_file.exists():              # the learner was read from this run's checkpoint
            self.record = {**self.record, **_read_record(self.record_file)}
        learner.state.trained_seconds = max(learner.state.trained_seconds, self.record["train_seconds"])
        self.shortest = min(30.0, 30 * cfg.round_minutes)                 # seconds of training that are not worth a test

    @abstractmethod
    def test(self) -> dict:
        """Test the network as it is now: the record's row, without its time."""

    @abstractmethod
    def describe(self, test: dict) -> str:
        """One line about a test."""

    @abstractmethod
    def better(self, new: dict, old: dict | None) -> bool:
        """Whether the network just tested is the best so far."""

    @abstractmethod
    def settled(self) -> str | None:
        """Why more training is not worth it, or None."""

    # -- the loop ----------------------------------------------------------------------------------------------------
    def run(self) -> dict:
        """Returns the record. That of a paused run has ``"paused": True`` in it."""
        self.record["paused"] = False
        while not self._done():
            self._train()
            if self.pause_file.exists():
                self.record["paused"] = True
                self.save_record()
                self.log("paused; the same command continues")
                return self.record
            self._test()
            why = self.settled()
            if why is not None:
                self.log(why + ": done")
                break
        self.save_record()
        best = self.record["best"]
        self.log(f"best network: {self.best_file} (update {best['update']}), {self.describe(best)}" if best
                 else "no test solved a state: no network is kept as the best")
        return self.record

    @property
    def seconds(self) -> float:
        return self.learner.state.trained_seconds

    def _untested(self) -> float:
        """Seconds trained since the last test."""
        tests = self.record["tests"]
        return self.seconds - (60 * tests[-1]["minutes"] if tests else 0.0)

    def _done(self) -> bool:
        """The time is up, and the network as it is now has been tested."""
        return self.seconds >= 60 * self.cfg.minutes - self.shortest and self._untested() < self.shortest

    def _train(self) -> None:
        span = min(60 * self.cfg.round_minutes - self._untested(), 60 * self.cfg.minutes - self.seconds)
        if span > self.shortest:                                          # else a resumed round has only its test left
            self.learner.train(minutes=span / 60, checkpoint=self.checkpoint, pause_file=self.pause_file,
                               run_minutes=self.cfg.minutes, log=self.log)
        self.record["train_seconds"] = self.seconds

    def _test(self) -> None:
        test = {**self.test(), "update": self.learner.update, "minutes": round(self.seconds / 60, 3)}
        self.record["tests"].append(test)
        line = f"test after {test['minutes']:.0f} min (update {test['update']}): {self.describe(test)}"
        if self.better(test, self.record["best"]):
            self.learner.save(self.checkpoint)
            shutil.copyfile(self.checkpoint, self.best_file)
            self.record["best"] = test
            line += "  [best so far, kept]"
        self.log(line)
        every = self.cfg.keep_every
        if every > 0 and test["minutes"] + self.shortest / 60 >= every * (len(self.record.setdefault("kept", [])) + 1):
            copy = self.checkpoint.with_name(f"{self.checkpoint.stem}.{test['minutes']:.0f}min.pt")
            self.learner.save(copy)
            self.record["kept"].append(copy.name)
        self.save_record()

    def save_record(self) -> None:
        self.record_file.parent.mkdir(parents=True, exist_ok=True)
        self.record_file.write_text(json.dumps(self.record, indent=1), encoding="utf-8")


def _read_record(path: Path) -> dict:
    """A run's record. Distilled networks from before 2026-12-21 kept their tests inside ``rounds``."""
    record = json.loads(path.read_text(encoding="utf-8"))
    rounds = record.pop("rounds", None)
    if isinstance(rounds, list):
        record["tests"] = [{**r["test"], "minutes": r["minutes"], "update": r["update"]} for r in rounds]
    return record


@dataclass
class SearchTestConfig:
    """How a network of one environment is tested, and which signs of progress keep its training going."""
    width: int = lever(1024, "B", "beam width of the tests; a narrow beam shows flaws in the values that a wide one hides")
    weight: float = lever(0.3, "wt", "their weight on the cost so far")
    rule: str = lever("cost", "rule", "what must have settled before training stops early: the cost of the solutions; also the "
                      "training targets; or also the values over the costs",
                      choices={"cost": "cost", "targets": "targets", "values": "values"})
    target_gain: float = lever(0.01, "tg", "rule targets: go on while the mean training target grows by more than this share")
    calib_gain: float = lever(0.02, "cg", "rule values: go on while values / costs rises by more than this")
    keep_within: float = lever(0.02, "near", "rule values: the best network is the latest within this share of the least cost, "
                                             "since its values have propagated further")


class SearchRounds(Rounds):
    """The network of one environment, tested by one search from each of ``states``."""
    learner: Heuristic

    def __init__(self, learner: Heuristic, states: np.ndarray | torch.Tensor, checkpoint: str | Path, cfg: RoundConfig,
                 tests: SearchTestConfig | None = None, about: dict[str, Any] | None = None, log: Log | None = None) -> None:
        self.tests = tests or SearchTestConfig()
        super().__init__(learner, checkpoint, cfg, {**(about or {}), "search_tests": asdict(self.tests)}, log)
        self.states = states
        self.time_cap = cfg.test_seconds if cfg.test_seconds is not None else time_per_state(learner.env.n_actions)

    def test(self) -> dict:
        tests = self.record["tests"]
        since = tests[-1]["update"] if tests else 0
        rows = [row for row in self.learner.history if row.get("update", 0) > since]
        means = {k: float(np.mean([r[k] for r in rows if k in r])) for k in ("target_mean", "loss") if any(k in r for r in rows)}
        out = solve_states(self.learner, self.states, self.tests.width, self.tests.weight, self.time_cap, self.cfg.give_up,
                           budget=30 * self.cfg.round_minutes)                    # half a round of testing at most
        out["calibration"] = calibration(out)
        reference = self.record.get("reference")
        if reference:
            pairs = [(a, b) for a, b in zip(out["costs"], reference["costs"]) if a is not None and b]
            out["vs_reference"] = float(np.mean([a / b for a, b in pairs])) if pairs else None
        return {**means, **out}

    def describe(self, test: dict) -> str:
        line = f"solved {test['solved']:.0%} of {test['tested']}/{test['n']}"
        if test["mean_cost"] is not None:
            line += f", mean cost {test['mean_cost']:.1f}"
        line += f", {test['seconds_per_state']:.1f} s per state"
        if test.get("vs_reference") is not None:
            line += f", {test['vs_reference']:.2f} times the {self.record['reference']['name']}'s cost"
        if test.get("calibration") is not None:
            line += f"; values/cost {test['calibration']:.2f}"
        return line

    def better(self, new: dict, old: dict | None) -> bool:
        if not new["complete"] or new["mean_cost"] is None:
            return False
        if old is None or new["solved"] != old["solved"]:
            return old is None or new["solved"] > old["solved"]
        if self.tests.rule != "values":
            return new["mean_cost"] < old["mean_cost"]
        least = min(t["mean_cost"] for t in self.record["tests"] if t["complete"] and t["solved"] == new["solved"])
        return new["mean_cost"] <= least * (1 + self.tests.keep_within)

    def settled(self) -> str | None:
        k, tests = self.cfg.plateau, self.record["tests"]
        if k <= 0 or not solved_all(tests[-1]) or not plateaued(tests, k, self.cfg.gain, 1.0):
            return None
        if self.tests.rule == "targets":
            before, now = tests[-1 - k].get("target_mean"), tests[-1].get("target_mean")
            if before and now and now > before * (1 + self.tests.target_gain):
                return None
        if self.tests.rule == "values" and not values_settled(tests, k, self.tests.calib_gain, 1.0):
            return None
        return f"every test state is solved, and {k} tests in a row brought no more progress ({self.tests.rule})"

    def reference(self, name: str, network: Heuristic, width: int, weight: float) -> dict:
        """What another network's own search costs from the test states, measured once per run."""
        if self.record.get("reference") is None:
            row = solve_states(network, self.states, width, weight, time_per_state(network.env.n_actions),
                               give_up=len(self.states))
            self.record["reference"] = {**row, "name": name, "calibration": calibration(row)}
            self.save_record()
        self.log(f"{name}: " + self.describe(self.record["reference"]))
        return self.record["reference"]
