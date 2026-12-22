"""Which puzzles, and which of their rungs, get the training.

``screen``  A puzzle's weight is what its last screen shows is left to learn: the share it did not solve plus its excess length
            over the teacher on the states both solved, between a floor (so none is forgotten) and a cap (so none takes most of
            the training: in pilot 1 David's Gear took 59% from one screen while the 3x3x3, 10% over its teacher, sat at the
            floor).
``regret``  No search: every diagnostic scores each rung by its held-out regret above a reference run's, or above its own best so
            far (forgetting), less the noise. That is the excess over what is achievable (RHO-LOSS, DoReMi), not the raw error,
            which would favour the 8-puzzle and the 2x2x2: high regret, yet solved at the teacher's length.
``bits``    Fixed: every rung of every puzzle in proportion to the log of its size.

A puzzle of few tokens fills a whole step in one draw, so with ``mix`` draw the states each puzzle gets are not its weight
(pilot 2, 28% each: 3x3x3 36%, David's Gear 31%, Tangram Extreme 16%). ``mix`` quota gives every step each puzzle's share.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from deeprubik.ladder.autotrain import rung_bits
from deeprubik.tokens.distil.config import SteerConfig
from deeprubik.tokens.tasks import DistilTask

Regrets = dict[str, dict[str, float]]                    # puzzle -> phase (as text, as JSON keeps it) -> regret


@dataclass
class Shares:
    """Weights of the puzzles, and of the rungs of each (summing to 1); a puzzle without rung weights draws its states
    evenly."""
    puzzles: dict[str, float]
    rungs: dict[str, np.ndarray] = field(default_factory=dict)
    scores: dict[tuple[str, int], float] = field(default_factory=dict)       # regret: what each rung was given its weight for

    def percent(self, name: str) -> float:
        return 100 * self.puzzles[name] / sum(self.puzzles.values())

    def describe(self) -> str:
        return "; ".join(f"{name} {self.percent(name):.0f}%"
                         + (" (" + " ".join(f"{100 * x:.0f}" for x in self.rungs[name]) + ")" if name in self.rungs else "")
                         for name in self.puzzles)


# -- by screens ------------------------------------------------------------------------------------------------------

def screen_progress(student: Sequence[Mapping[str, Any]], teacher: Sequence[Mapping[str, Any]]) -> tuple[float, float | None]:
    """A puzzle's (share of test states not solved, excess length over the teacher) from one screen. The excess compares only
    the states both solved: the student's mean over its solved states against the teacher's over all of them mixes two sets."""
    unsolved = 1.0 - sum(1 for row in student if row["solved"]) / max(1, len(student))
    pairs = [(s["length"], t["length"]) for s, t in zip(student, teacher) if s["solved"] and t["solved"]]
    if not pairs:
        return unsolved, None
    return unsolved, max(0.0, sum(s for s, _ in pairs) / sum(t for _, t in pairs) - 1.0)


def screen_weight(result: Mapping[str, Any], cfg: SteerConfig) -> float:
    """A puzzle's weight after a screen: what is left to learn, between the floor and the cap. Results written before the excess
    was kept fall back to the mean lengths."""
    if "unsolved" in result:
        unsolved, excess = result["unsolved"], result["excess"]
    else:
        unsolved = 1.0 - result["solved"] / max(1, result["n"])
        own, teacher = result.get("mean_length"), result.get("teacher_length")
        excess = None if own is None or not teacher else max(0.0, own / teacher - 1.0)
    return min(cfg.cap, max(cfg.floor, unsolved + (excess or 0.0)))


# -- by regret -------------------------------------------------------------------------------------------------------

def waste(costs: Sequence[float], diagnosis: Mapping[str, Mapping[str, Any]]) -> float:
    """Moves wasted per move of cost by the student's greedy choice: each phase's regret over its mean action cost, averaged over
    the phases of one puzzle's diagnostics."""
    wasted = [float(row["regret"]) / costs[int(k)] for k, row in diagnosis.items() if row.get("regret") is not None]
    return float(np.mean(wasted)) if wasted else 0.0


def mean_regrets(diagnostics: Sequence[Mapping[str, Any]], window: int) -> Regrets:
    """Each puzzle's and phase's held-out regret, averaged over the last ``window`` diagnostics, where they measured it."""
    seen: dict[str, dict[str, list[float]]] = {}
    for row in diagnostics[-window:]:
        for name, phases in row["tasks"].items():
            for k, result in phases.items():
                if result.get("regret") is not None:
                    seen.setdefault(name, {}).setdefault(k, []).append(float(result["regret"]))
    return {name: {k: float(np.mean(v)) for k, v in phases.items()} for name, phases in seen.items()}


def cap_shares(shares: Mapping[str, float], cap: float) -> dict[str, float]:
    """Shares (summing to 1) with none above ``cap``: the excess goes to the others in proportion, until none is over."""
    w = dict(shares)
    for _ in range(len(w)):
        over = {name for name, v in w.items() if v > cap + 1e-12}
        if not over:
            break
        extra = sum(w[name] - cap for name in over)
        rest = sum(v for name, v in w.items() if name not in over and v < cap)
        for name in over:
            w[name] = cap
        for name in w:
            if name not in over and w[name] < cap and rest > 0:
                w[name] += extra * w[name] / rest
    return w


def regret_shares(diagnostics: Sequence[Mapping[str, Any]], reference: Regrets | None, depths: Mapping[str, Sequence[int]],
                  cfg: SteerConfig) -> Shares:
    """Weights from the diagnostics so far (module docstring). ``1 - uniform`` of the training goes to the rungs in proportion to
    their scores; ``uniform`` is spread evenly over the puzzles, and over each one's rungs by walk depth, which also feeds rungs
    with no measurement. ``reference`` has what is achievable, e.g. another run's final regrets."""
    names = list(depths)
    even = {(name, k): float(d / sum(depths[name])) / len(names) for name in names for k, d in enumerate(depths[name])}
    now = mean_regrets(diagnostics, cfg.window)
    best: dict[tuple[str, str], float] = {}
    for i in range(1, len(diagnostics) + 1):                                 # each rung's best windowed mean so far
        for name, phases in mean_regrets(diagnostics[:i], cfg.window).items():
            for k, v in phases.items():
                best[name, k] = min(v, best.get((name, k), v))
    scores = {}
    for name, k in even:
        current = now.get(name, {}).get(str(k))
        if current is None:
            continue
        achievable = (reference or {}).get(name, {}).get(str(k), 0.0)
        excess = max(current - achievable, current - best.get((name, str(k)), current))
        scores[name, k] = max(0.0, excess - cfg.noise)
    total, u = sum(scores.values()), cfg.uniform
    w = {arm: u * share + ((1 - u) * scores.get(arm, 0.0) / total if total > 0 else (1 - u) * share)
         for arm, share in even.items()}
    puzzles = {name: sum(v for (owner, _), v in w.items() if owner == name) for name in names}
    rungs = {name: np.asarray([w[name, k] for k in range(len(depths[name]))]) / puzzles[name] for name in names}
    return Shares(cap_shares(puzzles, cfg.cap), rungs, scores)


# -- by size ---------------------------------------------------------------------------------------------------------

def size_shares(tasks: Mapping[str, DistilTask]) -> Shares:
    """Fixed shares: every rung in proportion to log2 of its number of cosets."""
    bits = {}
    for name, task in tasks.items():
        ladder = task.source.ladder
        sizes = [rung_bits(ladder, rung) for rung in ladder.rungs]
        if any(size is None for size in sizes):
            raise ValueError(f"the size of every rung of {name} is needed, and is not known: {sizes}")
        bits[name] = np.maximum(np.asarray(sizes, dtype=float), 0.0)
    total = sum(float(b.sum()) for b in bits.values())
    return Shares({name: float(b.sum() / total) for name, b in bits.items()}, {name: b / b.sum() for name, b in bits.items()})
