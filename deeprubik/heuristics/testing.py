"""Testing a network by solving fixed states with its own search, and judging its progress from a run of such tests."""
from __future__ import annotations

import time

import numpy as np
import torch

from deeprubik.base.search import SearchTimeout
from deeprubik.heuristics.base import Heuristic


def time_per_state(n_actions: int, seconds: float = 15.0, moves: int = 72) -> float:
    """Seconds allowed per test state: ``seconds`` for an environment of up to ``moves`` moves, in proportion above.

    A beam step scores every move from every state in the beam, so a rung with twice the moves searches about
    half as fast. Under one fixed limit a good network on such a rung fails states for being slow, and the
    autopilot reads that as no progress: the designed Maltese ring (138 moves) timed out at 15 s per state,
    had its walks lengthened, ran to the time cap and came out 20 to 32 quarter turns longer per solve than
    the network trained with 72. Measured per state at beam 4096: up to 18 s with 138 moves, about 4 s with 72."""
    return seconds * max(1.0, n_actions / moves)


def solve_states(value: Heuristic, states: np.ndarray | torch.Tensor, width: int, weight: float, time_cap: float,
                 give_up: int = 8, budget: float | None = None, max_failures: int | None = None) -> dict:
    """One beam search of ``width`` from every state, in order, ``time_cap`` seconds each; every path found is replayed in
    the environment. Stops early when none of the first ``give_up`` states is solved; once ``budget`` seconds have passed and
    some state has failed (after ``give_up`` states, or at once if none has been solved: the test can no longer be perfect, and
    the share solved so far is the estimate); or once ``max_failures`` states have failed. With time allowed in proportion to
    the moves, these keep a test of a weak network short. A network that solves every state is always tested on all of them."""
    env, solved, costs, lengths, seconds = value.env, 0, [], [], []
    all_states = torch.as_tensor(states, dtype=env.goal_batch(1).dtype, device=value.device)
    began = time.time()
    for start in all_states:
        tried = len(seconds)
        spent = budget is not None and time.time() - began > budget
        if solved == 0 and tried and (tried >= give_up or spent):
            break
        if spent and solved < tried and tried >= give_up:
            break
        if max_failures is not None and tried - solved >= max_failures:
            break
        t0 = time.time()
        try:
            found = value.search.once(value, start, value.max_steps, width, weight, deadline=t0 + time_cap)
        except SearchTimeout:
            found = None
        seconds.append(time.time() - t0)
        costs.append(None if found is None else float(found.cost))
        if found is not None:
            if not bool(env.is_goal(env.follow(start, found.moves)[-1:])[0]):
                raise AssertionError("beam search returned a path that does not reach the goal")
            solved += 1
            lengths.append(len(found.moves))
    with torch.no_grad():
        values = value.value(all_states).cpu().numpy()
    known = [c for c in costs if c is not None]
    return {"solved": solved / len(seconds), "tested": len(seconds), "n": len(states), "complete": len(seconds) == len(states),
            "time_cap": time_cap, "mean_cost": float(np.mean(known)) if known else None,
            "mean_actions": float(np.mean(lengths)) if lengths else None,
            "seconds_per_state": float(np.mean(seconds)), "mean_value": float(values.mean()), "costs": costs}


# -- progress --------------------------------------------------------------------------------------------------------

def stalled(tests: list[dict], k: int) -> bool:
    """No test among the last k solved a larger share than the best before them."""
    if len(tests) <= k:
        return False
    before = max(t["solved"] for t in tests[:-k])
    return max(t["solved"] for t in tests[-k:]) <= before


def solved_all(t: dict, target: float = 1.0) -> bool:
    """A test on every test state that solved (at least) the target share of them."""
    return t["solved"] >= target and t.get("complete", True) and t["mean_cost"] is not None


def plateaued(tests: list[dict], k: int, gain: float, target: float) -> bool:
    """Among tests that solved everything, the last k did not lower the best mean cost by more than ``gain``."""
    costs = [t["mean_cost"] for t in tests if solved_all(t, target)]
    if len(costs) <= k:
        return False
    return min(costs[-k:]) > min(costs[:-k]) * (1 - gain)


def calibration(t: dict) -> float | None:
    """The network's mean value on the test states over the mean cost of the solutions found: how far its values
    have propagated (about 1 when they match the costs the search achieves)."""
    if t.get("mean_value") is None or not t.get("mean_cost"):
        return None
    return float(t["mean_value"]) / float(t["mean_cost"])


def values_settled(tests: list[dict], k: int, gain: float, target: float) -> bool:
    """Among tests that solved everything, the last k did not raise the best calibration by more than ``gain``:
    the values have stopped propagating, so more training of this network will not lift them."""
    cal = [calibration(t) for t in tests if solved_all(t, target)]
    cal = [c for c in cal if c is not None]
    if len(cal) <= k:
        return False
    return max(cal[-k:]) <= max(cal[:-k]) + gain


def beats(new: dict, old: dict | None, by_values: bool = False) -> bool:
    """Whether one network's test on some states is better than another's: more solved, or as many at a lower cost. With
    ``by_values`` also as many within 2% of the cost with values / costs higher by 0.05: its values reach further."""
    if new["mean_cost"] is None:
        return False
    if old is None or old["mean_cost"] is None or new["solved"] != old["solved"]:
        return old is None or new["solved"] > old["solved"]
    further = (calibration(new) or 0.0) >= (calibration(old) or 0.0) + 0.05
    return new["mean_cost"] < old["mean_cost"] or (by_values and further and new["mean_cost"] <= 1.02 * old["mean_cost"])
