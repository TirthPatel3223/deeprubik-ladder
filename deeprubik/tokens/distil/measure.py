"""How good a student is: its choices of moves on held-out states, and whole searches replayed on the simulator."""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from deeprubik.base.env import ValueFn
from deeprubik.base.search import SearchTimeout
from deeprubik.tokens.distil.states import Labels
from deeprubik.tokens.env import PairedEnv
from deeprubik.tokens.tasks import DistilTask
from deeprubik.tokens.value import TokenValue
from deeprubik.whole.search import ChildScore, PhasedBeamConfig, search_once


def _compared(q: torch.Tensor, target: torch.Tensor, legal: torch.Tensor | None, top: int) -> dict[str, float]:
    """A student's values of every action against its teacher's, over the possible ones."""
    if legal is None:
        legal = torch.ones_like(q, dtype=torch.bool)
    zero = torch.zeros_like(q)
    q = torch.where(legal, q, torch.full_like(q, float("inf")))
    q0, t0 = torch.where(legal, q, zero), torch.where(legal, target, zero)
    count, per_row = legal.sum(), legal.sum(1, keepdim=True).clamp(min=1)
    centred = (q0 - q0.sum(1, keepdim=True) / per_row) - (t0 - t0.sum(1, keepdim=True) / per_row)
    chosen = q.argmin(1)
    regret = target.gather(1, chosen[:, None]).squeeze(1) - target.min(1).values
    best = torch.topk(q, min(top, q.shape[1]), dim=1, largest=False).indices
    return {"centred_rms": float((torch.where(legal, centred, zero).pow(2).sum() / count).sqrt()),
            "abs_rms": float(((q0 - t0).pow(2).sum() / count).sqrt()),
            "regret": float(regret.mean()),
            f"recall@{top}": float((best == target.argmin(1)[:, None]).any(1).float().mean())}


@torch.no_grad()
def diagnostics(env: PairedEnv, value: TokenValue, held_out: Mapping[int, Labels], n_max: int, top: int = 8,
                children: bool = True, q_head: bool = True) -> dict[int, dict[str, Any]]:
    """Per phase, on held-out labelled states: the centred and the absolute error of the student's values of the actions, how much
    worse than the best its greedy choice is (regret), and how often the best is among its ``top``; for the Q head, and for V on
    every child (``children``)."""
    out = {}
    for k, labels in held_out.items():
        states, target = labels.states[:n_max], labels.q[:n_max]
        legal = env.legal(states, k)
        row: dict[str, Any] = {"states": states.shape[0], "actions": int(target.shape[1])}
        value.net.eval()
        if q_head:
            row["q_head"] = _compared(torch.cat([value.q_values(some, k)[0] for some in states.split(512)]), target, legal, top)
        if children:                      # few parents at a time: 2,000 x 192 children at once ran out of GPU memory
            q = []
            for some in states.split(256):
                kids = env.children(some, k)
                flat, entry = env.enter(kids.reshape(-1, kids.shape[-1]), k)
                v = (value.value(flat) + entry).reshape(kids.shape[0], -1)
                q.append(env.phase_costs[k][None, :] + v)
            row["v_children"] = _compared(torch.cat(q), target, legal, top)
        out[int(k)] = row
    return out


def run_searches(task: DistilTask, value: ValueFn, cases: Sequence[np.ndarray], cfg: PhasedBeamConfig, time_limit: float,
                 child_score: ChildScore | None = None, rows: Sequence[dict] = (),
                 save: Callable[[list[dict]], None] | None = None,
                 before_each: Callable[[], None] | None = None) -> dict[str, Any]:
    """Search every visible state of ``cases``; every solution is replayed on the puzzle's own simulator. ``rows`` holds the
    states already searched (a resumed run); ``save`` is given all rows after each new one; ``before_each`` may raise to stop."""
    done = list(rows)
    for state in cases[len(done):]:
        if before_each is not None:
            before_each()
        began = time.time()
        try:
            found = search_once(task.env, value, task.env.from_visible(state), cfg, task.max_steps, began + time_limit,
                                child_score)
        except SearchTimeout:
            found = None
        seconds = time.time() - began
        done.append({"solved": False, "seconds": seconds} if found is None else
                    {"solved": True, "cost": float(found.cost), "length": task.source.check(state, found.moves),
                     "seconds": seconds})
        if save is not None:
            save(done)
    solved = [row for row in done if row["solved"]]

    def mean(key: str, of: list[dict]) -> float | None:
        return float(np.mean([row[key] for row in of])) if of else None

    return {"width": cfg.width, "rerank": cfg.rerank, "solved": len(solved), "n": len(done),
            "mean_length": mean("length", solved), "mean_cost": mean("cost", solved),
            "seconds_per_state": mean("seconds", done), "rows": done}
