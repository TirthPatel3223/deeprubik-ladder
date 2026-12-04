"""Distilling a teacher's values into the token network: labels, search-visited states, diagnostics and searches.

Shared by scripts/probe_qhead.py (one puzzle) and scripts/distil_multi.py (many puzzles, one network), so both train
and judge the network with the same code (docs/universal_network.md, multi-puzzle test). Moved out of probe_qhead.py
unchanged, except that:

* the searches take their start states, instead of making deep scrambles of a twisty puzzle themselves (a tile
  puzzle's scrambles are legal walks, puzzles/tiles.py), and check each solution with a function the caller gives;
* puzzles whose moves are legal only in some states (core/legality.py) get an infinite label on every illegal child,
  and the diagnostics then measure over the legal actions only. For every other puzzle the numbers are the same as
  before.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch

from core.search_schedule import SearchTimeout
from core.whole import phased_beam_search


def log(msg: str) -> None:
    print(msg, flush=True)


class Recorder:
    """A value function that also keeps a random share of the states it is asked to value (search-visited states).

    The cap is per phase (``cap`` / number of phases each), so a search that values a million children a step in an
    early phase does not fill it before reaching the later ones."""

    def __init__(self, fn, keep: float, cap: int, phase=None, n_phases: int = 1) -> None:
        self.fn, self.keep, self.phase = fn, keep, phase
        self.per = max(1, cap // max(1, n_phases)) if phase is not None else cap
        self.rows: dict[int, list[torch.Tensor]] = {}
        self.n: dict[int, int] = {}

    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        if states.shape[0]:
            pick = torch.rand(states.shape[0], device=states.device) < self.keep
            if bool(pick.any()):
                kept = states[pick]
                ph = self.phase(kept) if self.phase is not None else torch.zeros(kept.shape[0], dtype=torch.long,
                                                                                device=kept.device)
                for k in torch.unique(ph).tolist():
                    room = self.per - self.n.get(k, 0)
                    if room > 0:
                        rows = kept[ph == k][:room].clone()
                        self.rows.setdefault(k, []).append(rows)
                        self.n[k] = self.n.get(k, 0) + rows.shape[0]
        return self.fn(states)

    def states(self) -> torch.Tensor:
        parts = [torch.cat(v) for v in self.rows.values() if v]
        return torch.cat(parts) if parts else torch.empty(0)


def chunked(fn, states: torch.Tensor, chunk: int = 1 << 18) -> torch.Tensor:
    return torch.cat([fn(states[s:s + chunk]) for s in range(0, states.shape[0], chunk)])


def _legal(tp, states: torch.Tensor, k: int) -> torch.Tensor | None:
    return tp.legal_all_phase(states, k) if hasattr(tp, "legal_all_phase") else None


@torch.no_grad()
def label(tp, teacher, states: torch.Tensor, children: int = 1 << 21) -> dict:
    """Per phase k: (states, V_T, Q_T (n_k, A_k)); Q_T is infinite for an illegal action."""
    ph = tp.phase(states)
    v = chunked(teacher, states)
    out = {}
    for k in range(tp.K):
        rows = torch.nonzero(ph == k).reshape(-1)
        if rows.numel() == 0:
            continue
        n_act = tp.ids[k].shape[0]
        step = max(1, children // n_act)
        qs = []
        for s in range(0, rows.numel(), step):
            r = rows[s:s + step]
            kids = tp.step_all_phase(states[r], k)
            q = tp.costs[k][None, :] + teacher(kids.reshape(-1, kids.shape[-1])).reshape(r.numel(), n_act)
            legal = _legal(tp, states[r], k)
            if legal is not None:
                q = torch.where(legal, q, torch.full_like(q, float("inf")))
            qs.append(q)
        out[k] = (states[rows], v[rows], torch.cat(qs))
    return out


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, (s, v, q) in b.items():
        out[k] = (torch.cat([out[k][0], s]), torch.cat([out[k][1], v]), torch.cat([out[k][2], q])) if k in out else (s, v, q)
    return out


def search_states(tp, teacher, starts: list[torch.Tensor], keep: float, cap: int, width: int, max_steps: int,
                  time_limit: float, rung_keys: bool = False, budget: float | None = None) -> torch.Tensor:
    """States the teacher's own search values on the given start states (paired states)."""
    rec = Recorder(teacher, keep, cap, phase=tp.phase, n_phases=tp.K)
    for start in starts:
        try:
            phased_beam_search(tp, rec, start, width=width, weight=0.3, max_steps=max_steps,
                               deadline=time.time() + time_limit, rung_keys=rung_keys, budget=budget)
        except SearchTimeout:
            pass
    return rec.states()


@torch.no_grad()
def diagnostics(tp, tv, pools: dict, n_max: int, top: int = 8, children: bool = True, q_head: bool = True) -> dict:
    """Per phase, on held-out labelled states: the centred and absolute RMS of the student's Q against Q_T, the
    greedy regret and recall@``top``, for the Q head and (``children``) the student's V on every child. With a
    legality rule the measures are over each state's legal actions."""
    out = {}
    for k, (states, _v, qt_all) in pools.items():
        n = min(states.shape[0], n_max)
        s, qt = states[:n], qt_all[:n]
        legal = _legal(tp, s, k)
        tv.net.eval()
        heads = []
        if q_head:
            heads.append(("q_head", torch.cat([tv.q_values(s[i:i + 512], k)[0] for i in range(0, n, 512)])))
        if children:                                    # in chunks of parents: 2,000 x 192 children at once ran out
            qv = []                                     # of GPU memory beside the training pools
            for i in range(0, n, 256):
                kids = tp.step_all_phase(s[i:i + 256], k)
                qv.append(tp.costs[k][None, :] + tv.value(kids.reshape(-1, kids.shape[-1])).reshape(kids.shape[0], -1))
            heads.append(("v_children", torch.cat(qv)))
        best_t = qt.argmin(1)
        row = {"states": n, "actions": int(qt.shape[1])}
        for name, q in heads:
            if legal is None:
                centred = (q - q.mean(1, keepdim=True)) - (qt - qt.mean(1, keepdim=True))
                centred_rms = float(centred.pow(2).mean().sqrt())
                abs_rms = float((q - qt).pow(2).mean().sqrt())
            else:
                q = torch.where(legal, q, torch.full_like(q, float("inf")))
                m = legal.float()
                cnt = m.sum(1, keepdim=True).clamp(min=1)
                qz = torch.where(legal, q, torch.zeros_like(q))
                tz = torch.where(legal, qt, torch.zeros_like(qt))
                centred = torch.where(legal, (qz - qz.sum(1, keepdim=True) / cnt) - (tz - tz.sum(1, keepdim=True) / cnt),
                                      torch.zeros_like(q))
                centred_rms = float((centred.pow(2).sum() / m.sum()).sqrt())
                abs_rms = float((torch.where(legal, qz - tz, torch.zeros_like(q)).pow(2).sum() / m.sum()).sqrt())
            pick = q.argmin(1)
            regret = qt.gather(1, pick[:, None]).squeeze(1) - qt.min(1).values
            kk = min(top, q.shape[1])
            recall = (torch.topk(q, kk, dim=1, largest=False).indices == best_t[:, None]).any(1).float()
            row[name] = {"centred_rms": centred_rms, "abs_rms": abs_rms,
                         "regret": float(regret.mean()), f"recall@{top}": float(recall.mean())}
        out[int(k)] = row
    return out


class Paused(Exception):
    """The pause file was found: the run saves and exits, to continue when started again."""


def run_searches(name: str, tp, value_fn, child_score, rerank: int, cases: list[np.ndarray],
                 check: Callable[[np.ndarray, list[int]], int], width: int, max_steps: int, time_limit: float,
                 rung_keys: bool = False, budget: float | None = None, rows: list | None = None, save=None,
                 pause=None, metric: str = "moves") -> dict:
    """Search every visible start state of ``cases`` with ``value_fn`` (and ``child_score`` / ``rerank``, as
    ``phased_beam_search``). ``check(vis, actions)`` verifies a solution on the puzzle's own simulator (raising if it
    does not solve it) and returns its length. ``rows`` holds the states already searched (resumed); ``save(rows)``
    is called after each new one, and ``pause()`` before it, which raises ``Paused`` when the run is to stop."""
    rows = list(rows or [])
    for vis in cases[len(rows):]:
        if pause is not None:
            pause()
        start = tp.pair_from_visible(vis)
        t0 = time.time()
        try:
            found = phased_beam_search(tp, value_fn, start, width=width, weight=0.3, max_steps=max_steps,
                                       deadline=t0 + time_limit, child_score=child_score, rerank=rerank,
                                       rung_keys=rung_keys, budget=budget)
        except SearchTimeout:
            found = None
        seconds = time.time() - t0
        if found is None:
            rows.append({"solved": False, "seconds": seconds})
            if save is not None:
                save(rows)
            continue
        acts, cost = found
        length = check(vis, list(acts))
        rows.append({"solved": True, "cost": float(cost), "length": int(length), "seconds": seconds})
        if save is not None:
            save(rows)
    ok = [r for r in rows if r["solved"]]
    res = {"name": name, "width": width, "rerank": rerank, "solved": len(ok), "n": len(rows),
           "mean_length": float(np.mean([r["length"] for r in ok])) if ok else None,
           "mean_cost": float(np.mean([r["cost"] for r in ok])) if ok else None,
           "seconds_per_state": float(np.mean([r["seconds"] for r in rows])) if rows else None, "rows": rows}
    log(f"  {name:22s} width {width:5d}: solved {res['solved']}/{res['n']}, mean {res['mean_length']} {metric}, "
        f"cost {res['mean_cost']}, {res['seconds_per_state'] or 0:.1f} s per state")
    return res
