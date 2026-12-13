"""A teacher for one network over the whole puzzle, made from a finished ladder (docs/one_network.md, "Distilled").

For a whole state in phase k (its first unsolved rung) the teacher's value is what the ladder's own rung-k heuristic
gives it, plus the mean of each later rung's heuristic over states in which that rung is mixed:

    V_T(s) = h_k(s_k) + sum over j > k of m_j

- h_k is exact where rung k has a coset table (its Dijkstra cost-to-go, core/coset_table.py), and the rung's
  trained value network (core/davi.py) otherwise.
- m_j is measured on states whose rung j was mixed by a long walk of its own actions, the way the earlier rungs'
  solutions leave it. It is not the ladder's mean cost: the Maltese ring network's values run to about 133 where
  the ring costs about 247 (docs/one_network.md), and with m_j V_T has no step at a rung boundary on average.

The tables are only used for training: a network fitted to V_T solves with no table (``scripts/distil_whole.py``).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from core.ladder import Ladder
from core.quotient import TorchQuotient
from core.whole import PhaseSampler, TorchWhole


class LadderTeacher:
    """V_T of whole states (module docstring), on the GPU. ``sampler`` measures the m_j once."""

    def __init__(self, ladder: Ladder, tw: TorchWhole, sampler: PhaseSampler, n_mixed: int = 20_000,
                 chunk: int = 1 << 18, log: Callable[[str], None] | None = None) -> None:
        log = log or (lambda _m: None)
        if len(ladder.rungs) != tw.K:
            raise ValueError("the ladder and the whole puzzle have different rungs")
        self.tw, self.chunk = tw, chunk
        self.kinds: list[str] = []
        self._parts: list[tuple] = []
        for rung in ladder.rungs:
            if rung.table is not None:
                keys = rung.table.keys
                if len(keys) and int(keys.max()) >= 2**63:
                    raise ValueError(f"rung {rung.spec.name}: table keys do not fit in 63 bits")
                tq = TorchQuotient(rung.quotient, str(tw.device))
                self._parts.append((tq, torch.as_tensor(keys.astype(np.int64), device=tw.device),
                                    torch.as_tensor(rung.table.dist.astype(np.float32), device=tw.device)))
                self.kinds.append("table")
            elif rung.heuristic is not None:
                self._parts.append((rung.heuristic,))
                self.kinds.append("network")
            else:
                raise ValueError(f"rung {rung.spec.name} has neither a table nor a trained value network")
        self._misses = torch.zeros((), dtype=torch.int64, device=tw.device)    # read through ``misses``
        cfg = sampler.cfg
        mixed = []
        for k in range(tw.K):
            x = sampler.walk(tw.tq.goal_batch(n_mixed), k,
                             torch.full((n_mixed,), cfg.mix_walks[k], device=tw.device))
            mixed.append(float(self.rung_value(k, x).mean()))
        self.set_mixed(mixed)
        log("teacher: " + ", ".join(f"{p.name} {kind} (mixed {mj:.1f})"
                                    for p, kind, mj in zip(tw.wp.phases, self.kinds, self.mixed)))

    SELECT_ALL = 1 << 16     # up to this many states, ``value`` values every rung on every state (no wait, below)

    @property
    def misses(self) -> int:
        """Table lookups that found no row (a state outside the rung's table). Counted on the GPU and read only here, so
        that valuing states never makes the CPU wait for the GPU."""
        return int(self._misses)

    @misses.setter
    def misses(self, n: int) -> None:
        self._misses = torch.full((), int(n), dtype=torch.int64, device=self.tw.device)

    def set_mixed(self, mixed) -> None:
        """Use these m_j (e.g. a resumed run's own, so its targets do not move by the sampling noise)."""
        self.mixed = [float(x) for x in mixed]
        m = torch.tensor(self.mixed, dtype=torch.float32, device=self.tw.device)
        self.tail = torch.flip(torch.cumsum(torch.flip(m, [0]), 0), [0]) - m          # sum of m_j over j > k

    @torch.no_grad()
    def rung_value(self, k: int, states: torch.Tensor, count: torch.Tensor | None = None) -> torch.Tensor:
        """h_k of whole states (N, >= S), from rung k's slots; 0 where rung k is solved. ``count`` (N,) bool: only
        those states' table misses are counted (the others are valued but not used)."""
        a, b = self.tw.ranges[k]
        x = states[:, a:b].contiguous()
        out = []
        for i in range(0, x.shape[0], self.chunk):
            part = x[i:i + self.chunk]
            if self.kinds[k] == "table":
                tq, keys, dist = self._parts[k]
                key = tq.pack(part)
                pos = torch.searchsorted(keys, key).clamp_(max=keys.shape[0] - 1)
                found = keys[pos] == key
                miss = ~found if count is None else ~found & count[i:i + self.chunk]
                self._misses += miss.sum()
                out.append(torch.where(found, dist[pos], dist.max()))
            else:
                out.append(self._parts[k][0].value(part).float())
        return torch.cat(out) if out else torch.empty(0, device=states.device)

    @torch.no_grad()
    def value(self, states: torch.Tensor) -> torch.Tensor:
        """V_T of whole states (N, >= S): 0 at the goal."""
        s = states[:, :self.tw.n_slots]
        ph = self.tw.phase(s)
        out = torch.zeros(s.shape[0], dtype=torch.float32, device=s.device)
        if s.shape[0] <= self.SELECT_ALL:
            # A training batch: every rung's value on every state, each state keeping its own rung's. The same values
            # as below, without finding each phase's rows first, which makes the CPU wait for the GPU once a phase
            # (2026-12-08: 28 waits in each step of the multi-puzzle student). The extra work is small at this size.
            for k in range(self.tw.K):
                here = ph == k
                out = torch.where(here, self.rung_value(k, s, here) + self.tail[k], out)
            return out
        for k in range(self.tw.K):
            rows = torch.nonzero(ph == k).reshape(-1)
            if rows.numel():
                out[rows] = self.rung_value(k, s[rows]) + self.tail[k]
        return out

    @torch.no_grad()
    def child_values(self, parents: torch.Tensor, k: int, chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
        """For parents in phase k: their children (n, A_k, S) and cost + V_T(child) (n, A_k)."""
        kids, q = [], []
        cost = self.tw.costs[k][None, :]
        for i in range(0, parents.shape[0], chunk):
            c = self.tw.step_all_phase(parents[i:i + chunk, :self.tw.n_slots], k)
            kids.append(c)
            q.append(cost + self.value(c.reshape(-1, c.shape[-1])).reshape(c.shape[0], -1))
        n_act = self.tw.ids[k].shape[0]
        if not kids:
            return (torch.empty((0, n_act, self.tw.n_slots), dtype=torch.uint8, device=parents.device),
                    torch.empty((0, n_act), device=parents.device))
        return torch.cat(kids), torch.cat(q)
