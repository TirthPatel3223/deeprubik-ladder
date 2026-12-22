"""The searches a user can name, with their levers: ``beam.4096B_0.3W`` and ``beam_q.1024B_4R``.

A search object holds its settings only. ``solve`` runs it for a trained heuristic (``deeprubik.heuristics``) from one
state, trying wider beams when a narrower one finds nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from deeprubik.base.env import Env
from deeprubik.base.levers import lever
from deeprubik.base.search import SearchSchedule, SearchTimeout
from deeprubik.factories import search_factory
from deeprubik.pathfinding.beam import beam_search, q_beam_search
from deeprubik.pathfinding.common import Solution


class Guide(Protocol):
    """What a value search asks of a heuristic: its environment and its values."""
    env: Env

    def value(self, states: torch.Tensor) -> torch.Tensor: ...


class QGuide(Guide, Protocol):
    """What a Q search asks: V and every action's Q from one evaluation."""

    def qv(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class BeamConfig:
    """How a value network is searched: solution length and reliability against time."""
    width: int = lever(4096, "B", "states kept per step. Wider beams find shorter solutions and fail less; time grows "
                                  "with the width")
    weight: float = lever(0.3, "W", "weight on the cost so far in f = W * g + h: 0 is greedy, 1 trusts the values fully")
    first: int = lever(0, "first", "a quick try with this beam before the full width, whose solution is kept however long it is: "
                                   "faster, but solutions can be several times longer; 0 is off")
    widen: int = lever(8, "x", "factor on the width each time a beam finds nothing")
    max_width: int = lever(32768, "max", "widest beam tried")

    def schedule(self) -> SearchSchedule:
        """The beams to try in turn: ``first``, then ``width`` and its widenings."""
        attempts = SearchSchedule.standard(self.width, self.weight, self.max_width, widen=self.widen).attempts
        if 0 < self.first < self.width:
            attempts = ((self.first, self.weight), *attempts)
        return SearchSchedule(attempts)


@search_factory.register("beam", BeamConfig, "beam search that values every child with V")
class BeamSearch:
    def __init__(self, cfg: BeamConfig | None = None) -> None:
        self.cfg = cfg or BeamConfig()

    def once(self, guide: Guide, start: torch.Tensor, max_steps: int, width: int, weight: float,
             deadline: float | None = None) -> Solution | None:
        """One beam of one width, without widening: how a test measures a network."""
        return beam_search(guide.env, guide.value, start, width=width, max_steps=max_steps, weight=weight, deadline=deadline)

    def solve(self, guide: Guide, start: torch.Tensor, max_steps: int, width: int | None = None,
              weight: float | None = None, deadline: float | None = None,
              schedule: SearchSchedule | None = None) -> Solution | None:
        """The first solution of ``schedule``'s beams; by default this search's own, or ``width`` and its widenings."""
        weight = self.cfg.weight if weight is None else weight
        if schedule is None:
            if width is None:
                schedule = SearchSchedule(tuple((w, weight) for w, _ in self.cfg.schedule().attempts))
            else:
                schedule = SearchSchedule.standard(width, weight, self.cfg.max_width, widen=self.cfg.widen)
        for w, wt in schedule.attempts:
            found = self.once(guide, start, max_steps, w, wt, deadline)
            if found is not None:
                return found
        return None


@dataclass
class QBeamConfig:
    """How a Q-and-V network is searched."""
    width: int = lever(1024, "B", "states kept per step")
    weight: float = lever(0.3, "W", "weight on the cost so far in f = W * g + h: 0 is greedy, 1 trusts the values fully")
    rerank: int = lever(4, "R", "children made per step, in beam widths, and ranked again by V: 1 trusts Q alone, more "
                                "repairs what Q ranks wrongly among siblings")
    widen: int = lever(4, "x", "factor on the width when the first beam finds nothing")
    recheck: float | None = lever(None, "rc", "search again with a 4 times longer shortlist when a solution costs more "
                                              "than this many times V(start), and keep the cheaper")


@search_factory.register("beam_q", QBeamConfig, "beam search that makes only the children Q ranks best (Q* search)")
class QBeamSearch:
    def __init__(self, cfg: QBeamConfig | None = None) -> None:
        self.cfg = cfg or QBeamConfig()
        self.recheck_log: list[tuple[float, float, float]] = []       # (V(start), first cost, cost kept)

    def once(self, guide: QGuide, start: torch.Tensor, max_steps: int, width: int, weight: float,
             deadline: float | None = None) -> Solution | None:
        """One beam of one width, without widening: how a test measures a network."""
        return q_beam_search(guide.env, guide.qv, start, width=width, max_steps=max_steps, weight=weight,
                             rerank=self.cfg.rerank, deadline=deadline)

    def solve(self, guide: QGuide, start: torch.Tensor, max_steps: int, width: int | None = None,
              weight: float | None = None, deadline: float | None = None,
              schedule: SearchSchedule | None = None) -> Solution | None:
        """``width`` (this search's own by default), then ``widen`` times it. A ladder's ``schedule`` is written for value
        searches, which need far wider beams, and is not used."""
        cfg = self.cfg
        width = cfg.width if width is None else width
        weight = cfg.weight if weight is None else weight
        for w in (width, cfg.widen * width):
            found = self.once(guide, start, max_steps, w, weight, deadline)
            if found is not None:
                return self._second_opinion(guide, start, found, w, weight, max_steps, deadline)
        return None

    def _second_opinion(self, guide: QGuide, start: torch.Tensor, found: Solution, width: int, weight: float,
                        max_steps: int, deadline: float | None) -> Solution:
        if self.cfg.recheck is None:
            return found
        expected = float(guide.value(start.reshape(1, -1))[0])
        kept = found
        if found.cost > self.cfg.recheck * expected:
            try:
                again = q_beam_search(guide.env, guide.qv, start, width=width, max_steps=max_steps, weight=weight,
                                      rerank=4 * self.cfg.rerank, deadline=deadline)
            except SearchTimeout:
                again = None
            if again is not None and again.cost < found.cost:
                kept = again
        self.recheck_log.append((expected, found.cost, kept.cost))
        return kept
