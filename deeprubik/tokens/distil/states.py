"""The states a student learns from, besides walks: those that searches go through.

A student is used in a search, and a search goes where walks do not: to states that the network driving it underrates. The
teacher's own search is one source (``search_states``). The student's is the other: the learner chooses the states and the
teacher labels them (DAgger), either the beams it keeps (``beam_states``) or also what it chose them from
(``frontier_states``, docs/search_distribution.md).
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

from deeprubik.base.env import ValueFn
from deeprubik.base.search import SearchTimeout
from deeprubik.tokens.env import PairedEnv
from deeprubik.tokens.tasks import DistilTask
from deeprubik.whole.env import PhasedDynamics
from deeprubik.whole.search import ChildScore, PhasedBeamConfig, search_once


class Labels(NamedTuple):
    """Labelled states of one phase."""
    states: torch.Tensor            # (n, W)
    v: torch.Tensor                 # (n,) the teacher's value
    q: torch.Tensor                 # (n, A_k) its value of every action, infinite for an impossible one


@torch.no_grad()
def label(env: PairedEnv, teacher: ValueFn, states: torch.Tensor, children: int = 1 << 21) -> dict[int, Labels]:
    """The teacher's values of states and of all their children, per phase; at most ``children`` are valued at once."""
    phase = env.phase(states)
    v = torch.cat([teacher(part) for part in states.split(1 << 18)])
    out = {}
    for k in range(env.K):
        rows = torch.nonzero(phase == k).reshape(-1)
        if rows.numel() == 0:
            continue
        n_act = env.phase_actions[k].shape[0]
        qs = []
        for some in rows.split(max(1, children // n_act)):
            kids = env.children(states[some], k)
            flat, entry = env.enter(kids.reshape(-1, kids.shape[-1]), k)
            q = env.phase_costs[k][None, :] + (teacher(flat) + entry).reshape(some.numel(), n_act)
            legal = env.legal(states[some], k)
            qs.append(q if legal is None else torch.where(legal, q, torch.full_like(q, float("inf"))))
        out[k] = Labels(states[rows], v[rows], torch.cat(qs))
    return out


class Recorder:
    """A value function that also keeps a random share of the states it is asked to value.

    The cap is per phase (``cap`` over the number of phases), so a search that values a million children a step in an early phase
    does not fill it before reaching the later ones. Within a phase the first states fill it, so the rest of that phase's search
    is never kept; with ``uniform`` the kept states are a uniform sample of all the phase's states that passed ``keep``."""

    def __init__(self, value: ValueFn, env: PhasedDynamics, keep: float, cap: int, uniform: bool = False) -> None:
        self.value, self.env, self.keep, self.uniform = value, env, keep, uniform
        self.each = max(1, cap // max(1, env.K))
        self.rows: dict[int, list[torch.Tensor]] = {}
        self.keys: dict[int, list[torch.Tensor]] = {}
        self.count: dict[int, int] = {}

    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        if states.shape[0]:
            pick = torch.rand(states.shape[0], device=states.device) < self.keep
            if bool(pick.any()):
                kept = states[pick]
                phase = self.env.phase(kept)
                for k in torch.unique(phase).tolist():
                    self._add(k, kept[phase == k])
        return self.value(states)

    def _add(self, k: int, states: torch.Tensor) -> None:
        if not self.uniform:
            states = states[:max(0, self.each - self.count.get(k, 0))]
            if not states.shape[0]:
                return
        self.rows.setdefault(k, []).append(states.clone())
        self.count[k] = self.count.get(k, 0) + states.shape[0]
        if self.uniform:                                     # a random key each; the largest ``each`` keys stay
            self.keys.setdefault(k, []).append(torch.rand(states.shape[0], device=states.device))
            if self.count[k] > 2 * self.each:
                self._cut(k)

    def _cut(self, k: int) -> None:
        rows, keys = torch.cat(self.rows[k]), torch.cat(self.keys[k])
        if rows.shape[0] > self.each:
            top = torch.topk(keys, self.each).indices
            rows, keys = rows[top], keys[top]
        self.rows[k], self.keys[k], self.count[k] = [rows], [keys], rows.shape[0]

    def states(self) -> torch.Tensor:
        if self.uniform:
            for k in list(self.rows):
                self._cut(k)
        parts = [torch.cat(rows) for rows in self.rows.values() if rows]
        return torch.cat(parts) if parts else torch.empty(0)


def search_states(task: DistilTask, starts: Sequence[torch.Tensor], keep: float, cap: int, width: int = 4096,
                  even: bool = False) -> torch.Tensor:
    """States the teacher's own search values, starting from these.

    By default one recorder serves all the searches, and a phase's share of ``cap`` goes to the first states that arrive: on
    David's Gear all of it came from the first of 4 scrambles. ``even`` gives every search an equal share of ``cap``, sampled
    uniformly over the whole of that search."""
    env = task.env

    def run(recorder: Recorder, start: torch.Tensor) -> None:
        try:
            search_once(env, recorder, start, task.beam(width), task.max_steps, deadline=time.time() + task.time_limit)
        except SearchTimeout:
            pass

    if not even:
        recorder = Recorder(task.teacher, env, keep, cap)
        for start in starts:
            run(recorder, start)
        return recorder.states()
    parts = []
    for start in starts:
        recorder = Recorder(task.teacher, env, keep, cap // max(1, len(starts)), uniform=True)
        run(recorder, start)
        found = recorder.states()
        if found.numel():
            parts.append(found)
    return torch.cat(parts) if parts else torch.empty(0)


@dataclass
class SearchLog:
    """What a round of the student's searches did."""
    searched: int = 0
    solved: int = 0
    capped: int = 0                 # stopped by the limit of one search before solving
    seconds: float = 0.0


def _searches(env: PairedEnv, value: ValueFn, starts: Sequence[torch.Tensor], cfg: PhasedBeamConfig, max_steps: int,
              seconds: float, each: float | None, child_score: ChildScore | None,
              on_beam: Callable[[torch.Tensor], None]) -> SearchLog:
    """Search ``starts`` one after another until ``seconds`` are used, each for at most ``each`` seconds."""
    log, began = SearchLog(), time.time()
    for start in starts:
        now = time.time()
        if now - began >= seconds:
            break
        log.searched += 1
        deadline = began + seconds if each is None else min(began + seconds, now + each)
        try:
            log.solved += search_once(env, value, start, cfg, max_steps, deadline, child_score, on_beam) is not None
        except SearchTimeout:
            log.capped += 1
    log.seconds = time.time() - began
    return log


def beam_states(env: PairedEnv, value: ValueFn, starts: Sequence[torch.Tensor], cfg: PhasedBeamConfig, max_steps: int,
                seconds: float, cap: int, child_score: ChildScore | None = None) -> tuple[torch.Tensor, SearchLog]:
    """The states a beam search with ``value`` keeps: what a network's own search goes through. At most ``cap`` of them, sampled
    uniformly over everything kept."""
    beams: list[torch.Tensor] = []
    log = _searches(env, value, starts, cfg, max_steps, seconds, None, child_score, beams.append)
    states = torch.cat(beams) if beams else torch.empty(0)
    if states.numel() and states.shape[0] > cap:
        states = states[torch.randperm(states.shape[0], device=states.device)[:cap]]
    return states, log


class Frontier(NamedTuple):
    """What a search sees at every step."""
    kept: torch.Tensor              # random states of the beam it keeps
    free: torch.Tensor              # one random possible child of each, in the same order: the region it is choosing from
    short: torch.Tensor             # random states of each batch it values: with a Q head the shortlist, else every child

    def together(self) -> torch.Tensor:
        parts = [states for states in self if states.numel()]
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.uint8)


def random_children(env: PairedEnv, states: torch.Tensor, k: int) -> torch.Tensor:
    """One random possible child of each state of phase k, as a search goes on from it."""
    legal = env.legal(states, k)
    if legal is None:
        action = torch.randint(0, env.phase_actions[k].shape[0], (states.shape[0],), device=states.device)
    else:
        action = torch.multinomial(legal.float(), 1).reshape(-1)
    return env.enter(env.step(states, env.phase_actions[k][action]), k)[0]


def frontier_states(env: PairedEnv, value: ValueFn, starts: Sequence[torch.Tensor], cfg: PhasedBeamConfig, max_steps: int,
                    seconds: float, per_search: float, per_step: int,
                    child_score: ChildScore | None = None) -> tuple[Frontier, SearchLog]:
    """``per_step`` states of each kind at every step of every search."""
    kept: list[torch.Tensor] = []
    free: list[torch.Tensor] = []
    short: list[torch.Tensor] = []

    def some(states: torch.Tensor) -> torch.Tensor:
        return states[torch.randperm(states.shape[0], device=states.device)[:per_step]]

    def valued(states: torch.Tensor) -> torch.Tensor:
        if states.shape[0]:
            short.append(some(states).clone())
        return value(states)

    def beam(states: torch.Tensor) -> None:
        chosen = some(states)
        chosen = chosen[~env.is_goal(chosen)]
        phase = env.phase(chosen)
        for k in torch.unique(phase).tolist():
            rows = chosen[phase == k]
            children = random_children(env, rows, k)
            kept.append(rows.clone())
            free.append(children)

    log = _searches(env, valued, starts, cfg, max_steps, seconds, per_search, child_score, beam)
    empty = torch.empty(0, dtype=torch.uint8)
    return Frontier(*(torch.cat(parts) if parts else empty for parts in (kept, free, short))), log
