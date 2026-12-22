"""Beam search on the whole puzzle, in which each state is expanded with its own phase's actions.

It is the search of ``deeprubik.pathfinding.beam`` (duplicates dropped by a 64-bit hash, children ranked by f = weight * g + h,
the ``width`` best kept, going on while a beam state could still beat the best solution found) with three differences:

* **Cheaper paths count.** A state already expanded is dropped only if it is not reached more cheaply now. Macros cost several
  moves and single moves one, so the first path to a state is often not the cheapest.
* **A share for the most advanced phase** (``ahead``). Ranked by f alone, a state that has just finished rung k carries h_{k+1}
  plus the later rungs' means, while the nearly finished states of rung k carry h_k plus rung k+1's mean; h_{k+1} of the state
  actually reached is above that mean about half the time, and then every such state is cut. On the 5x5x5 (rung 2's network:
  84 to 111 around a mean of 97.3) the teacher's own search failed 4 of 16 states that way at beam 1,024, circling in rung 1,
  while rung 1's network alone solved all of them. With an eighth of the beam reserved it solves 16 of 16, the Tangram Extreme
  teacher is unchanged (16/16, 87.94 steps), and with the exact value the toy ladder stays optimal on 30 of 30 states. Strict
  phase order also solves the 5x5x5 but is optimal on only 8 of those 30.
* **Rung keys** (``rung_keys``). Two states then count as the same when they agree on the slots of their phase and the phases
  before it, as in the ladder's search of that rung alone. Under the rung mask an early phase's actions cannot be chosen for the
  later rungs, and the beam otherwise fills up with copies of one position of that rung that differ only in later rungs.

With a ``child_score`` (a Q head) every child is still made, since stepping is cheap and keeps the goal test and the duplicate
rule exact, but it is ranked from one pass over its parents; ``rerank`` times the width survive and are ranked again by the
value network. A rerank of 1 is Q* search.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import torch

from deeprubik.base.env import INF, ValueFn
from deeprubik.base.levers import lever
from deeprubik.base.search import SearchSchedule, SearchTimeout
from deeprubik.factories import search_factory
from deeprubik.pathfinding.common import Best, Solution, Trail, cheapest_copy
from deeprubik.whole.env import PhasedDynamics

ChildScore = Callable[[torch.Tensor, int, torch.Tensor], torch.Tensor]        # (parents, phase, children) -> cost-to-go


@dataclass
class PhasedBeamConfig:
    """How a whole-puzzle network is searched."""
    width: int = lever(4096, "B", "states kept per step")
    weight: float = lever(0.3, "W", "weight on the cost so far in f = W * g + h: 0 is greedy, 1 trusts the values fully")
    rerank: int = lever(2, "R", "with a Q head: children kept by Q, in beam widths, and ranked again by V; 1 trusts Q alone")
    use_q: bool = lever(True, "q", "let the Q head pick the children when the network has one; noq values every child by V")
    ahead: float = lever(0.125, "ahead", "share of the beam kept for states of the most advanced phase; 0 ranks by f alone, 1 "
                                         "puts the most advanced phase first")
    rung_keys: bool = lever(False, "rk", "count states as the same when they agree on their phase's slots and the earlier ones")
    budget: float | None = lever(None, "bud", "most children per kept state and step, so a phase with many actions keeps fewer "
                                              "states and every step takes about as long")
    widen: int = lever(8, "x", "factor on the width when a beam finds nothing")
    max_width: int = lever(32768, "max", "widest beam tried")


class _Pool(NamedTuple):
    """States of the next beam: one copy each, in increasing order of key."""
    states: torch.Tensor
    g: torch.Tensor
    parents: torch.Tensor
    actions: torch.Tensor
    keys: torch.Tensor
    f: torch.Tensor

    def take(self, index: torch.Tensor) -> _Pool:
        return _Pool(*(column[index] for column in self))

    def by_key(self, chosen: torch.Tensor) -> _Pool:
        """The chosen rows, back in order of key."""
        return self.take(chosen[torch.argsort(self.keys[chosen])])


def _order(f: torch.Tensor, phase: torch.Tensor | None, reserved: int) -> torch.Tensor:
    """The order a beam keeps its states in: least f first. With ``phase``, the ``reserved`` best states of the most advanced
    phase come before the rest; with none reserved, strictly the most advanced phase first."""
    order = torch.argsort(f)
    if phase is None:
        return order
    if reserved <= 0:
        return order[torch.argsort(phase[order], descending=True, stable=True)]
    top = phase[order] == phase.max()
    ahead = torch.zeros_like(top)
    ahead[torch.nonzero(top).reshape(-1)[:reserved]] = True
    return torch.cat([order[ahead], order[~ahead]])


def rung_key(env: PhasedDynamics) -> Callable[[torch.Tensor], torch.Tensor]:
    """A hash of a state's own phase and the phases before it. In the last phase, and at the goal, the state's full hash."""
    n = env.n_slots
    stops = torch.tensor([stop for _start, stop in env.ranges] + [n], device=env.device)
    slot = torch.arange(n, device=env.device)
    random = torch.randint(1, 2**62, (n,), dtype=torch.int64, generator=torch.Generator().manual_seed(20261128)).to(env.device)

    def key(states: torch.Tensor) -> torch.Tensor:
        phase = env.phase(states)
        own = states[:, :n]
        seen = slot[None, :] < stops[phase][:, None]
        part = (torch.where(seen, own, torch.zeros_like(own)).long() * random).sum(-1)
        return torch.where(phase >= env.K - 1, env.hash(states), part)

    return key


class _Search:
    def __init__(self, env: PhasedDynamics, value_fn: ValueFn, width: int, weight: float, child_score: ChildScore | None,
                 rerank: int, ahead: float, rung_keys: bool, budget: float | None, expand_children: int,
                 stats: dict[str, Any] | None) -> None:
        self.env, self.value_fn, self.child_score = env, value_fn, child_score
        self.width, self.weight, self.rerank, self.ahead = width, weight, max(1, rerank), ahead
        self.rung_keys, self.budget, self.expand_children, self.stats = rung_keys, budget, expand_children, stats
        self.key = rung_key(env) if rung_keys else env.hash
        self.best = Best()
        self.prefix: tuple[int, ...] = ()                        # the words of the phase the start is in
        self.words: list[tuple[int, ...]] = [()]                 # every entry word met, and the number of each
        self.word_number: dict[tuple[int, ...], int] = {(): 0}
        if stats is not None:
            stats.update(steps=0, first_solution_step=None, children=0, valued=0, value_seconds=0.0, per_step=[])

    def run(self, start: torch.Tensor, max_steps: int, deadline: float | None,
            on_beam: Callable[[torch.Tensor], None] | None) -> Solution | None:
        env, best = self.env, self.best
        beam = start.to(env.device).reshape(1, -1)
        if bool(env.is_goal(beam)[0]):
            return Solution([], 0.0)
        g = torch.zeros(1, device=env.device)
        first = env.entering(beam, -1)
        if first is not None:
            beam, g = first.states, first.cost
            self.prefix = first.words[int(first.word[0])]
            if not bool(torch.isfinite(g[0])):
                return None                                      # its phase's actions cannot solve it, nor its entry words
            if bool(env.is_goal(beam)[0]):
                return Solution(list(self.prefix), float(g[0]))
        self.seen, self.seen_g = self.key(beam), g.clone()     # every state expanded, and the least it was expanded at
        trail = Trail()
        cheapest = float(env.costs.min())
        for step in range(max_steps):
            if deadline is not None and time.time() > deadline:
                if best.found:
                    break
                raise SearchTimeout
            pool = self._step(beam, g, step)
            if pool is None:
                break
            pool = self._cut(pool)
            beam, g = pool.states, pool.g
            if on_beam is not None:
                on_beam(beam)
            trail.add(pool.parents, pool.actions)
            seen, seen_g = torch.cat([self.seen, pool.keys]), torch.cat([self.seen_g, g])
            once = cheapest_copy(seen, seen_g)
            self.seen, self.seen_g = seen[once], seen_g[once]
            if best.found and float(g.min()) + cheapest >= best.cost:
                break
        return self._written_out(best.solution(trail))

    def _written_out(self, found: Solution | None) -> Solution | None:
        """The solution with the words of the phases it entered, which ``_children`` hides in the number of an action."""
        if found is None or not self.env.wp.entries:
            return found
        moves = list(self.prefix)
        for code in found.moves:
            word, action = divmod(code, self.env.n_actions)
            moves += [action, *self.words[word]]
        return Solution(moves, found.cost)

    def _entered(self, kids: torch.Tensor, k: int, g: torch.Tensor, actions: torch.Tensor,
                 h: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Children of phase k after the words their new phases start with. A Q head counts those words in its value."""
        entered = self.env.entering(kids, k)
        if entered is None:
            return kids, g, actions, h
        number = torch.tensor([self._number(w) for w in entered.words], device=kids.device)
        return (entered.states, g + entered.cost, actions + self.env.n_actions * number[entered.word],
                None if h is None else h - entered.cost.nan_to_num(posinf=0.0))

    def _number(self, word: tuple[int, ...]) -> int:
        if word not in self.word_number:
            self.word_number[word] = len(self.words)
            self.words.append(word)
        return self.word_number[word]

    def _step(self, beam: torch.Tensor, g: torch.Tensor, step: int) -> _Pool | None:
        """The best children of the beam. They are gathered chunk by chunk in a pool of bounded size, so memory does not grow
        with the beam width times the number of actions."""
        env, began = self.env, time.time()
        phase = env.phase(beam)
        pool, made = None, 0
        for k in torch.unique(phase).tolist():
            if k >= env.K:
                continue
            rows = torch.nonzero(phase == k).reshape(-1)
            n_act = env.phase_actions[k].shape[0]
            for part in rows.split(max(1, self.expand_children // n_act)):
                made += part.shape[0] * n_act
                new = self._children(beam[part], g[part], part, k, step, pool)
                if new is not None:
                    pool = self._merge(pool, new)
        if self.stats is not None:
            self.stats["steps"] = step + 1
            self.stats["children"] += made
            self.stats["per_step"].append((step, int(phase.min()), int(phase.max()), made, round(time.time() - began, 3)))
        return pool

    def _children(self, parents: torch.Tensor, parent_g: torch.Tensor, rows: torch.Tensor, k: int, step: int,
                  pool: _Pool | None) -> _Pool | None:
        """The children of beam states ``rows``, all in phase k, that are worth keeping, with their f."""
        env = self.env
        n, n_act = parents.shape[0], env.phase_actions[k].shape[0]
        kids = env.children(parents, k).reshape(n * n_act, -1)
        g = (parent_g[:, None] + env.phase_costs[k][None, :]).reshape(-1)
        legal = env.legal(parents, k)
        if legal is not None:                                     # a blocked child costs infinitely much: never kept
            g = torch.where(legal.reshape(-1), g, torch.full_like(g, INF))
        came_from, actions = rows.repeat_interleave(n_act), env.phase_actions[k].repeat(n)
        h = None
        if self.child_score is not None:
            score = self.child_score
            h = self._valued(n, lambda: score(parents, k, kids).reshape(-1))
        kids, g, actions, h = self._entered(kids, k, g, actions, h)
        solved = env.is_goal(kids)
        if legal is not None:
            solved &= legal.reshape(-1)
        known = self.best.found
        self.best.offer(step, solved, g, came_from, actions)
        if self.stats is not None and self.best.found and not known:
            self.stats["first_solution_step"] = step

        def keep(index: torch.Tensor) -> None:
            nonlocal kids, g, came_from, actions, h
            kids, g, came_from, actions = kids[index], g[index], came_from[index], actions[index]
            h = None if h is None else h[index]

        keep(~solved & (g < self.best.cost))
        if kids.shape[0] == 0:
            return None
        keys = self.key(kids)
        once = cheapest_copy(env.hash(kids) if self.rung_keys else keys, g)
        keep(once)
        keys = keys[once]
        fresh = self._cheaper(keys, g, self.seen, self.seen_g)
        if pool is not None and not self.rung_keys:               # with rung keys the merge keeps the least f instead
            fresh &= self._cheaper(keys, g, pool.keys, pool.g)
        keep(fresh)
        if kids.shape[0] == 0:
            return None
        if h is None:
            h = self._valued(kids.shape[0], lambda: self.value_fn(kids).reshape(-1))
        return _Pool(kids, g, came_from, actions, keys[fresh], self.weight * g + h)

    @staticmethod
    def _cheaper(keys: torch.Tensor, g: torch.Tensor, known: torch.Tensor, known_g: torch.Tensor) -> torch.Tensor:
        """Which states are not among the ``known`` ones (sorted), or are reached at less cost now."""
        at = torch.searchsorted(known, keys).clamp_(max=known.shape[0] - 1)
        return (known[at] != keys) | (g < known_g[at])

    def _merge(self, pool: _Pool | None, new: _Pool) -> _Pool:
        """One copy per key, the cheapest (with rung keys the one valued best, since its later rungs' slots differ), and at
        most ``rerank`` beam widths of them."""
        if pool is not None or self.rung_keys:
            both = new if pool is None else _Pool(*(torch.cat(columns) for columns in zip(pool, new)))
            new = both.take(cheapest_copy(both.keys, both.f if self.rung_keys else both.g))
        most = self.width * self.rerank if self.child_score is not None else self.width
        if new.states.shape[0] > most:
            new = new.by_key(self._ranked(new, most)[:most])
        return new

    def _cut(self, pool: _Pool) -> _Pool:
        """The pool as the next beam: ranked again by V after a Q head, and within the budget of children."""
        if self.child_score is not None and self.rerank > 1 and pool.states.shape[0] > self.width:
            pool = pool._replace(f=self.weight * pool.g + self.value_fn(pool.states).reshape(-1))
            pool = pool.by_key(self._ranked(pool, self.width)[:self.width])
        if self.budget is not None:
            env = self.env
            children = torch.tensor([a.shape[0] for a in env.phase_actions] + [0], device=env.device)
            order = self._ranked(pool, self.width)
            within = order[torch.cumsum(children[env.phase(pool.states[order])], 0) <= self.width * self.budget]
            pool = pool.take(within if within.numel() else order[:1])
        return pool

    def _ranked(self, pool: _Pool, size: int) -> torch.Tensor:
        if self.ahead <= 0:
            return _order(pool.f, None, 0)
        reserved = 0 if self.ahead >= 1 else max(1, int(round(self.ahead * size)))
        return _order(pool.f, self.env.phase(pool.states), reserved)

    def _valued(self, n: int, values: Callable[[], torch.Tensor]) -> torch.Tensor:
        """``values()``, timed when statistics are asked for (synchronised with the GPU, so only for profiling)."""
        if self.stats is None:
            return values()
        cuda = self.env.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.env.device)
        began = time.time()
        out = values()
        if cuda:
            torch.cuda.synchronize(self.env.device)
        self.stats["value_seconds"] += time.time() - began
        self.stats["valued"] += n
        return out


@torch.no_grad()
def phased_beam_search(env: PhasedDynamics, value_fn: ValueFn, start: torch.Tensor, width: int = 4096, max_steps: int = 400,
                       weight: float = 0.3, deadline: float | None = None, child_score: ChildScore | None = None,
                       rerank: int = 1, ahead: float = 0.125, rung_keys: bool = False, budget: float | None = None,
                       expand_children: int = 1 << 21, on_beam: Callable[[torch.Tensor], None] | None = None,
                       stats: dict[str, Any] | None = None) -> Solution | None:
    """Global action ids from ``start`` to the goal and their cost, or None (module docstring; the levers are
    ``PhasedBeamConfig``'s). Raises ``SearchTimeout`` when ``deadline`` passes before any solution is found.

    ``on_beam`` is given every beam the search keeps (for training on them). ``stats`` is filled with the steps, the step of the
    first solution, the children made and valued, and the time spent valuing them."""
    search = _Search(env, value_fn, width, weight, child_score, rerank, ahead, rung_keys, budget, expand_children, stats)
    return search.run(start, max_steps, deadline, on_beam)


def search_once(env: PhasedDynamics, value_fn: ValueFn, start: torch.Tensor, cfg: PhasedBeamConfig, max_steps: int,
                deadline: float | None = None, child_score: ChildScore | None = None,
                on_beam: Callable[[torch.Tensor], None] | None = None) -> Solution | None:
    """One beam with these levers, never widened."""
    return phased_beam_search(env, value_fn, start, width=cfg.width, max_steps=max_steps, weight=cfg.weight, deadline=deadline,
                              child_score=child_score if cfg.use_q else None, rerank=cfg.rerank, ahead=cfg.ahead,
                              rung_keys=cfg.rung_keys, budget=cfg.budget, on_beam=on_beam)


@search_factory.register("beam_phased", PhasedBeamConfig, "beam search over a whole puzzle, each state using its phase's actions")
class PhasedBeamSearch:
    def __init__(self, cfg: PhasedBeamConfig | None = None) -> None:
        self.cfg = cfg or PhasedBeamConfig()

    def solve(self, guide: Any, start: torch.Tensor, max_steps: int, width: int | None = None, weight: float | None = None,
              deadline: float | None = None, schedule: SearchSchedule | None = None) -> Solution | None:
        """The first solution of ``schedule``'s beams; by default ``width`` (or this search's own) and its widenings. ``guide``
        is a whole-puzzle network: its ``env``, its ``value`` and, if it has a Q head, its ``child_score``."""
        cfg = self.cfg
        if schedule is None:
            schedule = SearchSchedule.standard(cfg.width if width is None else width, cfg.weight if weight is None else weight,
                                               cfg.max_width, widen=cfg.widen)
        for w, wt in schedule.attempts:
            found = search_once(guide.env, guide.value, start, replace(cfg, width=w, weight=wt), max_steps, deadline,
                                getattr(guide, "child_score", None))
            if found is not None:
                return found
        return None
