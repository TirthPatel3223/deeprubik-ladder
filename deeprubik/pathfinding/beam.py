"""Beam search over an ``Env``, guided by a value network or by a Q-and-V network.

One step expands every state of the beam, drops duplicates and states already expanded, scores the children by
f = weight * g + h (g the cost so far, h the network's cost-to-go) and keeps the ``width`` best. Action costs differ, so
the first goal found need not be the cheapest: the search goes on while a beam state could still beat it.

The two guides differ in which children are made at all:

* ``beam_search`` makes and values every child: ``width * A`` network evaluations a step.
* ``q_beam_search`` runs the network once per beam state. Its Q outputs score every (state, action) pair, only the
  ``width * rerank`` best pairs are made into children, and with ``rerank`` > 1 those are valued by V and cut to
  ``width``. That is DeepCubeA's Q* search (Agostinelli et al. 2024): on a rung with 192 macros about 40 times fewer
  evaluations. Re-ranking repairs most of what a Q network gets wrong about siblings.

A search given a ``deadline`` (a ``time.time()`` value) returns the best solution it has when the deadline passes, or
raises ``SearchTimeout`` if it has none, so callers can tell "out of time" from "searched and found nothing" (None).
"""
from __future__ import annotations

import time
from collections.abc import Callable

import torch

from deeprubik.base.env import Env, QVFn, ValueFn
from deeprubik.base.search import SearchTimeout
from deeprubik.pathfinding.common import INF, Best, Expanded, Solution, Trail, cheapest_copy, lowest


class _Children:
    """The children a step goes on with, column by column."""

    def __init__(self, states: torch.Tensor, g: torch.Tensor, parents: torch.Tensor, moves: torch.Tensor,
                 score: torch.Tensor | None = None) -> None:
        self.states, self.g, self.parents, self.moves, self.score = states, g, parents, moves, score

    def __len__(self) -> int:
        return self.states.shape[0]

    def take(self, index: torch.Tensor) -> "_Children":
        return _Children(self.states[index], self.g[index], self.parents[index], self.moves[index],
                         None if self.score is None else self.score[index])


@torch.no_grad()
def beam_search(env: Env, value_fn: ValueFn, start: torch.Tensor, width: int = 4096, max_steps: int = 200,
                weight: float = 1.0, deadline: float | None = None,
                on_beam: Callable[[torch.Tensor], None] | None = None) -> Solution | None:
    """Search from ``start`` (S,) to a goal, valuing every child. ``on_beam`` is given every beam that is expanded."""
    def children(beam: torch.Tensor, g: torch.Tensor, step: int, best: Best) -> _Children:
        parts = []
        for s in range(0, beam.shape[0], env.expand_chunk):
            kids = env.expand(beam[s:s + env.expand_chunk])
            parents, moves = kids.parents() + s, kids.move_ids()
            kid_g = g[parents] + kids.child_costs()
            open_ = _set_goals_aside(env, kids.states, kid_g, parents, moves, step, best)
            keep = open_ & (kid_g < best.cost)                       # a dearer child cannot improve on the best
            parts.append(_Children(kids.states[keep], kid_g[keep], parents[keep], moves[keep]))
        return _Children(*(torch.cat([getattr(p, name) for p in parts]) for name in ("states", "g", "parents", "moves")))

    def score(kids: _Children) -> torch.Tensor:
        return weight * kids.g + value_fn(kids.states).reshape(-1)

    return _search(env, start, width, max_steps, deadline, children, score, on_beam)


@torch.no_grad()
def q_beam_search(env: Env, qv_fn: QVFn, start: torch.Tensor, width: int = 1024, max_steps: int = 200,
                  weight: float = 0.3, rerank: int = 1, deadline: float | None = None,
                  on_beam: Callable[[torch.Tensor], None] | None = None, stats: dict | None = None) -> Solution | None:
    """Search from ``start`` (S,) to a goal, making only the children Q ranks best. ``stats["valued"]`` counts the
    states given to the network."""
    costs = env.costs
    n_act = env.n_actions
    valued = 0

    def children(beam: torch.Tensor, g: torch.Tensor, step: int, best: Best) -> _Children:
        nonlocal valued
        _v, q = qv_fn(beam)                                                      # (b, A)
        valued += beam.shape[0]
        kid_g = g[:, None] + costs[None, :]
        f = weight * kid_g + (q - costs[None, :]).clamp_(min=0)                   # the child's f, before it is made
        f = torch.where(kid_g < best.cost, f, torch.full_like(f, INF))
        moves = env.moves(beam)
        if moves is not None:
            f = torch.where(moves >= 0, f, torch.full_like(f, INF))
        f = f.reshape(-1)
        k = min(f.shape[0], width * max(1, rerank) + width // 4)                  # a few extra: some are duplicates
        top = torch.topk(f, k, largest=False)
        pairs = top.indices[torch.isfinite(top.values)]
        parents = torch.div(pairs, n_act, rounding_mode="floor")
        made = pairs - parents * n_act if moves is None else moves.reshape(-1)[pairs]
        states, pair_g = env.step(beam[parents], made), kid_g.reshape(-1)[pairs]
        open_ = _set_goals_aside(env, states, pair_g, parents, made, step, best)
        return _Children(states[open_], pair_g[open_], parents[open_], made[open_], f[pairs][open_])

    def score(kids: _Children) -> torch.Tensor:
        nonlocal valued
        if rerank <= 1 or len(kids) <= width:
            return kids.score
        valued += len(kids)
        return weight * kids.g + qv_fn(kids.states)[0]

    try:
        return _search(env, start, width, max_steps, deadline, children, score, on_beam)
    finally:
        if stats is not None:
            stats["valued"] = stats.get("valued", 0) + valued


def _set_goals_aside(env: Env, states: torch.Tensor, g: torch.Tensor, parents: torch.Tensor, moves: torch.Tensor,
                     step: int, best: Best) -> torch.Tensor:
    """Offer the solved children to ``best`` and return the mask of the others."""
    solved = env.is_goal(states)
    cost = g
    if env.goal_value is not None and bool(solved.any()):
        cost = g + env.goal_mask(states)[1]
    best.offer(step, solved, cost, parents, moves)
    return ~solved


def _search(env: Env, start: torch.Tensor, width: int, max_steps: int, deadline: float | None,
            children: Callable[[torch.Tensor, torch.Tensor, int, Best], _Children],
            score: Callable[[_Children], torch.Tensor],
            on_beam: Callable[[torch.Tensor], None] | None) -> Solution | None:
    """The search loop both guides share (module docstring)."""
    beam = start.to(env.device).reshape(1, -1)
    at_goal, worth = env.goal_mask(beam)
    if bool(at_goal[0]):
        return Solution([], float(worth[0]))
    g = torch.zeros(1, device=env.device)
    expanded, trail, best = Expanded(env.hash(beam)), Trail(), Best()
    cheapest_action = float(env.costs.min())
    first_goal_is_best = env.uniform_cost and env.goal_value is None
    for step in range(max_steps):
        if deadline is not None and time.time() > deadline:
            if best.found:
                break                                     # out of time while looking for a cheaper path: keep this one
            raise SearchTimeout
        if on_beam is not None:
            on_beam(beam)
        kids = children(beam, g, step, best)
        if len(kids) == 0 or (best.found and first_goal_is_best):
            break
        hashes = env.hash(kids.states)
        once = cheapest_copy(hashes, kids.g)
        once = once[~expanded.holds(hashes[once])]
        if once.shape[0] == 0:
            break
        kids, hashes = kids.take(once), hashes[once]
        top = lowest(score(kids), width)
        if top is not None:
            kids, hashes = kids.take(top), hashes[top]
        beam, g = kids.states, kids.g
        trail.add(kids.parents, kids.moves)
        expanded.add(hashes)
        if best.found and float(g.min()) + cheapest_action >= best.cost:
            break
    return best.solution(trail)
