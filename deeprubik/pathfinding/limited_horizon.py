"""Best-first search with a limited horizon, and the targets it backs up: limited-horizon Bellman-based learning.

One-step value iteration sets a state's target from its children only::

    y(s) = min over actions a of  cost(a) + h(s . a)                      h = the target network

Where h is too low over a whole region, every state there takes its target from another state that is too low, and the
region rises by about one action per copy of the target network.

LHBL (Hadar, Agostinelli and Shperberg, arXiv 2511.10264; also in DeepXube) searches before it backs up. From each start
a best-first search expands up to ``expansions`` nodes in the order of f = weight * g + h (weight 0 is greedy, 1 is A*)
and stops when the goal is the next node. Every expanded node x then gets::

    y(x) = min over the frontier nodes l that x reaches in the search graph of  cost(x .. l) + h(l),   0 at the goal

An expanded node no longer counts with its own h, only with what lies beyond it, so a low region the search covered is
raised in one update to the cost of getting out of it. Every expanded node is a training example. The searches run
together on the GPU, one expansion per search and step. The one-step targets of the same nodes come for free (the
paper's ablation: states from a search, targets from one step).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from deeprubik.base.env import INF, Env, ValueFn

_ENDED = torch.iinfo(torch.int64).min       # the hash of a row whose search has ended: no state has it
_NO_CHILD = _ENDED + 1                      # the hash of a child that does not exist


@dataclass
class SearchNodes:
    """The nodes expanded by n searches of up to N expansions each, in the order of expansion (0 is the start)."""
    states: torch.Tensor        # (n, N, S)
    valid: torch.Tensor         # (n, N) bool: False from the step at which a search ended
    g: torch.Tensor             # (n, N) cost from the start along the path the search took
    one_step: torch.Tensor      # (n, N) min over actions of cost + h(child); the goal's worth at a goal
    backed_up: torch.Tensor     # (n, N) the LHBL target; the goal's worth at a goal


@torch.no_grad()
def limited_horizon_search(env: Env, h_fn: ValueFn, starts: torch.Tensor, expansions: int,
                           weight: float = 0.3) -> SearchNodes:
    """Best-first search from every state of ``starts`` (n, S), up to ``expansions`` nodes each, then the backup.

    A state is expanded once per search. A search ends when the goal is the node it would expand next, as in A*; the goal
    is a node of the result only where a search starts on it. Without that end the remaining expansions pile up around
    the goal and the training states drift towards it. Memory grows with n * expansions * actions, so the caller passes
    the starts in chunks. All costs must be positive."""
    if expansions < 1:
        raise ValueError("expansions must be at least 1")
    dev, costs = env.device, env.costs
    n, N, A = starts.shape[0], expansions, env.n_actions
    each = torch.arange(n, device=dev)

    states = torch.zeros((n, N, starts.shape[1]), dtype=starts.dtype, device=dev)
    node_hash = torch.full((n, N), _ENDED, dtype=torch.int64, device=dev)
    node_g = torch.zeros((n, N), device=dev)
    valid = torch.zeros((n, N), dtype=torch.bool, device=dev)
    goal = torch.zeros((n, N), dtype=torch.bool, device=dev)
    goal_worth = torch.zeros((n, N), device=dev)
    # one slot per (expanded node, action): the child's hash and h, its f while it waits, and the move that makes it
    child_hash = torch.full((n, N * A), _NO_CHILD, dtype=torch.int64, device=dev)
    child_h = torch.full((n, N * A), INF, device=dev)
    open_f = torch.full((n, N * A), INF, device=dev)
    child_move: torch.Tensor | None = None                       # only where an action is not its own move

    cur, g = starts.to(dev), torch.zeros(n, device=dev)
    running = torch.ones(n, dtype=torch.bool, device=dev)
    for t in range(N):
        if t:
            f_best, pick = open_f[:, :t * A].min(dim=1)
            parent, action = pick // A, pick % A
            move = action if child_move is None else child_move[each, pick]
            cur = env.step(states[each, parent], move)            # junk where the search has ended
            g = node_g[each, parent] + costs[action]
            running = running & torch.isfinite(f_best) & ~env.is_goal(cur)
        at_goal, worth = env.goal_mask(cur)
        cur_hash = env.hash(cur)
        states[:, t], node_hash[:, t], node_g[:, t], valid[:, t] = cur, cur_hash, g, running
        goal[:, t], goal_worth[:, t] = at_goal, worth
        if t:                                                     # closed now: no other copy of it waits any longer
            waiting = (child_hash[:, :t * A] == cur_hash[:, None]) & running[:, None]
            open_f[:, :t * A].masked_fill_(waiting, INF)
        running = running & ~at_goal                              # a search that starts on the goal has nothing to do

        live = running.nonzero().reshape(-1)
        if live.numel() == 0:
            break
        kids = env.expand(cur[live])
        h = kids.table(env.with_goal(kids.states, h_fn(kids.states).reshape(-1).float()))
        kid_hash = kids.table(env.hash(kids.states), _NO_CHILD)
        slot = slice(t * A, (t + 1) * A)
        child_hash[live, slot], child_h[live, slot] = kid_hash, h
        if kids.moves is not None:
            if child_move is None:
                child_move = torch.zeros((n, N * A), dtype=torch.long, device=dev)
            child_move[live, slot] = kids.table(kids.moves, 0)
        closed = ((kid_hash[:, :, None] == node_hash[live, None, :t + 1]) & valid[live, None, :t + 1]).any(dim=2)
        f = weight * (g[live, None] + costs[None, :]) + h         # the goal waits too: its turn ends the search
        open_f[live, slot] = torch.where(closed, torch.full_like(f, INF), f)

    edge = costs.repeat(N)[None, :]                               # (1, N * A) the cost of each slot's action

    def backup(child_value: torch.Tensor) -> torch.Tensor:
        y = (edge + child_value).reshape(n, N, A).min(dim=2).values
        return torch.where(goal, goal_worth, y)

    one_step = backup(child_h)
    # which children are expanded nodes of their own search
    keys, order = torch.where(valid, node_hash, _ENDED).sort(dim=1)
    at = torch.searchsorted(keys, child_hash).clamp_(max=N - 1)
    is_node, node = keys.gather(1, at) == child_hash, order.gather(1, at)
    # the shortest cost to the frontier through the search graph (it has cycles, so sweep until nothing changes)
    value = torch.where(goal, goal_worth, INF)
    for _ in range(N + 1):
        new = backup(torch.where(is_node, value.gather(1, node), child_h))
        if torch.equal(new, value):
            break
        value = new
    return SearchNodes(states=states, valid=valid, g=node_g, one_step=one_step,
                       backed_up=torch.where(torch.isfinite(value), value, one_step))
