"""Targets from a limited-horizon search: limited-horizon Bellman-based learning (LHBL).

One-step value iteration (core/davi.py, DeepCubeA) sets a state's target from its children only:

    y(s) = min over actions a of  cost(a) + h(s . a)                      h = the target network

Where h is too low over a whole region, every state there takes its target from another state that is too low, and
the region rises by about one action per copy of the target network.

LHBL (Hadar, Agostinelli and Shperberg, arXiv 2511.10264; also in DeepXube) searches before it backs up. From each
start state a best-first search expands up to ``expansions`` nodes, in the order of f = weight * g + h (weight 0 is
greedy best-first search, 1 is A*), and stops when the goal is the next node. Every expanded node x then gets

    y(x) = min over the frontier nodes l that x reaches in the search graph of  cost(x .. l) + h(l),   0 at the goal

An expanded node no longer counts with its own h, only with what lies beyond it, so a low region that the search
covered is raised in one update to the cost of getting out of it. Every expanded node is a training example.

``limited_horizon_search`` runs many such searches together on the GPU, one expansion per search and step. It also
returns the one-step targets of the same nodes, which cost nothing extra (the paper's ablation: states from a search,
targets from one step).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from core.quotient import TorchQuotient

ValueFn = Callable[[torch.Tensor], torch.Tensor]      # (N, S) uint8 -> (N,) cost-to-go, never negative


@dataclass
class SearchNodes:
    """The nodes expanded by n searches of up to N expansions each, in the order of expansion (0 is the start)."""
    states: torch.Tensor        # (n, N, S) uint8
    valid: torch.Tensor         # (n, N) bool: False from the step at which a search ended
    g: torch.Tensor             # (n, N) cost from the start along the path the search took
    one_step: torch.Tensor      # (n, N) min over actions of cost + h(child); 0 at the goal
    backed_up: torch.Tensor     # (n, N) the LHBL target; 0 at the goal


def goal_values(tq: TorchQuotient, states: torch.Tensor, goal_value: ValueFn | None) -> tuple[torch.Tensor, torch.Tensor]:
    """(is_goal, value at the goal) of states (N, S): 0 there, or ``goal_value`` of the goal states. A rung whose
    goal is a set of states with different costs still to pay (core/landing.py) gives ``goal_value``."""
    at = tq.is_goal(states)
    val = torch.zeros(states.shape[0], device=states.device)
    if goal_value is not None and bool(at.any()):
        val[at] = goal_value(states[at]).reshape(-1).float()
    return at, val


@torch.no_grad()
def limited_horizon_search(tq: TorchQuotient, h_fn: ValueFn, starts: torch.Tensor, expansions: int,
                           weight: float = 0.3, goal_value: ValueFn | None = None) -> SearchNodes:
    """Best-first search from every state of ``starts`` (n, S), up to ``expansions`` nodes each, then the backup.

    A state is expanded once per search. A search ends when the goal is the node it would expand next, as in A*; the
    goal is a node of the result only where a search starts on it. Without that end, the rest of the expansions
    pile up around the goal and the training states drift towards it. Duplicates are found with the 64-bit hash of
    the beam search. Memory grows with n * expansions * actions, so the caller passes the starts in chunks. All costs
    must be positive. A goal state counts with ``goal_value`` (0 without it)."""
    if expansions < 1:
        raise ValueError("expansions must be at least 1")
    dev = tq.device
    n, N, A = starts.shape[0], expansions, tq.n_actions
    costs = tq.costs
    inf = float("inf")
    rows = torch.arange(n, device=dev)

    states = torch.zeros((n, N, tq.n_slots), dtype=torch.uint8, device=dev)
    node_hash = torch.zeros((n, N), dtype=torch.int64, device=dev)
    node_g = torch.zeros((n, N), device=dev)
    valid = torch.zeros((n, N), dtype=torch.bool, device=dev)
    goal = torch.zeros((n, N), dtype=torch.bool, device=dev)
    goal_v = torch.zeros((n, N), device=dev)               # the value of a goal node
    # one slot per (expanded node, action): the child's hash and h, and its f while it waits to be expanded
    child_hash = torch.zeros((n, N * A), dtype=torch.int64, device=dev)
    child_h = torch.zeros((n, N * A), device=dev)
    open_f = torch.full((n, N * A), inf, device=dev)

    cur = starts.to(dev)
    g = torch.zeros(n, device=dev)
    running = torch.ones(n, dtype=torch.bool, device=dev)
    for t in range(N):
        if t:
            f_best, pick = open_f[:, :t * A].min(dim=1)
            parent, action = pick // A, pick % A
            cur = tq.step(states[rows, parent], action)    # junk where the search has ended
            g = node_g[rows, parent] + costs[action]
            running = running & torch.isfinite(f_best) & ~tq.is_goal(cur)
        at_goal, at_goal_v = goal_values(tq, cur, goal_value)
        cur_hash = tq.hash(cur)
        states[:, t], node_hash[:, t], node_g[:, t], valid[:, t] = cur, cur_hash, g, running
        goal[:, t], goal_v[:, t] = at_goal, at_goal_v
        if t:                                              # closed now: no other copy of it waits any longer
            open_f[:, :t * A].masked_fill_((child_hash[:, :t * A] == cur_hash[:, None]) & running[:, None], inf)
        running = running & ~at_goal                       # a search that starts on the goal has nothing to do

        live = running.nonzero().reshape(-1)               # only these are expanded and valued
        if live.numel() == 0:
            break
        m = live.numel()
        kids = tq.step_all(cur[live]).reshape(m * A, -1)
        h = h_fn(kids).reshape(-1).float()
        kid_goal, kid_goal_v = goal_values(tq, kids, goal_value)
        h = torch.where(kid_goal, kid_goal_v, h).reshape(m, A)
        kid_hash = tq.hash(kids).reshape(m, A)
        slot = slice(t * A, (t + 1) * A)
        child_hash[live, slot], child_h[live, slot] = kid_hash, h
        closed = ((kid_hash[:, :, None] == node_hash[live, None, :t + 1]) & valid[live, None, :t + 1]).any(dim=2)
        f = weight * (g[live, None] + costs[None, :]) + h  # the goal waits too: reaching its turn ends the search
        open_f[live, slot] = torch.where(closed, torch.full_like(f, inf), f)

    edge = costs.repeat(N)[None, :]                        # (1, N*A) the cost of each slot's action

    def backup(child_value: torch.Tensor) -> torch.Tensor:
        y = (edge + child_value).reshape(n, N, A).min(dim=2).values
        return torch.where(goal, goal_v, y)

    one_step = backup(child_h)

    # which children are expanded nodes of their own search (junk rows get a hash no state has)
    keys, order = torch.where(valid, node_hash, torch.iinfo(torch.int64).min).sort(dim=1)
    pos = torch.searchsorted(keys, child_hash).clamp_(max=N - 1)
    expanded = keys.gather(1, pos) == child_hash
    node_of = order.gather(1, pos)

    # shortest cost to the frontier through the search graph (it has cycles, so sweep until nothing changes)
    value = torch.where(goal, goal_v, inf)
    for _ in range(N + 1):
        new = backup(torch.where(expanded, value.gather(1, node_of), child_h))
        if torch.equal(new, value):
            break
        value = new
    backed_up = torch.where(torch.isfinite(value), value, one_step)
    return SearchNodes(states=states, valid=valid, g=node_g, one_step=one_step, backed_up=backed_up)
