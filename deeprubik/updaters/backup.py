"""The Bellman backup, for any environment."""
from __future__ import annotations

import torch

from deeprubik.base.env import Env, ValueFn


@torch.no_grad()
def child_values(env: Env, states: torch.Tensor, value_fn: ValueFn, chunk: int = 4096) -> torch.Tensor:
    """(N, A) the cost-to-go of every child (what the goal is worth at a goal, infinite where a move is blocked)."""
    out = torch.empty((states.shape[0], env.n_actions), device=env.device)
    for s in range(0, states.shape[0], chunk):
        kids = env.expand(states[s:s + chunk])
        values = value_fn(kids.states).reshape(-1).float().clamp_(min=0)
        out[s:s + kids.n] = kids.table(env.with_goal(kids.states, values))
    return out


@torch.no_grad()
def one_step_targets(env: Env, states: torch.Tensor, value_fn: ValueFn, chunk: int = 8192) -> torch.Tensor:
    """min over actions of cost + value(child); what the goal is worth at a goal. ``value_fn`` is never negative."""
    out = torch.empty(states.shape[0], device=env.device)
    for s in range(0, states.shape[0], chunk):
        part = states[s:s + chunk]
        kids = env.expand(part)
        values = env.with_goal(kids.states, value_fn(kids.states).reshape(-1))
        out[s:s + kids.n] = env.with_goal(part, kids.backup(values))
    return out
