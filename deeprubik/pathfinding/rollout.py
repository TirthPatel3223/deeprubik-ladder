"""Greedy rollout: follow a value network downhill without searching."""
from __future__ import annotations

import torch

from deeprubik.base.env import Env, ValueFn


@torch.no_grad()
def greedy_rollout(env: Env, value_fn: ValueFn, states: torch.Tensor, max_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Take the action of least cost + value(child) from every state until it is solved. Returns (solved, cost) per
    state. A cheap test of a network: with a perfect one, every state is solved at its optimal cost."""
    states = states.to(env.device).clone()
    done = env.is_goal(states)
    cost = torch.zeros(states.shape[0], device=env.device)
    for _ in range(max_steps):
        if bool(done.all()):
            break
        live = torch.nonzero(~done).reshape(-1)
        kids = env.expand(states[live])
        table = kids.table(env.with_goal(kids.states, value_fn(kids.states).reshape(-1)))
        action = torch.argmin(env.costs[None, :] + table, dim=1)
        moves = env.moves(states[live])
        move = action if moves is None else moves[torch.arange(live.numel(), device=env.device), action]
        states[live] = env.step(states[live], move)
        cost[live] += env.costs[action]
        done[live] = env.is_goal(states[live])
    return done, cost
