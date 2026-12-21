"""Goal values (core/landing.py): a rung whose goal is a set of states, each with a cost still to pay."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from core.coset_table import build_table
from core.davi import DaviConfig, RungValue
from core.landing import LandingQuotient
from core.lhbl import limited_horizon_search
from core.quotient import ActionSet, Quotient, TorchQuotient
from core.search import beam_search

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
C = 7.0                                            # a goal value


@pytest.fixture(scope="module")
def exact(toy):
    _, model, st = toy
    q = Quotient([st.feature(0, "full")], ActionSet.primitives(model))
    table = build_table(q)
    tq = TorchQuotient(q, DEVICE)

    def dist(states):
        pos, found = table.lookup(q.pack(states.cpu().numpy()))
        assert found.all()
        return torch.as_tensor(table.dist[pos], dtype=torch.float32, device=states.device)
    return q, tq, table, dist


def const(states):
    return torch.full((states.shape[0],), C, device=states.device)


def test_bellman_targets_with_a_goal_value_are_shifted(exact) -> None:
    """With h = distance + C and the goal worth C, the one-step targets are distance + C, and C at the goal."""
    q, _tq, table, dist = exact
    value = RungValue(q, DaviConfig(res_dim=32, num_blocks=1), device=DEVICE)
    value.goal_value = const

    class Shifted(torch.nn.Module):
        def forward(self, states):
            return (dist(states) + C)[:, None]

    states, _ = value.scramble(1000, walk_max=12)
    y = value.bellman_targets(states, net=Shifted())
    assert torch.allclose(y, dist(states) + C)
    assert value.value(value.tq.goal_batch(3)).tolist() == [C] * 3


def test_limited_horizon_search_with_a_goal_value(exact) -> None:
    _q, tq, _table, dist = exact
    rng = np.random.default_rng(0)
    starts = tq.goal_batch(64)
    for _ in range(9):
        starts = tq.step(starts, torch.as_tensor(rng.integers(0, tq.n_actions, 64), device=tq.device))
    nodes = limited_horizon_search(tq, lambda s: dist(s) + C, starts, 12, 0.3, goal_value=const)
    ok = nodes.valid
    want = dist(nodes.states[ok]) + C
    assert torch.allclose(nodes.backed_up[ok], want) and torch.allclose(nodes.one_step[ok], want)


def test_beam_search_counts_the_goal_value_and_picks_the_cheapest_landing(exact) -> None:
    """Goal = the first half of the slots solved; each landing costs the number of wrong slots in the rest. The total
    returned is the path's cost plus that, never more than reaching the full goal, and it is what the path really ends
    with."""
    q, _tq, table, dist = exact
    half = q.n_slots // 2
    lq = LandingQuotient(q, half, DEVICE)
    goal = lq.goal

    def landing(states):
        return (states[:, half:] != goal[half:]).sum(dim=1).float()

    def h(states):                                  # no guidance: a wide beam then finds the cheapest total
        return torch.zeros(states.shape[0], device=states.device)

    rng = np.random.default_rng(1)
    rows = rng.integers(0, len(table), 30)
    for row in rows:
        start = torch.as_tensor(q.unpack(table.keys[row:row + 1])[0], device=DEVICE)
        if bool(lq.is_goal(start[None])[0]):
            continue
        found = beam_search(lq, h, start, width=4096, max_steps=60, weight=1.0, goal_value=landing)
        assert found is not None
        acts, total = found
        end = q.apply_word(start.cpu().numpy(), acts)
        end_t = torch.as_tensor(end[None], device=DEVICE)
        assert bool(lq.is_goal(end_t)[0])
        assert total == pytest.approx(float(q.costs[acts].sum()) + float(landing(end_t)[0]))
        assert total <= table.dist[row] + 1e-6        # the full goal is one of the landings, worth 0
