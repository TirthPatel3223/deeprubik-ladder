"""Bandaged puzzles (``deeprubik/sim/blocked_env.py``): walks, targets and searches over the moves that are possible only."""
from __future__ import annotations

import pytest
import torch

from deeprubik.pathfinding.limited_horizon import limited_horizon_search
from deeprubik.puzzles.bandaged import get_bandaged
from deeprubik.updaters.backup import one_step_targets
from tests.small_nets import make_qv, make_value

SMALL = dict(res_dim=64, num_blocks=1, batch_size=256, itrs_per_update=2, test_states=20)


@pytest.fixture(scope="module")
def env():
    try:
        return get_bandaged("curvy_copter_plus").shape_env()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


@pytest.fixture(scope="module")
def value(env):
    """A slightly trained network, and walk states with their bounds."""
    made = make_value(env, **SMALL, walkers=200, walk_max=15, target_mode="lhbl", search_weight=0.0, search_expansions=10)
    made.train(2, log=lambda _m: None)
    return made


def test_a_blocked_move_is_not_a_child(env, value) -> None:
    states, bound = value.updater.walks.update_states()
    assert states.shape[0] == 200 * 15 and bound.max() <= 15
    kids = env.expand(states[:300])
    moves = env.moves(states[:300])
    assert kids.states.shape[0] == int((moves >= 0).sum()) < moves.numel()
    back = env.step(kids.states, env.oracle.inverse[kids.move_ids()])           # every move can be undone
    assert torch.equal(back, states[:300][kids.parents()])
    table = kids.table(torch.ones(kids.states.shape[0], device=env.device))
    assert torch.equal(torch.isinf(table), moves < 0)


def test_one_expansion_is_the_one_step_target(env, value) -> None:
    states, _ = value.updater.walks.update_states()
    nodes = limited_horizon_search(env, value.value, states[:500], 1, 0.0)
    assert torch.allclose(nodes.backed_up[:, 0], one_step_targets(env, states[:500], value.value), atol=1e-3)


def test_a_start_at_the_goal_is_a_single_zero_node(env, value) -> None:
    nodes = limited_horizon_search(env, value.value, env.goal_batch(3), 5, 0.0)
    assert nodes.valid.sum(1).tolist() == [1, 1, 1] and float(nodes.backed_up[:, 0].abs().max()) == 0.0


def test_a_qv_network_learns_only_possible_moves(env, value, tmp_path) -> None:
    qv = make_qv(env, teacher=value.frozen(), **{**SMALL, "walkers": 50, "walk_max": 10, "search_from": 0.0, "search_starts": 2,
                                                 "search_width": 16, "search_seconds": 5.0})
    qv.train(2, log=lambda _m: None, checkpoint=tmp_path / "shape.pt")
    assert all(torch.isfinite(torch.tensor(row["loss"])) for row in qv.history)
    states, _ = value.updater.walks.update_states()
    v, q = qv.qv(states[-5:])
    assert q.shape == (5, env.n_actions) and bool((q >= 1).all()) and bool((v >= 0).all())
