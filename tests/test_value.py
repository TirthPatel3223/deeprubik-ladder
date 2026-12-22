"""Coset value iteration on a rung small enough to know the right answer."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deeprubik.heuristics import RungValue
from deeprubik.ladder.coset_table import build_table
from deeprubik.ladder.quotient import ActionSet, Quotient
from deeprubik.ladder.rung_env import RungEnv
from deeprubik.pathfinding.beam import beam_search
from deeprubik.pathfinding.rollout import greedy_rollout
from deeprubik.updaters.backup import one_step_targets
from tests.small_nets import make_value

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def trained(toy):
    _, model, st = toy
    q = Quotient([st.feature(0, "full")], ActionSet.primitives(model))
    # Walks must be long enough to reach the deep states: with 20 steps on this 4-move puzzle
    # the values of states beyond distance 10 flatten out.
    value = make_value(q, DEVICE, res_dim=256, num_blocks=2, batch_size=1024, states_per_update=20_000,
                       itrs_per_update=40, walk_max=40, max_updates=80, force_sync=1, test_states=100)
    value.train(log=lambda _msg: None)
    return q, value, build_table(q)


def test_scramble_walk_cost_bounds_the_true_distance(trained) -> None:
    q, value, table = trained
    states, cost = value.updater.walks.ends(2000)
    pos, found = table.lookup(q.pack(states.cpu().numpy()))
    assert found.all()
    assert (cost.cpu().numpy() >= table.dist[pos]).all()


def test_bellman_targets_with_the_exact_value_are_exact(trained) -> None:
    """Feeding the true distances as the target values must reproduce them (fixed point)."""
    q, value, table = trained

    def exact(states):
        pos, _ = table.lookup(q.pack(states.cpu().numpy()))
        return torch.as_tensor(table.dist[pos], dtype=torch.float32, device=states.device)

    states, _ = value.updater.walks.ends(1000)
    pos, _ = table.lookup(q.pack(states.cpu().numpy()))
    targets = one_step_targets(value.env, states, exact)
    assert np.allclose(targets.cpu().numpy(), table.dist[pos])


def test_learned_value_tracks_the_exact_distance(trained) -> None:
    q, value, table = trained
    rows = np.random.default_rng(0).integers(0, len(table), 4000)
    states = torch.as_tensor(q.unpack(table.keys[rows]), device=value.device)
    v = value.value(states).cpu().numpy()
    d = table.dist[rows]
    near = d <= 8
    assert np.abs(v[near] - d[near]).mean() < 0.75        # close to the goal the values are nearly exact
    assert np.corrcoef(v, d)[0, 1] > 0.5                  # and they keep rising further out
    assert v[d >= 12].mean() > v[d <= 6].mean() + 4
    assert value.value(value.env.goal[None, :]).item() == 0.0


def test_search_with_the_learned_value_solves_near_optimally(trained) -> None:
    q, value, table = trained
    rows = np.random.default_rng(1).integers(0, len(table), 40)
    excess = []
    for row in rows:
        state = q.unpack(table.keys[row:row + 1])[0]
        found = beam_search(value.env, value.value, torch.as_tensor(state), width=64, max_steps=80)
        assert found is not None
        acts, cost = found.moves, found.cost
        assert q.is_goal(q.apply_word(state, acts)[None])[0]
        assert cost == len(acts) >= table.dist[row]
        excess.append(cost - table.dist[row])
    assert np.mean(excess) < 1.0
    solved, _ = greedy_rollout(value.env, value.value, torch.as_tensor(q.unpack(table.keys[rows])), max_steps=80)
    assert solved.float().mean().item() > 0.2          # greedy has no memory and can cycle; beam search above does not


def test_walk_curriculum_grows_the_longest_walk(trained) -> None:
    q, _value, table = trained
    walks = make_value(q, DEVICE, res_dim=32, num_blocks=1, walk_max=12, walk_min=2, walk_curriculum=1.0).updater.walks
    for seconds, longest in ((0, 2), (30, 7), (60, 12), (600, 12)):
        walks.trained_seconds = seconds
        assert walks.longest() == longest
    walks.trained_seconds = 0
    states, cost = walks.ends(2000)                          # lengths 0..2: never further than two moves
    pos, _ = table.lookup(q.pack(states.cpu().numpy()))
    assert cost.max().item() <= 2 and table.dist[pos].max() <= 2
    states, cost = walks.ends(500, longest=10, shortest=6)
    assert cost.min().item() >= 6 and cost.max().item() <= 10
    assert make_value(q, DEVICE, res_dim=32, num_blocks=1, walk_max=12).updater.walks.longest() == 12


def test_path_labels_are_the_cost_left_on_a_solution_path(trained) -> None:
    """Every labelled state lies on a path the search took to the goal, so its label bounds its exact distance from
    above; with a good value on the toy the bound is nearly tight. One entry per state, the buffer capped."""
    q, trained_value, table = trained
    value = make_value(q, DEVICE, res_dim=256, num_blocks=2, walk_max=40, path_searches=12, path_width=64,
                       path_seconds=30.0, path_buffer=10_000)
    value.net.load_state_dict(trained_value.net.state_dict())
    updater, paths = value.updater, value.updater.paths
    stats = updater._search_paths(update=0)
    assert stats["paths_solved"] == 1.0 and stats["path_states"] == len(paths) > 12
    pos, found = table.lookup(q.pack(paths.states.cpu().numpy()))
    assert found.all()
    labels = paths.labels.cpu().numpy()
    assert (labels >= table.dist[pos] - 1e-6).all()
    assert (labels > 0).all()                                # the goal itself is never stored
    assert np.mean(labels - table.dist[pos]) < 1.0
    assert torch.unique(paths.hashes).shape[0] == len(paths)
    assert torch.equal(paths.lookup(value.env.hash(paths.states)), paths.labels)
    assert torch.isinf(paths.lookup(value.env.hash(value.env.goal_batch(1)))).all()
    paths.size = 5
    updater._search_paths(update=1)
    assert len(paths) == 5 and (paths.seen == 1).all()       # the oldest go first


def test_training_with_path_labels_and_curriculum_runs_and_resumes(trained, tmp_path) -> None:
    q, _value, _table = trained
    value = make_value(q, DEVICE, res_dim=64, num_blocks=1, batch_size=128, states_per_update=4000, itrs_per_update=10,
                       walk_max=20, walk_min=3, walk_curriculum=0.02, max_updates=8, force_sync=1, test_states=50,
                       path_searches=6, path_width=32, path_seconds=5.0, path_share=0.25)
    value.train(log=lambda _msg: None, checkpoint=tmp_path / "rung.pt")
    assert value.update == 8 and value.state.trained_seconds > 0
    assert all("paths_solved" in row and "walk" in row for row in value.history)
    paths = value.updater.paths
    assert len(paths) > 0
    again = RungValue.from_checkpoint(RungEnv(q, DEVICE), tmp_path / "rung.pt")
    assert again.state.trained_seconds == pytest.approx(value.state.trained_seconds)
    assert again.up_cfg == value.up_cfg and again.tr_cfg == value.tr_cfg and again.net_cfg == value.net_cfg
    again.train(updates=1, log=lambda _msg: None)            # the labels are kept and go on being used
    assert again.update == 9 and set(paths.hashes.tolist()) <= set(again.updater.paths.hashes.tolist())


def test_checkpoint_round_trip(trained, tmp_path) -> None:
    q, value, _ = trained
    path = tmp_path / "rung.pt"
    value.save(path)
    again = RungValue.from_checkpoint(RungEnv(q, DEVICE), path)
    states, _ = value.updater.walks.ends(256)
    assert torch.allclose(value.value(states), again.value(states), atol=1e-3)
    assert again.update == value.update
