"""A token network that learns by itself (deeprubik/tokens/qlearning.py, heuristic.py), on one puzzle and on two at once."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deeprubik.base.trainer import TrainerConfig
from deeprubik.tokens import qlearning
from deeprubik.tokens.heuristic import TokenQ
from deeprubik.tokens.net import TokenNetConfig
from deeprubik.tokens.qlearning import QTargets, TokenQConfig, rank_loss
from deeprubik.tokens.solver import TokenSolver
from deeprubik.tokens.tasks import learning_task, progress_weights, size_weights
from deeprubik.tokens.value import TokenValue
from deeprubik.whole.sources import TileSource
from tests.small_tokens import DEVICE, exact_value, plain_task, random_state, small_net, source

NET = TokenNetConfig(d=32, layers=2, heads=4, d_effect=8, hidden=16)


@pytest.fixture(scope="module")
def task(toy):
    return plain_task(source(toy))


@pytest.fixture(scope="module")
def states(task):
    torch.manual_seed(0)
    np.random.seed(0)
    return task.sampler.sample(400)


@pytest.fixture(scope="module")
def two(toy):
    """The same puzzle twice under two names: once with its tables' costs as the potential, once with given ones."""
    return [learning_task(source(toy, "toy_a"), DEVICE), learning_task(source(toy, "toy_b", rung_costs=(4.0, 6.0)), DEVICE)]


def _targets(task, child_value, **settings) -> QTargets:
    online = TokenValue(small_net(random_heads=True), task.env, task.baseline, amp=False)
    return QTargets(TokenQConfig(**settings), online, child_value)


# -- targets ---------------------------------------------------------------------------------------------------------

def test_targets_with_exact_values_are_exact(task, states) -> None:
    env, exact = task.env, exact_value(task.env)
    targets = _targets(task, exact, top=3, explore=2, v_target="greedy")
    data = targets(states)
    assert set(data) == set(range(env.K))
    for k, rows in data.items():
        kids = env.children(rows.parents, k)
        chosen = kids[torch.arange(kids.shape[0], device=DEVICE)[:, None], rows.chosen]              # (n, m, W)
        want = env.phase_costs[k][rows.chosen] + exact(chosen.reshape(-1, chosen.shape[-1])).reshape(rows.chosen.shape)
        assert torch.allclose(rows.y, want)
        q, _ = targets.online.q_values(rows.parents, k)
        assert torch.allclose(q.gather(1, rows.chosen[:, :1]).squeeze(1), q.min(1).values)            # ties either way
        assert torch.equal(rows.v, rows.y[:, 0])                                                      # the greedy child's

    targets.cfg.v_target = "min_top"
    for rows in targets(states).values():
        assert torch.equal(rows.v, rows.y[:, :3].min(1).values)                                       # the best of the top 3

    targets.cfg.all_below = 8                       # the toy's first phase has 4 actions: every one is chosen
    for k, rows in targets(states).items():
        if env.phase_actions[k].shape[0] <= 8:
            assert rows.chosen.shape[1] == env.phase_actions[k].shape[0]
            kids = env.children(rows.parents, k)
            full = env.phase_costs[k][None, :] + exact(kids.reshape(-1, kids.shape[-1])).reshape(kids.shape[0], -1)
            assert torch.allclose(rows.v, full.min(1).values)                                         # the one-step backup


def test_two_step_targets_leave_exact_values_exact(task, states) -> None:
    """With the exact cost-to-go a second step can never find a cheaper path (Bellman's equation), so the limited-horizon targets
    equal the one-step ones."""
    exact = exact_value(task.env)
    found = []
    for more in ({}, dict(horizon=2, h_top=3, h_inner=4)):
        torch.manual_seed(5)
        found.append(_targets(task, exact, top=3, explore=2, all_below=8, **more)(states))
    torch.manual_seed(5)
    one, two = found
    for k in one:
        if one[k].chosen.shape[1] == task.env.phase_actions[k].shape[0]:            # no random choices to differ
            torch.testing.assert_close(one[k].y, two[k].y)
            torch.testing.assert_close(one[k].v, two[k].v)


def test_two_step_targets_find_the_goal_two_moves_away_without_values(task, toy) -> None:
    """With a flat value (100 off the goal) and no valued second step, a child's target is c(a) + the cheapest of its own actions
    that reaches the goal, whenever one does: found by stepping alone."""
    puzzle, env = toy[0], task.env

    def flat(states: torch.Tensor) -> torch.Tensor:
        return torch.where(env.is_goal(states), 0.0, 100.0)

    rng = np.random.default_rng(4)
    parents = torch.stack([env.from_visible(random_state(puzzle, rng, int(d))) for d in rng.integers(1, 4, 300)])
    hits = 0
    for k, rows in _targets(task, flat, all_below=100, horizon=2, h_top=0)(parents[~env.is_goal(parents)]).items():
        kids = env.children(rows.parents, k)
        chosen = kids[torch.arange(kids.shape[0], device=DEVICE)[:, None], rows.chosen]
        cost = env.phase_costs[k][rows.chosen].float()
        want = cost + flat(chosen.reshape(-1, chosen.shape[-1])).reshape(cost.shape)
        for i, j in np.ndindex(*cost.shape):
            child = chosen[i, j][None]
            phase = int(env.phase(child)[0])
            if phase < env.K:
                goal = env.is_goal(env.children(child, phase)[0])
                if goal.any():
                    hits += 1
                    want[i, j] = min(float(want[i, j]), float(cost[i, j] + env.phase_costs[phase][goal].float().min()))
        torch.testing.assert_close(rows.y, want)
    assert hits > 0


def test_rank_loss() -> None:
    target = torch.tensor([[3.0, 5.0, 9.0, 4.0], [1.0, 1.5, 7.0, 2.0]])
    assert float(rank_loss(target, target, 1.0)) == pytest.approx(0.0, abs=1e-6)
    assert float(rank_loss(target + torch.tensor([[2.0], [-1.0]]), target, 1.0)) == pytest.approx(0.0, abs=1e-6)
    swapped = target[:, [3, 1, 2, 0]]                                     # the best and the second best swapped
    assert float(rank_loss(swapped, target, 1.0)) > 0
    q = target.clone().requires_grad_(True)
    rank_loss(q, swapped, 0.5).backward()              # a descent step lowers Q of the target's best (3), raises Q of 0
    assert (q.grad[:, 3] > 0).all() and (q.grad[:, 0] < 0).all()
    hopeless = torch.tensor([[3.0, 5.0, 20.0, 4.0]])   # an error of 11 on a hopeless action counts far less than a swap
    assert float(rank_loss(hopeless, target[:1], 1.0)) < 0.05 * float(rank_loss(swapped[:1], target[:1], 1.0))


# -- training --------------------------------------------------------------------------------------------------------

def test_target_refresh_reads_the_fit_loss_not_the_ranking_term(task, monkeypatch) -> None:
    """A ranking term above the threshold must not block the refresh: only the Q and r losses are compared."""
    monkeypatch.setattr(qlearning, "rank_loss", lambda q, y, tau: q.sum() * 0 + 10.0)           # always 10, above 5
    learner = TokenQ([task], NET, TokenQConfig(states_per_update=256, rank_weight=1.0),
                     TrainerConfig(batch_size=64, itrs_per_update=3, loss_thresh=5.0, force_sync=100, test_every=0))
    learner.train(updates=3, log=lambda _m: None)
    assert all(row["loss"] > 5.0 and row["synced"] for row in learner.history)


def test_one_network_trains_on_every_task_and_resumes(two, tmp_path) -> None:
    np.random.seed(0)
    learner = TokenQ(two, NET, TokenQConfig(states_per_update=1024, puzzles_per_update=2),
                     TrainerConfig(batch_size=64, itrs_per_update=8, force_sync=1, test_every=0))
    before = [p.detach().clone() for p in learner.net.parameters()]
    learner.train(updates=3, checkpoint=tmp_path / "two.pt", log=lambda _m: None)
    assert learner.update == 3 and learner.state.target_updates == 3 and not learner.state.target_is_zero
    assert any(not torch.equal(a, b) for a, b in zip(before, learner.net.parameters()))
    assert {name for row in learner.history for name in row if name.startswith("toy_")} == {"toy_a", "toy_b"}

    again = TokenQ.from_checkpoint(two, tmp_path / "two.pt")
    assert again.update == 3 and again.up_cfg == learner.up_cfg and again.tr_cfg == learner.tr_cfg
    assert all(torch.equal(p, q) for p, q in zip(learner.net.parameters(), again.net.parameters()))
    one = TokenQ([two[0]], NET).load(tmp_path / "two.pt")                      # one of its puzzles alone
    assert one.update == 3
    with pytest.raises(ValueError, match="also trained on"):
        TokenQ([two[0]], NET).load(tmp_path / "two.pt", strict=True)


def test_a_trained_network_solves_the_toy(task, toy) -> None:
    np.random.seed(0)
    learner = TokenQ([task], NET, TokenQConfig(states_per_update=4096, all_below=16),
                     TrainerConfig(batch_size=256, itrs_per_update=40, lr=1e-3, lr_schedule="flat", loss_thresh=0.1,
                                   force_sync=2, test_every=0))
    learner.train(updates=12, log=lambda _m: None)
    solver = TokenSolver(task.source, learner.value_of("toy"))
    rng = np.random.default_rng(3)
    for _ in range(8):
        state = random_state(toy[0], rng)
        word, cost = solver.solve(state, beam=256)
        assert np.array_equal(toy[0].apply_word(state, list(word)), toy[0].goal) and sum(cost) >= len(word)


def test_puzzles_with_blocked_moves_are_refused() -> None:
    with pytest.raises(ValueError, match="can be blocked"):
        TokenQ([plain_task(TileSource(3))], NET)


# -- tasks -----------------------------------------------------------------------------------------------------------

def test_tasks_carry_their_own_potential_and_sampler(two) -> None:
    a, b = two
    # every toy rung is an exact table, so without given costs the potential uses the tables' mean distances
    assert a.baseline.kind == "gated" and a.cfg.rung_costs == pytest.approx(
        tuple(rung.info["mean_cost"] for rung in a.source.ladder.rungs))
    assert b.baseline.kind == "gated" and b.cfg.rung_costs == (4.0, 6.0)
    assert a.sampler is not b.sampler and a.env is not b.env
    size_weights(two, 0.3)
    assert all(task.weight > 0 for task in two)


def test_progress_weights_favour_what_is_left_to_learn(two) -> None:
    a, b = two
    a.record = {"last_test": {"solved": 1.0, "mean_cost": 12.0}, "best_cost": 12.0}
    b.record = {"last_test": {"solved": 0.5, "mean_cost": 15.0}, "best_cost": 12.0}
    progress_weights(two)
    assert a.weight == pytest.approx(0.1) and b.weight == pytest.approx(0.5 + 0.25)
