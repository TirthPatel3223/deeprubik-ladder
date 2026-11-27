"""One token network on several puzzles (core/token_multi.py): mechanics on the toy puzzle."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from core.ladder import Ladder
from core.token_multi import MultiTokenQ, make_task, progress_weights, size_weights
from core.token_net import TokenNet, TokenNetConfig
from core.token_q import TokenQConfig
from puzzles.toy.two_face_corners import LADDER

DEVICE = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"


@pytest.fixture(scope="module")
def tasks(toy):
    _, model, st = toy
    ladder = Ladder(model, st, LADDER, mitm_radius=4, log=lambda _m: None).build()
    # the same puzzle twice under two names: once with its tables' costs as the potential, once with given ones
    return [make_task("toy_a", "toy", ladder, None, None, DEVICE),
            make_task("toy_b", "toy", ladder, None, None, DEVICE, rung_costs=(4.0, 6.0))]


def test_tasks_carry_their_own_potential_and_sampler(tasks) -> None:
    a, b = tasks
    # every toy rung is an exact table, so without given costs the potential uses the tables' mean distances
    means = [r.info["mean_cost"] for r in a.ladder.rungs]
    assert a.baseline.kind == "gated" and a.sampler.cfg.rung_costs == pytest.approx(tuple(means))
    assert b.baseline.kind == "gated" and b.sampler.cfg.rung_costs == (4.0, 6.0)
    assert a.sampler is not b.sampler and a.tp is not b.tp
    size_weights(tasks, 0.3)
    assert all(t.weight > 0 for t in tasks)


def test_one_network_trains_on_every_task_and_resumes(tasks, tmp_path) -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    net = TokenNet(TokenNetConfig(d=32, layers=2, heads=4, d_effect=8, hidden=16)).to(DEVICE)
    cfg = TokenQConfig(states_per_update=1024, itrs_per_update=4, batch=64, force_sync=1)
    trainer = MultiTokenQ(net, tasks, cfg, log=lambda _m: None)
    before = [p.detach().clone() for p in net.parameters()]
    trainer.train(max_updates=3, puzzles_per_update=2, checkpoint=tmp_path / "multi.pt")
    assert trainer.update == 3 and trainer.target_updates == 3
    assert all(not q.target_is_zero for q in trainer.q.values())          # the shared target is refreshed for all
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
    assert all(q.net is net and q.target_net is trainer.target_net and q.opt is trainer.opt for q in trainer.q.values())
    drawn = {name for row in trainer.history for name in row["drawn"]}
    assert drawn == {"toy_a", "toy_b"}

    fresh = MultiTokenQ(TokenNet(net.cfg).to(DEVICE), tasks, cfg, log=lambda _m: None).load(tmp_path / "multi.pt")
    assert fresh.update == 3
    for p, q in zip(net.parameters(), fresh.net.parameters()):
        assert torch.equal(p, q)


def test_progress_weights_favour_what_is_left_to_learn(tasks) -> None:
    a, b = tasks
    a.record = {"last_test": {"solved": 1.0, "mean_cost": 12.0}, "best_cost": 12.0}
    b.record = {"last_test": {"solved": 0.5, "mean_cost": 15.0}, "best_cost": 12.0}
    progress_weights(tasks)
    assert a.weight == pytest.approx(0.1) and b.weight == pytest.approx(0.5 + 0.25)
