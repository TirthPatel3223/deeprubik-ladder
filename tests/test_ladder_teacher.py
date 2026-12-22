"""The ladder teacher (deeprubik/whole/ladder_teacher.py) on the toy puzzle, against its tables and the exact cost-to-go."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deeprubik.ladder.ladder import Ladder
from deeprubik.puzzles.toy.two_face_corners import LADDER
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.ladder_teacher import LadderTeacher
from deeprubik.whole.puzzle import WholePuzzle
from deeprubik.whole.walks import PhaseSampler, PhaseWalkConfig
from tests.test_whole import exact_values

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def setup(toy):
    _puzzle, model, st = toy
    ladder = Ladder(model, st, LADDER, mitm_radius=4, log=lambda _m: None).build()
    wp = WholePuzzle(ladder)
    env = PhasedEnv(wp, DEVICE)
    sampler = PhaseSampler(env, PhaseWalkConfig()).prepare()
    torch.manual_seed(0)
    return ladder, wp, env, sampler


def _table_dist(rung, vec: np.ndarray) -> np.ndarray:
    pos, found = rung.table.lookup(rung.quotient.pack(vec))
    assert found.all()
    return rung.table.dist[pos].astype(np.float64)


def test_teacher_is_the_rung_table_plus_the_later_means(setup) -> None:
    ladder, wp, env, sampler = setup
    teacher = LadderTeacher(ladder, env, sampler, n_mixed=4096)
    assert teacher.kinds == ["table", "table"]
    states, _keys, J = exact_values(wp)
    v = teacher.value(torch.as_tensor(states, device=DEVICE)).cpu().numpy()
    phase = wp.phase_of(states)
    assert teacher.misses == 0
    assert np.all(v[phase == wp.n_phases] == 0)
    for k, p in enumerate(wp.phases):
        rows = phase == k
        expect = _table_dist(ladder.rungs[k], states[rows, p.start:p.stop]) + sum(teacher.mixed[k + 1:])
        np.testing.assert_allclose(v[rows], expect, rtol=0, atol=1e-3)
    # in the last phase only that rung's actions are allowed, so its table is the exact cost-to-go
    last = phase == wp.n_phases - 1
    np.testing.assert_allclose(v[last], J[last], atol=1e-3)
    # the mixed means are the tables' means over walk-mixed rungs: positive, and at most the worst distance
    for k, rung in enumerate(ladder.rungs):
        assert 0 < teacher.mixed[k] <= float(rung.table.dist.max())


def test_a_rung_network_is_read_like_a_table(setup) -> None:
    """The network path, with a stand-in 'network' that reads rung 1's table: the same values as the table path."""
    ladder, wp, env, sampler = setup
    rung1 = ladder.rungs[1]

    class TableNet:
        """Rung 1's table as a 'network': like a network it values any state (a small batch is valued on every
        rung, and only each state's own rung is kept), here the table's largest distance off the table."""
        def value(self, x: torch.Tensor) -> torch.Tensor:
            pos, found = rung1.table.lookup(rung1.quotient.pack(x.cpu().numpy()))
            d = np.where(found, rung1.table.dist[np.minimum(pos, len(rung1.table.dist) - 1)],
                         rung1.table.dist.max())
            return torch.as_tensor(d.astype(np.float64), dtype=torch.float32, device=x.device)

    swapped = copy.copy(rung1)
    swapped.table, swapped.heuristic = None, TableNet()
    fake = SimpleNamespace(rungs=[ladder.rungs[0], swapped])
    torch.manual_seed(1)
    a = LadderTeacher(ladder, env, sampler, n_mixed=4096)
    torch.manual_seed(1)
    b = LadderTeacher(fake, env, sampler, n_mixed=4096)
    assert b.kinds == ["table", "network"]
    assert a.mixed == pytest.approx(b.mixed)
    states, _keys, _J = exact_values(wp)
    x = torch.as_tensor(states, device=DEVICE)
    torch.testing.assert_close(a.value(x), b.value(x))


def test_child_values_are_cost_plus_the_childs_value(setup) -> None:
    ladder, wp, env, sampler = setup
    teacher = LadderTeacher(ladder, env, sampler, n_mixed=4096)
    par = sampler.sample(256)
    ph = env.phase(par)
    for k in range(env.K):
        p = par[ph == k]
        kids, q = teacher.child_values(p, k, chunk=50)
        assert kids.shape == (p.shape[0], env.phase_actions[k].shape[0], env.n_slots)
        torch.testing.assert_close(kids, env.children(p, k))
        expect = env.phase_costs[k][None, :] + teacher.value(kids.reshape(-1, env.n_slots)).reshape(q.shape)
        torch.testing.assert_close(q, expect)
