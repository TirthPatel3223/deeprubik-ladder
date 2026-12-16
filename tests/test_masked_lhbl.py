"""Masked LHBL (core/masked_davi.py): the search over legal moves only gives sound targets."""
import pytest
import torch

from core.masked_davi import MaskedDavi, MaskedDaviConfig, masked_limited_horizon_search

try:
    from puzzles.curvy.oracle import CurvyOracle, load_facts
    ORACLE = CurvyOracle(load_facts("curvy_copter_plus"))
except Exception:  # facts not exported on this machine
    ORACLE = None

pytestmark = pytest.mark.skipif(ORACLE is None, reason="curvy_copter_plus facts missing")


class Env:
    def __init__(self, o):
        self.o, self.device, self.n_poses, self.n_pieces, self.inverse = o, o.device, o.n_poses, o.n_pieces, o.turn_inverse

    def home(self, n): return self.o.home(n)
    def resolve(self, s): return self.o.resolve(s)
    def apply(self, s, m): return self.o.apply(s, m)
    def is_goal(self, s): return self.o.is_home_shape(s)


def make():
    d = MaskedDavi(Env(ORACLE), MaskedDaviConfig(walkers=200, walk_max=15, itrs_per_update=2, target_mode="lhbl",
                                                 search_weight=0.0, search_chunk=100, res_dim=64, num_blocks=1))
    d.target_is_zero = False
    return d


def test_one_expansion_is_the_one_step_target():
    d = make()
    st, _ = d.walks(50, 10)
    res = masked_limited_horizon_search(d.env, d.target_value, d.hash_table, st, 1, 0.0)
    y1, _ = d.bellman_targets(st)
    assert torch.allclose(res.backed_up[:, 0], y1, atol=1e-3)


def test_goal_start_is_a_single_zero_node():
    d = make()
    res = masked_limited_horizon_search(d.env, d.target_value, d.hash_table, d.env.home(3), 5, 0.0)
    assert res.valid.sum(1).tolist() == [1, 1, 1] and float(res.backed_up[:, 0].abs().max()) == 0.0


def test_targets_are_finite_and_training_runs():
    d = make()
    st, wc = d.walks(200, 15)
    s2, y, n_legal, info = d.lhbl_data(st, wc)
    assert s2.shape[0] == y.shape[0] and torch.isfinite(y).all() and float(y.min()) >= 0
    d.train(2, log=lambda m: None)
    assert d.update == 2
