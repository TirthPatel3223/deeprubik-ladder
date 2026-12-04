"""The multi-puzzle V trainer's mechanics (scripts/distil_multi.py): pools, the loss, gradient accumulation."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def two():
    from distil_multi import TASKS

    if not (ROOT / "data/corpus/ladders/pg_2x2x2").exists():
        pytest.skip("the 2x2x2's ladder is not built here")
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return {n: TASKS[n][1](DEV, lambda _m: None) for n in ("pg_2x2x2", "tiles_8")}
    finally:
        os.chdir(cwd)


def test_pool_labels(two) -> None:
    """V_T and the best child's V_T in the pool agree with the teacher; the tiles' best children are legal."""
    from distil_multi import make_pool

    for name, t in two.items():
        pool = make_pool(t, 3000, None)
        x = pool["states"]
        assert torch.allclose(pool["v"], t.teacher(x))
        kids = t.tp.tq.step(x, pool["best"])
        assert torch.allclose(pool["best_v"], t.teacher(kids))
        assert torch.all(pool["best_v"] <= pool["v"] - 1 + 1e-4)       # each move costs 1: a best child is closer
        if t.tp.wp.legality is not None:
            ph = t.tp.phase(x)
            for k in torch.unique(ph).tolist():
                rows = ph == k
                legal = t.tp.legal_all_phase(x[rows], k)
                pos = (t.tp.ids[k][None, :] == pool["best"][rows][:, None]).float().argmax(1)
                assert bool(legal.gather(1, pos[:, None]).all())


def test_accumulation_is_one_big_batch(two) -> None:
    """Four micro-batches of 512, each loss weighted by its share, give the gradient of one batch of 2048 (the
    network has no batch statistics)."""
    from core.token_multi import STUDENT_CONFIG
    from core.token_net import TokenNet, TokenNetConfig, TokenValue
    from distil_multi import make_pool, v_loss

    t = two["pg_2x2x2"]
    torch.manual_seed(0)
    net = TokenNet(TokenNetConfig(**STUDENT_CONFIG)).to(DEV)
    tv = TokenValue(net, t.tp, t.baseline, amp=False)                   # fp32: compare to rounding only
    pool = make_pool(t, 4000, None)
    tp = t.tp
    s = pool["states"][:2048]
    # 2048 training rows, as v_loss makes them: 1024 pool states and 1024 best children
    x = torch.cat([s[:1024], tp.tq.step(s[1024:], pool["best"][1024:2048])])
    y = torch.cat([pool["v"][:1024], pool["best_v"][1024:2048]])

    def grads(chunks: int) -> torch.Tensor:
        net.zero_grad(set_to_none=True)
        size = 2048 // chunks
        for c in range(chunks):
            sl = slice(c * size, (c + 1) * size)
            (_rows_loss(t, tv, x[sl], y[sl]) * (size / 2048)).backward()
        return torch.cat([p.grad.reshape(-1) for p in net.parameters() if p.grad is not None])

    g1, g4 = grads(1), grads(4)
    assert torch.allclose(g1, g4, rtol=1e-4, atol=1e-6)
    _ = v_loss


def _rows_loss(task, tv, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The trainer's loss (v_loss's last lines) on given rows: Huber on r = V - H in the puzzle's cost units."""
    import torch.nn.functional as F

    tp = task.tp
    _, _, r = tv.net.encode(*tv.inputs(x))
    y = torch.where(tp.tq.is_goal(x), torch.zeros_like(y), y)
    return F.smooth_l1_loss(r.float() / tp.scale, (y - tv.potential(x)) / tp.scale)


def test_training_steps_lower_the_loss(two) -> None:
    """A few hundred steps of the trainer's update on two puzzles at once lower both losses."""
    import numpy as np

    from core.token_multi import STUDENT_CONFIG
    from core.token_net import TokenNet, TokenNetConfig, TokenValue
    from distil_multi import make_pool, v_loss

    torch.manual_seed(0)
    np.random.seed(0)
    net = TokenNet(TokenNetConfig(**{**STUDENT_CONFIG, "d": 64, "layers": 2, "heads": 4})).to(DEV)
    tvs = {n: TokenValue(net, t.tp, t.baseline) for n, t in two.items()}
    pools = {n: make_pool(t, 20_000, None) for n, t in two.items()}
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)

    def loss_of(name: str) -> float:
        with torch.no_grad():
            return float(np.mean([float(v_loss(two[name], tvs[name], pools[name], 512)) for _ in range(4)]))

    before = {n: loss_of(n) for n in two}
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        for n in two:
            (v_loss(two[n], tvs[n], pools[n], 256) * 0.5).backward()
        opt.step()
    after = {n: loss_of(n) for n in two}
    for n in two:
        assert after[n] < 0.7 * before[n], (n, before[n], after[n])


def test_screen_weights() -> None:
    """Excess length is compared on the states both solved; weights stay between the floor and the cap."""
    from distil_multi import puzzle_weight, row_weight, screen_progress

    s = [{"solved": True, "length": 12}, {"solved": False}, {"solved": True, "length": 30}, {"solved": True, "length": 9}]
    t = [{"solved": True, "length": 10}, {"solved": True, "length": 50}, {"solved": True, "length": 30},
         {"solved": False}]
    unsolved, excess = screen_progress(s, t)
    assert unsolved == pytest.approx(0.25)
    assert excess == pytest.approx(42 / 40 - 1)                 # states 0 and 2 only
    assert screen_progress([{"solved": False}], [{"solved": True, "length": 5}]) == (1.0, None)
    assert puzzle_weight(0.0, 0.0, 0.03, 0.5) == 0.03           # learned: the floor
    assert puzzle_weight(0.0, 0.10, 0.03, 0.5) == pytest.approx(0.10)
    assert puzzle_weight(0.125, 0.98, 0.03, 0.5) == 0.5         # capped
    # an entry written before per-state rows were kept: the mean lengths
    assert row_weight({"solved": 16, "n": 16, "mean_length": 52.8, "teacher_length": 48.0}, 0.03, 0.5) == \
        pytest.approx(0.10)
    assert row_weight({"solved": 14, "n": 16, "mean_length": 153.1, "teacher_length": 77.3}, 0.03, 0.5) == 0.5
