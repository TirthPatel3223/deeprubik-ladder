"""The multi-puzzle V trainer's mechanics (scripts/distil_multi.py): pools, the loss, gradient accumulation."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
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


class _OnePhase:
    K = 1

    @staticmethod
    def phase(x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], dtype=torch.long, device=x.device)


def _fake_search(tp, value_fn, start, **_kw):
    """Stands in for the beam search: 40 steps of 100 states marked (start, step)."""
    for step in range(40):
        value_fn(torch.tensor([[int(start), step]]).repeat(100, 1))
    return None


def test_teacher_states_are_shared_among_the_scrambles(monkeypatch) -> None:
    """The old collection fills its cap with the first search's first states; ``even`` gives every search its share,
    drawn from the whole of that search."""
    import core.distill as distill

    monkeypatch.setattr(distill, "phased_beam_search", _fake_search)
    torch.manual_seed(0)
    starts = [0, 1, 2, 3]
    kw = dict(keep=1.0, cap=2000, width=8, max_steps=40, time_limit=60.0)
    first = distill.search_states(_OnePhase(), lambda x: x[:, 0], starts, **kw)
    assert first.shape[0] == 2000 and set(first[:, 0].tolist()) == {0} and int(first[:, 1].max()) == 19
    even = distill.search_states(_OnePhase(), lambda x: x[:, 0], starts, even=True, **kw)
    assert even.shape[0] == 2000
    for i in starts:
        steps = even[even[:, 0] == i][:, 1]
        assert steps.shape[0] == 500
        assert (steps >= 20).float().mean() == pytest.approx(0.5, abs=0.1)      # late states as likely as early ones


def test_beam_hook_and_student_states(two) -> None:
    """The beam hook does not change a search; the student's states are what its search kept, at most the cap."""
    from core.distill import beam_states
    from core.whole import phased_beam_search
    from distil_multi import STUDENT_SEED

    t = two["pg_2x2x2"]
    tp = t.tp
    start = tp.pair_from_visible(t.cases(STUDENT_SEED, 1)[0])
    kw = dict(width=16, weight=0.3, max_steps=t.max_steps, rung_keys=True)
    beams: list[torch.Tensor] = []
    assert phased_beam_search(tp, t.teacher, start, on_beam=beams.append, **kw) ==         phased_beam_search(tp, t.teacher, start, **kw)
    assert beams and all(0 < b.shape[0] <= 16 for b in beams)

    states, info = beam_states(tp, t.teacher, [start], 16, t.max_steps, 60.0, 10_000, True)
    assert info["searched"] == 1 and info["solved"] == 1
    assert torch.equal(states, torch.cat(beams))
    few, _ = beam_states(tp, t.teacher, [start], 16, t.max_steps, 60.0, 20, True)
    assert few.shape[0] == 20
    none, info = beam_states(tp, t.teacher, [start], 16, t.max_steps, 0.0, 20, True)
    assert info["searched"] == 0 and none.numel() == 0

    seen = {tuple(v.tolist()) for seed in (1, 7, 11) for v in t.cases(seed, 4)}     # screens, held out, teacher
    for step in (0, 500, 25_572):
        assert not seen & {tuple(v.tolist()) for v in t.cases(STUDENT_SEED + step, 4)}


def test_student_states_in_the_pool(two) -> None:
    """The student's states are labelled by the teacher and get their share of the draws; without them a pool is
    drawn from exactly as before."""
    from distil_multi import make_pool, pool_rows

    t = two["pg_2x2x2"]
    torch.manual_seed(1)
    own = t.sampler.sample(300)
    own = own[~t.tp.tq.is_goal(own)]
    pool = make_pool(t, 3000, None, own, 0.25)
    a, b = pool["own"]
    assert b == pool["states"].shape[0] and b - a == own.shape[0]
    assert sorted(map(tuple, pool["states"][a:b].tolist())) == sorted(map(tuple, own.tolist()))
    assert torch.allclose(pool["v"][a:b], t.teacher(pool["states"][a:b]))
    kids = t.tp.tq.step(pool["states"][a:b], pool["best"][a:b])
    assert torch.allclose(pool["best_v"][a:b], t.teacher(kids))
    dev = pool["states"].device
    for rung_w in (None, np.ones(t.tp.K) / t.tp.K):
        idx = pool_rows(pool, 4000, rung_w, dev)
        assert idx.numel() == 4000 and int((idx >= a).sum()) == 1000 and int(idx.max()) < b

    plain = make_pool(t, 3000, None, None, 0.25)
    assert "own" not in plain and "own" not in make_pool(t, 3000, None, own, 0.0)
    np.random.seed(2)                     # rows are drawn on the host (numpy), so their phases need no GPU read
    got = pool_rows(plain, 100, None, dev)
    np.random.seed(2)
    assert got.tolist() == np.random.randint(0, plain["states"].shape[0], 100).tolist()
    for p in (plain, pool):                                                    # the host's phases are the GPU's
        assert (p["row_phase"] == t.tp.phase(p["states"]).cpu().numpy()).all()


def test_student_search_record(two) -> None:
    """The student's states, and per phase how far its V is from the teacher's on them."""
    from core.token_multi import STUDENT_CONFIG
    from core.token_net import TokenNet, TokenNetConfig, TokenValue
    from distil_multi import student_states

    t = two["pg_2x2x2"]
    torch.manual_seed(0)
    net = TokenNet(TokenNetConfig(**{**STUDENT_CONFIG, "d": 64, "layers": 2, "heads": 4})).to(DEV)
    tv = TokenValue(net, t.tp, t.baseline, amp=False)
    states, row, line = student_states(t, tv, 500, 2, 16, 10.0, 100)
    assert 0 < states.shape[0] <= 100 and row["searched"] >= 1 and "V - teacher" in line
    assert row["phases"]["0"]["states"] == states.shape[0]
    assert row["phases"]["0"]["gap"] == pytest.approx(float((tv.value(states) - t.teacher(states)).mean()), abs=1e-4)


def test_q_labels_in_the_pool(two) -> None:
    """``keep_q`` keeps the teacher's value of every child, for the walk rows and the student's own rows alike."""
    from distil_multi import make_pool

    for t in two.values():
        torch.manual_seed(3)
        own = t.sampler.sample(200)
        own = own[~t.tp.tq.is_goal(own)]
        pool = make_pool(t, 2000, None, own, 0.2, keep_q=True)
        covered = sorted((a, b) for _k, a, b, _q in pool["q"])
        assert covered[0][0] == 0 and covered[-1][1] == pool["states"].shape[0]
        assert all(x[1] == y[0] for x, y in zip(covered, covered[1:]))
        for k, a, b, q in pool["q"]:
            s = pool["states"][a:b][:50]
            kids = t.tp.step_all_phase(s, k)
            want = t.tp.costs[k][None, :] + t.teacher(kids.reshape(-1, kids.shape[-1])).reshape(s.shape[0], -1)
            got = q[:50].float()
            legal = torch.isfinite(got)
            assert bool(legal.any(1).all()) and torch.allclose(got[legal], want[legal], atol=0.1)
            if t.tp.wp.legality is not None:
                assert torch.equal(legal, t.tp.legal_all_phase(s, k))
    assert "q" not in make_pool(two["pg_2x2x2"], 500, None)


def _tiny_net():
    from core.token_multi import STUDENT_CONFIG
    from core.token_net import TokenNet, TokenNetConfig

    torch.manual_seed(0)
    return TokenNet(TokenNetConfig(**{**STUDENT_CONFIG, "d": 64, "layers": 2, "heads": 4})).to(DEV)


def test_q_from_the_encoded_parents(two) -> None:
    """Q from an encoder pass made for V is the Q that ``q_values`` computes itself."""
    from core.token_net import TokenValue

    t = two["pg_2x2x2"]
    net = _tiny_net()
    with torch.no_grad():                                           # a head that is not the zero it starts as
        net.a_out.weight.normal_(0, 0.1)
    tv = TokenValue(net, t.tp, t.baseline, amp=False)
    s = t.sampler.sample(64)
    q, r = tv.q_values(s, 0)
    view, vis = tv.inputs(s)
    with torch.no_grad():
        h, pooled, r2 = net.encode(view, vis)
    q2, _ = tv.q_values(s, 0, encoded=(view, vis, h, pooled, r2))
    assert torch.allclose(q, q2, atol=1e-5) and torch.allclose(r, r2, atol=1e-5)


def test_q_head_trains_only_when_asked(two) -> None:
    """With ``q_weight`` the Q head learns (illegal moves of the sliding puzzle carry no loss); without it the head is
    never touched."""
    from core.token_net import TokenValue
    from distil_multi import make_pool, v_loss

    head = ("u.", "mu.", "a_e.", "a_x.", "a_p.", "a_out.")
    pools = {n: make_pool(t, 8000, None, keep_q=True) for n, t in two.items()}
    for q_weight in (0.0, 1.0):
        net = _tiny_net()
        before = {n: p.detach().clone() for n, p in net.named_parameters() if n.startswith(head)}
        assert before
        tvs = {n: TokenValue(net, t.tp, t.baseline) for n, t in two.items()}
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        first, last = {}, {}
        for step in range(150):
            opt.zero_grad(set_to_none=True)
            for n, t in two.items():
                parts: dict = {}
                loss = v_loss(t, tvs[n], pools[n], 256, None, q_weight, parts)
                assert bool(torch.isfinite(loss))
                (loss * 0.5).backward()
                if parts:
                    last[n] = float(parts["q"])
                    first.setdefault(n, last[n])
            opt.step()
        changed = [n for n, p in net.named_parameters() if n in before and not torch.equal(p.detach(), before[n])]
        if q_weight == 0.0:
            assert not changed and not first
        else:
            assert set(changed) == set(before)
            assert all(last[n] < 0.8 * first[n] for n in two), (first, last)


def test_student_search_with_the_q_head(two, monkeypatch) -> None:
    """"q" searches with the Q head's child scores and re-values ``rerank`` x width of them; "v" never asks it."""
    import distil_multi
    from core.token_net import TokenValue

    t = two["pg_2x2x2"]
    tv = TokenValue(_tiny_net(), t.tp, t.baseline, amp=False)
    asked: list[int] = []
    real = tv.child_score
    monkeypatch.setattr(tv, "child_score", lambda p, k, kids: asked.append(p.shape[0]) or real(p, k, kids))
    states, row, _line = distil_multi.student_states(t, tv, 500, 2, 16, 10.0, 100)
    assert not asked and states.shape[0] > 0
    states, row, _line = distil_multi.student_states(t, tv, 500, 2, 16, 10.0, 100, "q")
    assert asked and max(asked) <= 16 and 0 < states.shape[0] <= 100 and row["searched"] >= 1

    got: list = []
    monkeypatch.setattr(distil_multi, "beam_states",
                        lambda *a: got.append(a) or (torch.empty(0), {"searched": 0, "solved": 0, "seconds": 0.0}))
    distil_multi.student_states(t, tv, 0, 1, 16, 1.0, 10, "q", 3)
    distil_multi.student_states(t, tv, 0, 1, 16, 1.0, 10, "v", 3)
    assert got[0][-2:] == (tv.child_score, 3) and got[1][-2:] == (None, 1)


def test_frontier_states_record_what_the_search_sees(two) -> None:
    """--search-pool frontier: kept states and one unselected child of each (paired), the valued states, and the
    per-search cap."""
    from core.distill import frontier_states
    from distil_multi import STUDENT_SEED

    t = two["pg_2x2x2"]
    tp = t.tp
    starts = [tp.pair_from_visible(v) for v in t.cases(STUDENT_SEED, 3)]
    torch.manual_seed(0)
    sets, info = frontier_states(tp, t.teacher, starts, 16, t.max_steps, 60.0, 30.0, 8, True)
    assert info["searched"] == 3 and info["solved"] == 3 and info["capped"] == 0
    kept, free, short = sets["kept"], sets["free"], sets["short"]
    assert kept.shape[0] == free.shape[0] > 0 and short.shape[0] > 0
    ph = tp.phase(kept)
    for i in range(kept.shape[0]):                       # each unselected state is a child of its kept state
        kids = tp.step_all_phase(kept[i:i + 1], int(ph[i]))[0]
        assert bool((kids == free[i]).all(1).any())
    assert not bool(tp.tq.is_goal(kept).any())

    _sets, info = frontier_states(tp, t.teacher, starts, 16, t.max_steps, 60.0, 0.0, 8, True)
    assert info["capped"] == info["searched"] == 3 and info["solved"] == 0
    _sets, info = frontier_states(tp, t.teacher, starts, 16, t.max_steps, 0.0, 30.0, 8, True)
    assert info["searched"] == 0


def test_frontier_states_with_the_q_head(two) -> None:
    """With the Q head shortlisting, V values at most rerank x width states a step, and the shortlist is sampled."""
    from core.distill import frontier_states
    from core.token_net import TokenValue
    from distil_multi import STUDENT_SEED

    t = two["pg_2x2x2"]
    tv = TokenValue(_tiny_net(), t.tp, t.baseline, amp=False)
    starts = [t.tp.pair_from_visible(v) for v in t.cases(STUDENT_SEED, 1)]
    valued: list[int] = []

    def value(x):
        valued.append(x.shape[0])
        return tv.value(x)

    sets, info = frontier_states(t.tp, value, starts, 16, t.max_steps, 30.0, 30.0, 5, True,
                                 child_score=tv.child_score, rerank=2)
    assert info["searched"] == 1 and valued and max(valued) <= 32
    assert 0 < sets["short"].shape[0] <= 5 * len(valued)


def test_replay_buffer() -> None:
    """The buffer keeps the newest states, oldest dropped first; a sample has no repeats."""
    from distil_multi import buffer_add, buffer_sample

    a = torch.arange(10, dtype=torch.uint8)[:, None].repeat(1, 3)
    b = torch.arange(10, 16, dtype=torch.uint8)[:, None].repeat(1, 3)
    buf = buffer_add(None, a, 8)
    assert buf[:, 0].tolist() == list(range(2, 10))
    buf = buffer_add(buf, b, 8)
    assert buf[:, 0].tolist() == list(range(8, 16))
    got = buffer_sample(buf, 5, "cpu")
    assert got.shape == (5, 3) and len(set(got[:, 0].tolist())) == 5
    assert buffer_sample(buf, 100, "cpu").shape[0] == 8 and buffer_sample(None, 5, "cpu") is None


def test_frontier_round_record(two) -> None:
    """One puzzle's round: states for the buffer on the CPU, and per phase V minus the teacher on each set."""
    from core.token_net import TokenValue
    from distil_multi import frontier_round

    t = two["pg_2x2x2"]
    tv = TokenValue(_tiny_net(), t.tp, t.baseline, amp=False)
    states, row, line = frontier_round(t, tv, 500, 10.0, 5.0, 16, 8, "q", 2, scrambles=2)
    assert states.device.type == "cpu" and states.shape[0] == row["states"] > 0
    assert row["searched"] >= 1 and "V - teacher" in line
    ph = row["phases"]["0"]
    assert {"kept", "free", "kept_sd", "free_sd", "states"} <= set(ph)


def test_q_loss_absolute_weight(two) -> None:
    """--q-abs-weight changes only the absolute term of the Q head's loss."""
    from core.token_net import TokenValue
    from distil_multi import make_pool, v_loss

    t = two["pg_2x2x2"]
    tv = TokenValue(_tiny_net(), t.tp, t.baseline, amp=False)
    torch.manual_seed(5)
    pool = make_pool(t, 500, None, keep_q=True)
    out = []
    for w in (0.0, 0.5, 1.0):
        parts: dict = {}
        torch.manual_seed(6)
        np.random.seed(6)                      # the rows are drawn on the host
        v_loss(t, tv, pool, 128, None, 1.0, parts, w)
        out.append(float(parts["q"]))
    assert out[0] < out[1] < out[2]
    assert out[2] - out[1] == pytest.approx(out[1] - out[0], rel=1e-3)


def _ladder_of(task):
    from core.ladder_teacher import LadderTeacher

    return next(c.cell_contents for c in task.teacher.__closure__ if isinstance(c.cell_contents, LadderTeacher))


@pytest.fixture(scope="module")
def multi():
    """Puzzles of several phases: the Pyraminx (tables only) and the 3x3x3 (learned rungs and a table)."""
    from distil_multi import TASKS

    if not (ROOT / "data/corpus/ladders/pg_3x3x3").exists():
        pytest.skip("the corpus ladders are not built here")
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return {n: TASKS[n][1](DEV, lambda _m: None) for n in ("pg_pyraminx", "pg_3x3x3")}
    finally:
        os.chdir(cwd)


def test_ladder_teacher_small_batches_agree(multi) -> None:
    """The ladder teacher's small-batch path (every rung on every state, no GPU read) gives the values and table
    misses of its phase-by-phase path."""
    for t in multi.values():
        lt = _ladder_of(t)
        torch.manual_seed(7)
        x = t.sampler.sample(3000)
        kids = t.tp.tq.step(x, t.tp.ids[0][torch.zeros(x.shape[0], dtype=torch.long, device=x.device)])
        for states in (x, kids, t.tp.tq.goal_batch(4)):
            lt.misses = 0
            small = lt.value(states)
            m_small = lt.misses
            lt.misses, lt.SELECT_ALL = 0, 0
            try:
                big = lt.value(states)
            finally:
                del lt.SELECT_ALL                               # back to the class's value
            assert torch.allclose(small, big, atol=1e-4) and m_small == lt.misses


def test_row_phases_on_the_host(multi) -> None:
    """A pool's host-side phases are the GPU's, own rows included, and the loss trains on several phases."""
    from distil_multi import make_pool, rows_host, v_loss
    from core.token_net import TokenValue

    for t in multi.values():
        torch.manual_seed(8)
        own = t.sampler.sample(500)
        own = own[~t.tp.tq.is_goal(own)]
        pool = make_pool(t, 3000, None, own, 0.3, keep_q=True)
        assert (pool["row_phase"] == t.tp.phase(pool["states"]).cpu().numpy()).all()
        assert len(set(pool["row_phase"].tolist())) == t.tp.K
        np.random.seed(0)
        rows = rows_host(pool, 1000, np.ones(t.tp.K) / t.tp.K)
        assert rows.dtype.kind == "i" and len(set(pool["row_phase"][rows].tolist())) == t.tp.K
        tv = TokenValue(_tiny_net(), t.tp, t.baseline, amp=False)
        parts: dict = {}
        loss = v_loss(t, tv, pool, 256, np.ones(t.tp.K) / t.tp.K, 1.0, parts, 1.0)
        loss.backward()
        assert torch.isfinite(loss) and float(parts["q"]) > 0


def test_v_loss_labels_are_the_teachers(multi) -> None:
    """Each child the loss trains on is labelled with exactly the teacher's value (the best child's from the pool)."""
    import distil_multi
    from core.token_net import TokenValue

    t = multi["pg_3x3x3"]
    torch.manual_seed(9)
    pool = distil_multi.make_pool(t, 2000, None, keep_q=True)
    tv = TokenValue(_tiny_net(), t.tp, t.baseline, amp=False)
    seen = {}
    real = torch.nn.functional.smooth_l1_loss

    def spy(a, b, **kw):
        seen.setdefault("target", b.detach())
        return real(a, b, **kw)

    distil_multi.F.smooth_l1_loss = spy
    try:
        captured = {}
        orig_cat = torch.cat

        def cat_spy(xs, *a, **kw):
            out = orig_cat(xs, *a, **kw)
            if len(xs) == 2 and xs[0].dim() == 2 and "x" not in captured:
                captured["x"] = out
            return out

        torch.cat = cat_spy
        try:
            distil_multi.v_loss(t, tv, pool, 512, None, 0.0)
        finally:
            torch.cat = orig_cat
    finally:
        distil_multi.F.smooth_l1_loss = real
    x = captured["x"]
    want = torch.where(t.tp.tq.is_goal(x), torch.zeros(x.shape[0], device=x.device), t.teacher(x))
    got = seen["target"] * t.tp.scale + tv.potential(x)
    assert torch.allclose(got, want, atol=1e-3)


def _tiny_cfg(**kw):
    from core.token_multi import STUDENT_CONFIG
    from core.token_net import TokenNetConfig

    return TokenNetConfig(**{**STUDENT_CONFIG, "d": 64, "layers": 2, "heads": 4, "d_dec": 32, "dec_heads": 4, **kw})


def test_init_with_a_new_decoder(tmp_path) -> None:
    """From a network with the MLP advantage head: every trained tensor loads, the decoder's are new, and A starts
    at 0 again; the new tensors get their own learning rate. The same form loads whole."""
    from core.token_net import TokenNet
    from distil_multi import init_from, param_groups

    torch.manual_seed(0)
    old = TokenNet(_tiny_cfg()).to(DEV)
    with torch.no_grad():
        old.a_out.weight.normal_(0, 0.1)
    path = tmp_path / "old.pt"
    torch.save({"net": old.state_dict(), "config": old.config()}, path)

    torch.manual_seed(1)
    net = TokenNet(_tiny_cfg(dec_layers=2)).to(DEV)
    new, unused = init_from(net, path, DEV)
    assert {"a_out.weight", "a_out.bias", "act_in.weight", "dec.0.q.weight", "dec.1.kv.weight",
            "blocks.1.ff_gen.ff1.weight"} <= new
    assert not any(n.startswith(("blocks.0.", "inp.", "v1.", "v2.", "u.", "mu.")) for n in new)
    assert {"a_e.weight", "a_x.weight", "a_p.weight"} <= set(unused)
    assert torch.count_nonzero(net.a_out.weight) == 0 and torch.count_nonzero(net.a_out.bias) == 0
    for n, p in old.state_dict().items():
        if n in net.state_dict() and n not in new:
            assert torch.equal(net.state_dict()[n], p), n
    groups = param_groups(net, new, 2.5)
    assert [g["lr_mult"] for g in groups] == [1.0, 2.5]
    assert sum(len(g["params"]) for g in groups) == len(list(net.parameters()))
    assert {id(p) for p in groups[1]["params"]} == {id(p) for n, p in net.named_parameters() if n in new}

    same = TokenNet(_tiny_cfg()).to(DEV)
    new2, unused2 = init_from(same, path, DEV)
    assert not new2 and not unused2 and torch.equal(same.a_out.weight, old.a_out.weight)
    assert len(param_groups(same, new2, 2.5)) == 1


def test_decoder_q_head_trains(two) -> None:
    """The action decoder learns the teacher's Q from the same loss as the MLP head, and its gradient reaches the
    decoder."""
    from core.token_net import TokenNet, TokenValue
    from distil_multi import make_pool, v_loss

    torch.manual_seed(0)
    np.random.seed(0)
    net = TokenNet(_tiny_cfg(dec_layers=2)).to(DEV)
    pools = {n: make_pool(t, 8000, None, keep_q=True) for n, t in two.items()}
    tvs = {n: TokenValue(net, t.tp, t.baseline) for n, t in two.items()}
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    first, last = {}, {}
    for step in range(150):
        opt.zero_grad(set_to_none=True)
        for n, t in two.items():
            parts: dict = {}
            loss = v_loss(t, tvs[n], pools[n], 256, None, 1.0, parts)
            assert bool(torch.isfinite(loss))
            (loss * 0.5).backward()
            last[n] = float(parts["q"])
            first.setdefault(n, last[n])
        if step == 5:                        # at step 0 a_out is zero, so only it has a gradient
            assert all(p.grad is not None and bool(p.grad.abs().sum() > 0)
                       for n, p in net.named_parameters() if n.startswith(("dec.", "act_in.", "a_hid.")))
        opt.step()
    assert all(last[n] < 0.8 * first[n] for n in two), (first, last)
