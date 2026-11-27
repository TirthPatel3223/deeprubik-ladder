"""Tokens and the token network (core/tokens.py, core/token_net.py).

Checked against the simulators of the toy puzzle, the Maltese Gear Cube (counters) and the Tangram Cube Extreme
(geometry), and by brute force on the toy's 29,160 states."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from core.ladder import Ladder
from core.token_net import TokenNet, TokenNetConfig, TokenValue
from core.tokens import (F_PHI, TorchPair, build_token_spec, coordinate_maps, coordinate_orbits, effects,
                         frames_for, geometry_features, glued, permute_tokens)
from core.whole import PhaseSampler, TorchBaseline, WholeConfig, WholePuzzle, WholeValue, phased_beam_search
from puzzles.toy.two_face_corners import LADDER
from tests.test_whole import exact_values

DEVICE = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"


def _quiet(_msg: str) -> None:
    pass


@pytest.fixture(scope="module")
def toy_whole(toy):
    puzzle, model, st = toy
    ladder = Ladder(model, st, LADDER, mitm_radius=4, log=_quiet).build()
    wp = WholePuzzle(ladder)
    return puzzle, ladder, wp, build_token_spec(wp)


@pytest.fixture(scope="module")
def toy_states(toy_whole):
    _, _, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    ref = WholeValue(wp, WholeConfig(baseline="none", res_dim=32, num_blocks=1), device=DEVICE, log=_quiet)
    torch.manual_seed(0)
    np.random.seed(0)
    return PhaseSampler(tp, ref.cfg, _quiet).sample(400)


@pytest.mark.parametrize("which", ["toy", "maltese", "tangram"])
def test_coordinate_maps_reproduce_the_simulator(which, request) -> None:
    puzzle, model, _ = request.getfixturevalue(which)
    rng = np.random.default_rng(1)
    for _ in range(20):
        word = rng.integers(0, puzzle.num_moves, 25).tolist()
        src, add = coordinate_maps(model, model.compile(word)[None])
        s = puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, 60).tolist())
        mine = ((s[src[0]].astype(np.int64) + add[0]) % puzzle.modulus).astype(np.uint8)
        assert np.array_equal(mine, puzzle.apply_word(s, word))


def test_effects_are_the_maps_the_other_way_round(maltese) -> None:
    puzzle, model, _ = maltese
    rng = np.random.default_rng(2)
    words = [rng.integers(0, puzzle.num_moves, 15).tolist() for _ in range(10)]
    src, add = coordinate_maps(model, model.compile_many(words))
    dest, shift = effects(src, add)
    d = puzzle.dim
    assert (np.take_along_axis(dest, src, 1) == np.arange(d)).all()
    s = puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, 60).tolist()).astype(np.int64)
    for a, w in enumerate(words):
        child = np.empty(d, dtype=np.int64)
        child[dest[a]] = (s + shift[a]) % puzzle.modulus[dest[a]]        # each content moves to dest, shifted
        assert np.array_equal(child.astype(np.uint8), puzzle.apply_word(s.astype(np.uint8), w))


def test_glued_finds_the_pieces(toy_whole, maltese) -> None:
    _, _, _, spec = toy_whole
    sizes = np.bincount(spec.orbit)[spec.orbit]
    piece = np.rint(spec.tok[:, 3] * 8).astype(int)
    assert (piece[sizes > 1] == 3).all()                 # a moving corner: three stickers
    assert (piece[sizes == 1] == 1).all()                # a sticker that never moves is glued only to itself
    puzzle, model, _ = maltese
    src, add = coordinate_maps(model, model.gens)
    dest, _ = effects(src, add)
    g = glued(dest, coordinate_orbits(dest))
    counters = np.flatnonzero(model.count > 1)
    assert len(counters) == 24
    for c in counters:                                   # each gear's counter moves with its colour, and only that
        partners = np.flatnonzero(g[c] & (model.count == 1))
        assert len(partners) == 1 and partners[0] == c - 24


def test_geometry_features_ignore_rotations_and_reflections() -> None:
    frames, _ = frames_for("tangram_extreme")
    tok, rel = geometry_features(frames, len(frames))
    rng = np.random.default_rng(3)
    for det in (1, -1):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) * det < 0:
            q[:, 0] = -q[:, 0]
        turned = np.concatenate([frames[:, :3] @ q.T, frames[:, 3:] @ q.T], 1)
        tok2, rel2 = geometry_features(turned, len(frames))
        assert np.allclose(tok, tok2, atol=1e-5) and np.allclose(rel, rel2, atol=1e-5)


def test_paired_states_follow_the_simulator(toy_whole) -> None:
    puzzle, ladder, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    x = tp.tq.goal_batch(32)
    acts = torch.randint(0, len(wp.actions), (32, 15), device=DEVICE)
    for t in range(15):
        x = tp.tq.step(x, acts[:, t])
    kids = tp.step_all_phase(x, 1)
    for i in range(32):
        word = [m for a in acts[i].tolist() for m in wp.actions.words[a]]
        vis = puzzle.apply_word(puzzle.goal, word)
        assert np.array_equal(x[i, tp.n_slots:].cpu().numpy(), vis)
        assert np.array_equal(x[i, :tp.n_slots].cpu().numpy(), wp.project(ladder.structure.decode(vis)))
        a = int(tp.ids[1][3])
        kid_vis = puzzle.apply_word(vis, list(wp.actions.words[a]))
        assert np.array_equal(kids[i, 3, tp.n_slots:].cpu().numpy(), kid_vis)
    assert spec.phi.shape[-1] == F_PHI and not spec.phi[~spec.moved].any()


def _random_net(seed: int = 0) -> TokenNet:
    torch.manual_seed(seed)
    net = TokenNet(TokenNetConfig(d=32, layers=2, heads=4, d_effect=8, hidden=16)).to(DEVICE)
    for last in (net.v2, net.a_out):                     # random heads, so the test sees every path
        torch.nn.init.normal_(last.weight, std=0.5)
    return net.eval()


def _outputs(net: TokenNet, wp, spec, states: torch.Tensor):
    tp = TorchPair(wp, spec, DEVICE)
    tv = TokenValue(net, tp, TorchBaseline("none", (), tp.tw), amp=False)
    ph = tp.phase(states)
    rows = torch.nonzero(ph == 1).reshape(-1)
    q, r = tv.q_values(states[rows], 1)
    return q, r


def test_network_ignores_token_order_and_colour_labels(toy_whole, toy_states) -> None:
    _, _, wp, spec = toy_whole
    net = _random_net()
    q, r = _outputs(net, wp, spec, toy_states)
    s = wp.quotient.n_slots
    perm = np.random.default_rng(4).permutation(spec.n_tokens)
    moved = torch.cat([toy_states[:, :s], toy_states[:, s:][:, torch.as_tensor(perm, device=DEVICE)]], 1)
    q2, r2 = _outputs(net, wp, permute_tokens(spec, perm), moved)
    assert torch.allclose(q, q2, atol=1e-4) and torch.allclose(r, r2, atol=1e-4)
    colours = np.random.default_rng(5).permutation(256).astype(np.uint8)     # every colour renamed
    lut = torch.as_tensor(colours, device=DEVICE)
    recoloured = torch.cat([toy_states[:, :s], lut[toy_states[:, s:].long()]], 1)
    q3, r3 = _outputs(net, wp, replace(spec, goal=colours[spec.goal]), recoloured)
    assert torch.allclose(q, q3, atol=1e-4) and torch.allclose(r, r3, atol=1e-4)


def test_every_parameter_learns(toy_whole, toy_states) -> None:
    _, _, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    net = TokenNet(TokenNetConfig(d=32, layers=2, heads=4, d_effect=8, hidden=16)).to(DEVICE)
    tv = TokenValue(net, tp, TorchBaseline("none", (), tp.tw), amp=False)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    rows = torch.nonzero(tp.phase(toy_states) == 1).reshape(-1)
    for _ in range(2):                                   # the heads start at zero, so the trunk learns from step 2
        q, r = tv.q_values(toy_states[rows], 1, grad=True)
        loss = (q - 5.0).pow(2).mean() + (r - 3.0).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    dead = [n for n, p in net.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not dead, f"no gradient reaches {dead}"


def test_search_ranking_children_by_exact_scores_is_optimal(toy_whole) -> None:
    puzzle, ladder, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    _, keys, J = exact_values(wp)
    q = wp.quotient
    s = tp.n_slots

    def exact(states: torch.Tensor) -> torch.Tensor:
        pos = np.searchsorted(keys, q.pack(states[:, :s].cpu().numpy()))
        return torch.as_tensor(J[pos], dtype=torch.float32, device=states.device)

    rng = np.random.default_rng(6)
    for rerank in (1, 3):
        for _ in range(6):
            vis = puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, 200).tolist())
            start = tp.pair_from_visible(vis)
            found = phased_beam_search(tp, exact, start, width=32, weight=1.0, max_steps=200,
                                       child_score=lambda par, k, kids: exact(kids), rerank=rerank)
            assert found is not None
            acts, cost = found
            assert cost == pytest.approx(float(exact(start[None])[0]))
            word = [m for a in acts for m in wp.actions.words[a]]
            assert np.array_equal(puzzle.apply_word(vis, word), puzzle.goal)


def test_q_learning_targets_with_exact_values_are_exact(toy_whole, toy_states) -> None:
    from core.token_q import TokenQ, TokenQConfig

    puzzle, ladder, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    _, keys, J = exact_values(wp)
    q = wp.quotient
    s = tp.n_slots

    def exact(states: torch.Tensor) -> torch.Tensor:
        pos = np.searchsorted(keys, q.pack(states[:, :s].cpu().numpy()))
        return torch.as_tensor(J[pos], dtype=torch.float32, device=states.device)

    ref = WholeValue(wp, WholeConfig(baseline="none", res_dim=32, num_blocks=1), device=DEVICE, log=_quiet)
    trainer = TokenQ(tp, _random_net(), TorchBaseline("none", (), tp.tw), PhaseSampler(tp, ref.cfg, _quiet),
                     TokenQConfig(top=3, explore=2, v_target="greedy"), log=_quiet)
    data = trainer.targets(toy_states, child_value=exact)
    assert set(data) <= set(range(tp.K)) and data
    for k, (par, pos, y, y_v) in data.items():
        kids = tp.step_all_phase(par, k)                                              # (n, A_k, S + D)
        chosen = kids[torch.arange(par.shape[0], device=DEVICE)[:, None], pos]        # (n, m, S + D)
        want = tp.costs[k][pos] + exact(chosen.reshape(-1, chosen.shape[-1])).reshape(pos.shape)
        assert torch.allclose(y, want)
        qon, _ = trainer.online.q_values(par, k)
        greedy = qon.gather(1, pos[:, :1]).squeeze(1)                                  # ties broken either way
        assert torch.allclose(greedy, qon.min(1).values) and torch.equal(y_v, y[:, 0])  # V's target: the greedy child

    trainer.cfg.v_target = "min_top"
    for k, (par, pos, y, y_v) in trainer.targets(toy_states, child_value=exact).items():
        assert torch.equal(y_v, y[:, :3].min(1).values)                                # the best of the top 3

    trainer.cfg.all_below = 8                       # the toy's first phase has 4 actions: every one is chosen
    for k, (par, pos, y, y_v) in trainer.targets(toy_states, child_value=exact).items():
        if tp.ids[k].shape[0] <= 8:
            assert pos.shape[1] == tp.ids[k].shape[0]
            kids = tp.step_all_phase(par, k)
            full = (tp.costs[k][None, :] + exact(kids.reshape(-1, kids.shape[-1])).reshape(par.shape[0], -1)).min(1).values
            assert torch.allclose(y_v, full)                                         # the exact one-step backup


def test_rank_loss_and_cosine_factor() -> None:
    from core.token_q import cosine_factor, rank_loss

    qt = torch.tensor([[3.0, 5.0, 9.0, 4.0], [1.0, 1.5, 7.0, 2.0]])
    assert float(rank_loss(qt, qt, 1.0)) == pytest.approx(0.0, abs=1e-6)
    assert float(rank_loss(qt + torch.tensor([[2.0], [-1.0]]), qt, 1.0)) == pytest.approx(0.0, abs=1e-6)   # row shifts
    swapped = qt[:, [3, 1, 2, 0]]                                     # the best and the second best swapped
    assert float(rank_loss(swapped, qt, 1.0)) > 0
    q = qt.clone().requires_grad_(True)
    rank_loss(q, swapped, 0.5).backward()        # a descent step lowers Q of the target's best (3), raises Q of 0
    assert (q.grad[:, 3] > 0).all() and (q.grad[:, 0] < 0).all()
    worst = torch.tensor([[3.0, 5.0, 20.0, 4.0]])    # an error of 11 on a hopeless action counts far less ...
    assert float(rank_loss(worst, qt[:1], 1.0)) < 0.05 * float(rank_loss(qt[:1, [3, 1, 2, 0]], qt[:1], 1.0))  # ... than a swap
    assert cosine_factor(0.0) == pytest.approx(1.0)
    assert cosine_factor(0.5, 0.0) == pytest.approx(0.5)
    assert cosine_factor(1.0, 0.05) == pytest.approx(0.05) == cosine_factor(3.0, 0.05)
