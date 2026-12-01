"""Piece tokens (core/pieces.py): exact stepping, home distances, effects, and the network's invariances."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from core.ladder import Ladder
from core.pieces import build_piece_spec
from core.token_net import TokenNet, TokenNetConfig, TokenValue
from core.tokens import TorchPair, build_token_spec, geometry_for
from core.whole import PhaseSampler, TorchBaseline, WholeConfig, WholePuzzle, WholeValue
from puzzles.toy.two_face_corners import LADDER

DEVICE = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"


def _quiet(_m: str) -> None:
    pass


def _pair(puzzle, model, st, specs, name):
    ladder = Ladder(model, st, specs, mitm_radius=4, log=_quiet).build()
    wp = WholePuzzle(ladder)
    frames, empty, axes = geometry_for(name)
    tp = TorchPair(wp, build_token_spec(wp, frames, empty, axes=axes), DEVICE,
                   pieces=build_piece_spec(wp, frames, axes))
    return ladder, wp, tp


@pytest.fixture(scope="module")
def toy_pieces(toy):
    puzzle, model, st = toy
    return (puzzle,) + _pair(puzzle, model, st, LADDER, "toy")


@pytest.fixture(scope="module")
def maltese_pieces(maltese):
    from puzzles.maltese_gear.ladder import TABLE_LADDER

    puzzle, model, st = maltese
    return (puzzle,) + _pair(puzzle, model, st, TABLE_LADDER[:1], "maltese")


@pytest.mark.parametrize("which", ["toy_pieces", "maltese_pieces"])
def test_piece_classes_follow_the_simulator(which, request) -> None:
    """Stepped piece classes equal the classes decoded from the stepped sticker state, for every action."""
    puzzle, ladder, wp, tp = request.getfixturevalue(which)
    rng = np.random.default_rng(0)
    for _ in range(6):
        vis = puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, 60).tolist())
        start = tp.pair_from_visible(vis)
        acts = torch.as_tensor(rng.integers(0, len(wp.actions), 8), device=DEVICE)
        stepped = tp.tq.step(start[None].expand(8, -1).contiguous(), acts)
        for i, a in enumerate(acts.tolist()):
            want = tp.pair_from_visible(puzzle.apply_word(vis, list(wp.actions.words[a])))
            assert torch.equal(stepped[i], want)
        k = int(tp.phase(start[None])[0])
        if k < tp.K:
            kids = tp.step_all_phase(start[None], k)[0]
            for j in range(0, kids.shape[0], max(1, kids.shape[0] // 10)):
                a = int(tp.ids[k][j])
                want = tp.pair_from_visible(puzzle.apply_word(vis, list(wp.actions.words[a])))
                assert torch.equal(kids[j], want)


def test_maltese_pieces_and_homes(maltese_pieces) -> None:
    """73 tokens: 7 corners, 18 ring pieces, 24 gear colours, 24 gear rotations. At the goal every piece is home at
    distance 0; a gear colour has 4 identical twins, so it has 4 valid homes."""
    puzzle, ladder, wp, tp = maltese_pieces
    spec = tp.pieces_spec
    sizes = sorted(np.bincount(spec.orbit).tolist())
    assert sizes == [7, 18, 24, 24] and spec.n_tokens == 73
    goal = tp.pview.goal
    dyn, match = tp.pview.token_inputs(goal[None].to(torch.uint8))
    assert bool((dyn[0, :, 0] == 1).all())                                  # all correct
    assert int(spec.home[np.arange(73), spec.goal].max()) == 0              # all home
    homes = match[0].sum(1).cpu().numpy()
    by_orbit = {int(o): sorted(set(homes[spec.orbit == o].tolist())) for o in np.unique(spec.orbit)}
    assert any(v == [4] for v in by_orbit.values())                          # the gear colours: 4 twins each
    assert any(v == [1] for v in by_orbit.values())                          # the corners: each unique


@pytest.mark.parametrize("which", ["toy_pieces", "maltese_pieces"])
def test_no_two_classes_look_the_same_to_the_network(which, request) -> None:
    """Every class a slot can hold gives a distinct token input (dynamic features and home relation), so the
    tokens lose nothing the feature classes know. A turn measured against a neighbouring home once made two of a
    Maltese gear's four rotations identical."""
    _puzzle, _ladder, _wp, tp = request.getfixturevalue(which)
    pv, spec = tp.pview, tp.pieces_spec
    for b in range(spec.n_tokens):
        n = int(spec.radix[b])
        p = pv.goal[None].expand(n, -1).clone()
        p[:, b] = torch.arange(n, device=p.device)
        dyn, match = pv.token_inputs(p.to(torch.uint8))
        rows = torch.cat([dyn[:, b], match[:, b].float()], 1)
        assert torch.unique(rows, dim=0).shape[0] == n, f"slot {b}: {n} classes, fewer distinct inputs"


def test_piece_effect_relations_are_the_children(toy_pieces) -> None:
    puzzle, ladder, wp, tp = toy_pieces
    ref = WholeValue(wp, WholeConfig(baseline="none", res_dim=32, num_blocks=1), device=DEVICE, log=_quiet)
    torch.manual_seed(0)
    st = PhaseSampler(tp, ref.cfg, _quiet).sample(300)
    pv = tp.pview
    for k in range(tp.K):
        par = st[tp.phase(st) == k][:20]
        if par.shape[0] == 0:
            continue
        kids = tp.step_all_phase(par, k)
        p, pk = tp.piece_state(par).long(), tp.piece_state(kids).long()          # (n, T), (n, A, T)
        eff = pv.effect_relations(tp.piece_state(par), k)
        dest = pv.dest_k[k]
        n = p.shape[0]
        at_dest = pk.gather(2, dest[None].expand(n, -1, -1))
        lands = at_dest == pv.goal[dest][None]
        was = (p == pv.goal)[:, None, :]
        m = pv.moved[k][None].expand_as(lands)
        assert torch.equal(eff[..., 0].bool(), m)
        assert torch.equal(eff[..., 1].bool(), m & lands & ~was)
        assert torch.equal(eff[..., 2].bool(), m & ~lands & was)
        hp = pv.home[pv.ar[None], p]
        hc = pv.home[dest[None].expand(n, -1, -1), at_dest]
        want = torch.where(m, (hc - hp[:, None, :]).float() / 4, torch.zeros(()))
        assert torch.allclose(eff[..., 4], want)


@pytest.mark.parametrize("variant", [dict(), dict(generators=True, dec_layers=2)])
def test_piece_network_learns_and_ignores_recolouring(toy_pieces, variant) -> None:
    from dataclasses import replace

    puzzle, ladder, wp, tp = toy_pieces
    torch.manual_seed(0)
    net = TokenNet(TokenNetConfig(d=32, layers=2, heads=4, d_effect=8, hidden=16, d_dec=16, dec_heads=2, pieces=True,
                                  **variant)).to(DEVICE)
    tv = TokenValue(net, tp, TorchBaseline("none", (), tp.tw), amp=False)
    ref = WholeValue(wp, WholeConfig(baseline="none", res_dim=32, num_blocks=1), device=DEVICE, log=_quiet)
    st = PhaseSampler(tp, ref.cfg, _quiet).sample(300)
    rows = torch.nonzero(tp.phase(st) == 1).reshape(-1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(2):
        q, r = tv.q_values(st[rows], 1, grad=True)
        loss = (q - tp.costs[1][None, :] - 5.0).pow(2).mean() + (r - 3.0).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    constant = {"rel_bias.bias", "pool.bias"} | ({"eff_bias.bias"} if not variant.get("generators") else set())
    dead = [n for n, p in net.named_parameters()
            if n not in constant and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    assert not dead, f"no gradient reaches {dead}"
    # recolouring the puzzle changes nothing: piece classes come from looks relative to the goal
    net.eval()
    q1, _ = tv.q_values(st[rows][:16], 1)
    colours = np.random.default_rng(5).permutation(256).astype(np.uint8)
    spec2 = replace(tp.spec, goal=colours[tp.spec.goal])
    tp2 = TorchPair(wp, spec2, DEVICE, pieces=tp.pieces_spec)
    s = tp.n_slots
    lut = torch.as_tensor(colours, device=DEVICE)
    st2 = st[rows][:16].clone()
    st2[:, s:tp.v_end] = lut[st2[:, s:tp.v_end].long()]
    q2, _ = TokenValue(net, tp2, TorchBaseline("none", (), tp2.tw), amp=False).q_values(st2, 1)
    assert torch.allclose(q1, q2, atol=1e-4)
