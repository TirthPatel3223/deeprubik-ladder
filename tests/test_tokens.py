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
from core.tokens import (DIST_CAP, F_PHI, TorchPair, build_token_spec, coordinate_maps, coordinate_orbits, effects,
                         frames_for, geometry_features, geometry_for, glued, permute_tokens)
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


def test_home_distances_by_brute_force(toy_whole, toy_states) -> None:
    _, _, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    vis = tp.visible(toy_states)
    d = tp.home_distance(vis).cpu().numpy()
    v = vis.cpu().numpy()
    for b in range(0, v.shape[0], 7):
        for p in range(spec.n_tokens):
            homes = np.flatnonzero(spec.match_mask[p] & (spec.goal == v[b, p]))
            want = 0 if spec.counter[p] else (int(spec.dist[p, homes].min()) if homes.size else DIST_CAP)
            assert d[b, p] == want
    assert d.any() and not tp.home_distance(tp.visible(tp.tq.goal_batch(1))).any()   # at the goal all are home
    f = tp.home_inputs(vis).cpu().numpy()
    assert np.array_equal(f[..., :3], np.stack([d == 1, d == 2, d == 3], -1).astype(np.float32))
    assert np.allclose(f[..., 3], np.where(d < DIST_CAP, np.exp(-d / 2), 0.0), atol=1e-6)
    # each child's extra feature is the change of the summed distances, over 8; the other features are unchanged
    par = toy_states[torch.nonzero(tp.phase(toy_states) == 1).reshape(-1)[:20]]
    kids = tp.step_all_phase(par, 1)
    none = TorchBaseline("none", (), tp.tw)
    x, _ = tp.child_features(par, kids, 1, none, home=True)
    x0, _ = tp.child_features(par, kids, 1, none)
    sum_p = tp.home_distance(tp.visible(par)).sum(1)
    sum_c = tp.home_distance(tp.visible(kids.reshape(-1, kids.shape[-1]))).sum(1).reshape(kids.shape[0], -1)
    assert torch.allclose(x[..., -1] * 8, (sum_c - sum_p[:, None]).float())
    assert torch.equal(x[..., :-1], x0)


def test_generators_are_the_turning_regions(toy, maltese, tangram) -> None:
    """Moves that are powers of one permutation form one generator: Tangram U U' | D D' | F | R | L, Maltese
    U U' | L L' | F F'. Geometry gives their axes: the Tangram's U and D lie on one line, its flips 120 deg apart."""
    from core.tokens import generator_families

    want = {"toy": ([0, 0, 1, 1], [1, -1, 1, -1]), "maltese": ([0, 0, 1, 1, 2, 2], [1, -1, 1, -1, 1, -1]),
            "tangram": ([0, 0, 1, 1, 2, 3, 4], [1, -1, 1, -1, 1, 1, 1])}
    for name, (puzzle, model, _) in (("toy", toy), ("maltese", maltese), ("tangram", tangram)):
        family, amount, order, canon = generator_families(model.gens)
        assert (family.tolist(), amount.tolist()) == want[name], name
        for m in range(model.num_moves):                       # every move is its generator to its amount
            g = model.gens[canon[family[m]]]
            t = np.arange(model.n)
            for _ in range(amount[m] % order[family[m]]):
                t = t[g]
            assert np.array_equal(t, model.gens[m])
    _, _, axes = geometry_for("tangram_extreme")
    u, d, f, r = (rotation_axis_of(axes, n) for n in ("U", "D", "F", "R"))
    assert u @ d == pytest.approx(-1.0) and abs(f @ r) == pytest.approx(0.5) and abs(u @ f) == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(rotation_axis_of(axes, "U'"), -u)


def rotation_axis_of(axes: dict, name: str) -> np.ndarray:
    a = np.asarray(axes[name], dtype=float)
    return a / np.linalg.norm(a)


def test_generator_relations_ignore_rotations(tangram) -> None:
    from core.tokens import coordinate_maps as cm, effects as ef, generator_features

    _, model, _ = tangram
    frames, _, axes = geometry_for("tangram_extreme")
    dest, shift = ef(*cm(model, model.gens))
    base = generator_features(model, dest, shift, frames, axes)
    assert base["gen"][:, -1].all() and base["pg"][..., 2].all()          # geometry is there
    q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    turned = generator_features(model, dest, shift, np.concatenate([frames[:, :3] @ q.T, frames[:, 3:] @ q.T], 1),
                                {k: q @ v for k, v in axes.items()})
    for key in ("gen", "pg", "gg"):
        assert np.allclose(base[key], turned[key], atol=1e-5), key
    # "moved by" is the generator's own region: exactly what its move changes
    assert np.array_equal(base["pg"][..., 0].astype(bool), base["moved"])


def test_effect_relations_are_the_children(toy_whole, toy_states) -> None:
    """Per action and position: lands / leaves / stays home and the change of home distance, against the child."""
    _, _, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    for k in range(tp.K):
        par = toy_states[tp.phase(toy_states) == k][:30]
        if par.shape[0] == 0:
            continue
        kids = tp.step_all_phase(par, k)
        vis, kv = tp.visible(par), tp.visible(kids)                       # (n, D), (n, A, D)
        eff = tp.effect_relations(vis, k)
        dest = tp.dest_k[k]
        n, a = kids.shape[0], kids.shape[1]
        at_dest = kv.gather(2, dest[None].expand(n, -1, -1))              # child's value where p's content went
        lands = at_dest == tp.vgoal[dest][None]
        was = (vis == tp.vgoal)[:, None, :].expand_as(lands)
        m = tp.moved[k][None].expand_as(lands)
        assert torch.equal(eff[..., 0].bool(), m)
        assert torch.equal(eff[..., 1].bool(), m & lands & ~was)
        assert torch.equal(eff[..., 2].bool(), m & ~lands & was)
        assert torch.equal(eff[..., 3].bool(), m & lands & was)
        hp = tp.home_distance(vis)
        hc = tp.home_distance(kv.reshape(n * a, -1)).reshape(n, a, -1).gather(2, dest[None].expand(n, -1, -1))
        want = torch.where(m & ~tp.counter[None, None], (hc - hp[:, None, :]).float() / 4, torch.zeros(()))
        assert torch.allclose(eff[..., 4], want)


NET_VARIANTS = [dict(), dict(generators=True), dict(generators=True, dec_layers=2), dict(dec_layers=1)]


def _random_net(seed: int = 0, home: bool = False, **variant) -> TokenNet:
    torch.manual_seed(seed)
    net = TokenNet(TokenNetConfig(d=32, layers=2, heads=4, d_effect=8, hidden=16, home=home, d_dec=16, dec_heads=2,
                                  **variant)).to(DEVICE)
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


@pytest.mark.parametrize("variant", NET_VARIANTS)
@pytest.mark.parametrize("home", [False, True])
def test_network_ignores_token_order_and_colour_labels(toy_whole, toy_states, home, variant) -> None:
    from core.tokens import permute_generators

    _, _, wp, spec = toy_whole
    net = _random_net(home=home, **variant)
    q, r = _outputs(net, wp, spec, toy_states)
    s = wp.quotient.n_slots
    perm = np.random.default_rng(4).permutation(spec.n_tokens)
    moved = torch.cat([toy_states[:, :s], toy_states[:, s:][:, torch.as_tensor(perm, device=DEVICE)]], 1)
    q2, r2 = _outputs(net, wp, permute_generators(permute_tokens(spec, perm), [1, 0]), moved)
    assert torch.allclose(q, q2, atol=1e-4) and torch.allclose(r, r2, atol=1e-4)
    colours = np.random.default_rng(5).permutation(256).astype(np.uint8)     # every colour renamed
    lut = torch.as_tensor(colours, device=DEVICE)
    recoloured = torch.cat([toy_states[:, :s], lut[toy_states[:, s:].long()]], 1)
    q3, r3 = _outputs(net, wp, replace(spec, goal=colours[spec.goal]), recoloured)
    assert torch.allclose(q, q3, atol=1e-4) and torch.allclose(r, r3, atol=1e-4)


@pytest.mark.parametrize("variant", NET_VARIANTS)
@pytest.mark.parametrize("home", [False, True])
def test_every_parameter_learns(toy_whole, toy_states, home, variant) -> None:
    _, _, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    net = TokenNet(TokenNetConfig(d=32, layers=2, heads=4, d_effect=8, hidden=16, home=home, d_dec=16, dec_heads=2,
                                  **variant)).to(DEVICE)
    tv = TokenValue(net, tp, TorchBaseline("none", (), tp.tw), amp=False)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    rows = torch.nonzero(tp.phase(toy_states) == 1).reshape(-1)
    for _ in range(2):                                   # the heads start at zero, so the trunk learns from step 2
        q, r = tv.q_values(toy_states[rows], 1, grad=True)
        # targets above every action's cost: below it, Q = max(Q, c(a)) can clamp every action and leave A no gradient
        loss = (q - tp.costs[1][None, :] - 5.0).pow(2).mean() + (r - 3.0).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    # rel_bias's bias adds one constant per head to every attention score, which softmax ignores: its gradient is
    # zero up to rounding, so whether it is exactly 0 depends on the random state the earlier tests leave
    # so does pool's bias (one constant per state in the pooling softmax); without generator columns the same holds
    # for eff_bias's bias in the action decoder
    constant = {"rel_bias.bias", "pool.bias"} | ({"eff_bias.bias"} if not variant.get("generators") else set())
    dead = [n for n, p in net.named_parameters()
            if n not in constant and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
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


def test_rung_keyed_search_on_paired_states_solves(toy_whole) -> None:
    """Rung keys hash the whole-puzzle half of a paired state (its tq.hash reads only the visible half), so the
    search on a TorchPair still keeps distinct states apart and solves, with Q ranking or V on every child."""
    puzzle, ladder, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    _, keys, J = exact_values(wp)
    q = wp.quotient
    s = tp.n_slots

    def exact(states: torch.Tensor) -> torch.Tensor:
        pos = np.searchsorted(keys, q.pack(states[:, :s].cpu().numpy()))
        return torch.as_tensor(J[pos], dtype=torch.float32, device=states.device)

    rng = np.random.default_rng(8)
    for child_score in (None, lambda par, k, kids: exact(kids)):
        for _ in range(6):
            vis = puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, 200).tolist())
            start = tp.pair_from_visible(vis)
            found = phased_beam_search(tp, exact, start, width=32, weight=1.0, max_steps=200,
                                       child_score=child_score, rung_keys=True)
            assert found is not None
            acts, cost = found
            assert cost >= float(exact(start[None])[0]) - 1e-6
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


def _toy_trainer(tp, wp, **q):
    from core.token_q import TokenQ, TokenQConfig

    ref = WholeValue(wp, WholeConfig(baseline="none", res_dim=32, num_blocks=1), device=DEVICE, log=_quiet)
    return TokenQ(tp, _random_net(), TorchBaseline("none", (), tp.tw), PhaseSampler(tp, ref.cfg, _quiet),
                  TokenQConfig(**q), log=_quiet)


def test_two_step_targets_leave_exact_values_exact(toy_whole, toy_states) -> None:
    """With the exact masked cost-to-go, a second step can never find a cheaper path (Bellman's equation), so the
    limited-horizon targets equal the one-step ones."""
    puzzle, ladder, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    _, keys, J = exact_values(wp)
    q, s = wp.quotient, tp.n_slots

    def exact(states: torch.Tensor) -> torch.Tensor:
        pos = np.searchsorted(keys, q.pack(states[:, :s].cpu().numpy()))
        return torch.as_tensor(J[pos], dtype=torch.float32, device=states.device)

    one = _toy_trainer(tp, wp, top=3, explore=2, all_below=8)
    two = _toy_trainer(tp, wp, top=3, explore=2, all_below=8, horizon=2, h_top=3, h_inner=4)
    two.net.load_state_dict(one.net.state_dict())          # the same online choices
    torch.manual_seed(5)
    a = one.targets(toy_states, child_value=exact)
    torch.manual_seed(5)
    b = two.targets(toy_states, child_value=exact)
    for k in a:
        assert torch.equal(a[k][1], b[k][1])
        torch.testing.assert_close(a[k][2], b[k][2])
        torch.testing.assert_close(a[k][3], b[k][3])


def test_two_step_targets_find_the_goal_two_moves_away_without_values(toy_whole) -> None:
    """With a flat value (100 off the goal) and no valued second step, a child's target is c(a) + the cheapest of
    its own actions that reaches the goal, whenever one does: found by stepping alone."""
    puzzle, ladder, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)

    def flat(states: torch.Tensor) -> torch.Tensor:
        return torch.where(tp.tq.is_goal(states), 0.0, 100.0)

    rng = np.random.default_rng(4)
    par = torch.stack([tp.pair_from_visible(puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, d).tolist()))
                       for d in rng.integers(1, 4, 300)])
    par = par[~tp.tq.is_goal(par)]
    trainer = _toy_trainer(tp, wp, top=3, explore=2, all_below=100, horizon=2, h_top=0)
    hits = 0
    for k, (p, pos, y, _yv) in trainer.targets(par, child_value=flat).items():
        kids = tp.step_all_phase(p, k)
        chosen = kids[torch.arange(p.shape[0], device=DEVICE)[:, None], pos]           # (n, m, W)
        c = tp.costs[k][pos].float()
        expect = c + flat(chosen.reshape(-1, chosen.shape[-1])).reshape(pos.shape)
        for i in range(pos.shape[0]):
            for j in range(pos.shape[1]):
                child = chosen[i, j]
                k2 = int(tp.phase(child[None])[0])
                if k2 >= tp.K:
                    continue
                g2 = tp.step_all_phase(child[None], k2)[0]
                goal = tp.tq.is_goal(g2)
                if goal.any():
                    hits += 1
                    expect[i, j] = min(float(expect[i, j]), float(c[i, j] + tp.costs[k2][goal].float().min()))
        torch.testing.assert_close(y, expect)
    assert hits > 0


def test_target_refresh_reads_the_fit_loss_not_the_ranking_term(toy_whole, monkeypatch) -> None:
    """A ranking term above the threshold must not block the refresh: only the Q and r losses are compared."""
    import core.token_q as token_q

    _puzzle, _ladder, wp, spec = toy_whole
    tp = TorchPair(wp, spec, DEVICE)
    monkeypatch.setattr(token_q, "rank_loss", lambda q, y, tau: q.sum() * 0 + 10.0)    # always 10, above 5
    ref = WholeValue(wp, WholeConfig(baseline="none", res_dim=32, num_blocks=1), device=DEVICE, log=_quiet)
    trainer = token_q.TokenQ(tp, _random_net(), TorchBaseline("none", (), tp.tw), PhaseSampler(tp, ref.cfg, _quiet),
                             token_q.TokenQConfig(states_per_update=256, itrs_per_update=3, rank_weight=1.0,
                                                  loss_thresh=5.0, force_sync=100), log=_quiet)
    trainer.train(max_updates=3)
    assert all(row["fit_loss"] < 5.0 and row["loss"] > 5.0 for row in trainer.history)
    assert trainer.target_updates == 3                      # refreshed every update, not only when forced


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
