"""Tokens and the token network (deeprubik/tokens: structure, spec, env, net, value).

Checked against the simulators of the toy puzzle, the Maltese Gear Cube (counters) and the Tangram Cube Extreme (geometry), and
by brute force on the toy's 29,160 states."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from deeprubik.puzzles.registry import get_puzzle
from deeprubik.tokens.env import PairedEnv
from deeprubik.tokens.spec import F_PHI, permute_generators, permute_tokens
from deeprubik.tokens.structure import (
    DIST_CAP,
    coordinate_maps,
    coordinate_orbits,
    effects,
    generator_families,
    generator_features,
    geometry_features,
    glued,
)
from deeprubik.tokens.value import TokenValue
from deeprubik.whole.search import phased_beam_search
from deeprubik.whole.shaping import Baseline, ShapingConfig
from tests.small_tokens import (
    DEVICE,
    NET_VARIANTS,
    exact_value,
    plain_task,
    random_state,
    small_net,
    source,
    without_gradient,
)


@pytest.fixture(scope="module")
def task(toy):
    return plain_task(source(toy))


@pytest.fixture(scope="module")
def states(task):
    torch.manual_seed(0)
    np.random.seed(0)
    return task.sampler.sample(400)


# -- what the moves say about the coordinates ------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["toy", "maltese", "tangram"])
def test_coordinate_maps_reproduce_the_simulator(which, request) -> None:
    puzzle, model, _ = request.getfixturevalue(which)
    rng = np.random.default_rng(1)
    for _ in range(20):
        word = rng.integers(0, puzzle.num_moves, 25).tolist()
        src, add = coordinate_maps(model, model.compile(word)[None])
        state = random_state(puzzle, rng, 60)
        mine = ((state[src[0]].astype(np.int64) + add[0]) % puzzle.modulus).astype(np.uint8)
        assert np.array_equal(mine, puzzle.apply_word(state, word))


def test_effects_are_the_maps_the_other_way_round(maltese) -> None:
    puzzle, model, _ = maltese
    rng = np.random.default_rng(2)
    words = [rng.integers(0, puzzle.num_moves, 15).tolist() for _ in range(10)]
    src, add = coordinate_maps(model, model.compile_many(words))
    dest, shift = effects(src, add)
    assert (np.take_along_axis(dest, src, 1) == np.arange(puzzle.dim)).all()
    state = random_state(puzzle, rng, 60).astype(np.int64)
    for a, word in enumerate(words):
        child = np.empty(puzzle.dim, dtype=np.int64)
        child[dest[a]] = (state + shift[a]) % puzzle.modulus[dest[a]]         # each content moves to dest, shifted
        assert np.array_equal(child.astype(np.uint8), puzzle.apply_word(state.astype(np.uint8), word))


def test_glued_finds_the_pieces(task, maltese) -> None:
    spec = task.env.spec
    sizes = np.bincount(spec.orbit)[spec.orbit]
    piece = np.rint(spec.tok[:, 3] * 8).astype(int)
    assert (piece[sizes > 1] == 3).all()                 # a moving corner: three stickers
    assert (piece[sizes == 1] == 1).all()                # a sticker that never moves is glued only to itself
    _, model, _ = maltese
    dest, _ = effects(*coordinate_maps(model, model.gens))
    together = glued(dest, coordinate_orbits(dest))
    counters = np.flatnonzero(model.count > 1)
    assert len(counters) == 24
    for c in counters:                                   # each gear's counter moves with its colour, and only that
        assert np.flatnonzero(together[c] & (model.count == 1)).tolist() == [c - 24]


def _turned(frames: np.ndarray, sign: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The frames after a random rotation (``sign`` 1) or reflection (-1), and its matrix."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    if np.linalg.det(q) * sign < 0:
        q[:, 0] = -q[:, 0]
    return np.concatenate([frames[:, :3] @ q.T, frames[:, 3:] @ q.T], 1), q


def test_geometry_features_ignore_rotations_and_reflections() -> None:
    frames = get_puzzle("tangram_extreme").placement().frames
    tok, rel = geometry_features(frames, len(frames))
    for sign in (1, -1):
        tok2, rel2 = geometry_features(_turned(frames, sign, 3)[0], len(frames))
        assert np.allclose(tok, tok2, atol=1e-5) and np.allclose(rel, rel2, atol=1e-5)


def test_generators_are_the_turning_regions(toy, maltese, tangram) -> None:
    """Moves that are powers of one permutation form one generator: Tangram U U' | D D' | F | R | L, Maltese U U' | L L' | F F'.
    Geometry gives their axes: the Tangram's U and D lie on one line, its flips 120 deg apart."""
    for (_, model, _), want in ((toy, ([0, 0, 1, 1], [1, -1, 1, -1])),
                                (maltese, ([0, 0, 1, 1, 2, 2], [1, -1, 1, -1, 1, -1])),
                                (tangram, ([0, 0, 1, 1, 2, 3, 4], [1, -1, 1, -1, 1, 1, 1]))):
        family, amount, order, canon = generator_families(model.gens)
        assert (family.tolist(), amount.tolist()) == want
        for m in range(model.num_moves):                       # every move is its generator to its amount
            power = np.arange(model.n)
            for _ in range(amount[m] % order[family[m]]):
                power = power[model.gens[canon[family[m]]]]
            assert np.array_equal(power, model.gens[m])
    axes = {name: np.asarray(a) / np.linalg.norm(a) for name, a in get_puzzle("tangram_extreme").placement().axes.items()}
    u, d, f, r = (axes[name] for name in "UDFR")
    assert u @ d == pytest.approx(-1.0) and abs(f @ r) == pytest.approx(0.5) and abs(u @ f) == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(axes["U'"], -u)


def test_generator_relations_ignore_rotations(tangram) -> None:
    _, model, _ = tangram
    placement = get_puzzle("tangram_extreme").placement()
    dest, shift = effects(*coordinate_maps(model, model.gens))
    base = generator_features(model, dest, shift, placement.frames, placement.axes)
    assert base.gen[:, -1].all() and base.pg[..., 2].all()          # geometry is there
    frames, q = _turned(placement.frames, 1, 9)
    turned = generator_features(model, dest, shift, frames, {name: q @ axis for name, axis in placement.axes.items()})
    for part in ("gen", "pg", "gg"):
        assert np.allclose(getattr(base, part), getattr(turned, part), atol=1e-5), part
    assert np.array_equal(base.pg[..., 0].astype(bool), base.moved)       # "moved by": exactly what its move changes


# -- paired states ---------------------------------------------------------------------------------------------------

def test_paired_states_follow_the_simulator(task, toy) -> None:
    puzzle, env, wp = toy[0], task.env, task.env.wp
    x = env.goal_batch(32)
    actions = torch.randint(0, len(wp.actions), (32, 15), device=DEVICE)
    for t in range(15):
        x = env.step(x, actions[:, t])
    kids = env.children(x, 1)
    for i in range(32):
        state = puzzle.apply_word(puzzle.goal, [m for a in actions[i].tolist() for m in wp.actions.words[a]])
        assert np.array_equal(env.visible(x)[i].cpu().numpy(), state)
        assert torch.equal(x[i], env.from_visible(state))
        a = int(env.phase_actions[1][3])
        assert np.array_equal(env.visible(kids)[i, 3].cpu().numpy(), puzzle.apply_word(state, list(wp.actions.words[a])))
    spec = env.spec
    assert spec.phi.shape[-1] == F_PHI and not spec.phi[~spec.moved].any()


def test_home_distances_by_brute_force(task, states) -> None:
    env, spec, view = task.env, task.env.spec, task.env.stickers
    shown = env.visible(states)
    distance = view.home_distance(shown).cpu().numpy()
    v = shown.cpu().numpy()
    for b in range(0, v.shape[0], 7):
        for p in range(spec.n_tokens):
            homes = np.flatnonzero(spec.match_mask[p] & (spec.goal == v[b, p]))
            want = 0 if spec.counter[p] else (int(spec.dist[p, homes].min()) if homes.size else DIST_CAP)
            assert distance[b, p] == want
    assert distance.any() and not view.home_distance(env.visible(env.goal_batch(1))).any()   # at the goal all are home
    f = view.home_inputs(shown).cpu().numpy()
    assert np.array_equal(f[..., :3], np.stack([distance == 1, distance == 2, distance == 3], -1).astype(np.float32))
    assert np.allclose(f[..., 3], np.where(distance < DIST_CAP, np.exp(-distance / 2), 0.0), atol=1e-6)
    # each child's extra feature is the change of the summed distances, over 8; the other features are unchanged
    parents = states[env.phase(states) == 1][:20]
    kids = env.children(parents, 1)
    x, _ = env.child_features(parents, kids, 1, task.baseline, home=True)
    plain, _ = env.child_features(parents, kids, 1, task.baseline)
    before = view.home_distance(env.visible(parents)).sum(1)
    after = view.home_distance(env.visible(kids.reshape(-1, kids.shape[-1]))).sum(1).reshape(kids.shape[0], -1)
    assert torch.allclose(x[..., -1] * 8, (after - before[:, None]).float())
    assert torch.equal(x[..., :-1], plain)


def test_effect_relations_are_the_children(task, states) -> None:
    """Per action and position: lands / leaves / stays home and the change of home distance, against the child."""
    env, view = task.env, task.env.stickers
    for k in range(env.K):
        parents = states[env.phase(states) == k][:30]
        shown, after = env.visible(parents), env.visible(env.children(parents, k))        # (n, D), (n, A, D)
        effect = view.effect_relations(shown, k)
        n, a = after.shape[0], after.shape[1]
        dest = view.dest_k[k][None].expand(n, -1, -1)
        lands = after.gather(2, dest) == view.goal[view.dest_k[k]][None]                  # where p's content went
        was = (shown == view.goal)[:, None, :].expand_as(lands)
        moved = view.moved[k][None].expand_as(lands)
        assert torch.equal(effect[..., 0].bool(), moved)
        assert torch.equal(effect[..., 1].bool(), moved & lands & ~was)
        assert torch.equal(effect[..., 2].bool(), moved & ~lands & was)
        assert torch.equal(effect[..., 3].bool(), moved & lands & was)
        change = (view.home_distance(after.reshape(n * a, -1)).reshape(n, a, -1).gather(2, dest)
                  - view.home_distance(shown)[:, None, :]).float() / 4
        assert torch.allclose(effect[..., 4], torch.where(moved & ~view.counter, change, torch.zeros(())))


# -- the network -----------------------------------------------------------------------------------------------------

def _outputs(net, env, states) -> tuple[torch.Tensor, torch.Tensor]:
    return TokenValue(net, env, Baseline(ShapingConfig(), env), amp=False).q_values(states[env.phase(states) == 1], 1)


@pytest.mark.parametrize("variant", NET_VARIANTS)
@pytest.mark.parametrize("home", [False, True])
def test_network_ignores_token_order_and_colour_labels(task, states, home, variant) -> None:
    env, spec, s = task.env, task.env.spec, task.env.n_slots
    net = small_net(random_heads=True, home=home, **variant).eval()
    q, r = _outputs(net, env, states)
    order = np.random.default_rng(4).permutation(spec.n_tokens)
    moved = torch.cat([states[:, :s], states[:, s:][:, torch.as_tensor(order, device=DEVICE)]], 1)
    q2, r2 = _outputs(net, PairedEnv(env.wp, permute_generators(permute_tokens(spec, order), [1, 0]), DEVICE), moved)
    assert torch.allclose(q, q2, atol=1e-4) and torch.allclose(r, r2, atol=1e-4)
    colours = np.random.default_rng(5).permutation(256).astype(np.uint8)                  # every colour renamed
    renamed = torch.cat([states[:, :s], torch.as_tensor(colours, device=DEVICE)[states[:, s:].long()]], 1)
    q3, r3 = _outputs(net, PairedEnv(env.wp, replace(spec, goal=colours[spec.goal]), DEVICE), renamed)
    assert torch.allclose(q, q3, atol=1e-4) and torch.allclose(r, r3, atol=1e-4)


@pytest.mark.parametrize("variant", NET_VARIANTS)
@pytest.mark.parametrize("home", [False, True])
def test_every_parameter_learns(task, states, home, variant) -> None:
    env = task.env
    net = small_net(home=home, **variant)
    value = TokenValue(net, env, task.baseline, amp=False)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    parents = states[env.phase(states) == 1]
    for _ in range(2):                                   # the heads start at zero, so the trunk learns from step 2
        q, r = value.q_values(parents, 1, grad=True)
        # targets above every action's cost: below it, Q = max(Q, c(a)) can clamp every action and leave A no gradient
        loss = (q - env.phase_costs[1][None, :] - 5.0).pow(2).mean() + (r - 3.0).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert not without_gradient(net)


def test_q_from_the_encoded_parents(task, states) -> None:
    """Q from an encoder pass made for V is the Q that ``q_values`` computes itself."""
    value = TokenValue(small_net(random_heads=True), task.env, task.baseline, amp=False)
    parents = states[task.env.phase(states) == 0][:64]
    q, r = value.q_values(parents, 0)
    with torch.no_grad():
        encoded = value.encode(parents)
    q2, r2 = value.q_values(parents, 0, encoded=encoded)
    assert torch.allclose(q, q2, atol=1e-5) and torch.allclose(r, r2, atol=1e-5)


# -- searching paired states -----------------------------------------------------------------------------------------

def test_search_ranking_children_by_exact_scores_is_optimal(task, toy) -> None:
    puzzle, env = toy[0], task.env
    exact = exact_value(env)
    rng = np.random.default_rng(6)
    for rerank in (1, 3):
        for _ in range(6):
            state = random_state(puzzle, rng)
            start = env.from_visible(state)
            found = phased_beam_search(env, exact, start, width=32, weight=1.0, max_steps=200, rerank=rerank,
                                       child_score=lambda parents, k, kids: exact(kids))
            assert found is not None and found.cost == pytest.approx(float(exact(start[None])[0]))
            assert task.source.check(state, found.moves) <= found.cost


def test_rung_keyed_search_on_paired_states_solves(task, toy) -> None:
    """Rung keys hash the feature half of a paired state (its own hash reads only the visible half), so the search still keeps
    distinct states apart and solves, with Q ranking or V on every child."""
    puzzle, env = toy[0], task.env
    exact = exact_value(env)
    rng = np.random.default_rng(8)
    for child_score in (None, lambda parents, k, kids: exact(kids)):
        for _ in range(6):
            state = random_state(puzzle, rng)
            start = env.from_visible(state)
            found = phased_beam_search(env, exact, start, width=32, weight=1.0, max_steps=200, child_score=child_score,
                                       rung_keys=True)
            assert found is not None and found.cost >= float(exact(start[None])[0]) - 1e-6
            task.source.check(state, found.moves)
