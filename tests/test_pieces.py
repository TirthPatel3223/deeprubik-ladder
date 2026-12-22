"""Piece tokens (deeprubik/tokens/pieces.py): exact stepping, home distances, effects, and the network's invariances."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from deeprubik.puzzles.maltese_gear.ladder import TABLE_LADDER
from deeprubik.tokens.env import PairedEnv
from deeprubik.tokens.tasks import paired_env
from deeprubik.tokens.value import TokenValue
from deeprubik.whole.shaping import Baseline, ShapingConfig
from tests.small_tokens import DEVICE, plain_task, random_state, small_net, source, without_gradient


@pytest.fixture(scope="module")
def toy_task(toy):
    return plain_task(source(toy), pieces=True)


@pytest.fixture(scope="module")
def maltese_env(maltese):
    return paired_env(source(maltese, "maltese", TABLE_LADDER[:1]), DEVICE, pieces=True)


@pytest.fixture(params=["toy", "maltese"])
def env(request) -> PairedEnv:
    return request.getfixturevalue("toy_task").env if request.param == "toy" else request.getfixturevalue("maltese_env")


def test_piece_classes_follow_the_simulator(env) -> None:
    """Stepped piece classes equal the classes decoded from the stepped sticker state, for every action."""
    puzzle, words = env.wp.ladder.model.puzzle, env.wp.actions.words
    rng = np.random.default_rng(0)
    for _ in range(6):
        state = random_state(puzzle, rng, 60)
        start = env.from_visible(state)
        actions = torch.as_tensor(rng.integers(0, len(words), 8), device=DEVICE)
        stepped = env.step(start[None].expand(8, -1).contiguous(), actions)
        for row, a in zip(stepped, actions.tolist()):
            assert torch.equal(row, env.from_visible(puzzle.apply_word(state, list(words[a]))))
        k = int(env.phase(start[None])[0])
        if k < env.K:
            kids = env.children(start[None], k)[0]
            for j in range(0, kids.shape[0], max(1, kids.shape[0] // 10)):
                word = list(words[int(env.phase_actions[k][j])])
                assert torch.equal(kids[j], env.from_visible(puzzle.apply_word(state, word)))


def test_maltese_pieces_and_homes(maltese_env) -> None:
    """73 tokens: 7 corners, 18 ring pieces, 24 gear colours, 24 gear rotations. At the goal every piece is home at distance 0;
    a gear colour has 4 identical twins, so it has 4 valid homes."""
    view, spec = maltese_env.pieces, maltese_env.pieces.spec
    assert sorted(np.bincount(spec.orbit).tolist()) == [7, 18, 24, 24] and spec.n_tokens == 73
    shown, match = view.token_inputs(view.goal[None].to(torch.uint8))
    assert bool((shown[0, :, 0] == 1).all())                                 # all correct
    assert int(spec.home[np.arange(73), spec.goal].max()) == 0               # all home
    homes = match[0].sum(1).cpu().numpy()
    by_orbit = [sorted(set(homes[spec.orbit == o].tolist())) for o in np.unique(spec.orbit)]
    assert [4] in by_orbit                                                   # the gear colours: 4 twins each
    assert [1] in by_orbit                                                   # the corners: each unique


def test_no_two_classes_look_the_same_to_the_network(env) -> None:
    """Every class a slot can hold gives a distinct token input (dynamic features and home relation), so the tokens lose nothing
    the feature classes know. A turn measured against a neighbouring home once made two of a Maltese gear's four rotations
    identical."""
    view, spec = env.pieces, env.pieces.spec
    for slot in range(spec.n_tokens):
        n = int(spec.radix[slot])
        classes = view.goal[None].expand(n, -1).clone()
        classes[:, slot] = torch.arange(n, device=classes.device)
        shown, match = view.token_inputs(classes.to(torch.uint8))
        rows = torch.cat([shown[:, slot], match[:, slot].float()], 1)
        assert torch.unique(rows, dim=0).shape[0] == n, f"slot {slot}: {n} classes, fewer distinct inputs"


def test_piece_effect_relations_are_the_children(toy_task) -> None:
    env, view = toy_task.env, toy_task.env.pieces
    torch.manual_seed(0)
    states = toy_task.sampler.sample(300)
    for k in range(env.K):
        parents = states[env.phase(states) == k][:20]
        now, after = env.piece_classes(parents).long(), env.piece_classes(env.children(parents, k)).long()
        effect = view.effect_relations(env.piece_classes(parents), k)
        dest = view.dest_k[k][None].expand(now.shape[0], -1, -1)
        there = after.gather(2, dest)                                        # the class of each piece where it went
        lands = there == view.goal[view.dest_k[k]][None]
        was = (now == view.goal)[:, None, :]
        moved = view.moved[k][None].expand_as(lands)
        assert torch.equal(effect[..., 0].bool(), moved)
        assert torch.equal(effect[..., 1].bool(), moved & lands & ~was)
        assert torch.equal(effect[..., 2].bool(), moved & ~lands & was)
        change = (view.home[dest, there] - view.home[view.ar[None], now][:, None, :]).float() / 4
        assert torch.allclose(effect[..., 4], torch.where(moved, change, torch.zeros(())))


@pytest.mark.parametrize("variant", [dict(), dict(generators=True, dec_layers=2)])
def test_piece_network_learns_and_ignores_recolouring(toy_task, variant) -> None:
    env = toy_task.env
    net = small_net(pieces=True, **variant)
    value = TokenValue(net, env, toy_task.baseline, amp=False)
    states = toy_task.sampler.sample(300)
    parents = states[env.phase(states) == 1]
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(2):
        q, r = value.q_values(parents, 1, grad=True)
        loss = (q - env.phase_costs[1][None, :] - 5.0).pow(2).mean() + (r - 3.0).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert not without_gradient(net)
    # recolouring the puzzle changes nothing: piece classes come from looks relative to the goal
    colours = np.random.default_rng(5).permutation(256).astype(np.uint8)
    other = PairedEnv(env.wp, replace(env.spec, goal=colours[env.spec.goal]), DEVICE, env.pieces.spec)
    renamed = parents[:16].clone()
    renamed[:, env.n_slots:env.v_end] = torch.as_tensor(colours, device=DEVICE)[env.visible(renamed).long()]
    q1, _ = value.q_values(parents[:16], 1)
    q2, _ = TokenValue(net, other, Baseline(ShapingConfig(), other), amp=False).q_values(renamed, 1)
    assert torch.allclose(q1, q2, atol=1e-4)
