"""The Python domain files (puzzles/domains) against the 3D models' own engines, and their DeepCubeA-style interface.

tests/data/domains/<id>.json holds random walks played on the unmodified engine (Cube_Modeling,
tools/export/domain/domain.gen.ts): its verdict on every move in every state, and where every sticker ended."""
import json
from pathlib import Path

import numpy as np
import pytest

from deeprubik.puzzles.domains import IllegalMove, domain_ids, get_domain

CHECKS = Path(__file__).parent / "data" / "domains"
SAMPLE = ["cuboid-2x2x3", "cuboid-3x3x9", "cuboid-4x4x5-crazybad", "cuboid-3x5x7-extended", "cuboid-5x5x3", "3x3-mixup",
          "3x3-mixup-30deg", "mf8-son-mum-v2", "mfjs-meilong-skewb-mixup-2"]


def compare_with_engine(env, walks):
    """(wrong verdicts, verdicts, walks that end wrong)"""
    wrong = total = ends = 0
    for w in walks:
        s = env.generate_goal_states(1)
        states = [s]
        for m in w["moves"]:
            s = env.next_state(s, m, check=False)[0]
            states.append(s)
        want = np.array([[c == "1" for c in row] for row in w["legal"]])
        got = env.legal(np.concatenate(states[:len(want)]))
        wrong += int((got != want).sum())
        total += want.size
        frames = []
        for piece, x in enumerate(s[0]):
            rot = env._rots[env._pose[x][1]]
            centre, normal, _ = env._stickers[piece]
            frames.append(np.concatenate([centre @ rot.T, normal @ rot.T], axis=1))
        ends += not np.allclose(np.concatenate(frames), np.array(w["final"]), atol=2e-4)
    return wrong, total, ends


def test_every_cuboid_and_mixup_is_here():
    ids = domain_ids()
    assert len(ids) == 89 and sum(i.startswith("cuboid-") for i in ids) == 68


@pytest.mark.parametrize("name", domain_ids())
def test_matches_the_engine(name):
    env = get_domain(name)
    walks = json.loads((CHECKS / f"{name}.json").read_text())["walks"]
    wrong, total, ends = compare_with_engine(env, walks)
    assert total > 0 and (wrong, ends) == (0, 0)


@pytest.mark.parametrize("name", SAMPLE)
def test_interface(name):
    env = get_domain(name)
    states, depth = env.generate_states(300, (0, 30), seed=3)
    assert states.shape == (300, env.n_pieces) and depth.min() >= 0 and depth.max() <= 30
    assert env.is_solved(states[depth == 0]).all() and not env.is_solved(states).all()
    kids, cost, ok = env.expand(states)
    assert (ok == env.legal(states)).all() and (np.isinf(cost) == ~ok).all()
    b, a = np.nonzero(ok)
    step, _ = env.next_state(states[b], a)
    assert (step == kids[b, a]).all()
    assert (kids[~ok] == states[np.nonzero(~ok)[0]]).all()
    # every legal move can be undone: that is what makes prev_state, and scrambling from the goal, right
    assert (env.prev_state(step, a) == states[b]).all()
    x = env.state_to_nnet_input(states)[0]
    assert x.shape == (300, env.state_dim) and x.max() < env.one_hot_depth
    assert ((x != env.empty).sum(axis=1) == sum(len(p["stickers"]) for p in env.pieces)).all()
    assert env.is_solved(env.goal_states).all()


def test_blocked_move_raises():
    env = get_domain("cuboid-3x3x5")
    env.play("U")
    with pytest.raises(IllegalMove):
        env.play("R U")


def test_crazybad_top_layer():
    """The top layer turns alone only in the 4x4x5 shape; otherwise the top two layers turn together."""
    env = get_domain("cuboid-4x4x5-crazybad")
    turns = lambda s, m: bool(env.legal(s)[0, env.moves.index(m)])  # noqa: E731
    home = env.generate_goal_states(1)
    assert turns(home, "U") and turns(home, "2U")
    shifted = env.play("R")
    assert not env.is_home_shape(shifted)[0] and not turns(shifted, "U") and turns(shifted, "2U")
    assert turns(env.play("R R'"), "U")


@pytest.mark.parametrize("name,shapes", [("cuboid-2x2x4", 2187), ("cuboid-2x2x6", 2187), ("cuboid-3x3x7", None)])
def test_shape_count(name, shapes):
    """Searching shapes with the domain finds exactly the shape graph the engine export listed."""
    env = get_domain(name)
    seen = env.shape_hash(env.home_state)
    layer, sizes = env.home_state[None], [1]
    while len(layer) and (shapes or len(sizes) < 5):
        kids, _, ok = env.expand(layer)
        kids = kids[ok]
        key, first = np.unique(env.shape_hash(kids), return_index=True)
        new = ~np.isin(key, seen)
        layer, seen = kids[first[new]], np.concatenate([seen, key[new]])
        sizes.append(len(layer))
    if shapes:
        assert len(seen) == shapes
    else:
        assert sizes[1] > 1 and all(b > 5 * a for a, b in zip(sizes[2:], sizes[3:]))


def test_a_network_trains_on_a_domain():
    torch = pytest.importorskip("torch")
    from deeprubik.puzzles.domains.oracle import DomainOracle
    from deeprubik.sim.blocked_env import BlockedEnv
    from tests.small_nets import make_value

    env = BlockedEnv(DomainOracle(get_domain("cuboid-3x3x5"), goal="shape"))
    value = make_value(env, res_dim=64, num_blocks=1, batch_size=256, walkers=64, walk_max=10, itrs_per_update=5, test_states=32)
    value.train(2, log=lambda _m: None)
    assert torch.isfinite(value.value(env.goal_batch(4))).all()
