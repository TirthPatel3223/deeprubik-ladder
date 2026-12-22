"""The batched legality oracle of the Curvy Copter family (deeprubik/puzzles/curvy/oracle.py) against the engine.

- Plus: the exporter's check set, states (a pose per piece) from deep random walks resolved by the engine's
  memoised resolver (itself checked against the unmodified engine by differential.gen.ts, and by the exporter
  on part of the set).
- Plain Curvy Copter: every shape and every edge of its complete shape graph, each piece given a random twist.

The facts and the shape graph are exports from Cube_Modeling; a test whose export is missing is skipped. The
oracle runs on the GPU when there is one.
"""
from __future__ import annotations

import pytest
import torch

from deeprubik.puzzles.curvy.oracle import (
    NTOK,
    CurvyOracle,
    FactsMissing,
    check_against_export,
    check_against_shape_graph,
    load_facts,
    twist_dependence,
)


def _oracle(name: str, device: str | None = None) -> CurvyOracle:
    try:
        return CurvyOracle(load_facts(name), device)
    except FactsMissing as err:
        pytest.skip(str(err))


@pytest.fixture(scope="module")
def plus() -> CurvyOracle:
    return _oracle("curvy_copter_plus")


@pytest.fixture(scope="module")
def plain() -> CurvyOracle:
    return _oracle("curvy_copter")


@pytest.mark.parametrize("name", ["curvy_copter_plus", "curvy_copter"])
def test_oracle_equals_the_engine_on_the_check_set(name, request):
    oracle = request.getfixturevalue("plus" if name == "curvy_copter_plus" else "plain")
    report = check_against_export(oracle)
    assert report["engine_checked"]["mismatches"] == 0, report["engine_checked"]["examples"][:3]
    assert report["token_mismatches"] == 0, report["first_mismatch"]
    assert report["moving_mismatches"] == 0, report["first_mismatch"]
    assert report["next_state_mismatches"] == 0, report["first_mismatch"]
    assert report["next_states_checked"] > 0


def test_plain_oracle_equals_the_whole_shape_graph(plain):
    from deeprubik.io.partial import ExportMissing
    from deeprubik.puzzles.curvy.puzzle import load_curvy
    try:
        loaded = load_curvy("curvy_copter")
    except ExportMissing as err:
        pytest.skip(str(err))
    report = check_against_shape_graph(plain, loaded)
    assert report["home_matches"]
    assert report["shapes"] == 253_745 and report["edges"] == 2_251_080
    assert report["legal_mismatches"] == 0, report["first_mismatch"]
    assert report["target_mismatches"] == 0, report["first_mismatch"]
    assert report["turns_outside_the_graph's_moves"] == 0


def test_the_twist_decides_some_plus_moves(plus, plain):
    """The user's point (2026-12-04): a piece's orientation in its slot can decide whether a move is blocked. On
    the Plus some facts differ between the twists of one placement; the plain Copter's shape graph does not need
    them (its exhaustive test above passes with random twists)."""
    tp = twist_dependence(plus.facts)
    assert tp["placement_pairs_that_collide_for_some_twists_only"] + tp["placements_whose_probes_depend_on_twist"] > 0, tp


def test_every_move_can_be_undone_by_a_token(plus):
    """The inverse of a move just made is legal again: on check-set states, every legal token leads to a state
    where some token makes the exact inverse turn, back to the same poses."""
    states = plus.tensor(plus.facts.check_set()["check_states"][:3000])
    turns = plus.resolve(states)
    rows, toks = torch.nonzero(turns >= 0, as_tuple=True)
    made = turns[rows, toks]
    after = plus.apply(states[rows], made)
    back = plus.resolve(after)
    undone = (back == plus.turn_inverse[made][:, None]).any(dim=1)
    assert bool(undone.all()), f"{int((~undone).sum())} of {len(made)} moves cannot be undone by a token"
    assert bool((plus.apply(after, plus.turn_inverse[made]) == states[rows]).all())


def test_home_walks_and_devices(plus):
    turns = plus.resolve(plus.home())[0]
    assert bool((turns[2::3] >= 0).all()), "every half turn is legal at home"
    gen = torch.Generator(device=plus.device).manual_seed(1)
    s = plus.walk(256, 300, generator=gen)
    # pieces stay at distinct placements
    assert bool((plus.shape(s).sum(dim=1) == plus.n_pieces).all())
    turns, kids = plus.expand(s[:64])
    assert kids.shape == (64, NTOK, plus.n_pieces)
    assert bool((kids[turns < 0] == s[:64, None, :].expand_as(kids)[turns < 0]).all())
    if plus.device.type == "cuda":
        cpu = CurvyOracle(plus.facts, "cpu")
        assert bool((cpu.resolve(s.cpu()) == plus.resolve(s).cpu()).all()), "the CPU and the GPU disagree"


def test_the_simulators_scrambles_replay_exactly(plus):
    """Every move of the simulator's own scrambles (combos, triangle splits, shape shifts, free jumbling) is what the
    oracle resolves its token to, and the replay ends on the simulator's final poses (deeprubik/puzzles/curvy/scrambles.py)."""
    from deeprubik.puzzles.curvy.scrambles import load_scrambles, scrambles_path

    if not scrambles_path(plus.name).is_file():
        pytest.skip("no simulator scrambles: run tools/export/partial/scrambles.gen.ts in Cube_Modeling")
    sc = load_scrambles(plus)                                   # raises ScrambleMismatch on any disagreement
    assert len(sc["states"]) > 0 and sc["lengths"].min() > 100
    assert not sc["cube_shape"].any()                           # the Plus recipe ends out of cube shape


def test_home_puzzle_moves_are_legal_loops_from_cube_shapes(plus):
    """Each home-puzzle move's word is legal from cube-shape states reached by home moves, ends at the cube shape,
    and moves the stickers as its gather table says."""
    import numpy as np

    from deeprubik.puzzles.curvy.plus_home import OUT, Stickers, load_home_puzzle, replay

    if not (OUT / "home_puzzle.npz").is_file():
        pytest.skip("no home puzzle: python -m puzzles.curvy.plus_home")
    home, words, _ = load_home_puzzle()
    st = Stickers(plus)
    gen = np.random.default_rng(0)
    s = plus.home(256)
    for _ in range(6):                                          # spread the twists with random home moves
        end, ok = replay(plus, s, [list(words[i]) for i in gen.integers(0, len(words), 256)])
        assert bool(ok.all())
        s = end
    colours = st.colours(s.cpu().numpy())
    for m, w in enumerate(words):
        end, ok = replay(plus, s, [list(w)] * s.shape[0])
        assert bool(ok.all()) and bool(plus.is_home_shape(end).all()), home.move_names[m]
        assert np.array_equal(st.colours(end.cpu().numpy()), colours[:, home.idx[m]]), home.move_names[m]
