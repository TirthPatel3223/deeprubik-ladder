"""Cubes and minxes of any order on one ladder each (deeprubik/ladder/series.py)."""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
import torch

from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.schreier import Chain
from deeprubik.algebra.structure import analyse
from deeprubik.cli.series import copy_networks
from deeprubik.ladder import series
from deeprubik.ladder.ladder import Ladder
from deeprubik.puzzles.registry import open_puzzle
from deeprubik.puzzles.series import Series, rotations
from tests.series_reference import Reference
from tests.small_nets import make_value


@pytest.fixture(scope="module")
def cube() -> list[series.TypeRung]:
    with ProcessPoolExecutor(3) as pool:
        parts = list(series.parts("cube"))
        return [r for made in pool.map(series.design_part, ["cube"] * len(parts), parts) for r in made]


def ladder(shape: str, n: int, rungs, cache=None) -> Ladder:
    s = Series(shape, n)
    puzzle, stickers = s.puzzle()
    model = build_point_model(puzzle)
    structure = analyse(model)
    specs = series.specs(s, series.series_ladder(s, rungs), model, structure, stickers)
    return Ladder(model, structure, specs, mitm_radius=2, log=lambda _m: None).build(cache)


@pytest.mark.parametrize("name, states", [
    ("cube-3", math.factorial(12) * 2**11 * math.factorial(8) * 3**7 // 2),
    ("minx-2", math.factorial(20) * 3**19 // 2),
    ("minx-3", math.factorial(30) * 2**29 * math.factorial(20) * 3**19 // 4)])
def test_the_puzzles_have_the_known_number_of_states(name: str, states: int) -> None:
    model = build_point_model(open_puzzle(name).build())
    assert Chain(np.argsort(model.gens, axis=1).astype(np.int32)).order == states


@pytest.mark.parametrize("shape, orders", [("cube", range(2, 12)), ("minx", range(2, 11))])
def test_at_every_order_all_pieces_move_like_those_the_rungs_are_proven_on(shape: str, orders: range) -> None:
    for n in orders:                                             # from order 10 on, every relation of two layers to others occurs
        assert series.unlike(Series(shape, n)) == []


def test_the_rungs_of_the_cube_are_complete_and_few(cube) -> None:
    assert [r.name for r in cube] == ["centre-x-0", "centre-t-0", "centre-oblique-0", "outer-0", "outer-1", "wing-0"]
    assert all(min(c) >= 0 for r in cube for c in r.classes.values())        # each solves the whole of its orbit
    assert all(r.complete for r in cube)
    assert len(cube[-1].bridges) == 1                            # the parity that the 4x4x4 is known for


def test_the_moves_are_the_same_all_round_the_puzzle(cube) -> None:
    for r in cube:
        s, model, _, points = series.part_puzzle("cube", r.part)
        at = {m: i for i, m in enumerate(s.moves(series.parts("cube")[r.part][1]))}
        own = np.concatenate([points[x] for x in r.classes])
        does = lambda w: model.compile([at[f, role + 1, sign] for f, role, sign in w])[own].tobytes()  # noqa: E731, B023
        mine = {does(w) for w in r.words}
        assert len(mine) == len(r.words)
        for g in rotations("cube"):
            assert {does([(int(g[f]), role, sign) for f, role, sign in w]) for w in r.words} == mine
        assert {does([(f, role, -sign) for f, role, sign in w[::-1]]) for w in r.words} == mine


def test_the_fallback_splits_a_set_by_colour() -> None:
    wing = series.design_part("cube", "wing", split=True)
    assert [r.name for r in wing] == ["wing-0", "wing-1"] and all(r.complete for r in wing)
    assert min(wing[0].classes["wing(1, 2)"]) == -1 and len(wing[1].bridges) == 1


def test_the_proof_finds_a_rung_that_lacks_something(cube) -> None:
    bare = [series.TypeRung(**{**vars(cube[-1]), "bridges": []})]
    assert series.prove("cube", "wing", bare) == ["odd states are not reached"]
    one = [series.TypeRung(**{**vars(cube[0]), "words": cube[0].words[:4]})]
    assert series.prove("cube", "centre-x", one)[0].startswith("only")
    spoils = [series.TypeRung(**{**vars(cube[1]), "words": [*cube[1].words, [(0, 1, 1)]]})]
    assert "disturb" in series.prove("cube", "centre-t", spoils)[0]


def test_a_rung_is_the_same_graph_at_every_order(cube) -> None:
    first: dict = {}
    for n in (7, 4, 5, 6, 9):
        for r in ladder("cube", n, cube).rungs:
            q = r.quotient
            parts = [q.goal, q.src, q.lut, q.costs, q.actions.inverse]
            for a, b in zip(parts, first.setdefault(series.type_of(r.spec.name), parts), strict=True):
                assert np.array_equal(a, b)
    assert len(first) == 6


def test_a_network_of_one_order_serves_another(cube, tmp_path) -> None:
    small, large = ladder("cube", 5, cube, tmp_path / "5"), ladder("cube", 7, cube, tmp_path / "7")
    network = small.rungs[0].heuristic = make_value(small.rungs[0].quotient, res_dim=32, num_blocks=1)
    copied, lack = copy_networks(small, large)
    assert copied == 2 and lack == [r.name for r in cube[1:]]    # the diagonal centres of layers 2 and 3
    states = small.rungs[0].quotient.goal[None].repeat(50, axis=0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        states = small.rungs[0].quotient.step_each(states, rng.integers(24, size=50))
    states = torch.as_tensor(states, dtype=torch.uint8, device=network.env.device)
    for rung in large.rungs[:2]:
        assert torch.equal(rung.heuristic.value(states), network.value(states))


@pytest.mark.parametrize("n", [4, 5, 6, 8])
def test_deep_scrambles_are_solved(cube, n: int) -> None:
    s, rng = Series("cube", n), np.random.default_rng(n)
    state, moves = np.arange(s.size), s.moves()
    reference = Reference("cube", cube)
    for i in rng.integers(len(moves), size=60 * n):
        face, depth, sign = moves[i]
        state = state[s.turn(face, depth, -sign)]
    state = reference.solve(s, state)
    assert (s.face[state] == s.face).all()
