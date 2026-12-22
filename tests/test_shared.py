"""Shared ladders (deeprubik/ladder/shared.py): kinds of piece, the theory of what a rung has to generate, macros that keep the earlier
rungs, and whole designs, checked against sympy and against the certificate, which know nothing of that theory."""
from __future__ import annotations

import math

import numpy as np
import pytest
from sympy.combinatorics import Permutation, PermutationGroup

from deeprubik.algebra.kinds import find_kinds
from deeprubik.algebra.parity import Classes, Lattice, permutation_sign
from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.schreier import Chain, members
from deeprubik.algebra.structure import analyse
from deeprubik.ladder.certify import certify_ladder
from deeprubik.ladder.families import TEMPLATE
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.macros import Pool, WordBall, stabiliser_words
from deeprubik.ladder.shared import SharedConfig, best_shared, design_shared
from deeprubik.puzzles.registry import get_puzzle


def images(model) -> np.ndarray:
    return np.argsort(model.gens, axis=1).astype(np.int32)


def test_chain_has_the_order_and_the_stabiliser_sympy_finds() -> None:
    rng = np.random.default_rng(0)
    for _ in range(12):
        n = int(rng.integers(5, 12))
        gens = [rng.permutation(n) for _ in range(2)]
        if rng.random() < 0.5:                                   # an intransitive one
            gens = [np.r_[g[g < n - 2], np.arange(n - 2, n)] for g in gens]
        group = PermutationGroup([Permutation(g.tolist()) for g in gens])
        chain = Chain(np.asarray(gens), base=[0, 1])
        assert chain.order == group.order()
        assert len(chain.stabiliser_generators(2)) == 0 or \
            Chain(chain.stabiliser_generators(2)).order == group.stabilizer(0).stabilizer(1).order()
        assert members(chain, np.asarray(gens, dtype=np.int32)).all()


def test_lattice_counts_classes() -> None:
    lattice = Lattice(2, [[2, 0], [0, 3]])
    assert lattice.index == 6 and [4, 3] in lattice and [1, 0] not in lattice
    lattice.add([1, 1])
    assert lattice.index == 1


def test_sign() -> None:
    assert permutation_sign(np.array([1, 0, 2])) == 1 and permutation_sign(np.array([1, 2, 0])) == 0


@pytest.mark.parametrize("name", ["tangram_original", "tangram"])
def test_group_is_every_kinds_core_and_the_classes_of_the_moves(name: str, request: pytest.FixtureRequest) -> None:
    _, model, _ = request.getfixturevalue(name)
    kinds = find_kinds(images(model), model.visible)
    assert sorted(np.concatenate([k.points for k in kinds]).tolist()) == \
        np.flatnonzero((model.gens != np.arange(model.n)).any(axis=0)).tolist()
    expected = Classes(images(model), kinds).expected_log2(range(len(kinds)))
    assert expected == pytest.approx(math.log2(Chain(images(model)).order), abs=1e-3)


def test_a_kind_with_an_exotic_group_is_seen_to_be_outside_the_theory(toy) -> None:
    """The six corners that two faces of a 2x2x2 turn are permuted in 120 ways, not 720."""
    _, model, structure = toy
    kinds = find_kinds(images(model), model.visible)
    more = Classes(images(model), kinds).expected_log2(range(len(kinds))) - math.log2(Chain(images(model)).order)
    assert more == pytest.approx(math.log2(6), abs=1e-3)
    assert not design_shared(model, structure).exact


def test_stabiliser_words_make_the_whole_stabiliser(toy) -> None:
    _, model, _ = toy
    kinds = find_kinds(images(model), model.visible)
    pool = Pool(WordBall(model.gens, model.move_cost, model.inverse, 2000), kinds, model.visible)
    held = kinds[0].slots[0]
    free = np.setdiff1d(np.arange(model.n), held)
    want = Chain(Chain(images(model), base=held.tolist()).stabiliser_generators(len(held))).order

    def enough(found: np.ndarray) -> bool:
        return Chain(found).order == want

    rows = stabiliser_words(pool, held, free, np.arange(1, 1 + model.num_moves), enough, want=20, seconds=20)
    tables = pool.tables[rows]
    assert (tables[:, held] == held).all()
    assert Chain(np.argsort(tables, axis=1).astype(np.int32)).order == want
    for r in rows[:20]:                                          # and the words do what the tables say
        assert (model.compile(pool.word(int(r))) == pool.tables[r]).all()


@pytest.mark.parametrize("name", ["toy", "tangram_original"])
def test_certificate_agrees_that_a_shared_ladder_is_complete(name: str, request: pytest.FixtureRequest) -> None:
    _, model, structure = request.getfixturevalue(name)
    shared = best_shared(model, structure)
    assert shared.complete
    ladder = Ladder(model, structure, shared.specs, mitm_radius=3).build()
    assert certify_ladder(ladder).verdict == "COMPLETE"


def test_puzzle_outside_the_theory_and_the_order_of_the_rungs() -> None:
    model = build_point_model(get_puzzle("davids_gear").build())
    shared = design_shared(model, analyse(model))
    assert shared.complete and not shared.exact                  # its gears tie kinds together
    place = [TEMPLATE.index(f) for r in shared.rungs for f in r.plan.families]
    assert place == sorted(place)
    cfg = SharedConfig()
    assert all(r.plan.bits <= (cfg.macro_bits if i else cfg.first_bits) for i, r in enumerate(shared.rungs))
