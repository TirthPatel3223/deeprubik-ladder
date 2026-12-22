"""Rule 6 (deeprubik/ladder/subgroup_chain.py): exact visible sizes and subgroup chains found from the move tables alone."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.structure import analyse
from deeprubik.io.tables import load_geometry_puzzle
from deeprubik.ladder.subgroup_chain import (
    SizeCache,
    StepChecker,
    VisibleCounter,
    best_chains,
    build_lattice,
    chain_specs,
    exact_chain,
    lazy_chain,
    subgroup_sizes,
)

PG = Path(__file__).resolve().parents[1] / "data" / "corpus" / "pg"


def _model(name: str):
    path = PG / f"{name}.json"
    if not path.exists():
        pytest.skip(f"{path} not in this checkout")
    return build_point_model(load_geometry_puzzle(path))


def test_3x3x3_rediscovers_thistlethwaite():
    model = _model("pg_3x3x3")
    lat = build_lattice(model, analyse(model).orbit_of_point)
    assert len(lat.cells) == 3                                        # one cell per axis: two opposite faces
    sizes = subgroup_sizes(lat, VisibleCounter(model), log=lambda _m: None)
    chain = best_chains(lat, sizes, objectives=("tables",))["tables"]
    got = [round(2 ** s.bits) for s in chain]
    assert got == [2048, 1082565, 29400, 663552]                      # Thistlethwaite's four phases
    assert all(s.mode == "table" for s in chain)
    assert math.isclose(sum(s.bits for s in chain), math.log2(43252003274489856000), rel_tol=1e-12)


def test_visible_count_4x4x4_with_look_alike_centres():
    model = _model("pg_4x4x4")
    counter = VisibleCounter(model)
    res = counter.count(list(model.gens))
    assert res["visible"] == 7401196841564901869874093974498574336000000000      # 7.40e45 positions
    assert counter.count(list(model.gens), exact=True)["visible"] == res["visible"]


def test_slice_basis_spans_the_same_group():
    model = _model("pg_4x4x4")
    orbit_of = analyse(model).orbit_of_point
    moves = build_lattice(model, orbit_of, "moves")
    slices = build_lattice(model, orbit_of, "slices")
    counter = VisibleCounter(model)
    a = counter.count(moves.generators(moves.top))
    b = counter.count(slices.generators(slices.top))
    assert a["labelled"] == b["labelled"] and a["visible"] == b["visible"]
    for cls in slices.classes:                                        # each class's word is its permutation
        assert (model.compile(cls.word) == cls.perm).all()
        assert (model.compile(cls.word + cls.inv_word) == range(model.n)).all()


def test_lazy_search_matches_full_search_on_the_3x3x3():
    model = _model("pg_3x3x3")
    lat = build_lattice(model, analyse(model).orbit_of_point)
    cache = SizeCache(lat, VisibleCounter(model), log=lambda _m: None)
    assert cache.check_axis_symmetry(samples=3)
    chain = lazy_chain(lat, cache, max_learned_bits=64.0, log=lambda _m: None)
    assert chain is not None
    assert math.isclose(sum(s.bits for s in chain), math.log2(43252003274489856000), rel_tol=1e-9)
    assert all(s.bits <= 64.0 + 1e-9 for s in chain)


def test_hidden_factor_of_thistlethwaite_phase_3():
    model = _model("pg_3x3x3")
    lat = build_lattice(model, analyse(model).orbit_of_point)
    counter = VisibleCounter(model)
    sizes = subgroup_sizes(lat, counter, log=lambda _m: None)
    chk = StepChecker(lat, counter, sizes, log=lambda _m: None)
    assert chk.factor((0, 0, 0), (0, 0, 1)) == 1                       # edge orientation: the colouring is the coset
    assert chk.factor((0, 1, 1), (1, 1, 1)) == 6                       # corner tetrads: invisible to orbit colours


def test_exact_chain_rung_lands_in_the_subgroup(tmp_path):
    import numpy as np
    from sympy.combinatorics import Permutation, PermutationGroup

    from deeprubik.ladder.ladder import Ladder

    model = _model("pg_3x3x3")
    structure = analyse(model)
    lat = build_lattice(model, structure.orbit_of_point)
    counter = VisibleCounter(model)
    sizes = subgroup_sizes(lat, counter, log=lambda _m: None)
    chk = StepChecker(lat, counter, sizes, log=lambda _m: None)
    chain = exact_chain(lat, sizes, chk, log=lambda _m: None)
    assert chain is not None and all(chk.factor(s.upper, s.lower) == 1 for s in chain)
    specs = chain_specs(lat, chain, chk.look_groups, structure)
    assert specs[0].mode == "table"
    ladder = Ladder(model, structure, specs[:1], log=lambda _m: None).build(cache_dir=tmp_path)
    target = PermutationGroup([Permutation([int(x) for x in g]) for g in lat.generators(chain[0].lower)])
    rng = np.random.default_rng(0)
    for _ in range(50):
        lab, _, _ = ladder.descend(model.compile(rng.integers(0, model.num_moves, size=300).tolist()))
        assert target.contains(Permutation([int(x) for x in lab]))
