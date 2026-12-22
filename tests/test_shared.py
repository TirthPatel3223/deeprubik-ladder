"""Shared ladders (deeprubik/ladder/shared.py): kinds of piece, the theory of what a rung has to generate, macros that keep the
earlier rungs, and whole designs, checked against sympy and against the certificate, which know nothing of that theory."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from sympy.combinatorics import Permutation, PermutationGroup

from deeprubik.algebra.exchanges import unseen_subgroup
from deeprubik.algebra.kinds import find_kinds
from deeprubik.algebra.parity import Classes, Lattice, permutation_sign
from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.schreier import Chain, members
from deeprubik.algebra.structure import analyse
from deeprubik.cli.collection import CERTIFICATE_FILE, certified, design_hash
from deeprubik.ladder.catalogue import catalogue, rung_type
from deeprubik.ladder.certify import certify_ladder, goal_means_solved
from deeprubik.ladder.families import EXCEPTIONS, TEMPLATE
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.macros import Pool, WordBall, stabiliser_words
from deeprubik.ladder.quotient import ActionSet, Quotient
from deeprubik.ladder.reach import Bridger
from deeprubik.ladder.saved import DESIGN_FILE
from deeprubik.ladder.shared import SharedConfig, best_shared, design_shared
from deeprubik.puzzles.registry import COLLECTION, find_ladder, get_puzzle, open_puzzle
from deeprubik.tokens.distil.catalog import lesson_names
from deeprubik.utils.paths import CORPUS, DATA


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


def test_kinds_that_one_of_many_generators_tells_apart_are_two() -> None:
    """3000 generators move two sets of six pieces alike and one moves the second set only. They were taken for one set of pieces
    with two stickers on Quantum Cube v3, and its ladder left the second set unsolved (found by the certificate)."""
    rng, alone = np.random.default_rng(5), np.r_[np.arange(6), [7, 8, 6, 9, 10, 11]]
    alike = [np.r_[p, p + 6] for p in (rng.permutation(6) for _ in range(3000))]
    perms = np.asarray([*alike, alone], dtype=np.int32)
    colours = np.r_[np.arange(6), np.arange(6)]
    assert [seed for seed in range(12) if len(find_kinds(perms, colours, seed=seed)) != 2] == []
    assert [seed for seed in range(12) if Chain(perms, seed=seed).order != 720 * 360] == []


def test_places_counts_where_a_group_can_bring_stickers(toy) -> None:
    """``Pool.spread`` stops when it has found that many: on a Quantum Cube it went on for hours after the last one."""
    _, model, _ = toy
    pool = Pool(WordBall(model.gens, model.move_cost, model.inverse, 2000), find_kinds(images(model), model.visible),
                model.visible)
    turn = np.asarray(model.gens, dtype=np.int64)
    first = np.stack([np.arange(3), np.array([1, 2, 0])])
    seen = {frozenset(zip(*first.tolist()))}
    new = list(seen)
    while new:
        new = list({frozenset((int(g[a]), int(g[b])) for a, b in x) for x in new for g in turn} - seen)
        seen.update(new)
    assert pool._places(first, turn, 10**6) == len(seen) > 100
    assert pool._places(first, turn, 50) == 51


def test_chain_does_not_miss_what_one_of_many_generators_does() -> None:
    """Random products of 3000 even permutations and a single odd one can all be even. Then the order came out half as large, as
    for the one loop of 2876 with a parity of its own on the 3x5x7. The odd one is last in order: no orbit is made with it."""
    rng, odd = np.random.default_rng(3), np.asarray([7, 6, 5, 4, 3, 2, 0, 1], dtype=np.int32)
    even = [p for p in (rng.permutation(8).astype(np.int32) for _ in range(6000)) if permutation_sign(p) != permutation_sign(odd)]
    perms = np.asarray([*even, odd])
    assert [seed for seed in range(24) if Chain(perms, seed=seed).order != math.factorial(8)] == []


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
    limit = SharedConfig().exact_bits
    small = [i for i, r in enumerate(shared.rungs) if r.mode == "table" and r.plan.bits <= limit and not r.parity]
    assert small or name == "toy"
    for i in small:                                              # their solutions are looked up, not estimated
        assert shared.rungs[i].moves == pytest.approx(ladder.rungs[i].table.dist.mean())


def test_puzzle_outside_the_theory_and_the_order_of_the_rungs() -> None:
    model = build_point_model(get_puzzle("davids_gear").build())
    shared = best_shared(model, analyse(model), orders=["dear"])
    assert shared.complete and not shared.exact                  # its gears tie kinds together
    order = EXCEPTIONS.get(shared.order, TEMPLATE)
    place = [order.index(f) for r in shared.rungs for f in r.plan.families]
    assert place == sorted(place)
    cfg = SharedConfig()
    assert all(r.plan.bits <= (cfg.macro_bits if i else cfg.first_bits) for i, r in enumerate(shared.rungs))


def test_a_macro_is_found_everywhere_it_can_be_played_for_the_least(toy) -> None:
    _, model, _ = toy
    kinds = find_kinds(images(model), model.visible)
    pool = Pool(WordBall(model.gens, model.move_cost, model.inverse, 2000), kinds, model.visible)
    turns = np.arange(1, 1 + model.num_moves)
    macro = 1 + int(np.argmax((pool.tables[1:] != np.arange(model.n)).any(axis=1)))
    held = kinds[0].slots[0]
    allowed = np.ones((model.n, model.n), dtype=bool)
    allowed[held] = np.eye(model.n, dtype=bool)[held]            # nothing may come to these places but what is there
    rows = pool.spread(macro, turns, allowed, most=500)
    assert len(rows)
    assert (pool.tables[rows][:, held] == held).all()
    for r in rows[:40]:
        word = pool.word(int(r))
        assert (model.compile(word) == pool.tables[r]).all() and model.word_cost(word) <= pool.cost[r]
    # every conjugate by one turn that holds them is there, or something as cheap that does the same
    by_table = {t.tobytes(): int(c) for t, c in zip(pool.tables, pool.cost)}
    for g in range(model.num_moves):
        word = (g, *pool.word(macro), int(model.inverse[g]))
        table = model.compile(word).astype(np.int16)
        if (table[held] == held).all() and (table != np.arange(model.n)).any():
            assert by_table[table.tobytes()] <= model.word_cost(word)


def check_that_a_parity_is_put_right_early(model, specs) -> None:
    """The corners of a 4x4x4 can only be left odd with a long word. A short one before the centres, and they never are."""
    ladder = Ladder(model, analyse(model), specs)
    j, entry = next((j, e) for j, s in enumerate(specs) for e in s.settles or [])
    i = entry["rung"]
    assert j < i
    plain = ActionSet.from_words(model, [tuple(specs[i].action_words[a]) for a in entry["actions"]])
    quotient = Quotient(ladder._features(specs[i]), plain)
    settler = Bridger(model, quotient, ladder.alg, [tuple(w) for w in entry["words"]])
    dear = max(model.word_cost(tuple(w)) for w in specs[i].action_words)
    assert max(settler.costs) < 0.8 * dear
    earlier = [f for s in specs[:j] for f in ladder._features(s)]
    assert ladder._fixes(earlier, model.compile_many(settler.words)).all()
    rng, odd = np.random.default_rng(0), 0
    tables = [model.compile_many([tuple(w) for w in s.action_words]) for s in specs]
    for n in range(20):
        lab = np.arange(model.n)
        for _ in range(40):                                      # what the rungs before may leave
            t = tables[int(rng.integers(j, len(specs)))]
            lab = lab[t[rng.integers(len(t))]]
        lab = lab[model.compile(settler.words[0])] if n % 2 else lab
        odd += settler.group.contains(quotient.project(lab)) is False
        for a in settler.plan(quotient.project(lab)):
            lab = lab[model.compile(settler.words[a])]
        for t in tables[j:i]:                                    # whatever the rungs between do
            for _ in range(15):
                lab = lab[t[rng.integers(len(t))]]
        assert settler.group.contains(quotient.project(lab))
    assert 3 < odd < 17


@pytest.mark.skipif(not (CORPUS / "pg").exists(), reason="the corpus is not here")
def test_wings_are_the_same_rungs_wherever_they_come_and_walks_mix() -> None:
    rows = []
    for name in ("pg_4x4x4", "pg_5x5x5"):                        # first in the one, after the edges in the other
        model = build_point_model(open_puzzle(name).build())
        shared = design_shared(model, analyse(model))
        assert shared.complete
        cfg = SharedConfig()
        learned = [r for r in shared.rungs if r.mode == "learned"]
        assert all(cfg.least_mixing <= r.mixing <= 1.5 * cfg.mixing for r in learned)
        rows.append({"puzzle": name, **shared.report()})
        if name == "pg_4x4x4":
            check_that_a_parity_is_put_right_early(model, shared.specs)
    wings = [[rung_type(row, g) for g in row["rungs"] if g["family"] == "wing"] for row in rows]
    assert wings[0] == wings[1] and len(wings[0]) == 2
    text = catalogue(rows)
    assert "2 puzzles, 2 with a ladder that is proven complete" in text and "pg_4x4x4, pg_5x5x5" in text


@pytest.mark.skipif(not (COLLECTION / "cuboid-3x3x2.npz").exists(), reason="the collection is not here")
def test_certificate_knows_that_the_stickers_of_a_piece_stay_together() -> None:
    """The corners of a 3x3x2 have stickers in several orbits, of which the ladder watches only some."""
    model = build_point_model(open_puzzle("cuboid-3x3x2").build())
    structure = analyse(model)
    shared = best_shared(model, structure)
    ladder = Ladder(model, structure, shared.specs, mitm_radius=3).build()
    watched = {f.orbit.index for r in ladder.rungs for f in r.features}
    assert any(o.index not in watched for o in structure.orbits)
    assert certify_ladder(ladder).verdict == "COMPLETE"
    for i in range(len(ladder.rungs)):                           # but every rung is needed
        rest = SimpleNamespace(rungs=ladder.rungs[:i] + ladder.rungs[i + 1:], structure=structure, model=model)
        assert not goal_means_solved(rest)[0]


@pytest.mark.skipif(not (COLLECTION / "gear-5x5.npz").exists(), reason="the collection is not here")
def test_look_alikes_exchanged_unseen_are_not_forgotten() -> None:
    """The 5x5x5 gear cube ties its wings to its corners: two wings that look alike, exchanged unseen, leave the corners odd. No
    macro puts that right, so the two are one rung."""
    model = build_point_model(open_puzzle("gear-5x5").build())
    structure, notes = analyse(model), []
    shared = design_shared(model, structure, log=notes.append)
    assert not shared.exact and shared.complete
    assert "rungs 0 and 1 are made one" in notes
    assert shared.rungs[0].plan.families == ["wing", "corner"]
    ladder = Ladder(model, structure, shared.specs, mitm_radius=3).build()
    assert certify_ladder(ladder).verdict == "COMPLETE"


def test_cosets_and_elements_with_given_images() -> None:
    rng = np.random.default_rng(3)
    gens = np.array([[1, 2, 3, 0, 4, 5], [0, 1, 2, 3, 5, 4]])   # a turn of four, and an exchange of two
    chain = Chain(gens, base=[0, 4])
    group = [chain.random_element() for _ in range(60)]
    keys = set()
    for _ in range(3000):
        p = rng.permutation(6)
        key = chain.coset(p)
        assert (key == chain.coset(p[group[rng.integers(60)]])).all()
        keys.add(key.tobytes())
    assert len(keys) == 720 // chain.order
    assert (chain.with_images([2, 5]) == [2, 3, 0, 1, 5, 4]).all()
    assert chain.with_images([4]) is None


def test_the_catalogue_counts_near_relatives_apart() -> None:
    def row(name: str, app: str, families: list[str]) -> dict:
        rungs = [{"family": f, "kinds": [0], "bits": 40.0, "mode": "learned", "mixing": 10} for f in families]
        return {"puzzle": name, "app": app, "complete": True, "order": "dear", "moves": 1.0, "kinds": ["12s2f0t2 A"],
                "rungs": rungs}

    text = catalogue([row("a", "one", ["edge+", "wing"]), row("b", "one", ["edge+"]), row("c", "two", ["wing"])])
    assert "| another puzzle | 4 | 3 |" in text
    assert "| another puzzle, with the same families solved before | 2 | 1 |" in text       # the wings come after edges only in a
    assert "| a puzzle of another app of Cube_Modeling | 2 | 1 |" in text
    assert "| a puzzle of another app, with the same families solved before | 0 | 0 |" in text


def test_a_certificate_is_for_one_design(tmp_path) -> None:
    (tmp_path / DESIGN_FILE).write_text("one")
    assert certified(tmp_path) is None
    (tmp_path / CERTIFICATE_FILE).write_text(json.dumps({"verdict": "COMPLETE", "design": design_hash(tmp_path)}))
    assert certified(tmp_path) == "COMPLETE"
    (tmp_path / DESIGN_FILE).write_text("another")
    assert certified(tmp_path) is None


@pytest.mark.skipif(not (COLLECTION / "kilominx.npz").exists(), reason="the collection is not here")
def test_a_collected_puzzle_has_the_axes_of_its_turns() -> None:
    entry = open_puzzle("kilominx")
    placement, puzzle = entry.placement(), entry.build()
    assert set(placement.axes) == set(puzzle.move_names)         # every move of a Kilominx is one turn
    axes = {name: np.asarray(a) for name, a in placement.axes.items()}
    for m, name in enumerate(puzzle.move_names):                 # and a turn back is about the opposite axis
        assert np.allclose(axes[name], -axes[puzzle.move_names[puzzle.inverse[m]]], atol=1e-3)


@pytest.mark.skipif(not (DATA / "auto/pg_4x4x4/shared_r7/ladder.json").exists(), reason="no shared ladders here")
def test_a_shared_ladder_is_found_by_name() -> None:
    assert find_ladder("pg_4x4x4:shared").run == DATA / "auto/pg_4x4x4/shared_r7"
    assert lesson_names("pg_4x4x4:shared,pg_3x3x3") == ["pg_4x4x4:shared", "pg_3x3x3"]
    with pytest.raises(ValueError, match="unknown puzzle"):
        lesson_names("no_such_puzzle")


@pytest.mark.skipif(not (COLLECTION / "lanlan-master-clover-cube.npz").exists(), reason="the collection is not here")
def test_kinds_that_turn_in_step_do_not_multiply() -> None:
    """Twelve kinds of the Master Clover Cube turn in place and belong together: all their turns at once are 4^12, which took
    more than 12 GB. One kind at a time generates the same group."""
    model = build_point_model(open_puzzle("lanlan-master-clover-cube").build())
    found = unseen_subgroup(images(model), find_kinds(images(model), model.visible), np.asarray(model.visible, dtype=np.int64))
    assert found is not None and members(Chain(images(model)), np.asarray(found.gens, dtype=np.int32)).all()
    assert all((model.visible[g] == model.visible).all() for g in np.asarray(found.gens))



@pytest.mark.skipif(not (COLLECTION / "lanlan-sunflower-cube.npz").exists(), reason="the collection is not here")
def test_the_sunflower_cube_does_all_that_its_parities_allow() -> None:
    """Every arrangement of its 12 edges, 24 leaves and 8 hidden corners, but the flips of the edges are even together and the
    three parities are one. All the loops found are moves, not the first 48 only: its ladder is 203 moves for that, not 543."""
    puzzle = open_puzzle("lanlan-sunflower-cube").build()
    assert puzzle.num_moves >= 1032
    order = Chain(images(build_point_model(puzzle))).order
    assert order == math.factorial(12) * 2 ** 11 * math.factorial(24) * math.factorial(8) // 4


@pytest.mark.skipif(not (COLLECTION / "lanlan-andromeda-cube.npz").exists(), reason="the collection is not here")
def test_the_andromeda_cube_has_the_parities_that_only_more_loops_showed() -> None:
    """No net twist of the corners, no net flip of the edges, and two sums of parities that stay even: 24 times less than every
    arrangement of 8 corners, 12 edges and three sets of 24. The 288 loops found first gave a fourth of it."""
    order = Chain(images(build_point_model(open_puzzle("lanlan-andromeda-cube").build()))).order
    assert order == math.factorial(8) * 3 ** 8 * math.factorial(12) * 2 ** 12 * math.factorial(24) ** 3 // 24


@pytest.mark.parametrize("name, before, now", [
    ("dayan-shuangfeiyan", 15.252, 51.280), ("mf8-quantum-cube-v1", 35.531, 94.032), ("mf8-quantum-cube-v2", 47.857, 94.333),
    ("mf8-quantum-cube-v3", 41.422, 102.002), ("cuboid-3x3x5-trio", 23.331, 23.632)])
def test_the_loops_of_five_puzzles_reach_what_the_first_ones_did_not(name: str, before: float, now: float) -> None:
    """Their first loops came from an export that lost all turns of an axis, told hidden pieces apart that nobody can, or stopped
    one turn too early (docs/shared_ladders.md, section 1)."""
    if not (COLLECTION / f"{name}.npz").exists():
        pytest.skip("the collection is not here")
    order = math.log10(Chain(images(build_point_model(open_puzzle(name).build()))).order)
    assert order == pytest.approx(now, abs=1e-3) and order > before
