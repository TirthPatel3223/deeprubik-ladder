"""Can a rung's actions reach the states the earlier rungs hand it? (deeprubik/ladder/reach.py), on the two-face toy puzzle."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.quotient import ActionSet, Quotient
from deeprubik.ladder.reach import Bridger, ReachGroup, check_reach, point_layout, table_point_perm
from deeprubik.puzzles.toy.two_face_corners import LADDER


def _quiet(_msg: str) -> None:
    pass


def _scrambled(puzzle, st, q: Quotient, moves: list[int], n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        state = puzzle.apply_word(puzzle.goal, rng.choice(moves, size=30).tolist())
        out.append(q.project(st.decode(state)))
    return np.stack(out)


def test_a_subgroup_leaves_states_unreachable_and_the_whole_group_reaches_all(toy) -> None:
    puzzle, model, st = toy
    feats = [st.feature(0, "full")]
    only_u = Quotient(feats, ActionSet.from_words(model, [(0,), (1,)]))
    every = Quotient(feats, ActionSet.from_words(model, [(0,), (1,), (2,), (3,)]))

    from_u = _scrambled(puzzle, st, only_u, [0, 1], 40, seed=0)
    from_all = _scrambled(puzzle, st, only_u, [0, 1, 2, 3], 40, seed=1)

    rep_u = check_reach(only_u, from_u)
    assert rep_u.reachable.all(), "every state that U turns make must be reachable with U turns"
    rep_all = check_reach(only_u, from_all)
    assert rep_all.unreachable.any() and not rep_all.unknown.any()
    # the states reachable by U turns alone are reported reachable, the others are not
    only_u_states = {tuple(s) for s in from_u}
    for s, r in zip(from_all, rep_all.reachable):
        if tuple(s) in only_u_states:
            assert r
    assert check_reach(every, from_all).reachable.all()


def test_group_order_matches_the_toy_puzzle(toy) -> None:
    _, model, st = toy
    q = Quotient([st.feature(0, "full")], ActionSet.from_words(model, [(0,), (1,), (2,), (3,)]))
    assert round(2 ** ReachGroup(q).order_log2) == 29_160


def test_point_permutations_move_the_goal_to_the_projected_state(toy) -> None:
    puzzle, model, st = toy
    feats = [st.feature(0, "full")]
    q = Quotient(feats, ActionSet.from_words(model, [(0,), (2,)]))
    offset = point_layout(q.radix)
    goal_points = offset[:-1] + q.goal.astype(np.int64)
    for a in range(q.n_actions):
        perm = table_point_perm(feats, q.actions.tables[a], offset)
        new_state = q.step(q.goal[None, :], a)[0]
        assert set(perm[goal_points]) == set(offset[:-1] + new_state.astype(np.int64))


def test_bridge_candidates_keep_the_earlier_rungs_solved(toy) -> None:
    _, model, st = toy
    ladder = Ladder(model, st, LADDER, mitm_radius=4, log=_quiet).build()
    words = ladder.bridge_candidates(1, 4, min_depth=3, max_depth=8)
    assert words, "scramble plus solution of rung 0 gave no word"
    place = st.feature(0, "multiset")
    for w in words:
        assert len(w) > 0
        assert (place.compute(model.compile(w)[None, :]) == place.goal).all()


def test_a_bridger_carries_states_into_the_reachable_set_and_does_not_touch_the_actions(toy) -> None:
    puzzle, model, st = toy
    feats = [st.feature(0, "full")]
    only_u = Quotient(feats, ActionSet.from_words(model, [(0,), (1,)]), name="u")
    alg = Ladder(model, st, LADDER, mitm_radius=4, log=_quiet).alg
    bridger = Bridger(model, only_u, alg, [(2,)])               # one L turn
    assert bridger.words == [(2,), alg.invert((2,))] and bridger.inverse == [1, 0]

    rng = np.random.default_rng(3)
    for _ in range(20):                                         # a U walk, then one L turn: one bridge undoes it
        state = puzzle.apply_word(puzzle.goal, rng.choice([0, 1], size=25).tolist() + [2])
        vec = only_u.project(st.decode(state))
        assert check_reach(only_u, vec[None, :]).unreachable.all()
        plan = bridger.plan(vec)
        assert plan == [1]
        after = bridger.step(vec, plan[0])
        assert check_reach(only_u, after[None, :]).reachable.all()
        assert bridger.plan(after) == []
    out, cost, ok = bridger.bridge(np.stack([only_u.project(st.decode(puzzle.apply_word(puzzle.goal, [0, 2])))]))
    assert ok.all() and cost[0] == model.word_cost((2,))
    assert only_u.n_actions == 2                                # the bridge is not one of the rung's actions


def test_bridge_words_join_the_spec_not_the_actions(toy) -> None:
    _, model, st = toy
    plain = Ladder(model, st, LADDER, mitm_radius=4, log=_quiet)
    spec = replace(LADDER[1], bridge_words=[[0, 2, 1, 3]])
    bridged = Ladder(model, st, [LADDER[0], spec], mitm_radius=4, log=_quiet)
    # the actions (and so a network trained on them) keep their fingerprint
    assert bridged.rung_fingerprints()[1]["actions"] == plain.rung_fingerprints()[1]["actions"]
