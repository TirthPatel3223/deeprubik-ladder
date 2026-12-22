"""The ladder certificate and the legal-state check (deeprubik/ladder/certify.py), against brute force on the two-face toy puzzle
(29,160 visible states, small enough to enumerate)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from deeprubik.algebra.schreier import Chain
from deeprubik.ladder import certify
from deeprubik.ladder.certify import LabelChain, StateCheck, certify_ladder
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.quotient import ActionSet, Quotient
from deeprubik.ladder.reach import ReachGroup
from deeprubik.puzzles.toy.two_face_corners import LADDER


def _quiet(_msg: str) -> None:
    pass


def _bfs_vectors(q: Quotient) -> set[bytes]:
    seen = {q.goal.tobytes()}
    frontier = [q.goal.copy()]
    while frontier:
        nxt = []
        for s in frontier:
            for a in range(q.n_actions):
                t = q.step(s[None], a)[0]
                if t.tobytes() not in seen:
                    seen.add(t.tobytes())
                    nxt.append(t)
        frontier = nxt
    return seen


def _bfs_states(puzzle, n_moves: int) -> set[bytes]:
    seen = {puzzle.goal.tobytes()}
    frontier = [puzzle.goal.copy()]
    while frontier:
        nxt = []
        for s in frontier:
            for m in range(n_moves):
                t = puzzle.apply_word(s, [m])
                if t.tobytes() not in seen:
                    seen.add(t.tobytes())
                    nxt.append(t)
        frontier = nxt
    return seen


@pytest.fixture(scope="module")
def toy_ladder(toy):
    _, model, st = toy
    return Ladder(model, st, LADDER, mitm_radius=5, log=_quiet).build()


@pytest.mark.parametrize("kind,mask", [("full", None), ("multiset", None), ("full", "one"), ("full", "two"),
                                       ("shape", None), ("multiset", "two")])
@pytest.mark.parametrize("words", [[(0,), (1,)], [(0,), (1,), (2,), (3,)], [(0,), (2,)]])
def test_orbit_size_counts_states_with_look_alike_goals_exactly(toy, kind, mask, words) -> None:
    """|H| / |setwise stabiliser| equals the breadth-first count, also when goal slots look alike (L > 1)."""
    _, model, st = toy
    cols = sorted(set(model.visible.tolist()))
    m = {None: None, "one": cols[:1], "two": cols[:2]}[mask]
    q = Quotient([st.feature(0, kind, m)], ActionSet.from_words(model, words))
    assert ReachGroup(q).orbit_size() == len(_bfs_vectors(q))


def test_the_toy_ladder_is_certified_complete(toy_ladder) -> None:
    cert = certify_ladder(toy_ladder)
    assert cert.verdict == "COMPLETE"
    assert cert.visible_states == 29_160
    assert all(r.verdict == "COMPLETE" for r in cert.rungs)
    assert all(r.table_states == r.actions_reached for r in cert.rungs)
    assert np.prod([r.handed for r in cert.rungs]) == cert.visible_states


def test_a_rung_whose_actions_generate_a_subgroup_is_a_gap_of_the_right_size(toy, toy_ladder) -> None:
    _, model, st = toy
    w = tuple(toy_ladder.rungs[1].actions.words[0])
    bad = [LADDER[0], replace(LADDER[1], action_words=[list(w), list(toy_ladder.alg.invert(w))])]
    ladder = Ladder(model, st, bad, mitm_radius=5, log=_quiet).build()
    cert = certify_ladder(ladder)
    assert cert.verdict == "GAP"
    r = cert.rungs[1]
    assert r.verdict == "GAP"
    assert r.reached == len(ladder.rungs[1].table) == len(_bfs_vectors(ladder.rungs[1].quotient))
    assert r.handed == len(_bfs_vectors(toy_ladder.rungs[1].quotient))
    # the witness is a legal state with rung 0 solved that rung 1's table does not hold
    puzzle = toy[0]
    state = np.asarray(r.witness, dtype=puzzle.goal.dtype)
    assert StateCheck(model, st).check(state).legal is True
    lab = st.decode(state)
    assert ladder.rungs[0].quotient.is_goal(ladder.rungs[0].quotient.project(lab)[None])[0]
    assert ladder.rungs[1].quotient.project(lab).tobytes() not in _bfs_vectors(ladder.rungs[1].quotient)


def test_a_ladder_that_leaves_pieces_unsolved_is_reported(toy) -> None:
    _, model, st = toy
    ladder = Ladder(model, st, LADDER[:1], mitm_radius=5, log=_quiet).build()
    cert = certify_ladder(ladder)
    assert cert.verdict == "INCOMPLETE_GOAL"
    assert cert.unsolved_at_goal and cert.visible_states is None


def _bridged_everything(rung, handed: set[bytes]) -> bool:
    """Brute force: does the Bridger carry every handed state into what the rung's actions reach?"""
    reach = _bfs_vectors(rung.quotient)
    dtype = rung.quotient.goal.dtype
    for key in handed:
        vec = np.frombuffer(key, dtype=dtype).copy()
        plan = rung.bridger.plan(vec) if rung.bridger is not None else []
        if plan is None:
            return False
        for a in plan:
            vec = rung.bridger.step(vec, a)
        if vec.astype(dtype).tobytes() not in reach:
            return False
    return True


def test_bridge_words_close_an_index_3_gap_and_the_verdict_agrees_with_brute_force(toy, toy_ladder) -> None:
    """The twist rung given only the actions that leave corner 0's twist alone (a subgroup of index 3, like the
    Skewby's twist sum): a gap; one bridge word that twists corner 0 closes it. Every COMPLETE verdict, with any set
    of bridge words, is checked by brute force over all 243 states the rung is handed."""
    _, model, st = toy
    full_rung = toy_ladder.rungs[1]
    handed = _bfs_vectors(full_rung.quotient)
    feat = full_rung.features[0]
    g0 = int(feat.goal[0])
    keeps, twists = [], []
    for w, t in zip(full_rung.actions.words, full_rung.actions.tables):
        src, lut = feat.transition(t)
        (keeps if int(lut[0, feat.goal[int(src[0])]]) == g0 and int(src[0]) == 0 else twists).append(list(w))
    assert keeps and twists
    spec = replace(LADDER[1], mode="learned", action_words=keeps)
    plain = Ladder(model, st, [LADDER[0], spec], mitm_radius=5, log=_quiet).build()
    cert = certify_ladder(plain).rungs[1]
    assert cert.verdict == "GAP" and cert.handed == len(handed) and cert.handed == 3 * cert.reached
    assert not _bridged_everything(plain.rungs[1], handed)

    one = Ladder(model, st, [LADDER[0], replace(spec, bridge_words=[twists[0]])], mitm_radius=5, log=_quiet).build()
    cert = certify_ladder(one).rungs[1]
    assert cert.verdict == "COMPLETE" and cert.bridges_cover
    assert _bridged_everything(one.rungs[1], handed)

    words = [tuple(w) for w in full_rung.actions.words]
    few = [list(words[0]), list(toy_ladder.alg.invert(words[0]))]
    for k in range(1, 4):
        bridged = Ladder(model, st, [LADDER[0], replace(spec, action_words=few,
                                                        bridge_words=[list(w) for w in words[1:1 + k]])],
                         mitm_radius=5, log=_quiet).build()
        if certify_ladder(bridged).rungs[1].verdict == "COMPLETE":
            assert _bridged_everything(bridged.rungs[1], handed), "certified complete but a handed state is not bridged"


def test_state_check_agrees_with_the_enumerated_state_space(toy) -> None:
    puzzle, model, st = toy
    legal = _bfs_states(puzzle, model.num_moves)
    assert len(legal) == 29_160
    check = StateCheck(model, st)
    orb = st.orbits[0]
    rng = np.random.default_rng(0)
    seen = {True: 0, False: 0}
    for _ in range(400):
        perm = rng.permutation(orb.n_pieces)
        lab = np.arange(model.n, dtype=np.int64)
        for b in range(orb.n_pieces):
            options = [int(p) for p in orb.pieces[perm[b]] if orb.arrangement[b, int(p), 0] >= 0]
            content = options[rng.integers(len(options))]
            lab[orb.pieces[b]] = orb.arrangement[b, content]
        state = model.labels_to_state(lab).astype(puzzle.goal.dtype)
        verdict = check.check(state)
        assert verdict.legal is not None
        assert verdict.legal == (state.tobytes() in legal)
        if verdict.legal:
            assert np.array_equal(model.labels_to_state(verdict.labels), state)
        seen[verdict.legal] += 1
    assert seen[True] and seen[False]


def test_state_check_rejects_impossible_patterns(toy) -> None:
    puzzle, model, st = toy
    check = StateCheck(model, st)
    assert check.check(puzzle.goal).legal is True
    bad = puzzle.goal.copy()
    p = st.orbits[0].pieces[0]
    bad[p[0]], bad[p[1]] = puzzle.goal[p[1]], puzzle.goal[p[0]]        # a mirror-image corner
    assert check.check(bad).legal is False
    assert check.check(puzzle.goal[:-1]).legal is False


def test_a_chain_knows_its_elements(toy) -> None:
    _, model, st = toy
    chain = LabelChain(model, st)
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = np.arange(model.n)
        for m in rng.integers(0, len(model.gens), 30):
            g = np.asarray(model.gens[m])[g]
        assert chain.holds(g)
        other = g.copy()
        other[[0, 1]] = other[[1, 0]]                            # two stickers of a corner change places
        assert not chain.holds(other)


def test_an_exchange_outside_the_group_is_refused(toy, monkeypatch) -> None:
    """The certificate takes the exchanges of look-alikes from the designer's code, but not on trust."""
    _, model, st = toy
    chain, anything = LabelChain(model, st), np.ones((model.n, model.n), dtype=bool)
    assert certify._count_exchanges(chain, anything, None, _quiet) is not None
    a, b = next((a, b) for a in range(model.n) for b in range(a) if model.visible[a] == model.visible[b])
    swap = np.arange(model.n, dtype=np.int32)
    swap[[a, b]] = b, a                                          # nobody sees it, and no turn does it
    monkeypatch.setattr(certify, "unseen_subgroup", lambda *_: Chain(swap[None]))
    with pytest.raises(ArithmeticError):
        certify._count_exchanges(chain, anything, None, _quiet)
