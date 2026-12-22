"""Puzzles whose moves can be blocked (deeprubik/sim/partial.py), checked by brute force on the 8-puzzle."""
from __future__ import annotations

import json

import numpy as np
import pytest

from deeprubik.algebra.groupoid import build_shape_graph
from deeprubik.algebra.notation import PartialNotation
from deeprubik.io.tables import PuzzleFileError, load_tables, puzzle_from_arrays, save_tables
from deeprubik.puzzles.registry import PUZZLES, file_entry
from deeprubik.puzzles.toy.sliding import SHAPES, STATE_COUNT, build_sliding
from deeprubik.sim.gather import GatherPuzzle
from deeprubik.sim.partial import BlockerRule, IllegalMove, PartialPuzzle, ShapeGraph
from deeprubik.utils.fingerprint import puzzle_fingerprint


@pytest.fixture(scope="module")
def sliding() -> PartialPuzzle:
    return build_sliding()


def _random_states(p: PartialPuzzle, n: int, depth: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([p.apply_word(p.goal, p.legal_walk(rng, depth)) for _ in range(n)])


def test_moves_and_legality(sliding) -> None:
    p = sliding
    assert (p.num_moves, p.dim, p.empty) == (24, 9, 8)
    assert [p.move_names[m] for m in np.flatnonzero(p.legal(p.goal[None])[0])] == ["5D", "7R"]
    with pytest.raises(IllegalMove) as err:
        p.apply_word(p.goal, [p.move_names.index("5D"), p.move_names.index("0R")])
    assert err.value.step == 1
    # the user's property: after any legal move, its inverse is legal and undoes it
    for s in _random_states(p, 100, 120):
        for m in np.flatnonzero(p.legal(s[None])[0]):
            t = p.apply_word(s, [int(m)])
            assert np.array_equal(p.apply_word(t, [int(p.inverse[m])]), s)


def test_reachable_states_by_brute_force(sliding) -> None:
    p = sliding
    seen = {p.goal.tobytes()}
    frontier = p.goal[None]
    while len(frontier):
        legal = p.legal(frontier)
        nxt = [p.apply(frontier[legal[:, m]], m) for m in range(p.num_moves) if legal[:, m].any()]
        rows = np.concatenate(nxt)
        new = []
        for r in rows:
            k = r.tobytes()
            if k not in seen:
                seen.add(k)
                new.append(r)
        frontier = np.array(new, dtype=np.uint8).reshape(-1, p.dim)
    assert len(seen) == STATE_COUNT


def test_shape_graph(sliding) -> None:
    p = sliding
    g = build_shape_graph(p)
    report = g.check(p.images, p.inverse)
    # each slide is legal in exactly one shape (its target cell empty): 24 edges over 9 shapes
    assert report == {"shapes": SHAPES, "edges": 24, "max_depth": 4, "legal_moves_min": 2,
                      "legal_moves_mean": 2.67, "legal_moves_max": 4}
    tracks = g.compute_tracks(p.images)
    for s in range(g.n_shapes):
        state = p.apply_word(p.goal, g.path(s))
        assert np.array_equal(np.flatnonzero(state != p.empty), g.keys[s])
        assert np.array_equal(state[tracks[s]], p.goal[g.keys[0]])          # tracks follow the home stickers
        assert np.array_equal(p.apply_word(state, g.path_home(s, p.inverse)), p.goal)
    states = _random_states(p, 300, 150, seed=3)
    assert (g.legal(p.occupied(states)) == p.legal(states)).all()
    assert build_shape_graph(p) is not g                                       # a blocker rule is searched each time


def test_shape_graph_rule_and_its_checks(sliding) -> None:
    p = sliding
    g = build_shape_graph(p)
    q = PartialPuzzle(tables=p.tables, empty=p.empty, rule=g, tokens=p.tokens)
    states = _random_states(p, 200, 150, seed=5)
    assert (q.legal(states) == p.legal(states)).all()
    rng = np.random.default_rng(7)
    word = q.legal_walk(rng, 400)
    assert np.array_equal(q.apply_word(q.goal, word), p.apply_word(p.goal, word))
    assert puzzle_fingerprint(q) != puzzle_fingerprint(p)
    # a wrong edge, and a missing inverse edge, are both caught
    wrong = g.edge_target.copy()
    wrong[0] = (wrong[0] + 1) % g.n_shapes
    bad = ShapeGraph(keys=g.keys, parent=g.parent, parent_move=g.parent_move, edge_ptr=g.edge_ptr,
                     edge_move=g.edge_move, edge_target=wrong, num_moves=g.num_moves)
    with pytest.raises(ValueError, match="does not reach"):
        bad.check(p.images, p.inverse)
    keep = np.ones(g.n_edges, dtype=bool)
    keep[g.edge_ptr[1]] = False                       # drop one edge of shape 1 (it is some edge's inverse)
    counts = np.diff(g.edge_ptr) - np.bincount(np.repeat(np.arange(g.n_shapes), np.diff(g.edge_ptr))[~keep],
                                               minlength=g.n_shapes)
    holed = ShapeGraph(keys=g.keys, parent=g.parent, parent_move=g.parent_move,
                       edge_ptr=np.concatenate([[0], np.cumsum(counts)]), edge_move=g.edge_move[keep],
                       edge_target=g.edge_target[keep], num_moves=g.num_moves)
    with pytest.raises(ValueError, match="inverse move|tree edge"):
        holed.check(p.images, p.inverse)


def test_legal_walk_is_uniform_over_shapes(sliding) -> None:
    """Proposing one of all 24 moves and staying put when it is blocked is a symmetric walk, so the gap
    ends up in every cell equally often. Choosing among the legal moves only would favour the centre
    (4 moves) over the corners (2 moves) in the ratio of their move counts."""
    p = sliding
    rng = np.random.default_rng(11)
    n = 2000
    cells = np.array([int(np.flatnonzero(p.apply_word(p.goal, p.legal_walk(rng, 300)) == p.empty)[0])
                      for _ in range(n)])
    counts = np.bincount(cells, minlength=9)
    chi2 = float(((counts - n / 9) ** 2 / (n / 9)).sum())
    assert chi2 < 30, counts                          # 8 degrees of freedom: p ~ 2e-4 at 30

    def legal_only_walk(steps: int) -> int:
        s = p.goal.copy()
        for _ in range(steps):
            options = np.flatnonzero(p.legal(s[None])[0])
            s = p.apply(s[None], int(rng.choice(options)))[0]
        return int(np.flatnonzero(s == p.empty)[0])

    biased = np.bincount([legal_only_walk(40) for _ in range(n)], minlength=9)
    assert float(((biased - n / 9) ** 2 / (n / 9)).sum()) > 60, biased


def test_simplify_never_makes_a_step_illegal(sliding) -> None:
    p = sliding
    rng = np.random.default_rng(13)
    for _ in range(50):
        w = p.legal_walk(rng, 200)
        back = [int(p.inverse[m]) for m in reversed(w)]
        assert p.simplify(w + back) == []
        k = int(rng.integers(0, len(w) + 1))
        end = p.apply_word(p.goal, w[:k])
        legal = np.flatnonzero(p.legal(end[None])[0])
        m = int(rng.choice(legal))
        noisy = w[:k] + [m, int(p.inverse[m])] + w[k:]
        out = p.simplify(noisy)
        assert len(out) <= len(w)
        assert np.array_equal(p.apply_word(p.goal, out), p.apply_word(p.goal, w))


def test_runs_of_one_part_are_merged() -> None:
    """A ring of four positions turned by quarter and half turns of one part (no blockers)."""
    rot = {"r": [3, 0, 1, 2], "r'": [1, 2, 3, 0], "r2": [2, 3, 0, 1]}
    names = tuple(rot)
    idx = np.array([rot[n] for n in names], dtype=np.intp)
    tables = GatherPuzzle(name="ring", move_names=names, idx=idx, add=np.zeros(idx.shape, dtype=np.int16),
                          modulus=np.full(4, 256, dtype=np.int16), goal=np.arange(4, dtype=np.uint8),
                          inverse=np.array([1, 0, 2], dtype=np.intp))
    p = PartialPuzzle(tables=tables, empty=9, rule=BlockerRule((np.array([]),) * 3, 4), axis=np.zeros(3))
    r, rp, r2 = 0, 1, 2
    assert p.simplify([r, r]) == [r2]
    assert p.simplify([r, r, r, r]) == []
    assert p.simplify([r, r2]) == [rp]
    assert p.simplify([r, rp, r2]) == [r2]


def test_tables_files(sliding, tmp_path) -> None:
    p = sliding
    for ext in ("npz", "json"):
        path = tmp_path / f"sliding.{ext}"
        save_tables(p, path)
        q, added = load_tables(path)
        assert isinstance(q, PartialPuzzle) and added == []
        assert puzzle_fingerprint(q) == puzzle_fingerprint(p)
        assert q.tokens == p.tokens
    data = json.loads((tmp_path / "sliding.json").read_text())
    with pytest.raises(PuzzleFileError, match="must give 'inverse'"):
        puzzle_from_arrays({k: v for k, v in data.items() if k != "inverse"})
    with pytest.raises(PuzzleFileError, match="needs 'empty'"):
        puzzle_from_arrays({k: v for k, v in data.items() if k != "empty"})
    # two moves with the same table are fine when their blockers differ (4R and 5L both swap cells 4 and 5),
    # but not when the blockers are the same too
    twice = dict({k: v for k, v in data.items() if k != "add"}, idx=data["idx"] + [data["idx"][0]],
                 blockers=data["blockers"] + [data["blockers"][0]], move_names=data["move_names"] + ["copy"],
                 tokens=data["tokens"] + ["copy"], inverse=data["inverse"] + [len(data["idx"])])
    with pytest.raises(PuzzleFileError, match="same effect"):
        puzzle_from_arrays(twice)


def test_file_entry_writes_moves_as_made(sliding) -> None:
    entry = file_entry(sliding)
    notation = entry.notation(None)
    assert isinstance(notation, PartialNotation) and entry.default_ladder == "auto"
    word = notation.parse("5D 4R 1D")
    assert notation.format(word) == "5D 4R 1D" and notation.lengths(word) == {"turns": 3}


def test_existing_fingerprints_are_unchanged() -> None:
    """Recorded before bandaged puzzles were added: cached ladders and trained networks stay valid."""
    expected = {"maltese": "3cb768e9d78ebd81", "tangram_extreme": "ce312ee8f8d1ab64",
                "tangram_original": "15ddafd486585529", "toy": "aa84ed68b0319a08"}
    for name, fp in expected.items():
        assert puzzle_fingerprint(PUZZLES[name].build()) == fp, name
    davids, _ = load_tables("deeprubik/puzzles/davids_gear/tables.json")
    assert puzzle_fingerprint(davids) == "c8245925a12eb354"
