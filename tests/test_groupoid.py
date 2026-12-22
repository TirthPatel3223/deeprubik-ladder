"""From a bandaged puzzle to an ordinary one (deeprubik/algebra/groupoid.py), checked by brute force on two toys:
the 8-puzzle (a tables puzzle with a BlockerRule) and a bandaged 2x2x2 (a 3D model, deeprubik/io/geometry.py)."""
from __future__ import annotations

import numpy as np
import pytest
from sympy.combinatorics import Permutation, PermutationGroup

from deeprubik.algebra.groupoid import build_front, loop_edges, loop_permutations, prepare
from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.structure import analyse
from deeprubik.cli.main import main
from deeprubik.io.geometry import GeometryError, compile_bandaged_geometry, compile_geometry, geometry_from_dict
from deeprubik.io.tables import save_tables
from deeprubik.ladder.acceptance import AcceptanceConfig, deep_scrambles
from deeprubik.ladder.auto import AutoConfig, run_auto
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.specs import RungSpec
from deeprubik.puzzles.registry import file_entry
from deeprubik.puzzles.toy.bandaged_cube import bandaged_2x2_geometry, build_bandaged_2x2
from deeprubik.puzzles.toy.sliding import HOME_GROUP_ORDER, SHAPES, STATE_COUNT, build_sliding
from deeprubik.sim.partial import PartialPuzzle
from deeprubik.utils.fingerprint import puzzle_fingerprint
from tests.test_autotrain import QUICK_ACCEPT, TINY


@pytest.fixture(scope="module")
def sliding() -> PartialPuzzle:
    return build_sliding()


@pytest.fixture(scope="module")
def sliding_front(sliding):
    return build_front(sliding)


@pytest.fixture(scope="module")
def cube() -> PartialPuzzle:
    return build_bandaged_2x2()


def _all_states(p: PartialPuzzle) -> np.ndarray:
    """Every reachable state, by breadth-first search with legal moves only."""
    seen = {p.goal.tobytes()}
    frontier = p.goal[None]
    out = [p.goal[None]]
    while len(frontier):
        legal = p.legal(frontier)
        rows = np.concatenate([p.apply(frontier[legal[:, m]], m) for m in range(p.num_moves) if legal[:, m].any()])
        new = [r for r in rows if r.tobytes() not in seen and not seen.add(r.tobytes())]
        frontier = np.array(new, dtype=np.uint8).reshape(-1, p.dim)
        out.append(frontier)
    return np.concatenate(out)


def _home_states(front, n: int, seed: int) -> np.ndarray:
    """Random home-shape states of the full puzzle, made by physical loop words."""
    rng = np.random.default_rng(seed)
    p = front.partial
    out = []
    for _ in range(n):
        s = p.goal.copy()
        for m in rng.integers(0, front.home.num_moves, 25):
            s = p.apply_word(s, list(front.words[m]))
        out.append(s)
    return np.stack(out)


def test_sliding_front_end(sliding, sliding_front) -> None:
    r = sliding_front.report
    assert (r["shapes"], r["group_order"], r["plain_moves"], r["plain_group_order"]) == (SHAPES, HOME_GROUP_ORDER, 0, 1)
    assert SHAPES * HOME_GROUP_ORDER == STATE_COUNT
    # all loops together, as sympy sees them, generate the same group as the sifted generators
    g = sliding_front.graph
    u, m, v, _ = loop_edges(sliding, g)
    perms = loop_permutations(sliding, g, u, m, v)
    assert PermutationGroup([Permutation(p.tolist()) for p in perms]).order() == HOME_GROUP_ORDER


def test_coloured_count(sliding_front) -> None:
    """With tiles 0-3 one colour and 4-7 another, the even permutations reach C(8, 4) = 70 colourings, and
    the elements that only swap same-coloured tiles number 4! 4! / 2 (A_8 contains only even ones)."""
    from dataclasses import replace

    from deeprubik.algebra.groupoid import coloured_count

    home = sliding_front.home
    perms = [np.argsort(home.idx[m]) for m in range(home.num_moves)]
    assert coloured_count(home, perms)["count"] == HOME_GROUP_ORDER          # all tiles look different
    two = coloured_count(replace(home, goal=np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint8)), perms)
    assert (two["count"], two["colour_stabiliser"]) == (70, 288)


def test_loops_are_total_on_home_states(sliding_front) -> None:
    """A loop's physical word is legal from every home-shape state, and acts there as its home move."""
    f = sliding_front
    p, h = f.partial, f.home
    for s in _home_states(f, 100, seed=1):
        for k in range(h.num_moves):
            end = p.apply_word(s, list(f.words[k]))                 # raises if any step were blocked
            assert np.array_equal(h.apply(s[f.home_positions][None], k)[0], end[f.home_positions])
            assert (end != p.empty).sum() == len(f.home_positions)
    assert h.cost is not None and all(h.cost[k] == len(f.words[k]) for k in range(h.num_moves))


def test_bandaged_cube_by_brute_force(cube) -> None:
    p = cube
    assert [p.move_names[m] for m in np.flatnonzero(p.legal(p.goal[None])[0])] == ["U", "U'", "R", "R'"]   # F blocked
    front = build_front(p)
    states = _all_states(p)
    shapes = front.graph.shape_of(p.occupied(states))
    assert (shapes >= 0).all()
    counts = np.bincount(shapes, minlength=front.graph.n_shapes)
    # every shape has as many colourings as the home shape, and the home shape's are the vertex group's orbit
    assert (counts == counts[0]).all()
    assert counts[0] == front.report["group_order"]                  # every piece looks different here
    assert len(states) == front.graph.n_shapes * front.report["group_order"]


def test_bandaged_compile_refusals() -> None:
    data = bandaged_2x2_geometry()
    with pytest.raises(GeometryError, match="cut a piece"):
        compile_geometry(geometry_from_dict(data))                      # the always-legal compiler refuses it
    with pytest.raises(GeometryError, match="does not say"):
        compile_bandaged_geometry(geometry_from_dict({**data, "blocking": None}))


def test_solver_on_both_toys(sliding_front, cube) -> None:
    for front in (sliding_front, build_front(cube)):
        p, h = front.partial, front.home
        model = build_point_model(h)
        ladder = Ladder(model, analyse(model), [RungSpec("all", [(0, "full")] if len(analyse(model).orbits) == 1 else
                                                         [(o.index, "full") for o in analyse(model).orbits])],
                        mitm_radius=3, log=lambda _m: None).build()
        solver = front.solver(ladder)
        assert [r.spec.name for r in solver.rungs][0] == "shape"
        rng = np.random.default_rng(3)
        for _ in range(30):
            start = p.apply_word(p.goal, p.legal_walk(rng, 2000))
            word, per_rung = solver.solve(start)
            assert np.array_equal(p.apply_word(start, word), p.goal)     # every move checked
            assert len(word) <= sum(per_rung)


def test_partial_scrambles_are_legal_and_reproducible(sliding) -> None:
    from deeprubik.algebra.groupoid import proposals_per_move

    assert proposals_per_move(sliding) == 9.0                           # 24 slides; 24 legal ones over 9 shapes
    cfg = AcceptanceConfig(n_states=5, min_depth=50, max_depth=80)
    a, b = deep_scrambles(cfg, sliding), deep_scrambles(cfg, sliding)
    assert a == b
    for depth, word in a:
        assert 50 <= depth <= 80 and 0.6 * depth <= len(word) <= 1.5 * depth   # about depth moves made
        sliding.apply_word(sliding.goal, word)
    plain = deep_scrambles(cfg, 24)                                     # an ordinary puzzle draws as before
    assert [d for d, _ in plain] == [d for d, _ in deep_scrambles(cfg, 24)] and len(plain[0][1]) == plain[0][0]


def test_front_end_cache(sliding, tmp_path) -> None:
    full, home, front = prepare(sliding, cache_dir=tmp_path)
    full2, home2, front2 = prepare(sliding, cache_dir=tmp_path)
    assert list(tmp_path.glob("front_*.npz")) and puzzle_fingerprint(home) == puzzle_fingerprint(home2)
    assert front2.words == front.words and front2.report == front.report
    plain = build_point_model(home2)                                     # the cached home puzzle works as built
    assert plain.n == len(front.home_positions)


def test_one_command_on_the_8_puzzle(sliding, tmp_path, capsys) -> None:
    """The autopilot from a tables file to a verdict, then the command accept on its run folder."""
    path = tmp_path / "sliding.npz"
    save_tables(sliding, path)
    out = tmp_path / "run"
    from deeprubik.io.tables import load_tables

    entry = file_entry(load_tables(path)[0])
    summary = run_auto(entry, out_dir=out, cfg=AutoConfig(train=TINY, accept=QUICK_ACCEPT), log=lambda _m: None)
    assert summary["verdict"] == "PASS"
    assert summary["stages"]["front"]["group_order"] == HOME_GROUP_ORDER
    assert "Shape graph and loops" in (out / "report.md").read_text(encoding="utf-8")
    capsys.readouterr()
    assert main(["accept", str(out), "--puzzle", str(path), "--test", "8n_50dmin_200dmax",
                 "--out", str(tmp_path / "accept.json")]) == 0
    said = capsys.readouterr().out
    assert "front end from" in said and "PASS" in said


def test_curvy_copter_reduction_reaches_the_published_count() -> None:
    """The whole chain on a real jumbling puzzle: the simulator's engine, the exporter, the loader, the shape
    graph, the loops and the sifting. The coloured count of cube-shape positions comes out as Jaap's published
    figure, which the pipeline is never given. About 50 s the first time; the front end is then cached where
    the command auto looks for it (data/auto/curvy_copter/front)."""
    from math import factorial as f
    from pathlib import Path

    from deeprubik.algebra.groupoid import _Chain, coloured_count
    from deeprubik.io.partial import ExportMissing
    from deeprubik.puzzles.registry import get_puzzle

    entry = get_puzzle("curvy_copter")
    try:
        entry.build()
    except ExportMissing as err:
        pytest.skip(str(err))
    root = Path(__file__).resolve().parents[1]
    full, home, front = prepare(entry, cache_dir=root / "data" / "auto" / "curvy_copter" / "front")
    r = front.report
    perms = [np.argsort(home.idx[m]) for m in range(home.num_moves)]      # where each move sends a sticker
    cc = coloured_count(home, perms)
    assert cc["count"] == 586_323_739_637_911_270_195_200_000                # published: 8!·3^7·24!·2^12/(4!^6·2)
    assert r["group_order"] == cc["group_order"] == f(8) * 3 ** 7 * 2 ** 11 * f(24) // 2
    assert cc["colour_stabiliser"] == f(4) ** 6 // 2                        # same-coloured X-pieces, evenly
    assert r["plain_group_order"] == f(8) * 3 ** 7 * f(6) ** 4 * 2 ** 7      # the 12 half turns (tests/test_curvy.py)
    assert (r["plain_moves"], r["loop_moves"], r["loop_cost_min"], r["loop_cost_max"]) == (12, 36, 5, 7)

    # deep legal scrambles: the shape walk brings them home, and the loop they make is in the group the home
    # moves generate (a proper subgroup would hold a random loop with probability at most 1/2)
    hp = front.home_positions
    chain = _Chain(perms, len(hp))
    rng = np.random.default_rng(7)
    for _ in range(5):
        scramble = full.legal_walk(rng, 2000)
        walk, at_home = front.to_home(full.apply_word(full.goal, scramble))
        where = np.arange(full.dim)
        for m in scramble + walk:
            where = full.images[m][where]                                  # where each goal sticker is now
        assert np.isin(where[hp], hp).all()
        sigma = np.searchsorted(hp, where[hp])
        assert np.array_equal(at_home[sigma], full.goal[hp])
        assert chain.sift(sigma[None])[0]

    # the acceptance test's scrambles reach the far shapes: only about 1 proposal in 9.5 is legal here, and a
    # walk of 2,000-5,000 proposals ended at depth 9 on average and never beyond 17 (uniform over the
    # shapes: 12.1 on average, 13% at depth 20 or more)
    dist = np.asarray(front.graph.dist)
    ends = [int(front.graph.shape_of(full.occupied(full.apply_word(full.goal, w))[None])[0])
            for _, w in deep_scrambles(AcceptanceConfig(n_states=20), full)]
    assert dist[ends].mean() > 10.5 and dist[ends].max() >= 20


def _coarsest_legality_partition(graph) -> np.ndarray:
    """Class per shape in the coarsest partition where shapes in one class allow exactly the same words (the
    coarsest bisimulation of the shape graph, by Moore's refinement on exact signatures: a shape's class, and
    the class each move leads to, -1 where it is blocked)."""
    s, m = graph.n_shapes, graph.num_moves
    src = np.repeat(np.arange(s), np.diff(graph.edge_ptr))
    succ = np.full((s, m), -1, dtype=np.int64)
    succ[src, graph.edge_move] = graph.edge_target
    cls = np.zeros(s, dtype=np.int64)
    while True:
        sig = np.column_stack([cls, np.where(succ >= 0, cls[np.maximum(succ, 0)], -1)])
        new = np.unique(sig, axis=0, return_inverse=True)[1].ravel()
        if new.max() == cls.max():
            return cls
        cls = new


def test_plain_curvy_copter_has_no_coarser_exact_key() -> None:
    """A smaller exact table would need a key coarser than the shape that still decides every move. On the
    plain Curvy Copter there is none: for any two shapes some word is legal from one and blocked from the other.
    The 12 edges' placements are far from enough: of their 1,973 joint placements, all but 4 come with more
    than one set of legal moves."""
    from deeprubik.io.partial import ExportMissing
    from deeprubik.puzzles.curvy.puzzle import load_curvy

    try:
        loaded = load_curvy("curvy_copter")
    except ExportMissing as err:
        pytest.skip(str(err))
    g, h = loaded.graph, loaded.header
    assert _coarsest_legality_partition(g).max() + 1 == g.n_shapes == 253_745
    placement = np.array([q["placement"] for q in h["positions"]])[g.keys]           # (S, D) per sticker
    edge = np.isin(placement, [i for i, pl in enumerate(h["placements"]) if pl["kind"] == "edge"])
    edge_keys = np.sort(np.where(edge, placement, -1), axis=1)[:, -24::2]             # 2 stickers per edge
    key = np.unique(edge_keys, axis=0, return_inverse=True)[1].ravel()
    legal = np.zeros((g.n_shapes, g.num_moves), dtype=bool)
    legal[np.repeat(np.arange(g.n_shapes), np.diff(g.edge_ptr)), g.edge_move] = True
    sets = np.unique(np.column_stack([key, np.packbits(legal, axis=1)]), axis=0)[:, 0]
    assert key.max() + 1 == 1_973 and int((np.bincount(sets) > 1).sum()) == 1_969


def _beam_steps(graph, start: int, width: int, score: np.ndarray, max_steps: int = 300) -> int | None:
    """Steps a beam search over shapes takes from ``start`` to the home shape (0), or None: each step expands
    the whole beam, drops the shapes seen before, and keeps the ``width`` best by score (ties by shape id)."""
    seen = np.zeros(graph.n_shapes, dtype=bool)
    beam = np.array([start])
    seen[beam] = True
    for step in range(max_steps + 1):
        if (beam == 0).any():
            return step
        succ = np.concatenate([graph.edge_target[graph.edge_ptr[s]:graph.edge_ptr[s + 1]] for s in beam])
        succ = np.unique(succ)
        succ = succ[~seen[succ]]
        if len(succ) == 0:
            return None
        beam = succ[np.lexsort((succ, score[succ]))[:width]]
        seen[beam] = True
    return None


def test_a_beam_search_finds_the_curvy_copter_shape_walk() -> None:
    """The measurement behind docs/bandaged.md's route for a shape graph too big to table: a beam search over
    shapes, scored by the number of stickers away from the home positions (nothing puzzle-specific), from the
    plain Curvy Copter's deepest shapes back to the cube shape, against the exact distances."""
    from deeprubik.io.partial import ExportMissing
    from deeprubik.puzzles.curvy.puzzle import load_curvy

    try:
        g = load_curvy("curvy_copter").graph
    except ExportMissing as err:
        pytest.skip(str(err))
    dist = np.asarray(g.dist)
    off_home = (g.keys >= g.width).sum(axis=1)                 # the home shape is positions 0 .. D-1
    starts = np.random.default_rng(0).choice(np.flatnonzero(dist >= 20), size=60, replace=False)
    exact = dist[starts]
    wide = np.array([_beam_steps(g, int(s), 100, off_home) for s in starts])
    assert (wide >= exact).all() and wide.sum() <= 1.1 * exact.sum()           # all home, near the shortest
    narrow = [_beam_steps(g, int(s), 10, off_home) for s in starts]
    assert sum(r is None for r in narrow) >= 3                                 # too narrow a beam gets lost
