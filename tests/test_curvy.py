"""The Curvy Copter and Curvy Copter Plus, compiled from their 3D model (puzzles/curvy, deeprubik/io/partial.py).

Every test needs the shape-graph export (or its verified cache, data/partial/<name>/verified.npz) and is
skipped without it; the skip message names the exporter command.

Published counts are only test assertions, and a difference is a finding, not a test to loosen: such a
test asserts the published value exactly and is marked ``xfail(strict=True)`` with the measured value and
its explanation in the reason, so it fails loudly if the two ever agree. The measured counts themselves are
pinned by the versioned ``deeprubik/puzzles/curvy/<variant>.summary.json``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from math import factorial

import numpy as np
import pytest

from deeprubik.io.partial import ExportMissing, check_walks
from deeprubik.puzzles.curvy import analysis
from deeprubik.puzzles.curvy.puzzle import ROOT, VARIANTS, cache_dir, load_curvy, stopped_export, summary, summary_path

STICKERS = {"curvy_copter": 72, "curvy_copter_plus": 96}
PIECES = {"curvy_copter": 44, "curvy_copter_plus": 68}

# Published (Jaap Scherphuis' Helicopter Cube page, with Matt Galla's shape analysis)
PUBLISHED_SHAPES_FIXED_FRAME = 654_117
PUBLISHED_SHAPES_UP_TO_ROTATION = 28_055
PUBLISHED_HALF_TURN_GROUP = 1_516_628_686_248_345_600_000          # 8!·3^7·6!^4·2^6


def _load(name: str):
    try:
        return load_curvy(name)
    except ExportMissing as err:
        pytest.skip(str(err))


@pytest.fixture(scope="module", params=list(VARIANTS))
def curvy(request):
    return request.param, _load(request.param)


@pytest.fixture(scope="module")
def plain():
    return _load("curvy_copter")


@pytest.fixture(scope="module")
def plain_orbits(plain):
    perms, info = analysis.rotation_permutations(plain.header)
    return perms, info, analysis.shape_orbits(plain.puzzle, perms)


# -- every variant ------------------------------------------------------------------------------------------

def test_export_matches_its_versioned_summary(curvy) -> None:
    name, _ = curvy
    path = summary_path(name)
    assert path.is_file(), f"no {path.name}: run python -m puzzles.curvy.puzzle {name}"
    assert summary(name) == json.loads(path.read_text(encoding="utf-8")), \
        f"the export differs from {path.name}; if it was regenerated on purpose, run python -m puzzles.curvy.puzzle {name}"


def test_positions_pieces_and_goal(curvy) -> None:
    name, loaded = curvy
    p, h = loaded.puzzle, loaded.header
    d = STICKERS[name]
    assert h["counts"]["pieces"] == PIECES[name] and h["counts"]["stickers"] == d
    assert p.dim == h["counts"]["positions"] == sum(len(h["kinds"][[k["name"] for k in h["kinds"]].index(pl["kind"])]["stickers"])
                                                   for pl in h["placements"])
    # the home shape is positions 0 .. D-1, one colour per face, D/6 stickers of each
    assert np.array_equal(p.home_positions, np.arange(d))
    assert (p.goal[d:] == p.empty).all() and p.empty == 6
    assert np.bincount(p.goal[:d], minlength=6).tolist() == [d // 6] * 6
    # edges stay in their slots: every edge placement turns about one of the 12 axes
    assert h["counts"]["placements_by_kind"]["edge"] % 12 == 0
    # each fixed move is an edge axis and an exact rotation; its inverse is the reverse rotation
    den = h["denominator"]
    for mv in h["moves"]:
        r = np.asarray(mv["rotation"], dtype=np.int64)
        inv = np.asarray(h["moves"][mv["inverse"]]["rotation"], dtype=np.int64)
        assert np.array_equal(r @ inv, den * den * np.eye(3, dtype=np.int64)), mv["name"]
        assert h["moves"][mv["inverse"]]["axis"] == mv["axis"]


def test_shape_graph_and_reversibility_exhaustively(curvy) -> None:
    """Every edge reaches its target under the move's permutation, and every edge's inverse edge exists and
    leads back: the user's reversibility property, on every reachable shape."""
    name, loaded = curvy
    p, h = loaded.puzzle, loaded.header
    report = p.rule.check(p.images, p.inverse)
    c = h["counts"]
    assert report["shapes"] == c["shapes"] and report["edges"] == c["edges"] and report["max_depth"] == c["max_depth"]
    assert (report["legal_moves_min"], report["legal_moves_max"]) == (c["legal_moves_min"], c["legal_moves_max"])
    assert report["legal_moves_mean"] == round(c["legal_moves_mean"], 2)
    degree = np.diff(p.rule.edge_ptr)
    assert int((degree <= 1).sum()) == c["dead_end_shapes"]
    # findings of the exporter: none of these may be hidden
    f = h["findings"]
    assert f["blocked_reverse"]["count"] == 0, f["blocked_reverse"]["examples"]       # an exact reverse that is blocked
    assert f["arrival_mismatch"]["count"] == 0, f["arrival_mismatch"]["examples"]     # legality depends on colours
    assert {k: v["count"] for k, v in f["colour_blindness"].items()} == {"partition": 0, "candidates": 0, "probe": 0, "pair": 0}
    assert int(loaded.edge_kind.sum()) == c["undo_edges"]
    assert int((loaded.edge_kind == 1).sum()) + c["token_edges"] == c["edges"]


def test_engine_walks_replay_on_the_tables(curvy) -> None:
    _, loaded = curvy
    out = check_walks(loaded.puzzle, loaded.header)
    assert out["check_walks"] == len(loaded.header["checks"]) >= 1
    assert out["check_steps"] == sum(len(w["moves"]) for w in loaded.header["checks"]) > 0


def test_legal_walks_inverses_and_simplify(curvy) -> None:
    _, loaded = curvy
    p = loaded.puzzle
    rng = np.random.default_rng(3)
    for _ in range(20):
        w = p.legal_walk(rng, 300)
        end = p.apply_word(p.goal, w)
        back = [int(p.inverse[m]) for m in reversed(w)]
        assert np.array_equal(p.apply_word(end, back), p.goal)
        assert p.simplify(w + back) == []
        s = p.simplify(w)
        assert len(s) <= len(w) and np.array_equal(p.apply_word(p.goal, s), end)


def test_r15_replay_json_for_the_3d_engine(curvy) -> None:
    """Write a random legal walk and its exact inverse as fixed moves for tools/export/replay.gen.ts in
    Cube_Modeling (run it there with SOLUTIONS=<this file>; set CURVY_TS_REPLAY=1 to run it from here)."""
    name, loaded = curvy
    p, h, g = loaded.puzzle, loaded.header, loaded.graph
    rng = np.random.default_rng(15)
    walk = p.legal_walk(rng, 400)
    inverse = [int(p.inverse[m]) for m in reversed(walk)]

    def fixed(word: list[int]) -> list[dict]:
        out, shape = [], 0 if word is walk else int(g.shape_of(p.occupied(p.apply_word(p.goal, walk))[None])[0])
        for m in word:
            lo, hi = int(g.edge_ptr[shape]), int(g.edge_ptr[shape + 1])
            j = lo + int(np.searchsorted(g.edge_move[lo:hi], m))
            assert j < hi and int(g.edge_move[j]) == m
            mv = h["moves"][m]
            out.append({"edge": mv["edge"], "angle": mv["angle"], "cos": mv["cos"], "sin": mv["sin"], "name": mv["name"],
                        "token": mv["token"], "undo": bool(loaded.edge_kind[j])})
            shape = int(g.edge_target[j])
        return out

    entry = {"puzzle": VARIANTS[name], "scramble": fixed(walk), "solution": fixed(inverse)}
    assert np.array_equal(p.apply_word(p.apply_word(p.goal, walk), inverse), p.goal)
    path = cache_dir(name) / "replay.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([entry]), encoding="utf-8")
    if os.environ.get("CURVY_TS_REPLAY") == "1":
        npx = shutil.which("npx")
        model = ROOT.parent / "Cube_Modeling"
        if npx is None or not model.is_dir():
            pytest.skip("npx or the Cube_Modeling checkout is not available")
        res = subprocess.run([npx, "vitest", "run", "--config", "tools/export/vitest.config.ts", "replay"], cwd=model,
                             env={**os.environ, "SOLUTIONS": str(path)}, capture_output=True, text=True, timeout=1800)
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]


# -- the plain Curvy Copter against published counts ---------------------------------------------------------

def test_plain_graph_is_rotation_symmetric(plain_orbits) -> None:
    """Every rotated position and every rotated shape exists (review item R13 counts them otherwise)."""
    _, info, orbits = plain_orbits
    assert info["positions_without_rotated_image"] == {}
    assert orbits["missing_images"] == 0
    # measured: 10,997 shapes up to rotation; 1 + 13 + 6 + 816 + 10,161 orbits of sizes 1, 4, 6, 12, 24
    assert orbits["orbits"] == 10_997
    assert orbits["orbit_size_histogram"] == {1: 1, 4: 52, 6: 36, 12: 9_792, 24: 243_864}


@pytest.mark.xfail(strict=True, reason=(
    "finding: the engine reaches 253,745 shapes in a fixed frame (10,997 up to rotation, 5,547 with reflections), "
    "not Galla's 654,117 (28,055; 14,098). Galla counted the Helicopter Cube; Jaap carries the count over to the "
    "Curvy Copter on the claim that both block the same moves. The engine's overhang and collision rules are not "
    "the cause: blocking a turn whenever any piece crosses its cut gives the identical graph (Cube_Modeling "
    "tools/export/partial/diagnose.gen.ts), so the difference comes from the cone cuts themselves."))
def test_plain_shape_count_matches_the_published_count(plain, plain_orbits) -> None:
    assert plain.graph.n_shapes == PUBLISHED_SHAPES_FIXED_FRAME
    assert plain_orbits[2]["orbits"] == PUBLISHED_SHAPES_UP_TO_ROTATION


def test_plain_half_turn_group_structure(plain) -> None:
    """The half turns on the 72 home positions, kind by kind. Each half turn swaps two corners, makes one
    transposition in each of two face-centre orbits and flips its own edge, so the parities are tied to the
    edge flips: corner parity = number of flips, each centre orbit's parity = the flips along it. The four
    orbit parities then sum to zero by themselves."""
    from sympy.combinatorics import Permutation, PermutationGroup

    p, h = plain.puzzle, plain.header
    kind = np.array([q["kind"] for q in h["positions"]])[:72]
    moves = analysis.half_turn_moves(p)
    assert len(moves) == 12

    def group(points: list[int]) -> PermutationGroup:
        at = {q: i for i, q in enumerate(points)}
        return PermutationGroup([Permutation([at[int(p.images[m, q])] for q in points]) for m in moves])

    pts = {k: [int(i) for i in np.flatnonzero(kind == k)] for k in ("edge", "corner", "xpiece")}
    f6 = factorial(6)
    assert group(pts["corner"]).order() == factorial(8) * 3 ** 7
    assert group(pts["xpiece"]).order() == f6 ** 4 // 2
    assert group(pts["edge"]).order() == 2 ** 12
    cx = group(pts["corner"] + pts["xpiece"]).order()
    assert cx == factorial(8) * 3 ** 7 * f6 ** 4 // 2
    full = analysis.half_turn_group_order(p)
    assert full // cx == 2 ** 8                       # edge flips with corners and centres fixed
    assert full == factorial(8) * 3 ** 7 * f6 ** 4 * 2 ** 7 == 3_033_257_372_496_691_200_000


@pytest.mark.xfail(strict=True, reason=(
    "finding: the 12 half turns generate 3,033,257,372,496,691,200,000 = 8!·3^7·6!^4·2^7, twice the published "
    "8!·3^7·6!^4·2^6. The published count divides by 2 for an even face-centre permutation and by 2^4 for each "
    "centre orbit's parity matching its edge flips; since every half turn moves centres in exactly two orbits, the "
    "first follows from the second, so one factor of 2 is counted twice (test_plain_half_turn_group_structure)."))
def test_plain_half_turn_group_matches_the_published_order(plain) -> None:
    assert analysis.half_turn_group_order(plain.puzzle) == PUBLISHED_HALF_TURN_GROUP


# -- an export that stopped at its budget -------------------------------------------------------------------

@pytest.mark.parametrize("name", list(VARIANTS))
def test_a_stopped_export_keeps_its_growth_curve(name) -> None:
    stopped = stopped_export(name)
    if stopped is None:
        pytest.skip(f"{name}: no stopped export on this machine")
    rows = stopped["depths"]
    assert rows[0]["shapes"] == 1 and stopped["counts"]["shapes_so_far"] >= sum(r["shapes"] for r in rows)
    assert stopped["findings"]["blocked_reverse"]["count"] == 0
    assert summary(name) == json.loads(summary_path(name).read_text(encoding="utf-8"))
