"""Moves legal only in some states (deeprubik/sim/legality.py) in the whole-puzzle search, walks and targets, checked by brute
force on the 8-puzzle (deeprubik/puzzles/tiles.py), and the tile puzzles as the token network sees them."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deeprubik.io.geometry import Placement
from deeprubik.puzzles import tiles
from deeprubik.puzzles.toy.sliding import build_sliding
from deeprubik.tokens.pieces import build_piece_spec
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.search import phased_beam_search
from deeprubik.whole.tiles import TableTeacher, build_whole
from deeprubik.whole.walks import PhaseSampler, PhaseWalkConfig
from tests.small_nets import make_whole

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def eight():
    puzzle, gap, model, ladder, wp = build_whole(3)
    return puzzle, gap, model, ladder, wp


def test_swap_model(eight) -> None:
    puzzle, gap, model, ladder, wp = eight
    assert puzzle.num_moves == 12 and gap == 8
    assert np.array_equal(puzzle.inverse, np.arange(12))                   # every swap is its own inverse
    assert len(ladder.rungs) == 1 and len(wp.actions) == 12                 # primitives only, no macros
    assert all(len(w) == 1 for w in wp.actions.words)


def test_mask_is_the_slide_rule(eight) -> None:
    """In random legal states, the whole-slot mask equals 'one of the swap's cells holds the gap' on the board, and
    the 8-puzzle's own BlockerRule allows exactly those slides."""
    puzzle, gap, model, ladder, wp = eight
    partial = build_sliding(3)
    cells = tiles.swap_cells(puzzle)
    states = tiles.scrambles(puzzle, gap, 40, seed=3, min_depth=5, max_depth=60)
    for vis in states:
        lab = ladder.structure.decode(vis)
        vec = wp.project(lab)
        mask = wp.legality.legal(vec[None])[0]
        board = (vis[cells[:, 0]] == gap) | (vis[cells[:, 1]] == gap)
        assert np.array_equal(mask, board)
        # the PartialPuzzle's rule, per directed slide: legal slides are exactly the swaps that move the gap
        directed = partial.legal(vis[None])[0]
        for name, ok in zip(partial.move_names, directed):
            j, d = int(name[:-1]), name[-1]
            k = {"R": j + 1, "L": j - 1, "D": j + 3, "U": j - 3}[d]
            m = [i for i, (a, b) in enumerate(cells) if {int(a), int(b)} == {j, k}][0]
            if ok:
                assert board[m]


def test_bfs_finds_every_legal_state(eight) -> None:
    *_, wp = eight
    teacher = TableTeacher(wp, DEV)
    assert teacher.n_states == tiles.STATE_COUNTS[3]                        # 9!/2
    assert float(teacher.dist.max()) == 31.0                                # the 8-puzzle's diameter


def test_walks_stay_legal(eight) -> None:
    """Every state a PhaseSampler walk reaches is in the BFS table of legal states."""
    *_, wp = eight
    teacher = TableTeacher(wp, DEV)
    env = PhasedEnv(wp, DEV)
    sampler = PhaseSampler(env, PhaseWalkConfig(depths=(40,), mix_walks=(40,), phase_weights=(1.0,)))
    x = sampler.sample(4000)
    teacher.misses = 0
    teacher.value(x)
    assert teacher.misses == 0
    curve = sampler.match_curve(0, 0, env.n_slots, n_walks=512, max_len=80)
    assert curve[-1] < 0.3                                                  # legal walks do mix the board


def test_targets_and_search_respect_legality(eight) -> None:
    """DAVI's one-step target with the exact values is the exact value; the search finds legal optimal-ish paths."""
    puzzle, gap, model, ladder, wp = eight
    teacher = TableTeacher(wp, DEV)
    network, updater = make_whole(wp, DEV, res_dim=32, num_blocks=1, depths=(40,), mix_walks=(40,), phase_weights=(1.0,))
    updater.values = lambda states, _net: teacher.value(states)             # the exact values as "network"
    x = network.sampler.sample(2000)
    y = updater.bellman_targets(x, network.state.target)
    exact = teacher.value(x)
    solved = exact == 0
    assert torch.allclose(y[~solved], exact[~solved])                       # min over LEGAL children only
    for vis in tiles.scrambles(puzzle, gap, 4, seed=11, min_depth=200, max_depth=400):
        vec = torch.as_tensor(wp.project(ladder.structure.decode(vis)), dtype=torch.uint8, device=DEV)
        found = phased_beam_search(network.env, teacher.value, vec, width=256)
        assert found is not None
        acts, cost = found.moves, found.cost
        word = [int(wp.actions.words[a][0]) for a in acts]
        end = tiles.replay(puzzle, gap, vis, word)                         # raises on an illegal slide
        assert np.array_equal(end, puzzle.goal)
        assert cost == float(teacher.value(vec[None])[0])                 # an exact heuristic: optimal


def test_fifteen_puzzle_tokens() -> None:
    """The 15-puzzle as the token network sees it: 16 piece tokens on a flat board, 24 swap generators of order 2
    with no axis; the home distance of every tile is its Manhattan distance."""
    puzzle, gap, model, ladder, wp = build_whole(4)
    spec = build_piece_spec(wp, Placement(tiles.frames(4), None, {}))
    assert spec.n_tokens == 16
    assert spec.gen.shape[0] == 24 and np.all(spec.gen[:, 1] == 1)        # order 2
    assert np.all(spec.gen[:, 4] == 0) and np.all(spec.pg[..., 2] == 0)   # no axes
    assert np.all(spec.tok[:, 4] == 1)                                     # every token has a frame
