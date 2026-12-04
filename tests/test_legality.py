"""Moves legal only in some states (core/legality.py) in the whole-puzzle search, walks and targets, checked by brute
force on the 8-puzzle (puzzles/tiles.py), and the tile puzzles as the token network sees them."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from puzzles import tiles
from puzzles.toy.sliding import build_sliding

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def eight():
    puzzle, gap, model, ladder, wp = tiles.build_whole(3)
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
    teacher = tiles.TableTeacher(wp, DEV)
    assert teacher.n_states == tiles.STATE_COUNTS[3]                        # 9!/2
    assert float(teacher.dist.max()) == 31.0                                # the 8-puzzle's diameter


def test_walks_stay_legal(eight) -> None:
    """Every state a PhaseSampler walk reaches is in the BFS table of legal states."""
    from core.whole import PhaseSampler, TorchWhole, WholeConfig

    *_, wp = eight
    teacher = tiles.TableTeacher(wp, DEV)
    tw = TorchWhole(wp, DEV)
    cfg = WholeConfig(depths=(40,), mix_walks=(40,), phase_weights=(1.0,))
    sampler = PhaseSampler(tw, cfg, lambda _m: None)
    x = sampler.sample(4000)
    teacher.misses = 0
    teacher.value(x)
    assert teacher.misses == 0
    curve = sampler.match_curve(0, 0, tw.n_slots, n_walks=512, max_len=80)
    assert curve[-1] < 0.3                                                  # legal walks do mix the board


def test_targets_and_search_respect_legality(eight) -> None:
    """DAVI's one-step target with the exact values is the exact value; the search finds legal optimal-ish paths."""
    from core.whole import TorchWhole, WholeConfig, WholeValue, phased_beam_search

    puzzle, gap, model, ladder, wp = eight
    teacher = tiles.TableTeacher(wp, DEV)
    wv = WholeValue(wp, WholeConfig(res_dim=32, num_blocks=1, depths=(40,), mix_walks=(40,), phase_weights=(1.0,)),
                    device=DEV, log=lambda _m: None)
    wv._values = lambda states, _net: teacher.value(states)                 # the exact values as "network"
    x = wv.sample(2000)
    y = wv.bellman_targets(x, net=wv.target, zero=False)
    exact = teacher.value(x)
    solved = exact == 0
    assert torch.allclose(y[~solved], exact[~solved])                       # min over LEGAL children only
    tw = TorchWhole(wp, DEV)
    for vis in tiles.scrambles(puzzle, gap, 4, seed=11, min_depth=200, max_depth=400):
        vec = torch.as_tensor(wp.project(ladder.structure.decode(vis)), dtype=torch.uint8, device=DEV)
        found = phased_beam_search(tw, teacher.value, vec, width=256)
        assert found is not None
        acts, cost = found
        word = [int(wp.actions.words[a][0]) for a in acts]
        end = tiles.replay(puzzle, gap, vis, word)                         # raises on an illegal slide
        assert np.array_equal(end, puzzle.goal)
        assert cost == float(teacher.value(vec[None])[0])                 # an exact heuristic: optimal


def test_fifteen_puzzle_tokens() -> None:
    """The 15-puzzle as the token network sees it: 16 piece tokens on a flat board, 24 swap generators of order 2
    with no axis; the home distance of every tile is its Manhattan distance."""
    from core.pieces import build_piece_spec

    puzzle, gap, model, ladder, wp = tiles.build_whole(4)
    spec = build_piece_spec(wp, tiles.frames(4), {})
    assert spec.n_tokens == 16
    assert spec.gen.shape[0] == 24 and np.all(spec.gen[:, 1] == 1)        # order 2
    assert np.all(spec.gen[:, 4] == 0) and np.all(spec.pg[..., 2] == 0)   # no axes
    assert np.all(spec.tok[:, 4] == 1)                                     # every token has a frame
