"""Sliding-tile puzzles (8-puzzle, 15-puzzle, ...) for the token network (docs/universal_network.md, multi-puzzle test).

The token network only values states, so a tile puzzle enters it as an ordinary permutation puzzle plus a legality
rule (deeprubik/sim/legality.py):

* **Swap model.** One move per pair of neighbouring cells: the two cells swap contents. The gap is a piece like any
  tile, so the moves generate every arrangement and deeprubik/algebra/structure.py finds one orbit of n x n single-cell pieces.
  The two directions of a slide (the tile of cell i into cell j, or of j into i) are one swap; which one it is
  depends on where the gap is. Each swap is its own inverse (generator order 2).
* **Legality.** A swap is legal only when one of its cells holds the gap (``deeprubik.sim.legality.GapLegality``): the
  8-puzzle's ``BlockerRule`` (deeprubik/puzzles/toy/sliding.py), for both directions at once.
* **Geometry.** Cell centres on the board's plane, centred on the board, normal +z. Slides have no rotation axis,
  so the generator tokens' axis features are off for them (``generator_features``: per-generator flag).
* **Distances.** The position graph of the swaps is the grid, so a tile's home distance (deeprubik/tokens/pieces.py) is its
  Manhattan distance to its home cell.
* **Ladder.** One learned rung of the primitive swaps, no macros: macros harvested from the always-legal swap group
  would contain illegal slides. A one-rung ladder of primitives is what the designer gives any puzzle with a
  legality rule; nothing about the puzzle is written by hand.

Solutions are replayed with the slide rule: every swap must move the gap.
"""
from __future__ import annotations

import numpy as np

from deeprubik.puzzles.toy.sliding import build_sliding
from deeprubik.sim.gather import GatherPuzzle

STATE_COUNTS = {3: 181_440, 4: 10_461_394_944_000}


def swap_puzzle(n: int) -> tuple[GatherPuzzle, int]:
    """The n x n board as swaps of neighbouring cells, and the colour of the gap. Goal: tiles 0 .. n*n-2 row by
    row, the gap in the last cell (deeprubik/puzzles/toy/sliding.py's convention)."""
    base = build_sliding(n).tables
    seen: dict[bytes, int] = {}
    rows, names = [], []
    for r in base.idx:
        key = r.tobytes()
        if key in seen:
            continue
        a, b = np.flatnonzero(r != np.arange(len(r)))
        seen[key] = len(rows)
        rows.append(r)
        names.append(f"s{int(a)}_{int(b)}")
    idx = np.array(rows, dtype=np.intp)
    m = len(rows)
    puzzle = GatherPuzzle(name=f"tiles_{n * n - 1}", move_names=tuple(names), idx=idx,
                          add=np.zeros(idx.shape, dtype=np.int16), modulus=base.modulus.copy(), goal=base.goal.copy(),
                          inverse=np.arange(m, dtype=np.intp))
    return puzzle, n * n - 1


def frames(n: int) -> np.ndarray:
    """(n*n, 6): each cell's centre (x right, y up, on the plane z = 0, centred on the board) and normal +z."""
    out = np.zeros((n * n, 6))
    for c in range(n * n):
        r, k = divmod(c, n)
        out[c] = [k - (n - 1) / 2, (n - 1) / 2 - r, 0.0, 0.0, 0.0, 1.0]
    return out


def swap_cells(puzzle: GatherPuzzle) -> np.ndarray:
    """(M, 2) the two cells of every swap."""
    return np.array([np.flatnonzero(r != np.arange(len(r)))[:2] for r in puzzle.idx])


def legal_moves(state: np.ndarray, cells: np.ndarray, gap: int) -> np.ndarray:
    """Indices of the swaps legal in a visible state (one of the two cells holds the gap)."""
    s = np.asarray(state)
    return np.flatnonzero((s[cells[:, 0]] == gap) | (s[cells[:, 1]] == gap))


def scrambles(puzzle: GatherPuzzle, gap: int, n_states: int, seed: int, min_depth: int = 2000,
              max_depth: int = 5000) -> list[np.ndarray]:
    """Visible states after a random legal walk of min_depth .. max_depth slides (never undoing the last one),
    like deeprubik.ladder.acceptance's deep scrambles."""
    rng = np.random.default_rng(seed)
    cells = swap_cells(puzzle)
    out = []
    for _ in range(n_states):
        s = puzzle.goal.copy()
        last = -1
        for _t in range(int(rng.integers(min_depth, max_depth + 1))):
            ok = legal_moves(s, cells, gap)
            ok = ok[ok != last] if len(ok) > 1 else ok
            m = int(rng.choice(ok))
            s = s[puzzle.idx[m]]
            last = m
        out.append(s)
    return out


def replay(puzzle: GatherPuzzle, gap: int, state: np.ndarray, word) -> np.ndarray:
    """Apply a word of swaps to a visible state, checking that every one is a legal slide. Raises if not."""
    cells = swap_cells(puzzle)
    s = np.asarray(state).copy()
    for t, m in enumerate(word):
        m = int(m)
        if s[cells[m, 0]] != gap and s[cells[m, 1]] != gap:
            raise AssertionError(f"move {t + 1} ({puzzle.move_names[m]}) does not move the gap: not a legal slide")
        s = s[puzzle.idx[m]]
    return s
