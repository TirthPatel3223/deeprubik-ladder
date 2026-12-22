"""The 8-puzzle (3x3 sliding tiles): the smallest test puzzle whose moves can be blocked.

Nine cells hold eight tiles and one gap. A move slides the tile of one cell into a neighbouring cell, and
is legal only when that cell is empty (``deeprubik/sim/partial.py``, a ``BlockerRule`` of one position). Sliding the
tile back is always legal, so the state graph is undirected. The shape is where the gap is: 9 shapes.

It is small enough to check everything by brute force: 181,440 reachable states (9!/2), and the states
with the gap at home (bottom right) form a group of order 8!/2 = 20,160, the even permutations of the
tiles. No single move keeps the gap at home, so every move of the home-shape puzzle is a loop: a trip of
the gap that ends where it started.
"""
from __future__ import annotations

import numpy as np

from deeprubik.sim.gather import GatherPuzzle
from deeprubik.sim.partial import BlockerRule, PartialPuzzle

STATE_COUNT = 181_440
SHAPES = 9
HOME_GROUP_ORDER = 20_160

# direction a tile moves -> (row step, column step)
_DIRECTIONS = {"R": (0, 1), "L": (0, -1), "D": (1, 0), "U": (-1, 0)}
_OPPOSITE = {"R": "L", "L": "R", "D": "U", "U": "D"}


def build_sliding(n: int = 3) -> PartialPuzzle:
    """The n x n sliding puzzle. Cells are numbered row by row; the gap is home in the last cell.
    Move ``4R`` slides the tile of cell 4 one cell to the right (legal only if that cell is empty)."""
    cells = n * n
    empty = cells - 1                                  # colour of the gap; tiles are 0 .. cells-2
    goal = np.full(cells, empty, dtype=np.uint8)
    goal[:cells - 1] = np.arange(cells - 1)
    names: list[str] = []
    idx_rows: list[np.ndarray] = []
    blockers: list[np.ndarray] = []
    for j in range(cells):
        r, c = divmod(j, n)
        for d, (dr, dc) in _DIRECTIONS.items():
            rr, cc = r + dr, c + dc
            if not (0 <= rr < n and 0 <= cc < n):
                continue
            k = rr * n + cc
            row = np.arange(cells)
            row[j], row[k] = k, j                      # the two cells swap contents
            names.append(f"{j}{d}")
            idx_rows.append(row)
            blockers.append(np.array([k]))             # the tile can only slide into an empty cell
    index = {name: i for i, name in enumerate(names)}
    inverse = []
    for name in names:
        j, d = int(name[:-1]), name[-1]
        dr, dc = _DIRECTIONS[d]
        k = j + dr * n + dc
        inverse.append(index[f"{k}{_OPPOSITE[d]}"])
    idx = np.array(idx_rows, dtype=np.intp)
    tables = GatherPuzzle(name=f"sliding_{cells - 1}", move_names=tuple(names), idx=idx,
                          add=np.zeros(idx.shape, dtype=np.int16), modulus=np.full(cells, 256, dtype=np.int16),
                          goal=goal, inverse=np.array(inverse, dtype=np.intp))
    return PartialPuzzle(tables=tables, empty=empty, rule=BlockerRule(tuple(blockers), cells), tokens=tuple(names))
