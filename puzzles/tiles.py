"""Sliding-tile puzzles (8-puzzle, 15-puzzle, ...) for the token network (docs/universal_network.md, multi-puzzle test).

The token network only values states, so a tile puzzle enters it as an ordinary permutation puzzle plus a legality
rule (core/legality.py):

* **Swap model.** One move per pair of neighbouring cells: the two cells swap contents. The gap is a piece like any
  tile, so the moves generate every arrangement and core/structure.py finds one orbit of n x n single-cell pieces.
  The two directions of a slide (the tile of cell i into cell j, or of j into i) are one swap; which one it is
  depends on where the gap is. Each swap is its own inverse (generator order 2).
* **Legality.** A swap is legal only when one of its cells holds the gap (``core.legality.GapLegality``): the
  8-puzzle's ``BlockerRule`` (puzzles/toy/sliding.py), for both directions at once.
* **Geometry.** Cell centres on the board's plane, centred on the board, normal +z. Slides have no rotation axis,
  so the generator tokens' axis features are off for them (``generator_features``: per-generator flag).
* **Distances.** The position graph of the swaps is the grid, so a tile's home distance (core/pieces.py) is its
  Manhattan distance to its home cell.
* **Ladder.** One learned rung of the primitive swaps, no macros: macros harvested from the always-legal swap group
  would contain illegal slides. A one-rung ladder of primitives is what the designer gives any puzzle with a
  legality rule; nothing about the puzzle is written by hand.

Solutions are replayed with the slide rule: every swap must move the gap.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core.gather_engine import GatherPuzzle
from puzzles.toy.sliding import build_sliding

STATE_COUNTS = {3: 181_440, 4: 10_461_394_944_000}


def swap_puzzle(n: int) -> tuple[GatherPuzzle, int]:
    """The n x n board as swaps of neighbouring cells, and the colour of the gap. Goal: tiles 0 .. n*n-2 row by
    row, the gap in the last cell (puzzles/toy/sliding.py's convention)."""
    base = build_sliding(n).tables
    seen: dict[bytes, int] = {}
    rows, names = [], []
    for i, r in enumerate(base.idx):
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
    like core.acceptance's deep scrambles."""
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


def ladder_spec(n_moves: int):
    """The one-rung ladder of a puzzle with a legality rule: every slot, the primitive moves only."""
    from core.ladder import RungSpec

    return [RungSpec("tiles", [(0, "full")], mode="learned", max_actions=n_moves)]


def build_whole(n: int, cache_dir: str | Path | None = None):
    """(puzzle, gap, model, ladder, WholePuzzle with its GapLegality) for the n x n board."""
    from core.ladder import Ladder
    from core.legality import GapLegality
    from core.perm_model import build_point_model
    from core.structure import analyse
    from core.whole import WholePuzzle

    puzzle, gap = swap_puzzle(n)
    model = build_point_model(puzzle)
    structure = analyse(model)
    if len(structure.orbits) != 1:
        raise ValueError(f"the {n}x{n} swap model should have one orbit, found {len(structure.orbits)}")
    ladder = Ladder(model, structure, ladder_spec(puzzle.num_moves), mitm_radius=2, log=lambda _m: None)
    ladder.build(cache_dir=Path(cache_dir) if cache_dir is not None else None)
    wp = WholePuzzle(ladder, mask="rung")
    if len(wp.actions) != puzzle.num_moves:
        raise ValueError("the tile ladder should have the primitive swaps only")
    gap_point = gap_point_of(model, puzzle, gap)
    wp.legality = GapLegality.from_whole(wp, gap_point)
    return puzzle, gap, model, ladder, wp


def gap_point_of(model, puzzle: GatherPuzzle, gap: int) -> int:
    """The labelled point that is the gap at the goal."""
    pts = np.flatnonzero(np.asarray(puzzle.goal)[np.asarray(model.coord)] == gap)
    if len(pts) != 1:
        raise ValueError("expected exactly one gap point")
    return int(pts[0])


class TableTeacher:
    """Exact cost-to-go of every legal state, by breadth-first search from the goal in the whole puzzle's slots
    (small boards only: the 8-puzzle's 181,440 states). ``value(states)`` reads it; a state that is not in the
    table (none should be) gets the largest distance."""

    def __init__(self, wp, device, max_states: int = 2_000_000) -> None:
        import torch

        from core.quotient import TorchQuotient
        from core.whole import TorchWhole

        tw = TorchWhole(wp, device)
        self.tw, self.tq = tw, TorchQuotient(wp.quotient, str(device))
        frontier = tw.tq.goal_batch(1)
        keys = [self.tq.pack(frontier)]
        dists = [torch.zeros(1, device=tw.device)]
        seen = keys[0].clone()
        d = 0
        while frontier.shape[0]:
            d += 1
            kids = tw.step_all_phase(frontier, 0)                               # (n, A, S)
            ok = tw.legal_all_phase(frontier, 0)
            kids = kids.reshape(-1, kids.shape[-1])
            if ok is not None:
                kids = kids[ok.reshape(-1)]
            kk = self.tq.pack(kids)
            kk, first = _unique_first(kk)
            kids = kids[first]
            pos = torch.searchsorted(seen, kk).clamp_(max=seen.shape[0] - 1)
            new = seen[pos] != kk
            frontier, kk = kids[new], kk[new]
            if kk.numel():
                keys.append(kk)
                dists.append(torch.full((kk.shape[0],), float(d), device=tw.device))
                seen = torch.sort(torch.cat([seen, kk])).values
            if seen.shape[0] > max_states:
                raise ValueError("too many states for an exact table")
        k = torch.cat(keys)
        v = torch.cat(dists)
        order = torch.argsort(k)
        self.keys, self.dist = k[order], v[order]
        self.n_states = int(self.keys.shape[0])
        self._misses = torch.zeros((), dtype=torch.int64, device=self.keys.device)

    @property
    def misses(self) -> int:
        """Lookups that found no state, counted on the GPU and read only here (valuing never waits for the GPU)."""
        return int(self._misses)

    @misses.setter
    def misses(self, n: int) -> None:
        import torch

        self._misses = torch.full((), int(n), dtype=torch.int64, device=self.keys.device)

    def value(self, states):
        import torch

        key = self.tq.pack(states[:, :self.tw.n_slots].contiguous())
        pos = torch.searchsorted(self.keys, key).clamp_(max=self.keys.shape[0] - 1)
        found = self.keys[pos] == key
        self._misses += (~found).sum()
        return torch.where(found, self.dist[pos], self.dist.max())


def teacher_fingerprint(teacher) -> str:
    """Identifies a tile teacher in its test report (core/teacher_check.py): the exact table by its size, a network by
    its size and training updates."""
    if isinstance(teacher, TableTeacher):
        return f"tiles-table/{teacher.n_states}"
    cfg = teacher.cfg
    return f"tiles-network/{cfg.res_dim}x{cfg.num_blocks}/{teacher.update}"


def _unique_first(keys):
    """Sorted unique keys and the index of each one's first occurrence."""
    import torch

    order = torch.argsort(keys, stable=True)
    ks = keys[order]
    first = torch.ones(ks.shape[0], dtype=torch.bool, device=keys.device)
    first[1:] = ks[1:] != ks[:-1]
    return ks[first], order[first]
