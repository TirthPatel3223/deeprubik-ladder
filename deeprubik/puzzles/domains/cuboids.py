"""The 68 cuboids of the 3D models. Four rules cover them all.

* ``Domino`` (2x2x3, 3x3x2, 4x4x5, the floppies ...): the shape never changes. A square face turns 90 degrees, any other
  face only 180, and every such turn is always possible.
* ``Extended`` (cubic 3x3x5/7/9, Roadblocks, Camouflages, 3x5x7): a layer turns if no piece crosses its cut.
* ``Tower`` (3x3x5 to 3x3x17, 4x4x6, CrazyBad 4x4x5, the center-shifted cubes ...): an N x N x N core with caps.
    - A cut through the core always turns, taking along whatever caps sit on that layer.
    - A cap layer turns only if the layer is complete (all N x N cells of it are filled) and nothing on or above it
      sticks out sideways. On the CrazyBad 4x4x5: the top layer turns alone only while all 16 caps are on top;
      otherwise the top two layers turn together.
* ``Brick`` (2x3x4, 3x4x5, 5x5x3, Super Floppy ...): a layer turns if
    - the cells around its axle are filled, so there is something to turn it by;
    - all its pieces hang together with those cells;
    - after the turn the whole puzzle still hangs together.
"""
from __future__ import annotations

import numpy as np

from deeprubik.puzzles.domains.base import MOVE, STRADDLE, Domain, pack_bits


class Domino(Domain):
    pass


class Extended(Domain):
    pass


def _box(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.round(pts.min(axis=0)).astype(int), np.round(pts.max(axis=0)).astype(int)


class Tower(Domain):
    def _facts(self) -> np.ndarray:
        """Per pose: for every cap layer, does the piece stick out sideways, and which of the N x N cells does it fill."""
        half = int(self.params["core_half"])
        cells = np.arange(-(half - 1), half, 2)
        self._caps = [k for k, s in enumerate(self.slabs) if abs(s["cuts"][0]) >= half]
        out = np.zeros((self.n_poses, len(self._caps) * (1 + len(cells) ** 2)), dtype=bool)
        slots = [_box(p) for p in self._slot_points]
        n = len(self._caps)
        for j, k in enumerate(self._caps):
            s = self.slabs[k]
            ax = int(np.argmax(np.abs(s["axis"])))
            u, v = (ax + 1) % 3, (ax + 2) % 3
            layer = s["cuts"][0] + s["side"]
            for x in np.flatnonzero(self.side[:, k] == MOVE):
                lo, hi = slots[self.slot[x]]
                out[x, j] = lo[u] < -half or hi[u] > half or lo[v] < -half or hi[v] > half
                if lo[ax] < layer < hi[ax]:
                    fills = np.outer((lo[u] < cells) & (cells < hi[u]), (lo[v] < cells) & (cells < hi[v]))
                    out[x, n + j * fills.size: n + (j + 1) * fills.size] = fills.ravel()
        self._cells = len(cells) ** 2
        return out

    def _rule(self, states, seen, ok):
        n = len(self._caps)
        if n:
            sticks_out = self.read(seen, self._extra_at, n)
            filled = self.read(seen, self._extra_at + n, n * self._cells).reshape(len(states), n, self._cells)
            ok[:, self._caps] &= filled.all(axis=2) & ~sticks_out
        return ok


class Brick(Domain):
    """Here states are packed the other way round: one bit per *state* and one line of words per space, so that each
    operation of the flood fills below treats 64 states at once."""

    #: a verdict depends on the shape only, and play keeps returning to the same shapes: remember this many
    cache_size = 1 << 20

    def _freeze(self) -> None:
        super()._freeze()
        n = self.n_slots
        boxes = [_box(p) for p in self._slot_points]
        lo, hi = np.stack([b[0] for b in boxes]), np.stack([b[1] for b in boxes])
        overlap = np.minimum(hi[:, None], hi[None]) - np.maximum(lo[:, None], lo[None])
        touch = ((overlap == 0).sum(axis=2) == 1) & ((overlap > 0).sum(axis=2) == 2)       # they share a face
        self._next_to = np.full((n, 6), n)                                                 # line n is always empty
        for x, row in enumerate(touch):
            near = np.flatnonzero(row)
            self._next_to[x, :len(near)] = near
        self._in_layer = np.zeros((self._n_slabs, n, 1), dtype=np.uint64)                  # all ones: turns with the layer
        self._comes_from = np.full((self.num_moves, n), n)                                 # what fills a space after a move
        for x in range(self.n_poses):
            here = self.slot[x]
            self._in_layer[self.side[x] == MOVE, here] = ~np.uint64(0)
            for a in np.flatnonzero(self.side[x][self.action_slab] != STRADDLE):
                self._comes_from[a, self.slot[self.dest[x, a]]] = here
        self._axle = np.zeros((self._n_slabs, 4), dtype=np.int64)
        mid = lo + hi
        for k, s in enumerate(self.slabs):
            ax = int(np.argmax(np.abs(s["axis"])))
            u, v = (ax + 1) % 3, (ax + 2) % 3
            spots = [(a, b) for a in ((0,) if self.params["layers"][u] % 2 else (-1, 1))
                     for b in ((0,) if self.params["layers"][v] % 2 else (-1, 1))]
            for q in range(4):                                 # one, two or four cells sit around the axle
                a, b = spots[q % len(spots)]
                at = (mid[:, ax] == 2 * (s["cuts"][0] + s["side"])) & (mid[:, u] == 2 * a) & (mid[:, v] == 2 * b)
                self._axle[k, q] = np.flatnonzero(at)[0] if at.any() else n
        self._memo_key = np.zeros(self.cache_size, dtype=np.uint64)
        self._memo = np.zeros(self.cache_size, dtype=np.uint64)

    def _hangs_together(self, filled: np.ndarray, start: np.ndarray) -> np.ndarray:
        """``filled`` (G, spaces + 1, words) and, per G, the spaces to start from (G, 4): in which states can every
        filled space be reached from them through shared faces? (G, words)"""
        g = np.arange(len(filled))[:, None]
        reached = np.zeros_like(filled)
        reached[g, start] = filled[g, start]
        while True:
            before = reached.copy()
            for _ in range(3):
                near = reached[:, self._next_to[:, 0]]
                for q in range(1, 6):
                    near |= reached[:, self._next_to[:, q]]
                reached[:, :-1] |= near & filled[:, :-1]
            if np.array_equal(before, reached):
                return ~np.bitwise_or.reduce(reached ^ filled, axis=1)

    def legal(self, states):
        """The verdict can differ between a 90 and a 180 degree turn, so it is per move, not per layer."""
        states = self._batch(states)
        key = self.shape_hash(states) | np.uint64(1)
        at = (key >> np.uint64(40)).astype(np.int64) % self.cache_size
        words = self._memo[at]
        miss = np.flatnonzero(self._memo_key[at] != key)
        if len(miss):
            _, first, back = np.unique(key[miss], return_index=True, return_inverse=True)
            rows = miss[first]
            fresh = pack_bits(np.concatenate([self._check(states[rows[i:i + 4096]]) for i in range(0, len(rows), 4096)]))[:, 0]
            words[miss] = fresh[back]
            self._memo_key[at[rows]], self._memo[at[rows]] = key[rows], fresh
        return self.read(words[:, None], 0, self.num_moves)

    def _check(self, states: np.ndarray) -> np.ndarray:
        rows = len(states)
        spaces = np.zeros((rows, self.n_slots), dtype=bool)
        np.put_along_axis(spaces, self.slot[states], True, axis=1)
        filled = _rows_to_bits(spaces)                                                     # (spaces + 1, words)
        layer = np.zeros((self._n_slabs, *filled.shape), dtype=np.uint64)
        layer[:, :-1] = filled[None, :-1] & self._in_layer
        axle_filled = np.bitwise_and.reduce(filled[self._axle], axis=1)
        layer_ok = axle_filled & self._hangs_together(layer, self._axle)                   # (slabs, words)
        after = np.zeros((self.num_moves, *filled.shape), dtype=np.uint64)
        after[:, :-1] = filled[self._comes_from]
        ok = layer_ok[self.action_slab] & self._hangs_together(after, self._axle[self.action_slab])
        ok = np.unpackbits(ok.view(np.uint8), axis=1, count=rows).astype(bool).T
        return ok & self._legal_slabs(states)[:, self.action_slab]


def _rows_to_bits(rows: np.ndarray) -> np.ndarray:
    """(R, S) booleans -> (S + 1, R / 64) words, one bit per row; the last line is empty (a missing neighbour)."""
    r, n = rows.shape
    out = np.zeros((n + 1, -(-r // 64) * 8), dtype=np.uint8)
    packed = np.packbits(rows.T, axis=1)
    out[:-1, :packed.shape[1]] = packed
    return out.view(np.uint64)
