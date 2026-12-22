"""The MFJS MeiLong Skewb Mixups I, II and III.

A corner half of the cube turns 120 degrees as on a Skewb, or 60 degrees, which leaves it *skewed*. While it is skewed,
circles on the faces line up across the cut and can turn.

* A corner turns if no piece crosses its cut (the basic check of ``base.py``). A 60-degree turn also needs that no
  *other* corner is skewed: finish the first one before you start the next.
* A circle turns only while a corner whose cut it lies on is skewed.

A corner is skewed when every corner piece on its side is turned 60 degrees and none on the opposite side is.
"""
from __future__ import annotations

import numpy as np

from deeprubik.puzzles.domains.base import MOVE, STAY, Domain


class SkewbMixup(Domain):
    max_poses_per_piece = 5000                                 # the list ends by itself: see _context

    def _sides(self, piece, rot, pts):
        out = super()._sides(piece, rot, pts)
        circle = self.pieces[piece].get("circle")
        for k, s in enumerate(self.slabs):
            if s["kind"] == "circle":                          # only the sectors in that circle turn
                here = circle is not None and np.abs(rot @ np.asarray(circle) - s["at"]).max() < 1e-3
                out[k] = MOVE if here else STAY
        return out

    def _context(self, context, action):
        """The skewed corner (-1: none): circles and further turns depend on it, so poses are listed together with it."""
        if action is None:
            return -1
        a = self.actions[action]
        if a["kind"] == "circle":
            return context if context in a["corners"] else None
        if abs(a["deg"]) % 120 == 0:                           # a third of a turn leaves the skew as it is
            return context if context in (-1, a["corner"], 7 - a["corner"]) else None
        return a["corner"] if context == -1 else -1 if context == a["corner"] else None

    def _facts(self):
        """Per pose: is it a skewed corner or centre piece; and for each of the 8 corners, is it a corner piece on that
        side not skewed, or one on the opposite side skewed (either one means that corner is not the skewed one)."""
        self._cuts = [s for s in self.slabs if s["kind"] == "corner"]
        self._cut_slab = [k for k, s in enumerate(self.slabs) if s["kind"] == "corner"]
        out = np.zeros((self.n_poses, 1 + len(self._cuts)), dtype=bool)
        axes = np.array([s["axis"] for s in self._cuts])
        for x, (p, r) in enumerate(self._pose):
            kind = self.pieces[p]["kind"]
            if kind not in ("corner", "center"):
                continue
            rot = self._rots[r]
            skewed = np.abs(rot - np.round(rot)).max() > 1e-6
            out[x, 0] = skewed
            if kind == "corner":
                d = axes @ (rot @ np.asarray(self.pieces[p]["tip"])) * np.sqrt(3)
                out[x, 1:] = ((d > 0.1) & (not skewed)) | ((d < -0.1) & skewed)
        return out

    def _skewed_corner(self, seen: np.ndarray) -> np.ndarray:
        """(B,) the skewed corner, or -1."""
        skew = self.read(seen, self._extra_at, 1 + len(self._cuts))
        fits = ~skew[:, 1:] & skew[:, :1]
        return np.where(fits.any(axis=1), fits.argmax(axis=1), -1)

    def legal(self, states):
        states = self._batch(states)
        seen = self.any_piece(states)
        k = self._n_slabs
        ok = (~self.read(seen, 0, k) & self.read(seen, k, k))[:, self.action_slab]
        active = self._skewed_corner(seen)
        if not hasattr(self, "_allowed"):
            ids = [s["corner"] for s in self._cuts]
            self._allowed = np.ones((len(ids) + 1, self.num_moves), dtype=bool)               # last row: none skewed
            for a, act in enumerate(self.actions):
                for c in range(len(ids) + 1):
                    if act["kind"] == "circle":
                        self._allowed[c, a] = c < len(ids) and ids[c] in act["corners"]
                    elif abs(act["deg"]) % 120 == 60:
                        self._allowed[c, a] = c == len(ids) or ids[c] == act["corner"]
        return ok & self._allowed[active]
