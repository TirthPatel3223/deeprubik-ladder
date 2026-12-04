"""Moves that are legal only in some states, for the whole-puzzle search, its training walks and its targets.

core/partial.py handles such puzzles for the ladder by reducing them to a group (loops at a home shape). The token
network needs no reduction: it only values states, so only the parts that *make* states need to know what is legal:
the training walks (``core.whole.PhaseSampler``), the one-step targets (``WholeValue.bellman_targets``), the labels of
a teacher's children (``core.distill.label``) and the search (``core.whole.phased_beam_search``). They read it from
``WholePuzzle.legality``; None (the default, every twisty puzzle) means every action is always legal.

``GapLegality`` is the sliding-puzzle rule: the puzzle is modelled as the group of all swaps of neighbouring cells
(the gap is a piece like any tile), and a swap is legal only when one of its two cells holds the gap. That is the
8-puzzle's and the 15-puzzle's ``BlockerRule`` (a tile slides only into the empty cell), for both directions of a
slide at once. In the whole puzzle's slots: action a is legal in state s iff some slot that a moves holds the gap.
"""
from __future__ import annotations

import numpy as np
import torch


class GapLegality:
    """Legal iff the action moves the gap. ``gap_cls[b]`` is the class slot b shows when the gap is there (-1 where
    it cannot be), ``moved[a, b]`` says whether action a (of the whole puzzle) moves slot b."""

    def __init__(self, gap_cls: np.ndarray, moved: np.ndarray) -> None:
        self.gap_cls = np.asarray(gap_cls, dtype=np.int64)
        self.moved = np.asarray(moved, dtype=bool)

    @classmethod
    def from_whole(cls, wp, gap_point: int) -> "GapLegality":
        """For a ``core.whole.WholePuzzle``; ``gap_point`` is the label (home point) of the gap."""
        feats = [f for rung in wp.ladder.rungs for f in rung.features]
        cls_parts = []
        for f in feats:
            if gap_point in set(int(p) for p in f.orbit.points):
                cls_parts.append(f.table[:, gap_point].astype(np.int64))
            else:
                cls_parts.append(np.full(f.n_slots, -1, dtype=np.int64))
        gap_cls = np.concatenate(cls_parts)
        q = wp.quotient
        if len(gap_cls) != q.n_slots:
            raise ValueError("the gap classes do not cover the whole puzzle's slots")
        moved = q.src.astype(np.int64) != np.arange(q.n_slots)[None, :]
        return cls(gap_cls, moved)

    def legal(self, states: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        """(n, S) whole feature vectors -> (n, A) bool, for the actions ``ids`` (default every action)."""
        moved = self.moved if ids is None else self.moved[np.asarray(ids)]
        here = np.atleast_2d(states)[:, :len(self.gap_cls)] == self.gap_cls[None, :]
        return (here[:, None, :] & moved[None, :, :]).any(-1)


class TorchLegality:
    """A ``GapLegality`` on a torch device."""

    def __init__(self, legality: GapLegality, device) -> None:
        self.gap_cls = torch.as_tensor(legality.gap_cls, dtype=torch.long, device=device)
        self.moved = torch.as_tensor(legality.moved, dtype=torch.float32, device=device)       # (A, S)
        self.S = len(legality.gap_cls)

    def legal(self, states: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """(n, >= S) states, (A_k,) global action ids -> (n, A_k) bool."""
        here = (states[:, :self.S].long() == self.gap_cls[None, :]).float()
        return (here @ self.moved[ids].T) > 0.5
