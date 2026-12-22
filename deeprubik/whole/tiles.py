"""Teachers for the sliding puzzles of ``deeprubik/puzzles/tiles.py``: the exact table of a small board, and the whole-puzzle
view (with its slide rule) that a network for a larger one is trained on."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.structure import analyse
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.specs import RungSpec
from deeprubik.puzzles.tiles import swap_puzzle
from deeprubik.sim.gather import GatherPuzzle
from deeprubik.sim.legality import GapLegality
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.puzzle import WholePuzzle


def ladder_spec(n_moves: int):
    """The one-rung ladder of a puzzle with a legality rule: every slot, the primitive moves only."""
    return [RungSpec("tiles", [(0, "full")], mode="learned", max_actions=n_moves)]


def build_whole(n: int, cache_dir: str | Path | None = None):
    """(puzzle, gap, model, ladder, WholePuzzle with its GapLegality) for the n x n board."""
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

    def __init__(self, wp, device=None, max_states: int = 2_000_000) -> None:
        self.env = env = PhasedEnv(wp, device)
        frontier = env.goal_batch(1)
        keys = [self.env.pack(frontier)]
        dists = [torch.zeros(1, device=env.device)]
        seen = keys[0].clone()
        d = 0
        while frontier.shape[0]:
            d += 1
            kids = env.children(frontier, 0)                               # (n, A, S)
            ok = env.legal(frontier, 0)
            kids = kids.reshape(-1, kids.shape[-1])
            if ok is not None:
                kids = kids[ok.reshape(-1)]
            kk = self.env.pack(kids)
            kk, first = _unique_first(kk)
            kids = kids[first]
            pos = torch.searchsorted(seen, kk).clamp_(max=seen.shape[0] - 1)
            new = seen[pos] != kk
            frontier, kk = kids[new], kk[new]
            if kk.numel():
                keys.append(kk)
                dists.append(torch.full((kk.shape[0],), float(d), device=env.device))
                seen = torch.sort(torch.cat([seen, kk])).values
            if seen.shape[0] > max_states:
                raise ValueError("too many states for an exact table")
        k = torch.cat(keys)
        v = torch.cat(dists)
        order = torch.argsort(k)
        self.keys, self.dist = k[order], v[order]
        self.n_states = int(self.keys.shape[0])
        self.fingerprint = f"tiles-table/{self.n_states}"
        self._misses = torch.zeros((), dtype=torch.int64, device=self.keys.device)

    @property
    def misses(self) -> int:
        """Lookups that found no state, counted on the GPU and read only here (valuing never waits for the GPU)."""
        return int(self._misses)

    @misses.setter
    def misses(self, n: int) -> None:
        self._misses = torch.full((), int(n), dtype=torch.int64, device=self.keys.device)

    def value(self, states):
        key = self.env.pack(states[:, :self.env.n_slots].contiguous())
        pos = torch.searchsorted(self.keys, key).clamp_(max=self.keys.shape[0] - 1)
        found = self.keys[pos] == key
        self._misses += (~found).sum()
        return torch.where(found, self.dist[pos], self.dist.max())


def _unique_first(keys):
    """Sorted unique keys and the index of each one's first occurrence."""
    order = torch.argsort(keys, stable=True)
    ks = keys[order]
    first = torch.ones(ks.shape[0], dtype=torch.bool, device=keys.device)
    first[1:] = ks[1:] != ks[:-1]
    return ks[first], order[first]
