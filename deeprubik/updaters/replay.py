"""Training data kept from earlier updates: a ring buffer, labels from solved searches, and batches drawn from both."""
from __future__ import annotations

import torch

from deeprubik.pathfinding.common import cheapest_copy

Row = tuple[torch.Tensor, ...]


class ReplayBuffer:
    """The newest ``size`` rows of some columns, in a ring allocated once. Growing a buffer by concatenation needs twice
    its memory while it copies; a Q-label column of a rung with 473 actions ran out of GPU memory that way."""

    def __init__(self, size: int, dtypes: tuple[torch.dtype | None, ...]) -> None:
        """``dtypes``: how each column is stored (None: as it comes). Q labels are kept in half precision."""
        self.size, self.dtypes = size, dtypes
        self._columns: list[torch.Tensor] | None = None
        self._n = self._next = 0

    def __len__(self) -> int:
        return self._n

    def add(self, *columns: torch.Tensor) -> None:
        columns = tuple(c[-self.size:] for c in columns)
        m, dev = columns[0].shape[0], columns[0].device
        if self._columns is None:
            self._columns = [torch.empty((self.size, *c.shape[1:]), dtype=want or c.dtype, device=dev)
                             for c, want in zip(columns, self.dtypes)]
        at = (self._next + torch.arange(m, device=dev)) % self.size
        for kept, new in zip(self._columns, columns):
            kept[at] = new.to(kept.dtype)
        self._next = (self._next + m) % self.size
        self._n = min(self.size, self._n + m)

    @property
    def columns(self) -> Row:
        """The filled part of every column, in no particular order."""
        assert self._columns is not None, "the buffer is empty"
        return tuple(c[:self._n] for c in self._columns)


class Batches:
    """Batches of one update: rows of ``main``, and a share of each batch from ``side`` when it is given."""

    def __init__(self, main: Row, side: Row | None = None, side_share: float = 0.0,
                 gen: torch.Generator | None = None) -> None:
        self.main, self.side, self.side_share, self.gen = main, side, side_share, gen

    def _rows(self, columns: Row, n: int) -> Row:
        pick = torch.randint(0, columns[0].shape[0], (n,), device=columns[0].device, generator=self.gen)
        return tuple(c[pick] for c in columns)

    def draw(self, size: int) -> Row:
        n_side = int(round(size * self.side_share)) if self.side is not None else 0
        rows = self._rows(self.main, size - n_side)
        if n_side:
            rows = tuple(torch.cat([a, b.to(a.dtype)]) for a, b in zip(rows, self._rows(self.side, n_side)))
        return rows


class PathLabels:
    """States on paths that searches solved, each with the least cost any of those paths still spent from it.

    Every label is a true upper bound on the state's cost-to-go. These are the states a search really walks through,
    including ones random walks never make: on the Maltese ring, states with few pieces wrong that are many macros from
    the goal, which a walk-trained network valued about 22 where they cost 108-240. One entry per state; beyond ``size``
    the entries not seen for longest are dropped."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.states: torch.Tensor | None = None
        self.labels: torch.Tensor | None = None
        self.hashes: torch.Tensor | None = None          # sorted
        self.seen: torch.Tensor | None = None            # the update that last saw each state

    def __len__(self) -> int:
        return 0 if self.states is None else int(self.states.shape[0])

    def add(self, states: torch.Tensor, labels: torch.Tensor, hashes: torch.Tensor, update: int) -> None:
        seen = torch.full(labels.shape, update, dtype=torch.long, device=labels.device)
        if self.states is not None:
            states, labels = torch.cat([self.states, states]), torch.cat([self.labels, labels])
            hashes, seen = torch.cat([self.hashes, hashes]), torch.cat([self.seen, seen])
        keep = cheapest_copy(hashes, labels)
        kept = hashes[keep]                              # ascending, one per state
        newest = torch.zeros(keep.shape[0], dtype=torch.long, device=labels.device)
        newest = newest.scatter_reduce(0, torch.searchsorted(kept, hashes), seen, reduce="amax", include_self=False)
        if keep.shape[0] > self.size:
            top = torch.topk(newest, self.size).indices.sort().values
            keep, kept, newest = keep[top], kept[top], newest[top]
        self.states, self.labels, self.hashes, self.seen = states[keep], labels[keep], kept, newest

    def lookup(self, hashes: torch.Tensor) -> torch.Tensor:
        """The label of each state, infinite for a state no path went through."""
        if self.hashes is None:
            return torch.full(hashes.shape, float("inf"), device=hashes.device)
        at = torch.searchsorted(self.hashes, hashes).clamp_(max=self.hashes.shape[0] - 1)
        return torch.where(self.hashes[at] == hashes, self.labels[at], torch.full_like(self.labels[at], float("inf")))

    def state_dict(self) -> dict | None:
        if self.states is None:
            return None
        return {"states": self.states, "labels": self.labels, "hash": self.hashes, "age": self.seen}

    def load_state_dict(self, data: dict | None) -> None:
        if data is None:
            self.states = self.labels = self.hashes = self.seen = None
            return
        order = torch.argsort(data["hash"])              # files from before the refactor may not be sorted
        self.states, self.labels = data["states"][order], data["labels"][order]
        self.hashes, self.seen = data["hash"][order], data["age"][order]
