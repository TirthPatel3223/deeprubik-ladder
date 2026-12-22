"""Exact group orders and stabilisers for any solving order, fast (randomised Schreier-Sims in numba).

``Chain(perms, base)`` is a stabiliser chain of the group the permutations generate, whose base runs through the points in
the order given. Its orbit lengths say how many cosets each step of a solving order has:

    |G| = prod of the orbit lengths,   |G : G_(b0 .. bk)| = product of the first k + 1 of them.

So the size of every rung of every candidate ladder is read from one chain per order, without building a table, and
``stabiliser_generators`` gives the group that is left once some points are solved: what the later rungs work with.

Randomised: random elements are sifted until ``confidence`` in a row leave no residue. A chain that is still incomplete
passes one such test with probability at most 1/2, so it is wrong with probability at most 2^-confidence, and then its
order is too small, never too large. Permutations are in image form here: ``p[i]`` is where point i goes.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _orbit(gens, use, n, b, trans, orbit):
    """Orbit of b under the generators marked in ``use``; ``trans[x]`` becomes an element that takes b to x."""
    where = np.full(n, -1, np.int32)
    orbit[0] = b
    where[b] = 0
    trans[0] = np.arange(n, dtype=np.int32)
    size, head = 1, 0
    while head < size:
        x = orbit[head]
        for g in range(len(gens)):
            if not use[g]:
                continue
            y = gens[g, x]
            if where[y] < 0:
                where[y] = size
                orbit[size] = y
                for i in range(n):
                    trans[size, i] = gens[g, trans[head, i]]
                size += 1
        head += 1
    return size, where


@njit(cache=True)
def _sift(p, base, where, inv_trans, start, n):
    """Divide p by the chain's representatives. Returns the level it stops at (len(base) if none); p becomes the residue."""
    tmp = np.empty(n, np.int32)
    for j in range(start, len(base)):
        w = where[j, p[base[j]]]
        if w < 0:
            return j
        if w > 0:
            u = inv_trans[j, w]
            for i in range(n):
                tmp[i] = u[p[i]]
            p[:] = tmp
    return len(base)


@njit(cache=True)
def _subproducts(perms, orders, take):
    out = np.empty((len(orders), perms.shape[1]), dtype=np.int32)
    for i in range(len(orders)):
        p = np.arange(perms.shape[1]).astype(np.int32)
        for j in orders[i]:
            if take[i, j]:
                p = perms[j][p]
        out[i] = p
    return out


def mixed(perms: np.ndarray, rng: np.random.Generator, count: int = 80, always: bool = False) -> np.ndarray:
    """A few elements that generate what many ``perms`` do: products of a random half of all of them, each in another order. Such
    a product is outside any smaller group with a chance of a half at least, even if a single one of ``perms`` is outside it,
    which products of a few at random would hardly ever show. The ``perms`` themselves if they are few, unless ``always``."""
    perms = np.asarray(perms, dtype=np.int32)
    if len(perms) <= count and not always:
        return perms
    orders = np.stack([rng.permutation(len(perms)) for _ in range(count)])
    return _subproducts(np.ascontiguousarray(perms), orders, rng.random((count, len(perms))) < 0.5)


class Chain:
    """A stabiliser chain of <perms> along ``base`` (every point is added after it, so the chain is complete)."""

    def __init__(self, perms: Sequence[np.ndarray] | np.ndarray, base: Sequence[int] = (), confidence: int = 40,
                 seed: int = 1) -> None:
        perms = np.asarray(perms, dtype=np.int32)
        if perms.ndim != 2:
            raise ValueError("permutations must be the rows of a matrix")
        n = self.n = perms.shape[1]
        ident = np.arange(n, dtype=np.int32)
        perms = np.unique(perms[(perms != ident).any(axis=1)], axis=0) if len(perms) else perms
        moved = np.flatnonzero((perms != ident).any(axis=0)) if len(perms) else np.empty(0, int)
        seen = set()
        order = [int(b) for b in base if not (int(b) in seen or seen.add(int(b)))]
        order += [int(b) for b in moved if int(b) not in seen]
        self.full_base = np.asarray(order, dtype=np.int64)       # with redundant points; orbit length 1 there
        self.rng = np.random.default_rng(seed)
        self.gens: list[np.ndarray] = [p.copy() for p in perms]
        self.level: list[int] = [self._level(p) for p in self.gens]
        k = len(order)
        self.where = np.full((k, n), -1, dtype=np.int32)
        self.lengths = np.ones(k, dtype=np.int64)
        self.trans: list[np.ndarray] = [ident[None].copy() for _ in range(k)]
        self.where[np.arange(k), self.full_base] = 0
        self._stack = np.broadcast_to(ident, (k, 1, n)).copy()
        self._rebuild(range(k))
        if len(perms):
            self._complete(mixed(perms, self.rng), confidence)
            # the chain is the group when it stays the same under every generator: seen with random elements of it, and at
            # once for many generators when they are first multiplied into one
            while True:
                tried = np.concatenate([perms, mixed(perms, self.rng, 64, always=True)])
                tried = np.concatenate([tried] + [self.random_element()[tried] for _ in range(4)])
                if (inside := members(self, tried)).all():
                    break
                missed = tried[np.flatnonzero(~inside)[:6]]
                self._complete([*missed, *missed, *mixed(perms, self.rng, 20)], confidence)

    def _level(self, p: np.ndarray) -> int:
        """First base point p moves: p belongs to the generators of levels 0 .. that."""
        return int(np.flatnonzero(p[self.full_base] != self.full_base)[0])

    def _rebuild(self, levels) -> None:
        n, k = self.n, len(self.full_base)
        gens = np.asarray(self.gens, dtype=np.int32).reshape(-1, n)
        lev = np.asarray(self.level, dtype=np.int64)
        for j in levels:
            use = lev >= j
            if not use.any():
                continue
            trans = np.empty((n, n), dtype=np.int32)
            orbit = np.empty(n, dtype=np.int32)
            size, where = _orbit(gens, use, n, int(self.full_base[j]), trans, orbit)
            self.lengths[j], self.where[j], self.trans[j] = size, where, trans[:size].copy()
        width = int(self.lengths.max()) if k else 1
        if self._stack.shape[1] < width:
            grown = np.zeros((k, width, n), dtype=np.int32)
            grown[:, :self._stack.shape[1]] = self._stack
            self._stack = grown
        for j in levels:                                         # the inverses of the representatives
            t = self.trans[j]
            np.put_along_axis(self._stack[j, :len(t)], t, np.broadcast_to(np.arange(n, dtype=np.int32), t.shape), axis=1)

    def _complete(self, perms: Sequence[np.ndarray], confidence: int) -> None:
        """Add to the chain until ``confidence`` random products of ``perms`` in a row are in it."""
        # product replacement: random elements of the group
        pool = [g.copy() for g in perms]
        while len(pool) < 12:
            pool.append(pool[self.rng.integers(len(pool))].copy())
        acc = np.arange(self.n, dtype=np.int32)

        def draw() -> np.ndarray:
            nonlocal acc
            i, j = self.rng.choice(len(pool), 2, replace=False)
            b = pool[j] if self.rng.random() < 0.5 else np.argsort(pool[j]).astype(np.int32)
            pool[i] = pool[i][b] if self.rng.random() < 0.5 else b[pool[i]]
            acc = pool[i][acc]
            return acc.copy()

        for _ in range(60 + 4 * len(pool)):
            draw()
        good = 0
        while good < confidence:
            p = draw()
            j = _sift(p, self.full_base, self.where, self._stack, 0, self.n)
            if j == len(self.full_base):
                good += 1
                continue
            good = 0
            self.gens.append(p.copy())
            self.level.append(j)
            # a level whose orbit the new element keeps has its representatives already
            self._rebuild([i for i in range(j + 1) if (self.where[i, p[self.where[i] >= 0]] < 0).any()])

    # -- reading it --------------------------------------------------------------------------------------------------
    @property
    def order(self) -> int:
        return math.prod(int(x) for x in self.lengths)

    def index(self, points: int) -> int:
        """How many arrangements the first ``points`` points of the base have."""
        return math.prod(int(x) for x in self.lengths[:points])

    def contains(self, p: np.ndarray) -> bool:
        p = np.asarray(p, dtype=np.int32).copy()
        fixed = np.ones(self.n, dtype=bool)
        fixed[self.full_base] = False
        if (p[fixed] != np.flatnonzero(fixed)).any():
            return False
        return _sift(p, self.full_base, self.where, self._stack, 0, self.n) == len(self.full_base)

    def stabiliser_generators(self, points: int) -> np.ndarray:
        """Generators of the pointwise stabiliser of the first ``points`` base points."""
        keep = [g for g, lev in zip(self.gens, self.level) if lev >= points]
        return np.asarray(keep, dtype=np.int32).reshape(-1, self.n)

    def few_generators(self) -> list[np.ndarray]:
        """A strong generating set with few elements: per level the representatives that the deeper ones do not make up for."""
        kept: list[np.ndarray] = []
        for j in range(len(self.full_base) - 1, -1, -1):
            reached = {int(self.full_base[j])}
            for rep in self.trans[j]:
                x = int(rep[self.full_base[j]])
                if x in reached:
                    continue
                kept.append(rep.copy())
                todo = list(reached)
                while todo:
                    p = todo.pop()
                    for g in kept:
                        if int(g[p]) not in reached:
                            reached.add(int(g[p]))
                            todo.append(int(g[p]))
        return kept

    def with_images(self, images: Sequence[int]) -> np.ndarray | None:
        """An element that takes the first base points to ``images``, or None if there is none."""
        out = np.arange(self.n, dtype=np.int32)
        want = np.asarray(images, dtype=np.int32).copy()
        for j in range(len(want)):
            k = self.where[j, want[j]]
            if k < 0:
                return None
            step = self.trans[j][k]
            out, want = out[step], np.argsort(step).astype(np.int32)[want]
        return out

    def coset(self, p: np.ndarray) -> np.ndarray:
        """The same element of p G for every p in it."""
        p = np.asarray(p, dtype=np.int32)
        for j, b in enumerate(self.full_base):
            t = self.trans[j]
            p = p[t[int(np.argmin(p[t[:, b]]))]]
        return p

    def random_element(self, start: int = 0) -> np.ndarray:
        """Uniform in the stabiliser of the first ``start`` base points."""
        p = np.arange(self.n, dtype=np.int32)
        for j in range(len(self.full_base) - 1, start - 1, -1):
            p = self.trans[j][self.rng.integers(self.lengths[j])][p]
        return p


def group_log2(perms: Sequence[np.ndarray] | np.ndarray) -> float:
    """log2 of the order of the group some permutations generate."""
    return math.log2(Chain(perms).order)


@njit(cache=True, parallel=True)
def _members(perms, base, where, inv_trans):
    count, n = perms.shape
    out = np.zeros(count, dtype=np.bool_)
    for r in prange(count):
        p = perms[r].copy()
        if _sift(p, base, where, inv_trans, 0, n) == len(base):
            out[r] = True
            for i in range(n):
                if p[i] != i:
                    out[r] = False
                    break
    return out


def members(chain: Chain, perms: np.ndarray) -> np.ndarray:
    """(B,) True for the rows of ``perms`` (image form) that are elements of the chain's group."""
    return _members(np.ascontiguousarray(perms, dtype=np.int32), chain.full_base, chain.where, chain._stack)
