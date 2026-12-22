"""Macros for any set of solved kinds at once: the short words of a puzzle, compared by what they do to each kind of piece.

A ladder's later rungs work with words that keep the earlier rungs solved. ``deeprubik.ladder.harvest`` finds them for one
ladder, one rung at a time. To choose a solving order they are needed for every candidate order, so here the ball of short words
is hashed once *per kind*, and the hash of a set of kinds is the sum over its kinds: two words that agree on the set (equal sums)
make a macro ``a b^-1`` that leaves it alone, and going through all sets costs one sort each.

Two notions of "leaves it alone":

* visible: the kinds look solved after the macro, look-alike pieces may have changed places. This is what a rung needs;
* pure: every piece of the kinds is back in its own place. Pure macros form a normal subgroup, so ``g m g^-1`` is one too for any
  word g: from one macro that cycles three pieces come all the others by set-up moves.

Tables are in gather form, as in ``deeprubik.algebra.perm_model``: ``t[p]`` is the piece that word brings to place p.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np
from numba import njit, prange

from deeprubik.algebra.kinds import Kind


@njit(cache=True, parallel=True)
def _moved_hashes(table, start, stop, gen, weights):
    """Hashes of the rows start .. stop, each followed by a move."""
    out = np.zeros(stop - start, np.uint64)
    for i in prange(stop - start):
        h = np.uint64(0)
        for p in range(len(gen)):
            h += weights[p, table[start + i, gen[p]]]
        out[i] = h
    return out


@njit(cache=True, parallel=True)
def _moved(table, rows, moves, gens):
    out = np.empty((len(rows), table.shape[1]), np.int16)
    for i in prange(len(rows)):
        for p in range(table.shape[1]):
            out[i, p] = table[rows[i], gens[moves[i], p]]
    return out


class WordBall:
    """The ``limit`` cheapest distinct elements, each with a cheapest word. When the moves have very different costs (the loops
    of a puzzle that changes shape cost 3 to 30 turns), half of the room goes to the words of the fewest moves instead: the
    loops are often the only words that move few pieces, and by cost alone they would hardly be in it."""

    def __init__(self, gens: np.ndarray, cost: np.ndarray, inverse: np.ndarray, limit: int = 300_000, seed: int = 7) -> None:
        cost = np.asarray(cost, dtype=np.int64)
        if cost.max() <= 2 * cost.min():
            self._grow(gens, cost, inverse, limit, seed)
            return
        self._grow(gens, np.ones(len(gens), dtype=np.int64), inverse, limit // 2, seed)
        t, parent, move = self.tables, self.parent, self.move
        true = np.zeros(len(t), dtype=np.int64)
        for i in range(1, len(t)):                               # parents come first
            true[i] = true[parent[i]] + cost[move[i]]
        h = self.hash(t)
        self._grow(gens, cost, inverse, limit - limit // 2, seed)
        extra = np.where(parent >= 0, parent + len(self.tables), -1)
        both_t = np.concatenate([self.tables, t])
        both_p, both_m = np.r_[self.parent, extra], np.r_[self.move, move]
        both_c, both_h = np.r_[self.cost, true], np.r_[self.hash(self.tables), h]
        # rows stay where they are, so that parents do; a repeated element is only listed once, by its cheapest word
        order = np.lexsort((both_c, both_h))
        order = order[np.r_[True, both_h[order][1:] != both_h[order][:-1]]]
        order = order[np.argsort(both_c[order], kind="stable")]
        self.tables, self.cost, self.row = both_t[order], both_c[order], order
        self.parent, self.move = both_p, both_m
        self.complete_to = 0

    def _grow(self, gens: np.ndarray, cost: np.ndarray, inverse: np.ndarray, limit: int, seed: int) -> None:
        self.gens = np.asarray(gens, dtype=np.int16)
        self.move_cost = np.asarray(cost, dtype=np.int64)
        self.move_inverse = np.asarray(inverse, dtype=np.int64)
        n = self.n = gens.shape[1]
        self.weights = np.random.default_rng(seed).integers(1, 2**63, size=(n, n), dtype=np.uint64)
        ident = np.arange(n, dtype=np.int16)[None]
        blocks = [ident]
        parent, move, costs = [np.array([-1])], [np.array([-1])], [np.array([0])]
        seen = np.sort(self.hash(ident))
        by_cost: dict[int, tuple[int, int]] = {0: (0, 1)}          # cost -> rows
        total, c = 1, 0
        top = int(cost.max())
        self.complete_to = 0
        while total < limit:
            c += 1
            if not any(rows[1] > rows[0] for k in range(1, top + 1) if (rows := by_cost.get(c - k))):
                break                                              # nothing new for a whole longest move: that is the whole group
            # only the hashes of a layer's candidates are kept until it is known which rows stay: the candidates are up to a
            # hundred times as many as the rows, and their tables would be gigabytes
            hashes, new_p, new_m = [], [], []
            table = np.concatenate(blocks)
            blocks = [table]
            for m in range(len(gens)):
                rows = by_cost.get(c - int(cost[m]))
                if rows is None or rows[0] == rows[1]:
                    continue
                hashes.append(_moved_hashes(table, rows[0], rows[1], self.gens[m], self.weights))
                new_p.append(np.arange(*rows, dtype=np.int32))
                new_m.append(np.full(rows[1] - rows[0], m, dtype=np.int16))
            if not hashes:
                by_cost[c] = (total, total)
                continue
            h, p, mv = np.concatenate(hashes), np.concatenate(new_p), np.concatenate(new_m)
            del hashes, new_p, new_m
            _, first = np.unique(h, return_index=True)
            first = first[~np.isin(h[first], seen, assume_unique=True)]
            first.sort()
            cut = len(first) > limit - total
            if cut:
                first = np.sort(np.random.default_rng(c).choice(first, limit - total, replace=False))
            blocks.append(_moved(table, p[first], mv[first], self.gens))
            parent.append(p[first].astype(np.int64)), move.append(mv[first].astype(np.int64))
            costs.append(np.full(len(first), c))
            seen = np.union1d(seen, h[first])
            by_cost[c] = (total, total + len(first))
            total += len(first)
            if not cut:
                self.complete_to = c
        self.tables = np.concatenate(blocks)
        self.parent, self.move, self.cost = np.concatenate(parent), np.concatenate(move), np.concatenate(costs)
        self.row = np.arange(len(self.tables))                     # of every element, in ``parent`` and ``move``

    def __len__(self) -> int:
        return len(self.tables)

    def hash(self, tables: np.ndarray, points: np.ndarray | None = None, colour: np.ndarray | None = None) -> np.ndarray:
        """64-bit hash of the rows on ``points``; with ``colour``, of what they look like there."""
        points = np.arange(self.n) if points is None else points
        out = np.zeros(len(tables), dtype=np.uint64)
        for p in points:
            v = tables[:, p]
            out += self.weights[p][v if colour is None else colour[v]]
        return out

    def word(self, i: int) -> tuple[int, ...]:
        out = []
        i = int(self.row[i])
        while self.parent[i] >= 0:
            out.append(int(self.move[i]))
            i = int(self.parent[i])
        return tuple(reversed(out))

    def back(self, word: Sequence[int]) -> tuple[int, ...]:
        return tuple(int(self.move_inverse[m]) for m in reversed(word))


def inverse_rows(tables: np.ndarray) -> np.ndarray:
    out = np.empty_like(tables)
    np.put_along_axis(out, tables.astype(np.int64), np.arange(tables.shape[1], dtype=tables.dtype)[None], axis=1)
    return out


@njit(cache=True, parallel=True)
def _meet(su, cu, sv, cv, kind_words, kinds, max_cost, max_common, per_u):
    """For every word u, the ``per_u`` cheapest words v whose places meet u's in at most ``max_common`` places of few kinds."""
    nu, nv, w = len(su), len(sv), su.shape[1]
    out_v = np.full((nu, per_u), -1, np.int32)
    out_mask = np.zeros((nu, per_u), np.int64)
    for i in prange(nu):
        got = 0
        for j in range(nv):                                      # cheapest first
            if got == per_u or 2 * (cu[i] + cv[j]) > max_cost:
                break
            common = 0
            mask = 0
            for x in range(w):
                y = su[i, x] & sv[j, x]
                while y:
                    common += 1
                    if common > max_common:
                        break
                    low = y & (~y + np.uint64(1))
                    for k in range(kinds):
                        if kind_words[k, x] & low:
                            mask |= 1 << k
                            break
                    y ^= low
                if common > max_common:
                    break
            if 0 < common <= max_common:
                out_v[i, got] = j
                out_mask[i, got] = mask
                got += 1
    return out_v, out_mask


@njit(cache=True, parallel=True)
def _kind_hashes(tables, points, visible, weights, looks, places, mask, spoils, bit):
    for i in prange(len(tables)):
        a, b = np.uint64(0), np.uint64(0)
        moved = wrong = False
        for p in points:
            v = tables[i, p]
            a += weights[p, visible[v]]
            b += weights[p, v]
            if v != p:
                moved = True
                if visible[v] != visible[p]:
                    wrong = True
        looks[i], places[i] = a, b
        if moved:
            mask[i] |= bit
        if wrong:
            spoils[i] |= bit


@njit(cache=True)
def _new_places(block: np.ndarray, turn: np.ndarray, weights: np.ndarray, table: np.ndarray, most: int) -> np.ndarray:
    """Which states of ``block`` (each a set of pairs of places) the turn brings to one that is not in ``table`` yet, at most
    ``most``. They are put in: ``table[0]`` has their keys, ``table[1]`` whether there is one."""
    mask, out, found = table.shape[1] - 1, np.empty(min(most, len(block)), dtype=np.int64), 0
    for i in range(len(block)):
        if found >= len(out):
            break
        key = np.uint64(0)
        for j in range(block.shape[2]):
            key += weights[turn[block[i, 0, j]], turn[block[i, 1, j]]]
        at = int(key >> np.uint64(20)) & mask
        while table[1, at] and table[0, at] != key:
            at = (at + 1) & mask
        if not table[1, at]:
            table[0, at], table[1, at], out[found] = key, 1, i
            found += 1
    return out[:found]


class Pool:
    """Elements with their cheapest known words, kept as recipes: a ball word, or an operation on two earlier elements. ``mask``
    is the set of kinds an element moves and ``spoils`` the set that looks wrong after it (a bit per kind); ``looks`` and
    ``places`` are the hashes per kind that ``agree`` adds up."""

    WORD, DIVIDE, COMMUTE, CONJUGATE, REPEAT, FOLLOW, GIVEN = range(7)
    # a | a b^-1 | a b a^-1 b^-1 | b a b^-1 | a, b times | a b | the word number a of ``given``

    def __init__(self, ball: WordBall, kinds: Sequence[Kind], visible: np.ndarray) -> None:
        self.ball, self.kinds, self.visible = ball, list(kinds), np.asarray(visible, dtype=np.int64)
        self.kind_of = np.full(ball.n, -1)
        for i, k in enumerate(kinds):
            self.kind_of[k.points] = i
        self.reps = np.concatenate([k.slots[:, 0] for k in kinds])
        self.tables = ball.tables
        self.given: list[tuple[int, ...]] = []
        self.cost = ball.cost.astype(np.int64)
        self.op = np.zeros(len(ball), dtype=np.int8)
        self.a = np.arange(len(ball))
        self.b = np.full(len(ball), -1)
        self.key = ball.hash(ball.tables)
        self.mask, self.spoils, self.looks, self.places = self._per_kind(ball.tables)

    def __len__(self) -> int:
        return len(self.tables)

    def _per_kind(self, tables: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mask, spoils = np.zeros(len(tables), dtype=np.int64), np.zeros(len(tables), dtype=np.int64)
        looks = np.zeros((len(tables), len(self.kinds)), dtype=np.uint64)
        places = np.zeros_like(looks)
        for i, k in enumerate(self.kinds):
            p = np.sort(k.slots.ravel())
            _kind_hashes(tables, p, self.visible, self.ball.weights, looks[:, i], places[:, i], mask, spoils, np.int64(1) << i)
        return mask, spoils, looks, places

    def add(self, op: int, a: np.ndarray, b: np.ndarray, cost: np.ndarray, tables: np.ndarray) -> np.ndarray:
        """Keep the elements that are new or cheaper than what is known; returns their rows."""
        if not len(a):
            return np.empty(0, dtype=np.int64)
        key = self.ball.hash(tables)
        order = np.lexsort((cost, key))
        order = order[np.r_[True, key[order][1:] != key[order][:-1]]]
        order = order[key[order] != self.key[0]]                 # not the identity
        s = np.argsort(self.key, kind="stable")
        at = np.minimum(np.searchsorted(self.key[s], key[order]), len(s) - 1)
        known = self.key[s][at] == key[order]
        order = order[~known | (cost[order] < self.cost[s[at]])]
        rows = np.arange(len(self), len(self) + len(order))
        self.tables = np.concatenate([self.tables, tables[order]])
        self.cost = np.r_[self.cost, cost[order]]
        self.op = np.r_[self.op, np.full(len(order), op, dtype=np.int8)]
        self.a, self.b = np.r_[self.a, a[order]], np.r_[self.b, b[order]]
        self.key = np.r_[self.key, key[order]]
        mask, spoils, looks, places = self._per_kind(tables[order])
        self.mask, self.spoils = np.r_[self.mask, mask], np.r_[self.spoils, spoils]
        self.looks, self.places = np.concatenate([self.looks, looks]), np.concatenate([self.places, places])
        return rows

    def word(self, i: int) -> tuple[int, ...]:
        i, op = int(i), int(self.op[i])
        if op == self.WORD:
            return self.ball.word(int(self.a[i]))
        if op == self.GIVEN:
            return self.given[int(self.a[i])]
        if op == self.REPEAT:
            return self.word(self.a[i]) * int(self.b[i])
        a, b, back = self.word(self.a[i]), self.word(self.b[i]), self.ball.back
        if op == self.DIVIDE:
            return a + back(b)
        if op == self.FOLLOW:
            return a + b
        if op == self.COMMUTE:
            return a + b + back(a) + back(b)
        return b + a + back(b)

    # -- making more -------------------------------------------------------------------------------------------------
    def commute(self, us: np.ndarray, vs: np.ndarray, max_common: int = 2, per_word: int = 24, per_mask: int = 3000,
                max_masks: int = 400) -> np.ndarray:
        """Commutators of the elements ``us`` with ``vs`` that share very few places. A commutator moves only pieces of the
        kinds that the shared places belong to, and one shared place gives a cycle of three pieces. The cheapest ``per_mask``
        for every set of kinds are kept."""
        reps, w = self.reps, (len(self.reps) + 63) // 64
        kind_words = np.zeros((len(self.kinds), w), dtype=np.uint64)
        for i, r in enumerate(reps):
            kind_words[self.kind_of[r], i // 64] |= np.uint64(1) << np.uint64(i % 64)

        def bits(rows: np.ndarray) -> np.ndarray:
            moved = self.tables[rows][:, reps] != reps[None].astype(np.int16)
            out = np.zeros((len(rows), w), dtype=np.uint64)
            for i in range(len(reps)):
                out[:, i // 64] |= moved[:, i].astype(np.uint64) << np.uint64(i % 64)
            return out

        us = us[np.argsort(self.cost[us], kind="stable")]
        vs = vs[np.argsort(self.cost[vs], kind="stable")]
        found, masks = _meet(bits(us), self.cost[us], bits(vs), self.cost[vs], kind_words, len(self.kinds), 1 << 30, max_common,
                             per_word)
        i, j = np.nonzero(found >= 0)
        a, b, mask = us[i], vs[found[i, j]], masks[i, j]
        cost = 2 * (self.cost[a] + self.cost[b])
        order = np.lexsort((cost, mask))
        rank = np.arange(len(order)) - np.repeat(*_runs(mask[order]))
        keep = order[rank < per_mask]
        names, counts = np.unique(mask[keep], return_counts=True)
        if len(names) > max_masks:                               # the sets of the fewest kinds
            few = names[np.argsort([bin(int(x)).count("1") for x in names], kind="stable")[:max_masks]]
            keep = keep[np.isin(mask[keep], few)]
        a, b, cost = a[keep], b[keep], cost[keep]
        new = []
        for c in range(0, len(a), 50_000):
            ta, tb = self.tables[a[c:c + 50_000]].astype(np.int64), self.tables[b[c:c + 50_000]].astype(np.int64)
            t = np.take_along_axis(np.take_along_axis(np.take_along_axis(ta, tb, 1), inverse_rows(ta), 1), inverse_rows(tb), 1)
            new.append(self.add(self.COMMUTE, a[c:c + 50_000], b[c:c + 50_000], cost[c:c + 50_000], t.astype(np.int16)))
        return np.concatenate(new) if new else np.empty(0, dtype=np.int64)

    def conjugate(self, rows: np.ndarray, by: np.ndarray) -> np.ndarray:
        """``g m g^-1`` for every element of ``rows`` and every set-up word ``by``: the same kinds move, elsewhere."""
        a, b = np.repeat(rows, len(by)), np.tile(by, len(rows))
        if not len(a):
            return np.empty(0, dtype=np.int64)
        ta, tb = self.tables[a].astype(np.int64), self.tables[b].astype(np.int64)
        t = np.take_along_axis(np.take_along_axis(tb, ta, 1), inverse_rows(tb), 1)
        return self.add(self.CONJUGATE, a, b, self.cost[a] + 2 * self.cost[b], t.astype(np.int16))

    def _places(self, first: np.ndarray, turn: np.ndarray, most: int) -> int:
        """How many places the group of the moves ``turn`` can bring the stickers ``first`` to; ``most`` + 1 if more than that.
        Ten random elements stand for the group: that they generate less of it is unlikely, and then ``spread`` finds less."""
        rng, gens = np.random.default_rng(1), []
        for _ in range(10):
            g = np.arange(self.ball.n)
            for m in rng.integers(len(turn), size=40):
                g = turn[m][g]
            gens.append(g)
        weights, new = self.ball.weights, first[None]
        known = weights[first[0], first[1]].sum(dtype=np.uint64)[None]
        while len(new) and len(known) <= most:
            x = np.concatenate([g[new] for g in gens])
            key, one = np.unique(weights[x[:, 0], x[:, 1]].sum(axis=1, dtype=np.uint64), return_index=True)
            left = ~np.isin(key, known)
            new, known = x[one[left]], np.r_[known, key[left]]
        return min(len(known), most + 1)

    def spread(self, row: int, moves: np.ndarray, allowed: np.ndarray, most: int = 3000, seen_most: int = 80_000) -> np.ndarray:
        """The conjugates ``g m g^-1`` of one macro with the cheapest set-up ``g`` for each, ``most`` of those that ``allowed``
        permits (n x n: may the sticker of place q be at place p?). ``conjugate`` tries the words of the ball, few of which move
        the macro's few places on a large puzzle; this is a shortest-path search over where those places are."""
        n, t = self.ball.n, self.tables[row].astype(np.int64)
        to = np.flatnonzero(t != np.arange(n))
        first = np.stack([to, t[to]])                            # the sticker of place [1] ends at place [0]
        turn, price = self.tables[moves].astype(np.int64), self.cost[moves]
        names = [self.word(int(r)) for r in moves]
        weights = self.ball.weights
        states = [first[None].astype(np.int16)]
        cost, parent, by = [np.zeros(1, dtype=np.int64)], [np.array([-1])], [np.array([-1])]
        total, good = 1, []
        waiting: dict[int, list[tuple[int, int, int]]] = {}      # cost -> (block of states, its first number, turn): states are
        table = np.zeros((2, 1 << int(seen_most).bit_length() + 1), dtype=np.uint64)    # only worked out when their cost comes up
        _new_places(states[0], np.arange(n), weights, table, 1)
        rng = np.random.default_rng(0)
        base, c, tried, limit = 0, 0, 0, None                    # limit: no more states than this, once it is worth knowing
        while total < (limit or seen_most):
            for m in range(len(moves)):                          # g becomes: this turn, then g
                waiting.setdefault(c + int(price[m]), []).append((len(states) - 1, base, m))
            fresh = []
            while waiting and not fresh and total < (limit or seen_most):
                c = min(waiting)
                todo = waiting.pop(c)
                order = rng.permutation(len(todo))
                for k in order:
                    block, number, m = todo[k]
                    one = _new_places(states[block], turn[m], weights, table, (limit or seen_most) - total)
                    tried += len(states[block])
                    if len(one):
                        x = turn[m][states[block][one]].astype(np.int16)
                        fresh.append(x), parent.append(number + one), by.append(np.full(len(one), m))
                        cost.append(np.full(len(one), c))
                        good += (total + np.flatnonzero(allowed[x[:, 0], x[:, 1]].all(axis=1))).tolist()
                        total += len(one)
                    if limit is None and tried > max(2_000_000, 20 * total):       # hardly anything new: is anything left?
                        limit = min(seen_most, self._places(first, turn, seen_most))
                    if total >= (limit or seen_most):
                        break
            if not fresh:
                break
            states.append(np.concatenate(fresh))
            base = total - len(states[-1])
        if not good:
            return np.empty(0, dtype=np.int64)
        where, up, via, dist = np.concatenate(states), np.concatenate(parent), np.concatenate(by), np.concatenate(cost)
        good = np.asarray(good)                                  # in the order of their cost
        # the cheapest are all close to the macro itself: half of the room
        if len(good) > most:
            pair = (where[good, 0].astype(np.int64) * n + where[good, 1]).ravel()      # goes to the cheapest for every way a
            order = np.argsort(pair, kind="stable")                                    # sticker can go from place to place
            first, size = _runs(pair[order])
            rank = np.empty(len(pair), dtype=np.int64)
            rank[order] = np.arange(len(pair)) - np.repeat(first, size)
            rank = rank.reshape(len(good), -1).min(axis=1)
            far = np.argsort(rank, kind="stable")
            good = good[np.unique(np.r_[np.arange(most // 2), far[far >= most // 2][:most - most // 2]])]
        tables = np.tile(np.arange(n, dtype=np.int16), (len(good), 1))
        np.put_along_axis(tables, where[good, 0].astype(np.int64), where[good, 1], axis=1)
        macro, words = self.word(row), []
        for i in good:
            setup: tuple[int, ...] = ()
            while up[i] >= 0:
                setup, i = setup + names[via[i]], up[i]
            words.append(setup + macro + self.ball.back(setup))
        return self.add_words(words, tables, self.cost[row] + 2 * dist[good])

    def agree(self, fixed: Sequence[int], rows: np.ndarray | None = None, pure: bool = False, max_pairs: int = 200_000,
              partners: int = 6, key: np.ndarray | None = None) -> np.ndarray:
        """Elements that keep the kinds ``fixed`` looking solved (``pure``: every piece in its place): each element of ``rows``
        divided by the ``partners`` cheapest that do the same to those kinds. ``key``: what each of the rows does, when it is not
        a matter of whole kinds."""
        rows = np.arange(len(self.ball)) if rows is None else rows
        if key is None:
            key = (self.places if pure else self.looks)[rows][:, list(fixed)].sum(axis=1)
        cost = self.cost[rows]
        order = np.lexsort((cost, key))
        first, size = _runs(key[order])
        first = np.repeat(first, size)
        rank = np.arange(len(order)) - first
        pa, pb = [], []
        for j in range(partners):
            ok = rank > j
            pa.append(rows[order[ok]]), pb.append(rows[order[first[ok] + j]])
        a, b = np.concatenate(pa), np.concatenate(pb)
        cost = self.cost[a] + self.cost[b]
        if len(a) > max_pairs:
            keep = np.argpartition(cost, max_pairs)[:max_pairs]
            a, b, cost = a[keep], b[keep], cost[keep]
        t = np.take_along_axis(self.tables[a], inverse_rows(self.tables[b]).astype(np.int64), axis=1)
        return self.add(self.DIVIDE, a, b, cost, t)

    def isolate(self, kind: int, against: int | None = None, rounds: int = 4, per_mask: int = 6,
                max_new: int = 20_000) -> np.ndarray:
        """Elements that move a kind and none of the kinds in the bit set ``against`` (all others when None), from commutators of
        elements that have only few of those in common: a commutator moves no kind that one of its two parts leaves in place."""
        bit = 1 << kind
        against = ((1 << len(self.kinds)) - 1 if against is None else against) & ~bit
        for _ in range(rounds):
            rows = np.flatnonzero(self.mask & bit)
            rows = rows[np.lexsort((self.cost[rows], self.mask[rows] & against))]
            first, size = _runs(self.mask[rows] & against)
            rank = np.arange(len(rows)) - np.repeat(first, size)
            rows = rows[rank < per_mask * 4]
            if ((self.mask[rows] & against) == 0).sum() >= per_mask * 4:
                break
            weight = np.array([bin(int(x)).count("1") for x in self.mask[rows] & against])
            rows = rows[np.lexsort((self.cost[rows], weight))][:1500]
            i, j = np.triu_indices(len(rows), 1)
            a, b = rows[i], rows[j]
            both = self.mask[a] & self.mask[b] & against
            names, inverse = np.unique(both, return_inverse=True)
            common = np.array([bin(int(x)).count("1") for x in names])[inverse]
            order = np.lexsort((self.cost[a] + self.cost[b], common))[:max_new]
            a, b = a[order], b[order]
            ta, tb = self.tables[a].astype(np.int64), self.tables[b].astype(np.int64)
            t = np.take_along_axis(np.take_along_axis(np.take_along_axis(ta, tb, 1), inverse_rows(ta), 1), inverse_rows(tb), 1)
            if not len(self.add(self.COMMUTE, a, b, 2 * (self.cost[a] + self.cost[b]), t.astype(np.int16))):
                break
        return np.flatnonzero(((self.mask & against) == 0) & ((self.mask & bit) != 0))

    def follow(self, a: int, b: int) -> int:
        """The row of ``a`` then ``b``, added whether or not it is known."""
        t = self.tables[a][self.tables[b].astype(np.int64)][None]
        rows = self.add(self.FOLLOW, np.array([a]), np.array([b]), np.array([self.cost[a] + self.cost[b]]), t)
        return int(rows[0]) if len(rows) else int(np.flatnonzero(self.key == self.ball.hash(t)[0])[-1])

    def compact(self, keep: np.ndarray) -> np.ndarray:
        """Forget every element but the ball's words and ``keep``, whose words are written out. Returns the new row of every old
        one (-1: forgotten)."""
        ball = len(self.ball)
        keep = np.unique(np.asarray(keep, dtype=np.int64))
        keep = keep[keep >= ball]
        words = [self.word(int(r)) for r in keep]
        rows = np.r_[np.arange(ball), keep]
        new = np.full(len(self), -1, dtype=np.int64)
        new[rows] = np.arange(len(rows))
        for name in ("tables", "cost", "op", "a", "b", "key", "mask", "spoils", "looks", "places"):
            setattr(self, name, getattr(self, name)[rows])
        self.given = words
        self.op[ball:], self.a[ball:], self.b[ball:] = self.GIVEN, np.arange(len(words)), -1
        return new

    def add_words(self, words: Sequence[tuple[int, ...]], tables: np.ndarray, cost: np.ndarray) -> np.ndarray:
        """Elements whose words were found elsewhere."""
        a = np.arange(len(self.given), len(self.given) + len(words))
        self.given += [tuple(int(m) for m in w) for w in words]
        return self.add(self.GIVEN, a, np.full(len(words), -1), np.asarray(cost, dtype=np.int64),
                        np.asarray(tables, dtype=np.int16))

    def repeat(self, rows: np.ndarray, points: np.ndarray, most: int = 60, keep: int = 4000) -> np.ndarray:
        """Each element repeated until every sticker of ``points`` is home again, where that leaves something else moved."""
        t = self.tables[rows].astype(np.int64)
        now, live, found = t.copy(), np.arange(len(rows)), []
        for times in range(2, most + 1):
            now = np.take_along_axis(now, t[live], axis=1)
            home = (now[:, points] == points).all(axis=1)
            moved = (now[home] != np.arange(t.shape[1])).any(axis=1)
            found.append((rows[live[home][moved]], np.full(int(moved.sum()), times), now[home][moved].astype(np.int16)))
            live, now = live[~home], now[~home]
            if not len(live):
                break
        a, times = np.concatenate([f[0] for f in found]), np.concatenate([f[1] for f in found])
        order = np.argsort(self.cost[a] * times, kind="stable")[:keep]
        return self.add(self.REPEAT, a[order], times[order], (self.cost[a] * times)[order],
                        np.concatenate([f[2] for f in found])[order])

    # -- reading it --------------------------------------------------------------------------------------------------
    def wrong(self, rows: np.ndarray, kind: int) -> np.ndarray:
        """(len(rows), slots) which places of a kind look wrong after each element, starting from solved."""
        p = self.kinds[kind].slots
        return (self.visible[self.tables[rows][:, p]] != self.visible[p][None]).any(axis=2)

    def keeps(self, fixed: Sequence[int]) -> np.ndarray:
        """Rows of the elements that leave the kinds ``fixed`` looking solved."""
        ok = (self.spoils & sum(1 << k for k in fixed)) == 0
        ok[0] = False
        return np.flatnonzero(ok)


def _runs(sorted_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and length of every run of equal values."""
    start = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    return start, np.diff(np.r_[start, len(sorted_keys)])


def pure_macros(pool: Pool, first: int = 100_000, second: int = 400, per_mask: int = 3000,
                log=None) -> dict[int, np.ndarray]:
    """For every kind, elements that move it alone, cheapest first: commutators of short words, then, for the kinds these miss,
    commutators of those commutators (and of words that agree on the other kinds) with short words."""
    K = len(pool.kinds)
    short = np.arange(1, min(second, len(pool.ball) - 1) + 1)
    level = pool.commute(np.arange(1, min(first, len(pool.ball) - 1) + 1), short, max_common=3, per_mask=per_mask)

    def alone() -> dict[int, np.ndarray]:
        out = {}
        for k in range(K):
            rows = np.flatnonzero(pool.mask == 1 << k)
            rows = rows[pool.wrong(rows, k).any(axis=1)] if len(rows) else rows
            out[k] = rows[np.argsort(pool.cost[rows], kind="stable")]
        return out

    def reached(rows: np.ndarray, k: int) -> bool:
        return len(rows) > 0 and bool(pool.wrong(rows, k).any(axis=0).all())

    have = alone()
    for _ in range(3):
        missing = [k for k in range(K) if not reached(have[k], k)]
        if log is not None:
            log(f"  {len(pool):,} elements; no macro alone for {len(missing)} of {K} kinds")
        if not missing:
            break
        bits = sum(1 << k for k in missing)
        useful = level[(pool.mask[level] & bits) != 0]
        moved = sum(pool.wrong(useful, k).sum(axis=1) for k in range(K)) if len(useful) else np.empty(0)
        useful = useful[np.lexsort((pool.cost[useful], moved))][:30_000]
        light = useful[np.argsort(pool.cost[useful] + 0, kind="stable")][:1200]
        level = pool.commute(useful, np.r_[short, light], max_common=2, per_mask=per_mask)
        if not len(level):
            break
        have = alone()
    return have


def _shorter(word: tuple[int, ...], inverse: Sequence[int]) -> tuple[int, ...]:
    """The word without neighbours that undo each other."""
    out: list[int] = []
    for m in word:
        if out and inverse[m] == out[-1]:
            out.pop()
        else:
            out.append(m)
    return tuple(out)


def stabiliser_words(pool: Pool, base: Sequence[int], free: np.ndarray, moves: np.ndarray, enough: Callable[[np.ndarray], bool],
                     want: int = 400, seconds: float = 40.0, seed: int = 0) -> np.ndarray:
    """Elements that hold every place of ``base``, with words, and move something of ``free``: Schreier's generators, by
    Minkwitz's method. For every base place and every place its sticker can get to, the cheapest known element that takes it
    there and holds the base places before is kept; an element followed by the inverses of these holds the whole base. Every
    element of the stabiliser is a product of such remainders. Words would double from place to place, so they are given up
    beyond a limit, which rises only while too little is found, and the known elements are combined again and again to find
    cheaper ones. ``enough`` tells whether elements (image form) generate all there is. Returns the pool rows. It takes
    ``seconds``, or up to five times as long while something is missing."""
    ball, price = pool.ball, [int(c) for c in pool.ball.move_cost]
    inverse = [int(ball.back((m,))[0]) for m in range(len(price))]
    rng = np.random.default_rng(seed)
    base = [int(b) for b in base]
    best: list[dict[int, tuple[int, np.ndarray, tuple[int, ...]]]] = [{} for _ in base]
    found: dict[bytes, tuple[int, np.ndarray, tuple[int, ...]]] = {}
    start, n = time.time(), ball.n
    limit = 60.0 * max(1, int(np.median(price)))

    def back(image: np.ndarray) -> np.ndarray:
        out = np.empty(n, dtype=np.int32)
        out[image] = np.arange(n, dtype=np.int32)
        return out

    def sift(image: np.ndarray, word: tuple[int, ...], level: int) -> None:
        for j in range(level, len(base)):
            b = base[j]
            x = int(image[b])
            if x == b:
                continue
            word = _shorter(word, inverse)
            cost = sum(price[m] for m in word)
            if cost > limit:
                return
            have = best[j].get(x)
            if have is None or cost < have[0]:
                best[j][x] = (cost, image, word)
                other = back(image)
                y = int(other[b])
                if y not in best[j] or cost < best[j][y][0]:
                    best[j][y] = (cost, other, ball.back(word))
                if have is None:
                    return
            image, word = back(have[1])[image], word + ball.back(have[2])
        if (image[free] != free).any():
            word = _shorter(word, inverse)
            cost = sum(price[m] for m in word)
            key = image.tobytes()
            if cost <= limit and (key not in found or cost < found[key][0]):
                found[key] = (cost, image, word)

    images = {int(r): back(pool.tables[r]) for r in moves}
    plain, last = min(len(ball) - 1, 20_000), 0
    turn, whole = 0, False
    while time.time() - start < (seconds if whole else 5 * seconds):
        turn += 1
        if turn == 1:                                            # the cheap words
            for r in range(1, plain + 1):
                sift(back(pool.tables[r]), ball.word(r), 0)
                if r % 256 == 0 and time.time() - start > seconds / 3:
                    break
        else:
            for _ in range(500):                                 # and words of all moves alike
                image, word = np.arange(n, dtype=np.int32), ()
                for r in rng.choice(moves, 2 + int(rng.integers(0, 12))):
                    image, word = images[int(r)][image], word + pool.word(int(r))
                sift(image, word, 0)
        for j in range(len(base)):                               # products of the known ones hold the places before, too
            known = sorted(best[j].values(), key=lambda e: e[0])
            pairs = [(e, f) for e in known[:12] for f in known[:12]]
            if len(known) > 12:
                pairs += [(known[int(i)], known[int(k)]) for i, k in rng.integers(0, len(known), (40, 2))]
            for e, f in pairs:
                sift(f[1][e[1]], e[2] + f[2], j)
            if time.time() - start > (seconds if whole else 5 * seconds):
                break
        whole = whole or bool(found) and enough(np.asarray([image for _, image, _ in found.values()]))
        if whole and len(found) >= want and turn >= 4:
            break
        if not whole and turn >= 3 or len(found) < 1.2 * last + 10:  # hardly anything new under this limit
            limit *= 1.5
        last = len(found)
    if not found:
        return np.empty(0, dtype=np.int64)
    some = sorted(found.values(), key=lambda e: e[0])
    if len(some) > 3000:
        some = some[:2500] + some[2500::max(1, len(some) // 500)]
    cost, image, word = zip(*some)
    return pool.add_words(word, np.argsort(np.asarray(image), axis=1), np.asarray(cost))
