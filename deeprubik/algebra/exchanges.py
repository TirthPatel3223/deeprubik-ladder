"""Pieces that look alike, exchanged unseen: which exchanges there are, and exactly how many of them a puzzle can do.

A state of a puzzle is what can be seen, an element of its group is where every piece went. Elements that differ by an exchange
of look-alikes are one state, so a puzzle of the group G has |G| / |K| states, K being the exchanges that lie in G. On puzzles
that tie their kinds of piece together (gears) an exchange that nobody sees may only be possible together with one that can be
seen, and what is left to do on the later pieces depends on it.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from deeprubik.algebra.kinds import Kind
from deeprubik.algebra.schreier import Chain, members


def _in_step(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """The way to pair two sets that move ((moves, n): where each one goes) so that every move keeps the pairs, or None."""
    for c in range(b.shape[1]):
        pair, todo = np.full(a.shape[1], -1), [0]
        pair[0] = c
        while todo:
            i = todo.pop()
            for i2, j2 in zip(a[:, i], b[:, pair[i]], strict=True):
                if pair[i2] < 0:
                    pair[i2] = j2
                    todo.append(int(i2))
        if len(np.unique(pair)) == len(pair) and (pair >= 0).all() and (pair[a] == b[:, pair]).all():
            return pair
    return None


def find_units(kinds: Sequence[Kind], images: np.ndarray) -> list[dict[int, np.ndarray]]:
    """Kinds whose pieces go in pairs (a gear and the centre it turns on): kind -> its slots, in one order for the unit."""
    step, units = [], []
    for kind in kinds:
        slot = np.full(images.shape[1], -1)
        slot[kind.slots] = np.arange(kind.n)[:, None]
        step.append(slot[images[:, kind.slots[:, 0]]])           # (moves, n): where each place's piece goes
    for k, kind in enumerate(kinds):
        for unit in units:
            first = next(iter(unit))
            pair = _in_step(step[first], step[k]) if kinds[first].n == kind.n else None
            if pair is not None:
                unit[k] = pair
                break
        else:
            units.append({k: np.arange(kind.n)})
    return units


def exchanges(kinds: Sequence[Kind], units: Sequence[dict[int, np.ndarray]], look: np.ndarray, points: np.ndarray,
              places: dict[int, Sequence[int]]) -> np.ndarray:
    """Generators of all that can be done on ``places`` (kind -> slots) without anybody seeing it, as permutations of ``points``
    (image form). The pieces of a unit are exchanged together."""
    at = np.full(len(look), -1, dtype=np.int64)
    at[points] = np.arange(len(points))
    out = []
    for unit in units:
        unit = {k: pair for k, pair in unit.items() if k in places}
        if not unit:
            continue
        joint = [np.concatenate([kinds[k].slots[pair[i]] for k, pair in unit.items()])
                 for i in range(len(next(iter(unit.values())))) if all(int(pair[i]) in places[k] for k, pair in unit.items())]
        turns, width = [np.empty(0, dtype=int)], 0
        for k in unit:
            turns = [np.r_[t, width + np.asarray(w)] for t in turns for w in kinds[k].turns]
            width += kinds[k].s
        seen: list[np.ndarray] = []
        for a in joint:
            for w in turns[1:]:
                if (look[a] == look[a[w]]).all():
                    g = np.arange(len(points))
                    g[at[a]] = at[a[w]]
                    out.append(g)
            for b in seen:
                w = next((w for w in turns if (look[a] == look[b[w]]).all()), None)
                if w is not None:
                    g = np.arange(len(points))
                    g[at[a]], g[at[b[w]]] = at[b[w]], at[a]
                    out.append(g)
                    break
            else:
                seen.append(a)
    return np.asarray(out, dtype=np.int32).reshape(-1, len(points))


def unseen_subgroup(images: np.ndarray, kinds: Sequence[Kind], look: np.ndarray, most: int = 100_000,
                    samples: int = 6000) -> Chain | None:
    """K, the exchanges of look-alikes that the group of ``images`` contains, exactly. None: too many cases (``most``).

    With H any part of K, every exchange is in one coset e H, and lies in the group with all of its coset. H is found by drawing,
    and the cosets that are left are gone through one by one."""
    n = images.shape[1]
    everywhere = {k: range(kind.n) for k, kind in enumerate(kinds)}
    everything = exchanges(kinds, find_units(kinds, images), look, np.arange(n), everywhere)
    home = np.arange(n, dtype=np.int32)
    if not len(everything):
        return Chain(home[None])
    group, all_of_them = Chain(images), Chain(everything)
    drawn = []
    for _ in range(samples):
        e, f = all_of_them.random_element(), all_of_them.random_element()
        drawn += [e, e[e], np.argsort(e)[np.argsort(f)][e][f]]   # commutators and squares are the likeliest to lie in it
    sub = np.asarray(drawn, dtype=np.int32)
    sub = sub[members(group, sub)]
    part = Chain(sub[:200] if len(sub) else home[None])
    while len(out := sub[~members(part, sub)] if len(sub) else sub):
        part = Chain(np.concatenate([np.asarray(part.gens, dtype=np.int32).reshape(-1, n), out[:50]]))
    if all_of_them.order // part.order > most:
        return None
    first = part.coset(home)
    seen, todo, more = {first.tobytes()}, [first], []
    while todo:
        e = todo.pop()
        for swap in everything:
            new = part.coset(swap[e])
            if new.tobytes() not in seen:
                seen.add(new.tobytes())
                todo.append(new)
                if group.contains(new):
                    more.append(new)
    if not more:
        return part
    whole = Chain(np.concatenate([np.asarray(part.gens, dtype=np.int32).reshape(-1, n), np.asarray(more, dtype=np.int32)]))
    assert whole.order == part.order * (len(more) + 1)
    return whole
