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
        joint = [[kinds[k].slots[pair[i]] for k, pair in unit.items()]
                 for i in range(len(next(iter(unit.values())))) if all(int(pair[i]) in places[k] for k, pair in unit.items())]
        # each kind's turns by themselves: together they are too many to go through (twelve kinds of four turns each)
        turns = [[np.asarray(w) for w in kinds[k].turns] for k in unit]
        seen: list[list[np.ndarray]] = []
        for a in joint:
            for part, ways in zip(a, turns):
                for w in ways[1:]:
                    if (look[part] == look[part[w]]).all():
                        g = np.arange(len(points))
                        g[at[part]] = at[part[w]]
                        out.append(g)
            for b in seen:
                fits = [next((w for w in ways if (look[x] == look[y[w]]).all()), None) for x, y, ways in zip(a, b, turns)]
                if all(w is not None for w in fits):
                    g = np.arange(len(points))
                    for x, y, w in zip(a, b, fits):
                        g[at[x]], g[at[y[w]]] = at[y[w]], at[x]
                    out.append(g)
                    break
            else:
                seen.append(a)
    return np.asarray(out, dtype=np.int32).reshape(-1, len(points))


def unseen_subgroup(images: np.ndarray, kinds: Sequence[Kind], look: np.ndarray, most: int = 1024) -> Chain | None:
    """K, the exchanges of look-alikes that the group of ``images`` contains, exactly. None: over ``most`` cosets.

    Two exchanges a, b are in one coset of K when a^-1 b lies in the group. The cosets are few, a few parities, and are found by
    going from one to the next with the generators of all exchanges. By Schreier's lemma the quotients a^-1 b met on the way
    generate K, and its order is that of all exchanges over the number of cosets."""
    n = images.shape[1]
    everywhere = {k: range(kind.n) for k, kind in enumerate(kinds)}
    everything = exchanges(kinds, find_units(kinds, images), look, np.arange(n), everywhere)
    home = np.arange(n, dtype=np.int32)
    if not len(everything):
        return Chain(home[None])
    group = Chain(images)
    back, todo, inside = home[None], [home], []                  # the inverses of one exchange per coset
    while todo:
        a = todo.pop()
        for swap in everything:
            new = swap[a]
            quotients = back[:, new]
            same = np.flatnonzero(members(group, quotients))
            if len(same):
                inside.append(quotients[same[0]].copy())      # not a view, which would keep them all
            elif len(back) == most:
                return None
            else:
                back = np.concatenate([back, np.argsort(new)[None].astype(np.int32)])
                todo.append(new)
    found = np.unique(np.asarray(inside, dtype=np.int32).reshape(-1, n), axis=0)
    part = Chain(found[:200] if len(found) else home[None])
    while len(out := found[~members(part, found)] if len(found) else found):
        part = Chain(np.concatenate([np.asarray(part.gens, dtype=np.int32).reshape(-1, n), out[:50]]))
    assert part.order * len(back) == Chain(everything).order
    return part
