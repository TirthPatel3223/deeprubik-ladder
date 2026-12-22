"""The kinds of piece of a permutation puzzle, described so that kinds of different puzzles can be compared.

``deeprubik.algebra.structure`` finds the orbits and pieces of one puzzle and names them by number, which says nothing about
another puzzle. Here a *kind* is one physical sort of piece (every sticker that travels with it, over however many orbits), and
its description uses only what the same kind has wherever it occurs:

    slots       how many places the kind has
    turns       in how many ways a piece can sit in one place (3 for a corner that twists, 1 for a wing)
    stickers    how many stickers a piece has, and on how many faces of the puzzle (3: a corner, 2: an edge, 1: a centre)
    alike       how many pieces look the same (the 4 centres of one colour); 1 when every piece is different
    group       the group on the kind alone, against the largest it could be (``turns^slots * slots!``)

**How the pieces are found.** Two stickers belong to one piece exactly when everything that holds the one in place also holds the
other. Random elements of a sticker's stabiliser come from random group elements divided by a transversal, so the common fixed
points of a few dozen of them are the piece: no search over pairs, and thousands of stickers are no problem.

**Tied kinds.** Two kinds are independent when the group on both is the product of the two groups, up to a small factor (a shared
parity). ``tied`` gives log2 of that factor; a large one means that solving one kind solves most of the other, so no ladder can
treat them as separate rungs.

Permutations are in image form: ``p[i]`` is where the sticker at position i goes.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from deeprubik.algebra.schreier import Chain, mixed


class RandomElements:
    """Random elements of a group, by product replacement."""

    def __init__(self, perms: np.ndarray, seed: int = 1, warm_up: int = 200) -> None:
        self.rng = np.random.default_rng(seed)
        perms = np.asarray(perms, dtype=np.int32)
        self.n = perms.shape[1]
        self.pool = [p.copy() for p in mixed(perms, self.rng)]
        while len(self.pool) < 12:
            self.pool.append(self.pool[self.rng.integers(len(self.pool))].copy())
        self.acc = np.arange(self.n, dtype=np.int32)
        for _ in range(warm_up + 4 * len(self.pool)):
            self.draw()

    def draw(self) -> np.ndarray:
        rng, pool = self.rng, self.pool
        i, j = rng.choice(len(pool), 2, replace=False)
        b = pool[j] if rng.random() < 0.5 else np.argsort(pool[j]).astype(np.int32)
        pool[i] = pool[i][b] if rng.random() < 0.5 else b[pool[i]]
        self.acc = pool[i][self.acc]
        return self.acc.copy()


def transversal(perms: np.ndarray, start: int) -> dict[int, np.ndarray]:
    """For every point of the orbit of ``start``, an element that takes ``start`` there."""
    out = {int(start): np.arange(perms.shape[1], dtype=np.int32)}
    queue = [int(start)]
    for x in queue:
        for g in perms:
            y = int(g[x])
            if y not in out:
                out[y] = g[out[x]]
                queue.append(y)
    return out


@dataclass
class Kind:
    index: int
    slots: np.ndarray            # (n, s) positions of every place, stickers in one order carried by the group
    turns: np.ndarray            # (t, s) the ways a piece sits in a place, as orders of its stickers; row 0 the identity
    alike: int                   # size of the largest set of pieces that look the same
    colours: int                 # how many different-looking pieces there are
    faces: int = 0               # faces of the puzzle a piece shows on (0: no geometry)
    log2_group: float = 0.0
    group: str = ""              # "S", "A" or the log2 of the slot group
    orbits: list[np.ndarray] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.slots)

    @property
    def t(self) -> int:
        return len(self.turns)

    @property
    def s(self) -> int:
        return self.slots.shape[1]

    @property
    def points(self) -> np.ndarray:
        return np.sort(self.slots.ravel())

    @property
    def visible_turns(self) -> int:
        return self._visible

    _visible: int = 1

    @property
    def log2_states(self) -> float:
        """log2 of how many arrangements of the kind look different, if every one of the group's can occur: the group order over
        the arrangements that look solved (the look-alikes permuted, invisible turns), up to a small parity factor."""
        return max(0.0, self.log2_group - self._log2_hidden)

    _log2_hidden: float = 0.0

    def describe(self) -> str:
        look = "" if self.alike == 1 else f" x{self.alike}"
        return f"{self.n}s{self.s}f{self.faces}t{self.t}{look} {self.group}"


def _slot_actions(kind_slots: np.ndarray, perms: np.ndarray, n: int) -> np.ndarray:
    where = np.full(n, -1)
    for i, row in enumerate(kind_slots):
        where[row] = i
    return where[perms[:, kind_slots[:, 0]]]


def slot_group(actions: np.ndarray) -> tuple[str, float]:
    """The name and log2 order of a group on slots."""
    n = actions.shape[1]
    if n == 1:
        return "1", 0.0
    order = Chain(actions).order
    full = math.factorial(n)
    name = "S" if order == full else "A" if 2 * order == full else f"2^{math.log2(order):.1f}"
    return name, math.log2(order)


def restrict(perms: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The action on some points that the group keeps together."""
    index = np.full(perms.shape[1], -1, dtype=np.int64)
    index[points] = np.arange(len(points))
    return index[perms[:, points]].astype(np.int32)


def find_kinds(perms: np.ndarray, visible: np.ndarray, normals: np.ndarray | None = None, samples: int = 40,
               seed: int = 1) -> list[Kind]:
    """The kinds of piece of the group ``perms`` (M, n) generates; ``visible[i]`` is the colour of the sticker whose place is i,
    ``normals[i]`` which way place i faces."""
    perms = np.asarray(perms, dtype=np.int32)
    n = perms.shape[1]
    moved = (perms != np.arange(n)).any(axis=0)
    draw = RandomElements(perms, seed)
    random = np.asarray([draw.draw() for _ in range(3 * samples)])[::3]
    orbit_of = np.full(n, -1)
    reps, trans, fixed = [], [], []
    for p in np.flatnonzero(moved):
        if orbit_of[p] >= 0:
            continue
        u = transversal(perms, int(p))
        orbit_of[list(u)] = len(reps)
        keep = moved.copy()
        for g in random:
            w = u[int(g[p])]
            keep &= g == w                               # w^-1 g fixes q exactly when g and w agree on q
        reps.append(int(p))
        trans.append(u)
        fixed.append(np.flatnonzero(keep))
    kinds: list[Kind] = []
    done: set[int] = set()
    for o in range(len(reps)):
        if o in done:
            continue
        mates = []
        for q in fixed[o]:
            k = int(orbit_of[q])
            # q is held by p's stabiliser; p by q's too exactly when the orbits have the same size
            if len(trans[k]) == len(trans[o]):
                mates.append(int(q))
        mates = np.asarray(mates)
        done |= {int(orbit_of[q]) for q in mates}
        index: dict[frozenset, int] = {}                 # the stickers' places -> slot
        slots: list[np.ndarray] = []
        images = [trans[o][x][mates] for x in sorted(trans[o])]
        for image in images:
            if index.setdefault(frozenset(image.tolist()), len(slots)) == len(slots):
                slots.append(image)
        slots_a = np.asarray(slots)
        home = index[frozenset(mates.tolist())]
        order = {int(q): i for i, q in enumerate(slots_a[home])}
        ways = np.asarray([[order[int(q)] for q in image] for image in images if index[frozenset(image.tolist())] == home])
        ways = ways[np.lexsort(ways.T[::-1])]
        first = next(i for i, w in enumerate(ways) if (w == np.arange(len(w))).all())
        ways = np.concatenate([ways[first:first + 1], np.delete(ways, first, axis=0)])
        looks: dict[tuple, int] = {}
        shown = visible[slots_a][:, ways]                # (n, t, s)
        distinct = 1
        for row in shown:
            patterns = {tuple(int(v) for v in r) for r in row}
            distinct = max(distinct, len(patterns))
            canon = min(patterns)
            looks[canon] = looks.get(canon, 0) + 1
        kind = Kind(len(kinds), slots_a, ways, max(looks.values()), len(looks))
        kind.orbits = [np.sort(np.asarray(list(trans[int(k)]))) for k in dict.fromkeys(orbit_of[mates].tolist())]
        kind._visible = distinct
        exchanges = sum(math.log2(math.factorial(c)) for c in looks.values())
        kind._log2_hidden = exchanges + len(slots_a) * math.log2(len(ways) / distinct)
        if normals is not None:
            kind.faces = len({tuple(np.round(normals[q], 2) + 0.0) for q in slots_a[home]})
        kind.group, _ = slot_group(_slot_actions(slots_a, perms, n))
        kind.log2_group = math.log2(Chain(restrict(perms, kind.orbits[0])).order)
        kinds.append(kind)
    return kinds


def tied(perms: np.ndarray, kinds: Sequence[Kind]) -> np.ndarray:
    """(K, K) log2 of how much smaller the group on two kinds is than the product of their groups."""
    out = np.zeros((len(kinds), len(kinds)))
    for a in range(len(kinds)):
        for b in range(a):
            points = np.sort(np.concatenate([kinds[a].orbits[0], kinds[b].orbits[0]]))
            joint = math.log2(Chain(restrict(perms, points)).order)
            out[a, b] = out[b, a] = round(kinds[a].log2_group + kinds[b].log2_group - joint, 2)
    return out
