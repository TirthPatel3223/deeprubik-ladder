"""What a puzzle's pieces cannot do on their own: parities and twist sums, worked out exactly.

For one kind of piece with n places and a group T of ways to sit in a place, every element has a *class*: the sign of its
permutation of the places, and the sum of its turns in T made commutative. The elements of class 0 are the *core*: even
permutations with twist sum 0. On nearly every puzzle the core of every kind is there in full, and independently of the other
kinds, so the group is known completely from the classes its moves have (``Classes.complete`` checks it by comparing group
orders).

Then questions about a rung of a ladder are questions about classes. The rung's actions reach everything the earlier rungs leave
exactly when they generate the core of the rung's pieces and their classes, together with those a look-alike hides (swapping two
pieces that look the same changes the sign and nothing that can be seen), are all the classes that the earlier rungs leave.

Classes live in a finite commutative group, given here as the integer vectors modulo some relations. A set of classes is the
lattice its vectors and the relations span, kept as an echelon basis (``Lattice``): orders, membership and "those that are 0 on
the kinds already solved" are read off the basis."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from deeprubik.algebra.kinds import Kind


class Lattice:
    """The integer combinations of some vectors, as an echelon basis: at most one row for every leading column."""

    def __init__(self, width: int, rows: Iterable[Sequence[int]] = ()) -> None:
        self.width = width
        self.rows: dict[int, list[int]] = {}
        for r in rows:
            self.add(r)

    def add(self, row: Sequence[int]) -> bool:
        """Add a vector; whether it was new."""
        row, new = [int(x) for x in row], False
        for c in range(self.width):
            if not row[c]:
                continue
            have = self.rows.get(c)
            if have is None:
                self.rows[c] = row if row[c] > 0 else [-x for x in row]
                return True
            while row[c]:                                        # Euclid on the two rows
                q = have[c] // row[c]
                have, row = row, [h - q * x for h, x in zip(have, row)]
                if row[c]:
                    new = True
            if have is not self.rows[c]:
                changed = have if have[c] > 0 else [-x for x in have]
                new = new or changed[c] != self.rows[c][c]
                self.rows[c] = changed
        return new

    def __contains__(self, row: Sequence[int]) -> bool:
        row = [int(x) for x in row]
        for c in range(self.width):
            if row[c]:
                have = self.rows.get(c)
                if have is None or row[c] % have[c]:
                    return False
                q = row[c] // have[c]
                row = [x - q * h for x, h in zip(row, have)]
        return True

    @property
    def index(self) -> int:
        """How many classes of vectors there are modulo the lattice (it must have full rank)."""
        return math.prod(self.rows[c][c] for c in range(self.width))

    def vanishing(self, first: int) -> list[list[int]]:
        """The combinations that are 0 in the first columns, without those columns: an echelon basis has them as its last rows."""
        return [r[first:] for c, r in sorted(self.rows.items()) if c >= first]


class KindClasses:
    """The classes of one kind: a sign, then the turns (one number for a cyclic T, else one for every element of T)."""

    def __init__(self, kind: Kind) -> None:
        self.kind = kind
        t, self.turn_of = kind.t, {tuple(w): i for i, w in enumerate(kind.turns.tolist())}
        mul = np.array([[self.turn_of[tuple(b[a].tolist())] for b in kind.turns] for a in kind.turns])   # a, then b
        self.vector = None
        if t == 1:
            self.vector, self.relations = np.zeros((1, 0), dtype=np.int64), []
        else:
            for g in range(1, t):
                x, power = g, [0, g]
                while x:
                    x = int(mul[x, g])
                    power.append(x)
                if len(power) - 1 == t:
                    self.vector = np.zeros((t, 1), dtype=np.int64)
                    self.vector[power[:-1], 0] = np.arange(t)
                    self.relations = [[t]]
                    break
        if self.vector is None:                                  # T is not cyclic: a number for every element, and T's products
            self.vector = np.eye(t, dtype=np.int64)
            self.relations = [(self.vector[a] + self.vector[b] - self.vector[mul[a, b]]).tolist()
                              for a in range(t) for b in range(t)]
        self.width = 1 + self.vector.shape[1]
        self.relations = [[2] + [0] * (self.width - 1)] + [[0] + r for r in self.relations]
        self.classes = Lattice(self.width, self.relations).index
        self.slot_of = {int(x): i for i, row in enumerate(kind.slots) for x in row}

    def core_log2(self, slots: int | None = None) -> float:
        """log2 of the number of elements of class 0 on so many places."""
        n = self.kind.n if slots is None else slots
        if n == 0:
            return 0.0
        turns = self.classes // 2                                # how many turn classes there are
        return (math.lgamma(n + 1) / math.log(2) - (1 if n > 1 else 0)) + n * math.log2(self.kind.t) - math.log2(turns)

    def of(self, image: np.ndarray) -> list[int]:
        """The class of an element in image form."""
        k = self.kind
        to = image[k.slots]
        where = np.array([self.slot_of[int(x)] for x in to[:, 0]])
        turn = np.zeros(self.width - 1, dtype=np.int64)
        if k.t > 1:
            place = np.empty(len(image), dtype=np.int64)
            place[k.slots] = np.arange(k.s)[None]                # position -> number within its slot
            for row in place[to]:
                turn += self.vector[self.turn_of[tuple(row.tolist())]]
        return [permutation_sign(where)] + turn.tolist()

    def hidden(self, look: np.ndarray, slots: Sequence[int] | None = None) -> list[list[int]]:
        """Classes of the elements nobody can see: ``look[p]`` is what the sticker whose home is p looks like."""
        k = self.kind
        shown = look[k.slots]                                    # (n, s)
        slots = range(k.n) if slots is None else slots
        out = {}
        first: dict[tuple, tuple[int, int]] = {}
        for j in slots:
            for a, w in enumerate(k.turns):
                pattern = tuple(shown[j][w].tolist())            # a piece looking like this may sit in slot j, turned by a
                if a and pattern == tuple(shown[j].tolist()):
                    v = [0] + self.vector[a].tolist()
                    out[tuple(v)] = v
        for j in slots:
            for a, w in enumerate(k.turns):
                first.setdefault((j, tuple(shown[j][w].tolist())), (j, a))
        homes: dict[tuple, int] = {}
        for j in slots:
            homes.setdefault(tuple(shown[j].tolist()), j)
        for pattern, i in homes.items():
            for j in slots:
                if j != i and (j, pattern) in first:             # i -> j by a, and j -> i by what undoes it: the turns cancel
                    v = [1] + [0] * (self.width - 1)
                    out[tuple(v)] = v
        return list(out.values())


def permutation_sign(p: np.ndarray) -> int:
    """0 for an even permutation, 1 for an odd one."""
    seen = np.zeros(len(p), dtype=bool)
    odd = 0
    for i in range(len(p)):
        if not seen[i]:
            j, size = i, 0
            while not seen[j]:
                seen[j] = True
                j, size = int(p[j]), size + 1
            odd ^= (size - 1) & 1
    return odd


class Classes:
    """The classes of all kinds of a puzzle together. ``perms`` are its moves in image form."""

    def __init__(self, perms: np.ndarray, kinds: Sequence[Kind]) -> None:
        self.kinds = [KindClasses(k) for k in kinds]
        self.vectors = [self.of(p, range(len(kinds))) for p in np.asarray(perms)]
        self.start = np.cumsum([0] + [k.width for k in self.kinds])

    def of(self, image: np.ndarray, kinds: Sequence[int]) -> list[int]:
        return [x for k in kinds for x in self.kinds[k].of(image)]

    def relations(self, kinds: Sequence[int], extra: dict[int, list[list[int]]] | None = None) -> list[list[int]]:
        """The relations of some kinds side by side; ``extra`` classes of a kind count as 0 too."""
        width, out, at = sum(self.kinds[k].width for k in kinds), [], 0
        for k in kinds:
            w = self.kinds[k].width
            for r in self.kinds[k].relations + (extra or {}).get(k, []):
                out.append([0] * at + list(r) + [0] * (width - at - w))
            at += w
        return out

    def pick(self, vector: Sequence[int], kinds: Sequence[int]) -> list[int]:
        return [x for k in kinds for x in vector[self.start[k]:self.start[k + 1]]]

    def log2_order(self, vectors: Iterable[Sequence[int]], kinds: Sequence[int]) -> float:
        """log2 of how many classes some vectors generate."""
        base = self.relations(kinds)
        width = sum(self.kinds[k].width for k in kinds)
        return math.log2(Lattice(width, base).index) - math.log2(Lattice(width, base + [list(v) for v in vectors]).index)

    def expected_log2(self, kinds: Sequence[int]) -> float:
        """log2 of the order of the group on some kinds, if every core is there in full."""
        return sum(self.kinds[k].core_log2() for k in kinds) + self.log2_order([self.pick(v, kinds) for v in self.vectors], kinds)

    def left_by(self, solved: Sequence[int], rung: Sequence[int], hidden: dict[int, list[list[int]]]) -> Lattice:
        """The classes on the kinds ``rung`` of the elements that leave the kinds ``solved`` looking solved, with the ``hidden``
        classes of the rung counted as 0. A kind may be in both (a part of it is solved): its classes then count with the rung."""
        solved = [k for k in solved if k not in rung]
        both = list(solved) + list(rung)
        rows = [self.pick(v, both) for v in self.vectors] + self.relations(both, hidden)
        head = sum(self.kinds[k].width for k in solved)
        width = sum(self.kinds[k].width for k in both)
        return Lattice(width - head, Lattice(width, rows).vanishing(head))
