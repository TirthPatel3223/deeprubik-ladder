"""The families of piece that puzzles share, and the one order in which every puzzle solves them.

A kind's family says how its pieces look and move, not which puzzle they are on:

    spin      one piece in one place: it can only turn (a gear on its axis, the held frame's centre)
    face      one face, every piece different and none turns         the six face centres that travel on a mixup
    block     four faces or more, and the place fixes the turn       side blocks of the Quantum cubes and of flat cuboids
    edge+     two faces, and the piece can flip                      3x3x3 edges
    wing      two faces, and the place fixes the turn                4x4x4 edges
    corner    three faces, and the place fixes the turn               corners of a flat cuboid
    centre    one face, several pieces alike                         4x4x4 centres, Skewby and Curvy Copter petals
    gear      one face, every piece different, and it turns
    corner+   three faces or more, and the piece can turn            3x3x3 corners

``TEMPLATE`` is the order. It was chosen over all puzzles at once: every order of the families was priced on 151 puzzles from
the real cost of macros that keep the earlier families solved (docs/shared_ladders.md). A puzzle without a family skips it, so
two puzzles that both have wings solve them at the same point, with the same pieces already in place around them."""
from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from deeprubik.algebra.kinds import Kind

TEMPLATE = ("spin", "face", "block", "edge+", "wing", "corner", "centre", "gear", "corner+")
# where the template's solutions are long, one of these is taken if it saves enough (deeprubik.ladder.shared.best_shared)
EXCEPTIONS = {"corners first": ("spin", "face", "block", "corner+", "edge+", "wing", "corner", "centre", "gear"),
              "centres first": ("spin", "face", "block", "centre", "gear", "corner", "edge+", "wing", "corner+")}
# a tied group is named after its first
MOST_FACED = ("corner+", "corner", "block", "edge+", "wing", "centre", "gear", "face", "spin")


def family(kind: Kind) -> str:
    """The family of one kind. Without sticker geometry the colours of a piece stand in for its faces."""
    return _family(kind.n, kind.t, kind.alike, kind.faces or 1)


def _family(n: int, t: int, alike: int, faces: int) -> str:
    if n == 1:
        return "spin"
    if faces >= 3:
        return "corner+" if t > 1 else "corner" if faces == 3 else "block"
    if faces == 2:
        return "edge+" if t > 1 else "wing"
    return "centre" if alike > 1 else "gear" if t > 1 else "face"


def families(kinds: Sequence[Kind], look: np.ndarray, tied: np.ndarray, limit: float = 4.0) -> tuple[list[str], list[int]]:
    """The family of every kind, and a number that kinds share when they cannot be solved apart (``tied`` is log2 of how much
    smaller the group on two kinds is than the product of their groups; above ``limit`` it is more than a shared parity)."""
    label = list(range(len(kinds)))
    for a in range(len(kinds)):
        for b in range(a):
            if tied[a, b] > limit and label[a] != label[b]:
                low, high = sorted((label[a], label[b]))
                label = [low if x == high else x for x in label]
    names = [_family(k.n, k.t, k.alike, k.faces or len(set(look[k.slots[0]].tolist()))) for k in kinds]
    for x in set(label):
        members = [i for i in range(len(kinds)) if label[i] == x]
        name = min((names[i] for i in members), key=MOST_FACED.index)
        for i in members:
            names[i] = name
    return names, label


@dataclass
class Part:
    """Some pieces of one kind: those whose home is in ``slots``."""
    kind: int
    slots: list[int]
    bits: float                  # log2 of how many ways they can be placed among the places still open


def looks(kind: Kind, look: np.ndarray) -> list[tuple]:
    """What the piece of every slot looks like, however it is turned."""
    return [min(tuple(look[row][w].tolist()) for w in kind.turns) for row in kind.slots]


def placements(kind: Kind, homes: Sequence[int], open_slots: int, same: Sequence[tuple]) -> float:
    """log2 of the number of ways to place the pieces ``homes`` in ``open_slots`` places."""
    count: dict[tuple, int] = {}
    for h in homes:
        count[same[h]] = count.get(same[h], 0) + 1
    alike = sum(math.lgamma(c + 1) for c in count.values())
    ways = math.lgamma(open_slots + 1) - math.lgamma(open_slots - len(homes) + 1) - alike
    return max(0.0, ways / math.log(2) + len(homes) * math.log2(kind.visible_turns))


def split(kind: Kind, look: np.ndarray, cap: float) -> list[Part]:
    """One kind as parts of at most ``cap`` bits, by colour: all pieces with the first colours, then the next ones."""
    same = looks(kind, look)
    whole = placements(kind, range(kind.n), kind.n, same)
    if whole <= cap:
        return [Part(kind.index, list(range(kind.n)), whole)]
    groups: dict[tuple, list[int]] = {}
    for i, s in enumerate(same):
        groups.setdefault(s, []).append(i)
    order = sorted(groups, key=lambda s: tuple(sorted(set(s))))
    homes = [groups[s] for s in order]
    ahead = np.cumsum([0] + [len(h) for h in homes]).tolist()

    @functools.cache
    def bits(i: int, j: int) -> float:                           # of the groups i .. j-1 once those before are placed
        return placements(kind, [h for g in homes[i:j] for h in g], kind.n - ahead[i], same)

    # the fewest parts that fit, and of those the most even ones
    best: list[tuple[int, float, int]] = [(0, 0.0, 0)]           # (parts, largest, start of the last part) for the first j groups
    for j in range(1, len(homes) + 1):
        best.append(min((best[i][0] + 1, max(best[i][1], bits(i, j)), i) for i in range(j) if bits(i, j) <= cap or i == j - 1))
    parts, j = [], len(homes)
    while j:
        i = best[j][2]
        parts.append(Part(kind.index, [h for g in homes[i:j] for h in g], bits(i, j)))
        j = i
    return parts[::-1]


@dataclass
class RungPlan:
    family: str
    parts: list[Part]

    @property
    def bits(self) -> float:
        return sum(p.bits for p in self.parts)

    @property
    def families(self) -> list[str]:
        """More than one where small rungs share an exact table."""
        return self.family.split("/")


def plan_rungs(kinds: Sequence[Kind], look: np.ndarray, names: Sequence[str], together: Sequence[int], first_cap: float = 64.0,
               cap: float = 80.0, template: Sequence[str] = TEMPLATE, alone: Sequence[float] | None = None,
               table: float = 0.0, kind_cap: float = 66.5) -> list[RungPlan]:
    """The rungs of one puzzle: family by family in the template's order, the kinds of a family together while they fit in
    ``cap`` bits (``first_cap`` for the first rung, whose actions are the puzzle's own moves). A kind of more than ``kind_cap``
    bits is split by colour into rungs of its own, wherever it comes: 24 wings are the same two rungs on every puzzle that has
    them.

    ``alone`` is what the cheapest macro costs that moves a kind and nothing else. Within a family the dearest kind goes first,
    while there is still freedom, and the one with cheap macros of its own last.

    Neighbouring rungs that fit in ``table`` bits together are one rung, "wing/corner": an exact table solves both in fewer moves,
    and as nothing is trained for it, nothing is lost that puzzles could share."""
    alone = [0.0] * len(kinds) if alone is None else list(alone)
    out: list[RungPlan] = []
    for name in template:
        clusters: dict[int, list[Kind]] = {}
        for k in kinds:
            if names[k.index] == name:
                clusters.setdefault(together[k.index], []).append(k)
        fresh = True                                             # a family starts a rung of its own
        for group in sorted(clusters.values(), key=lambda g: (-max(alone[k.index] for k in g), -max(k.log2_states for k in g),
                                                              g[0].index)):
            limit = cap if out else first_cap
            if len(group) > 1:                                   # tied kinds stay in one rung whatever they hold
                parts = [[Part(k.index, list(range(k.n)), placements(k, range(k.n), k.n, looks(k, look))) for k in group]]
            else:
                parts = [[p] for p in split(group[0], look, min(limit, kind_cap))]
                fresh |= len(parts) > 1
            for p in parts:
                bits = sum(x.bits for x in p)
                if not fresh and out[-1].bits + bits <= (cap if len(out) > 1 else first_cap):
                    out[-1].parts += p
                else:
                    out.append(RungPlan(name, list(p)))
                fresh = len(parts) > 1
    out = [r for r in out if r.bits > 1e-9]
    if len(out) > 1 and out[0].family == "spin" and out[0].bits < 4 and out[0].bits + out[1].bits <= first_cap:
        out[1].parts += out.pop(0).parts                         # one or two lone turns are no rung of their own
    joined = out[:1]
    for r in out[1:]:
        if joined[-1].bits + r.bits <= table:
            joined[-1].family += "/" + r.family if r.family not in joined[-1].families else ""
            joined[-1].parts += r.parts
        else:
            joined.append(r)
    return joined
