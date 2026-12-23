"""Cubes and dodecahedral puzzles ("minxes") of any order n, all made by one rule, and the types their pieces come in.

A puzzle is a solid cut parallel to its faces: into n layers from face to face (a cube), or with n // 2 layers under every face
(kilominx n = 2, megaminx 3, master kilominx 4, gigaminx 5, teraminx 7, petaminx 9). A turn takes one layer: (face, depth), depth
1 outside. A cube of odd order also has middle layers, depth (n + 1) / 2.

A sticker lies on a face, at a depth from the two nearest sides. All pieces that the puzzle's rotations carry into each other are
one *orbit*, with exactly one piece per rotation (but for the corners and the edges, which have several stickers of one orbit). So
the places of every orbit of wings or centres have the same names, the rotations, on every orbit and at every order:

    wing      depths (1, b)          one orbit per inner layer b
    x         depths (a, a)          centres on the diagonal
    t         depths (a, middle)     centres on the middle line (odd orders)
    oblique   depths (a, b), a != b  centres off both; those with a < b and their mirror images are two orbits
"""
from __future__ import annotations

import functools
import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from deeprubik.sim.gather import GatherPuzzle

SHAPES = ("cube", "minx")
TYPES = ("corner", "edge", "wing", "x", "t", "oblique")
FACES = {"cube": "RLUDFB", "minx": "ABCDEFGHIJKL"}               # in the order of ``normals``; a minx has no names all agree on


@functools.cache
def normals(shape: str) -> np.ndarray:
    if shape == "cube":
        return np.array([s * np.eye(3)[i] for i in range(3) for s in (1, -1)])
    phi = (1 + 5**0.5) / 2
    out = np.array([np.roll((0, a, b * phi), i) for i in range(3) for a in (1, -1) for b in (1, -1)])
    return out / np.linalg.norm(out[0])


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Clockwise by ``angle``, seen from outside the face with normal ``axis``."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) - np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


@functools.cache
def rotations(shape: str) -> np.ndarray:
    """The rotations of the solid as permutations of its faces, the identity first: (24 or 60, faces)."""
    faces = normals(shape)
    turn = 4 if shape == "cube" else 5
    gens = [np.argmax(faces @ rotation(f, 2 * np.pi / turn) .T @ faces.T, axis=1) for f in faces]
    seen = {tuple(range(len(faces)))}
    todo = list(seen)
    for g in todo:
        for h in gens:
            new = tuple(int(h[x]) for x in g)
            if new not in seen:
                seen.add(new)
                todo.append(new)
    return np.array(sorted(seen, key=lambda g: (g != tuple(range(len(faces))), g)))


@dataclass(frozen=True)
class Orbit:
    """One orbit of stickers. ``depths`` are those from side A and side B of the base sticker; ``at[g]`` is the sticker the
    rotation g (a row of ``rotations``) carries the base sticker to."""
    type: str
    depths: tuple[int, int]
    mirrored: bool
    at: np.ndarray

    @property
    def name(self) -> str:
        return f"{self.type}{'' if self.type in ('corner', 'edge') else self.depths}{'*' if self.mirrored else ''}"


class Series:
    """The puzzle of one order: ``points[i]`` and ``face[i]`` of every sticker, ``orbits``, and ``turn(face, depth, times)``."""

    def __init__(self, shape: str, n: int) -> None:
        if shape not in SHAPES or n < 2:
            raise ValueError(f"no {shape} of order {n}")
        self.shape, self.n, self.inner = shape, n, n // 2
        self.faces = normals(shape)
        self.sides = 4 if shape == "cube" else 5
        self.middle = self.inner + 1 if n % 2 else None
        f, near = 0, self.faces @ self.faces[0]
        beside = np.flatnonzero(np.abs(near - np.partition(near, -2)[-2]) < 1e-9)
        a = int(beside[0])                                       # side A of face 0, and B: the next one clockwise
        b = int(np.argmax(self.faces @ rotation(self.faces[0], 2 * np.pi / self.sides).T @ self.faces.T, axis=1)[a])
        # the depths of an inner layer lie so near to the face that the other sides of a face are in no layer of the two
        self.height = {d: 1 - (d - 0.5) * (2 / n if shape == "cube" else 0.12 / self.inner) for d in range(1, self.inner + 2)}
        self.cut = 1 - np.arange(self.inner + 1) * (2 / n if shape == "cube" else 0.12 / self.inner)
        self.base = f, a, b
        points, face, orbits = [], [], []
        turns = rotations(shape)
        for kind, depths, mirrored in self._bases():
            at = []
            for g in turns:
                p = self._point(*((g[f], g[b], g[a]) if mirrored else (g[f], g[a], g[b])), *depths)
                same = [i for i, (q, h) in enumerate(zip(points, face)) if h == g[f] and np.abs(q - p).max() < 1e-7]
                at.append(same[0] if same else len(points))
                if not same:
                    points.append(p), face.append(int(g[f]))
            orbits.append(Orbit(kind, depths, mirrored, np.array(at)))
        self.points, self.face, self.orbits = np.array(points), np.array(face), orbits
        self.size = len(points)
        self._turns: dict[tuple[int, int, int], np.ndarray] = {}

    def _bases(self) -> list[tuple[str, tuple[int, int], bool]]:
        k, mid = self.inner, self.middle
        inner = range(2, k + 1)
        out = [("corner", (1, 1), False)] + ([("edge", (1, mid), False)] if mid else [])
        out += [("wing", (1, d), False) for d in inner] + [("wing", (1, d), True) for d in inner]       # the two stickers of each
        out += [("x", (d, d), False) for d in inner] + ([("t", (d, mid), False) for d in inner] if mid else [])
        return out + [("oblique", (d, e), m) for d, e in itertools.combinations(inner, 2) for m in (False, True)]

    def _point(self, f: int, a: int, b: int, da: int, db: int) -> np.ndarray:
        """The point of face f at depth da from side a and db from side b (the middle of the side for a middle layer)."""
        n = self.faces
        if self.shape == "minx" and db == self.middle:           # no layer: as far from one neighbour of a as from the other
            u = n[a] - (n[a] @ n[f]) * n[f]
            return n[f] + u * (self.height[da] - n[a] @ n[f]) / (u @ n[a])
        return np.linalg.solve(np.array([n[f], n[a], n[b]]), [1, self.height[da], self.height[db]])

    def layer(self, face: int, depth: int) -> np.ndarray:
        """Is this sticker in that layer? The stickers of the face itself are in the outer one."""
        h = self.points @ self.faces[face]
        lower = self.cut[depth] if depth <= self.inner else -self.cut[self.inner]
        return (h <= self.cut[depth - 1] + 1e-7) & (h > lower + 1e-7)

    def turn(self, face: int, depth: int, times: int = 1) -> np.ndarray:
        """The images of the stickers' places under a turn of one layer, clockwise."""
        key = face, depth, times % self.sides
        if key not in self._turns:
            self._turns[key] = self._turn(*key)
        return self._turns[key]

    def _turn(self, face: int, depth: int, times: int) -> np.ndarray:
        out = np.arange(self.size)
        if not times:
            return out
        r = rotation(self.faces[face], 2 * np.pi * times / self.sides)
        rows = np.flatnonzero(self.layer(face, depth))
        to = self.points[rows] @ r.T
        gone = self.faces[self.face[rows]] @ r.T
        gap = np.abs(to[:, None] - self.points[None, rows]).max(axis=2)
        gap += np.abs(gone[:, None] - self.faces[self.face[rows]][None]).max(axis=2)
        out[rows] = rows[gap.argmin(axis=1)]
        if gap.min(axis=1).max() > 1e-6 or len(set(out[rows])) != len(rows):
            raise ArithmeticError("a turn does not carry the stickers onto each other")
        return out

    def layers(self) -> list[tuple[int, int]]:
        """Every layer once. The middle layers of a cube have two names; the first of the two faces has it."""
        depths = list(range(1, self.inner + 1))
        out = [(f, d) for f in range(len(self.faces)) for d in depths]
        return out + ([(f, self.middle) for f in range(0, 6, 2)] if self.shape == "cube" and self.middle else [])

    def moves(self, depths: Sequence[int] | None = None) -> list[tuple[int, int, int]]:
        """(face, depth, direction) of every move: the layers of ``depths``, one step clockwise (1) or back (-1). The middle layer
        of a cube is left out: its turn is one of the whole puzzle and of all the other layers."""
        return [(f, d, s) for f in range(len(self.faces)) for d in depths or range(1, self.inner + 1) for s in (1, -1)]

    def move_name(self, face: int, depth: int, direction: int) -> str:
        return f"{depth if depth > 1 else ''}{FACES[self.shape][face]}{'' if direction > 0 else chr(39)}"

    def puzzle(self, orbits: Sequence[int] | None = None, depths: Sequence[int] | None = None) -> tuple[GatherPuzzle, np.ndarray]:
        """The puzzle, or what the layers of ``depths`` do to some of its orbits, and the sticker each of its coordinates is. The
        colour of a sticker is its face. Its coordinates are the orbits one after another, each in the order of the rotations."""
        chosen = self.orbits if orbits is None else [self.orbits[i] for i in orbits]
        stickers = np.array(list(dict.fromkeys(int(i) for o in chosen for i in o.at)))
        at = np.full(self.size, -1)
        at[stickers] = np.arange(len(stickers))
        moves = self.moves(depths)
        idx = np.array([at[self.turn(f, d, -s)[stickers]] for f, d, s in moves])       # where the sticker comes from
        name = f"{self.shape}-{self.n}"
        return GatherPuzzle(name=name, move_names=tuple(self.move_name(*m) for m in moves), idx=idx, add=np.zeros_like(idx),
                            modulus=np.full(len(stickers), 256), goal=self.face[stickers].astype(np.uint8),
                            inverse=np.arange(len(moves)) ^ 1), stickers
