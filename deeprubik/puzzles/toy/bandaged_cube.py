"""A bandaged 2x2x2 cube, built as a 3D model in code: the test puzzle for compiling blocked moves.

Eight cubies of a 2x2x2 cube, with the DBL corner held fixed so that U, R and F (quarter turns each way) are
the moves, as on the toy puzzle of the Maltese tables. Two cubies, UFR and UBR, are glued into one 1x1x2
block. A turn is blocked whenever the block lies across its cut: F at the start, since the block has one
cubie in the front layer and one behind it. The model says so (``"blocking": "allowed"``), and
``deeprubik/io/geometry.py`` compiles it into a ``PartialPuzzle``: the block's possible places are the shapes.

Small enough to check by brute force: ``tests/test_groupoid.py`` enumerates every reachable state.
"""
from __future__ import annotations

import itertools

import numpy as np

from deeprubik.io.geometry import compile_bandaged_geometry, geometry_from_dict
from deeprubik.sim.partial import PartialPuzzle

FACES = ("U", "D", "F", "B", "R", "L")
_NORMAL = {"U": (0, 1, 0), "D": (0, -1, 0), "F": (0, 0, 1), "B": (0, 0, -1), "R": (1, 0, 0), "L": (-1, 0, 0)}
FUSED = ((1, 1, 1), (1, 1, -1))                   # UFR and UBR, as signs of (x, y, z)


def _rotation(axis: tuple[int, int, int], quarter_turns: int) -> np.ndarray:
    """Rotation by quarter_turns * 90 degrees about an axis, anticlockwise seen from its tip."""
    a = np.asarray(axis, dtype=np.float64)
    c, s = np.cos(quarter_turns * np.pi / 2), np.sin(quarter_turns * np.pi / 2)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    r = np.eye(3) + s * k + (1 - c) * (k @ k)
    return np.round(r).astype(np.float64)


def _cubie(signs: tuple[int, int, int]) -> tuple[list[list[float]], list[tuple[str, list[float]]]]:
    """A unit cubie in the octant of ``signs``: its vertices, and a sticker on each of its three outer faces."""
    centre = 0.5 * np.asarray(signs, dtype=np.float64)
    vertices = [list(centre + 0.5 * np.asarray(d)) for d in itertools.product((-1, 1), repeat=3)]
    stickers = []
    for k in range(3):
        n = [0, 0, 0]
        n[k] = signs[k]
        face = next(f for f, v in _NORMAL.items() if v == tuple(n))
        stickers.append((face, list(centre + 0.5 * np.asarray(n, dtype=np.float64))))
    return vertices, stickers


def bandaged_2x2_geometry() -> dict:
    """The model as ``puzzle-geometry/1`` data."""
    pieces, stickers = [], []
    groups = [list(FUSED)] + [[s] for s in itertools.product((1, -1), repeat=3) if s not in FUSED]
    for p, cubies in enumerate(groups):
        verts: list[list[float]] = []
        for c in cubies:
            v, st = _cubie(c)
            verts += v
            for face, centre in st:
                stickers.append({"piece": p, "colour": FACES.index(face), "centre": centre,
                                 "normal": list(map(float, _NORMAL[face]))})
        unique = np.unique(np.round(np.asarray(verts), 9), axis=0)
        pieces.append({"centroid": list(unique.mean(axis=0)), "vertices": unique.tolist()})
    moves = []
    for face, axis in (("U", (0, 1, 0)), ("R", (1, 0, 0)), ("F", (0, 0, 1))):
        for name, inverse, turns in ((face, face + "'", -1), (face + "'", face, 1)):   # clockwise seen from outside
            moves.append({"name": name, "inverse": inverse, "rotation": _rotation(axis, turns).tolist(), "order": 4,
                          "region": {"normal": list(map(float, axis)), "offset": 0.0}})
    return {"format": "puzzle-geometry/1", "name": "bandaged_2x2", "title": "Bandaged 2x2x2 (UFR+UBR fused)",
            "blocking": "allowed", "colours": [{"face": f} for f in FACES], "pieces": pieces,
            "stickers": stickers, "moves": moves}


def build_bandaged_2x2() -> PartialPuzzle:
    return compile_bandaged_geometry(geometry_from_dict(bandaged_2x2_geometry()))[0]
