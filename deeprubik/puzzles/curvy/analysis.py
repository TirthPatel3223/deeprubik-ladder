"""Facts about a Curvy Copter export that published counts can be compared with (tests/test_curvy.py).

The published numbers are used only as test assertions; nothing here feeds the solver.

* ``rotation_permutations``: how each of the cube's 24 rotations permutes the positions, found from the
  exported sticker frames (centre, normal, in-plane direction) alone. A rotated frame that matches no
  position is a missing image (review item R13): reported, not an error.
* ``shape_orbits``: the shapes up to the 24 rotations (Matt Galla's count, mirror images apart).
* ``half_turn_group_order``: the order of the group the 12 half turns generate on the home positions.
"""
from __future__ import annotations

import numpy as np

from deeprubik.sim.partial import PartialPuzzle


def cube_rotations() -> list[np.ndarray]:
    """The 24 rotations of the cube as integer matrices, identity first."""
    rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    out = [np.eye(3, dtype=np.int64)]
    seen = {out[0].tobytes()}
    k = 0
    while k < len(out):
        for g in (rx, ry):
            h = g @ out[k]
            if h.tobytes() not in seen:
                seen.add(h.tobytes())
                out.append(h)
        k += 1
    assert len(out) == 24
    return out


def rotation_permutations(header: dict, tol: float = 1e-6) -> tuple[np.ndarray, dict]:
    """(24, N) array: position i goes to perm[g, i] under rotation g, or -1 if no position has the rotated
    frame. Matched by kind and by the full frame (centre, normal and tangent)."""
    from scipy.spatial import cKDTree

    pos = header["positions"]
    n = len(pos)
    kinds = np.array([p["kind"] for p in pos])
    frames = np.array([p["centre"] + p["normal"] + p["tangent"] for p in pos], dtype=np.float64)
    perms = np.full((24, n), -1, dtype=np.int64)
    missing: dict[str, int] = {}
    for kind in sorted(set(kinds)):
        ids = np.flatnonzero(kinds == kind)
        tree = cKDTree(frames[ids])
        for g, rot in enumerate(cube_rotations()):
            rotated = np.concatenate([frames[ids, 3 * c:3 * c + 3] @ rot.T for c in range(3)], axis=1)
            dist, j = tree.query(rotated, distance_upper_bound=tol)
            hit = np.isfinite(dist)
            perms[g, ids[hit]] = ids[j[hit]]
            if (~hit).any():
                missing[kind] = missing.get(kind, 0) + int((~hit).sum())
    for g in range(24):
        ok = perms[g] >= 0
        if len(np.unique(perms[g, ok])) != int(ok.sum()):
            raise ValueError(f"rotation {g}: two positions map to the same position")
    return perms, {"positions_without_rotated_image": missing}


def shape_orbits(puzzle: PartialPuzzle, perms: np.ndarray, batch: int = 100_000) -> dict:
    """Shapes up to rotation. Each rotation maps every shape's occupied positions; the image must be a
    shape of the graph (else it is counted as missing). Since the rotations form a group, the orbit of a
    shape is the set of its 24 images, so its least image id names the orbit."""
    g = puzzle.rule
    s_count = g.n_shapes
    least = np.arange(s_count, dtype=np.int64)
    missing = np.zeros(24, dtype=np.int64)
    examples: list[dict] = []
    stabiliser = np.zeros(s_count, dtype=np.int8)         # how many rotations fix the shape
    for r in range(24):
        for a in range(0, s_count, batch):
            keys = g.keys[a:a + batch]
            img = perms[r][keys]
            bad_pos = (img < 0).any(axis=1)
            ids = np.full(len(keys), -1, dtype=np.int64)
            good = ~bad_pos
            if good.any():
                ids[good] = g.find(np.sort(img[good], axis=1).astype(np.int32))
            lost = ids < 0
            missing[r] += int(lost.sum())
            if lost.any() and len(examples) < 10:
                examples.append({"rotation": r, "shape": int(a + np.flatnonzero(lost)[0]),
                                 "reason": "a position has no rotated image" if bad_pos[np.flatnonzero(lost)[0]]
                                 else "the rotated shape is not in the graph"})
            ok = ~lost
            least[a:a + batch][ok] = np.minimum(least[a:a + batch][ok], ids[ok])
            stabiliser[a:a + batch] += (ids == np.arange(a, a + len(keys))).astype(np.int8)
    orbits = int((least == np.arange(s_count)).sum()) if not missing.any() else None
    sizes = np.bincount(24 // np.maximum(stabiliser.astype(np.int64), 1), minlength=25)
    return {"orbits": orbits, "missing_images": int(missing.sum()), "missing_by_rotation": missing.tolist(),
            "examples": examples, "orbit_size_histogram": {int(k): int(v) for k, v in enumerate(sizes) if v}}


def half_turn_moves(puzzle: PartialPuzzle) -> list[int]:
    """The 12 half turns: the moves named by an edge alone (180°, their own inverse)."""
    out = [m for m, name in enumerate(puzzle.move_names) if "@" not in name]
    for m in out:
        if int(puzzle.inverse[m]) != m:
            raise ValueError(f"{puzzle.move_names[m]} is not its own inverse")
    return out


def half_turn_group_order(puzzle: PartialPuzzle) -> int:
    """Order of the group the half turns generate on the home positions (every sticker distinct)."""
    from sympy.combinatorics import Permutation, PermutationGroup

    home = puzzle.home_positions
    d = len(home)
    if not np.array_equal(home, np.arange(d)):
        raise ValueError("expected the home positions to be 0 .. D-1")
    gens = []
    for m in half_turn_moves(puzzle):
        img = puzzle.images[m, :d]
        if not ((img >= 0) & (img < d)).all():
            raise ValueError(f"{puzzle.move_names[m]} does not keep the home shape")
        gens.append(Permutation(img.tolist()))
    return int(PermutationGroup(gens).order())
