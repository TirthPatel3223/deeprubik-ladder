"""One goal per puzzle, decided for a puzzle on sticker positions: lock a piece only where the moves can turn the whole puzzle.

The rule is the project's (``deeprubik.io.goal_lock``), here for any puzzle whose positions have frames. If a whole-puzzle
rotation is an element of the group, the rotated solved state is a second goal. One piece is then held still: a move that carries
it is followed by the rotation that brings it back, which in the hand means turning the rest of the puzzle the other way.

Exact: a rotation is looked up in the group, and a piece is locked only if every place the moves can bring it to is reached by
exactly one of the rotations found, so that every state has one rotated copy with the piece at home. Pieces that only ever move as
the whole puzzle does (the face centres of a Megaminx) are the frame of the puzzle, and holding them comes first. Some puzzles have no such
piece: a 3x3x2 turns as a whole only about its long axis, and its corners also change ends. They keep their few goals; turning the
two end layers against each other goes from one to the next, so aiming at one of them costs a couple of turns.
"""
from __future__ import annotations

import numpy as np

from deeprubik.algebra.kinds import find_kinds
from deeprubik.algebra.schreier import Chain, members


def rotations(frames: np.ndarray, tol: float = 2e-3) -> tuple[np.ndarray, np.ndarray]:
    """Every rotation about the centre that takes the positions onto each other: (R, 3, 3) matrices and (R, n) permutations in
    image form. The identity is first."""
    centres, normals = frames[:, :3], frames[:, 3:6]
    n = len(frames)
    size = float(np.linalg.norm(centres, axis=1).max())
    marks = np.concatenate([centres / size, normals], axis=1)
    # the rarest sort of position (distance and tilt) gives the fewest candidates
    sort = np.round(np.stack([np.linalg.norm(marks[:, :3], axis=1), (marks[:, :3] * marks[:, 3:]).sum(axis=1)], axis=1), 2)
    _, label, count = np.unique(sort, axis=0, return_inverse=True, return_counts=True)
    label = label.ravel()
    directions = marks[:, :3] / np.maximum(np.linalg.norm(marks[:, :3], axis=1, keepdims=True), 1e-9)
    ways = None
    for c in np.argsort(count, kind="stable"):
        some = np.unique(np.round(directions[label == c], 4), axis=0)
        some = some[np.linalg.norm(some, axis=1) > 0.5]
        if len(some) and np.linalg.norm(np.cross(some, some[0]), axis=1).max() > 1e-2:
            ways = some
            break
    if ways is None:
        return np.eye(3)[None], np.arange(n, dtype=np.int32)[None]
    a = ways[0]
    b = ways[int(np.argmax(np.linalg.norm(np.cross(ways, a), axis=1)))]

    def basis(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        w = np.cross(u, v)
        w = w / np.linalg.norm(w)
        return np.stack([u, np.cross(w, u), w], axis=1)

    home = basis(a, b)
    found, images = [np.eye(3)], [np.arange(n)]
    for u in ways:
        for v in ways[np.abs(ways @ u - a @ b) < 2e-3]:
            if np.linalg.norm(np.cross(u, v)) < 1e-2:
                continue
            r = basis(u, v) @ home.T
            if min(np.abs(r - x).max() for x in found) < 1e-2:
                continue
            moved = np.concatenate([marks[:, :3] @ r.T, marks[:, 3:] @ r.T], axis=1)
            d = np.abs(moved[:, None, :] - marks[None]).max(axis=2)
            image = d.argmin(axis=1)
            if d[np.arange(n), image].max() < tol and len(set(image.tolist())) == n:
                found.append(r)
                images.append(image)
    order = np.argsort([np.abs(r - np.eye(3)).max() for r in found], kind="stable")
    return np.asarray(found)[order], np.asarray(images, dtype=np.int32)[order]


def lock(perms: np.ndarray, visible: np.ndarray, frames: np.ndarray) -> dict | None:
    """How to hold one piece still, or None when no rotation of the puzzle can be reached by its moves.

    ``perms`` are the moves in image form. The answer has ``perms`` (every move followed by its rotation), ``rotation`` (which one,
    0 for none), ``images`` and ``matrices`` of the rotations, and ``slot``, the positions of the piece that is held."""
    matrices, images = rotations(frames)
    if len(images) < 2:
        return None
    chain = Chain(perms)
    inside = members(chain, images)
    if inside.sum() < 2:
        return None
    turns, matrices = images[inside], matrices[inside]
    kinds = find_kinds(perms, visible, frames[:, 3:6])
    best = None
    frame = next((k for k in kinds if abs(k.log2_group - np.log2(len(turns))) < 1e-6), None)
    if frame is not None:                                          # pieces that only ever turn with the puzzle: a frame to hold
        p = np.sort(frame.slots.ravel())
        back = {t[p].tobytes(): i for i, t in enumerate(turns)}
        if len(back) == len(turns) and all(g[p].tobytes() in back for g in perms):
            return _held(perms, np.asarray([back[g[p].tobytes()] for g in perms]), turns, matrices, p)
    for kind in kinds:
        p = int(kind.slots[0, 0])
        reach = {int(q) for orbit in kind.orbits if p in orbit for q in orbit}
        back = {int(t[p]): i for i, t in enumerate(turns)}
        if len(back) == len(turns) and set(back) == reach:
            rank = (kind.faces, kind.t, -kind.n)               # a corner before an edge before a centre
            if best is None or rank > best[0]:
                best = (rank, p, back, kind.slots[0])
    if best is None:
        return {"rotations": int(inside.sum()), "held": False}
    _, p, back, slot = best
    which = np.asarray([back[int(g[p])] for g in perms])
    return _held(perms, which, turns, matrices, slot)


def _held(perms: np.ndarray, which: np.ndarray, turns: np.ndarray, matrices: np.ndarray, slot: np.ndarray) -> dict:
    """Every move, then its rotation undone."""
    out = np.asarray([np.argsort(turns[k])[g] for k, g in zip(which, perms)], dtype=np.int32)
    return {"rotations": len(turns), "held": True, "perms": out, "rotation": which, "images": turns, "matrices": matrices,
            "slot": slot}
