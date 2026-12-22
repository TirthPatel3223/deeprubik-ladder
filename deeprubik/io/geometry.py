"""Compile a puzzle's 3D model into a GatherPuzzle.

A 3D model describes a puzzle by its geometry: every sticker is a frame in space (its centre and its
outward normal), and every move turns the pieces inside a region {x : n·x > d} by a rotation. Starting
from the stickers of the solved puzzle and applying every move to every frame inside its region until
no new frame appears gives the finite set of *positions* a sticker can ever occupy. Each move is then
a permutation of the positions, i.e. a gather table, and the state is the colour at each position
(``empty`` where no sticker is). Nothing about the geometry is needed after this: the solver runs on
the tables like it does on the hand-made Maltese ones.

Two details matter:

* A position is the centre *and* the normal. On the Tangram Cube Extreme twelve pairs of positions share
  a centre and differ only in their normal (a sticker turned 60° lands where another piece's sticker
  sits, tilted). With centres alone a move would not be a permutation.
* Applying a move to single positions (rather than to whole pieces) is only right if a move never cuts
  a piece: every piece in every pose it can reach must lie on one side of every move's boundary. That is
  what makes the puzzle a permutation group (doctrinaire, every move always legal). It is checked here
  from the pieces' vertices before anything else, and a model that fails it (a jumbling or bandaged
  puzzle, where a turn can be blocked) is refused with GeometryError.

The input is the JSON written by an exporter next to the 3D model (for the Tangram Cube:
``tools/export/geometry.gen.ts`` in the Cube_Modeling project), format ``puzzle-geometry/1``. It also
carries check walks played on the model's own engine; the compiled tables must reproduce them.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deeprubik.sim.gather import GatherPuzzle

FORMAT = "puzzle-geometry/1"
COLOUR_MODULUS = 256              # colours are only moved, never incremented


class GeometryError(ValueError):
    """The model cannot be compiled into permutations, or the tables disagree with the model."""


@dataclass(frozen=True)
class Placement:
    """Where a puzzle's coordinates are in space, for the networks that read geometry (``deeprubik.tokens``). Every part may be
    missing."""
    frames: np.ndarray | None = None              # (D, 6) centre and outward normal of each coordinate
    empty: int | None = None                      # visible value of a position with no sticker
    axes: dict[str, np.ndarray] | None = None     # move name -> its rotation axis, right-hand rule; none for other moves


def rotation_axis(rotation: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The axis of a move of a 3D model by the right-hand rule: its region turns by a positive angle about it.
    The axis lies along the region's normal; a half turn has no sense, and gets the normal itself."""
    r = np.asarray(rotation, dtype=float)
    n = np.asarray(normal, dtype=float)
    n = n / max(np.linalg.norm(n), 1e-12)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])      # 2 sin(angle) * axis
    s = float(w @ n)
    return n if abs(s) < 1e-9 else n * np.sign(s)


def rigid_axes(puzzle: GatherPuzzle, centres: np.ndarray, tol: float = 1e-4) -> dict[str, np.ndarray]:
    """Move name -> rotation axis (right-hand rule), for every move of a tables puzzle that is a rigid rotation of
    the positions it moves about the centre. The rotation is fitted to where each moved position's content goes
    (Kabsch); a move it does not fit to within ``tol`` of the puzzle's radius gets no axis. David's Gear's U, F and L
    are rigid turns; its G twists every corner about its own diagonal and turns the centres, so it has none."""
    centres = np.asarray(centres, dtype=float)
    big = float(np.linalg.norm(centres, axis=1).max()) or 1.0
    out: dict[str, np.ndarray] = {}
    for m, name in enumerate(puzzle.move_names):
        idx = np.asarray(puzzle.idx[m])
        moved = np.flatnonzero(idx != np.arange(len(idx)))
        if len(moved) < 3:
            continue
        p, q = centres[idx[moved]], centres[moved]                 # the content at idx[i] goes to position i
        u, _s, vt = np.linalg.svd(p.T @ q)
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1] *= -1
            r = vt.T @ u.T
        if float(np.linalg.norm(p @ r.T - q, axis=1).max()) > tol * big:
            continue
        out[name] = rotation_axis(r, q.mean(0))
    return out


@dataclass(frozen=True)
class Move3D:
    name: str
    inverse: str
    rotation: np.ndarray          # (3, 3), acts on column vectors
    normal: np.ndarray            # (3,) unit normal of the region the move turns
    offset: float                 # the region is {x : normal·x > offset}
    order: int

    def inside(self, points: np.ndarray) -> np.ndarray:
        return points @ self.normal > self.offset


@dataclass(frozen=True)
class Geometry:
    name: str
    title: str
    colours: tuple[str, ...]                 # colour id -> name (the cube face it belongs to)
    sticker_piece: np.ndarray                # (S,) piece each sticker belongs to
    sticker_colour: np.ndarray               # (S,) colour id
    sticker_centre: np.ndarray               # (S, 3)
    sticker_normal: np.ndarray               # (S, 3)
    sticker_polygon: tuple[np.ndarray, ...]  # outline of each sticker (for descriptions only)
    piece_centroid: np.ndarray               # (P, 3)
    piece_vertices: tuple[np.ndarray, ...]
    moves: tuple[Move3D, ...]
    checks: tuple[tuple[tuple[str, ...], np.ndarray], ...]   # (move names, (P, 3, 3) piece orientations after them)
    source: dict
    blocking: bool = False                   # the model says its moves can be blocked ("blocking": "allowed")

    @property
    def n_pieces(self) -> int:
        return len(self.piece_centroid)

    @property
    def n_stickers(self) -> int:
        return len(self.sticker_colour)

    def move_index(self, name: str) -> int:
        for i, m in enumerate(self.moves):
            if m.name == name:
                return i
        raise KeyError(f"no move named {name!r}")

    def axes(self) -> dict[str, np.ndarray]:
        """Move name -> rotation axis (``rotation_axis``)."""
        return {m.name: rotation_axis(m.rotation, m.normal) for m in self.moves}


def load_geometry(path: str | Path) -> Geometry:
    return geometry_from_dict(json.loads(Path(path).read_text()), origin=str(path))


def geometry_from_dict(data: dict, origin: str = "the model") -> Geometry:
    """A ``puzzle-geometry/1`` model given as parsed JSON."""
    if data.get("format") != FORMAT:
        raise GeometryError(f"{origin}: expected format {FORMAT!r}, found {data.get('format')!r}")
    stickers = data["stickers"]
    moves = []
    for m in data["moves"]:
        n = np.asarray(m["region"]["normal"], dtype=np.float64)
        moves.append(Move3D(name=m["name"], inverse=m["inverse"], rotation=np.asarray(m["rotation"], dtype=np.float64),
                            normal=n, offset=float(m["region"]["offset"]), order=int(m["order"])))
    return Geometry(
        name=data["name"],
        title=data.get("title", data["name"]),
        colours=tuple(c["face"] for c in data["colours"]),
        sticker_piece=np.array([s["piece"] for s in stickers], dtype=np.int64),
        sticker_colour=np.array([s["colour"] for s in stickers], dtype=np.int64),
        sticker_centre=np.array([s["centre"] for s in stickers], dtype=np.float64),
        sticker_normal=np.array([s["normal"] for s in stickers], dtype=np.float64),
        sticker_polygon=tuple(np.asarray(s.get("polygon", []), dtype=np.float64) for s in stickers),
        piece_centroid=np.array([p["centroid"] for p in data["pieces"]], dtype=np.float64),
        piece_vertices=tuple(np.asarray(p["vertices"], dtype=np.float64) for p in data["pieces"]),
        moves=tuple(moves),
        checks=tuple((tuple(c["moves"]), np.asarray(c["orientation"], dtype=np.float64)) for c in data.get("checks", [])),
        source=data.get("source", {}),
        blocking=data.get("blocking") == "allowed",
    )


# -- the compiled puzzle ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CompiledGeometry:
    geometry: Geometry
    puzzle: GatherPuzzle
    frames: np.ndarray            # (N, 6) centre and normal of every position
    home_sticker: np.ndarray      # (N,) sticker at the position when solved, -1 if none
    empty: int                    # colour value of a position no sticker covers
    report: dict                  # what was checked, and the margins found

    def placement(self) -> Placement:
        return Placement(self.frames, int(self.empty), self.geometry.axes())

    def describe(self) -> str:
        r = self.report
        return (f"{self.geometry.title}: {r['pieces']} pieces, {r['stickers']} stickers, {r['positions']} positions "
                f"({r['stickers']} occupied when solved), {r['orientations']} piece orientations; every move legal in "
                f"every state; positions >= {r['boundary_margin']:.3f} from any move boundary and >= {r['separation']:.3f} "
                f"apart; {r['centre_collisions']} pairs of positions share a centre; tables agree with "
                f"{r['model_walks']} walks on the model and {r['pose_walks']} walks of the piece-pose engine")


class _FrameStore:
    """Positions found so far, matched with a tolerance (positions are far apart compared with it)."""

    def __init__(self, tol: float) -> None:
        self.tol = tol
        self.rows: list[np.ndarray] = []
        self._arr = np.empty((0, 6))

    def find(self, frame: np.ndarray) -> int:
        if len(self._arr) != len(self.rows):
            self._arr = np.array(self.rows)
        if not len(self._arr):
            return -1
        hit = np.flatnonzero(np.abs(self._arr - frame).max(axis=1) < self.tol)
        return int(hit[0]) if len(hit) else -1

    def add(self, frame: np.ndarray) -> int:
        self.rows.append(np.asarray(frame, dtype=np.float64))
        return len(self.rows) - 1


def _turn(frames: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Rotate (k, 6) frames: centre and normal."""
    return np.concatenate([frames[:, :3] @ rotation.T, frames[:, 3:] @ rotation.T], axis=1)


def _check_moves(geom: Geometry, tol: float) -> None:
    names = [m.name for m in geom.moves]
    if len(set(names)) != len(names):
        raise GeometryError("move names are not unique")
    for m in geom.moves:
        r = m.rotation
        if not (np.allclose(r @ r.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(r) - 1) < 1e-9):
            raise GeometryError(f"move {m.name}: not a rotation matrix")
        if not np.allclose(r @ m.normal, m.normal, atol=1e-9):
            raise GeometryError(f"move {m.name}: the rotation does not keep its own region in place")
        if m.inverse not in names:
            raise GeometryError(f"move {m.name}: inverse {m.inverse!r} is not a move")
        inv = geom.moves[geom.move_index(m.inverse)]
        if not np.allclose(inv.rotation @ r, np.eye(3), atol=1e-9) or not np.allclose(inv.normal, m.normal, atol=tol) \
                or abs(inv.offset - m.offset) > tol:
            raise GeometryError(f"move {m.name}: {m.inverse} does not undo it")
        if not np.allclose(np.linalg.matrix_power(r, m.order), np.eye(3), atol=1e-9):
            raise GeometryError(f"move {m.name}: the rotation does not have order {m.order}")


def reachable_poses(geom: Geometry, tol: float = 1e-7) -> tuple[list[np.ndarray], list[list[int]]]:
    """Every orientation each piece can reach (a piece moves when its centroid is in a move's region,
    as in the model's engine). Returns the distinct orientation matrices and, per piece, their indices."""
    mats: list[np.ndarray] = [np.eye(3)]

    def intern(m: np.ndarray) -> int:
        for i, e in enumerate(mats):
            if np.abs(e - m).max() < tol:
                return i
        mats.append(m)
        return len(mats) - 1

    per_piece: list[list[int]] = []
    for p in range(geom.n_pieces):
        seen = {0}
        stack = [0]
        while stack:
            g = stack.pop()
            c = mats[g] @ geom.piece_centroid[p]
            for mv in geom.moves:
                if c @ mv.normal > mv.offset:
                    h = intern(mv.rotation @ mats[g])
                    if h not in seen:
                        seen.add(h)
                        stack.append(h)
        per_piece.append(sorted(seen))
    return mats, per_piece


def _check_legal(geom: Geometry, mats: list[np.ndarray], poses: list[list[int]], tol: float) -> None:
    """No piece, in any pose it can reach, crosses the boundary of any move's region."""
    bad = []
    for p, verts in enumerate(geom.piece_vertices):
        for g in poses[p]:
            world = verts @ mats[g].T
            for mv in geom.moves:
                s = world @ mv.normal - mv.offset
                if s.min() < -tol and s.max() > tol:
                    bad.append((p, g, mv.name))
    if bad:
        raise GeometryError(
            f"{len(bad)} (piece, pose, move) combinations where a move would cut a piece, e.g. {bad[:5]}: "
            "this puzzle jumbles or is bandaged, so its moves are not permutations of positions")


def _replay(images: np.ndarray, moves: Sequence[int], n: int) -> np.ndarray:
    """Position of every label after a sequence of moves (labels start at their own positions)."""
    where = np.arange(n)
    for m in moves:
        where = images[m][where]
    return where


def compile_geometry(geom: Geometry, tol: float = 1e-7, pose_walks: int = 50, seed: int = 0) -> CompiledGeometry:
    """Compile a 3D model into a GatherPuzzle, with every check described in the module docstring."""
    _check_moves(geom, tol)
    mats, poses = reachable_poses(geom, tol)
    _check_legal(geom, mats, poses, tol)

    # positions: closure of the sticker frames under the moves (breadth first, deterministic order)
    store = _FrameStore(tol)
    home = np.concatenate([geom.sticker_centre, geom.sticker_normal], axis=1)
    for f in home:
        if store.find(f) >= 0:
            raise GeometryError("two stickers of the solved puzzle have the same centre and normal")
        store.add(f)
    pending = list(range(len(home)))
    while pending:
        rows = np.array(pending)
        pending = []
        frames = np.array(store.rows)
        for mv in geom.moves:
            sel = rows[mv.inside(frames[rows, :3])]
            for f in _turn(frames[sel], mv.rotation):
                if store.find(f) < 0:
                    pending.append(store.add(f))
    frames = np.array(store.rows)
    n = len(frames)

    # every position must be clearly inside or outside every region
    margins = np.abs(np.stack([frames[:, :3] @ mv.normal - mv.offset for mv in geom.moves]))
    if margins.min() < 1e3 * tol:
        m, k = np.unravel_index(int(margins.argmin()), margins.shape)
        raise GeometryError(f"position {k} lies on the boundary of move {geom.moves[m].name}")
    dist = np.abs(frames[:, None, :] - frames[None, :, :]).max(axis=-1)
    np.fill_diagonal(dist, np.inf)
    if dist.min() < 1e3 * tol:
        raise GeometryError("two positions are too close to tell apart reliably")
    centre_dist = np.abs(frames[:, None, :3] - frames[None, :, :3]).max(axis=-1)
    np.fill_diagonal(centre_dist, np.inf)

    # each move as a permutation of the positions: images[m, i] = where the content of i goes
    images = np.tile(np.arange(n), (len(geom.moves), 1))
    for mi, mv in enumerate(geom.moves):
        sel = np.flatnonzero(mv.inside(frames[:, :3]))
        for i, f in zip(sel, _turn(frames[sel], mv.rotation)):
            images[mi, i] = store.find(f)
        if (images[mi] < 0).any() or len(set(images[mi].tolist())) != n:
            raise GeometryError(f"move {mv.name} is not a permutation of the positions")
        power = np.arange(n)
        for _ in range(mv.order):
            power = images[mi][power]
        if not np.array_equal(power, np.arange(n)):
            raise GeometryError(f"move {mv.name} does not have order {mv.order} on the positions")
    for mi, mv in enumerate(geom.moves):
        if not np.array_equal(images[geom.move_index(mv.inverse)][images[mi]], np.arange(n)):
            raise GeometryError(f"move {mv.inverse} does not undo {mv.name} on the positions")

    def expected_positions(orient: np.ndarray) -> np.ndarray:
        """Where each sticker is when piece p has orientation orient[p]."""
        out = np.empty(geom.n_stickers, dtype=np.int64)
        for s in range(geom.n_stickers):
            g = orient[geom.sticker_piece[s]]
            out[s] = store.find(np.concatenate([g @ geom.sticker_centre[s], g @ geom.sticker_normal[s]]))
        return out

    # the tables against the model's own walks
    for k, (names, orient) in enumerate(geom.checks):
        where = _replay(images, [geom.move_index(x) for x in names], n)
        if not np.array_equal(where[:geom.n_stickers], expected_positions(orient)):
            raise GeometryError(f"check walk {k} of the model ends in a different state than the compiled tables")

    # the tables against a piece-pose engine (whole pieces move when their centroid is in a region)
    rng = np.random.default_rng(seed)
    for _ in range(pose_walks):
        word = rng.integers(0, len(geom.moves), size=80).tolist()
        orient = np.tile(np.eye(3), (geom.n_pieces, 1, 1))
        for m in word:
            mv = geom.moves[m]
            inside = mv.inside(np.einsum("pij,pj->pi", orient, geom.piece_centroid))
            orient[inside] = mv.rotation @ orient[inside]
        if not np.array_equal(_replay(images, word, n)[:geom.n_stickers], expected_positions(orient)):
            raise GeometryError("the position tables disagree with moving whole pieces")

    empty = len(geom.colours)
    goal = np.full(n, empty, dtype=np.uint8)
    goal[:geom.n_stickers] = geom.sticker_colour
    idx = np.empty(images.shape, dtype=np.intp)
    for mi in range(len(geom.moves)):
        idx[mi, images[mi]] = np.arange(n)                  # position images[i] receives what was at i
    puzzle = GatherPuzzle(
        name=geom.name,
        move_names=tuple(m.name for m in geom.moves),
        idx=idx,
        add=np.zeros(images.shape, dtype=np.int16),
        modulus=np.full(n, COLOUR_MODULUS, dtype=np.int16),
        goal=goal,
        inverse=np.array([geom.move_index(m.inverse) for m in geom.moves], dtype=np.intp),
    )
    home_sticker = np.full(n, -1, dtype=np.int64)
    home_sticker[:geom.n_stickers] = np.arange(geom.n_stickers)
    report = dict(
        pieces=geom.n_pieces, stickers=geom.n_stickers, positions=n, orientations=len(mats),
        poses_per_piece=[len(p) for p in poses],
        boundary_margin=float(margins.min()), separation=float(dist.min()),
        centre_collisions=int((centre_dist < 1e3 * tol).sum() // 2),
        model_walks=len(geom.checks), pose_walks=pose_walks,
    )
    return CompiledGeometry(geometry=geom, puzzle=puzzle, frames=frames, home_sticker=home_sticker,
                            empty=empty, report=report)


# -- models whose moves can be blocked (bandaged cubes and other half-space puzzles) ---------------------------------

def _rotation_group(geom: Geometry, tol: float, limit: int = 10_000) -> list[np.ndarray]:
    """Every product of the moves' rotations. Finite for cube-like puzzles; refused if it grows past
    ``limit`` (a jumbling puzzle's turns generate an infinite group, and need their own exporter)."""
    found = [np.eye(3)]
    frontier = [np.eye(3)]
    while frontier:
        nxt = []
        for g in frontier:
            for mv in geom.moves:
                h = mv.rotation @ g
                if not any(np.abs(h - e).max() < tol for e in found):
                    found.append(h)
                    nxt.append(h)
                    if len(found) > limit:
                        raise GeometryError(f"the moves' rotations generate more than {limit} rotations: this "
                                            "compiler is for puzzles whose turns form a finite group")
        frontier = nxt
    return found


def _vertex_key(vertices: np.ndarray, quantum: float = 1e-6) -> bytes:
    """A point set as exact bytes: coordinates rounded to ``quantum``, rows sorted."""
    q = np.round(np.asarray(vertices) / quantum).astype(np.int64)
    q = np.unique(q, axis=0)
    return q.tobytes()


def compile_bandaged_geometry(geom: Geometry, tol: float = 1e-7, max_shapes: int = 2_000_000, pose_walks: int = 50,
                              seed: int = 0):
    """Compile a half-space 3D model whose moves can be blocked into a ``PartialPuzzle``.

    The model must say so (``"blocking": "allowed"``). A *placement* is a kind of piece (pieces that one of
    the moves' rotations carries onto each other) at a set of world vertices. A move is legal when no
    occupied placement crosses its cut (the vertex test of ``_check_legal``, here recorded rather than
    refused), and it turns the placements inside its region. A breadth-first search over the sets of occupied
    placements, by legal moves only, gives every reachable shape. A position is a (placement, sticker frame):
    a fused block's sticker and a loose cubie's can sit at one frame, so frames alone would not say which
    placement is occupied. Checked: every edge of the shape graph against the tables, every inverse, the
    model's own walks, and walks of a whole-piece engine with its own legality test."""
    from deeprubik.sim.partial import PartialPuzzle, ShapeGraph

    if not geom.blocking:
        raise GeometryError("the model does not say that its moves can be blocked (\"blocking\": \"allowed\"); "
                            "compile it with compile_geometry")
    _check_moves(geom, tol)
    rots = _rotation_group(geom, tol)
    n_pieces, n_moves = geom.n_pieces, len(geom.moves)

    # kinds of piece: the moves' rotations carry one piece's vertices onto the other's
    kind = [-1] * n_pieces
    reps: list[int] = []
    keys = [_vertex_key(v) for v in geom.piece_vertices]
    for p in range(n_pieces):
        for k, r in enumerate(reps):
            if any(_vertex_key(geom.piece_vertices[r] @ g.T) == keys[p] for g in rots):
                kind[p] = k
                break
        else:
            kind[p] = len(reps)
            reps.append(p)

    stickers_of = [np.flatnonzero(geom.sticker_piece == p) for p in range(n_pieces)]
    home_frames = np.concatenate([geom.sticker_centre, geom.sticker_normal], axis=1)

    # placements: (kind, world vertex key) -> id, with their vertices, sticker frames and positions
    p_index: dict[tuple[int, bytes], int] = {}
    p_kind: list[int] = []
    p_vertices: list[np.ndarray] = []
    p_frames: list[np.ndarray] = []
    p_first: list[int] = []                          # first position of each placement
    side: list[np.ndarray] = []                      # per placement: +1 inside, -1 outside, 0 crossing, per move
    n_positions = 0

    def frame_order(frames: np.ndarray) -> np.ndarray:
        q = np.round(frames / 1e-6).astype(np.int64)
        return np.lexsort(q.T[::-1])

    def placement(k: int, verts: np.ndarray, frames: np.ndarray) -> int:
        nonlocal n_positions
        key = (k, _vertex_key(verts))
        if key in p_index:
            return p_index[key]
        pid = len(p_vertices)
        p_index[key] = pid
        p_kind.append(k)
        p_vertices.append(verts)
        p_frames.append(frames[frame_order(frames)])
        p_first.append(n_positions)
        n_positions += len(frames)
        s = np.stack([verts @ mv.normal - mv.offset for mv in geom.moves])           # (M, V)
        side.append(np.where(s.min(axis=1) >= -tol, 1, np.where(s.max(axis=1) <= tol, -1, 0)).astype(np.int8))
        return pid

    def match_frames(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """Index in ``dst`` of every frame of ``src`` (they must be the same set)."""
        out = np.empty(len(src), dtype=np.int64)
        for i, f in enumerate(src):
            hit = np.flatnonzero(np.abs(dst - f).max(axis=1) < 1e3 * tol)
            if len(hit) != 1:
                raise GeometryError("a turned placement's stickers do not match the placement they land on")
            out[i] = hit[0]
        return out

    home_pid = [placement(kind[p], geom.piece_vertices[p], home_frames[stickers_of[p]]) for p in range(n_pieces)]

    # breadth-first search over shapes (sorted tuples of occupied placements)
    image_of: dict[tuple[int, int], int] = {}        # (placement, move) -> placement, as observed
    shape_ids: dict[tuple[int, ...], int] = {}
    shapes: list[tuple[int, ...]] = []
    parent: list[int] = []
    parent_move: list[int] = []
    edges: list[tuple[int, int, int]] = []
    start = tuple(sorted(home_pid))
    shape_ids[start] = 0
    shapes.append(start)
    parent.append(-1)
    parent_move.append(-1)
    frontier = [0]
    while frontier:
        nxt = []
        for s in frontier:
            occ = shapes[s]
            for mi, mv in enumerate(geom.moves):
                sides = [side[pid][mi] for pid in occ]
                if 0 in sides:
                    continue                                                  # a piece crosses the cut: blocked
                new = []
                for pid, sd in zip(occ, sides):
                    if sd < 0:
                        new.append(pid)
                        continue
                    img = image_of.get((pid, mi))
                    if img is None:
                        verts = p_vertices[pid] @ mv.rotation.T
                        frames = _turn(p_frames[pid], mv.rotation)
                        img = placement(p_kind[pid], verts, frames)
                        image_of[(pid, mi)] = img
                    new.append(img)
                key = tuple(sorted(new))
                t = shape_ids.get(key)
                if t is None:
                    t = len(shapes)
                    if t >= max_shapes:
                        raise GeometryError(f"more than {max_shapes:,} shapes")
                    shape_ids[key] = t
                    shapes.append(key)
                    parent.append(s)
                    parent_move.append(mi)
                    nxt.append(t)
                edges.append((s, mi, t))
        frontier = nxt

    # each move as a permutation of the positions; positions a legal move never moves keep their place
    n = n_positions
    images = np.full((n_moves, n), -1, dtype=np.int64)
    for mi in range(n_moves):
        for pid in range(len(p_vertices)):
            first, count = p_first[pid], len(p_frames[pid])
            if side[pid][mi] < 0:
                images[mi, first:first + count] = np.arange(first, first + count)
            elif (pid, mi) in image_of:
                img = image_of[(pid, mi)]
                where = match_frames(_turn(p_frames[pid], geom.moves[mi].rotation), p_frames[img])
                images[mi, first:first + count] = p_first[img] + where
        free_src = np.flatnonzero(images[mi] < 0)
        used = np.zeros(n, dtype=bool)
        used[images[mi][images[mi] >= 0]] = True
        free_dst = np.flatnonzero(~used)
        if len(free_src) != len(free_dst):
            raise GeometryError(f"move {geom.moves[mi].name} is not one-to-one on the positions")
        images[mi, free_src] = free_dst                    # never used by a legal move: only completes a bijection

    colours = len(geom.colours)
    goal = np.full(n, colours, dtype=np.uint8)
    for p in range(n_pieces):
        pid = home_pid[p]
        where = match_frames(home_frames[stickers_of[p]], p_frames[pid])
        goal[p_first[pid] + where] = geom.sticker_colour[stickers_of[p]]
    shape_keys = np.array([np.sort(np.concatenate([np.arange(p_first[pid], p_first[pid] + len(p_frames[pid]))
                                                   for pid in occ])) for occ in shapes], dtype=np.int32)
    e = np.array(edges, dtype=np.int64).reshape(-1, 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e = e[order]
    edge_ptr = np.concatenate([[0], np.cumsum(np.bincount(e[:, 0], minlength=len(shapes)))])
    graph = ShapeGraph(keys=shape_keys, parent=np.array(parent), parent_move=np.array(parent_move), edge_ptr=edge_ptr,
                       edge_move=e[:, 1], edge_target=e[:, 2], num_moves=n_moves,
                       source={"built_by": "deeprubik.io.geometry.compile_bandaged_geometry", "model": geom.name})
    inverse = np.array([geom.move_index(m.inverse) for m in geom.moves], dtype=np.intp)
    checks = graph.check(images, inverse)
    idx = np.empty(images.shape, dtype=np.intp)
    for mi in range(n_moves):
        idx[mi, images[mi]] = np.arange(n)
    tables = GatherPuzzle(name=geom.name, move_names=tuple(m.name for m in geom.moves), idx=idx,
                          add=np.zeros(idx.shape, dtype=np.int16), modulus=np.full(n, COLOUR_MODULUS, dtype=np.int16),
                          goal=goal, inverse=inverse)
    axes: dict[tuple, int] = {}
    axis = np.array([axes.setdefault((tuple(np.round(m.normal, 6)), round(m.offset, 6)), len(axes)) for m in geom.moves])
    partial = PartialPuzzle(tables=tables, empty=colours, rule=graph, tokens=tables.move_names, axis=axis,
                            source={"model": geom.name, **geom.source})

    # the tables against whole pieces: pieces turn when they are inside a region, and a move is blocked when
    # a piece crosses its cut; the model's own walks, then random walks of that engine
    def positions_of(orient: np.ndarray) -> np.ndarray:
        """Where each sticker is when piece p has orientation orient[p]."""
        out = np.empty(geom.n_stickers, dtype=np.int64)
        for p in range(n_pieces):
            pid = p_index.get((kind[p], _vertex_key(geom.piece_vertices[p] @ orient[p].T)))
            if pid is None:
                raise GeometryError("a piece reached a pose the shape search never found")
            frames = _turn(home_frames[stickers_of[p]], orient[p])
            out[stickers_of[p]] = p_first[pid] + match_frames(frames, p_frames[pid])
        return out

    def labelled_after(word: Sequence[int]) -> np.ndarray:
        where = np.arange(n)
        for m in word:
            where = images[m][where]
        return where

    home_pos = np.empty(geom.n_stickers, dtype=np.int64)
    for p in range(n_pieces):
        home_pos[stickers_of[p]] = p_first[home_pid[p]] + match_frames(home_frames[stickers_of[p]], p_frames[home_pid[p]])
    for k, (names, orient) in enumerate(geom.checks):
        word = [geom.move_index(x) for x in names]
        partial.apply_word(goal, word)                                  # raises if the model made a blocked move
        if not np.array_equal(labelled_after(word)[home_pos], positions_of(orient)):
            raise GeometryError(f"check walk {k} of the model ends in a different state than the compiled tables")
    rng = np.random.default_rng(seed)
    for _ in range(pose_walks):
        orient = np.tile(np.eye(3), (n_pieces, 1, 1))
        state = goal.copy()
        word: list[int] = []
        for m in rng.integers(0, n_moves, size=80).tolist():
            mv = geom.moves[m]
            world = [geom.piece_vertices[p] @ orient[p].T for p in range(n_pieces)]
            s = [w @ mv.normal - mv.offset for w in world]
            crossing = any(v.min() < -tol and v.max() > tol for v in s)
            legal = bool(partial.legal(state[None])[0, m])
            if legal == crossing:
                raise GeometryError(f"move {mv.name}: the tables and the whole-piece engine disagree on its legality")
            if not legal:
                continue
            for p in range(n_pieces):
                if s[p].min() >= -tol:
                    orient[p] = mv.rotation @ orient[p]
            state = partial.apply(state[None], m)[0]
            word.append(m)
        if not np.array_equal(labelled_after(word)[home_pos], positions_of(orient)):
            raise GeometryError("the position tables disagree with moving whole pieces")

    report = dict(pieces=n_pieces, stickers=geom.n_stickers, kinds=len(reps), rotations=len(rots),
                  placements=len(p_vertices), positions=n, model_walks=len(geom.checks), pose_walks=pose_walks, **checks)
    return partial, report
