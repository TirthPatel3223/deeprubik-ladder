"""Where every coordinate of the Maltese Gear Cube's tables sits on its 3D model, and the unit vectors from the cube's
centre to the sticker centroids (docs/universal_network.md, section 3.1).

The 3D model is the simulator in Cube_Modeling/src/maltese. Ported from it:
- geometry.ts: the slots. There are 8 corners; 18 radial slots (6 centres and 12 edges), which centres and edges
  share; and 24 gears. Each radial and gear slot has a frame (columns x, y, z; z is the outward axis).
- moves.ts: a clockwise quarter turn of a face turns its face layer -90 deg about the outward normal and its middle
  ring -45 deg, and spins each of the ring's 8 gears three quarter turns about its own axis. A turn sends each pose
  (slot, k), k quarter turns about the slot's axis, to (slot', k + dk).

The sticker shapes come from stickers.ts and config.ts. tools/maltese_export/stickers.ts exported them into
stickers.json: the corner star and the gear cap as polygons, and the piece dimensions that place the centre and edge
stickers.

**The tables are the ground truth** (tables.py, checked on the physical puzzle). ``embedding`` finds where their 144
coordinates sit in the model: under each of U, U', L, L', F, F' a coordinate's content must move to the coordinate
the model's turn takes it to.
- Within an orbit, placing one coordinate places the rest.
- A few placements agree with every move, because three relabellings commute with all of them: a twist of every
  corner, a quarter turn of every radial piece in its slot, and a shift of every gear's count.
- Exactly one of them puts every sticker on its own face and every solved gear flush.

Found, and checked by tests/test_maltese_geometry.py:
- the tables' faces 0..5 are B, F, U, D, L, R. Their U, L and F are the model's clockwise turns, and the pegged
  corner is DBR;
- each of the 96 face cells is one of:
  - a corner sticker (a star);
  - a quarter of a centre slot's sticker;
  - half of one of the two roof stickers of an edge slot;
- a gear with rotation value r in table slot j is k = (goal_j - r) mod 4 quarter turns from flush.

**The vectors** (``coordinate_vectors``) are the unit vectors from the centre to the centroid of each position's
sticker in the solved puzzle:
- a face cell: the centroid of its star, or of its part of the centre's or edge's sticker;
- a gear's colour and its rotation value: the centroid of the gear's cap, flush.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from deeprubik.io.geometry import Placement

from . import tables as md

STICKERS_JSON = Path(__file__).with_name("stickers.json")

FACES = ("U", "D", "F", "B", "L", "R")
NORMAL = {"U": (0, 1, 0), "D": (0, -1, 0), "F": (0, 0, 1), "B": (0, 0, -1), "R": (1, 0, 0), "L": (-1, 0, 0)}
NORMAL = {k: np.array(v, dtype=float) for k, v in NORMAL.items()}
FACE_AXIS = {"R": 0, "L": 0, "U": 1, "D": 1, "F": 2, "B": 2}
_AXES = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
_RANK = {"U": 0, "D": 0, "F": 1, "B": 1, "R": 2, "L": 2}
GEAR_TILT = np.pi / 8                                     # gear axes lie 22.5 deg from their face's normal
GEAR_SPIN_PER_QUARTER = 3                                 # ring gears spin 270 deg per clockwise face quarter turn
MOVES = (("U", 1), ("U", -1), ("L", 1), ("L", -1), ("F", 1), ("F", -1))   # tables.MOVE_LIST, +1 = clockwise
RZ = (np.eye(3), np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([[-1.0, 0, 0], [0, -1, 0], [0, 0, 1]]),
      np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]]))  # quarter turns about z, counterclockwise seen from +z

N_FACE, N_GEAR = md.N_FACE, md.N_GEAR
N_POINTS = N_FACE + N_GEAR + 4 * N_GEAR                   # the point model's points: cells, gear colours, rotations


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Right-handed rotation by ``angle`` about ``axis`` (Rodrigues), as vec.ts's axisAngleMat3."""
    x, y, z = _unit(np.asarray(axis, dtype=float))
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _neighbours(f: str) -> list[str]:
    return [g for g in FACES if abs(NORMAL[f] @ NORMAL[g]) < 1e-9]


@dataclass(frozen=True)
class Slots:
    """geometry.ts's slots, in its order."""
    corner_dir: np.ndarray                  # (8, 3) sign vectors, UFR first
    radial_dir: np.ndarray                  # (18, 3): 6 centres (FACES order), then 12 edges
    radial_frame: np.ndarray                # (18, 3, 3), columns x, y, z
    radial_kind: tuple[str, ...]            # "centre" or "edge"
    radial_name: tuple[str, ...]
    gear_dir: np.ndarray                    # (24, 3)
    gear_frame: np.ndarray                  # (24, 3, 3): z the spin axis, y towards the face centre
    gear_face: tuple[str, ...]
    gear_name: tuple[str, ...]


@cache
def slots() -> Slots:
    corner = [np.array([sx, sy, sz], dtype=float) for sy in (1, -1) for sz in (1, -1) for sx in (1, -1)]
    r_dir, r_frame, r_kind, r_name = [], [], [], []
    for f in FACES:
        z = NORMAL[f]
        x = next(a for a in _AXES if abs(a @ z) < 1e-9)
        r_dir.append(z)
        r_frame.append(np.stack([x, np.cross(z, x), z], 1))
        r_kind.append("centre")
        r_name.append(f)
    seen: set[str] = set()
    for f in FACES:
        for g in _neighbours(f):
            a, b = (f, g) if _RANK[f] <= _RANK[g] else (g, f)
            if a + b in seen:
                continue
            seen.add(a + b)
            z = _unit(NORMAL[a] + NORMAL[b])
            x = _AXES[next(i for i in range(3) if i != FACE_AXIS[a] and i != FACE_AXIS[b])]
            r_dir.append(z)
            r_frame.append(np.stack([x, np.cross(z, x), z], 1))
            r_kind.append("edge")
            r_name.append(a + b)
    g_dir, g_frame, g_face, g_name = [], [], [], []
    c, s = np.cos(GEAR_TILT), np.sin(GEAR_TILT)
    for f in FACES:
        for g in _neighbours(f):
            z = _unit(c * NORMAL[f] + s * NORMAL[g])
            y = _unit(NORMAL[f] - (NORMAL[f] @ z) * z)
            g_dir.append(z)
            g_frame.append(np.stack([np.cross(y, z), y, z], 1))
            g_face.append(f)
            g_name.append(f + g.lower())
    return Slots(np.array(corner), np.array(r_dir), np.array(r_frame), tuple(r_kind), tuple(r_name),
                 np.array(g_dir), np.array(g_frame), tuple(g_face), tuple(g_name))


def _find(dirs: np.ndarray, v: np.ndarray) -> int:
    hit = np.flatnonzero(np.abs(dirs - v).max(1) < 1e-9)
    if hit.size != 1:
        raise ValueError("no slot in the rotated direction")
    return int(hit[0])


def _step(dirs: np.ndarray, frames: np.ndarray, i: int, rot: np.ndarray, spin: int) -> tuple[int, int]:
    """moves.ts's step: the slot a pose in slot i goes to, and the change of its quarter-turn count."""
    to = _find(dirs, rot @ dirs[i])
    m = frames[to].T @ rot @ frames[i]
    dk = int(round(np.arctan2(m[1, 0], m[0, 0]) / (np.pi / 2))) % 4
    if np.abs(m - RZ[dk]).max() > 1e-9:
        raise ValueError("move table: frames do not match")
    return to, (dk + spin) % 4


@dataclass(frozen=True)
class Turn:
    """One quarter turn of a face (moves.ts's QuarterTable)."""
    face: str
    direction: int                          # +1 clockwise seen from outside the face, -1 anticlockwise
    face_rot: np.ndarray                    # (3, 3) rotation of the face layer
    ring_rot: np.ndarray                    # (3, 3) rotation of the middle ring (half the angle)
    corner_moved: np.ndarray                # (8,) bool
    radial: np.ndarray                      # (18, 2): (to, dk); unmoved slots map to themselves with dk 0
    radial_moved: np.ndarray                # (18,) bool
    radial_rot: np.ndarray                  # (18, 3, 3): rotation of the piece in each slot (identity if unmoved)
    gear: np.ndarray                        # (24, 2)
    gear_moved: np.ndarray                  # (24,) bool
    gear_rot: np.ndarray                    # (24, 3, 3), ring gears' spin included

    @property
    def axis(self) -> np.ndarray:
        """The rotation axis by the right-hand rule: the face layer turns +90 deg about it."""
        return -self.direction * NORMAL[self.face]


@cache
def turn(face: str, direction: int) -> Turn:
    sl = slots()
    n = NORMAL[face]
    face_rot = np.round(axis_angle(n, direction * -np.pi / 2))
    ring_rot = axis_angle(n, direction * -np.pi / 4)
    corner_moved = sl.corner_dir @ n > 0.2
    radial, r_moved, r_rot = np.zeros((18, 2), dtype=int), np.zeros(18, dtype=bool), np.tile(np.eye(3), (18, 1, 1))
    for i in range(18):
        d = sl.radial_dir[i] @ n
        rot = face_rot if d > 0.2 else ring_rot if abs(d) < 1e-9 else None
        if rot is None:
            radial[i] = (i, 0)
            continue
        radial[i] = _step(sl.radial_dir, sl.radial_frame, i, rot, 0)
        r_moved[i] = True
        r_rot[i] = rot
    gear, g_moved, g_rot = np.zeros((24, 2), dtype=int), np.zeros(24, dtype=bool), np.tile(np.eye(3), (24, 1, 1))
    for i in range(24):
        d = sl.gear_dir[i] @ n
        if d > 0.2:
            gear[i] = _step(sl.gear_dir, sl.gear_frame, i, face_rot, 0)
            g_rot[i] = face_rot
        elif abs(d) < 1e-9:
            spin = direction * GEAR_SPIN_PER_QUARTER
            gear[i] = _step(sl.gear_dir, sl.gear_frame, i, ring_rot, spin)
            # the ring carries the gear 45 deg and it spins about its own axis: pose matrix F_to RZ(k + dk) after
            # F_i RZ(k), so the piece turns by F_to RZ(dk) F_i^T, whatever k was
            to, dk = gear[i]
            g_rot[i] = sl.gear_frame[to] @ RZ[dk] @ sl.gear_frame[i].T
        else:
            gear[i] = (i, 0)
            continue
        g_moved[i] = True
    return Turn(face, direction, face_rot, ring_rot, corner_moved, radial, r_moved, r_rot, gear, g_moved, g_rot)


# -- cells of the model, and the tables' points ----------------------------------------------------------------------

def model_cells() -> list[tuple]:
    """Every place a point of the tables can sit: ("corner", corner slot, face) for the 24 corner stickers,
    ("radial", slot, quarter q) for the 72 radial cells (q: the quadrant RZ[q] (1, 1) of the slot frame's x-y plane),
    ("gear", slot) for the 24 gear colours and ("rot", slot, k) for the 96 gear poses."""
    sl = slots()
    cells: list[tuple] = [("corner", c, f) for c, d in enumerate(sl.corner_dir) for f in FACES if NORMAL[f] @ d > 0]
    cells += [("radial", s, q) for s in range(18) for q in range(4)]
    cells += [("gear", g) for g in range(24)]
    cells += [("rot", g, k) for g in range(24) for k in range(4)]
    return cells


@cache
def _cell_index() -> dict:
    return {c: i for i, c in enumerate(model_cells())}


def model_move(face: str, direction: int) -> np.ndarray:
    """(216,): the cell the content of each cell goes to under one quarter turn of the model."""
    t, sl, cells, index = turn(face, direction), slots(), model_cells(), _cell_index()
    out = np.arange(len(cells))
    for i, cl in enumerate(cells):
        kind = cl[0]
        if kind == "corner":
            _, c, f = cl
            if t.corner_moved[c]:
                c2 = _find(sl.corner_dir, t.face_rot @ sl.corner_dir[c])
                f2 = next(g for g in FACES if np.abs(NORMAL[g] - t.face_rot @ NORMAL[f]).max() < 1e-9)
                out[i] = index[("corner", c2, f2)]
        elif kind == "radial":
            _, s, q = cl
            to, dk = t.radial[s]
            out[i] = index[("radial", int(to), (q + int(dk)) % 4)]
        elif kind == "gear":
            out[i] = index[("gear", int(t.gear[cl[1]][0]))]
        else:
            _, g, k = cl
            to, dk = t.gear[g]
            out[i] = index[("rot", int(to), (k + int(dk)) % 4)]
    return out


def table_points() -> list[tuple]:
    """The tables' points, in deeprubik.algebra.perm_model's order: 96 face cells, 24 gear colours, then the 4 residues of each
    gear's rotation value."""
    return ([("cell", i) for i in range(N_FACE)] + [("gcol", g) for g in range(N_GEAR)]
            + [("grot", g, r) for g in range(N_GEAR) for r in range(4)])


def table_move(m: int) -> np.ndarray:
    """(216,): the point the content of each point goes to under move m of the tables (gather tables:
    next[i] = state[idx[i]] + add[i])."""
    idx, add = md.build_tables()
    out = np.empty(N_POINTS, dtype=int)
    for i in range(N_FACE):
        out[int(idx[m, i])] = i
    for g in range(N_GEAR):
        src = int(idx[m, N_FACE + g]) - N_FACE
        out[N_FACE + src] = N_FACE + g
        a = int(add[m, N_FACE + N_GEAR + g])
        for r in range(4):
            out[N_FACE + N_GEAR + 4 * src + r] = N_FACE + N_GEAR + 4 * g + (r + a) % 4
    return out


def _face_of_cell(cell: tuple) -> str | None:
    """The face a face cell lies on: a corner sticker's, a centre slot's, or the side of an edge slot its quarter is on
    (model.ts: an edge's stickers face local +y and -y)."""
    sl = slots()
    if cell[0] == "corner":
        return cell[2]
    if cell[0] != "radial":
        return None
    _, s, q = cell
    if sl.radial_kind[s] == "centre":
        return sl.radial_name[s]
    side = sl.radial_frame[s] @ np.array([0.0, np.sign((RZ[q] @ np.array([1.0, 1.0, 0]))[1]), 1.0]) / np.sqrt(2)
    return next(g for g in FACES if np.abs(NORMAL[g] - side).max() < 1e-6)


@cache
def embedding() -> np.ndarray:
    """(216,) the model cell of every point of the tables (module docstring). Raises if the tables do not embed."""
    cells, index = model_cells(), _cell_index()
    model = [model_move(f, d) for f, d in MOVES]
    table = [table_move(m) for m in range(len(MOVES))]
    names = table_points()
    goal = md.goal_state()
    kinds = {"cell": ("corner", "radial"), "gcol": ("gear",), "grot": ("rot",)}
    sigma = np.full(N_POINTS, -1)
    done = np.zeros(N_POINTS, dtype=bool)
    face_of: dict[int, str] = {}
    for seed in range(N_POINTS):
        if done[seed]:
            continue
        orbit, frontier = {seed}, [seed]
        while frontier:
            nxt = []
            for x in frontier:
                for t in table:
                    if int(t[x]) not in orbit:
                        orbit.add(int(t[x]))
                        nxt.append(int(t[x]))
            frontier = nxt
        done[list(orbit)] = True
        if len(orbit) == 1:
            continue                                          # the pegged corner's stickers: placed below
        good = []
        for cand in (i for i, c in enumerate(cells) if c[0] in kinds[names[seed][0]]):
            place, frontier, ok = {seed: cand}, [seed], True
            while frontier and ok:
                nxt = []
                for x in frontier:
                    for t, mv in zip(table, model):
                        y, to = int(t[x]), int(mv[place[x]])
                        if y in place:
                            if place[y] != to:
                                ok = False
                                break
                        else:
                            place[y] = to
                            nxt.append(y)
                    if not ok:
                        break
                frontier = nxt
            if not ok or len(set(place.values())) != len(place):
                continue
            kind = names[seed][0]
            if kind == "cell":                                # every cell of a table face on one model face
                fm: dict[int, str] = {}
                if any(fm.setdefault(x // 16, _face_of_cell(cells[c])) != _face_of_cell(cells[c]) for x, c in place.items()):
                    continue
            elif kind == "grot":                              # a solved gear is flush
                if any(cells[place[N_FACE + N_GEAR + 4 * j + int(goal[N_FACE + N_GEAR + j])]][2] != 0
                       for j in range(N_GEAR)):
                    continue
            good.append(place)
        if len(good) != 1:
            raise ValueError(f"{len(good)} placements of the orbit of {names[seed]} agree with the 3D model")
        for x, c in good[0].items():
            sigma[x] = c
            if names[x][0] == "cell":
                f = _face_of_cell(cells[c])
                if face_of.setdefault(x // 16, f) != f:
                    raise ValueError("a table face spans two model faces")
    sl = slots()
    dbr = _find(sl.corner_dir, np.array([1.0, -1.0, -1.0]))
    for x in range(N_FACE):
        if sigma[x] < 0:                                       # the pegged corner (3, 63, 80)
            sigma[x] = index[("corner", dbr, face_of[x // 16])]
    if sigma.min() < 0 or len(set(sigma.tolist())) != N_POINTS:
        raise ValueError("the placement is not one to one")
    return sigma


@cache
def table_faces() -> dict[int, str]:
    """The model face of each of the tables' six faces (0..5)."""
    cells, sigma = model_cells(), embedding()
    return {f: _face_of_cell(cells[sigma[16 * f + 5]]) for f in range(6)}


def gear_slot(j: int) -> int:
    """Model gear slot of the tables' gear slot j (its colour coordinate 96 + j and rotation coordinate 120 + j)."""
    return int(model_cells()[embedding()[N_FACE + j]][1])


# -- sticker centroids -----------------------------------------------------------------------------------------------

def _polygon_centroid(p: np.ndarray) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    area = cr.sum() / 2
    return np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6 * area)


def _rounded_square(a: float, r: float):
    """Membership in the square of side a centred at 0 with corners rounded to radius r."""
    def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ax, ay = np.abs(x), np.abs(y)
        corner = (ax > a / 2 - r) & (ay > a / 2 - r)
        out = (ax <= a / 2) & (ay <= a / 2)
        return out & ~(corner & ((ax - (a / 2 - r)) ** 2 + (ay - (a / 2 - r)) ** 2 > r * r))
    return inside


def _eroded_centroid(inside, x_range: tuple[float, float], y_range: tuple[float, float], pad: float,
                     step: float) -> tuple[np.ndarray, float]:
    """Centroid and area of {p in the box : the disc of radius ``pad`` about p lies in the convex region ``inside``}
    (manifold's CrossSection.offset(-pad, 'Round')), on a grid of spacing ``step``."""
    xs = np.arange(x_range[0] + step / 2, x_range[1], step)
    ys = np.arange(y_range[0] + step / 2, y_range[1], step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    ok = inside(gx, gy)
    for th in np.linspace(0, 2 * np.pi, 96, endpoint=False):
        ok &= inside(gx + pad * np.cos(th), gy + pad * np.sin(th))
    n = int(ok.sum())
    if n == 0:
        raise ValueError("empty sticker")
    return np.array([gx[ok].mean(), gy[ok].mean()]), n * step * step


@dataclass(frozen=True)
class StickerShapes:
    """The centroids the vectors point to, from stickers.json (model units)."""
    lift: float                 # stickers sit this far above the plastic
    star: float                 # the corner star's centroid is (star, star) in its face's coordinates
    gear: np.ndarray            # (2,) the gear cap's centroid in the cap plane, from the hub (+y towards the face centre)
    hub_z: float                # the hub's distance along the gear axis
    centre_quarter: float       # a centre sticker's quarter has its centroid at (q, q) in the slot frame, height 1
    roof_half: np.ndarray       # (2,): half an edge roof sticker's centroid (p0 along the ridge, p1 down the slope)
    roof_c0: float              # the roof planes are +-y + z = c0 ...
    roof_y_crest: float         # ... and the crest is at |y| = y_crest


@cache
def sticker_shapes() -> StickerShapes:
    raw = json.loads(STICKERS_JSON.read_text())
    mm, dim = float(raw["mm"]), raw["dim"]
    star = _polygon_centroid(np.array(raw["star"], dtype=float))
    if abs(star[0] - star[1]) > 1e-9:
        raise ValueError("the star is not symmetric about its diagonal")
    gear = _polygon_centroid(np.array(raw["gear"], dtype=float))
    pad = dim["paddingMm"] * mm
    a = (dim["columnMm"] - 2 * dim["gapMm"]) * mm             # pieces.ts columnSection: the column less the gaps ...
    r = dim["columnRoundMm"] * mm                               # ... with rounded corners
    column = _rounded_square(a, r)
    step = 0.004 * mm
    centre, _ = _eroded_centroid(column, (0.0, a / 2), (0.0, a / 2), pad, step)         # one quarter: x, y > 0
    g = dim["gapMm"] * mm
    c0 = (dim["columnMm"] / 2 + dim["edgeShoulderMm"]) * mm - g * np.sqrt(2)          # pieces.ts edgeRoof
    crest = dim["edgeCrestMm"] * mm - g
    y_crest = c0 - crest

    def roof(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:  # the roof face flattened: the column above the crest
        return (p1 >= 0) & column(p0, y_crest + p1 / np.sqrt(2))

    half, _ = _eroded_centroid(roof, (0.0, a / 2), (0.0, (a / 2 - y_crest) * np.sqrt(2)), pad, step)
    return StickerShapes(lift=dim["stickerLiftMm"] * mm, star=float(star[0]), gear=gear,
                         hub_z=1.0 / np.cos(float(raw["gear_tilt"])), centre_quarter=float(centre.mean()),
                         roof_half=half, roof_c0=c0, roof_y_crest=y_crest)


def cell_centroid(cell: tuple) -> np.ndarray:
    """Centroid of the sticker (or sticker part) at a model cell, with the solved puzzle's piece in it: a star for a
    corner sticker, a quarter of the centre's sticker in a centre slot, half a roof sticker in an edge slot, and the
    flush gear's cap for a gear (its colour and each of its poses)."""
    sl, sh = slots(), sticker_shapes()
    kind = cell[0]
    if kind == "corner":
        _, c, f = cell
        p = sh.star * sl.corner_dir[c].copy()
        p[FACE_AXIS[f]] = NORMAL[f][FACE_AXIS[f]] * (1 + sh.lift)
        return p
    if kind == "radial":
        _, s, q = cell
        sx, sy = np.sign((RZ[q] @ np.array([1.0, 1.0, 0]))[:2])
        if sl.radial_kind[s] == "centre":
            local = np.array([sx * sh.centre_quarter, sy * sh.centre_quarter, 1 + sh.lift])
        else:                                                   # pieces.ts buildEdge: the roof face on side sy
            y = sh.roof_y_crest + sh.roof_half[1] / np.sqrt(2)
            n = np.array([0.0, sy, 1.0]) / np.sqrt(2)
            local = np.array([sx * sh.roof_half[0], sy * y, sh.roof_c0 - y]) + n * sh.lift
        return sl.radial_frame[s] @ local
    g = cell[1]                                                 # pieces.ts buildGear's place(): the cap at k = 0
    sin, cos = np.sin(GEAR_TILT), np.cos(GEAR_TILT)
    local = np.array([sh.gear[0], sh.gear[1] * cos + sin * sh.lift, sh.hub_z - sh.gear[1] * sin + cos * sh.lift])
    return sl.gear_frame[g] @ local


@cache
def coordinate_centroids() -> np.ndarray:
    """(144, 3): the sticker centroid of each coordinate of the tables (module docstring). A gear's rotation value
    shares its gear's cap."""
    cells, sigma = model_cells(), embedding()
    out = np.empty((md.STATE_DIM, 3))
    for i in range(N_FACE + N_GEAR):
        out[i] = cell_centroid(cells[sigma[i]])
    out[N_FACE + N_GEAR:] = out[N_FACE:N_FACE + N_GEAR]
    return out


def coordinate_vectors() -> np.ndarray:
    """(144, 3) unit vectors from the cube's centre to each coordinate's sticker centroid."""
    c = coordinate_centroids()
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def move_axes() -> np.ndarray:
    """(6, 3): the rotation axis of each move of the tables (U, U', L, L', F, F'), by the right-hand rule: the face
    layer turns +90 deg about it. U is -y, U' is +y."""
    return np.array([turn(f, d).axis for f, d in MOVES])


def maltese_placement() -> Placement:
    """Frames and axes for the networks that read geometry: the sticker centroids, and as the normal the face axis nearest to
    each centroid. That is exact for the face stickers; a gear's cap is tilted 22.5 deg from it."""
    centres = coordinate_centroids()
    row, big = np.arange(len(centres)), np.argmax(np.abs(centres), axis=1)
    normals = np.zeros_like(centres)
    normals[row, big] = np.sign(centres[row, big])
    return Placement(np.concatenate([centres, normals], 1), None, dict(zip(("U", "U'", "L", "L'", "F", "F'"), move_axes())))


def gear_quarter_turns(state: np.ndarray) -> np.ndarray:
    """(..., 24): how many quarter turns each gear of a state of the tables is from flush, k = (goal - r) mod 4."""
    state = np.asarray(state)
    goal = md.goal_state()[N_FACE + N_GEAR:].astype(np.int64)
    return (goal - state[..., N_FACE + N_GEAR:].astype(np.int64)) % 4
