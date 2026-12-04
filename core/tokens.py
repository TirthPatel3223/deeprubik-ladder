"""Puzzle-agnostic tokens for one network over many puzzles (docs/universal_network.md, section 3).

A puzzle becomes a set of tokens, one per coordinate of its ``GatherPuzzle`` state.
- On a 3D model these are the positions: the Tangram Cube Extreme has 120, 66 stickers and 54 holes.
- On a hand-written puzzle they are its colours and counters: the Maltese Gear Cube has 144, 120 colours and 24
  gear counters.

Nothing the network is told depends on how the puzzle happens to be written down:
- tokens and actions can be renumbered;
- colours are arbitrary labels, so they enter only through equality with the goal. A colour coordinate is
  *correct* when it shows its goal colour. Inside an orbit, the relation M_pq = [colour(p) == goal colour(q)]
  says where a colour belongs, and identical-looking pieces simply match several q;
- geometry, when the puzzle has a 3D model, enters only through invariants of rotations and reflections of the
  whole puzzle: radius and tilt per token, and per pair cosines, distances and heights. It never enters as
  coordinates.

**Actions are given by their effect.** A word of moves is one permutation of the labelled points
(``core.perm_model``). It acts on the coordinates as child[j] = (s[src[j]] + add[j]) mod q[j]: the content of
src[j] arrives at j, and a counter's value moves by add[j] (``coordinate_maps``). The network sees it the other
way round (``effects``): the content of i goes to dest[i], and its counter moves by shift[i]. The user's
"start -> end vectors" of a move are the relations between i and dest[i].

**Home distances (optional, ``TokenNetConfig.home``).** The same vectors on the state side:
- each colour coordinate gets the fewest moves that carry its content to a position of its orbit where that colour
  belongs (``home_inputs``), like the Manhattan distance of a sliding tile;
- each child gets the change of their sum (``child_features``).
They are computed from M and the position graph alone, so token order and colour labels still do not matter.

**Paired states.** ``TorchPair`` carries a state as one uint8 row: [whole feature vector (S slots) | visible state
(D tokens)].
- The visible half is canonical: it is what is hashed, tested for the goal and shown to the network.
- The whole feature vector (core/whole.py) is stepped alongside it, so the phases, masks and potential of the
  single-network solver apply unchanged.
- ``Structure.decode`` is used once per solve, only to start the feature half. Its choice among identical-looking
  pieces never reaches the network.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from core.perm_model import PointModel
from core.whole import TorchBaseline, TorchWhole, WholePuzzle

SPEC_VERSION = 1
CYCLE_BINS = (1, 2, 3, 4, 5, 6, 8)   # histogram of cycle lengths: 1 .. 6, 7-8, and longer
DIST_CAP = 15                        # position-graph distances at or beyond this count as unreachable

TOKEN_FEATURES = ("counter", "log2 modulus", "log orbit size", "piece size", "goal share in orbit", "goal empty",
                  "moved by", *(f"cycle <= {b}" for b in CYCLE_BINS), "cycle longer",
                  "has geometry", "radius", "tilt")
RELATION_FEATURES = ("same orbit", "same piece", "self", "distance 1", "distance 2", "distance 3", "exp(-d/2)",
                     "unreachable", "same goal colour", "has geometry", "P1", "P2", "P3", "P4", "normals",
                     "distance", "height")
DYNAMIC_FEATURES = ("correct", "empty", "counter cos", "counter sin", "colour share in orbit")
CHILD_FEATURES = ("delta H", "delta correct", "phase change", "goal", "cost")
HOME_FEATURES = ("home 1 move", "home 2 moves", "home 3 moves", "exp(-home/2)", "home unreachable")
CHILD_HOME_FEATURES = ("delta home",)
# group 2, one token per generator (a turning region: its primitive moves are powers of one permutation)
GEN_FEATURES = ("log order", "half turn", "share moved", "moves in family", "has geometry")
POS_GEN_FEATURES = ("moved by", "cycle share", "has geometry", "cos to axis", "abs cos to axis", "off axis",
                    "normal . axis")
GEN_GEN_FEATURES = ("self", "commute", "has geometry", "axis cos", "axis abs cos", "overlap")
# group 3, one token per action: its word over the generators, and static facts about it
ACT_GEN_FEATURES = ("uses", "turn share", "net cos", "net sin", "mean place")
ACT_FEATURES = ("cost", "primitive", "share moved", "log length", "generators used")
# group 3 against group 1, from the state: what the action does to the content of each position
EFFECT_FEATURES = ("moved", "lands home", "leaves home", "stays home", "delta home")
F_TOK, F_REL, F_DYN, F_X = len(TOKEN_FEATURES), len(RELATION_FEATURES), len(DYNAMIC_FEATURES), len(CHILD_FEATURES)
F_HOME, F_X_HOME = len(HOME_FEATURES), len(CHILD_HOME_FEATURES)
F_PHI = 2 * F_TOK + F_REL + 6
F_GEN, F_PG, F_GG = len(GEN_FEATURES), len(POS_GEN_FEATURES), len(GEN_GEN_FEATURES)
F_AG, F_ACT, F_EFF = len(ACT_GEN_FEATURES), len(ACT_FEATURES), len(EFFECT_FEATURES)


# -- coordinates and effects --------------------------------------------------------------------------------

def coordinate_maps(model: PointModel, tables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Point gather tables (A, n) as maps of the GatherPuzzle's coordinates, each (A, D):
    child[j] = (s[src[j]] + add[j]) mod modulus[j]. The content arriving at point (j, 0) comes from point t;
    its coordinate is src[j], and its residue says how far the counter moved."""
    t0 = np.asarray(tables)[:, model.offset]
    src = model.coord[t0].astype(np.int64)
    add = ((-model.residue[t0]) % model.count[None, :]).astype(np.int64)    # 0 for colour coordinates
    return src, add


def effects(src: np.ndarray, add: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The maps of ``coordinate_maps`` the other way round: the content of i goes to dest[i], its counter
    moving by shift[i]."""
    a, d = src.shape
    dest = np.empty_like(src)
    np.put_along_axis(dest, src, np.broadcast_to(np.arange(d), (a, d)).copy(), axis=1)
    return dest, np.take_along_axis(add, dest, axis=1)


# -- structure of the coordinates -----------------------------------------------------------------------------

def coordinate_orbits(dest_gens: np.ndarray) -> np.ndarray:
    """(D,) orbit of every coordinate under the moves, numbered in order of first coordinate."""
    d = dest_gens.shape[1]
    parent = np.arange(d)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in dest_gens:
        for i in range(d):
            a, b = find(i), find(int(g[i]))
            if a != b:
                parent[max(a, b)] = min(a, b)
    roots = np.array([find(i) for i in range(d)])
    _, orbit = np.unique(roots, return_inverse=True)
    return orbit.astype(np.int64)


def glued(dest_gens: np.ndarray, orbit: np.ndarray) -> np.ndarray:
    """(D, D) bool: q always moves with p, so wherever p's content goes, q's goes to one place determined by it.
    These are the stickers of one piece, and the colour and counter of one gear.

    The test is the pair orbit's size. The pair (p, q) is glued exactly when its orbit under the moves is no
    larger than p's orbit. This is the test ``structure._find_pieces`` uses inside an orbit, applied across
    orbits of equal size. ``discover.linked_orbits`` is a different relation: it links orbits whose actions are
    conjugate, such as the Tangram's orbits 0 and 6, which hold different pieces.

    The relation is an equivalence, so p0 = the first coordinate of an orbit is tested against every q of every
    orbit of the same size. Each glued pair's orbit then gives p's partner for every p."""
    d = dest_gens.shape[1]
    out = np.eye(d, dtype=bool)
    members = [np.flatnonzero(orbit == o) for o in range(int(orbit.max()) + 1)]
    gens = [g.tolist() for g in dest_gens]
    for oa in members:
        n, p0 = len(oa), int(oa[0])
        if n == 1:
            continue                     # a coordinate that never moves is trivially "glued" to every other such
        for ob in members:
            if len(ob) != n:
                continue
            for q in ob.tolist():
                if q == p0 or out[p0, q]:
                    continue
                seen = {(p0, q)}
                frontier = [(p0, q)]
                ok = True
                while frontier and ok:
                    nxt = []
                    for x, y in frontier:
                        for g in gens:
                            pair = (g[x], g[y])
                            if pair not in seen:
                                seen.add(pair)
                                nxt.append(pair)
                                if len(seen) > n:
                                    ok = False
                                    break
                        if not ok:
                            break
                    frontier = nxt
                if ok:
                    for x, y in seen:
                        out[x, y] = out[y, x] = True
    return out


def graph_distances(dest_gens: np.ndarray, cap: int = DIST_CAP) -> np.ndarray:
    """(D, D): the fewest moves that carry the content of p to q (``cap`` when it takes ``cap`` or more)."""
    d = dest_gens.shape[1]
    dist = np.full((d, d), cap, dtype=np.int16)
    for p in range(d):
        dist[p, p] = 0
        seen = np.zeros(d, dtype=bool)
        seen[p] = True
        frontier = np.array([p])
        for step in range(1, cap):
            nxt = np.unique(dest_gens[:, frontier].ravel())
            nxt = nxt[~seen[nxt]]
            if nxt.size == 0:
                break
            seen[nxt] = True
            dist[p, nxt] = step
            frontier = nxt
    return dist


def cycle_lengths(perm: np.ndarray) -> np.ndarray:
    """(D,) length of the cycle of the permutation ``perm`` through every element."""
    perm = np.asarray(perm)
    out = np.zeros(len(perm), dtype=np.int64)
    seen = np.zeros(len(perm), dtype=bool)
    for s in range(len(perm)):
        if seen[s]:
            continue
        cyc, j = [], s
        while not seen[j]:
            seen[j] = True
            cyc.append(j)
            j = int(perm[j])
        out[cyc] = len(cyc)
    return out


def geometry_features(frames: np.ndarray | None, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotation- and reflection-invariant features of the positions' frames (centre, normal), (D, 6).

    Per token: has geometry, radius / largest radius, and tilt u.n.
    Per pair: has geometry; P1..P4 (Legendre polynomials of the cosine u_p.u_q, i.e. spherical harmonics already
    contracted pairwise, so no frame is needed); n_p.n_q; the distance |c_p - c_q|; and the height
    (c_q - c_p).n_p, both divided by the largest radius.

    Without frames everything is zero, the "has geometry" flags included."""
    if frames is None:
        return np.zeros((d, 3), dtype=np.float32), np.zeros((d, d, 8), dtype=np.float32)
    frames = np.asarray(frames, dtype=np.float64)
    c, n = frames[:, :3], frames[:, 3:6]
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rad = np.linalg.norm(c, axis=1)
    big = float(rad.max()) or 1.0
    u = c / np.maximum(rad, 1e-12)[:, None]
    tok = np.stack([np.ones(d), rad / big, (u * n).sum(1)], 1)
    cos = np.clip(u @ u.T, -1.0, 1.0)
    p2 = (3 * cos**2 - 1) / 2
    p3 = (5 * cos**3 - 3 * cos) / 2
    p4 = (35 * cos**4 - 30 * cos**2 + 3) / 8
    diff = c[None, :, :] - c[:, None, :]                                   # c_q - c_p
    rel = np.stack([np.ones((d, d)), cos, p2, p3, p4, n @ n.T, np.linalg.norm(diff, axis=-1) / big,
                    (diff * n[:, None, :]).sum(-1) / big], -1)
    return tok.astype(np.float32), rel.astype(np.float32)


# -- generators: the turning regions ----------------------------------------------------------------------------

def generator_families(gens: np.ndarray, max_order: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                         np.ndarray]:
    """Group the primitive moves (point gather tables, (M, n)) into generators: moves that are powers of one
    permutation turn one region, like U, U2 and U'. Returns the generator of every move (M,), its signed amount
    (M,) in (-order/2, order/2], and per generator its order (G,) and its canonical move (G,), the one of amount 1.

    This needs no geometry: the Tangram's U, U', D, D', F, R, L give 5 generators and the Maltese's U, U', L, L',
    F, F' give 3."""
    gens = np.asarray(gens)
    m = len(gens)
    family = np.full(m, -1, dtype=np.int64)
    amount = np.zeros(m, dtype=np.int64)
    orders: list[int] = []
    canon: list[int] = []
    for i in range(m):
        if family[i] >= 0:
            continue
        order = _perm_order(gens[i])
        g = len(orders)
        orders.append(order)
        canon.append(i)
        family[i], amount[i] = g, 1
        powers: dict[bytes, int] = {}
        cur = gens[i].copy()
        for k in range(1, min(order, max_order)):
            powers.setdefault(cur.tobytes(), k)
            cur = cur[gens[i]]
        for j in range(i + 1, m):
            k = powers.get(gens[j].tobytes()) if family[j] < 0 else None
            if k is not None:
                family[j] = g
                amount[j] = k if k <= order // 2 else k - order
    return family, amount, np.asarray(orders, dtype=np.int64), np.asarray(canon, dtype=np.int64)


def _perm_order(perm: np.ndarray) -> int:
    return int(np.lcm.reduce(np.unique(cycle_lengths(perm))))


def rotation_axis(rotation: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The axis of a move of a 3D model by the right-hand rule: its region turns by a positive angle about it.
    The axis lies along the region's normal; a half turn has no sense, and gets the normal itself."""
    r = np.asarray(rotation, dtype=float)
    n = np.asarray(normal, dtype=float)
    n = n / max(np.linalg.norm(n), 1e-12)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])      # 2 sin(angle) * axis
    s = float(w @ n)
    return n if abs(s) < 1e-9 else n * np.sign(s)


def rigid_axes(puzzle, centres: np.ndarray, tol: float = 1e-4) -> dict:
    """Move name -> rotation axis (right-hand rule), for every move of a tables puzzle that is a rigid rotation of
    the positions it moves about the centre. The rotation is fitted to where each moved position's content goes
    (Kabsch); a move it does not fit to within ``tol`` of the puzzle's radius gets no axis. David's Gear's U, F and L
    are rigid turns; its G twists every corner about its own diagonal and turns the centres, so it has none."""
    centres = np.asarray(centres, dtype=float)
    big = float(np.linalg.norm(centres, axis=1).max()) or 1.0
    out: dict = {}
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


def generator_features(model: PointModel, p_dest: np.ndarray, p_shift: np.ndarray, frames: np.ndarray | None,
                       axes: dict | None) -> dict:
    """Everything static about the generators: per generator (G, F_GEN), per position and generator (D, G, F_PG),
    per pair of generators (G, G, F_GG), and the move -> generator map. ``axes`` maps a move's name to its axis
    (right-hand rule). The geometric columns are filled per generator: a generator whose move has no axis (David's
    Gear's G, which twists every corner about its own diagonal; a tile puzzle's slides), or any generator when there
    are no frames, has them zero and its "has axis" flag 0. A puzzle whose generators all have axes gets the same
    numbers as before the flag was per generator."""
    family, amount, order, canon = generator_families(model.gens)
    d = p_dest.shape[1]
    g = len(order)
    moved = np.stack([(p_dest[c] != np.arange(d)) | (p_shift[c] != 0) for c in canon], 1)        # (D, G)
    cyc = np.stack([cycle_lengths(p_dest[c]) for c in canon], 1) / order[None, :]
    names = tuple(model.move_names)
    has = np.array([axes is not None and frames is not None and names[c] in axes for c in canon], dtype=bool)
    gen = np.stack([np.log(order) / np.log(12.0), order == 2, moved.mean(0),
                    np.bincount(family, minlength=g) / order, has.astype(float)], 1)
    pg = np.zeros((d, g, F_PG))
    pg[..., 0] = moved
    pg[..., 1] = np.where(moved, cyc, 0.0)
    gg = np.zeros((g, g, F_GG))
    gg[..., 0] = np.eye(g)
    pts = np.asarray(model.gens)
    for i in range(g):
        for j in range(g):
            a, b = pts[canon[i]], pts[canon[j]]
            gg[i, j, 1] = float(np.array_equal(a[b], b[a]))
            both, either = (moved[:, i] & moved[:, j]).sum(), (moved[:, i] | moved[:, j]).sum()
            gg[i, j, 5] = both / max(either, 1)
    if has.any():
        ax = np.stack([np.asarray(axes[names[c]], dtype=float) if h else np.zeros(3) for c, h in zip(canon, has)])
        ax /= np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-12)
        f = np.asarray(frames, dtype=float)
        c, n = f[:, :3], f[:, 3:6]
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        rad = np.linalg.norm(c, axis=1)
        big = float(rad.max()) or 1.0
        u = c / np.maximum(rad, 1e-12)[:, None]
        cos = u @ ax.T                                                         # (D, G)
        along = c @ ax.T
        off = np.linalg.norm(c[:, None, :] - along[..., None] * ax[None], axis=-1) / big
        col = has[None, :]
        pg[..., 2] = col
        pg[..., 3] = np.where(col, cos, 0.0)
        pg[..., 4] = np.where(col, np.abs(cos), 0.0)
        pg[..., 5] = np.where(col, off, 0.0)
        pg[..., 6] = np.where(col, n @ ax.T, 0.0)
        dot = ax @ ax.T
        both = has[:, None] & has[None, :]
        gg[..., 2] = both
        gg[..., 3] = np.where(both, dot, 0.0)
        gg[..., 4] = np.where(both, np.abs(dot), 0.0)
    return dict(family=family, amount=amount, order=order, canon=canon, gen=gen.astype(np.float32),
                pg=pg.astype(np.float32), gg=gg.astype(np.float32), moved=moved)


def action_features(words, family: np.ndarray, amount: np.ndarray, order: np.ndarray, cost: np.ndarray,
                    moved: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Static facts of every action from its word of primitive moves: per action and generator (A, G, F_AG): does
    the word use it, its share of the word's turns, the net turn as an angle, and the mean place of its turns in
    the word; and per action (A, F_ACT)."""
    a, g = len(words), len(order)
    ag = np.zeros((a, g, F_AG))
    act = np.zeros((a, F_ACT))
    mean_cost = max(float(np.mean(cost)), 1e-9)
    for i, w in enumerate(words):
        w = [int(x) for x in w]
        n = max(len(w), 1)
        turns = np.zeros(g)
        net = np.zeros(g)
        place = np.zeros(g)
        for t, mv in enumerate(w):
            f = family[mv]
            turns[f] += abs(amount[mv])
            net[f] += amount[mv]
            place[f] += (t + 0.5) / n * abs(amount[mv])
        used = turns > 0
        angle = 2 * np.pi * net / order
        ag[i, :, 0] = used
        ag[i, :, 1] = turns / max(turns.sum(), 1)
        ag[i, :, 2] = np.where(used, np.cos(angle), 0.0)
        ag[i, :, 3] = np.where(used, np.sin(angle), 0.0)
        ag[i, :, 4] = np.where(used, place / np.maximum(turns, 1), 0.0)
        act[i] = [cost[i] / mean_cost, len(w) == 1, moved[i].mean(), np.log(n) / np.log(64.0), used.sum() / g]
    return ag.astype(np.float32), act.astype(np.float32)


# -- the spec ------------------------------------------------------------------------------------------------

@dataclass
class TokenSpec:
    """One puzzle as the network sees it: static token and pair features, and the effect of every action of the
    ``WholePuzzle`` it was built from (in that puzzle's action order)."""
    name: str
    goal: np.ndarray            # (D,) visible goal
    modulus: np.ndarray         # (D,) the GatherPuzzle's modulus per coordinate
    counter: np.ndarray         # (D,) bool: a counter (moves add to it), not a colour
    empty: int                  # visible value of a position with no sticker, -1 if the puzzle has none
    orbit: np.ndarray           # (D,) orbit of each coordinate
    tok: np.ndarray             # (D, F_TOK) float32
    rel: np.ndarray             # (D, D, F_REL) float32
    match_mask: np.ndarray      # (D, D) bool: colour coordinates in one orbit, where M_pq is defined
    src: np.ndarray             # (A, D) the actions as coordinate maps
    add: np.ndarray             # (A, D)
    dest: np.ndarray            # (A, D) ... and as effects
    shift: np.ndarray           # (A, D)
    cost: np.ndarray            # (A,) float32, in primitive moves
    primitive: np.ndarray       # (A,) bool: the action is one primitive move
    moved: np.ndarray           # (A, D) bool: the action changes this coordinate
    phi: np.ndarray             # (A, D, F_PHI) float16: static descriptor of each moved coordinate (zero elsewhere)
    dist: np.ndarray            # (D, D) int16: the fewest primitive moves carrying the content of p to q
                                # (``graph_distances``, DIST_CAP when it takes that many or more)
    gen: np.ndarray             # (G, F_GEN) float32: the generator tokens (group 2)
    pg: np.ndarray              # (D, G, F_PG) float32: position-generator relations
    gg: np.ndarray              # (G, G, F_GG) float32: generator-generator relations
    ag: np.ndarray              # (A, G, F_AG) float32: each action's word over the generators
    act: np.ndarray             # (A, F_ACT) float32: static facts of each action

    @property
    def n_tokens(self) -> int:
        return len(self.goal)

    @property
    def n_generators(self) -> int:
        return len(self.gen)

    @property
    def n_actions(self) -> int:
        return len(self.cost)


def build_token_spec(wp: WholePuzzle, frames: np.ndarray | None = None, empty: int | None = None,
                     name: str | None = None, axes: dict | None = None) -> TokenSpec:
    """The spec of the whole puzzle ``wp``. ``frames`` (D, 6) gives each coordinate's position (centre, normal)
    when the puzzle has a 3D model. ``empty`` is the visible value of a position with no sticker. ``axes`` maps
    each primitive move's name to its rotation axis (right-hand rule), for the generator tokens."""
    model = wp.ladder.model
    puzzle = model.puzzle
    d = puzzle.dim
    if frames is not None and len(frames) != d:
        raise ValueError(f"{len(frames)} frames for {d} coordinates")
    goal = puzzle.goal.astype(np.int64)
    modulus = puzzle.modulus.astype(np.int64)
    counter = model.count > 1
    empty_value = -1 if empty is None else int(empty)

    # the primitive moves as effects: orbits, pieces, distances, cycles
    p_src, p_add = coordinate_maps(model, model.gens)
    p_dest, p_shift = effects(p_src, p_add)
    orbit = coordinate_orbits(p_dest)
    size = np.bincount(orbit)[orbit]
    piece = glued(p_dest, orbit)
    dist = graph_distances(p_dest)
    cyc = np.stack([cycle_lengths(g) for g in p_dest])                     # (M, D)
    bins = np.digitize(cyc, CYCLE_BINS, right=True)                       # 0 .. len(CYCLE_BINS)
    hist = np.stack([(bins == b).mean(0) for b in range(len(CYCLE_BINS) + 1)], 1)
    same_orbit = orbit[:, None] == orbit[None, :]
    same_goal = (goal[:, None] == goal[None, :]) & same_orbit
    geo_tok, geo_rel = geometry_features(frames, d)

    tok = np.concatenate([
        np.stack([counter.astype(float),
                  np.where(counter, np.log2(np.maximum(modulus, 1)) / 8, 0.0),
                  np.log(size) / math.log(max(d, 2)),
                  piece.sum(1) / 8.0,
                  same_goal.sum(1) / size,
                  (goal == empty_value).astype(float),
                  (cyc > 1).mean(0)], 1),
        hist, geo_tok], 1).astype(np.float32)
    far = dist >= DIST_CAP
    rel = np.concatenate([
        np.stack([same_orbit, piece & ~np.eye(d, dtype=bool), np.eye(d, dtype=bool),
                  dist == 1, dist == 2, dist == 3, np.where(far, 0.0, np.exp(-dist / 2.0)), far, same_goal],
                 -1).astype(np.float32),
        geo_rel], -1).astype(np.float32)
    match_mask = same_orbit & ~counter[:, None] & ~counter[None, :]

    # every action of the whole puzzle
    src, add = coordinate_maps(model, wp.actions.tables)
    dest, shift = effects(src, add)
    cost = wp.actions.costs.astype(np.float32)
    primitive = np.array([len(w) == 1 for w in wp.actions.words])
    moved = (dest != np.arange(d)[None, :]) | (shift != 0)
    a = len(cost)
    ar = np.arange(d)[None, :]
    angle = 2 * np.pi * shift / np.maximum(modulus, 1)[None, :]
    phi = np.concatenate([
        np.broadcast_to(tok[None], (a, d, F_TOK)),
        tok[dest],
        rel[ar, dest],
        (goal[dest] == goal[None, :])[..., None],
        np.where(counter[None, :], np.cos(angle), 0.0)[..., None],
        np.where(counter[None, :], np.sin(angle), 0.0)[..., None],
        np.broadcast_to((cost / max(float(cost.mean()), 1e-9))[:, None, None], (a, d, 1)),
        np.broadcast_to(primitive[:, None, None], (a, d, 1)),
        np.ones((a, d, 1)),
    ], -1)
    phi = np.where(moved[..., None], phi, 0.0).astype(np.float16)
    assert phi.shape[-1] == F_PHI
    gf = generator_features(model, p_dest, p_shift, frames, axes)
    ag, act = action_features(wp.actions.words, gf["family"], gf["amount"], gf["order"], cost, moved)
    return TokenSpec(name=name or puzzle.name, goal=goal.astype(np.uint8), modulus=modulus, counter=counter,
                     empty=empty_value, orbit=orbit, tok=tok, rel=rel, match_mask=match_mask,
                     src=src, add=add, dest=dest, shift=shift, cost=cost, primitive=primitive, moved=moved, phi=phi,
                     dist=dist.astype(np.int16), gen=gf["gen"], pg=gf["pg"], gg=gf["gg"], ag=ag, act=act)


def permute_tokens(spec: TokenSpec, perm: np.ndarray) -> TokenSpec:
    """The same puzzle with its coordinates renumbered: new coordinate i is old coordinate perm[i]. For tests:
    the network's outputs must not change."""
    perm = np.asarray(perm)
    inv = np.argsort(perm)
    return replace(spec, goal=spec.goal[perm], modulus=spec.modulus[perm], counter=spec.counter[perm],
                   orbit=spec.orbit[perm], tok=spec.tok[perm], rel=spec.rel[np.ix_(perm, perm)],
                   match_mask=spec.match_mask[np.ix_(perm, perm)],
                   src=inv[spec.src[:, perm]], add=spec.add[:, perm], dest=inv[spec.dest[:, perm]],
                   shift=spec.shift[:, perm], moved=spec.moved[:, perm], phi=spec.phi[:, perm],
                   dist=spec.dist[np.ix_(perm, perm)], pg=spec.pg[perm])


def permute_generators(spec: TokenSpec, perm: np.ndarray) -> TokenSpec:
    """The same puzzle with its generators renumbered (new generator i is old perm[i]). For tests."""
    perm = np.asarray(perm)
    return replace(spec, gen=spec.gen[perm], pg=spec.pg[:, perm], gg=spec.gg[np.ix_(perm, perm)],
                   ag=spec.ag[:, perm])


def frames_for(entry_name: str) -> tuple[np.ndarray | None, int | None]:
    """Position frames and the empty value of a registered puzzle with a 3D model, else (None, None)."""
    frames, empty, _ = geometry_for(entry_name)
    return frames, empty


def geometry_axes(geometry) -> dict:
    """Move name -> rotation axis of a compiled 3D model (``core.geometry.Geometry``)."""
    return {m.name: rotation_axis(m.rotation, m.normal) for m in geometry.moves}


def geometry_for(entry_name: str) -> tuple[np.ndarray | None, int | None, dict | None]:
    """Position frames, the empty value and the move axes of a registered puzzle with a 3D model, else Nones.

    The Maltese's frames come from its model (puzzles/maltese_gear/geometry.py): the sticker centroids, and as the
    normal the face axis nearest to each centroid. That is exact for the face stickers; a gear's cap is tilted
    22.5 deg from it."""
    if entry_name in ("tangram_extreme", "tangram_original"):
        from puzzles.tangram.puzzle import compiled

        c = compiled(entry_name.split("_", 1)[1])
        return c.frames, int(c.empty), geometry_axes(c.geometry)
    if entry_name == "maltese":
        from puzzles.maltese_gear import geometry as mg

        c = mg.coordinate_centroids()
        big = np.argmax(np.abs(c), axis=1)
        n = np.zeros_like(c)
        n[np.arange(len(c)), big] = np.sign(c[np.arange(len(c)), big])
        names = ("U", "U'", "L", "L'", "F", "F'")
        return np.concatenate([c, n], 1), None, dict(zip(names, mg.move_axes()))
    if entry_name in ("davids_gear", "davids_gear_cube"):
        return davids_gear_geometry()
    return None, None, None


FACE_NORMALS = {"U": (0, 1, 0), "D": (0, -1, 0), "F": (0, 0, 1), "B": (0, 0, -1), "R": (1, 0, 0), "L": (-1, 0, 0)}


def davids_gear_geometry(path: str | None = None) -> tuple[np.ndarray, None, dict]:
    """David's Gear Cube's frames and axes from its exported tables (puzzles/davids_gear/tables.json, from the 3D
    model): each position's real sticker centroid (``centroid_3d``, not the unit-sphere projection, so the radii vary
    as the Maltese's and the corpus's do) and its face's outward normal; the axes of its rigid moves by
    ``rigid_axes``. G gets none (it is not one rotation)."""
    import json
    from pathlib import Path

    from core.puzzle_io import load_tables

    p = Path(path) if path else Path(__file__).resolve().parents[1] / "puzzles" / "davids_gear" / "tables.json"
    data = json.loads(p.read_text())
    pos = sorted(data["positions"], key=lambda r: r["index"])
    c = np.array([r["centroid_3d"] for r in pos], dtype=float)
    n = np.array([FACE_NORMALS[r["face"]] for r in pos], dtype=float)
    puzzle, _names = load_tables(p)
    return np.concatenate([c, n], 1), None, rigid_axes(puzzle, c)


# -- paired states on a torch device ------------------------------------------------------------------------

class _PairSteps:
    """The ``tq`` of a ``TorchPair``: stepping, goal, hash and goal test on paired states."""

    def __init__(self, tp: "TorchPair") -> None:
        self.tp = tp
        tq = tp.tw.tq
        self.costs = tq.costs
        self.inverse = tq.inverse
        self.n_actions = tq.n_actions
        self.goal = torch.cat([tq.goal, tp.vgoal] + ([tp.pview.goal.to(torch.uint8)] if tp.pview is not None else []))
        self.n_slots = tp.n_slots + tp.D + tp.T
        gen = torch.Generator().manual_seed(20261127)
        self.hash_vec = torch.randint(1, 2**62, (tp.D,), dtype=torch.int64, generator=gen).to(tp.device)

    def goal_batch(self, n: int) -> torch.Tensor:
        return self.goal.expand(n, self.n_slots).clone()

    def step(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Apply actions[i] (global ids) to states[i]."""
        tp = self.tp
        s = tp.n_slots
        q = tp.tw.tq.step(states[:, :s], actions)
        v = states[:, s:tp.v_end].gather(1, tp.vsrc[actions]).to(torch.int16) + tp.vadd[actions]
        parts = [q, torch.remainder(v, tp.vmod).to(torch.uint8)]
        if tp.pview is not None:
            parts.append(tp.pview.step(states[:, tp.v_end:], actions))
        return torch.cat(parts, 1)

    def hash(self, states: torch.Tensor) -> torch.Tensor:
        return (states[:, self.tp.n_slots:self.tp.v_end].long() * self.hash_vec).sum(dim=-1)

    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        return (states[:, self.tp.n_slots:self.tp.v_end] == self.tp.vgoal).all(dim=-1)


class TorchPair:
    """A ``WholePuzzle`` and its ``TokenSpec`` on a torch device, with states [whole feature vector | visible state].

    It offers ``TorchWhole``'s interface, so ``core.whole.PhaseSampler`` and ``phased_beam_search`` run on it
    unchanged. It also holds what the network reads about the puzzle (``token_inputs``, ``child_features``)."""

    def __init__(self, wp: WholePuzzle, spec: TokenSpec, device: str | torch.device, pieces=None) -> None:
        """``pieces``, a ``core.pieces.PieceSpec``, adds the piece classes as a third part of every state:
        [whole feature vector | visible state | piece classes]."""
        if spec.n_actions != len(wp.actions):
            raise ValueError("the spec was built for another set of actions")
        self.wp, self.spec, self.pieces_spec = wp, spec, pieces
        self.tw = TorchWhole(wp, device)
        tw = self.tw
        self.device = dev = tw.device
        self.K, self.n_slots, self.D = tw.K, tw.n_slots, spec.n_tokens
        self.ids, self.walk_ids, self.walk_inv, self.costs = tw.ids, tw.walk_ids, tw.walk_inv, tw.costs
        self.ranges, self.n_slots_per_phase = tw.ranges, tw.n_slots_per_phase
        self.scale = float(wp.quotient.costs.mean())
        # the visible half's dynamics
        self.vsrc = torch.as_tensor(spec.src, dtype=torch.long, device=dev)
        self.vadd = torch.as_tensor(spec.add, dtype=torch.int16, device=dev)
        self.vmod = torch.as_tensor(spec.modulus, dtype=torch.int16, device=dev)
        self.vgoal = torch.as_tensor(spec.goal, dtype=torch.uint8, device=dev)
        self.vsrc_k = [self.vsrc[i] for i in self.ids]
        self.vadd_k = [self.vadd[i] for i in self.ids]
        self.v_end = self.n_slots + self.D
        self.pview = None
        if pieces is not None:
            from core.pieces import PieceView

            self.pview = PieceView(pieces, self.ids, self.scale, dev)
        self.T = 0 if pieces is None else pieces.n_tokens
        self.tq = _PairSteps(self)
        # what the network reads
        self.tok = torch.as_tensor(spec.tok, dtype=torch.float32, device=dev)
        self.rel = torch.as_tensor(spec.rel, dtype=torch.float32, device=dev)
        self.match_mask = torch.as_tensor(spec.match_mask, dtype=torch.bool, device=dev)
        self.orbit_size = torch.as_tensor(np.bincount(spec.orbit)[spec.orbit], dtype=torch.float32, device=dev)
        self.counter = torch.as_tensor(spec.counter, dtype=torch.bool, device=dev)
        # home[p * 256 + v]: the fewest moves carrying colour v at p to a position of p's orbit whose goal colour
        # is v (DIST_CAP if none). Built from the goal, so a spec with renamed colours gets its own.
        cand = torch.where(self.match_mask, torch.as_tensor(spec.dist, dtype=torch.long, device=dev),
                           torch.full((self.D, self.D), DIST_CAP, dtype=torch.long, device=dev))
        goal_q = torch.as_tensor(spec.goal, dtype=torch.long, device=dev)[None, :].expand(self.D, -1)
        home = torch.full((self.D, 256), DIST_CAP, dtype=torch.long, device=dev)
        self.home = home.scatter_reduce(1, goal_q, cand, reduce="amin").reshape(-1)
        self.home_base = torch.arange(self.D, device=dev) * 256
        phi = torch.as_tensor(spec.phi, device=dev)
        moved = torch.as_tensor(spec.moved, dtype=torch.bool, device=dev)
        self.phi = [phi[i] for i in self.ids]                       # (A_k, D, F_PHI) float16
        self.moved = [moved[i] for i in self.ids]                   # (A_k, D)
        # groups 2 and 3 (static)
        self.gen = torch.as_tensor(spec.gen, dtype=torch.float32, device=dev)          # (G, F_GEN)
        self.pg = torch.as_tensor(spec.pg, dtype=torch.float32, device=dev)            # (D, G, F_PG)
        self.gg = torch.as_tensor(spec.gg, dtype=torch.float32, device=dev)            # (G, G, F_GG)
        ag = torch.as_tensor(spec.ag, dtype=torch.float32, device=dev)
        act = torch.as_tensor(spec.act, dtype=torch.float32, device=dev)
        self.ag = [ag[i] for i in self.ids]                         # (A_k, G, F_AG)
        self.act = [act[i] for i in self.ids]                       # (A_k, F_ACT)
        dest = torch.as_tensor(spec.dest, dtype=torch.long, device=dev)
        shift = torch.as_tensor(spec.shift, dtype=torch.int16, device=dev)
        self.dest_k = [dest[i] for i in self.ids]                   # (A_k, D): where the content of p goes
        self.shift_k = [shift[i] for i in self.ids]                 # (A_k, D): how its counter moves

    # -- TorchWhole's interface ----------------------------------------------------------------------------------
    def unsolved(self, states: torch.Tensor) -> torch.Tensor:
        return self.tw.unsolved(states[:, :self.n_slots])

    def phase(self, states: torch.Tensor | None = None, unsolved: torch.Tensor | None = None) -> torch.Tensor:
        return self.tw.phase(None if states is None else states[:, :self.n_slots], unsolved)

    def legal_all_phase(self, states: torch.Tensor, k: int) -> torch.Tensor | None:
        """(n, A_k) bool, which of phase k's actions are legal (core/legality.py); None when all always are."""
        return self.tw.legal_all_phase(states[:, :self.n_slots], k)

    def legal_walk(self, states: torch.Tensor, k: int) -> torch.Tensor | None:
        return self.tw.legal_walk(states[:, :self.n_slots], k)

    def step_all_phase(self, states: torch.Tensor, k: int) -> torch.Tensor:
        """(n, S + D) -> (n, A_k, S + D): every state under every action of phase k."""
        s = self.n_slots
        q = self.tw.step_all_phase(states[:, :s], k)
        v = states[:, s:self.v_end][:, self.vsrc_k[k]].to(torch.int16) + self.vadd_k[k][None]
        parts = [q, torch.remainder(v, self.vmod).to(torch.uint8)]
        if self.pview is not None:
            parts.append(self.pview.step_all_phase(states[:, self.v_end:], k))
        return torch.cat(parts, -1)

    # -- states ---------------------------------------------------------------------------------------------
    def visible(self, states: torch.Tensor) -> torch.Tensor:
        return states[..., self.n_slots:self.v_end]

    def piece_state(self, states: torch.Tensor) -> torch.Tensor:
        """The piece classes of paired states (with ``pieces``)."""
        return states[..., self.v_end:]

    def pair_from_visible(self, state: np.ndarray) -> torch.Tensor:
        """The paired state of a visible state: its whole feature vector (decoded once) and the state itself."""
        ladder = self.wp.ladder
        lab = ladder.structure.decode(np.asarray(state))
        vec = self.wp.project(lab)
        parts = [np.asarray(vec, dtype=np.uint8).reshape(-1), np.asarray(state, dtype=np.uint8)]
        if self.pieces_spec is not None:
            parts.append(np.asarray(self.pieces_spec.quotient.project(lab), dtype=np.uint8).reshape(-1))
        row = np.concatenate(parts)
        return torch.as_tensor(row, dtype=torch.uint8, device=self.device)

    # -- what the network reads -----------------------------------------------------------------------------
    def token_inputs(self, vis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token dynamic features (B, D, F_DYN) and the colour-match relation M (B, D, D) of visible states."""
        match = (vis[:, :, None] == self.vgoal[None, None, :]) & self.match_mask[None]
        correct = vis == self.vgoal
        empty = vis == self.spec.empty if self.spec.empty >= 0 else torch.zeros_like(correct)
        delta = torch.remainder(vis.to(torch.int16) - self.vgoal.to(torch.int16), self.vmod).float()
        angle = 2 * math.pi * delta / self.vmod.float()
        cos = torch.where(self.counter, torch.cos(angle), torch.zeros_like(angle))
        sin = torch.where(self.counter, torch.sin(angle), torch.zeros_like(angle))
        share = match.float().sum(-1) / self.orbit_size
        return torch.stack([correct.float(), empty.float(), cos, sin, share], -1), match

    def home_distance(self, vis: torch.Tensor) -> torch.Tensor:
        """(B, D): for each colour coordinate, the fewest moves carrying its content to a position of its orbit where
        that colour belongs, 0 when it is correct (and 0 for counters)."""
        d = self.home[self.home_base + vis.long()]
        return torch.where(self.counter, torch.zeros_like(d), d)

    def home_inputs(self, vis: torch.Tensor) -> torch.Tensor:
        """(B, D, F_HOME): ``home_distance`` encoded as the pair relations encode distances; zero for counters."""
        d = self.home_distance(vis)
        far = (d >= DIST_CAP) & ~self.counter
        near = torch.where(far | self.counter, torch.zeros((), device=d.device), torch.exp(-d.float() / 2))
        return torch.stack([(d == 1).float(), (d == 2).float(), (d == 3).float(), near, far.float()], -1)

    def effect_relations(self, vis: torch.Tensor, k: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """(B, A_k, D, F_EFF): what each action of phase k does to the content of each position p of visible states,
        exactly: is it moved; does it land home (its value at dest(p) is the goal there) having been wrong, leave
        home, or stay home; and, for a colour, the change of its home distance, over 4. Zero where p is not moved.
        These are the user's "where the stickers go", made to depend on the state."""
        dest, shift, moved = self.dest_k[k], self.shift_k[k], self.moved[k]
        v = vis.to(torch.int16)                                                   # (B, D)
        after = torch.remainder(v[:, None, :] + shift[None], self.vmod[dest][None])   # (B, A, D) value at dest(p)
        lands = after == self.vgoal[dest][None].to(torch.int16)
        was = (vis == self.vgoal)[:, None, :]
        m = moved[None]
        vl = vis.long()
        before = self.home[self.home_base[None, :] + vl]                          # (B, D)
        at_dest = self.home[(dest * 256)[None] + vl[:, None, :]]                  # (B, A, D)
        colour = (~self.counter)[None, None, :]
        dh = torch.where(m & colour, (at_dest - before[:, None, :]).to(dtype) / 4, torch.zeros((), dtype=dtype,
                                                                                            device=vis.device))
        out = torch.stack([m.expand_as(lands), m & lands & ~was, m & ~lands & was, m & lands & was], -1).to(dtype)
        return torch.cat([out, dh[..., None]], -1)

    def child_features(self, parents: torch.Tensor, kids: torch.Tensor, k: int,
                       baseline: TorchBaseline, home: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact features of every child (n, A_k, F_X, plus F_X_HOME with ``home``), and H of every child (n, A_k),
        for parents in phase k. ``kids`` is ``step_all_phase(parents, k)``."""
        s = self.n_slots
        n, a = kids.shape[0], kids.shape[1]
        u_p = self.tw.unsolved(parents[:, :s])
        ph_p = self.tw.phase(unsolved=u_p)
        h_p = baseline(u_p, ph_p)
        flat = kids.reshape(n * a, -1)
        u_c = self.tw.unsolved(flat[:, :s])
        ph_c = self.tw.phase(unsolved=u_c)
        h_c = baseline(u_c, ph_c).reshape(n, a)
        e = self.v_end
        right_p = (parents[:, s:e] == self.vgoal).sum(1).float()
        right_c = (flat[:, s:e] == self.vgoal).reshape(n, a, -1)
        goal_c = right_c.all(-1)
        x = torch.stack([(h_c - h_p[:, None]) / self.scale,
                         (right_c.sum(-1).float() - right_p[:, None]) / 8.0,
                         (ph_c.reshape(n, a) - ph_p[:, None]).float(),
                         goal_c.float(),
                         (self.costs[k] / self.scale)[None, :].expand(n, a)], -1)
        if home:                                          # CHILD_HOME_FEATURES: the change of the summed distances
            d_p = self.home_distance(parents[:, s:e]).sum(1).float()
            d_c = self.home_distance(flat[:, s:e]).sum(1).float().reshape(n, a)
            x = torch.cat([x, ((d_c - d_p[:, None]) / 8.0)[..., None]], -1)
        return x, h_c
