"""What a puzzle's moves say about its coordinates: orbits, pieces, distances, turning regions, and 3D invariants.

Everything here is computed from the moves alone, and from the coordinates' frames when the puzzle has a 3D model, so that a
network can be told about any puzzle in the same terms (``deeprubik.tokens.spec``, ``deeprubik.tokens.pieces``)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from deeprubik.algebra.perm_model import PointModel

DIST_CAP = 15                        # position-graph distances at or beyond this count as unreachable

# one generator per turning region: its primitive moves are powers of one permutation
GEN_FEATURES = ("log order", "half turn", "share moved", "moves in family", "has geometry")
POS_GEN_FEATURES = ("moved by", "cycle share", "has geometry", "cos to axis", "abs cos to axis", "off axis",
                    "normal . axis")
GEN_GEN_FEATURES = ("self", "commute", "has geometry", "axis cos", "axis abs cos", "overlap")
# one row per action: its word over the generators, and static facts about it
ACT_GEN_FEATURES = ("uses", "turn share", "net cos", "net sin", "mean place")
ACT_FEATURES = ("cost", "primitive", "share moved", "log length", "generators used")
F_GEN, F_PG, F_GG = len(GEN_FEATURES), len(POS_GEN_FEATURES), len(GEN_GEN_FEATURES)
F_AG, F_ACT = len(ACT_GEN_FEATURES), len(ACT_FEATURES)


# -- coordinates and effects -----------------------------------------------------------------------------------------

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


# -- structure of the coordinates ------------------------------------------------------------------------------------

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


# -- generators: the turning regions ---------------------------------------------------------------------------------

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


@dataclass(frozen=True)
class Generators:
    """The turning regions of a puzzle and what a network reads about them."""
    family: np.ndarray           # (M,) generator of every primitive move
    amount: np.ndarray           # (M,) its signed amount
    order: np.ndarray            # (G,)
    canon: np.ndarray            # (G,) the move of amount 1
    gen: np.ndarray              # (G, F_GEN)
    pg: np.ndarray               # (D, G, F_PG)
    gg: np.ndarray               # (G, G, F_GG)
    moved: np.ndarray            # (D, G) bool


def generator_features(model: PointModel, p_dest: np.ndarray, p_shift: np.ndarray, frames: np.ndarray | None,
                       axes: Mapping[str, np.ndarray] | None) -> Generators:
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
    if axes is not None and frames is not None and has.any():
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
    return Generators(family=family, amount=amount, order=order, canon=canon, gen=gen.astype(np.float32),
                      pg=pg.astype(np.float32), gg=gg.astype(np.float32), moved=moved)


def action_features(words: Sequence[Sequence[int]], generators: Generators, cost: np.ndarray,
                    moved: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Static facts of every action from its word of primitive moves: per action and generator (A, G, F_AG): does
    the word use it, its share of the word's turns, the net turn as an angle, and the mean place of its turns in
    the word; and per action (A, F_ACT)."""
    family, amount, order = generators.family, generators.amount, generators.order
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
