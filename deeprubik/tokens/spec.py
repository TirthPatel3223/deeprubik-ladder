"""One puzzle as a token network sees it, sticker by sticker (docs/universal_network.md, section 3).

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
(``deeprubik.algebra.perm_model``). It acts on the coordinates as child[j] = (s[src[j]] + add[j]) mod q[j]: the content of
src[j] arrives at j, and a counter's value moves by add[j] (``coordinate_maps``). The network sees it the other
way round (``effects``): the content of i goes to dest[i], and its counter moves by shift[i]. The user's
"start -> end vectors" of a move are the relations between i and dest[i].

**Home distances (optional, ``TokenNetConfig.home``).** The same vectors on the state side:
- each colour coordinate gets the fewest moves that carry its content to a position of its orbit where that colour
  belongs (``home_inputs``), like the Manhattan distance of a sliding tile;
- each child gets the change of their sum (``child_features``).
They are computed from M and the position graph alone, so token order and colour labels still do not matter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from deeprubik.io.geometry import Placement
from deeprubik.tokens.structure import (
    DIST_CAP,
    action_features,
    coordinate_maps,
    coordinate_orbits,
    cycle_lengths,
    effects,
    generator_features,
    geometry_features,
    glued,
    graph_distances,
)
from deeprubik.whole.puzzle import WholePuzzle

SPEC_VERSION = 1
CYCLE_BINS = (1, 2, 3, 4, 5, 6, 8)   # histogram of cycle lengths: 1 .. 6, 7-8, and longer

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
# what an action does to the content of each position, in the state it is taken in
EFFECT_FEATURES = ("moved", "lands home", "leaves home", "stays home", "delta home")
F_TOK, F_REL, F_DYN, F_X = len(TOKEN_FEATURES), len(RELATION_FEATURES), len(DYNAMIC_FEATURES), len(CHILD_FEATURES)
F_HOME, F_X_HOME, F_EFF = len(HOME_FEATURES), len(CHILD_HOME_FEATURES), len(EFFECT_FEATURES)
F_PHI = 2 * F_TOK + F_REL + 6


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


def build_token_spec(wp: WholePuzzle, placement: Placement | None = None, name: str | None = None) -> TokenSpec:
    """The spec of the whole puzzle ``wp``; ``placement`` says where its coordinates are in space, if it has a 3D model."""
    placement = placement or Placement()
    frames, empty = placement.frames, placement.empty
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
    generators = generator_features(model, p_dest, p_shift, frames, placement.axes)
    ag, act = action_features(wp.actions.words, generators, cost, moved)
    return TokenSpec(name=name or puzzle.name, goal=goal.astype(np.uint8), modulus=modulus, counter=counter,
                     empty=empty_value, orbit=orbit, tok=tok, rel=rel, match_mask=match_mask,
                     src=src, add=add, dest=dest, shift=shift, cost=cost, primitive=primitive, moved=moved, phi=phi,
                     dist=dist.astype(np.int16), gen=generators.gen, pg=generators.pg, gg=generators.gg, ag=ag, act=act)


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
