"""Piece tokens: one token per piece slot, for every kind of piece of a puzzle (docs/universal_network.md, §3.3b).

The sticker tokens of ``deeprubik.tokens.spec`` see colours only through equality with the goal, so the network has to work
out for itself which stickers form a piece, which piece it is and how it is turned. On the Maltese it never did
(the token network stayed at the level of "pick the cheapest action"). Here that step is done exactly, for any
puzzle, by the structure analysis of deeprubik/algebra/structure.py, which finds the kinds of pieces (orbits), their slots and
their orientations from the moves alone.

**State.** For every non-trivial orbit, its ``full`` feature: per slot, the class of what it shows (which piece by
its look, and how it is turned). Identical-looking pieces have the same class, so nothing depends on which of
several twins is where. The classes are stepped exactly by every action (``deeprubik.ladder.quotient.Quotient``).

**Per token** (static): the orbit's size, the slot's size, how many look-alikes its solved piece has, and, with a 3D
model, the slot's radius and tilt. (Dynamic): is it correct; how far is the piece from the nearest slot where it
would look solved (identical twins included, orientation included), encoded like the sticker home distances; its
turn relative to that home, as an angle; and the share of the orbit's slots that are valid homes for it.

**Pairs** (attention bias): the same 17 relations as the sticker tokens, between slots: same orbit, glued (the
colour and the rotation of one gear), self, slot distances 1, 2, 3, exp(-d/2), unreachable, same solved look, and
the geometry invariants of the slots' centres and normals. Dynamic: H[b, q] = the piece in slot b would look solved
in slot q, the piece-level version of the colour match M.

**Distances** are exact: the fewest primitive moves that carry one of the piece's points to the reference position
of slot q such that q then shows its solved look. The point graph has one node per labelled point.

**Actions** act on piece tokens as on the feature classes: slot b's content goes to dest(b) and becomes class
lut[a, dest(b), class]. The effect relations of the action decoder (lands home, leaves home, stays home, change of
home distance) are therefore exact at the level of pieces.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from deeprubik.algebra.perm_model import PointModel
from deeprubik.io.geometry import Placement
from deeprubik.ladder.quotient import Quotient
from deeprubik.tokens.spec import F_REL
from deeprubik.tokens.structure import (
    DIST_CAP,
    action_features,
    generator_features,
    geometry_features,
    glued,
    graph_distances,
)
from deeprubik.whole.puzzle import WholePuzzle

PIECE_TOKEN_FEATURES = ("log slots in orbit", "slot size", "log classes", "look-alikes", "has geometry", "radius",
                        "tilt")
PIECE_DYNAMIC_FEATURES = ("correct", "turn cos", "turn sin", "turned", "home share", "home 1 move", "home 2 moves",
                          "home 3 moves", "exp(-home/2)", "home unreachable")
F_PTOK, F_PDYN = len(PIECE_TOKEN_FEATURES), len(PIECE_DYNAMIC_FEATURES)
F_PPHI = 2 * F_PTOK + F_REL + 4


@dataclass
class PieceSpec:
    """One puzzle's piece tokens (numpy). T tokens (slots of every orbit), C classes at most per slot."""
    quotient: Quotient          # the full feature of every orbit, under the whole puzzle's actions
    orbit: np.ndarray           # (T,) orbit of each slot
    goal: np.ndarray            # (T,) solved class
    radix: np.ndarray           # (T,) classes per slot
    tok: np.ndarray             # (T, F_PTOK)
    rel: np.ndarray             # (T, T, F_REL)
    home: np.ndarray            # (T, C) int16: fewest moves to a slot where this class's piece looks solved
    cand: np.ndarray            # (T, C, T) bool: it would look solved there
    turn: np.ndarray            # (T, C) float: its turn relative to the nearest such slot, in [0, 1)
    share: np.ndarray           # (T, C) float: share of the orbit's slots that are valid homes
    dest: np.ndarray            # (A, T): the slot each slot's content goes to
    moved: np.ndarray           # (A, T) bool
    lut_dest: np.ndarray        # (A, T, C) int16: class the content of slot b has at dest(b)
    phi: np.ndarray             # (A, T, F_PPHI) float16
    gen: np.ndarray
    pg: np.ndarray
    gg: np.ndarray
    ag: np.ndarray
    act: np.ndarray

    @property
    def n_tokens(self) -> int:
        return len(self.goal)


def _point_dest(model: PointModel) -> np.ndarray:
    """Primitive moves as destination maps of the points: the content at x goes to dest[g, x]."""
    gens = np.asarray(model.gens)
    dest = np.empty_like(gens)
    for g in range(len(gens)):
        dest[g, gens[g]] = np.arange(gens.shape[1])
    return dest


def build_piece_spec(wp: WholePuzzle, placement: Placement | None = None) -> PieceSpec:
    placement = placement or Placement()
    frames = placement.frames
    ladder = wp.ladder
    model, structure = ladder.model, ladder.structure
    features = [structure.feature(o, "full") for o in range(len(structure.orbits))]
    pq = Quotient(features, wp.actions, name="pieces")
    t = pq.n_slots
    c_max = pq.n_classes
    orbit = np.concatenate([np.full(f.n_slots, o) for o, f in enumerate(features)])
    base = np.concatenate([[0], np.cumsum([f.n_slots for f in features])])[:-1]
    ref = np.concatenate([f.orbit.ref_pos for f in features])                    # (T,) reference point of each slot
    slot_of_point = np.full(model.n, -1)
    for o, f in enumerate(features):
        slot_of_point[f.orbit.points] = base[o] + f.orbit.slot_of[f.orbit.points]

    pdest = _point_dest(model)
    dist_pt = graph_distances(pdest)                                              # (n, n)
    # the primitive moves on slots: where each slot's reference point goes, and how it is turned there
    sdest = slot_of_point[pdest[:, ref]]                                          # (M, T)
    turn_m = np.zeros_like(sdest)
    for o, f in enumerate(features):
        rng = slice(base[o], base[o] + f.n_slots)
        turn_m[:, rng] = f.orbit.index_in_slot[pdest[:, f.orbit.ref_pos]]

    # per slot and class: homes, distances, turns
    home = np.full((t, c_max), DIST_CAP, dtype=np.int16)
    cand = np.zeros((t, c_max, t), dtype=bool)
    turn = np.zeros((t, c_max))
    share = np.zeros((t, c_max))
    for o, f in enumerate(features):
        orb = f.orbit
        k = orb.k
        solved = [tuple(orb.pattern[q, orb.pieces[q, 0]].tolist()) for q in range(orb.n_pieces)]
        for b in range(orb.n_pieces):
            for cls in range(int(f.radix[b])):
                xs = np.flatnonzero(f.table[b] == cls)
                if xs.size == 0:
                    continue
                x = int(xs[0])                                                    # one content showing this class
                labels = orb.arrangement[b, x]                                    # label at each of slot b's positions
                best, best_turn, own_turn = DIST_CAP, 0.0, None
                for q in range(orb.n_pieces):
                    rq = int(orb.pieces[q, 0])
                    for tt in range(k):
                        z = int(labels[tt])                                       # label at position pieces[b, tt]
                        if orb.arrangement[q, z, 0] < 0 or tuple(orb.pattern[q, z].tolist()) != solved[q]:
                            continue                                              # z at q's reference: not solved-looking
                        cand[base[o] + b, cls, base[o] + q] = True                # a valid home, at any distance
                        if q == b and own_turn is None:
                            own_turn = tt / k                                     # solved here once turned by tt
                        d = int(dist_pt[orb.pieces[b, tt], rq])
                        if d < best:
                            best, best_turn = d, tt / k
                home[base[o] + b, cls] = best
                # the turn against the piece's own slot when that is a valid home (a gear's rotation, a twin in a
                # twin's slot), else against the nearest home: against a neighbouring slot, two of a gear's four
                # rotations looked the same (measured 2026-11-29)
                turn[base[o] + b, cls] = best_turn if own_turn is None else own_turn
                share[base[o] + b, cls] = cand[base[o] + b, cls].sum() / orb.n_pieces

    # slot frames from the coordinate frames of their points
    slot_frames = None
    if frames is not None:
        f6 = np.asarray(frames, dtype=float)[model.coord]                         # (n, 6) per point
        slot_frames = np.zeros((t, 6))
        for o, f in enumerate(features):
            for b in range(f.n_slots):
                pts = f.orbit.pieces[b]
                c = f6[pts, :3].mean(0)
                nrm = f6[pts, 3:].mean(0)
                slot_frames[base[o] + b] = np.concatenate([c, nrm / max(np.linalg.norm(nrm), 1e-12)])
    geo_tok, geo_rel = geometry_features(slot_frames, t)

    look = np.array([cand[b, pq.goal[b]].sum() for b in range(t)], dtype=float)  # look-alikes of the solved piece
    n_orb = np.bincount(orbit)[orbit].astype(float)
    tok = np.concatenate([np.stack([np.log(n_orb) / math.log(max(t, 2)),
                                    np.array([features[o].orbit.k for o in orbit]) / 8.0,
                                    np.log(np.maximum(pq.radix, 1)) / math.log(256), look / n_orb], 1),
                          geo_tok], 1).astype(np.float32)
    sorb = orbit[:, None] == orbit[None, :]
    piece = glued(sdest, orbit)
    sdist = graph_distances(sdest)
    far = sdist >= DIST_CAP
    same_look = np.stack([cand[b, pq.goal[b]] for b in range(t)]) & sorb
    rel = np.concatenate([np.stack([sorb, piece & ~np.eye(t, dtype=bool), np.eye(t, dtype=bool), sdist == 1,
                                    sdist == 2, sdist == 3, np.where(far, 0.0, np.exp(-sdist / 2.0)), far, same_look],
                                   -1).astype(np.float32), geo_rel], -1).astype(np.float32)

    # every action on the slots
    a = pq.n_actions
    dest = np.empty((a, t), dtype=np.int64)
    np.put_along_axis(dest, pq.src, np.broadcast_to(np.arange(t), (a, t)).copy(), axis=1)
    lut_dest = np.take_along_axis(pq.lut, dest[..., None], axis=1)               # (A, T, C)
    ident = np.arange(c_max)[None, None, :]
    valid = np.arange(c_max)[None, None, :] < pq.radix[None, :, None]
    moved = (dest != np.arange(t)[None]) | ((lut_dest != ident) & valid).any(-1)
    cost = wp.actions.costs.astype(np.float32)
    primitive = np.array([len(w) == 1 for w in wp.actions.words])
    ar = np.arange(t)[None, :]
    phi = np.concatenate([
        np.broadcast_to(tok[None], (a, t, F_PTOK)), tok[dest], rel[ar, dest],
        same_look[ar, dest][..., None].astype(np.float32),
        np.broadcast_to((cost / max(float(cost.mean()), 1e-9))[:, None, None], (a, t, 1)),
        np.broadcast_to(primitive[:, None, None], (a, t, 1)), np.ones((a, t, 1))], -1)
    phi = np.where(moved[..., None], phi, 0.0).astype(np.float16)
    assert phi.shape[-1] == F_PPHI

    generators = generator_features(model, sdest, turn_m, slot_frames, placement.axes)
    ag, act = action_features(wp.actions.words, generators, cost, moved)
    return PieceSpec(quotient=pq, orbit=orbit, goal=pq.goal.astype(np.int64), radix=pq.radix, tok=tok, rel=rel,
                     home=home, cand=cand, turn=turn, share=share, dest=dest, moved=moved,
                     lut_dest=lut_dest.astype(np.int16), phi=phi, gen=generators.gen, pg=generators.pg, gg=generators.gg, ag=ag,
                     act=act)


class PieceView:
    """A ``PieceSpec`` on a torch device: a ``deeprubik.tokens.net.TokenView`` whose states are the piece classes (B, T)
    uint8, and their dynamics. ``actions[k]`` are the ids of the actions of phase k."""

    def __init__(self, spec: PieceSpec, actions: list[torch.Tensor], scale: float, dev: torch.device) -> None:
        self.spec, self.scale, self.D = spec, scale, spec.n_tokens
        q = spec.quotient
        t = self.D
        self.goal = torch.as_tensor(spec.goal, dtype=torch.long, device=dev)
        self.tok = torch.as_tensor(spec.tok, device=dev)
        self.rel = torch.as_tensor(spec.rel, device=dev)
        self.gen = torch.as_tensor(spec.gen, device=dev)
        self.pg = torch.as_tensor(spec.pg, device=dev)
        self.gg = torch.as_tensor(spec.gg, device=dev)
        self.home = torch.as_tensor(spec.home, dtype=torch.long, device=dev)                  # (T, C)
        self.cand = torch.as_tensor(spec.cand, device=dev)                                     # (T, C, T)
        self.turn = torch.as_tensor(spec.turn, dtype=torch.float32, device=dev)
        self.share = torch.as_tensor(spec.share, dtype=torch.float32, device=dev)
        self.ar = torch.arange(t, device=dev)
        self.c = int(q.n_classes)
        src = torch.as_tensor(q.src, dtype=torch.long, device=dev)
        lut = torch.as_tensor(np.maximum(q.lut, 0), dtype=torch.long, device=dev)            # (A, T, C)
        dest = torch.as_tensor(spec.dest, dtype=torch.long, device=dev)
        lut_dest = torch.as_tensor(np.maximum(spec.lut_dest, 0), dtype=torch.long, device=dev)
        phi = torch.as_tensor(spec.phi, device=dev)
        moved = torch.as_tensor(spec.moved, device=dev)
        ag = torch.as_tensor(spec.ag, device=dev)
        act = torch.as_tensor(spec.act, device=dev)
        self.src_all, self.lut_all = src, lut
        self.src_k = [src[i] for i in actions]
        self.lut_k = [lut[i] for i in actions]
        self.dest_k = [dest[i] for i in actions]
        self.lut_dest_k = [lut_dest[i] for i in actions]
        self.phi = [phi[i] for i in actions]
        self.moved = [moved[i] for i in actions]
        self.ag = [ag[i] for i in actions]
        self.act = [act[i] for i in actions]

    # -- dynamics ----------------------------------------------------------------------------------------------------
    def step(self, p: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """(B, T) classes, global action ids (B,) -> (B, T)."""
        old = p.long().gather(1, self.src_all[actions])
        return self.lut_all[actions].gather(2, old[..., None]).squeeze(-1).to(torch.uint8)

    def children(self, p: torch.Tensor, k: int) -> torch.Tensor:
        """(B, T) -> (B, A_k, T)."""
        # int32 indices: a phase of 696 actions over 3,000 parents made a 1.1 GB int64 index and ran the 12 GB card
        # out of memory while labelling (2026-11-29)
        old = p.to(torch.int32)[:, self.src_k[k]]                                 # (B, A_k, T)
        lut = self.lut_k[k]                                                       # (A_k, T, C)
        flat = ((torch.arange(lut.shape[0], device=p.device)[:, None] * self.D + self.ar[None]) * self.c).to(torch.int32)
        old += flat[None]
        return lut.reshape(-1)[old].to(torch.uint8)

    # -- what the network reads --------------------------------------------------------------------------------------
    def token_inputs(self, p: torch.Tensor, home: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token dynamic features (B, T, F_PDYN), the home distances always among them, and the home relation H (B, T, T)."""
        x = p.long()
        correct = (x == self.goal).float()
        h = self.home[self.ar[None], x]                                          # (B, T)
        turn = self.turn[self.ar[None], x]
        angle = 2 * math.pi * turn
        far = h >= DIST_CAP
        near = torch.where(far, torch.zeros((), device=p.device), torch.exp(-h.float() / 2))
        dyn = torch.stack([correct, torch.cos(angle) * (1 - correct), torch.sin(angle) * (1 - correct),
                           (turn > 0).float(), self.share[self.ar[None], x],
                           (h == 1).float(), (h == 2).float(), (h == 3).float(), near, far.float()], -1)
        match = self.cand[self.ar[None], x]                                       # (B, T, T)
        return dyn, match

    def effect_relations(self, p: torch.Tensor, k: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """(B, A_k, T, F_EFF): per action and slot b, exactly: moved; lands home, leaves home, stays home (its class
        at dest(b) against dest(b)'s solved class); and the change of its home distance, over 4."""
        x = p.long()
        dest, lut_d, m = self.dest_k[k], self.lut_dest_k[k], self.moved[k][None]
        new = lut_d[None].expand(x.shape[0], -1, -1, -1).gather(
            3, x[:, None, :, None].expand(-1, dest.shape[0], -1, 1)).squeeze(-1)  # (B, A_k, T) class at dest(b)
        lands = new == self.goal[dest][None]
        was = (x == self.goal)[:, None, :]
        dh = (self.home[dest[None], new] - self.home[self.ar[None], x][:, None, :]).to(dtype) / 4
        dh = torch.where(m, dh, torch.zeros((), dtype=dtype, device=p.device))
        out = torch.stack([m.expand_as(lands), m & lands & ~was, m & ~lands & was, m & lands & was], -1).to(dtype)
        return torch.cat([out, dh[..., None]], -1)
