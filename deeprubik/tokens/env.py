"""The whole puzzle with its visible state alongside: what a token network is trained and searched on.

``PairedEnv`` carries a state as one uint8 row: [whole feature vector (S slots) | visible state (D coordinates) | piece classes].

- The visible part is canonical: it is what is hashed, tested for the goal and shown to a network of stickers.
- The whole feature vector (``deeprubik.whole.puzzle``) is stepped alongside it, so the phases, masks and potential of the
  whole-puzzle networks apply unchanged.
- The piece classes, when they are asked for, are what a network of pieces reads (``deeprubik.tokens.pieces``).
- ``Structure.decode`` is used once per solve, only to start the feature part. Its choice among identical-looking pieces never
  reaches the network.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from deeprubik.base.env import Encoding
from deeprubik.tokens.pieces import PieceSpec, PieceView
from deeprubik.tokens.spec import TokenSpec
from deeprubik.tokens.structure import DIST_CAP
from deeprubik.whole.env import PhasedDynamics, PhasedEnv
from deeprubik.whole.puzzle import WholePuzzle
from deeprubik.whole.shaping import Baseline


class StickerView:
    """A ``TokenSpec`` on a torch device: a ``deeprubik.tokens.net.TokenView`` whose states are the visible states (B, D) uint8,
    and their dynamics. ``actions[k]`` are the ids of the actions of phase k."""

    def __init__(self, spec: TokenSpec, actions: list[torch.Tensor], scale: float, dev: torch.device) -> None:
        self.spec, self.scale, self.D = spec, scale, spec.n_tokens
        # dynamics
        self.src = torch.as_tensor(spec.src, dtype=torch.long, device=dev)
        self.add = torch.as_tensor(spec.add, dtype=torch.int16, device=dev)
        self.modulus = torch.as_tensor(spec.modulus, dtype=torch.int16, device=dev)
        self.goal = torch.as_tensor(spec.goal, dtype=torch.uint8, device=dev)
        self.src_k, self.add_k = [self.src[i] for i in actions], [self.add[i] for i in actions]
        # what the network reads
        self.tok = torch.as_tensor(spec.tok, dtype=torch.float32, device=dev)
        self.rel = torch.as_tensor(spec.rel, dtype=torch.float32, device=dev)
        self.match_mask = torch.as_tensor(spec.match_mask, dtype=torch.bool, device=dev)
        self.orbit_size = torch.as_tensor(np.bincount(spec.orbit)[spec.orbit], dtype=torch.float32, device=dev)
        self.counter = torch.as_tensor(spec.counter, dtype=torch.bool, device=dev)
        # home[p * 256 + v]: the fewest moves carrying colour v at p to a position of p's orbit whose goal colour is v
        # (DIST_CAP if none). Built from the goal, so a spec with renamed colours gets its own.
        cand = torch.where(self.match_mask, torch.as_tensor(spec.dist, dtype=torch.long, device=dev),
                           torch.full((self.D, self.D), DIST_CAP, dtype=torch.long, device=dev))
        goal_q = torch.as_tensor(spec.goal, dtype=torch.long, device=dev)[None, :].expand(self.D, -1)
        home = torch.full((self.D, 256), DIST_CAP, dtype=torch.long, device=dev)
        self.home = home.scatter_reduce(1, goal_q, cand, reduce="amin").reshape(-1)
        self.home_base = torch.arange(self.D, device=dev) * 256
        phi = torch.as_tensor(spec.phi, device=dev)
        moved = torch.as_tensor(spec.moved, dtype=torch.bool, device=dev)
        self.phi, self.moved = [phi[i] for i in actions], [moved[i] for i in actions]         # (A_k, D, F_PHI), (A_k, D)
        # generators and actions
        self.gen = torch.as_tensor(spec.gen, dtype=torch.float32, device=dev)                 # (G, F_GEN)
        self.pg = torch.as_tensor(spec.pg, dtype=torch.float32, device=dev)                   # (D, G, F_PG)
        self.gg = torch.as_tensor(spec.gg, dtype=torch.float32, device=dev)                   # (G, G, F_GG)
        ag = torch.as_tensor(spec.ag, dtype=torch.float32, device=dev)
        act = torch.as_tensor(spec.act, dtype=torch.float32, device=dev)
        self.ag, self.act = [ag[i] for i in actions], [act[i] for i in actions]               # (A_k, G, F_AG), (A_k, F_ACT)
        dest = torch.as_tensor(spec.dest, dtype=torch.long, device=dev)
        shift = torch.as_tensor(spec.shift, dtype=torch.int16, device=dev)
        self.dest_k, self.shift_k = [dest[i] for i in actions], [shift[i] for i in actions]   # where content goes, turned

    # -- dynamics ----------------------------------------------------------------------------------------------------
    def step(self, vis: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """(B, D) visible states, action ids (B,) -> (B, D)."""
        moved = vis.gather(1, self.src[actions]).to(torch.int16) + self.add[actions]
        return torch.remainder(moved, self.modulus).to(torch.uint8)

    def children(self, vis: torch.Tensor, k: int) -> torch.Tensor:
        """(B, D) -> (B, A_k, D): every state under every action of phase k."""
        moved = vis[:, self.src_k[k]].to(torch.int16) + self.add_k[k][None]
        return torch.remainder(moved, self.modulus).to(torch.uint8)

    # -- what the network reads --------------------------------------------------------------------------------------
    def token_inputs(self, vis: torch.Tensor, home: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token dynamic features (B, D, F_DYN, plus F_HOME with ``home``) and the colour-match relation M (B, D, D)."""
        match = (vis[:, :, None] == self.goal[None, None, :]) & self.match_mask[None]
        correct = vis == self.goal
        empty = vis == self.spec.empty if self.spec.empty >= 0 else torch.zeros_like(correct)
        delta = torch.remainder(vis.to(torch.int16) - self.goal.to(torch.int16), self.modulus).float()
        angle = 2 * math.pi * delta / self.modulus.float()
        cos = torch.where(self.counter, torch.cos(angle), torch.zeros_like(angle))
        sin = torch.where(self.counter, torch.sin(angle), torch.zeros_like(angle))
        share = match.float().sum(-1) / self.orbit_size
        shown = torch.stack([correct.float(), empty.float(), cos, sin, share], -1)
        return torch.cat([shown, self.home_inputs(vis)], -1) if home else shown, match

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
        after = torch.remainder(v[:, None, :] + shift[None], self.modulus[dest][None])   # (B, A, D) value at dest(p)
        lands = after == self.goal[dest][None].to(torch.int16)
        was = (vis == self.goal)[:, None, :]
        m = moved[None]
        vl = vis.long()
        before = self.home[self.home_base[None, :] + vl]                          # (B, D)
        at_dest = self.home[(dest * 256)[None] + vl[:, None, :]]                  # (B, A, D)
        colour = (~self.counter)[None, None, :]
        dh = torch.where(m & colour, (at_dest - before[:, None, :]).to(dtype) / 4, torch.zeros((), dtype=dtype,
                                                                                            device=vis.device))
        out = torch.stack([m.expand_as(lands), m & lands & ~was, m & ~lands & was, m & lands & was], -1).to(dtype)
        return torch.cat([out, dh[..., None]], -1)


class PairedEnv(PhasedDynamics):
    def __init__(self, wp: WholePuzzle, spec: TokenSpec, device: str | torch.device | None = None,
                 pieces: PieceSpec | None = None) -> None:
        """``pieces`` adds the piece classes to every state."""
        if spec.n_actions != len(wp.actions):
            raise ValueError("the spec was built for another set of actions")
        self.wp, self.spec = wp, spec
        self.whole = whole = PhasedEnv(wp, device)
        self.device, self.K, self.n_slots, self.ranges = whole.device, whole.K, whole.n_slots, whole.ranges
        self.n_actions, self.costs, self.inverse = whole.n_actions, whole.costs, whole.inverse
        self.phase_actions, self.phase_costs = whole.phase_actions, whole.phase_costs
        self.walk_actions, self.walk_inverse = whole.walk_actions, whole.walk_inverse
        scale = float(wp.quotient.costs.mean())
        self.stickers = StickerView(spec, self.phase_actions, scale, self.device)
        self.pieces = None if pieces is None else PieceView(pieces, self.phase_actions, scale, self.device)
        self.D = spec.n_tokens
        self.v_end = self.n_slots + self.D
        self.goal = torch.cat([whole.goal, self.stickers.goal]
                              + ([] if self.pieces is None else [self.pieces.goal.to(torch.uint8)]))
        self.encoding = Encoding(self.goal.shape[0], 256)
        gen = torch.Generator().manual_seed(20261127)
        self.hash_vec = torch.randint(1, 2**62, (self.D,), dtype=torch.int64, generator=gen).to(self.device)

    @property
    def scale(self) -> float:
        return self.stickers.scale

    # -- the parts of a state ----------------------------------------------------------------------------------------
    def features(self, states: torch.Tensor) -> torch.Tensor:
        return states[..., :self.n_slots]

    def visible(self, states: torch.Tensor) -> torch.Tensor:
        return states[..., self.n_slots:self.v_end]

    def piece_classes(self, states: torch.Tensor) -> torch.Tensor:
        return states[..., self.v_end:]

    def from_visible(self, state: np.ndarray) -> torch.Tensor:
        """The paired state of a visible state: its whole feature vector (decoded once), the state itself, its pieces."""
        labels = self.wp.ladder.structure.decode(np.asarray(state))
        parts = [np.asarray(self.wp.project(labels)), np.asarray(state)]
        if self.pieces is not None:
            parts.append(np.asarray(self.pieces.spec.quotient.project(labels)))
        row = np.concatenate([part.astype(np.uint8).reshape(-1) for part in parts])
        return torch.as_tensor(row, dtype=torch.uint8, device=self.device)

    # -- the graph ---------------------------------------------------------------------------------------------------
    def goal_batch(self, n: int) -> torch.Tensor:
        return self.goal.expand(n, -1).clone()

    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        return (self.visible(states) == self.stickers.goal).all(dim=-1)

    def hash(self, states: torch.Tensor) -> torch.Tensor:
        return (self.visible(states).long() * self.hash_vec).sum(dim=-1)

    def step(self, states: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        parts = [self.whole.step(self.features(states), moves), self.stickers.step(self.visible(states), moves)]
        if self.pieces is not None:
            parts.append(self.pieces.step(self.piece_classes(states), moves))
        return torch.cat(parts, -1)

    def children(self, states: torch.Tensor, k: int) -> torch.Tensor:
        parts = [self.whole.children(self.features(states), k), self.stickers.children(self.visible(states), k)]
        if self.pieces is not None:
            parts.append(self.pieces.children(self.piece_classes(states), k))
        return torch.cat(parts, -1)

    # -- phases ------------------------------------------------------------------------------------------------------
    def unsolved(self, states: torch.Tensor) -> torch.Tensor:
        return self.whole.unsolved(self.features(states))

    def legal(self, states: torch.Tensor, k: int) -> torch.Tensor | None:
        return self.whole.legal(self.features(states), k)

    def legal_walk(self, states: torch.Tensor, k: int) -> torch.Tensor | None:
        return self.whole.legal_walk(self.features(states), k)

    # -- what the network reads about children -----------------------------------------------------------------------
    def child_features(self, parents: torch.Tensor, kids: torch.Tensor, k: int, baseline: Baseline,
                       home: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact features of every child (n, A_k, F_X, plus F_X_HOME with ``home``), and H of every child (n, A_k), for parents
        in phase k. ``kids`` is ``children(parents, k)``."""
        n, a = kids.shape[0], kids.shape[1]
        wrong = self.unsolved(parents)
        phase = self.phase(unsolved=wrong)
        h = baseline(wrong, phase)
        flat = kids.reshape(n * a, -1)
        wrong_c = self.unsolved(flat)
        phase_c = self.phase(unsolved=wrong_c)
        h_c = baseline(wrong_c, phase_c).reshape(n, a)
        right = (self.visible(parents) == self.stickers.goal).sum(1).float()
        right_c = (self.visible(flat) == self.stickers.goal).reshape(n, a, -1)
        x = torch.stack([(h_c - h[:, None]) / self.scale,
                         (right_c.sum(-1).float() - right[:, None]) / 8.0,
                         (phase_c.reshape(n, a) - phase[:, None]).float(),
                         right_c.all(-1).float(),
                         (self.phase_costs[k] / self.scale)[None, :].expand(n, a)], -1)
        if home:                                          # CHILD_HOME_FEATURES: the change of the summed distances
            away = self.stickers.home_distance(self.visible(parents)).sum(1).float()
            away_c = self.stickers.home_distance(self.visible(flat)).sum(1).float().reshape(n, a)
            x = torch.cat([x, ((away_c - away[:, None]) / 8.0)[..., None]], -1)
        return x, h_c
