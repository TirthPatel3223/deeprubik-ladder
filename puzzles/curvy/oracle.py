"""A batched legality oracle for the Curvy Copter and the Curvy Copter Plus, in torch (GPU or CPU).

The Plus has too many shapes to list (docs/bandaged.md, section 5), so legality cannot be read off a shape graph
as it is for the plain Curvy Copter. The simulator's engine decides legality from four kinds of question, each
about one piece's pose or one pair of poses (``Cube_Modeling/tools/export/partial/curvy.ts``):

- *category*: does the piece turn with an edge's cut, straddle it, straddle it deeply;
- *candidates*: the stops a turning piece can reach (a turn that lines one of its cone axes up with another
  edge's cut);
- *probes*: does a turning piece cross another edge's cut at a candidate stop, just past it, just short of it;
- *collisions*: does a deep straddler hit one other piece somewhere along a turn (the engine's swept test).

**Poses, not placements.** A pose is a piece kind at an exact orientation. A flipped edge or a twisted corner in
a slot is a pose of its own, because a piece's orientation in its slot can decide whether a turn is blocked: on
the Plus some collisions and some cut crossings differ between the twists of one placement (``twist_dependence``
counts them). Poses are few (696 on the Plus, 500 placements), so the engine answers every question once per pose
and exports the answers (``tools/export/partial/facts.gen.ts``, format ``curvy-facts/2``).

This module composes them the way the engine resolves a token, for a batch of states at once:

1. The pieces that turn with an axis are those whose pose's category says so.
2. ``UF+`` / ``UF-``: a candidate (turn, other edge) of a turning piece *unlocks* when no turning piece crosses
   that edge's cut at the stop but one does just past or just short of it. The token stops at the nearest
   unlocking candidate in its direction (``firstUnlock``), and is blocked if there is none.
3. ``UF``: the half turn, clockwise first, then anticlockwise.
4. A stop is made only if the swept test passes: no deep straddler that stays hits a piece that turns, and no
   deep straddler that turns hits a piece that stays (``sweepOk``). If it fails the token is blocked (the engine
   does not look further).

Steps 1-2 are one matrix product of the occupied poses with the candidate and probe tables; step 4 is one product
with the colliding pairs of every stop, read at the chosen stop.

A state is a pose per piece: ``(B, n_pieces)`` pose ids. Pieces of one kind look alike to the oracle, which works
on the occupied poses ``(B, n_poses)``. The *shape* is the occupied placements (orientation ignored); the shape
rung's goal is the cube shape, whatever the twists.

The exporter collects poses from play (a breadth-first search to depth 5 and 2000 random walks, then every twist
of every placement reached). A move that would take a piece to a pose outside the tables raises
``OracleError`` rather than guess.

Tokens are numbered as the engine's ``ALL_TOKENS``: axis * 3 + (0 ``+``, 1 ``-``, 2 half turn), axes in the
order ``UF UR UB UL FR FL BR BL DF DR DB DL``. A resolved token is a *turn*: an axis and an exact rotation,
numbered as in the facts header (``turns``).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
FORMAT = "curvy-facts/2"
VARIANTS = {"curvy_copter": "curvy-copter", "curvy_copter_plus": "curvy-copter-plus"}
NAX = 12
NTOK = NAX * 3
MOVING, STRADDLE, DEEP = 1, 2, 4
TWO_PI = 2 * np.pi
BLOCKED = -1

__all__ = ["CurvyFacts", "CurvyOracle", "FactsMissing", "OracleError", "facts_dirs", "load_facts", "load_oracle",
           "read_facts", "twist_dependence"]


class FactsMissing(FileNotFoundError):
    """No facts export on this machine."""


class OracleError(RuntimeError):
    """A legal move takes a piece to a pose the facts do not cover."""


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# -- reading the export -----------------------------------------------------------------------------------------

def facts_dirs(name: str) -> list[Path]:
    """Folders where the facts of ``name`` are looked for, first found wins: ``$CURVY_FACTS_DIR/<variant>/``,
    ``data/partial/<name>/facts/``, then the Cube_Modeling checkout next to this repository."""
    if name not in VARIANTS:
        raise ValueError(f"unknown Curvy Copter variant {name!r}; expected one of {tuple(VARIANTS)}")
    variant = VARIANTS[name]
    dirs = []
    if os.environ.get("CURVY_FACTS_DIR"):
        dirs.append(Path(os.environ["CURVY_FACTS_DIR"]) / variant)
    dirs.append(ROOT / "data" / "partial" / name / "facts")
    model = Path(os.environ.get("CUBE_MODELING", ROOT.parent / "Cube_Modeling"))
    dirs.append(model / "tools" / "export" / "out" / "partial" / variant / "facts")
    return dirs


def make_command(name: str) -> str:
    return (f"cd Cube_Modeling && FACTS=1 VARIANT={VARIANTS[name]} npx vitest run "
            f"--config tools/export/partial/vitest.config.ts facts")


@dataclass(frozen=True)
class CurvyFacts:
    """The exported facts, per pose x. ``cat[x, a]``: category bits about axis a. ``cand[x, a, tl, e]``: turn
    ``axis_turns[a][tl]`` is a stop candidate of x that lines it up with edge e. ``probe[x, a, tl, e]``: bit 0 x
    crosses e's cut at that stop, bit 1 just past it, bit 2 just short of it. ``pairs`` rows
    ``(axis, tl, d, role, s, j)``: deep straddler pose s hits pose j when the axis turns by
    ``axis_angles[a][tl][d]`` (role 0: s stays and j turns; role 1: s turns and j stays). ``apply[x, k]``: the pose
    turn k takes x to (-1: x does not turn with k's axis, or the result is outside the tables)."""
    header: dict
    cat: np.ndarray
    cand: np.ndarray
    probe: np.ndarray
    pairs: np.ndarray
    apply: np.ndarray
    directory: Path
    _check: dict = field(default_factory=dict, compare=False, repr=False)

    def check_set(self) -> dict[str, np.ndarray]:
        """The exporter's check set: states (a pose per piece) from random walks, each token's resolution and each
        axis's turning pieces from the engine's memoised resolver (the first ``engine_check.states`` also from the
        unmodified engine), and two random legal moves' next states."""
        if not self._check:
            for k in ("check_states", "check_made", "check_turn", "check_moving", "check_next_token", "check_next"):
                self._check[k] = _read_array(self.directory, self.header["arrays"][k])
        return self._check


def _read_array(directory: Path, spec: dict) -> np.ndarray:
    path = directory / spec["file"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"{path}: its sha256 does not match the header")
    arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"]))
    return arr.reshape(spec["shape"]).copy()


def read_facts(directory: str | Path) -> CurvyFacts:
    directory = Path(directory)
    header = json.loads((directory / "header.json").read_text(encoding="utf-8"))
    if header.get("format") != FORMAT:
        raise ValueError(f"{directory}: format {header.get('format')!r}, expected {FORMAT!r} (re-export: "
                         f"{make_command(header.get('name', 'curvy_copter_plus'))})")
    a = {k: _read_array(directory, header["arrays"][k]) for k in ("cat", "cand", "probe", "pairs", "apply")}
    x, t = len(header["poses"]), len(header["turns"])
    if a["cat"].shape != (x, NAX) or a["apply"].shape != (x, t):
        raise ValueError(f"{directory}: array shapes do not match the header")
    return CurvyFacts(header=header, cat=a["cat"], cand=a["cand"].astype(bool), probe=a["probe"], pairs=a["pairs"],
                      apply=a["apply"], directory=directory)


def load_facts(name: str) -> CurvyFacts:
    for d in facts_dirs(name):
        if (d / "header.json").is_file():
            return read_facts(d)
    raise FactsMissing(f"no facts export for {name} in {', '.join(map(str, facts_dirs(name)))}; "
                       f"make it with: {make_command(name)}")


# -- the oracle ---------------------------------------------------------------------------------------------------

class CurvyOracle:
    """Resolves tokens and applies turns for batches of states, on ``device``."""

    def __init__(self, facts: CurvyFacts, device: str | torch.device | None = None, chunk: int | None = None) -> None:
        h = facts.header
        self.facts = facts
        self.device = torch.device(device or default_device())
        self.fdtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.chunk = chunk or (4096 if self.device.type == "cuda" else 512)
        self.name = h["name"]
        X, T = facts.apply.shape
        self.n_poses, self.n_turns = X, T
        self.n_placements = len(h["placements"])
        self.n_pieces = len(h["pieces"])
        self.tokens = tuple(h["tokens"])
        self.turn_names = tuple(t["name"] for t in h["turns"])
        dev = self.device
        lt = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=dev)  # noqa: E731
        self.turn_axis = lt([t["axis"] for t in h["turns"]])
        self.turn_inverse = lt([t["inverse"] for t in h["turns"]])
        self.pose_placement = lt([p["placement"] for p in h["poses"]])
        self.pose_kind = lt([p["kind"] for p in h["poses"]])
        self.piece_kind = lt([p["kind"] for p in h["pieces"]])
        self.home_pieces = lt([p["home_pose"] for p in h["pieces"]])
        self.home_placement_mask = torch.zeros(self.n_placements, dtype=torch.bool, device=dev)
        self.home_placement_mask[self.pose_placement[self.home_pieces]] = True
        cat = facts.cat.astype(np.int16)
        self.moving = torch.as_tensor((cat & MOVING) != 0, device=dev)                       # (X, NAX)
        self._build_turn_tables(facts)
        self._build_unlock(facts)
        self._build_collisions(facts)

    # -- preparation ------------------------------------------------------------------------------------------
    def _build_turn_tables(self, facts: CurvyFacts) -> None:
        h, X, T = facts.header, self.n_poses, self.n_turns
        self.TA = max(len(l) for l in h["axis_turns"])
        turn_of = np.full((NAX, self.TA), -1, dtype=np.int64)
        rank = np.full((NAX, 2, self.TA), 1 << 20, dtype=np.int64)  # nearest stop first; unusable last
        for a, turns in enumerate(h["axis_turns"]):
            turn_of[a, :len(turns)] = turns
            ang = np.asarray(h["axis_angles"][a], dtype=np.float64)                      # (TA_a, 2)
            for d in range(2):
                ok = np.flatnonzero(np.abs(ang[:, d]) < TWO_PI - 1e-9)
                order = ok[np.argsort(np.abs(ang[ok, d]), kind="stable")]
                rank[a, d, order] = np.arange(len(order))
        self.turn_of = torch.as_tensor(turn_of, device=self.device)
        self.rank = torch.as_tensor(rank, device=self.device)
        self.half = torch.as_tensor(np.asarray(h["axis_half"]), dtype=torch.long, device=self.device)
        # destinations: per (pose, turn) the pose after the turn (the pose itself if it does not turn); column T is
        # "no move". -2 marks a turning pose whose destination is outside the tables.
        mov = (facts.cat.astype(np.int16) & MOVING) != 0
        axis = np.asarray([t["axis"] for t in h["turns"]])
        dest = np.repeat(np.arange(X)[:, None], T + 1, axis=1)
        turning = mov[:, axis]                                                             # (X, T)
        dest[:, :T] = np.where(turning, np.where(facts.apply >= 0, facts.apply, -2), dest[:, :T])
        self.dest = torch.as_tensor(dest, dtype=torch.long, device=self.device)            # (X, T+1)
        # occupancy form: occ_next[:, y] = occ_ext[:, src[k, y]]; occ_ext has an empty column X
        src = np.repeat(np.arange(X)[None, :], T + 1, axis=0)
        for k in range(T):
            col = src[k]
            col[turning[:, k]] = X
            ok = np.flatnonzero(turning[:, k] & (facts.apply[:, k] >= 0))
            col[facts.apply[ok, k]] = ok
        self.src = torch.as_tensor(src, dtype=torch.long, device=self.device)               # (T+1, X)
        unknown = np.zeros((T + 1, X), dtype=bool)
        unknown[:T] = (turning & (facts.apply < 0)).T
        self.unknown = torch.as_tensor(unknown, device=self.device)

    def _build_unlock(self, facts: CurvyFacts) -> None:
        """One matrix (X, NAX * 4 * U): for each axis's candidate columns (turn, edge), the blocks candidate, crossing
        at the stop, just past, just short. Rows are zero for poses that do not turn with the axis."""
        X, TA = self.n_poses, self.TA
        cand = facts.cand.reshape(X, NAX, -1)
        probe = facts.probe.reshape(X, NAX, -1)
        cols = [np.flatnonzero(cand[:, a].any(axis=0)) for a in range(NAX)]
        U = max(1, max(len(c) for c in cols))
        mat = np.zeros((X, NAX, 4, U), dtype=np.float32)
        col_turn = np.zeros((NAX, U, TA), dtype=np.float32)
        for a, c in enumerate(cols):
            n = len(c)
            mat[:, a, 0, :n] = cand[:, a, c]
            for i, bit in enumerate((1, 2, 4)):
                mat[:, a, 1 + i, :n] = (probe[:, a, c] & bit) != 0
            mov = self.moving[:, a].cpu().numpy()
            mat[~mov, a] = 0
            col_turn[a, np.arange(n), c // NAX] = 1
        self.U = U
        self.unlock_mat = torch.as_tensor(mat.reshape(X, -1), dtype=self.fdtype, device=self.device)
        self.col_turn = torch.as_tensor(col_turn, dtype=self.fdtype, device=self.device)   # (NAX, U, TA)

    def _build_collisions(self, facts: CurvyFacts) -> None:
        """One matrix (X, NAX * D * TA * 2): column (a, s, tl, d) has a 1 in row j if deep straddler s (the axis's
        s-th deep pose) hits pose j at that stop. ``hits = sum_s occ[s] * (occ @ M)[a, s, tl, d] > 0``."""
        X, TA = self.n_poses, self.TA
        deep = (facts.cat.astype(np.int16) & DEEP) != 0
        deep_idx = [np.flatnonzero(deep[:, a]) for a in range(NAX)]
        D = max(1, max(len(d) for d in deep_idx))
        idx = np.full((NAX, D), X, dtype=np.int64)
        where = np.full((NAX, X), -1, dtype=np.int64)
        for a, d in enumerate(deep_idx):
            idx[a, :len(d)] = d
            where[a, d] = np.arange(len(d))
        p = facts.pairs.astype(np.int64)
        a, tl, d, s, j = p[:, 0], p[:, 1], p[:, 2], p[:, 4], p[:, 5]
        si = where[a, s]
        if (si < 0).any():
            raise ValueError("a colliding pair names a straddler that is not deep about its axis")
        mat = np.zeros((X, NAX, D, TA, 2), dtype=np.float32)
        mat[j, a, si, tl, d] = 1
        self.D = D
        self.deep_idx = torch.as_tensor(idx, device=self.device)                           # (NAX, D), X = none
        self.collide_mat = torch.as_tensor(mat.reshape(X, -1), dtype=self.fdtype, device=self.device)

    # -- conversions ------------------------------------------------------------------------------------------
    def tensor(self, states) -> torch.Tensor:
        return torch.as_tensor(np.asarray(states) if not torch.is_tensor(states) else states, device=self.device).long()

    def occupancy(self, pieces: torch.Tensor) -> torch.Tensor:
        """``(B, n_pieces)`` pose ids -> ``(B, n_poses)`` occupied poses."""
        pieces = self.tensor(pieces)
        occ = torch.zeros((pieces.shape[0], self.n_poses), dtype=torch.bool, device=self.device)
        occ.scatter_(1, pieces, True)
        return occ

    def shape(self, pieces: torch.Tensor) -> torch.Tensor:
        """``(B, n_placements)`` occupied placements: the shape, orientation ignored."""
        pl = self.pose_placement[self.tensor(pieces)]
        out = torch.zeros((pl.shape[0], self.n_placements), dtype=torch.bool, device=self.device)
        return out.scatter_(1, pl, True)

    def is_home_shape(self, pieces: torch.Tensor) -> torch.Tensor:
        """Every piece in a home placement (in some orientation): the cube shape."""
        return self.home_placement_mask[self.pose_placement[self.tensor(pieces)]].all(dim=1)

    def home(self, batch: int = 1) -> torch.Tensor:
        return self.home_pieces[None].repeat(batch, 1)

    # -- resolving tokens ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def resolve_occ(self, occ: torch.Tensor) -> torch.Tensor:
        """``(B, n_poses)`` occupied poses -> ``(B, 36)`` the turn each token makes, -1 where it is blocked."""
        occ = torch.as_tensor(occ, device=self.device).bool()
        out = torch.empty((occ.shape[0], NTOK), dtype=torch.long, device=self.device)
        for s in range(0, occ.shape[0], self.chunk):
            out[s:s + self.chunk] = self._resolve(occ[s:s + self.chunk])
        return out

    def resolve(self, pieces: torch.Tensor) -> torch.Tensor:
        """``(B, n_pieces)`` pose ids -> ``(B, 36)`` turns, -1 where blocked."""
        return self.resolve_occ(self.occupancy(pieces))

    def _resolve(self, occ: torch.Tensor) -> torch.Tensor:
        B, X, TA, U, D = occ.shape[0], self.n_poses, self.TA, self.U, self.D
        f = occ.to(self.fdtype)
        # unlocking candidate turns
        r = (f @ self.unlock_mat).view(B, NAX, 4, U) > 0.5
        unl = r[:, :, 0] & ~r[:, :, 1] & (r[:, :, 2] | r[:, :, 3])                          # (B, NAX, U)
        unl_turn = torch.einsum("bau,aut->bat", unl.to(self.fdtype), self.col_turn) > 0.5  # (B, NAX, TA)
        big = 1 << 20
        score = torch.where(unl_turn[:, :, None, :], self.rank[None], torch.full_like(self.rank[None], big))
        best, tl = score.min(dim=3)                                                         # (B, NAX, 2)
        has = best < big
        # collisions at every stop
        g = (f @ self.collide_mat).view(B * NAX, D, TA * 2)
        ext = torch.cat([f, torch.zeros((B, 1), dtype=f.dtype, device=f.device)], dim=1)
        src = ext[:, self.deep_idx].view(B * NAX, 1, D)
        hits = (torch.bmm(src, g).view(B, NAX, TA, 2) > 0.5)                                # (B, NAX, TA, 2)
        out = torch.full((B, NAX, 3), BLOCKED, dtype=torch.long, device=self.device)
        axes = torch.arange(NAX, device=self.device)
        for d in range(2):
            t = tl[:, :, d]                                                                  # the chosen stop
            hit = hits.gather(2, t[:, :, None, None].expand(B, NAX, 1, 2))[:, :, 0, d]
            ok = has[:, :, d] & ~hit
            out[:, :, d] = torch.where(ok, self.turn_of[axes[None], t], out[:, :, d])
        hh = hits[:, axes, self.half]                                                       # (B, NAX, 2)
        half_ok = ~hh[:, :, 0] | ~hh[:, :, 1]                                              # clockwise, else anticlockwise
        half_turn = self.turn_of[axes, self.half]
        out[:, :, 2] = torch.where(half_ok, half_turn[None].expand(B, NAX), out[:, :, 2])
        return out.view(B, NTOK)

    # -- applying turns ------------------------------------------------------------------------------------------
    def apply(self, pieces: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
        """``(B, n_pieces)`` states after one turn each (negative: no move). Raises ``OracleError`` if a piece would
        go to a pose outside the tables."""
        pieces, turns = self.tensor(pieces), self.tensor(turns)
        k = torch.where(turns >= 0, turns, torch.full_like(turns, self.n_turns))
        out = self.dest[pieces, k[:, None]]
        if bool((out == -2).any()):
            raise OracleError("a turn takes a piece to a pose outside the facts")
        return out

    def apply_occ(self, occ: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
        """The same on occupied poses ``(B, n_poses)``."""
        occ, turns = torch.as_tensor(occ, device=self.device).bool(), self.tensor(turns)
        k = torch.where(turns >= 0, turns, torch.full_like(turns, self.n_turns))
        if bool((occ & self.unknown[k]).any()):
            raise OracleError("a turn takes a piece to a pose outside the facts")
        ext = torch.cat([occ, torch.zeros((occ.shape[0], 1), dtype=torch.bool, device=self.device)], dim=1)
        return ext.gather(1, self.src[k])

    def turning_pieces(self, pieces: torch.Tensor, axis: int) -> torch.Tensor:
        """``(B, n_pieces)``: the pieces that turn with an axis."""
        return self.moving[self.tensor(pieces), axis]

    @torch.no_grad()
    def expand(self, pieces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Every token of every state: ``turns (B, 36)`` (-1 blocked) and the states they lead to
        ``(B, 36, n_pieces)`` (a blocked token leaves the state as it is)."""
        pieces = self.tensor(pieces)
        turns = self.resolve(pieces)
        B = pieces.shape[0]
        flat = pieces[:, None, :].expand(B, NTOK, self.n_pieces).reshape(B * NTOK, -1)
        kids = self.apply(flat, turns.reshape(-1)).view(B, NTOK, self.n_pieces)
        return turns, kids

    @torch.no_grad()
    def walk(self, batch: int, proposals: int, generator: torch.Generator | None = None,
             start: torch.Tensor | None = None) -> torch.Tensor:
        """``batch`` random walks of ``proposals`` steps: every step proposes one of the 36 tokens uniformly, and a
        blocked one leaves the state as it is (the convention of the acceptance scrambles)."""
        s = self.home(batch) if start is None else self.tensor(start).clone()
        rows = torch.arange(s.shape[0], device=self.device)
        for _ in range(proposals):
            tok = torch.randint(0, NTOK, (s.shape[0],), device=self.device, generator=generator)
            s = self.apply(s, self.resolve(s)[rows, tok])
        return s


@lru_cache(maxsize=None)
def load_oracle(name: str = "curvy_copter_plus", device: str | None = None) -> CurvyOracle:
    return CurvyOracle(load_facts(name), device)


# -- what the twist decides -------------------------------------------------------------------------------------------

def twist_dependence(facts: CurvyFacts) -> dict:
    """How many facts differ between the poses of one placement (the twists of an edge or a corner in one slot):
    per placement with several poses, its rows of the category, candidate and probe tables, and the colliding
    pairs grouped by the placements of both poses."""
    h = facts.header
    pl = np.asarray([p["placement"] for p in h["poses"]])
    out = {"placements_with_several_poses": 0}
    groups = [np.flatnonzero(pl == p) for p in range(len(h["placements"]))]
    groups = [g for g in groups if len(g) > 1]
    out["placements_with_several_poses"] = len(groups)
    for name, arr in (("category", facts.cat), ("candidates", facts.cand), ("probes", facts.probe)):
        flat = arr.reshape(arr.shape[0], -1)
        out[f"placements_whose_{name}_depend_on_twist"] = int(sum((flat[g] != flat[g[0]]).any() for g in groups))
    # pairs: for each (axis, tl, d, role, placement s, placement j), how many of the pose combinations collide
    p = facts.pairs.astype(np.int64)
    if len(p):
        key = np.stack([p[:, 0], p[:, 1], p[:, 2], p[:, 3], pl[p[:, 4]], pl[p[:, 5]]], axis=1)
        uniq, counts = np.unique(key, axis=0, return_counts=True)
        n_poses = np.bincount(pl, minlength=len(h["placements"]))
        full = n_poses[uniq[:, 4]] * n_poses[uniq[:, 5]]
        partial = counts < full
        out["placement_pairs_that_collide"] = int(len(uniq))
        out["placement_pairs_that_collide_for_some_twists_only"] = int(partial.sum())
        out["examples"] = [dict(axis=h["edges"][int(r[0])], angle=float(h["axis_angles"][int(r[0])][int(r[1])][int(r[2])]) * 180 / np.pi,
                                role=int(r[3]), placements=(int(r[4]), int(r[5])), colliding_twists=f"{int(c)}/{int(n)}")
                           for r, c, n in zip(uniq[partial][:6], counts[partial][:6], full[partial][:6])]
    return out


# -- checks ----------------------------------------------------------------------------------------------------------

def check_against_export(oracle: CurvyOracle) -> dict:
    """Compare the oracle with the exporter's check set (the engine's memoised resolver on random-walk states):
    every token's turn, every axis's turning pieces, and two random legal moves' next states (exact poses)."""
    c = oracle.facts.check_set()
    states = oracle.tensor(c["check_states"])
    want = oracle.tensor(c["check_turn"])
    K = states.shape[0]
    if oracle.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    got = oracle.resolve(states)
    if oracle.device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    diff = got != want
    first = {}
    if bool(diff.any()):
        i, tok = map(int, torch.nonzero(diff)[0])
        first["turn"] = {"state": i, "token": oracle.tokens[tok], "oracle": int(got[i, tok]), "engine": int(want[i, tok])}
    moving = torch.stack([oracle.turning_pieces(states, a) for a in range(NAX)], dim=1)
    bad_moving = (moving != oracle.tensor(c["check_moving"]).bool()).any(dim=2).any(dim=1)
    bad_next = 0
    nxt_tok = oracle.tensor(c["check_next_token"])
    for q in range(2):
        rows = torch.nonzero(nxt_tok[:, q] >= 0).flatten()
        turns = want[rows, nxt_tok[rows, q]]
        nxt = oracle.apply(states[rows], turns)
        bad = (nxt != oracle.tensor(c["check_next"])[rows, q]).any(dim=1)
        occ_next = oracle.apply_occ(oracle.occupancy(states[rows]), turns)
        bad |= (occ_next != oracle.occupancy(nxt)).any(dim=1)
        bad_next += int(bad.sum())
    return {"states": K, "tokens": K * NTOK, "legal_tokens": int((want >= 0).sum()), "token_mismatches": int(diff.sum()),
            "moving_mismatches": int(bad_moving.sum()), "next_state_mismatches": bad_next,
            "next_states_checked": int((nxt_tok >= 0).sum()), "first_mismatch": first,
            "resolve_seconds": round(seconds, 3), "states_per_second": round(K / seconds, 1),
            "engine_checked": oracle.facts.header["engine_check"]}


def check_against_shape_graph(oracle: CurvyOracle, loaded, batch: int = 8192, seed: int = 0) -> dict:
    """Compare the oracle with a complete shape graph exported by the engine (``core.partial_io.LoadedPartial``;
    the plain Curvy Copter has one, keyed by placements): every shape, each occupied placement given a random
    twist, must have the graph's legal moves, each leading to the graph's next shape. Placements and moves are
    matched by kind and exact rotation, and by name."""
    h, graph = loaded.header, loaded.puzzle.rule
    fh = oracle.facts.header
    if int(h["denominator"]) != int(fh["denominator"]):
        raise ValueError("the two exports use different denominators")
    kinds = [k["name"] for k in fh["kinds"]]
    index = {(kinds[pl["kind"]], json.dumps(pl["rotation"])): p for p, pl in enumerate(fh["placements"])}
    to_facts = np.asarray([index.get((pl["kind"], json.dumps(pl["rotation"])), -1) for pl in h["placements"]])
    if (to_facts < 0).any():
        raise ValueError(f"{int((to_facts < 0).sum())} placements of the shape graph are not in the facts")
    pos_to_pl = to_facts[np.asarray([p["placement"] for p in h["positions"]])]
    names = {n: k for k, n in enumerate(oracle.turn_names)}
    move_to_turn = np.asarray([names.get(m["name"], -1) for m in h["moves"]])
    if (move_to_turn < 0).any():
        raise ValueError("a move of the shape graph is not a turn of the facts")
    for m, k in zip(h["moves"], move_to_turn):
        if json.dumps(m["rotation"]) != json.dumps(fh["turns"][k]["rotation"]) or m["axis"] != fh["turns"][k]["axis"]:
            raise ValueError(f"move {m['name']} is another rotation in the facts")
    turn_to_move = np.full(oracle.n_turns, -1, dtype=np.int64)
    turn_to_move[move_to_turn] = np.arange(len(move_to_turn))
    turn_to_move_t = oracle.tensor(turn_to_move)
    # the poses of each placement, to draw a twist from
    pose_pl = oracle.pose_placement.cpu().numpy()
    poses_of = [np.flatnonzero(pose_pl == p) for p in range(oracle.n_placements)]
    width = max(len(x) for x in poses_of)
    table = np.stack([np.resize(x, width) for x in poses_of])                  # cycles the poses to equal width
    rng = np.random.default_rng(seed)

    def occ_of(shapes: np.ndarray, twist: bool) -> torch.Tensor:
        pls = pos_to_pl[graph.keys[shapes]]                                      # (b, n) placements
        pick = rng.integers(0, width, size=pls.shape) if twist else np.zeros(pls.shape, dtype=np.int64)
        occ = torch.zeros((len(shapes), oracle.n_poses), dtype=torch.bool, device=oracle.device)
        occ.scatter_(1, oracle.tensor(table[pls, pick]), True)
        return occ

    def placements_of(occ: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((occ.shape[0], oracle.n_placements), dtype=torch.bool, device=oracle.device)
        rows, cols = torch.nonzero(occ, as_tuple=True)
        out[rows, oracle.pose_placement[cols]] = True
        return out

    S = graph.n_shapes
    bad_legal = bad_target = outside = edges = 0
    first: dict = {}
    t0 = time.perf_counter()
    for a in range(0, S, batch):
        ids = np.arange(a, min(S, a + batch))
        occ = occ_of(ids, twist=True)
        turns = oracle.resolve_occ(occ)
        rows, toks = torch.nonzero(turns >= 0, as_tuple=True)
        moves = turn_to_move_t[turns[rows, toks]]
        outside += int((moves < 0).sum())
        got = torch.zeros((len(ids), graph.num_moves), dtype=torch.bool, device=oracle.device)
        got[rows[moves >= 0], moves[moves >= 0]] = True
        want = torch.as_tensor(graph.legal_masks(ids), device=oracle.device)
        diff = got != want
        if bool(diff.any()) and "legal" not in first:
            i, m = map(int, torch.nonzero(diff)[0])
            first["legal"] = {"shape": int(ids[i]), "move": h["moves"][m]["name"], "oracle": bool(got[i, m]), "graph": bool(want[i, m])}
        bad_legal += int(diff.sum())
        edges += int(want.sum())
        keep = moves >= 0
        r, mv, tk = rows[keep], moves[keep], toks[keep]
        target = graph.step_many(ids[r.cpu().numpy()], mv.cpu().numpy())
        child = placements_of(oracle.apply_occ(occ[r], turns[r, tk]))
        ok = target >= 0
        wrong = torch.ones(len(r), dtype=torch.bool, device=oracle.device)
        if ok.any():
            want_child = placements_of(occ_of(target[ok], twist=False))
            wrong[torch.as_tensor(ok, device=oracle.device)] = (child[torch.as_tensor(ok, device=oracle.device)] != want_child).any(dim=1)
        if bool(wrong.any()) and "target" not in first:
            first["target"] = {"shape": int(ids[int(r[torch.nonzero(wrong)[0][0]])])}
        bad_target += int(wrong.sum())
    home = oracle.shape(oracle.home())[0]
    return {"shapes": S, "edges": edges, "legal_mismatches": bad_legal, "target_mismatches": bad_target,
            "turns_outside_the_graph's_moves": outside,
            "home_matches": bool((placements_of(occ_of(np.asarray([0]), twist=False))[0] == home).all()),
            "first_mismatch": first, "seconds": round(time.perf_counter() - t0, 1)}


def ball_counts(oracle: CurvyOracle, depth: int, batch: int | None = None, log=None) -> dict:
    """Breadth-first search from home with the oracle alone, over states (occupied poses). Returns the new states
    per depth and the new shapes (occupied placements) per depth: the latter must equal the engine's own shape
    search (shapes.gen.ts) wherever the twist never decided a move."""
    X, P = oracle.n_poses, oracle.n_placements
    batch = batch or (16384 if oracle.device.type == "cuda" else 2048)
    wx, wp = (X + 7) // 8, (P + 7) // 8

    def pack(m: torch.Tensor, w: int) -> np.ndarray:
        return np.ascontiguousarray(np.packbits(m.cpu().numpy(), axis=1)).view(np.dtype((np.void, w))).ravel()

    def unpack(keys: np.ndarray) -> torch.Tensor:
        raw = np.frombuffer(keys.tobytes(), dtype=np.uint8).reshape(len(keys), wx)
        return torch.as_tensor(np.unpackbits(raw, axis=1, count=X).astype(bool), device=oracle.device)

    def shapes_of(occ: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((occ.shape[0], P), dtype=torch.bool, device=oracle.device)
        rows, cols = torch.nonzero(occ, as_tuple=True)
        out[rows, oracle.pose_placement[cols]] = True
        return out

    home = oracle.occupancy(oracle.home())
    seen = pack(home, wx)
    seen_shapes = pack(shapes_of(home), wp)
    frontier = seen.copy()
    states, shapes = [1], [1]
    for d in range(1, depth + 1):
        t0 = time.perf_counter()
        found = []
        for a in range(0, len(frontier), batch):
            occ = unpack(frontier[a:a + batch])
            turns = oracle.resolve_occ(occ)
            rows, toks = torch.nonzero(turns >= 0, as_tuple=True)
            kids = oracle.apply_occ(occ[rows], turns[rows, toks])
            found.append(np.unique(pack(kids, wx)))
        cand = np.unique(np.concatenate(found))
        new = cand[~np.isin(cand, seen)]
        seen = np.union1d(seen, new)
        frontier = new
        new_shapes = np.unique(np.concatenate([np.unique(pack(shapes_of(unpack(new[a:a + batch])), wp))
                                               for a in range(0, len(new), batch)] or [seen_shapes[:0]]))
        new_shapes = new_shapes[~np.isin(new_shapes, seen_shapes)]
        seen_shapes = np.union1d(seen_shapes, new_shapes)
        states.append(len(new))
        shapes.append(len(new_shapes))
        if log:
            log(f"  depth {d}: {len(new)} new states, {len(new_shapes)} new shapes ({time.perf_counter() - t0:.1f} s)")
        if not len(new):
            break
    return {"states": states, "shapes": shapes}


def benchmark(oracle: CurvyOracle, batch: int = 8192, proposals: int = 600, seed: int = 0) -> dict:
    """States per second for resolving all 36 tokens, on deep random-walk states."""
    gen = torch.Generator(device=oracle.device).manual_seed(seed)
    sync = (lambda: torch.cuda.synchronize()) if oracle.device.type == "cuda" else (lambda: None)
    t0 = time.perf_counter()
    s = oracle.walk(batch, proposals, generator=gen)
    sync()
    walk_s = time.perf_counter() - t0
    oracle.resolve(s[:64])
    sync()
    t0 = time.perf_counter()
    turns = oracle.resolve(s)
    sync()
    resolve_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    oracle.expand(s)
    sync()
    expand_s = time.perf_counter() - t0
    return {"device": str(oracle.device), "batch": batch, "walk_proposals": proposals, "walk_seconds": round(walk_s, 2),
            "resolve_seconds": round(resolve_s, 4), "states_resolved_per_second": round(batch / resolve_s),
            "tokens_resolved_per_second": round(batch * NTOK / resolve_s), "expand_seconds": round(expand_s, 4),
            "legal_tokens_per_state": round(float((turns >= 0).sum(1).float().mean()), 2),
            "home_shape_after_walk": int(oracle.is_home_shape(s).sum())}


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["curvy_copter_plus"]:
        o = load_oracle(arg)
        print(f"{arg}: {o.n_poses} poses, {o.n_placements} placements, {o.n_turns} turns, {len(o.facts.pairs)} colliding pairs")
        print(" twist:", json.dumps(twist_dependence(o.facts)))
        print(" check:", json.dumps(check_against_export(o)))
        print(" speed:", json.dumps(benchmark(o)))
