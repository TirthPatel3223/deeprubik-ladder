"""A batched legality oracle for the MF8 Skewby Copter Plus, in torch (GPU or CPU).

The puzzle jumbles: a turn can stop where another cut lines up, and the puzzle changes shape. Which turns are
legal then depends on the whole state, and only the model's own engine decides it (``Cube_Modeling/src/skewbycopter``).
Every cut passes through the centre, so nothing sweeps through anything: a turn is legal exactly when no piece
straddles its cut. Every question the engine asks to resolve a token is about one piece's *pose* (a piece shape at
an exact world transform):

- *category*: does the pose turn with an axis's cut, stay, or straddle it (then the axis is blocked);
- *candidates*: the turns of an axis that line one of a turning pose's cuts up with another axis's cut;
- *probes*: does a turning pose straddle that other cut at the stop, just past it, just short of it;
- *still clear*: no staying pose straddles the other cut.

The exporter writes the answers per pose (``Cube_Modeling/tools/export/partial/skewby-facts.gen.ts``, format
``skewby-facts/1``). This module composes them the way the engine's ``stops`` and ``resolveTurn`` do, for a batch of
states at once. A candidate turn *unlocks* a target cut when the staying poses are clear of it, the turning poses
are clear of it at the stop, and some turning pose crosses it just past or just short of the stop. The token ``+`` or
``-`` stops at the nearest unlocking candidate in its direction; the full turn is always possible when the axis is
not blocked.

A state is a pose per piece: ``(B, n_pieces)`` pose ids. The tables cover the poses play reaches. A turn that would
take a piece to a pose outside them is *unknown*: ``expand`` treats it as blocked (counting it in
``unknown_moves``), ``apply`` raises ``OracleError``.

Tokens are numbered as the header's ``tokens``: axis-major, per axis ``+``, ``-`` (the next stop clockwise and
anticlockwise), then the full turn (an edge's half turn; a corner's third clockwise, and anticlockwise).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
FORMAT = "skewby-facts/1"
NAME = "skewby_copter_plus"
MOVING, STRADDLE = 1, 2
TWO_PI = 2 * np.pi
BLOCKED = -1

__all__ = ["FactsMissing", "OracleError", "SkewbyFacts", "SkewbyOracle", "facts_dirs", "load_facts", "load_oracle"]


class FactsMissing(FileNotFoundError):
    """No facts export on this machine."""


class OracleError(RuntimeError):
    """A legal move takes a piece to a pose the facts do not cover."""


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def facts_dirs() -> list[Path]:
    """Where the facts are looked for, first found wins: ``$SKEWBY_FACTS_DIR``, ``data/partial/skewby_copter_plus/
    facts/``, then the Cube_Modeling checkout next to this repository."""
    dirs = []
    if os.environ.get("SKEWBY_FACTS_DIR"):
        dirs.append(Path(os.environ["SKEWBY_FACTS_DIR"]))
    dirs.append(ROOT / "data" / "partial" / NAME / "facts")
    model = Path(os.environ.get("CUBE_MODELING", ROOT.parent / "Cube_Modeling"))
    dirs.append(model / "tools" / "export" / "out" / "partial" / "skewby-copter-plus" / "facts")
    return dirs


def make_command() -> str:
    return "cd Cube_Modeling && FACTS=1 npx vitest run --config tools/export/partial/vitest.config.ts skewby-facts"


def _read_array(directory: Path, spec: dict) -> np.ndarray:
    raw = (directory / spec["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"{directory / spec['file']}: its sha256 does not match the header")
    return np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()


@dataclass(frozen=True)
class SkewbyFacts:
    header: dict
    cat: np.ndarray      # (X, NAX) bit0 turns with the axis, bit1 straddles its cut
    cand: np.ndarray     # (R, 5) rows (pose, axis, turn, target, bits)
    apply: np.ndarray    # (X, T) the pose turn k takes a pose to (-1: does not turn, or unknown)
    directory: Path
    _check: dict = field(default_factory=dict, compare=False, repr=False)

    def check_set(self) -> dict[str, np.ndarray]:
        if not self._check:
            for k in ("check_states", "check_turn", "check_next_token", "check_next_turn", "check_next"):
                self._check[k] = _read_array(self.directory, self.header["arrays"][k])
        return self._check

    def scrambles(self) -> list[dict]:
        return json.loads((self.directory / "scrambles.json").read_text(encoding="utf-8"))["scrambles"]


def read_facts(directory: str | Path) -> SkewbyFacts:
    directory = Path(directory)
    header = json.loads((directory / "header.json").read_text(encoding="utf-8"))
    if header.get("format") != FORMAT:
        raise ValueError(f"{directory}: format {header.get('format')!r}, expected {FORMAT!r} (re-export: {make_command()})")
    a = {k: _read_array(directory, header["arrays"][k]) for k in ("cat", "cand", "apply")}
    return SkewbyFacts(header=header, cat=a["cat"], cand=a["cand"], apply=a["apply"], directory=directory)


def load_facts() -> SkewbyFacts:
    for d in facts_dirs():
        if (d / "header.json").is_file():
            return read_facts(d)
    raise FactsMissing(f"no facts export in {', '.join(map(str, facts_dirs()))}; make it with: {make_command()}")


class SkewbyOracle:
    """Resolves tokens and applies turns for batches of states, on ``device``."""

    def __init__(self, facts: SkewbyFacts, device: str | torch.device | None = None, chunk: int | None = None) -> None:
        h = facts.header
        self.facts = facts
        self.device = torch.device(device or default_device())
        self.fdtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.chunk = chunk or (2048 if self.device.type == "cuda" else 256)
        X, T = facts.apply.shape
        self.n_poses, self.n_turns = X, T
        self.nax = len(h["axes"])
        self.axis_names = tuple(a["name"] for a in h["axes"])
        self.tokens = tuple(t["name"] for t in h["tokens"])
        self.n_tokens = len(self.tokens)
        self.n_pieces = len(h["pieces"])
        self.n_placements = len(h["placements"])
        dev = self.device
        lt = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=dev)  # noqa: E731
        self.tok_axis = lt([t["axis"] for t in h["tokens"]])
        self.tok_kind = lt([t["kind"] for t in h["tokens"]])
        self.turn_names = tuple(f"{self.axis_names[t['axis']]}@{t['degrees']:+.2f}" for t in h["turns"])
        self.turn_axis = lt([t["axis"] for t in h["turns"]])
        self.turn_inverse = lt([t["inverse"] for t in h["turns"]])
        self.pose_placement = lt([p["placement"] for p in h["poses"]])
        self.pose_kind = lt([p["kind"] for p in h["poses"]])
        self.piece_kind = lt([p["kind"] for p in h["pieces"]])
        self.home_pieces = lt([p["home_pose"] for p in h["pieces"]])
        self.home_placement_mask = torch.zeros(self.n_placements, dtype=torch.bool, device=dev)
        self.home_placement_mask[self.pose_placement[self.home_pieces]] = True
        self.full_turn = lt(h["full_turns"])                                                  # (NAX, 2)
        cat = facts.cat.astype(np.int16)
        self.moving_np = (cat & MOVING) != 0
        self.straddle_np = (cat & STRADDLE) != 0
        self.moving = torch.as_tensor(self.moving_np, device=dev)                            # (X, NAX)
        self.straddle = torch.as_tensor(self.straddle_np.astype(np.float32), dtype=self.fdtype, device=dev)  # (X, NAX)
        self.axis_off = torch.zeros(self.nax, dtype=torch.bool, device=dev)
        self._build_turn_tables(facts)
        self._build_unlock(facts)

    # -- preparation ------------------------------------------------------------------------------------------
    def _build_turn_tables(self, facts: SkewbyFacts) -> None:
        h, X, T, NAX = facts.header, self.n_poses, self.n_turns, self.nax
        turns = h["turns"]
        by_axis: list[list[int]] = [[] for _ in range(NAX)]
        for k, t in enumerate(turns):
            by_axis[t["axis"]].append(k)
        self.TA = max(len(l) for l in by_axis)
        turn_of = np.full((NAX, self.TA), -1, dtype=np.int64)
        local = np.zeros(T, dtype=np.int64)
        rank = np.full((NAX, 2, self.TA), 1 << 20, dtype=np.int64)       # nearest stop first; unusable last
        for a, ks in enumerate(by_axis):
            turn_of[a, :len(ks)] = ks
            theta = np.asarray([turns[k]["theta"] for k in ks])
            for i, k in enumerate(ks):
                local[k] = i
            for d in range(2):
                ang = np.where(theta < -1e-7, theta, theta - TWO_PI) if d == 0 else np.where(theta > 1e-7, theta, theta + TWO_PI)
                ok = np.flatnonzero(np.abs(ang) < TWO_PI - 1e-7)
                order = ok[np.argsort(np.abs(ang[ok]), kind="stable")]
                rank[a, d, order] = np.arange(len(order))
        self.turn_of = torch.as_tensor(turn_of, device=self.device)
        self.turn_local = torch.as_tensor(local, device=self.device)
        self.rank = torch.as_tensor(rank, device=self.device)
        # destinations per (pose, turn): the pose after the turn, the pose itself if it does not turn, -2 unknown;
        # column T is "no move"
        axis = np.asarray([t["axis"] for t in turns])
        turning = self.moving_np[:, axis]                                                    # (X, T)
        dest = np.repeat(np.arange(X)[:, None], T + 1, axis=1)
        dest[:, :T] = np.where(turning, np.where(facts.apply >= 0, facts.apply, -2), dest[:, :T])
        self.dest = torch.as_tensor(dest, dtype=torch.long, device=self.device)              # (X, T+1)
        self.unknown_pairs = int((turning & (facts.apply < 0)).sum())
        self.unk = self.dest == -2                                                            # (X, T+1)

    def _build_unlock(self, facts: SkewbyFacts) -> None:
        """One matrix (X, S, 3): for every (axis, turn, target) column, the pose's candidate bit, its straddle at the
        stop, and its straddle just past or just short."""
        X, NAX = self.n_poses, self.nax
        rows = facts.cand.astype(np.int64)
        x, a, k, t, bits = rows.T
        key = (a * self.n_turns + k) * NAX + t
        uniq, inv = np.unique(key, return_inverse=True)
        S = len(uniq)
        mat = np.zeros((X, S, 3), dtype=np.float32)
        mat[x, inv, 0] = (bits & 8) != 0
        mat[x, inv, 1] = (bits & 1) != 0
        mat[x, inv, 2] = (bits & 6) != 0
        col_target = uniq % NAX
        col_turn = (uniq // NAX) % self.n_turns
        col_axis = uniq // NAX // self.n_turns
        self.S = S
        self.unlock_mat = torch.as_tensor(mat.reshape(X, S * 3), dtype=self.fdtype, device=self.device)
        self.col_target = torch.as_tensor(col_target, dtype=torch.long, device=self.device)
        self.col_axis = torch.as_tensor(col_axis, dtype=torch.long, device=self.device)
        self.col_slot = torch.as_tensor(col_axis * self.TA + self.turn_local.cpu().numpy()[col_turn], dtype=torch.long,
                                        device=self.device)
        onehot = torch.zeros((S, self.nax * self.TA), dtype=self.fdtype, device=self.device)
        onehot[torch.arange(S, device=self.device), self.col_slot] = 1
        self.slot_onehot = onehot
        # poses that turn with axis a and straddle target t: (X, NAX * NAX)
        mt = self.moving_np[:, :, None] & self.straddle_np[:, None, :]
        self.moving_straddle = torch.as_tensor(mt.reshape(X, -1).astype(np.float32), dtype=self.fdtype, device=self.device)

    def restrict(self, axes_off: list[str] | tuple[str, ...]) -> "SkewbyOracle":
        """Forbid every token of the named axes (a restricted move set; the legality of the others is unchanged)."""
        self.axis_off[:] = False
        for name in axes_off:
            self.axis_off[self.axis_names.index(name)] = True
        return self

    # -- conversions ------------------------------------------------------------------------------------------
    def tensor(self, states) -> torch.Tensor:
        return torch.as_tensor(np.asarray(states) if not torch.is_tensor(states) else states, device=self.device).long()

    def occupancy(self, pieces: torch.Tensor) -> torch.Tensor:
        pieces = self.tensor(pieces)
        occ = torch.zeros((pieces.shape[0], self.n_poses), dtype=torch.bool, device=self.device)
        occ.scatter_(1, pieces, True)
        return occ

    def shape(self, pieces: torch.Tensor) -> torch.Tensor:
        """``(B, n_placements)`` occupied placements: the shape."""
        pl = self.pose_placement[self.tensor(pieces)]
        out = torch.zeros((pl.shape[0], self.n_placements), dtype=torch.bool, device=self.device)
        return out.scatter_(1, pl, True)

    def is_home_shape(self, pieces: torch.Tensor) -> torch.Tensor:
        """Every piece in a home placement of its kind: the cube shape."""
        return self.home_placement_mask[self.pose_placement[self.tensor(pieces)]].all(dim=1)

    def home(self, batch: int = 1) -> torch.Tensor:
        return self.home_pieces[None].repeat(batch, 1)

    # -- resolving tokens ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def resolve_occ(self, occ: torch.Tensor) -> torch.Tensor:
        """``(B, n_poses)`` occupied poses -> ``(B, n_tokens)`` the turn each token makes, -1 where it is blocked."""
        occ = torch.as_tensor(occ, device=self.device).bool()
        out = torch.empty((occ.shape[0], self.n_tokens), dtype=torch.long, device=self.device)
        for s in range(0, occ.shape[0], self.chunk):
            out[s:s + self.chunk] = self._resolve(occ[s:s + self.chunk])
        return out

    def resolve(self, pieces: torch.Tensor) -> torch.Tensor:
        return self.resolve_occ(self.occupancy(pieces))

    @torch.no_grad()
    def resolve_known(self, pieces: torch.Tensor) -> torch.Tensor:
        """Like ``resolve`` but a token whose turn would take a piece outside the tables counts as blocked, so every
        move returned can be applied. (A rare loss of a legal move: the shape rung and the searches do without it.)"""
        pieces = self.tensor(pieces)
        turns = self.resolve(pieces)
        k = torch.where(turns >= 0, turns, torch.full_like(turns, self.n_turns))
        bad = torch.zeros(turns.shape, dtype=torch.bool, device=self.device)
        step = max(1, (1 << 26) // (turns.shape[1] * pieces.shape[1]))
        for a in range(0, turns.shape[0], step):
            bad[a:a + step] = self.unk[pieces[a:a + step, None, :], k[a:a + step, :, None]].any(dim=2)
        self.unknown_moves += int(bad.sum())
        return torch.where(bad, torch.full_like(turns, BLOCKED), turns)

    def _resolve(self, occ: torch.Tensor) -> torch.Tensor:
        B, X, NAX, TA, S = occ.shape[0], self.n_poses, self.nax, self.TA, self.S
        f = occ.to(self.fdtype)
        blocked = ((f @ self.straddle) > 0.5) | self.axis_off[None]                          # (B, NAX)
        # staying straddlers of target t when axis a turns: all straddlers of t minus the turning ones
        total = f @ self.straddle                                                            # (B, NAX)
        mov = (f @ self.moving_straddle).view(B, NAX, NAX)
        still_bad = (total[:, None, :] - mov) > 0.5                                          # (B, a, t)
        r = (f @ self.unlock_mat).view(B, S, 3) > 0.5
        present, at, ps = r[:, :, 0], r[:, :, 1], r[:, :, 2]
        bad = still_bad[:, self.col_axis, self.col_target]                                   # (B, S)
        unlock = present & ~at & ps & ~bad
        unl = ((unlock.to(self.fdtype) @ self.slot_onehot) > 0.5).view(B, NAX, TA)
        big = 1 << 20
        score = torch.where(unl[:, :, None, :], self.rank[None], torch.full_like(self.rank[None], big))  # (B,NAX,2,TA)
        best, tl = score.min(dim=3)                                                          # (B, NAX, 2)
        has = best < big
        out = torch.full((B, NAX, 4), BLOCKED, dtype=torch.long, device=self.device)
        axes = torch.arange(NAX, device=self.device)
        for d in range(2):
            ok = has[:, :, d] & ~blocked
            out[:, :, d] = torch.where(ok, self.turn_of[axes[None], tl[:, :, d]], out[:, :, d])
        for d in range(2):
            out[:, :, 2 + d] = torch.where(~blocked, self.full_turn[:, d][None].expand(B, NAX), out[:, :, 2 + d])
        return out[:, self.tok_axis, self.tok_kind]

    # -- applying turns ------------------------------------------------------------------------------------------
    def apply(self, pieces: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
        """``(B, n_pieces)`` states after one turn each (negative: no move). Raises ``OracleError`` if a piece would go
        to a pose outside the tables."""
        pieces, turns = self.tensor(pieces), self.tensor(turns)
        k = torch.where(turns >= 0, turns, torch.full_like(turns, self.n_turns))
        out = self.dest[pieces, k[:, None]]
        if bool((out == -2).any()):
            raise OracleError("a turn takes a piece to a pose outside the facts")
        return out

    def try_apply(self, pieces: torch.Tensor, turns: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Like ``apply`` but a state whose turn leaves the tables stays as it is, with ``ok`` False for it."""
        pieces, turns = self.tensor(pieces), self.tensor(turns)
        k = torch.where(turns >= 0, turns, torch.full_like(turns, self.n_turns))
        out = self.dest[pieces, k[:, None]]
        bad = (out == -2).any(dim=1)
        return torch.where(bad[:, None], pieces, out), ~bad

    def turning_pieces(self, pieces: torch.Tensor, axis: int) -> torch.Tensor:
        return self.moving[self.tensor(pieces), axis]

    @torch.no_grad()
    def expand(self, pieces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Every token of every state: ``turns (B, n_tokens)`` (-1 blocked, or unknown to the tables) and the states
        they lead to ``(B, n_tokens, n_pieces)`` (a blocked token leaves the state as it is)."""
        pieces = self.tensor(pieces)
        turns = self.resolve(pieces)
        B, K = pieces.shape[0], self.n_tokens
        k = torch.where(turns >= 0, turns, torch.full_like(turns, self.n_turns))              # (B, K)
        kids = self.dest[pieces[:, None, :], k[:, :, None]]                                   # (B, K, N)
        unknown = (kids == -2).any(dim=2)
        self.unknown_moves += int(unknown.sum())
        kids = torch.where(unknown[:, :, None], pieces[:, None, :].expand(B, K, -1), kids)
        turns = torch.where(unknown, torch.full_like(turns, BLOCKED), turns)
        return turns, kids

    unknown_moves = 0

    @torch.no_grad()
    def walk(self, batch: int, proposals: int, generator: torch.Generator | None = None,
             start: torch.Tensor | None = None) -> torch.Tensor:
        """``batch`` random walks of ``proposals`` steps: every step proposes one of the tokens uniformly, and a blocked
        (or unknown) one leaves the state as it is."""
        s = self.home(batch) if start is None else self.tensor(start).clone()
        rows = torch.arange(s.shape[0], device=self.device)
        for _ in range(proposals):
            tok = torch.randint(0, self.n_tokens, (s.shape[0],), device=self.device, generator=generator)
            turns = self.resolve(s)[rows, tok]
            kids = self.dest[s, torch.where(turns >= 0, turns, torch.full_like(turns, self.n_turns))[:, None]]
            bad = (kids == -2).any(dim=1)
            self.unknown_moves += int(bad.sum())
            s = torch.where(bad[:, None], s, kids)
        return s


@lru_cache(maxsize=None)
def load_oracle(device: str | None = None) -> SkewbyOracle:
    return SkewbyOracle(load_facts(), device)


# -- checks ----------------------------------------------------------------------------------------------------------

def check_against_export(oracle: SkewbyOracle) -> dict:
    """Compare the oracle with the exporter's check set (the memoised resolver, itself checked against the unmodified
    engine): every token's turn, and two random legal moves' next states (exact poses)."""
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
        first = {"state": i, "token": oracle.tokens[tok], "oracle": int(got[i, tok]), "export": int(want[i, tok])}
    bad_next = checked = 0
    tok = oracle.tensor(c["check_next_token"])
    turn = oracle.tensor(c["check_next_turn"])
    nxt_all = oracle.tensor(c["check_next"])
    for q in range(2):
        rows = torch.nonzero(tok[:, q] >= 0).flatten()
        nxt = oracle.apply(states[rows], turn[rows, q])
        bad_next += int((nxt != nxt_all[rows, q]).any(dim=1).sum())
        checked += len(rows)
    return {"states": K, "tokens": K * oracle.n_tokens, "legal_tokens": int((want >= 0).sum()),
            "token_mismatches": int(diff.sum()), "next_state_mismatches": bad_next, "next_states_checked": checked,
            "first_mismatch": first, "resolve_seconds": round(seconds, 3), "states_per_second": round(K / seconds, 1)}


def replay_scrambles(oracle: SkewbyOracle) -> dict:
    """Replay the simulator's scrambles turn by turn with the oracle's tables: every scramble must end on exactly the
    simulator's poses, piece by piece. A scramble also turns to stops beyond the nearest one, which no token does
    (``moves_not_a_token``): those are legal turns of the engine, and the tables follow them. Test inputs only."""
    h = oracle.facts.header
    key = {(t["axis"], round(t["c"], 6), round(t["s"], 6) + 0.0): k for k, t in enumerate(h["turns"])}
    scr = oracle.facts.scrambles()
    ok = moves = not_token = wrong_end = 0
    for sc in scr:
        s = oracle.home()
        good = True
        for a, c, sn in sc["moves"]:
            k = key[(a, round(c, 6), round(sn, 6) + 0.0)]
            turns = oracle.resolve(s)[0]
            moves += 1
            if not bool((turns == k).any()):
                not_token += 1
                good = False
            s = oracle.apply(s, torch.tensor([k], device=oracle.device))
        if not bool((s[0].cpu() == torch.tensor(sc["final"])).all()):
            wrong_end += 1
            good = False
        ok += good
    return {"scrambles": len(scr), "replayed_exactly": ok, "moves": moves, "moves_not_a_token": not_token,
            "wrong_final_state": wrong_end}
