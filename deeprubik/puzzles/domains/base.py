"""Puzzle domains in the style of DeepCubeA's environment files, for puzzles whose moves are not always legal.

    from deeprubik.puzzles.domains import get_domain
    env = get_domain("cuboid-3x3x9")
    states, depths = env.generate_states(10_000, (0, 100))     # random legal scrambles
    ok = env.legal(states)                                     # (B, A) which moves are possible
    kids, costs, ok = env.expand(states)                       # every child of every state

A state is one row of integers: for each piece, its *pose* (that piece at one exact orientation). There is no shape
graph: a move is legal when the puzzle's rule says so, and the rule is computed from the state. The solved puzzle's
geometry is data taken from the 3D model (``data/<id>.json``, format puzzle-domain/1); the rules are the Python in
``cuboids.py``, ``mixup.py`` and ``skewb_mixup.py``.

Why it is fast. Everything a rule asks is a fact about one piece in one pose ("does it cross this cut?", "which cap
cells does it fill?"). There are few poses (hundreds to thousands), so each fact is worked out once and kept as bits
of a 64-bit word. A check on a batch of states is one table lookup and a bitwise OR over the pieces. All of it is
NumPy on whole batches; no Python loop runs over states.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
FORMAT = "puzzle-domain/1"
STAY, MOVE, STRADDLE = 0, 1, 2
UNKNOWN = -2
_WORD = 64


class IllegalMove(RuntimeError):
    """A move was made in a state where it is blocked."""


def _rotation(axis, deg: float) -> np.ndarray:
    x, y, z = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def _cube_rotations() -> list[np.ndarray]:
    out = [np.eye(3)]
    gens = [_rotation(a, 90) for a in np.eye(3)]
    for m in out:
        for g in gens:
            n = np.round(g @ m)
            if not any(np.array_equal(n, o) for o in out):
                out.append(n)
    return out


def _grid(a: np.ndarray) -> np.ndarray:
    """Coordinates as integers for matching. The offset keeps the usual values (0, 1/2, sqrt 2 ...) off a rounding edge."""
    return np.floor(np.asarray(a) * 1e4 + 0.3137).astype(np.int64)


def pack_bits(bits: np.ndarray) -> np.ndarray:
    """(X, F) booleans -> (X, W) uint64 words, fact f in bit f % 64 of word f // 64."""
    bits = np.asarray(bits, dtype=bool)
    words = max(1, -(-bits.shape[1] // _WORD))
    out = np.zeros((bits.shape[0], words), dtype=np.uint64)
    for f in range(bits.shape[1]):
        out[:, f // _WORD] |= bits[:, f].astype(np.uint64) << np.uint64(f % _WORD)
    return out


class Domain:
    """One puzzle. Subclasses add their rule: ``_facts`` (per pose, once) and ``_rule`` (per batch)."""

    #: a piece may be free on its own in more poses than play reaches; past this many, poses are found by playing
    max_poses_per_piece = 150

    def __init__(self, spec: dict) -> None:
        if spec.get("format") != FORMAT:
            raise ValueError(f"expected format {FORMAT}, got {spec.get('format')!r}")
        self.spec = spec
        self.name, self.title, self.params = spec["id"], spec["title"], spec["params"]
        self.actions = spec["actions"]
        self.moves = tuple(a["name"] for a in self.actions)
        self.num_moves = len(self.moves)
        self.inverse = np.array([a["inverse"] for a in self.actions])
        self.pieces = spec["pieces"]
        self.n_pieces = len(self.pieces)
        self.empty = len(spec["colours"])                      # the colour of a position with no sticker on it
        self._points = [np.asarray(p["points"], dtype=np.float64) for p in self.pieces]
        self._stickers = [(np.array([s["centre"] for s in p["stickers"]], dtype=np.float64).reshape(-1, 3),
                           np.array([s["normal"] for s in p["stickers"]], dtype=np.float64).reshape(-1, 3),
                           np.array([s["colour"] for s in p["stickers"]], dtype=np.int64)) for p in self.pieces]
        self.max_stickers = max(len(s[2]) for s in self._stickers)
        # moves that turn the same slab share every fact but the destination
        slabs: dict[str, int] = {}
        self.action_slab = np.array([slabs.setdefault(self._slab_key(a), len(slabs)) for a in self.actions])
        self.slabs = [self.actions[int(np.flatnonzero(self.action_slab == k)[0])] for k in range(len(slabs))]
        self._axes = np.array([s["axis"] for s in self.slabs], dtype=np.float64)
        self._compile()

    # -- the pose table (built once) ---------------------------------------------------------------------------------
    @staticmethod
    def _slab_key(a: dict) -> str:
        return json.dumps([a["axis"], a["lo"], a["hi"], a["cuts"], a.get("at"), a.get("side")])

    def _compile(self) -> None:
        self._rots: list[np.ndarray] = []
        self._rot_index: dict[bytes, int] = {}
        self._rot_mul: dict[tuple[int, int], int] = {}
        self._turns = [_rotation(a["axis"], a["deg"]) for a in self.actions]
        self._pose_index: dict[tuple[int, int], int] = {}
        self._pose: list[tuple[int, int]] = []                 # (piece, rotation)
        self._side: list[np.ndarray] = []                      # per slab: STAY, MOVE or STRADDLE
        self._dest: list[np.ndarray] = []                      # per action: the pose after it
        self._slot: list[int] = []                             # the space the body fills, whichever piece it is
        self._slot_index: dict[bytes, int] = {}
        self._slot_points: list[np.ndarray] = []
        self._pos: list[np.ndarray] = []                       # position of each sticker
        self._pos_index: dict[tuple, int] = {}
        one = self._intern(np.eye(3))
        self.home_state = np.array([self._add_pose(p, one) for p in range(self.n_pieces)], dtype=np.int32)
        for p in range(self.n_pieces):
            self._close(p)
        self._goals()
        self._freeze()

    def _intern(self, m: np.ndarray) -> int:
        key = _grid(m).tobytes()
        k = self._rot_index.get(key)
        if k is None:
            k = self._rot_index[key] = len(self._rots)
            u, _, v = np.linalg.svd(m)                         # keep it a rotation: no drift over long products
            self._rots.append(u @ v)
        return k

    def _add_pose(self, piece: int, rot: int) -> int:
        key = (piece, rot)
        x = self._pose_index.get(key)
        if x is not None:
            return x
        x = self._pose_index[key] = len(self._pose)
        self._pose.append(key)
        m = self._rots[rot]
        pts = self._points[piece] @ m.T
        self._side.append(self._sides(piece, m, pts))
        self._dest.append(np.full(self.num_moves, UNKNOWN, dtype=np.int64))
        grid = _grid(pts)
        body = np.unique(grid, axis=0).tobytes()
        slot = self._slot_index.setdefault(body, len(self._slot_index))
        if slot == len(self._slot_points):
            self._slot_points.append(pts)
        self._slot.append(slot)
        centre, normal, _ = self._stickers[piece]
        pos = np.full(self.max_stickers, -1, dtype=np.int64)
        for k, row in enumerate(_grid(np.concatenate([centre @ m.T, normal @ m.T], axis=1))):
            pos[k] = self._pos_index.setdefault((slot, row.tobytes()), len(self._pos_index))
        self._pos.append(pos)
        return x

    def _sides(self, piece: int, rot: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """THE basic check. If a cut plane passes through the piece it straddles, and the slab cannot turn; if the
        piece lies inside the slab it moves; otherwise it stays."""
        tol = self.spec["tol"]
        along = pts @ self._axes.T
        lo, hi = along.min(axis=0), along.max(axis=0)
        out = np.empty(len(self.slabs), dtype=np.int8)
        for k, s in enumerate(self.slabs):
            if any(lo[k] < c - tol and hi[k] > c + tol for c in s["cuts"]):
                out[k] = STRADDLE
            elif s["lo"] - 1e-4 <= (lo[k] + hi[k]) / 2 <= s["hi"] + 1e-4:
                out[k] = MOVE
            else:
                out[k] = STAY
        return out

    def _follow(self, x: int, a: int, add: bool = True) -> int:
        """The pose that action a takes pose x to, added to the table if it is new (or left unknown)."""
        if self._dest[x][a] != UNKNOWN:
            return int(self._dest[x][a])
        piece, rot = self._pose[x]
        if self._side[x][self.action_slab[a]] != MOVE:
            y = x                                              # it stays (or straddles: then the move is never made)
        else:
            r = self._rot_mul.get((a, rot))
            if r is None:
                r = self._rot_mul[(a, rot)] = self._intern(self._turns[a] @ self._rots[rot])
            if not add and (piece, r) not in self._pose_index:
                return UNKNOWN
            y = self._add_pose(piece, r)
        self._dest[x][a] = y
        return y

    def _close(self, piece: int) -> None:
        """Every pose the piece can reach if no other piece is in its way."""
        first = (int(self.home_state[piece]), self._context(None, None))
        todo, seen, poses = deque([first]), {first}, set()
        while todo and len(poses) <= self.max_poses_per_piece:
            x, c = todo.popleft()
            poses.add(x)
            for a in range(self.num_moves):
                d = self._context(c, a)
                if d is None:
                    continue
                nxt = (self._follow(x, a), d)
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        if todo:                                               # too many: link the poses found, leave the rest unknown
            for x in range(first[0], len(self._pose)):
                if self._pose[x][0] == piece:
                    for a in range(self.num_moves):
                        self._follow(x, a, add=False)

    def _context(self, context, action):
        """What a rule remembers besides the piece itself while poses are listed: the context after ``action``, None if
        the action is impossible in this one. ``_context(None, None)`` is the solved puzzle's."""
        return 0

    def _goals(self) -> None:
        """The solved puzzle in every whole-puzzle orientation whose poses exist."""
        rows = [self.home_state]
        for g in _cube_rotations()[1:]:
            r = self._rot_index.get(_grid(g).tobytes())
            row = [self._pose_index.get((p, r)) for p in range(self.n_pieces)]
            if None not in row:
                rows.append(np.array(row, dtype=np.int32))
        self.goal_states = np.stack(rows)

    def _freeze(self) -> None:
        """The lists as arrays."""
        self.n_poses = len(self._pose)
        self.side = np.stack(self._side)
        dest = np.stack(self._dest)
        self._has_unknown = bool((dest == UNKNOWN).any())
        self.dest = dest.astype(np.int16 if self.n_poses < 32000 else np.int32)
        self.slot = np.asarray(self._slot, dtype=np.int32)
        self.n_slots = len(self._slot_index)
        self.positions = np.stack(self._pos)
        self.n_positions = len(self._pos_index)
        self.pose_piece = np.array([p for p, _ in self._pose])
        colour = np.full((self.n_poses, self.max_stickers), self.empty, dtype=np.uint8)
        for x, p in enumerate(self.pose_piece):
            colour[x, :len(self._stickers[p][2])] = self._stickers[p][2]
        self._colour = colour
        self.goal_colours = self.colours(self.goal_states)
        rng = np.random.default_rng(20261221)
        look = rng.integers(0, 2 ** 64, size=(self.n_positions + 1, self.empty + 1), dtype=np.uint64)
        look[-1] = 0                                           # position -1: no sticker
        slot_key = rng.integers(0, 2 ** 64, size=self.n_slots, dtype=np.uint64)
        self._slot_hash = slot_key[self.slot]
        with np.errstate(over="ignore"):
            self._look_hash = look[self.positions, self._colour].sum(axis=1, dtype=np.uint64) + self._slot_hash
        self.home_shapes = np.unique(self.shape_hash(self.goal_states))
        k = len(self.slabs)
        self._n_slabs = k
        self._bits = pack_bits(np.concatenate([self.side == STRADDLE, self.side == MOVE, self._facts()], axis=1))
        self._straddle_at, self._move_at, self._extra_at = 0, k, 2 * k

    # -- the rule ----------------------------------------------------------------------------------------------------
    def _facts(self) -> np.ndarray:
        """More yes/no facts per pose for the subclass's rule: (n_poses, F)."""
        return np.zeros((self.n_poses, 0), dtype=bool)

    def _rule(self, states: np.ndarray, seen: np.ndarray, ok: np.ndarray) -> np.ndarray:
        """The subclass's extra conditions on the slabs. ``ok``: (B, slabs) turns no piece blocks."""
        return ok

    def any_piece(self, states: np.ndarray) -> np.ndarray:
        """(B, W) words: bit f is set if fact f holds for at least one piece of the state."""
        out = self._bits[states[:, 0]]
        for p in range(1, self.n_pieces):
            out |= self._bits[states[:, p]]
        return out

    @staticmethod
    def read(seen: np.ndarray, first: int, count: int) -> np.ndarray:
        """Facts first .. first + count - 1 of the words as (B, count) booleans."""
        a, b = first // _WORD, -(-(first + count) // _WORD)
        bits = np.unpackbits(np.ascontiguousarray(seen[:, a:b]).view(np.uint8), axis=1, bitorder="little")
        return bits[:, first - a * _WORD:first - a * _WORD + count].view(bool)

    def legal(self, states: np.ndarray) -> np.ndarray:
        """(B, pieces) states -> (B, moves) booleans: which moves are possible."""
        states = self._batch(states)
        return self._legal_slabs(states)[:, self.action_slab]

    def _legal_slabs(self, states: np.ndarray) -> np.ndarray:
        seen = self.any_piece(states)
        k = self._n_slabs
        ok = ~self.read(seen, self._straddle_at, k) & self.read(seen, self._move_at, k)
        return self._rule(states, seen, ok)

    # -- DeepCubeA's environment interface ---------------------------------------------------------------------------
    def _batch(self, states) -> np.ndarray:
        states = np.asarray(states)
        return states[None] if states.ndim == 1 else states

    def get_num_moves(self) -> int:
        return self.num_moves

    def generate_goal_states(self, num_states: int) -> np.ndarray:
        return np.repeat(self.home_state[None], num_states, axis=0)

    def next_state(self, states: np.ndarray, action, check: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """The states after ``action`` (one move, or one per state) and the transition costs. With ``check`` a blocked
        move raises ``IllegalMove``."""
        states = self._batch(states)
        action = np.broadcast_to(np.asarray(action), (len(states),))
        if check:
            bad = np.flatnonzero(~self.legal(states)[np.arange(len(states)), action])
            if len(bad):
                raise IllegalMove(f"{self.name}: {self.moves[action[bad[0]]]} is blocked in state {int(bad[0])}")
        out = self.dest[states, action[:, None]].astype(np.int32)
        if self._has_unknown and (out == UNKNOWN).any():
            self._grow(states, action)
            out = self.dest[states, action[:, None]].astype(np.int32)
        return out, np.ones(len(states), dtype=np.float32)

    def prev_state(self, states: np.ndarray, action) -> np.ndarray:
        """The states that ``action`` leads from. A legal move can always be undone, so this is its inverse."""
        return self.next_state(states, self.inverse[np.asarray(action)])[0]

    def expand(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every child: states (B, moves, pieces), costs (B, moves) and legality (B, moves). A blocked move's child is
        the state itself at infinite cost, so a minimum over children ignores it."""
        states = self._batch(states)
        ok = self.legal(states)
        kids = np.empty((len(states), self.num_moves, self.n_pieces), dtype=self.dest.dtype)
        for i in range(0, len(states), 256):                   # blocks that fit the processor's cache
            s = states[i:i + 256]
            block = np.take(self.dest, s, axis=0).transpose(0, 2, 1)
            np.copyto(kids[i:i + 256], block)
        b, a = np.nonzero(~ok)
        kids[b, a] = states[b]
        if self._has_unknown and (kids == UNKNOWN).any():
            b, a = np.nonzero((kids == UNKNOWN).any(axis=2))
            self._grow(states[b], a)
            return self.expand(states)
        return kids, np.where(ok, np.float32(1), np.float32(np.inf)), ok

    def _grow(self, states: np.ndarray, action: np.ndarray) -> None:
        """Play reached poses that are not in the table yet: add them."""
        for x, a in np.unique(np.stack([states.ravel(), np.repeat(action, states.shape[1])], axis=1), axis=0):
            self._follow(int(x), int(a))
        self._freeze()

    def random_step(self, states: np.ndarray, rng: np.random.Generator, last: np.ndarray | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
        """One uniformly random legal move in every state, not undoing ``last`` where there is another choice. Returns
        the new states and the moves (-1 where a state has no legal move)."""
        ok = self.legal(states)
        if last is not None:
            rows = np.flatnonzero(last >= 0)
            keep = ok.copy()
            keep[rows, self.inverse[last[rows]]] = False
            ok = np.where(keep.any(axis=1)[:, None], keep, ok)
        count = ok.sum(axis=1)
        pick = (rng.random(len(states)) * count).astype(np.int64)
        move = (np.cumsum(ok, axis=1, dtype=np.int16) > pick[:, None]).argmax(axis=1)
        stuck = count == 0
        out = self.next_state(states, move, check=False)[0]
        if stuck.any():
            out[stuck], move[stuck] = states[stuck], -1
        return out, move

    def generate_states(self, num_states: int, back_max: int | tuple[int, int], seed: int | np.random.Generator | None = None
                        ) -> tuple[np.ndarray, np.ndarray]:
        """Training states: random legal scrambles of the solved puzzle, each of its own random length in the range.
        Returns the states and their lengths (an upper bound on the cost-to-go, since every move can be undone)."""
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        lo, hi = (0, back_max) if np.isscalar(back_max) else back_max
        depth = np.sort(rng.integers(lo, hi + 1, size=num_states))[::-1]
        states = self.generate_goal_states(num_states)
        last = np.full(num_states, -1)
        for t in range(hi):
            n = int(np.searchsorted(-depth, -t))               # the first n states still have moves to make
            if n == 0:
                break
            states[:n], last[:n] = self.random_step(states[:n], rng, last[:n])
        order = rng.permutation(num_states)
        return states[order], depth[order]

    def is_solved(self, states: np.ndarray) -> np.ndarray:
        """One colour per side in the solved shape, in any whole-puzzle orientation the puzzle can reach."""
        states = self._batch(states)
        out = np.zeros(len(states), dtype=bool)
        near = np.flatnonzero(self.is_home_shape(states))      # few states pass, so few are painted
        if len(near):
            out[near] = (self.colours(states[near])[:, None, :] == self.goal_colours[None]).all(axis=2).any(axis=1)
        return out

    # -- views of a state --------------------------------------------------------------------------------------------
    def colours(self, states: np.ndarray) -> np.ndarray:
        """(B, positions) the colour at every sticker position, ``empty`` where there is no sticker."""
        states = self._batch(states)
        out = np.full((len(states), self.n_positions + 1), self.empty, dtype=np.uint8)
        pos = self.positions[states].reshape(len(states), -1)
        np.put_along_axis(out, np.where(pos < 0, self.n_positions, pos), self._colour[states].reshape(len(states), -1), axis=1)
        return out[:, :-1]

    def state_to_nnet_input(self, states: np.ndarray) -> list[np.ndarray]:
        """The network's input as in DeepCubeA: one integer per position, to be one-hot encoded to ``one_hot_depth``."""
        return [self.colours(states)]

    @property
    def state_dim(self) -> int:
        return self.n_positions

    @property
    def one_hot_depth(self) -> int:
        return self.empty + 1

    def _sum(self, table: np.ndarray, states: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return table[self._batch(states)].sum(axis=1, dtype=np.uint64)

    def state_hash(self, states: np.ndarray) -> np.ndarray:
        """64-bit keys: equal for states that look the same (two identical pieces swapped are the same state)."""
        return self._sum(self._look_hash, states)

    def shape_hash(self, states: np.ndarray) -> np.ndarray:
        """64-bit keys of the shape alone: which spaces are filled."""
        return self._sum(self._slot_hash, states)

    def is_home_shape(self, states: np.ndarray) -> np.ndarray:
        """The solved shape (in any reachable orientation), whatever the colours."""
        return np.isin(self.shape_hash(states), self.home_shapes)

    def play(self, word: str | list, states: np.ndarray | None = None) -> np.ndarray:
        """Play moves by name (``"R2 U F'"``) or index from the solved state (or the given states), checking each one."""
        s = self.generate_goal_states(1) if states is None else self._batch(states)
        for m in word.split() if isinstance(word, str) else word:
            s = self.next_state(s, self.moves.index(m) if isinstance(m, str) else m)[0]
        return s

    def __repr__(self) -> str:
        return (f"<{type(self).__name__} {self.name}: {self.n_pieces} pieces, {self.num_moves} moves, {self.n_poses} poses, "
                f"{self.n_slots} slots, {self.n_positions} sticker positions>")
