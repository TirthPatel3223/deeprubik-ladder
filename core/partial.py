"""Puzzles whose moves are legal only in some states: bandaged and jumbling puzzles.

A move is still a fixed permutation of positions, a gather table as in ``core/gather_engine.py``, but it
may only be made when the puzzle's *shape* allows it. The shape is which positions are occupied, colours
ignored. Every position belongs to one placement of one kind of piece, so the occupied positions say where
every piece is, and so which moves are legal. The puzzles here have one more property: the inverse of a
move just made is legal again, so the state graph is undirected. The checks below verify that on every
reachable shape rather than assume it.

Legality comes in two forms:

* ``BlockerRule``: a move is blocked if any of its listed positions is occupied. For tables files and
  small puzzles such as the 8-puzzle, where each position belongs to one placement by construction.
* ``ShapeGraph``: every reachable shape with its legal moves. For 3D models, whose own engine decides
  legality and lists the shapes (``core/partial_io.py``), and for planar models (``core/geometry.py``).

Group code (structure discovery, ladder design, the rungs) never receives a ``PartialPuzzle``:
``core/groupoid.py`` first reduces it to an ordinary ``GatherPuzzle`` on the home shape, whose moves are
loops (move sequences that leave the home shape and return to it).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from core.fingerprint import digest, puzzle_fingerprint
from core.gather_engine import GatherPuzzle


class IllegalMove(RuntimeError):
    """A move was made in a state where it is blocked."""

    def __init__(self, step: int, move: int, name: str = "") -> None:
        super().__init__(f"move {step + 1} ({name or move}) is blocked in the state it is made in")
        self.step = step
        self.move = move


def _void(rows: np.ndarray) -> np.ndarray:
    """Each row of a 2-D integer array as one opaque value, so rows can be sorted and binary-searched."""
    rows = np.ascontiguousarray(rows)
    return rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel()


def occupied_keys(occupied: np.ndarray, width: int) -> np.ndarray:
    """(B, N) occupancy -> (B, width) sorted occupied positions. Raises if a row has another count."""
    occupied = np.atleast_2d(np.asarray(occupied, dtype=bool))
    counts = occupied.sum(axis=1)
    if not (counts == width).all():
        bad = int(np.flatnonzero(counts != width)[0])
        raise ValueError(f"state {bad} has {int(counts[bad])} occupied positions, not {width}")
    return np.nonzero(occupied)[1].reshape(len(occupied), width).astype(np.int32)


# -- legality rules ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockerRule:
    """A move is legal iff none of its blocker positions is occupied."""
    blockers: tuple[np.ndarray, ...]
    n_positions: int

    def __post_init__(self) -> None:
        blockers = tuple(np.unique(np.asarray(b, dtype=np.int64)) for b in self.blockers)
        for b in blockers:
            if len(b) and (b.min() < 0 or b.max() >= self.n_positions):
                raise ValueError("a blocker position is out of range")
        object.__setattr__(self, "blockers", blockers)
        mat = np.zeros((self.n_positions, len(blockers)), dtype=np.int32)
        for m, b in enumerate(blockers):
            mat[b, m] = 1
        object.__setattr__(self, "_mat", mat)

    @property
    def num_moves(self) -> int:
        return len(self.blockers)

    def legal(self, occupied: np.ndarray) -> np.ndarray:
        """(B, N) occupancy -> (B, M) legal moves."""
        occ = np.atleast_2d(np.asarray(occupied, dtype=np.int32))
        return (occ @ self._mat) == 0

    def fingerprint(self) -> str:
        return digest("blockers", self.n_positions, list(self.blockers))


@dataclass
class ShapeGraph:
    """Every shape reachable from the home shape, in breadth-first order, with its legal moves.

    ``keys[s]`` are the occupied positions of shape ``s``, sorted; shape 0 is the home shape. The edges
    (``edge_ptr``/``edge_move``/``edge_target``, compressed rows sorted by move) list every legal move of a
    shape and the shape it leads to. ``parent``/``parent_move`` are a breadth-first spanning tree: shape
    ``s`` is reached from home by ``path(s)``. ``tracks[s]`` (filled by ``compute_tracks``) is where each
    home sticker sits after that path: column j follows the sticker that is at ``keys[0][j]`` when home.
    """
    keys: np.ndarray
    parent: np.ndarray
    parent_move: np.ndarray
    edge_ptr: np.ndarray
    edge_move: np.ndarray
    edge_target: np.ndarray
    num_moves: int
    dist: np.ndarray | None = None
    tracks: np.ndarray | None = None
    source: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.keys = np.ascontiguousarray(self.keys, dtype=np.int32)
        self.parent = np.asarray(self.parent, dtype=np.int64)
        self.parent_move = np.asarray(self.parent_move, dtype=np.int32)
        self.edge_ptr = np.asarray(self.edge_ptr, dtype=np.int64)
        self.edge_move = np.asarray(self.edge_move, dtype=np.int32)
        self.edge_target = np.asarray(self.edge_target, dtype=np.int64)
        s = len(self.keys)
        if self.keys.ndim != 2 or not s:
            raise ValueError("keys must be a non-empty (S, D) array")
        if self.parent.shape != (s,) or self.parent_move.shape != (s,) or self.edge_ptr.shape != (s + 1,):
            raise ValueError("parent, parent_move and edge_ptr must have one entry per shape (edge_ptr one more)")
        if self.edge_ptr[0] != 0 or self.edge_ptr[-1] != len(self.edge_move) or len(self.edge_move) != len(self.edge_target):
            raise ValueError("edge_ptr does not match the edge arrays")
        if self.parent[0] != -1 or (s > 1 and not (self.parent[1:] < np.arange(1, s)).all()):
            raise ValueError("shapes must be in breadth-first order: home first, every parent before its child")
        # sort each shape's edges by move (the exporter may list them in any order)
        src = np.repeat(np.arange(s), np.diff(self.edge_ptr))
        order = np.lexsort((self.edge_move, src))
        self.edge_move, self.edge_target = self.edge_move[order], self.edge_target[order]
        src = src[order]
        self._edge_key = src * self.num_moves + self.edge_move
        if len(self._edge_key) > 1 and not (np.diff(self._edge_key) > 0).all():
            raise ValueError("a shape lists the same move twice")
        if self.dist is None:
            dist = np.zeros(s, dtype=np.int32)
            for k in range(1, s):
                dist[k] = dist[self.parent[k]] + 1
            self.dist = dist
        else:
            self.dist = np.asarray(self.dist, dtype=np.int32)
        v = _void(self.keys)
        self._order = np.argsort(v, kind="stable")
        self._sorted = v[self._order]
        if s > 1 and (self._sorted[1:] == self._sorted[:-1]).any():
            raise ValueError("two shapes have the same key")

    # -- size ------------------------------------------------------------------------------------------
    @property
    def n_shapes(self) -> int:
        return len(self.keys)

    @property
    def width(self) -> int:
        """Occupied positions per shape (the number of stickers)."""
        return self.keys.shape[1]

    @property
    def n_edges(self) -> int:
        return len(self.edge_move)

    # -- lookups ---------------------------------------------------------------------------------------
    def find(self, keys: np.ndarray) -> np.ndarray:
        """Shape ids of (B, D) sorted occupied positions; -1 where the shape is not in the graph."""
        keys = np.atleast_2d(np.asarray(keys, dtype=np.int32))
        q = _void(keys)
        pos = np.searchsorted(self._sorted, q)
        pos_c = np.minimum(pos, self.n_shapes - 1)
        hit = (pos < self.n_shapes) & (self._sorted[pos_c] == q)
        return np.where(hit, self._order[pos_c], -1)

    def shape_of(self, occupied: np.ndarray) -> np.ndarray:
        """Shape ids of (B, N) occupancy rows; -1 for a shape not in the graph."""
        occupied = np.atleast_2d(np.asarray(occupied, dtype=bool))
        counts = occupied.sum(axis=1)
        out = np.full(len(occupied), -1, dtype=np.int64)
        good = counts == self.width
        if good.any():
            out[good] = self.find(occupied_keys(occupied[good], self.width))
        return out

    def step_many(self, shapes: np.ndarray, moves: np.ndarray) -> np.ndarray:
        """Target shape of each (shape, move); -1 where the move is not legal there."""
        shapes, moves = np.broadcast_arrays(np.asarray(shapes, dtype=np.int64), np.asarray(moves, dtype=np.int64))
        out = np.full(shapes.shape, -1, dtype=np.int64)
        if not self.n_edges:
            return out
        q = shapes * self.num_moves + moves
        pos = np.searchsorted(self._edge_key, q)
        pos_c = np.minimum(pos, self.n_edges - 1)
        hit = (pos < self.n_edges) & (self._edge_key[pos_c] == q) & (shapes >= 0)
        out[hit] = self.edge_target[pos_c[hit]]
        return out

    def step(self, shape: int, move: int) -> int:
        lo, hi = self.edge_ptr[shape], self.edge_ptr[shape + 1]
        j = lo + int(np.searchsorted(self.edge_move[lo:hi], move))
        return int(self.edge_target[j]) if j < hi and self.edge_move[j] == move else -1

    def legal_masks(self, shapes: np.ndarray) -> np.ndarray:
        """(B, M) legal moves of the given shapes (all False for -1)."""
        shapes = np.asarray(shapes, dtype=np.int64)
        out = np.zeros((len(shapes), self.num_moves), dtype=bool)
        known = np.flatnonzero(shapes >= 0)
        if not len(known):
            return out
        lo, hi = self.edge_ptr[shapes[known]], self.edge_ptr[shapes[known] + 1]
        counts = hi - lo
        first = np.cumsum(counts) - counts                 # where each row's edges start in the flat list
        rows = np.repeat(known, counts)
        edges = np.repeat(lo - first, counts) + np.arange(int(counts.sum()), dtype=np.int64)
        out[rows, self.edge_move[edges]] = True
        return out

    def legal(self, occupied: np.ndarray) -> np.ndarray:
        """(B, N) occupancy -> (B, M) legal moves. A shape not in the graph has no legal move."""
        return self.legal_masks(self.shape_of(occupied))

    def path(self, shape: int) -> list[int]:
        """The tree path from home to ``shape``."""
        out: list[int] = []
        while shape > 0:
            out.append(int(self.parent_move[shape]))
            shape = int(self.parent[shape])
        return out[::-1]

    def path_home(self, shape: int, inverse: np.ndarray) -> list[int]:
        """From ``shape`` back to home along the tree (the tree path reversed and inverted)."""
        return [int(inverse[m]) for m in reversed(self.path(shape))]

    # -- built from the moves --------------------------------------------------------------------------
    def compute_tracks(self, images: np.ndarray) -> np.ndarray:
        """``tracks[s]``: where each home sticker is after ``path(s)`` (``images[m, i]`` is where the content
        of position i goes under move m). Computed one breadth-first level at a time."""
        tracks = np.empty_like(self.keys)
        tracks[0] = self.keys[0]
        for d in range(1, int(self.dist.max()) + 1):
            ids = np.flatnonzero(self.dist == d)
            if not len(ids):
                continue
            tracks[ids] = images[self.parent_move[ids][:, None], tracks[self.parent[ids]]]
        self.tracks = tracks
        return tracks

    def check(self, images: np.ndarray, inverse: np.ndarray, batch: int = 200_000) -> dict:
        """Verify the graph against the move permutations; raise ValueError on the first violation.

        - every edge: the move's permutation takes the source's occupied positions to the target's;
        - every edge has its inverse edge, which leads back (the user's reversibility property);
        - every tree edge is an edge.
        """
        s, m_count = self.n_shapes, self.num_moves
        if images.shape[0] != m_count:
            raise ValueError(f"the graph has {m_count} moves, the tables {images.shape[0]}")
        src = np.repeat(np.arange(s), np.diff(self.edge_ptr))
        for a in range(0, self.n_edges, batch):
            u, mv, v = src[a:a + batch], self.edge_move[a:a + batch], self.edge_target[a:a + batch]
            moved = np.sort(images[mv[:, None], self.keys[u]], axis=1)
            bad = np.flatnonzero((moved != self.keys[v]).any(axis=1))
            if len(bad):
                k = int(bad[0])
                raise ValueError(f"edge {a + k}: move {int(mv[k])} from shape {int(u[k])} does not reach shape {int(v[k])}")
            back = self.step_many(v, inverse[mv])
            bad = np.flatnonzero(back != u)
            if len(bad):
                k = int(bad[0])
                raise ValueError(f"edge {a + k}: shape {int(u[k])} --{int(mv[k])}--> {int(v[k])}, but the inverse move "
                                 f"{int(inverse[mv[k]])} is {'blocked there' if back[k] < 0 else 'leading elsewhere'}")
        if s > 1:
            kids = np.arange(1, s)
            if not (self.step_many(self.parent[kids], self.parent_move[kids]) == kids).all():
                raise ValueError("a tree edge is not an edge of the graph")
        degree = np.diff(self.edge_ptr)
        return {"shapes": s, "edges": self.n_edges, "max_depth": int(self.dist.max()),
                "legal_moves_min": int(degree.min()), "legal_moves_mean": round(float(degree.mean()), 2),
                "legal_moves_max": int(degree.max())}

    def fingerprint(self) -> str:
        if self.source.get("hash"):
            return digest("shapes", str(self.source["hash"]))
        return digest("shapes", self.keys[0], self.parent, self.parent_move, self.edge_ptr, self.edge_move,
                      self.edge_target)


# -- the puzzle ----------------------------------------------------------------------------------------

class _BlockerCursor:
    def __init__(self, puzzle: "PartialPuzzle", state: np.ndarray) -> None:
        self.p = puzzle
        self.occ = np.asarray(state) != puzzle.empty

    def legal(self, m: int) -> bool:
        return not self.occ[self.p.rule.blockers[m]].any()

    def move(self, m: int) -> None:
        self.occ = self.occ[self.p.tables.idx[m]]


class _ShapeCursor:
    def __init__(self, puzzle: "PartialPuzzle", state: np.ndarray) -> None:
        self.p = puzzle
        self.shape = int(puzzle.rule.shape_of((np.asarray(state) != puzzle.empty)[None])[0])
        if self.shape < 0:
            raise ValueError("the state's shape is not one of the puzzle's reachable shapes")

    def legal(self, m: int) -> bool:
        return self.p.rule.step(self.shape, m) >= 0

    def move(self, m: int) -> None:
        nxt = self.p.rule.step(self.shape, m)
        if nxt < 0:
            raise ValueError(f"move {m} is not legal in shape {self.shape}")
        self.shape = nxt


@dataclass(frozen=True)
class PartialPuzzle:
    """A puzzle whose moves are permutations of positions that are legal only in some states.

    ``tables`` holds every move as a permutation of all N positions; wherever a move is never legal with
    a position occupied, its permutation there is irrelevant and only completes a bijection. ``empty`` is
    the colour of an unoccupied position. ``tokens`` are display names, which may repeat (``UF+`` is a
    turn to the next stop, at different angles in different shapes); ``move_names`` stay unique.
    ``axis`` groups the moves that turn the same part (-1: none); consecutive turns of one part may be
    merged by ``simplify``. ``cost`` is the cost of each move (default 1).
    """
    tables: GatherPuzzle
    empty: int
    rule: BlockerRule | ShapeGraph
    tokens: tuple[str, ...] | None = None
    cost: np.ndarray | None = None
    axis: np.ndarray | None = None
    source: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        m, n = self.tables.idx.shape
        if self.rule.num_moves != m:
            raise ValueError(f"the legality rule has {self.rule.num_moves} moves, the tables {m}")
        if isinstance(self.rule, BlockerRule) and self.rule.n_positions != n:
            raise ValueError("the blocker rule is for another number of positions")
        if self.tokens is not None and len(self.tokens) != m:
            raise ValueError("one token per move")
        if self.cost is not None:
            cost = np.asarray(self.cost, dtype=np.int64)
            if cost.shape != (m,) or (cost < 1).any():
                raise ValueError("cost must be one positive integer per move")
            object.__setattr__(self, "cost", cost)
        if self.axis is not None:
            axis = np.asarray(self.axis, dtype=np.int64)
            if axis.shape != (m,):
                raise ValueError("axis must have one entry per move")
            object.__setattr__(self, "axis", axis)
        if (self.tables.add != 0).any():
            raise ValueError("a partial puzzle's moves only move colours (add must be 0)")
        images = np.empty_like(self.tables.idx)
        rows = np.arange(m)[:, None]
        images[rows, self.tables.idx] = np.arange(n)[None, :]
        object.__setattr__(self, "_images", images)
        goal_occ = self.tables.goal != self.empty
        if isinstance(self.rule, ShapeGraph):
            if int(goal_occ.sum()) != self.rule.width or self.rule.find(np.flatnonzero(goal_occ)[None])[0] != 0:
                raise ValueError("the goal's shape is not shape 0 of the shape graph")

    # -- the GatherPuzzle side -------------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.tables.name

    @property
    def move_names(self) -> tuple[str, ...]:
        return self.tables.move_names

    @property
    def goal(self) -> np.ndarray:
        return self.tables.goal

    @property
    def num_moves(self) -> int:
        return self.tables.num_moves

    @property
    def dim(self) -> int:
        return self.tables.dim

    @property
    def inverse(self) -> np.ndarray:
        return self.tables.inverse

    @property
    def images(self) -> np.ndarray:
        """``images[m, i]``: where the content of position i goes under move m."""
        return self._images

    @property
    def home_positions(self) -> np.ndarray:
        """The positions occupied when solved, sorted (the home shape)."""
        return np.flatnonzero(self.goal != self.empty)

    def token(self, m: int) -> str:
        return self.tokens[m] if self.tokens is not None else self.move_names[m]

    def word_str(self, word: Sequence[int]) -> str:
        return " ".join(self.token(m) for m in word)

    def word_cost(self, word: Sequence[int]) -> int:
        return int(self.cost[list(word)].sum()) if self.cost is not None and len(word) else len(word)

    # -- legality --------------------------------------------------------------------------------------
    def occupied(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(states) != self.empty

    def legal(self, states: np.ndarray) -> np.ndarray:
        """(B, N) states -> (B, M) legal moves."""
        return self.rule.legal(self.occupied(np.atleast_2d(states)))

    def cursor(self, state: np.ndarray):
        """Follows legality move by move without recomputing the shape (``legal(m)``, ``move(m)``)."""
        return _BlockerCursor(self, state) if isinstance(self.rule, BlockerRule) else _ShapeCursor(self, state)

    def apply(self, states: np.ndarray, move: int) -> np.ndarray:
        """Unchecked: the caller knows the move is legal in every row."""
        return self.tables.apply(states, move)

    def apply_word(self, state: np.ndarray, word: Sequence[int]) -> np.ndarray:
        """Apply a word to one state, checking every move. Raises ``IllegalMove`` at the first blocked one."""
        state = np.asarray(state, dtype=np.uint8)
        cur = self.cursor(state)
        out = state[None, :]
        for k, m in enumerate(word):
            m = int(m)
            if not cur.legal(m):
                raise IllegalMove(k, m, self.token(m))
            cur.move(m)
            out = self.tables.apply(out, m)
        return out[0]

    def is_legal_word(self, state: np.ndarray, word: Sequence[int]) -> bool:
        try:
            self.apply_word(state, word)
        except IllegalMove:
            return False
        return True

    def legal_walk(self, rng: np.random.Generator, depth: int, start: np.ndarray | None = None) -> list[int]:
        """A random walk of ``depth`` steps from ``start`` (default: the goal). Each step proposes one of all
        M moves uniformly; a blocked proposal leaves the state where it is (DeepXube's convention). Since the
        inverse of every legal move is legal, the walk is symmetric and deep walks approach the uniform
        distribution over reachable states; choosing among the legal moves only would instead weight each
        state by its number of legal moves. Returns the moves made."""
        cur = self.cursor(self.goal if start is None else start)
        word: list[int] = []
        for m in rng.integers(0, self.num_moves, size=depth).tolist():
            if cur.legal(m):
                cur.move(m)
                word.append(m)
        return word

    # -- words -----------------------------------------------------------------------------------------
    def simplify(self, word: Sequence[int], start: np.ndarray | None = None) -> list[int]:
        """Shorten a legal word without ever making a step illegal.

        Only rewrites that keep every remaining step in a state it was made in before (or a state a single
        legal move reaches directly) are used: a move followed by its inverse is cancelled, and a run of
        consecutive turns of one part (same ``axis``) is dropped if it returns to where it started, or
        replaced by one legal turn of that part that ends in the same state. Commuting moves past each other
        is never done: on a bandaged puzzle the reordered move can be blocked. The result is replayed; if it
        did not reach the same state legally, the word is returned unchanged.
        """
        start = self.goal if start is None else np.asarray(start, dtype=np.uint8)
        original = [int(m) for m in word]
        target = self.apply_word(start, original)
        w = list(original)
        changed = True
        while changed:
            changed = False
            out: list[int] = []
            for m in w:
                if out and int(self.inverse[out[-1]]) == m:
                    out.pop()
                    changed = True
                else:
                    out.append(m)
            w = out
            if self.axis is not None and len(w) > 1:
                merged = self._merge_runs(start, w)
                if merged is not None:
                    w, changed = merged, True
        try:
            if np.array_equal(self.apply_word(start, w), target):
                return w
        except IllegalMove:
            pass
        return original

    def _merge_runs(self, start: np.ndarray, w: list[int]) -> list[int] | None:
        states = [np.asarray(start, dtype=np.uint8)]
        for m in w:
            states.append(self.tables.apply(states[-1][None, :], m)[0])
        out: list[int] = []
        i, changed = 0, False
        while i < len(w):
            j = i + 1
            ax = int(self.axis[w[i]])
            while ax >= 0 and j < len(w) and int(self.axis[w[j]]) == ax:
                j += 1
            if j - i >= 2:
                a, b = states[i], states[j]
                if np.array_equal(a, b):
                    i, changed = j, True
                    continue
                legal = self.legal(a[None])[0]
                for k in np.flatnonzero((self.axis == ax) & legal):
                    if np.array_equal(self.tables.apply(a[None, :], int(k))[0], b):
                        out.append(int(k))
                        i, changed = j, True
                        break
                else:
                    out.extend(w[i:j])
                    i = j
                continue
            out.append(w[i])
            i += 1
        return out if changed else None

    # -- identity --------------------------------------------------------------------------------------
    def fingerprint(self) -> str:
        parts: list = ["partial", puzzle_fingerprint(self.tables), int(self.empty), self.rule.fingerprint()]
        if self.tokens is not None:
            parts.append(("tokens", list(self.tokens)))
        if self.cost is not None and not (self.cost == 1).all():
            parts.append(("cost", self.cost))
        if self.axis is not None:
            parts.append(("axis", self.axis))
        return digest(*parts)
