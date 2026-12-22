"""Puzzles read from files, so a new puzzle needs no code.

Gather tables (``.npz``, or ``.json`` with the same keys as lists): the arrays of a ``GatherPuzzle``.

    idx         (M, D) int   required   a move m gives next[i] = (state[idx[m, i]] + add[m, i]) mod modulus[i]
    goal        (D,)   int   required   the solved state, values 0..255
    add         (M, D) int   optional   default 0 everywhere (coordinates that are only moved, like colours)
    modulus     (D,)   int   optional   default 256; required wherever ``add`` is not 0
    move_names  (M,)   str   optional   default m0, m1, ...
    inverse     (M,)   int   optional   the move that undoes each move; checked if given, computed if not
    name               str   optional   default: the file name

Each row of ``idx`` must be a permutation. A move whose inverse is not among the moves gets its inverse
appended, named with a prime (``X`` -> ``X'``), so the move set is closed under inverses as the solver
requires.

A bandaged or jumbling puzzle (moves legal only in some states, ``deeprubik/sim/partial.py``) adds:

    empty       int          required   the colour of an unoccupied position
    blockers    per move     required   positions that must be empty for the move to be legal: a list of
                                        lists in .json; ``blocker_ptr`` (M+1,) and ``blocker_pos`` in .npz
    inverse     (M,)   int   required   it cannot be computed: a move's blockers do not give its inverse's
    tokens      (M,)   str   optional   how each move is written (may repeat; ``move_names`` stay unique)
    cost        (M,)   int   optional   cost of each move, default 1
    axis        (M,)   int   optional   moves that turn the same part share an axis id (-1: none)

Such a file loads as a ``PartialPuzzle``. Two of its moves may have the same table if their blockers
differ (sliding a tile from one cell to the next, or back, swaps the same two cells).

A 3D model (``puzzle-geometry/1`` JSON) is compiled by ``deeprubik/io/geometry.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from deeprubik.sim.gather import GatherPuzzle


class PuzzleFileError(ValueError):
    """The file does not describe a valid puzzle."""


def _undo(idx: np.ndarray, add: np.ndarray, modulus: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Gather table and addend of the move that undoes move m."""
    inv_idx = np.argsort(idx[m])
    inv_add = (-add[m][inv_idx]) % modulus
    return inv_idx, inv_add


def _undoes(idx: np.ndarray, add: np.ndarray, modulus: np.ndarray, a: int, b: int) -> bool:
    """Does move b, applied after move a, give back every state?"""
    after = idx[a][idx[b]]
    return bool(np.array_equal(after, np.arange(idx.shape[1]))
                and np.all((add[a][idx[b]] + add[b]) % modulus == 0))


def _prime(name: str, taken: set[str]) -> str:
    candidates = [name[:-1]] if name.endswith("'") else []
    candidates += [name + "'", name + "_inv"]
    for c in candidates:
        if c and c not in taken:
            return c
    k = 2
    while f"{name}_inv{k}" in taken:
        k += 1
    return f"{name}_inv{k}"


def complete_inverses(idx: np.ndarray, add: np.ndarray, modulus: np.ndarray,
                      names: list[str]) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, list[str]]:
    """The inverse of every move, appending the missing ones. Returns idx, add, names, inverse and the names
    of the appended moves."""
    idx, add, names = idx.copy(), add.copy(), list(names)
    keys = {(idx[m].tobytes(), add[m].tobytes()): m for m in range(len(names))}
    added: list[str] = []
    m = 0
    while m < len(names):
        inv_idx, inv_add = _undo(idx, add, modulus, m)
        key = (inv_idx.tobytes(), inv_add.tobytes())
        if key not in keys:
            name = _prime(names[m], set(names))
            idx = np.vstack([idx, inv_idx[None]])
            add = np.vstack([add, inv_add[None]])
            names.append(name)
            added.append(name)
            keys[key] = len(names) - 1
        m += 1
    inverse = np.array([keys[tuple(a.tobytes() for a in _undo(idx, add, modulus, m))] for m in range(len(names))],
                       dtype=np.intp)
    return idx, add, names, inverse, added


def puzzle_from_arrays(data: dict, default_name: str = "puzzle") -> tuple[GatherPuzzle, list[str]]:
    """Validate the arrays of a gather-table file and make the puzzle. Returns it and the names of any
    inverse moves that had to be appended."""
    if "idx" not in data or "goal" not in data:
        raise PuzzleFileError("a puzzle file needs at least 'idx' (one gather table per move) and 'goal'")
    idx = np.asarray(data["idx"], dtype=np.int64)
    goal = np.asarray(data["goal"], dtype=np.int64)
    if idx.ndim != 2 or goal.ndim != 1 or idx.shape[1] != goal.shape[0]:
        raise PuzzleFileError(f"'idx' must be (moves, D) and 'goal' (D,); got {idx.shape} and {goal.shape}")
    n_moves, d = idx.shape
    if n_moves == 0:
        raise PuzzleFileError("the puzzle has no moves")
    for m in range(n_moves):
        if not np.array_equal(np.sort(idx[m]), np.arange(d)):
            raise PuzzleFileError(f"move {m}: 'idx' row is not a permutation of 0..{d - 1} (a move must send every "
                                  "position somewhere; a move that can be blocked is described by 'blockers')")
    if goal.min() < 0 or goal.max() > 255:
        raise PuzzleFileError("'goal' values must be 0..255")
    add = np.zeros_like(idx) if data.get("add") is None else np.asarray(data["add"], dtype=np.int64)
    if add.shape != idx.shape:
        raise PuzzleFileError(f"'add' must have the shape of 'idx' {idx.shape}; got {add.shape}")
    if data.get("modulus") is None:
        if np.any(add != 0):
            raise PuzzleFileError("'modulus' is required when 'add' is not zero")
        modulus = np.full(d, 256, dtype=np.int64)
    else:
        modulus = np.asarray(data["modulus"], dtype=np.int64)
    if modulus.shape != (d,) or modulus.min() < 1 or modulus.max() > 256:
        raise PuzzleFileError("'modulus' must be (D,) with values 1..256")
    if np.any(goal >= modulus):
        raise PuzzleFileError("each 'goal' value must be smaller than its coordinate's modulus")
    names = [f"m{m}" for m in range(n_moves)] if data.get("move_names") is None else [str(x) for x in data["move_names"]]
    if len(names) != n_moves or len(set(names)) != n_moves:
        raise PuzzleFileError("'move_names' must give one distinct name per move")
    partial = any(data.get(k) is not None for k in ("blockers", "blocker_ptr", "empty"))
    blockers = _read_blockers(data, n_moves, d) if partial else None
    keys = {(idx[m].tobytes(), (add[m] % modulus).tobytes(), blockers[m].tobytes() if partial else b"")
            for m in range(n_moves)}
    if len(keys) != n_moves:
        raise PuzzleFileError("two moves have the same effect; give each move once")
    add = add % modulus
    if partial:
        return _partial_from_arrays(data, default_name, idx, add, modulus, goal, names, blockers), []

    if data.get("inverse") is not None:
        inverse = np.asarray(data["inverse"], dtype=np.intp)
        if inverse.shape != (n_moves,) or inverse.min() < 0 or inverse.max() >= n_moves:
            raise PuzzleFileError("'inverse' must give one move index per move")
        for m in range(n_moves):
            if not _undoes(idx, add, modulus, m, int(inverse[m])):
                raise PuzzleFileError(f"'inverse' says {names[inverse[m]]} undoes {names[m]}, but it does not")
        added: list[str] = []
    else:
        idx, add, names, inverse, added = complete_inverses(idx, add, modulus, names)
    puzzle = GatherPuzzle(
        name=str(data.get("name") or default_name), move_names=tuple(names), idx=idx.astype(np.intp),
        add=add.astype(np.int16), modulus=modulus.astype(np.int16), goal=goal.astype(np.uint8), inverse=inverse)
    return puzzle, added


def _read_blockers(data: dict, n_moves: int, d: int) -> list[np.ndarray]:
    if data.get("blocker_ptr") is not None:
        ptr = np.asarray(data["blocker_ptr"], dtype=np.int64)
        pos = np.asarray(data.get("blocker_pos", []), dtype=np.int64)
        if ptr.shape != (n_moves + 1,) or ptr[0] != 0 or ptr[-1] != len(pos) or (np.diff(ptr) < 0).any():
            raise PuzzleFileError("'blocker_ptr' must be (moves + 1,) offsets into 'blocker_pos'")
        rows = [pos[ptr[m]:ptr[m + 1]] for m in range(n_moves)]
    elif data.get("blockers") is not None:
        rows = [np.asarray(r, dtype=np.int64).ravel() for r in data["blockers"]]
        if len(rows) != n_moves:
            raise PuzzleFileError("'blockers' must give one list of positions per move")
    else:
        raise PuzzleFileError("a puzzle with 'empty' needs 'blockers' (the positions that block each move)")
    out = []
    for m, r in enumerate(rows):
        if len(r) and (r.min() < 0 or r.max() >= d):
            raise PuzzleFileError(f"move {m}: a blocker position is out of range")
        out.append(np.unique(r))
    return out


def _partial_from_arrays(data: dict, default_name: str, idx: np.ndarray, add: np.ndarray, modulus: np.ndarray,
                         goal: np.ndarray, names: list[str], blockers: list[np.ndarray]):
    from deeprubik.sim.partial import BlockerRule, PartialPuzzle

    n_moves, d = idx.shape
    if data.get("empty") is None:
        raise PuzzleFileError("a puzzle with 'blockers' needs 'empty' (the colour of an unoccupied position)")
    empty = int(np.asarray(data["empty"]))
    if not 0 <= empty <= 255:
        raise PuzzleFileError("'empty' must be 0..255")
    if np.any(add != 0):
        raise PuzzleFileError("a puzzle with blocked moves may only move colours ('add' must be 0)")
    if data.get("inverse") is None:
        raise PuzzleFileError("a puzzle with blocked moves must give 'inverse': a move's blockers do not say "
                              "which positions block its inverse")
    inverse = np.asarray(data["inverse"], dtype=np.intp)
    if inverse.shape != (n_moves,) or inverse.min() < 0 or inverse.max() >= n_moves:
        raise PuzzleFileError("'inverse' must give one move index per move")
    for m in range(n_moves):
        if not _undoes(idx, add, modulus, m, int(inverse[m])):
            raise PuzzleFileError(f"'inverse' says {names[inverse[m]]} undoes {names[m]}, but it does not")
    if not np.all(inverse[inverse] == np.arange(n_moves)):
        raise PuzzleFileError("'inverse' must pair the moves up (the inverse of the inverse is the move)")
    tables = GatherPuzzle(
        name=str(data.get("name") or default_name), move_names=tuple(names), idx=idx.astype(np.intp),
        add=add.astype(np.int16), modulus=modulus.astype(np.int16), goal=goal.astype(np.uint8), inverse=inverse)
    extra = {}
    for key in ("tokens", "cost", "axis"):
        if data.get(key) is not None:
            extra[key] = tuple(str(t) for t in data[key]) if key == "tokens" else np.asarray(data[key], dtype=np.int64)
    try:
        return PartialPuzzle(tables=tables, empty=empty, rule=BlockerRule(tuple(blockers), d), **extra)
    except ValueError as err:
        raise PuzzleFileError(str(err)) from None


def load_tables(path: str | Path) -> tuple[GatherPuzzle, list[str]]:
    """A puzzle from a ``.npz`` or ``.json`` gather-table file (see the module docstring)."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        for key in ("name",):
            if key in data:
                data[key] = str(data[key])
    elif path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
    else:
        raise PuzzleFileError(f"{path}: expected a .npz or .json gather-table file")
    return puzzle_from_arrays(data, default_name=path.stem)


def save_tables(puzzle: GatherPuzzle, path: str | Path) -> None:
    """Write a puzzle as a gather-table file that ``load_tables`` reads back unchanged."""
    from deeprubik.sim.partial import BlockerRule, PartialPuzzle

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra: dict = {}
    if isinstance(puzzle, PartialPuzzle):
        if not isinstance(puzzle.rule, BlockerRule):
            raise PuzzleFileError("a puzzle whose legality is a shape graph is stored by deeprubik/io/partial.py")
        blockers = puzzle.rule.blockers
        extra = dict(empty=int(puzzle.empty), blocker_ptr=np.concatenate([[0], np.cumsum([len(b) for b in blockers])]),
                     blocker_pos=np.concatenate(blockers) if blockers else np.empty(0, dtype=np.int64))
        if path.suffix.lower() == ".json":
            extra = dict(empty=int(puzzle.empty), blockers=[b.tolist() for b in blockers])
        if puzzle.tokens is not None:
            extra["tokens"] = list(puzzle.tokens)
        for key in ("cost", "axis"):
            if getattr(puzzle, key) is not None:
                extra[key] = np.asarray(getattr(puzzle, key), dtype=np.int64).tolist()
        puzzle = puzzle.tables
    arrays = dict(name=puzzle.name, move_names=list(puzzle.move_names), idx=puzzle.idx, add=puzzle.add,
                  modulus=puzzle.modulus, goal=puzzle.goal, inverse=puzzle.inverse, **extra)
    if path.suffix.lower() == ".npz":
        np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})
    elif path.suffix.lower() == ".json":
        def plain(v):
            if isinstance(v, (str, int)) or (isinstance(v, list) and (not v or isinstance(v[0], (list, str, int)))):
                return v
            return np.asarray(v).tolist()
        path.write_text(json.dumps({k: plain(v) for k, v in arrays.items()}))
    else:
        raise PuzzleFileError(f"{path}: use a .npz or .json file name")


def load_geometry_puzzle(path: str | Path):
    """A puzzle compiled from its 3D model (``puzzle-geometry/1``), with every check of ``deeprubik/io/geometry.py``.
    A model that says its moves can be blocked (``"blocking": "allowed"``) gives a ``PartialPuzzle``."""
    from deeprubik.io.geometry import compile_bandaged_geometry, compile_geometry, load_geometry

    geom = load_geometry(path)
    if geom.blocking:
        return compile_bandaged_geometry(geom)[0]
    return compile_geometry(geom).puzzle
