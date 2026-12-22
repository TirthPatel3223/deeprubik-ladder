"""Generic engine exports (``puzzle-engine/1``): any Cube_Modeling app, played through an adapter, as a puzzle here.

The exporter (``Cube_Modeling/tools/export/engine``: ``adapter.ts``, ``harness.ts``, one adapter per app in
``adapters/``) only plays the app's own engine. A position is a sticker frame (centre, normal, optional tangent); a
shape is which positions are occupied; a move is a token's map from positions before to positions after, merged
across the shapes where it agrees (a jumbling token that turns by different angles in different shapes is several
moves). An export is a folder:

    header.json         format, name, title, source (repo, commit, app), colours, ``empty``, tokens, counts, moves
                        (name, token, inverse), positions (frames), home (positions and colours of every sticker),
                        complete / reason, shapes per depth, findings, check walks (move ids and final colours,
                        played on the unmodified engine), the arrays below with their sha256, and a hash
    images.i32          (M, N)  where the content of each position goes under each move
    parent.i32          (S,)    breadth-first tree: shape 0 is home, every parent before its child
    parent_move.i32     (S,)    the move from the parent (-1 for home)
    edge_ptr.f64        (S+1,)  compressed rows: the legal moves of each shape ...
    edge_move.i32       (E,)    ... their moves ...
    edge_target.i32     (E,)    ... and the shapes they lead to
    edge_kind.u8        (E,)    0: the engine made it with a token; 1: only the reverse of a move into this shape

``load_engine`` verifies everything it can (array hashes; each image row a bijection; inverses; every shape rebuilt
from its tree path; every edge and its reverse against the permutations; the engine's check walks replayed with
their legality) and returns a ``GatherPuzzle`` when the puzzle has one shape and every move is always legal, a
``PartialPuzzle`` (deeprubik/sim/partial.py) with its ``ShapeGraph`` otherwise.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from deeprubik.sim.gather import GatherPuzzle
from deeprubik.sim.partial import PartialPuzzle, ShapeGraph

FORMAT = "puzzle-engine/1"
_DTYPES = {"i32": np.int32, "f64": np.float64, "u8": np.uint8}


class EngineExportError(ValueError):
    """An export is malformed, incomplete or fails verification."""


@dataclass
class LoadedEngine:
    puzzle: GatherPuzzle | PartialPuzzle
    header: dict
    report: dict = field(default_factory=dict)


def _array(directory: Path, spec: dict, verify: bool = True) -> np.ndarray:
    raw = (directory / spec["file"]).read_bytes()
    if verify and hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise EngineExportError(f"{directory / spec['file']}: sha256 does not match the header")
    return np.frombuffer(raw, dtype=_DTYPES[spec["dtype"]]).reshape(spec["shape"]).copy()


def read_header(directory: str | Path) -> dict:
    path = Path(directory) / "header.json"
    if not path.is_file():
        raise FileNotFoundError(f"no engine export at {directory} (header.json is missing)")
    header = json.loads(path.read_text(encoding="utf-8"))
    if header.get("format") != FORMAT:
        raise EngineExportError(f"{path}: format {header.get('format')!r}, expected {FORMAT!r}")
    return header


def load_engine(directory: str | Path, allow_incomplete: bool = False) -> LoadedEngine:
    directory = Path(directory)
    header = read_header(directory)
    if not header.get("complete") and not allow_incomplete:
        raise EngineExportError(f"{directory}: the export is incomplete ({header.get('reason')})")
    a = {k: _array(directory, spec) for k, spec in header["arrays"].items()}
    images = a["images"].astype(np.int64)
    m_count, n = images.shape
    counts = header["counts"]
    if (m_count, n) != (counts["moves"], counts["positions"]):
        raise EngineExportError(f"{directory}: images are {images.shape}, counts say {(counts['moves'], counts['positions'])}")
    # every move a bijection, inverses inverse
    if not (np.sort(images, axis=1) == np.arange(n)[None, :]).all():
        bad = int(np.flatnonzero(~(np.sort(images, axis=1) == np.arange(n)[None, :]).all(axis=1))[0])
        raise EngineExportError(f"move {header['moves'][bad]['name']}: its image row is not a permutation")
    inverse = np.asarray([mv["inverse"] for mv in header["moves"]], dtype=np.int64)
    if not (inverse[inverse] == np.arange(m_count)).all():
        raise EngineExportError("the inverse of a move's inverse is not the move")
    rows = np.arange(m_count)[:, None]
    if not (images[inverse[rows], images] == np.arange(n)[None, :]).all():
        raise EngineExportError("a move and its inverse are not inverse permutations")

    # shapes rebuilt from the tree
    parent = a["parent"].astype(np.int64)
    parent_move = a["parent_move"].astype(np.int64)
    s_count = len(parent)
    home_pos = np.asarray(header["home"]["positions"], dtype=np.int64)
    home_col = np.asarray(header["home"]["colours"], dtype=np.int64)
    w = len(home_pos)
    keys = np.empty((s_count, w), dtype=np.int32)
    keys[0] = np.sort(home_pos)
    for s in range(1, s_count):
        p = parent[s]
        if not 0 <= p < s:
            raise EngineExportError("shapes are not in breadth-first order")
        keys[s] = np.sort(images[parent_move[s]][keys[p]])
    edge_ptr = a["edge_ptr"].astype(np.int64)
    edge_move = a["edge_move"].astype(np.int64)
    edge_target = a["edge_target"].astype(np.int64)
    src = np.repeat(np.arange(s_count), np.diff(edge_ptr))
    group_model = bool(header.get("group_model")) and s_count == 1
    if group_model:
        # a shape-shifting puzzle whose turns are never blocked: a permutation group on its positions (empty ones
        # included), every move legal everywhere; the exporter checked it on every shape it expanded
        if sorted(set(edge_move.tolist())) != list(range(m_count)):
            raise EngineExportError("a group-model export must list every move as legal")
        src = src[:0]
    for lo in range(0, len(src), 20_000):
        sl = slice(lo, lo + 20_000)
        got = np.sort(images[edge_move[sl, None], keys[src[sl]]], axis=1)
        if not (got == keys[edge_target[sl]]).all():
            raise EngineExportError("an edge does not lead to the shape its move makes")
    if len({k.tobytes() for k in keys}) != s_count:
        raise EngineExportError("two shapes have the same occupied positions")
    # every edge's reverse is an edge
    edges = set(zip(src.tolist(), edge_move.tolist(), edge_target.tolist()))
    missing = [(s, m, t) for s, m, t in edges if (t, int(inverse[m]), s) not in edges]
    if missing:
        raise EngineExportError(f"{len(missing)} edges have no reverse edge, e.g. {missing[0]}")

    empty = int(header["empty"])
    goal = np.full(n, empty, dtype=np.uint8)
    goal[home_pos] = home_col.astype(np.uint8)
    names = tuple(mv["name"] for mv in header["moves"])
    idx = np.empty_like(images)
    idx[rows, images] = np.arange(n)[None, :]                      # gather form: next[images[p]] = state[p]
    tables = GatherPuzzle(name=header["name"], move_names=names, idx=idx.astype(np.intp),
                          add=np.zeros((m_count, n), dtype=np.int16), modulus=np.full(n, 256, dtype=np.int16),
                          goal=goal, inverse=inverse.astype(np.intp))
    always = group_model or (s_count == 1 and len(edge_move) == m_count and w == n)
    source = {"format": FORMAT, "hash": header.get("hash"), "title": header.get("title"), **header.get("source", {})}
    if always:
        puzzle: GatherPuzzle | PartialPuzzle = tables
    else:
        graph = ShapeGraph(keys=keys, parent=parent, parent_move=parent_move, edge_ptr=edge_ptr, edge_move=edge_move,
                           edge_target=edge_target, num_moves=m_count, source=source)
        puzzle = PartialPuzzle(tables=tables, empty=empty, rule=graph,
                               tokens=tuple(mv["token"] for mv in header["moves"]), source=source)

    # the engine's check walks, replayed with their legality
    steps = 0
    edge_of = {(s, m): t for s, m, t in edges}
    for k, walk in enumerate(header.get("checks", [])):
        state = goal.copy()
        shape = 0
        left = False
        for step, m in enumerate(walk["moves"]):
            t = 0 if group_model else edge_of.get((shape, int(m)))
            if t is None and not header.get("complete"):
                left = True                                    # the walk passed a shape the export stopped short of
                break
            if t is None:
                raise EngineExportError(f"check walk {k}, step {step + 1}: move {names[m]} is not legal in its shape")
            state = state[idx[m]]
            shape = t
            steps += 1
        if not left and not np.array_equal(state, np.asarray(walk["colours"], dtype=np.uint8)):
            raise EngineExportError(f"check walk {k}: the tables do not reproduce the engine's colours")
    report = {"shapes": s_count, "moves": m_count, "positions": n, "stickers": w, "edges": len(edge_move),
              "check_walks": len(header.get("checks", [])), "check_steps": steps, "always_legal": always,
              "group_model": group_model, "group_evidence_shapes": header.get("group_evidence_shapes", 0),
              "findings": header.get("findings", {})}
    return LoadedEngine(puzzle=puzzle, header=header, report=report)
