"""Shape-graph exports of jumbling and bandaged 3D models (``puzzle-partial/1``), read as ``PartialPuzzle``.

The model's own engine enumerates every shape reachable from solved and every legal move of each (for the
Curvy Copter: ``Cube_Modeling/tools/export/partial/shapes.gen.ts``). Nothing in this module knows about a
particular puzzle. An export is a folder:

    header.json         format, source (repo, commit, variant, engine tolerances), colours, ``empty``, moves
                        (name, token, axis, angle, exact rotation, inverse), positions (placement, sticker, kind,
                        frame), home positions and goal colours, counts, shapes per depth, findings, check walks
                        played on the unmodified engine, and the arrays below with their sha256
    images.i32          (M, N)  where the content of each position goes under each move
    parent.i32          (S,)    breadth-first tree: shape 0 is home, every parent before its child
    parent_move.i16     (S,)    the move from the parent (-1 for home)
    edge_ptr.i64        (S+1,)  compressed rows: the legal moves of each shape ...
    edge_move.i16       (E,)    ... their moves ...
    edge_target.i32     (E,)    ... and the shapes they lead to
    edge_kind.u8        (E,)    0: a token reaches it; 1: only the exact reverse of a move into this shape does

Shape keys are not stored: each shape's occupied positions are rebuilt from the tree,
``keys[s] = sort(images[parent_move[s]][keys[parent[s]]])``. ``load_export`` verifies everything it can
(each image row a bijection, every edge and its inverse edge against the permutations, shape 0 = the goal's
shape, the engine's check walks step by step) and returns a ``PartialPuzzle`` whose rule is the
``ShapeGraph``. ``load_partial`` caches the verified result as a ``.npz`` (``data/partial/<name>/``).
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from deeprubik.sim.gather import GatherPuzzle
from deeprubik.sim.partial import PartialPuzzle, ShapeGraph

FORMAT = "puzzle-partial/1"
CACHE_VERSION = 1
_ARRAYS = ("images", "parent", "parent_move", "edge_ptr", "edge_move", "edge_target", "edge_kind")


class ExportMissing(FileNotFoundError):
    """The export a puzzle is built from is not there (and no verified copy is cached). The message names the
    command that makes it."""


class PartialExportError(ValueError):
    """An export is malformed, incomplete, or fails verification."""


@dataclass
class LoadedPartial:
    """A verified export: the puzzle, the header's facts and what the verification measured."""
    puzzle: PartialPuzzle
    header: dict
    report: dict = field(default_factory=dict)
    edge_kind: np.ndarray | None = None

    @property
    def graph(self) -> ShapeGraph:
        return self.puzzle.rule


def read_header(directory: str | Path) -> dict:
    path = Path(directory) / "header.json"
    if not path.is_file():
        raise ExportMissing(f"no export at {Path(directory)} (header.json is missing)")
    header = json.loads(path.read_text(encoding="utf-8"))
    if header.get("format") != FORMAT:
        raise PartialExportError(f"{path}: format {header.get('format')!r}, expected {FORMAT!r}")
    return header


def export_hash(header: dict) -> str:
    """The export's content hash, recomputed from the header (it covers every array through its sha256)."""
    arrays = header["arrays"]
    payload = [FORMAT, header["name"], header["source"]["variant"], header["source"]["commit"],
               header["counts"]["positions"], header["counts"]["moves"], header["counts"]["shapes"],
               header["counts"]["edges"], header["counts"]["stickers"], [m["name"] for m in header["moves"]],
               [int(m["inverse"]) for m in header["moves"]], [int(c) for c in header["home"]["goal"]],
               [arrays[k]["sha256"] for k in sorted(arrays)]]
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _read_array(directory: Path, spec: dict) -> np.ndarray:
    path = directory / spec["file"]
    if not path.is_file():
        raise PartialExportError(f"{path} is missing")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != spec["sha256"]:
        raise PartialExportError(f"{path}: sha256 {digest[:12]}... does not match the header ({spec['sha256'][:12]}...)")
    arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"]))
    shape = tuple(int(x) for x in spec["shape"])
    if arr.size != int(np.prod(shape)):
        raise PartialExportError(f"{path}: {arr.size} values, the header says shape {shape}")
    return arr.reshape(shape)


def rebuild_keys(images: np.ndarray, home: np.ndarray, parent: np.ndarray, parent_move: np.ndarray,
                 dist: np.ndarray) -> np.ndarray:
    """Every shape's sorted occupied positions, from the breadth-first tree, one depth at a time."""
    s = len(parent)
    keys = np.empty((s, len(home)), dtype=np.int32)
    keys[0] = np.sort(home)
    for d in range(1, int(dist.max()) + 1 if s > 1 else 1):
        ids = np.flatnonzero(dist == d)
        if not len(ids):
            continue
        keys[ids] = np.sort(images[parent_move[ids][:, None], keys[parent[ids]]], axis=1)
    return keys


def _depths(header: dict, parent: np.ndarray) -> np.ndarray:
    """Depth of every shape: shapes are in breadth-first order, so each depth is a contiguous range."""
    counts = [int(row["shapes"]) for row in header["depths"]]
    if sum(counts) != len(parent):
        raise PartialExportError(f"the shapes per depth add up to {sum(counts)}, not {len(parent)}")
    dist = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    if len(parent) > 1 and not (dist[parent[1:]] + 1 == dist[1:]).all():
        raise PartialExportError("a shape's parent is not one depth above it")
    return dist


def canonical_placement(rot: np.ndarray, symmetry: list[np.ndarray], den: int) -> tuple[np.ndarray, int]:
    """A placement's canonical transform as the exporter defines it: the lexicographically least rot·S over
    the kind's symmetries S (all numerators over ``den``), and the index r with rot = canonical·S_r."""
    best, best_q = None, 0
    for q, s in enumerate(symmetry):
        c = rot @ s
        if (c % den).any():
            raise PartialExportError("a symmetry product is not exact")
        c = c // den
        if best is None or tuple(c.ravel()) < tuple(best.ravel()):
            best, best_q = c, q
    rep = next(r for r, s in enumerate(symmetry) if np.array_equal(symmetry[best_q] @ s // den, symmetry[0]))
    return best, rep


def check_walks(puzzle: PartialPuzzle, header: dict) -> dict:
    """Replay the engine's check walks on the tables: every step legal in the shape graph, the positions of
    every sticker after every step as the engine had them, and the final per-piece transforms (canonicalised
    here, independently of the exporter) giving the same positions."""
    empty = puzzle.empty
    colours = np.asarray(header["home"]["colours"], dtype=np.uint8)
    den = int(header["denominator"])
    kinds = {k["name"]: k for k in header["kinds"]}
    sym = {name: [np.asarray(s, dtype=np.int64) for s in k["symmetry"]] for name, k in kinds.items()}
    placement_of = {(pl["kind"], np.asarray(pl["rotation"], dtype=np.int64).tobytes()): p
                    for p, pl in enumerate(header["placements"])}
    offsets = np.asarray([pl["offset"] for pl in header["placements"]], dtype=np.int64)
    steps = 0
    for w, walk in enumerate(header["checks"]):
        state = puzzle.goal.copy()
        cur = puzzle.cursor(state)
        for k, m in enumerate(walk["moves"]):
            if not cur.legal(int(m)):
                raise PartialExportError(f"check walk {w}: step {k + 1} ({walk['tokens'][k]}) is not legal in the shape graph")
            cur.move(int(m))
            state = puzzle.apply(state[None], int(m))[0]
            want = np.full(puzzle.dim, empty, dtype=np.uint8)
            want[np.asarray(walk["positions"][k])] = colours
            if not np.array_equal(state, want):
                raise PartialExportError(f"check walk {w}: after step {k + 1} the tables and the engine disagree")
            steps += 1
        pos: list[int] = []
        for i, piece in enumerate(header["pieces"]):
            best, rep = canonical_placement(np.asarray(walk["final_transforms"][i], dtype=np.int64), sym[piece["kind"]], den)
            p = placement_of.get((piece["kind"], best.astype(np.int64).tobytes()))
            if p is None:
                raise PartialExportError(f"check walk {w}: piece {i} ends at a placement the export does not list")
            perm = kinds[piece["kind"]]["sticker_permutation"][rep]
            pos.extend(int(offsets[p]) + int(perm[j]) for j in range(len(perm)))
        final = walk["positions"][-1] if walk["positions"] else header["home"]["positions"]
        if pos != [int(x) for x in final]:
            raise PartialExportError(f"check walk {w}: the final transforms do not give the final positions")
    return {"check_walks": len(header["checks"]), "check_steps": steps}


def load_export(directory: str | Path, log: Callable[[str], None] | None = None) -> LoadedPartial:
    """Read and verify an export folder."""
    directory = Path(directory)
    t0 = time.perf_counter()
    say = log or (lambda _msg: None)
    header = read_header(directory)
    if not header.get("complete"):
        raise PartialExportError(f"{directory}: the export is incomplete ({header.get('reason')}); see growth.json")
    if export_hash(header) != header.get("hash"):
        raise PartialExportError(f"{directory}: the header's hash does not match its content")
    a = {name: _read_array(directory, header["arrays"][name]) for name in _ARRAYS}
    images = np.ascontiguousarray(a["images"], dtype=np.int64)
    m_count, n = images.shape
    counts = header["counts"]
    if (m_count, n) != (counts["moves"], counts["positions"]) or len(header["moves"]) != m_count:
        raise PartialExportError("the image table does not match the header's counts")
    if not (np.sort(images, axis=1) == np.arange(n)).all():
        bad = int(np.flatnonzero((np.sort(images, axis=1) != np.arange(n)).any(axis=1))[0])
        raise PartialExportError(f"move {header['moves'][bad]['name']}: its image row is not a permutation")
    idx = np.empty_like(images)
    idx[np.arange(m_count)[:, None], images] = np.arange(n)[None, :]
    inverse = np.asarray([m["inverse"] for m in header["moves"]], dtype=np.intp)
    if not (inverse[inverse] == np.arange(m_count)).all():
        raise PartialExportError("the moves' inverses are not paired up")
    if not (images[inverse[np.arange(m_count)][:, None], images] == np.arange(n)).all():
        raise PartialExportError("a move's listed inverse does not undo it")
    empty = int(header["empty"])
    goal = np.full(n, empty, dtype=np.uint8)
    home_pos = np.asarray(header["home"]["positions"], dtype=np.int64)
    goal[home_pos] = np.asarray(header["home"]["colours"], dtype=np.uint8)
    if not np.array_equal(goal[:len(header["home"]["goal"])], np.asarray(header["home"]["goal"], dtype=np.uint8)):
        raise PartialExportError("the home positions and the goal colours disagree")
    parent = a["parent"].astype(np.int64)
    parent_move = a["parent_move"].astype(np.int64)
    dist = _depths(header, parent)
    say(f"  read {directory.name}: {m_count} moves, {n} positions, {len(parent):,} shapes, "
        f"{len(a['edge_move']):,} edges ({time.perf_counter() - t0:.1f} s)")
    keys = rebuild_keys(images, home_pos, parent, parent_move, dist)
    say(f"  rebuilt the shape keys ({time.perf_counter() - t0:.1f} s)")
    graph = ShapeGraph(keys=keys, parent=parent, parent_move=parent_move, edge_ptr=a["edge_ptr"],
                       edge_move=a["edge_move"], edge_target=a["edge_target"], num_moves=m_count, dist=dist,
                       source={"hash": header["hash"], "format": FORMAT, "variant": header["source"]["variant"],
                               "commit": header["source"]["commit"]})
    edge_kind = _kinds_in_graph_order(a["edge_ptr"], a["edge_move"], a["edge_kind"])
    report = graph.check(images, inverse)
    say(f"  checked every edge and its inverse edge ({time.perf_counter() - t0:.1f} s)")
    puzzle = _puzzle(header, idx, goal, inverse, empty, graph)
    report.update(check_walks(puzzle, header))
    report["undo_edges"] = int(edge_kind.sum())
    report["seconds"] = round(time.perf_counter() - t0, 1)
    say(f"  replayed {report['check_walks']} engine walks ({report['check_steps']} steps) ({report['seconds']} s)")
    return LoadedPartial(puzzle=puzzle, header=header, report=report, edge_kind=edge_kind)


def _kinds_in_graph_order(edge_ptr: np.ndarray, edge_move: np.ndarray, edge_kind: np.ndarray) -> np.ndarray:
    """Edge kinds reordered as ShapeGraph orders the edges (by source, then by move)."""
    src = np.repeat(np.arange(len(edge_ptr) - 1), np.diff(edge_ptr))
    order = np.lexsort((edge_move, src))
    return np.asarray(edge_kind, dtype=np.uint8)[order]


def _puzzle(header: dict, idx: np.ndarray, goal: np.ndarray, inverse: np.ndarray, empty: int,
            graph: ShapeGraph) -> PartialPuzzle:
    m_count, n = idx.shape
    names = tuple(m["name"] for m in header["moves"])
    tables = GatherPuzzle(name=header["name"], move_names=names, idx=idx.astype(np.intp),
                          add=np.zeros((m_count, n), dtype=np.int16),
                          modulus=np.full(n, 256, dtype=np.int16), goal=goal, inverse=inverse)
    source = {"format": FORMAT, "hash": header["hash"], "title": header.get("title", header["name"]),
              **{k: header["source"][k] for k in ("project", "commit", "dirty", "variant") if k in header["source"]}}
    return PartialPuzzle(tables=tables, empty=empty, rule=graph, tokens=tuple(m["token"] for m in header["moves"]),
                         axis=np.asarray([m["axis"] for m in header["moves"]], dtype=np.int64), source=source)


# -- cache -----------------------------------------------------------------------------------------------------------

def save_verified(loaded: LoadedPartial, path: str | Path) -> None:
    """Write a verified export as one ``.npz`` (everything ``load_verified`` needs; the arrays as int32)."""
    p, g = loaded.puzzle, loaded.graph
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"cache_version": CACHE_VERSION, "hash": loaded.header["hash"], "report": loaded.report,
            "header": {k: v for k, v in loaded.header.items() if k not in ("positions", "checks")}}
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
             idx=p.tables.idx.astype(np.int32), goal=p.goal, inverse=p.inverse.astype(np.int32),
             keys=g.keys, parent=g.parent.astype(np.int32), parent_move=g.parent_move.astype(np.int16),
             edge_ptr=g.edge_ptr, edge_move=g.edge_move.astype(np.int16), edge_target=g.edge_target.astype(np.int32),
             edge_kind=loaded.edge_kind, dist=g.dist,
             positions=np.frombuffer(json.dumps(loaded.header["positions"]).encode("utf-8"), dtype=np.uint8),
             checks=np.frombuffer(json.dumps(loaded.header["checks"]).encode("utf-8"), dtype=np.uint8))
    tmp.replace(path)


def load_verified(path: str | Path) -> LoadedPartial:
    """A verified export cached by ``save_verified`` (not re-verified)."""
    with np.load(Path(path)) as z:
        meta = json.loads(bytes(z["meta"]).decode("utf-8"))
        if meta.get("cache_version") != CACHE_VERSION:
            raise PartialExportError(f"{path}: cache version {meta.get('cache_version')}, expected {CACHE_VERSION}")
        header = dict(meta["header"])
        header["positions"] = json.loads(bytes(z["positions"]).decode("utf-8"))
        header["checks"] = json.loads(bytes(z["checks"]).decode("utf-8"))
        # edges are stored in graph order already (sorted by source and move)
        graph = ShapeGraph(keys=z["keys"], parent=z["parent"], parent_move=z["parent_move"], edge_ptr=z["edge_ptr"],
                           edge_move=z["edge_move"], edge_target=z["edge_target"], num_moves=int(z["idx"].shape[0]),
                           dist=z["dist"], source={"hash": header["hash"], "format": FORMAT,
                                                    "variant": header["source"]["variant"],
                                                    "commit": header["source"]["commit"]})
        puzzle = _puzzle(header, z["idx"], z["goal"], z["inverse"].astype(np.intp), int(header["empty"]), graph)
        return LoadedPartial(puzzle=puzzle, header=header, report=meta["report"], edge_kind=z["edge_kind"])


def load_partial(name: str, export_dirs: list[Path], cache_dir: Path, make_command: str,
                 log: Callable[[str], None] | None = None) -> LoadedPartial:
    """The verified puzzle ``name``: from the cache if it matches the newest export found (or if no export is
    found), else from the first export folder that exists, verified and then cached.

    Raises ``ExportMissing`` (naming ``make_command``) if there is neither a complete export nor a cached copy.
    An export that stopped at its budget (``complete: false``, only its growth curve) counts as missing."""
    cache = cache_dir / "verified.npz"
    found, header, stopped = None, None, []
    for d in export_dirs:
        if not (d / "header.json").is_file():
            continue
        h = read_header(d)
        if h.get("complete"):
            found, header = d, h
            break
        stopped.append(f"{d} stopped: {h.get('reason')} (growth curve in growth.json)")
    if found is None:
        if cache.is_file():
            return load_verified(cache)
        where = ", ".join(str(d) for d in export_dirs)
        note = f" Incomplete exports: {'; '.join(stopped)}." if stopped else ""
        raise ExportMissing(f"{name}: no complete shape-graph export (looked in {where}) and no verified copy at "
                            f"{cache}.{note} Make it with: {make_command}")
    if cache.is_file():
        try:
            cached = load_verified(cache)
            if cached.header.get("hash") == header.get("hash"):
                return cached
        except (PartialExportError, KeyError, ValueError, OSError):
            pass
    loaded = load_export(found, log=log)
    save_verified(loaded, cache)
    return loaded
