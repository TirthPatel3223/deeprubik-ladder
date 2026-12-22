"""Every puzzle of Cube_Modeling in one form: the states of its solved shape, as an ordinary permutation puzzle.

A puzzle reaches this project by one of several routes: a permutation group exported from its app's engine, a complete shape
graph, an engine export that stopped at its shape budget, or a model of its own (``deeprubik.puzzles.registry``). To compare
the pieces of all of them (``deeprubik.ladder.families``) they are brought to one form here, a ``SolvedShape``:

* ``puzzle``: a ``GatherPuzzle`` on the sticker positions of the solved shape. Its moves are the turns that keep the shape and,
  for a puzzle that changes shape, loops: words that leave the shape and come back;
* ``frames``: centre and outward normal of every position;
* ``words``: the physical moves of every move.

**Puzzles whose shape graph is too large.** An export that stopped at its budget still holds every shape near home (50,000 to
2 million of them), each with its path from home. Every edge between two of them gives a loop, exactly as in
``deeprubik.algebra.groupoid``, so the loops of the ball generate a subgroup of the solved shape's group. ``evidence`` says
how sure it is that this is the whole group: how the order grew with the size of the ball. If the last loops, which are most
of them, added nothing, more shapes are unlikely to. It is evidence, not a proof.

    python -m deeprubik collect            # build or refresh the collection
"""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from deeprubik.algebra.groupoid import build_home_puzzle, loop_edges, loop_permutations
from deeprubik.algebra.schreier import Chain, members
from deeprubik.io.engine import load_engine, read_header
from deeprubik.puzzles.registry import PUZZLES, open_puzzle
from deeprubik.puzzles.solved_shape import FOLDER, SolvedShape
from deeprubik.puzzles.whole_turns import lock
from deeprubik.sim.gather import GatherPuzzle
from deeprubik.sim.partial import PartialPuzzle
from deeprubik.utils.paths import CORPUS, DATA, ROOT

LOOPS_FILE = "loops.json"


def exports_folder() -> Path:
    """Where Cube_Modeling keeps its engine exports: beside this project, or ``CUBE_MODELING_EXPORTS``."""
    return Path(os.environ.get("CUBE_MODELING_EXPORTS", ROOT.parent / "Cube_Modeling/tools/export/out/engine"))


# -- one goal --------------------------------------------------------------------------------------------------------

def with_one_goal(s: SolvedShape) -> SolvedShape:
    """The puzzle with one piece held still, if its moves can turn the whole puzzle (``whole_turns``); else as it is.

    Words then contain whole-puzzle rotations, ``@k``: the k-th matrix of ``report["rotations"]``, applied to the whole puzzle.
    They cost nothing and in the hand mean that the later turns are read in the new orientation."""
    p = s.puzzle
    if s.frames is None or p.add.any():
        return s
    images = np.argsort(p.idx, axis=1).astype(np.int32)
    held = lock(images, p.goal, s.frames)
    if held is None:
        return s
    if not held["held"]:
        s.report["goals"] = held["rotations"]
        return s
    ident = np.arange(p.dim)
    cost = np.ones(p.num_moves, dtype=np.int64) if p.cost is None else np.asarray(p.cost)
    words = s.words if s.words is not None else [(name,) for name in p.move_names]
    undo = [next(j for j, b in enumerate(held["images"]) if (b[a] == ident).all()) for a in held["images"]]
    entries: dict[bytes, tuple[int, str, tuple[str, ...], np.ndarray]] = {}

    def offer(c: int, name: str, word: tuple[str, ...], perm: np.ndarray) -> None:
        if (perm != ident).any() and (perm.tobytes() not in entries or entries[perm.tobytes()][0] > c):
            entries[perm.tobytes()] = (c, name, word, perm)

    def offer_both(c: int, name: str, word: tuple[str, ...], back: tuple[str, ...], k: int, perm: np.ndarray) -> None:
        """A move followed by the rotation that brings the held piece back, and its inverse: the moves must contain both."""
        offer(c, name, (*word, f"@{undo[k]}") if k else tuple(word), perm)
        offer(c, f"{name}~", ((f"@{k}",) if k else ()) + tuple(back), np.argsort(perm).astype(np.int32))

    for m, perm in enumerate(held["perms"]):
        offer_both(int(cost[m]), p.move_names[m], words[m], words[int(p.inverse[m])], int(held["rotation"][m]), perm)
    want = Chain(images).order // held["rotations"]
    chain = Chain(np.asarray([perm for *_, perm in entries.values()]))
    slot, turned = held["slot"], held["images"]
    for m in np.argsort(cost, kind="stable"):                        # moves as they look from other sides, if those are missing
        for j in range(1, len(turned)):
            if chain.order == want:
                break
            image = turned[undo[j]][images[m][turned[j]]]
            k = next(i for i, t in enumerate(turned) if (t[slot] == image[slot]).all())
            perm = turned[undo[k]][image]
            if not chain.contains(perm):
                offer_both(int(cost[m]), f"{p.move_names[m]}@{j}", (f"@{j}", *words[m], f"@{undo[j]}"),
                           (f"@{j}", *words[int(p.inverse[m])], f"@{undo[j]}"), k, perm)
                chain = Chain(np.asarray([perm for *_, perm in entries.values()]))
    rows = list(entries.values())
    index = {perm.tobytes(): i for i, (_, _, _, perm) in enumerate(rows)}
    inverse = np.asarray([index[np.argsort(perm).astype(np.int32).tobytes()] for _, _, _, perm in rows])
    costs = np.asarray([c for c, *_ in rows])
    puzzle = GatherPuzzle(name=p.name, move_names=tuple(name for _, name, _, _ in rows),
                          idx=np.asarray([np.argsort(perm) for *_, perm in rows]).astype(np.intp),
                          add=np.zeros((len(rows), p.dim), dtype=p.add.dtype), modulus=p.modulus, goal=p.goal, inverse=inverse,
                          cost=np.minimum(costs, costs[inverse]) if p.cost is not None else None)
    order = Chain(np.asarray([perm for *_, perm in rows])).order
    report = {**s.report, "goals": 1, "held_slot": [int(x) for x in held["slot"]], "order_log10_free": s.report["order_log10"],
              "order_log10": round(math.log10(order), 3), "rotations": np.round(held["matrices"], 6).tolist(),
              "rotation_images": held["images"].tolist()}
    if order * held["rotations"] != Chain(images).order:
        raise ArithmeticError("holding a piece still did not divide the states by the number of rotations")
    return SolvedShape(s.id, s.title, s.app, s.route, puzzle, s.frames, [w for _, _, w, _ in rows], report)


# -- the loops of a ball of shapes -----------------------------------------------------------------------------------

def ball_group(partial: PartialPuzzle, keep: int = 4096, batch: int = 20_000,
               log: Callable[[str], None] | None = None) -> dict:
    """What ``groupoid.vertex_group`` returns, for the loops of whatever part of the shape graph is there, with ``growth``:
    (loops sifted, log10 of the order) each time a loop was new."""
    graph = partial.rule
    graph.compute_tracks(partial.images)
    d = graph.width
    u, m, v, cost = loop_edges(partial, graph)
    ident = np.arange(d, dtype=np.int32)
    gens: list[np.ndarray] = []
    edges: list[tuple[int, int, int, int]] = []
    cheapest: dict[bytes, tuple[int, int, int, int]] = {}
    chain = Chain(np.empty((0, d), dtype=np.int32))
    growth: list[tuple[int, float]] = []
    for a in range(0, len(u), batch):
        perms = loop_permutations(partial, graph, u[a:a + batch], m[a:a + batch], v[a:a + batch])
        new = perms[(perms != ident).any(axis=1)]
        rows = a + np.flatnonzero((perms != ident).any(axis=1))
        if len(cheapest) < keep:
            for r, p in zip(rows, new):
                key = p.tobytes()
                if key not in cheapest:
                    cheapest[key] = (int(cost[r]), int(u[r]), int(m[r]), int(v[r]))
                    if len(cheapest) >= keep:
                        break
        while len(new):
            out = np.flatnonzero(~members(chain, new)) if gens else np.arange(len(new))
            if not len(out):
                break
            r, p = int(rows[out[0]]), new[out[0]].copy()
            gens.append(p)
            edges.append((int(cost[r]), int(u[r]), int(m[r]), int(v[r])))
            chain = Chain(np.asarray(gens))
            growth.append((r, round(math.log10(chain.order), 3)))
            rows, new = rows[out[1:]], new[out[1:]]
    if log is not None:
        log(f"  {len(u):,} loops from {graph.n_shapes:,} shapes: {len(gens)} generate a group of order "
            f"10^{math.log10(chain.order):.2f}; the last new one was loop {growth[-1][0] if growth else 0:,}")
    return {"order": chain.order, "generators": gens, "generator_edges": edges, "loops_sifted": len(u), "cheapest": cheapest,
            "growth": growth}


def _from_export(folder: Path, budget: int, log: Callable[[str], None]) -> SolvedShape:
    header = read_header(folder)
    loaded = load_engine(folder, allow_incomplete=True)
    frames = np.asarray(header["positions"], dtype=np.float64)[:, :6]
    app, title = header.get("source", {}).get("app", ""), header.get("title", folder.name)
    note = {"hash": header.get("hash"), "commit": header.get("source", {}).get("commit"),       # the model it was exported from
            "findings": header.get("findings", {}), "stickers": header["counts"]["stickers"],
            "shapes": header["counts"]["shapes"], "complete": bool(header.get("complete"))}
    if isinstance(loaded.puzzle, GatherPuzzle):
        order = Chain(np.argsort(loaded.puzzle.idx, axis=1)).order
        return SolvedShape(folder.name, title, app, "group", loaded.puzzle, frames, None,
                           {**note, "order_log10": round(math.log10(order), 3)})
    partial = loaded.puzzle
    if (folder / LOOPS_FILE).exists():
        return _from_loops(folder, title, app, note, frames, partial, budget)
    group = ball_group(partial, log=log)
    if not group["generators"]:
        raise ValueError("no loop comes back to the solved shape")
    home, words, report = build_home_puzzle(partial, partial.rule, group, budget=budget)
    names = [tuple(partial.move_names[x] for x in w) for w in words]
    last = group["growth"][-1][0] / max(1, group["loops_sifted"])
    return SolvedShape(folder.name, title, app, "graph" if note["complete"] else "ball", home, frames[partial.rule.keys[0]],
                       names,
                       {**note, "order_log10": round(math.log10(group["order"]), 3), "loops": group["loops_sifted"],
                        "growth": group["growth"], "last_new_loop_share": round(last, 4),
                        "loop_costs": [report["loop_cost_min"], report["loop_cost_max"]]})


def _from_loops(folder: Path, title: str, app: str, note: dict, frames: np.ndarray, partial: PartialPuzzle,
                budget: int) -> SolvedShape:
    """A puzzle whose shapes are too many for even a ball of them to have a loop: loops that the exporter looked for on the engine
    itself (``loops.gen.ts`` of Cube_Modeling), each a permutation of the solved puzzle's stickers. The shortest are the moves,
    and as many of the others as it takes to generate what all of them do. A file can ask for more moves than ``budget`` with a
    ``budget`` of its own: where its loops are every short one there is, all of them make far cheaper macros."""
    found = json.loads((folder / LOOPS_FILE).read_text(encoding="utf-8"))
    budget = max(budget, found.get("budget", 0))
    places = np.asarray([[float(x) for x in p.split(",")] for p in found["places"]])[:, :6] / 10.0 ** 4
    home = np.flatnonzero(partial.goal != partial.empty)
    near = np.abs(places[:, None] - frames[home][None]).max(axis=2)
    at = home[near.argmin(axis=1)]                               # the coordinate of every sticker's place
    if near.min(axis=1).max() > 2e-3 or len(set(at.tolist())) != len(at):
        raise ValueError(f"{LOOPS_FILE} is for other stickers than the export")
    to = np.asarray([x["to"] for x in found["loops"]])
    words = [tuple(x["word"]) for x in found["loops"]]
    for t, w in zip(to.copy(), list(words)):                     # a loop backwards is the inverse, at the same cost
        to = np.concatenate([to, np.argsort(t)[None]])
        words.append(tuple(_undo(x) for x in reversed(w)))
    best: dict[bytes, int] = {}
    for i, t in enumerate(to):
        j = best.setdefault(t.tobytes(), i)
        if len(words[i]) < len(words[j]):
            best[t.tobytes()] = i
    keep = np.asarray(list(best.values()))
    to, words = to[keep], [words[i] for i in keep]
    index = {t.tobytes(): i for i, t in enumerate(to)}
    cost = np.asarray([len(w) for w in words])
    whole = Chain(to.astype(np.int32))
    order = np.argsort(cost, kind="stable")
    chosen = list(order[:budget])
    while (chain := Chain(to[chosen].astype(np.int32))).order != whole.order:
        rest = order[~members(chain, to[order].astype(np.int32))]
        chosen.append(rest[0])
    chosen = list(dict.fromkeys(j for i in chosen for j in (int(i), index[np.argsort(to[i]).tobytes()])))
    # a place's new sticker is the one that went there
    rows, tables = [words[i] for i in chosen], np.argsort(to[chosen], axis=1)
    inverse = np.asarray([chosen.index(index[np.argsort(to[i]).tobytes()]) for i in chosen])
    width = len(at)
    puzzle = GatherPuzzle(name=f"{folder.name}-home", move_names=tuple(f"l{i}" for i in range(len(rows))),
                          idx=tables.astype(np.intp), add=np.zeros((len(rows), width), dtype=partial.goal.dtype),
                          modulus=np.full(width, int(partial.goal.max()) + 1), goal=partial.goal[at], inverse=inverse,
                          cost=np.asarray([len(w) for w in rows]))
    return SolvedShape(folder.name, title, app, "loops", puzzle, frames[at], rows,
                       {**note, "order_log10": round(math.log10(whole.order), 3), "loops": len(found["loops"]),
                        "loop_costs": [int(min(map(len, rows))), int(max(map(len, rows)))]})


def _undo(token: str) -> str:
    return token[:-1] if token.endswith("'") else token[:-1] + "-" if token.endswith("+") else \
        token[:-1] + "+" if token.endswith("-") else token + "'"


def _from_entry(name: str, route: str, app: str = "") -> SolvedShape:
    entry = open_puzzle(name)
    puzzle = entry.build()
    if not isinstance(puzzle, GatherPuzzle):
        raise TypeError(f"{name} changes shape: collect its solved-shape puzzle instead")
    from deeprubik.algebra.perm_model import build_point_model

    model = build_point_model(puzzle)
    order = Chain(np.argsort(model.gens, axis=1)).order
    return SolvedShape(name, entry.title, app or name, route, puzzle, entry.placement().frames, None,
                       {"order_log10": round(math.log10(order), 3), "stickers": puzzle.dim, "complete": True})


MODELS = ("maltese", "tangram_extreme", "tangram_original", "davids_gear", "curvy_copter_plus_home", "skewby_copter_plus_home")


def sources() -> dict[str, tuple[str, object]]:
    """Every puzzle there is: id -> (route, where)."""
    out: dict[str, tuple[str, object]] = {name: ("model", name) for name in MODELS if name in PUZZLES}
    curvy = DATA / "partial" / "curvy_copter"
    if curvy.exists():
        out["curvy_copter_home"] = ("shape model", "curvy_copter")      # the name alone is the puzzle that changes shape
    for header in sorted(exports_folder().glob("*/header.json")):
        out[header.parent.name] = ("export", header.parent)
    for path in sorted((CORPUS / "pg").glob("pg_*.json")):
        out.setdefault(path.stem, ("corpus", path.stem))
    return out


def collect_one(name: str, budget: int = 48, log: Callable[[str], None] | None = None) -> SolvedShape:
    """One puzzle of ``sources`` as a solved shape with one goal."""
    return with_one_goal(_collect(name, budget, log))


def _collect(name: str, budget: int, log: Callable[[str], None] | None) -> SolvedShape:
    log = log or (lambda _m: None)
    route, where = sources()[name]
    if route == "export":
        return _from_export(Path(str(where)), budget, log)
    if route == "shape model":
        entry = open_puzzle(str(where))
        partial = entry.build()
        group = ball_group(partial, log=log)
        home, words, _ = build_home_puzzle(partial, partial.rule, group, budget=budget)
        return SolvedShape(name, f"{entry.title}, cube-shape states", "curvy", "graph", home, None,
                           [tuple(partial.move_names[x] for x in w) for w in words],
                           {"order_log10": round(math.log10(group["order"]), 3), "stickers": home.dim, "complete": True})
    return _from_entry(name, route)


def collect(names: Sequence[str] = (), redo: bool = False, log: Callable[[str], None] = print) -> dict[str, dict]:
    """Bring the puzzles (all by default) into ``FOLDER``, one ``.npz`` each, and return a row for every one."""
    index = FOLDER / "index.json"
    rows: dict[str, dict] = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    for name in names or sources():
        path = FOLDER / f"{name}.npz"
        there = path.exists() and not redo
        if there and "error" not in rows.get(name, {"error": "no row"}):
            continue
        began = time.time()
        try:
            if there:                                            # collected after all: only its row is of the failure
                s = SolvedShape.load(path)
            else:
                s = collect_one(name, log=log)
                s.save(path)
            rows[name] = {"route": s.route, "title": s.title, "app": s.app, "positions": s.puzzle.dim,
                          "moves": s.puzzle.num_moves,
                          **{k: s.report.get(k) for k in ("order_log10", "shapes", "complete", "last_new_loop_share",
                                                          "loop_costs", "commit")}}
        except Exception as err:                                 # one puzzle that fails must not stop the others
            rows[name] = {"route": sources()[name][0], "error": f"{type(err).__name__}: {err}"}
        rows[name]["seconds"] = round(time.time() - began, 1)
        log(f"{name}: {rows[name]}")
        FOLDER.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows
