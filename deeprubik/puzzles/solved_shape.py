"""One puzzle of the collection: the states of its solved shape as a permutation puzzle, in one ``.npz`` file.

Apart from ``deeprubik.puzzles.collection``, which makes the files, so that reading them needs neither torch nor the engine exports:
many processes read them at once.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from deeprubik.sim.gather import GatherPuzzle
from deeprubik.utils.paths import DATA

FOLDER = DATA / "collection"
VERSION = 1


def is_solved_shape(path: str | Path) -> bool:
    """Is this ``.npz`` one of ours, and not move tables?"""
    with np.load(path, allow_pickle=False) as z:
        return {"meta", "frames", "goal"} <= set(z.files)


@dataclass
class SolvedShape:
    id: str
    title: str
    app: str
    route: str                                       # group, graph, ball, model or corpus
    puzzle: GatherPuzzle
    frames: np.ndarray | None = None                 # (D, 6)
    words: list[tuple[str, ...]] | None = None       # physical moves of every move; None: the moves are physical
    report: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        p = self.puzzle
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"version": VERSION, "id": self.id, "title": self.title, "app": self.app, "route": self.route, "name": p.name,
                "moves": list(p.move_names), "words": self.words, "report": self.report}
        cost = np.ones(p.num_moves, dtype=np.int64) if p.cost is None else np.asarray(p.cost)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, idx=p.idx, add=p.add, modulus=p.modulus, goal=p.goal, inverse=p.inverse, cost=cost,
                            unit=np.array(p.cost is None), frames=np.empty((0, 6)) if self.frames is None else self.frames,
                            meta=np.array(json.dumps(meta)))
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> SolvedShape:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            puzzle = GatherPuzzle(name=meta["name"], move_names=tuple(meta["moves"]), idx=z["idx"].astype(np.intp),
                                  add=z["add"], modulus=z["modulus"], goal=z["goal"], inverse=z["inverse"].astype(np.intp),
                                  cost=None if bool(z["unit"]) else z["cost"])
            frames = z["frames"] if len(z["frames"]) else None
        words = None if meta["words"] is None else [tuple(w) for w in meta["words"]]
        return cls(meta["id"], meta["title"], meta["app"], meta["route"], puzzle, frames, words, meta["report"])
