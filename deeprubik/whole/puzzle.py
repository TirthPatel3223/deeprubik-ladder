"""The whole puzzle as one quotient: every rung's features side by side, and the rungs as its phases.

The ladder solver gives every large rung its own network and walks the rungs one at a time. The networks of this package see
every piece at once and one search runs from the scramble to the goal. The ladder still supplies two things:

* the actions: the union of its rungs' action sets (single moves and macros), each costing its length in single moves, so
  solution costs are in the puzzle's own metric;
* the phases: a state's phase is its first rung that is not solved, and says which actions the state may take
  (``WholePuzzle.mask``). These are the ladder's moves, but they are chosen by a network that sees the whole puzzle, in one
  search across all rungs, so a rung can be finished in the way that makes the later ones cheaper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.quotient import ActionSet, Quotient
from deeprubik.sim.legality import GapLegality
from deeprubik.utils.fingerprint import digest

MASKS = ("rung", "progress", "none")


@dataclass
class Phase:
    """Rung k as a phase of the whole puzzle: its slots in the whole feature vector, the actions a state in this
    phase may take (``actions``), and the rung's own actions, which the training walks use (``walk``)."""
    name: str
    start: int
    stop: int
    actions: np.ndarray        # (A_k,) indices into WholePuzzle.actions allowed in this phase
    walk: np.ndarray           # (W_k,) the rung's own actions, in the rung's order
    walk_inverse: np.ndarray   # (W_k,) position in ``walk`` of each walk action's inverse on the rung, or -1
    penalty: np.ndarray | None = None   # (A_k,) extra cost of each allowed action (the off-rung penalty), or None

    @property
    def n_slots(self) -> int:
        return self.stop - self.start


class WholePuzzle:
    """The whole puzzle as one quotient: every rung's features side by side, the union of the rungs' actions.

    Two words with the same permutation of the points are one action; a word kept by several rungs belongs to
    each of their phases. ``mask`` says which actions a state in phase k may take:

    ``rung``      rung k's own actions (the ladder's moves, chosen by one network across all rungs);
    ``progress``  every action that leaves rungs 0 .. k-1 solved: rung k's and every later rung's macros, and any
                  other action that happens not to disturb the finished rungs;
    ``none``      every action, including the ones that break finished rungs.

    The mask is applied by the trainer and the search, never given to the network. Training walks always use the
    rungs' own actions, so the training states are the states the solver meets."""

    def __init__(self, ladder: Ladder, mask: str = "rung", penalty: float = 0.0) -> None:
        if len(ladder.rungs) != len(ladder.specs):
            raise ValueError("build every rung of the ladder first: its actions are needed")
        if mask not in MASKS:
            raise ValueError(f"mask must be one of {MASKS}")
        self.ladder = ladder
        self.mask = mask
        self.penalty = float(penalty)
        # moves legal only in some states (deeprubik/sim/legality.py, e.g. a tile puzzle's slides): set by the puzzle's builder
        # after construction; None means every action is always legal
        self.legality: GapLegality | None = None
        model = ladder.model
        words: list[tuple[int, ...]] = []
        index: dict[bytes, int] = {}
        feats = []
        own: list[tuple[str, int, int, np.ndarray, np.ndarray]] = []
        start = 0
        for rung in ladder.rungs:
            ids = []
            for w, t in zip(rung.actions.words, rung.actions.tables):
                key = t.tobytes()
                if key not in index:
                    index[key] = len(words)
                    words.append(tuple(int(m) for m in w))
                ids.append(index[key])
            n = sum(f.n_slots for f in rung.features)
            own.append((rung.spec.name, start, start + n, np.asarray(ids, dtype=np.int64),
                        np.asarray(rung.actions.inverse, dtype=np.int64)))
            feats.extend(rung.features)
            start += n
        self.actions = ActionSet.from_words(model, words)
        self.quotient = Quotient(feats, self.actions, name="whole")
        q = self.quotient
        moved = q.step_all(q.goal[None])[0]                                    # (A, S): every action on the goal
        keeps = np.stack([(moved[:, a:b] == q.goal[a:b]).all(1) for _, a, b, _, _ in own])   # (K, A)
        all_ids = np.arange(len(words), dtype=np.int64)
        self.phases: list[Phase] = []
        for k, (name, a, b, ids, inv) in enumerate(own):
            if mask == "rung":
                allowed = ids
            elif mask == "progress":
                allowed = all_ids[keeps[:k].all(0)] if k else all_ids
            else:
                allowed = all_ids
            # the off-rung penalty: actions the mask allows that are not rung k's own cost ``penalty`` more, in the
            # targets and the search alike (the reported solution lengths stay the moves' own)
            extra = (penalty * (~np.isin(allowed, ids))).astype(np.float32) if penalty > 0 else None
            self.phases.append(Phase(name, a, b, allowed, ids, inv, extra))

    @property
    def n_phases(self) -> int:
        return len(self.phases)

    def project(self, lab: np.ndarray) -> np.ndarray:
        """Whole feature vector(s) of labelled state(s)."""
        return self.quotient.project(lab)

    def phase_of(self, vecs: np.ndarray) -> np.ndarray:
        """First rung with a slot off its goal value, per vector (n_phases when solved)."""
        vecs = np.atleast_2d(vecs)
        bad = np.stack([(vecs[:, p.start:p.stop] != self.quotient.goal[p.start:p.stop]).any(1) for p in self.phases], 1)
        return np.where(bad.any(1), bad.argmax(1), self.n_phases)

    def fingerprint(self) -> str:
        """What a network trained on this puzzle depends on: the slots and every phase's actions. A network
        trained under one mask can be trained further under another, so the mask is not part of it."""
        return digest("whole", [w for w in self.actions.words], [(p.name, p.start, p.stop, p.walk.tolist())
                                                                for p in self.phases])
