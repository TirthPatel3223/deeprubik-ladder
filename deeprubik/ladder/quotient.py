"""Quotient puzzles: one rung of a ladder as a small puzzle of its own.

A rung has a set of actions (words in the primitive moves, each compiled to one table) and
a list of features. Its state is the concatenated feature vector. Because every feature is
closed under every permutation, an action acts on feature vectors by

    new[s] = lut[a, s, old[src[a, s]]]

without reference to the rest of the puzzle. The reachable feature vectors are the cosets
the rung has to tell apart, and this graph is the Schreier coset graph of the design note.

`ActionSet`  words, their costs and their point tables.
`Quotient`   NumPy dynamics, goal test and integer packing of states.

``deeprubik.ladder.rung_env.RungEnv`` has the same dynamics on a torch device, for search and training.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from deeprubik.algebra.perm_model import PointModel, Word
from deeprubik.algebra.structure import Feature


@dataclass
class ActionSet:
    words: list[Word]
    costs: np.ndarray            # (A,) cost of each action, in primitive moves
    tables: np.ndarray           # (A, n) gather tables on the points
    inverse: np.ndarray          # (A,) index of the inverse action, or -1 if it is not in the set
    group_order: int | None = None   # order of the group the actions generate on the rung's points, when measured

    def __len__(self) -> int:
        return len(self.words)

    @staticmethod
    def from_words(model: PointModel, words: Sequence[Sequence[int]], costs: Sequence[int] | None = None) -> "ActionSet":
        words = [tuple(int(m) for m in w) for w in words]
        tables = model.compile_many(words)
        if costs is None:
            costs = [model.word_cost(w) for w in words]
        index = {tables[a].tobytes(): a for a in range(len(words))}
        inverse = np.full(len(words), -1, dtype=np.int64)
        for a in range(len(words)):
            inv = np.empty(model.n, dtype=np.int32)
            inv[tables[a]] = np.arange(model.n)
            inverse[a] = index.get(inv.tobytes(), -1)
        return ActionSet(words=words, costs=np.asarray(costs, dtype=np.int64), tables=tables, inverse=inverse)

    @staticmethod
    def primitives(model: PointModel) -> "ActionSet":
        return ActionSet.from_words(model, [(m,) for m in range(model.num_moves)])

    def is_symmetric(self) -> bool:
        return bool((self.inverse >= 0).all())


class Quotient:
    def __init__(self, features: Sequence[Feature], actions: ActionSet, name: str = "") -> None:
        self.name = name or "+".join(f.name for f in features)
        self.features = list(features)
        self.actions = actions
        self.n_actions = len(actions)
        self.costs = actions.costs.copy()
        self.radix = np.concatenate([f.radix for f in self.features]).astype(np.int64)
        self.n_slots = len(self.radix)
        self.n_classes = int(self.radix.max())
        self.goal = np.concatenate([f.goal for f in self.features]).astype(np.uint8)

        src = np.empty((self.n_actions, self.n_slots), dtype=np.int64)
        lut = np.zeros((self.n_actions, self.n_slots, self.n_classes), dtype=np.int16)
        base = 0
        for f in self.features:
            s, c = f.n_slots, f.n_classes
            for a in range(self.n_actions):
                f_src, f_lut = f.transition(actions.tables[a])
                src[a, base:base + s] = f_src + base
                lut[a, base:base + s, :c] = f_lut
            base += s
        self.src = src
        self.lut = lut                        # -1 marks a class the slot can never hold
        self.lut_bytes = np.maximum(lut, 0).astype(np.uint8)

        total = 1
        for r in self.radix.tolist():
            total *= int(r)
        self.state_count_bound = total       # number of feature vectors, reachable or not
        self.pack_mode = "radix" if total < (1 << 63) else self._sparse_mode()
        self.packable = self.pack_mode is not None
        if self.pack_mode == "radix":
            mult = np.ones(self.n_slots, dtype=np.uint64)
            for s in range(1, self.n_slots):
                mult[s] = mult[s - 1] * np.uint64(self.radix[s - 1])
            self._mult = mult

    def _sparse_mode(self) -> str | None:
        """Keys for rungs whose mixed-radix count overflows but whose states are sparse: one class (the bulk) fills
        all but K slots in every state (a coset rung: the few points the next subgroup fixes, among one big class).
        The key lists the K other slots and their classes, base S*C. Needs every action to keep the bulk class the
        bulk (so K is the same in every state) and (S*C)^K < 2^63."""
        counts = np.bincount(self.goal, minlength=self.n_classes)
        bulk = int(counts.argmax())
        k = self.n_slots - int(counts[bulk])
        b = self.n_slots * self.n_classes
        if k <= 0 or b ** k >= (1 << 63):
            return None
        stays = self.lut[:, :, bulk] == bulk
        if not stays.all():
            return None
        valid = np.arange(self.n_classes)[None, None, :] < self.radix[None, :, None]
        others = np.delete(self.lut, bulk, axis=2)
        if ((others == bulk) & np.delete(valid, bulk, axis=2)).any():
            return None
        self._bulk, self._k, self._b = bulk, k, b
        self._pow = np.array([b ** i for i in range(k)], dtype=np.uint64)
        return "sparse"

    # -- dynamics ----------------------------------------------------------------------------------------------------
    def step(self, states: np.ndarray, action: int) -> np.ndarray:
        """Apply one action to states (N, S)."""
        return self.lut_bytes[action, np.arange(self.n_slots), states[:, self.src[action]]]

    def step_each(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Apply actions[i] to states[i]. (N, S), (N,) -> (N, S)."""
        actions = np.asarray(actions, dtype=np.int64)
        rows = np.arange(states.shape[0])[:, None]
        return self.lut_bytes[actions[:, None], np.arange(self.n_slots)[None, :], states[rows, self.src[actions]]]

    def step_all(self, states: np.ndarray) -> np.ndarray:
        """Every state under every action: (N, S) -> (N, A, S)."""
        a = np.arange(self.n_actions)[None, :, None]
        s = np.arange(self.n_slots)[None, None, :]
        return self.lut_bytes[a, s, states[:, self.src]]

    def apply_word(self, state: np.ndarray, actions: Sequence[int]) -> np.ndarray:
        cur = np.asarray(state, dtype=np.uint8)[None, :]
        for a in actions:
            cur = self.step(cur, int(a))
        return cur[0]

    def is_goal(self, states: np.ndarray) -> np.ndarray:
        return (states == self.goal).all(axis=-1)

    # -- from the full puzzle ----------------------------------------------------------------------------------------
    def project(self, lab: np.ndarray) -> np.ndarray:
        """Feature vector(s) of labelled state(s): (..., n) -> (..., S)."""
        return np.concatenate([f.compute(lab) for f in self.features], axis=-1).astype(np.uint8)

    # -- integer keys ------------------------------------------------------------------------------------------------
    def pack(self, states: np.ndarray) -> np.ndarray:
        assert self.packable, "feature vectors of this rung do not fit in 63 bits"
        if self.pack_mode == "sparse":
            st = np.asarray(states).reshape(-1, self.n_slots)
            rows, cols = np.nonzero(st != self._bulk)
            assert len(rows) == st.shape[0] * self._k, "a state off the rung's bulk class count"
            codes = (cols.astype(np.uint64) * np.uint64(self.n_classes) + st[rows, cols].astype(np.uint64))
            keys = (codes.reshape(-1, self._k) * self._pow).sum(axis=-1, dtype=np.uint64)
            return keys.reshape(np.asarray(states).shape[:-1])
        return (states.astype(np.uint64) * self._mult).sum(axis=-1, dtype=np.uint64)

    def unpack(self, keys: np.ndarray) -> np.ndarray:
        keys = np.asarray(keys, dtype=np.uint64)
        if self.pack_mode == "sparse":
            flat = keys.reshape(-1)
            out = np.full((len(flat), self.n_slots), self._bulk, dtype=np.uint8)
            rem = flat.copy()
            rows = np.arange(len(flat))
            for _ in range(self._k):
                d = (rem % np.uint64(self._b)).astype(np.int64)
                rem //= np.uint64(self._b)
                out[rows, d // self.n_classes] = (d % self.n_classes).astype(np.uint8)
            return out.reshape(keys.shape + (self.n_slots,))
        out = np.empty(keys.shape + (self.n_slots,), dtype=np.uint8)
        rem = keys.copy()
        for s in range(self.n_slots):
            r = np.uint64(self.radix[s])
            out[..., s] = (rem % r).astype(np.uint8)
            rem //= r
        return out
