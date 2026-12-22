"""A coset label that an early rung keeps in step, so that no bridge is needed later.

``deeprubik/ladder/reach.py`` finds a learned rung whose actions reach only some cosets of what the earlier rungs leave, and
carries the states in with a long bridge word (Skewby Copter Plus rung 6: 262 moves, used by 4 solves in 5). The
bridge is needed because nothing between the rung that can change the coset and the rung that cannot knows about it.

When the coset is a homomorphism of the whole puzzle group to Z_n (the corners' twist sum mod 3 is one: a move shifts it
by a fixed amount whatever the state), the earlier rungs can be told. ``derive_label`` finds the label from the bridge:

1. n is the number of bridge words it takes to come back into the rung's reachable set (3 for the twist sum);
2. the label of a state is how many bridge words (or inverses) carry it in; it must be a homomorphism, which is checked
   on random words (a move's shift is the label of the move at the goal, and a word's label must be their sum);
3. the label is also a sum over the rung's slots of a weight of that slot's class, found by solving a linear system
   mod n on random states and checked on fresh ones. (The twist sum is the sum of the twists of the 8 corners.)

If any check fails there is no label and the bridge stays. Otherwise ``CounterFeature`` is a one-slot feature (goal 0, n
classes) that ``RungSpec.counter`` appends to the last learned rung whose actions shift the label (rung 1 of the
Skewby; rungs 2-5 shift nothing): each action of that rung moves the slot by its shift, the slot starts at the
state's label, and the rung's network is trained to bring it to 0 along with the rung's own goal. The value network
reads the slot directly, which it cannot do for a sum over eight slots (a parity), and the rungs after it keep the
label at 0 because none of their actions changes it.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from deeprubik.ladder.reach import Bridger, point_layout


class _NoOrbit:
    """What code that walks a rung's features expects of a feature's orbit: it has no points."""
    points = np.empty(0, dtype=np.int64)
    index = -1


@dataclass
class CounterFeature:
    """One slot holding ``label`` (0 .. n-1) of a feature vector: the sum over its slots of ``weights[slot, class]``
    mod n, less the goal's. It duck-types ``deeprubik.algebra.structure.Feature``."""
    name: str
    target: object                  # the Feature the label is a sum over
    n: int
    weights: np.ndarray             # (target slots, target classes) ints mod n

    is_counter = True

    def __post_init__(self) -> None:
        self.weights = np.asarray(self.weights, dtype=np.int64) % self.n
        self.orbit = _NoOrbit()
        self.radix = np.array([self.n], dtype=np.int64)
        self.goal = np.array([0], dtype=np.int64)
        self.n_slots = 1
        self.n_classes = self.n
        self._goal_sum = int(self.weights[np.arange(self.target.n_slots), np.asarray(self.target.goal, dtype=np.int64)].sum())

    def label(self, vec: np.ndarray) -> np.ndarray:
        """Label of target feature vector(s): (..., S) -> (...)."""
        vec = np.asarray(vec, dtype=np.int64)
        return (self.weights[np.arange(self.target.n_slots), vec].sum(axis=-1) - self._goal_sum) % self.n

    def compute(self, lab: np.ndarray) -> np.ndarray:
        return self.label(self.target.compute(lab))[..., None]

    def shift(self, gather: np.ndarray) -> int:
        """How much one permutation moves the label (the same whatever the state, which ``derive_label`` has checked)."""
        return int(self.label(self.target.compute(np.asarray(gather)[None, :]))[0])

    def transition(self, gather: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lut = (np.arange(self.n)[None, :] + self.shift(gather)) % self.n
        return np.zeros(1, dtype=np.int16), lut.astype(np.int16)

    def to_json(self, target_spec) -> dict:
        return {"name": self.name, "feature": list(target_spec), "n": int(self.n), "weights": self.weights.tolist()}

    @staticmethod
    def from_json(structure, data: dict) -> "CounterFeature":
        from deeprubik.utils.fingerprint import feature_key

        return CounterFeature(data["name"], structure.feature(*feature_key(data["feature"])), int(data["n"]),
                              np.asarray(data["weights"], dtype=np.int64))


def solve_mod_p(A: np.ndarray, b: np.ndarray, p: int) -> np.ndarray | None:
    """One solution x of A x = b (mod the prime p), free unknowns 0; None when there is none."""
    M = np.concatenate([np.asarray(A, dtype=np.int64) % p, (np.asarray(b, dtype=np.int64) % p)[:, None]], axis=1)
    m, n = M.shape[0], M.shape[1] - 1
    pivots: list[int] = []
    r = 0
    for c in range(n):
        rows = np.flatnonzero(M[r:, c]) + r
        if not len(rows):
            continue
        M[[r, rows[0]]] = M[[rows[0], r]]
        M[r] = (M[r] * pow(int(M[r, c]), -1, p)) % p
        col = M[:, c].copy()
        col[r] = 0
        M = (M - col[:, None] * M[r][None, :]) % p
        pivots.append(c)
        r += 1
        if r == m:
            break
    if (M[r:, -1] % p).any():
        return None
    x = np.zeros(n, dtype=np.int64)
    for k, c in enumerate(pivots):
        x[c] = M[k, -1]
    return x


def _is_prime(n: int) -> bool:
    return n >= 2 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def derive_label(ladder, index: int, samples: int = 3000, seed: int = 0,
                 log: Callable[[str], None] | None = None) -> CounterFeature | None:
    """The coset label of rung ``index`` as a ``CounterFeature``, or None when the rung's cosets are not a homomorphism
    that is a sum over its slots (see the module docstring). The rung needs its bridge words."""
    log = log or (lambda msg: None)
    rung = ladder.rungs[index]
    bridger: Bridger | None = rung.bridger
    q, model = rung.quotient, ladder.model
    if bridger is None or len(q.features) != 1 or getattr(q.features[0], "is_counter", False):
        return None
    feat = q.features[0]
    group = bridger.group
    nb = len(bridger.words) // 2

    # n: bridge words (the first one) after which a state is back among the reachable ones
    vec, n = q.goal.copy(), None
    for k in range(1, 13):
        vec = bridger.step(vec, 0)
        verdict = group.contains(vec)
        if verdict is None:
            return None
        if verdict:
            n = k
            break
    if n is None or not _is_prime(n):
        log(f"  label: the first bridge word has order {n} on the cosets: not a prime, no counter")
        return None

    def label_of(v: np.ndarray) -> int:
        plan = bridger.plan(v)
        if plan is None or group.contains(v) is None:
            raise ValueError("undecided")
        return sum(1 if a >= nb else -1 for a in plan) % n

    rng = np.random.default_rng(seed)
    nm = model.num_moves

    def feature_vec(word) -> np.ndarray:
        return feat.compute(model.compile(tuple(word))[None, :])[0].astype(np.int64)

    try:
        shift = [label_of(feature_vec((m,))) for m in range(nm)]
        words = [rng.integers(0, nm, size=int(rng.integers(15, 45))).tolist() for _ in range(samples)]
        vecs = np.stack([feature_vec(w) for w in words])
        labels = np.array([label_of(v) for v in vecs])
    except ValueError:
        return None
    homomorphism = all(labels[i] == sum(shift[m] for m in w) % n for i, w in enumerate(words))
    if not homomorphism:
        log("  label: the cosets are not a homomorphism of the move group (a word's label is not the sum of its "
            "moves'): no counter")
        return None

    offset = point_layout(q.radix)
    P = int(offset[-1])
    A = np.zeros((len(vecs), P), dtype=np.int64)
    A[np.arange(len(vecs))[:, None], offset[:-1][None, :] + vecs] = 1
    x = solve_mod_p(A, labels, n)
    if x is None:
        log("  label: the label is not a sum over the slots of a weight of each slot's class: no counter")
        return None
    weights = np.zeros((feat.n_slots, int(feat.radix.max())), dtype=np.int64)
    for s in range(feat.n_slots):
        weights[s, :int(feat.radix[s])] = x[offset[s]:offset[s + 1]]
    counter = CounterFeature(f"{feat.name}.label{n}", feat, n, weights)

    fresh = [rng.integers(0, nm, size=int(rng.integers(15, 45))).tolist() for _ in range(500)]
    try:
        exact = np.array([label_of(feature_vec(w)) for w in fresh])
    except ValueError:
        return None
    mine = np.array([int(counter.label(feature_vec(w))) for w in fresh])
    if not np.array_equal(exact, mine):
        log(f"  label: the fitted weights disagree with the bridge's label on {int((exact != mine).sum())} of 500 fresh states: "
            "no counter")
        return None
    log(f"  label: the cosets are a homomorphism to Z_{n}, a sum over the {feat.n_slots} slots of {feat.name}; "
        f"{int(sum(1 for s in shift if s))} of {nm} moves shift it")
    return counter


def plan_counter(ladder, index: int, log: Callable[[str], None] | None = None) -> dict | None:
    """Where to put a counter for rung ``index``'s label: the last earlier learned rung whose actions shift it.
    Returns {"rung": j, "label": json for RungSpec.counter, "shifts": {rung: actions that shift it}} or None."""
    log = log or (lambda msg: None)
    counter = derive_label(ladder, index, log=log)
    if counter is None:
        return None
    shifts: dict[int, int] = {}
    for k in range(index):
        shifts[k] = sum(1 for t in ladder.rungs[k].actions.tables if counter.shift(t))
    holders = [k for k in range(index) if shifts[k]]
    if not holders:
        log("  label: no earlier rung has an action that shifts it, so a counter would have nothing to steer")
        return None
    j = max(holders)
    spec = ladder.rungs[j].spec
    if spec.mode != "learned" or spec.action_words is not None or spec.classes is not None:
        log(f"  label: rung {j} [{spec.name}] is the last that shifts it, and it is not an ordinary learned rung: no counter")
        return None
    target_spec = ladder.rungs[index].spec.features[0]
    log(f"  label: actions that shift it, by rung: {shifts}; the counter goes in rung {j} [{spec.name}]")
    return {"rung": j, "label": counter.to_json(target_spec), "shifts": shifts}
