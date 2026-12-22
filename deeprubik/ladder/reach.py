"""Can a learned rung's actions reach the states the earlier rungs hand to it?

A learned rung is trained on random walks from its goal with its own actions, and is then given the states that
rungs 0 .. i-1 leave when they have solved a real scramble. The designer assumes the two are the same set. They
are not when the rung's actions generate a subgroup of what the earlier rungs leave unsolved: Skewby Copter Plus
rung 6 (the corners) has actions that keep the corners' twist sum at 0 (mod 3), while two scrambles in three
reach it with another twist sum; its network solved exactly the third that were reachable, and no more training
could change that. The candidate pool does not show it (it has no word that changes the twist sum), and neither
does the generation check of ``Ladder._select_actions`` (it compares the actions with that pool); only the states
the earlier rungs really leave do.

This module answers the question exactly. A rung's state is a set of points, one (slot, class) pair per slot, and
every action is a permutation of those points; a state is reachable from the goal when some element of the group
the actions generate carries the goal's points onto the state's. That is decided with a stabiliser chain
(Schreier-Sims, ``sympy``) whose base starts with the goal's points: sift the state one base point at a time.
When classes repeat across slots the order of the points is not fixed, so the sift searches over the choices
(with a budget; a state it cannot decide in time is reported as unknown, never as unreachable).

``close_gap`` then closes it: ``Ladder.bridge_candidates`` draws words that keep the earlier rungs solved (a
short scramble and the earlier rungs' solution of it), and the shortest ones that carry the unreachable states
into the reachable set become the rung's ``bridge_words``. A ``Bridger`` applies them before the rung's search:
test the state with the stabiliser chain, and while it is outside, apply the bridge word (or its inverse).

The bridge words are not actions of the rung. Adding the 262-move bridge of Skewby Copter Plus rung 6 as an
action was tried first, and the network learned nothing from it: it valued every state at about 40 moves whatever
its twist sum (a twist sum mod 3 across 8 slots is a parity, which a value network does not pick up from walks,
and one-step targets of an action costing 262 are only reached after 30 syncs), so it stayed at 37.5%. As a
pre-step the network trains on the rung's own actions only, as before, and the exact test does the one thing it
cannot learn.

Shorter bridges by search were tried on rung 6 and do not exist at that scale: no product of up to four earlier
macros (words of up to 32 moves) that keeps rungs 0-5 solved changes the twist sum, so the words that do are long.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from deeprubik.algebra.schreier import Chain
from deeprubik.algebra.structure import Feature
from deeprubik.ladder.quotient import Quotient


def point_layout(radix: np.ndarray) -> np.ndarray:
    """First point of every slot: slot s owns the points offset[s] .. offset[s] + radix[s] - 1."""
    return np.concatenate([[0], np.cumsum(radix)]).astype(np.int64)


def table_point_perm(features: Sequence[Feature], table: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """A permutation of the points of the features (as the gather table ``table`` acts on them): the point
    (src[s], c) goes to (s, lut[s, c]) because ``new[s] = lut[s, old[src[s]]]``."""
    perm = np.full(int(offset[-1]), -1, dtype=np.int64)
    base = 0
    for f in features:
        src, lut = f.transition(table)
        for s in range(f.n_slots):
            dest = offset[base + s]
            srcp = offset[base + int(src[s])]
            for c in np.flatnonzero(lut[s] >= 0):
                perm[srcp + c] = dest + int(lut[s, c])
        base += f.n_slots
    if (perm < 0).any() or len(np.unique(perm)) != len(perm):
        raise ValueError("an action is not a permutation of the rung's points")
    return perm


def state_points(states: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return offset[:-1][None, :] + np.asarray(states, dtype=np.int64)


@dataclass
class ReachReport:
    reachable: np.ndarray        # (N,) bool, False for unreachable and for unknown
    unreachable: np.ndarray      # (N,) bool
    unknown: np.ndarray          # (N,) bool: the search ran out of budget
    group_log2: float | None = None

    def summary(self) -> str:
        n = len(self.reachable)
        return (f"{int(self.reachable.sum())} of {n} states reachable, {int(self.unreachable.sum())} not"
                + (f", {int(self.unknown.sum())} undecided" if self.unknown.any() else ""))


def _orbit_ids(n: int, gens: Sequence[np.ndarray]) -> np.ndarray:
    """Orbit of every point under the permutations (union-find), numbered densely."""
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in gens:
        for p in np.flatnonzero(g != np.arange(n)):
            a, b = find(int(p)), find(int(g[p]))
            if a != b:
                parent[a] = b
    roots = np.array([find(p) for p in range(n)])
    _, ids = np.unique(roots, return_inverse=True)
    return ids


def _all_in(perms: Sequence[np.ndarray], base: Sequence[int], strong: Sequence) -> bool:
    """Do all permutations sift through the stabiliser chain (sympy's) to the identity?"""
    from sympy.combinatorics.util import _distribute_gens_by_base, _orbits_transversals_from_bsgs

    left = np.asarray(perms, dtype=np.int64)
    n = left.shape[1]
    _, transversals = _orbits_transversals_from_bsgs(base, _distribute_gens_by_base(base, strong))
    for b, reps in zip(base, transversals, strict=True):
        back = np.zeros((n, n), dtype=np.int64)                  # of the representative that takes b to x, the inverse
        known = np.zeros(n, dtype=bool)
        for x, u in reps.items():
            back[int(x)], known[int(x)] = np.argsort(u.array_form), True
        at = left[:, int(b)]
        if not known[at].all():
            return False
        left = np.take_along_axis(back[at], left, axis=1)
    return bool((left == np.arange(n)).all())


class GoalChain:
    """A permutation group on points (each generator an array: point p goes to ``perm[p]``), with an exact
    stabiliser chain (deterministic Schreier-Sims) whose base starts with the goal points ``goal``.

    The goal points are a *set*: one point per slot of a feature vector, so a group element leaves the goal state
    unchanged when it maps the set onto itself, even if it exchanges two slots that show the same class (two
    identical-looking pieces). Both questions below are about the set:

    * ``contains_points``: does some element carry the goal set onto a given set (is a state in the goal's orbit)?
      The sift chooses, base point by base point, which point of the set it goes to, and backtracks.
    * ``orbit_size``: how many sets the goal set (or its first k points) is carried to: |H| / |setwise stabiliser|.
      |H| / |pointwise stabiliser| is the product of the basic orbit lengths over the goal levels; the setwise
      stabiliser is larger by L, the number of ways it can permute the goal points, which an orbit-stabiliser chain
      counts exactly: L = prod_j (points of the set that goal point j can go to, by an element that maps the set onto
      itself and fixes goal points 0 .. j-1). Each count is one sift per candidate.

    Every search is bounded by ``node_budget`` sift steps; a question it cannot settle within that is answered None,
    never guessed."""

    def __init__(self, gens: Sequence[np.ndarray], goal: Sequence[int], node_budget: int = 20_000,
                 degree: int | None = None) -> None:
        from sympy.combinatorics import Permutation, PermutationGroup
        from sympy.combinatorics.util import _distribute_gens_by_base, _orbits_transversals_from_bsgs

        self.goal = np.asarray(goal, dtype=np.int64)
        if len(set(self.goal.tolist())) != len(self.goal):
            raise ValueError("the goal points are not distinct")
        self.node_budget = node_budget
        uniq = {np.asarray(p, dtype=np.int64).tobytes(): np.asarray(p, dtype=np.int64) for p in gens}
        self.gens = list(uniq.values())
        self.degree = int(degree if degree is not None else (len(self.gens[0]) if self.gens else int(self.goal.max()) + 1))
        start = [int(p) for p in self.goal]
        base, strong = None, None
        if len(self.gens) > 4:
            # sympy's time grows with the generators: give it a few that a fast chain says are enough, and check that they are
            few = [Permutation(p.tolist()) for p in Chain(self.gens, start).few_generators()]
            base, strong = PermutationGroup(few).schreier_sims_incremental(base=start)
            if not _all_in(self.gens, base, strong):
                base = None
        if base is None:
            perms = [Permutation(p.tolist()) for p in self.gens] or [Permutation(self.degree - 1)]
            base, strong = PermutationGroup(perms).schreier_sims_incremental(base=start)
        if [int(b) for b in base[:len(self.goal)]] != [int(p) for p in self.goal]:
            raise ValueError("the stabiliser chain does not start at the goal's points")
        distr = _distribute_gens_by_base(base, strong)
        basic_orbits, transversals = _orbits_transversals_from_bsgs(base, distr)
        self.base = [int(b) for b in base]
        self.lengths = [len(o) for o in basic_orbits]           # basic orbit lengths, every level
        self.levels = len(self.goal)
        # transversals[j][p] is an element carrying base[j] to p (as an array: arr[base[j]] == p)
        self.trans: list[dict[int, np.ndarray]] = [
            {int(p): np.asarray(u.array_form, dtype=np.int64) for p, u in transversals[j].items()}
            for j in range(self.levels)]
        self._inv: dict[tuple[int, int], np.ndarray] = {}
        self.order = math.prod(self.lengths)                    # exact |H|
        self.order_log2 = math.log2(self.order) if self.order > 0 else 0.0
        # orbits of the stabiliser of base points 0 .. l-1, for l = 0 .. levels: an element of it maps each orbit onto
        # itself, so a set it can carry the remaining goal points onto meets every orbit as often as they do
        self.orbit_id: list[np.ndarray] = []
        for level in range(self.levels + 1):
            gens_here = distr[level] if level < len(distr) else []
            self.orbit_id.append(_orbit_ids(self.degree, [np.asarray(g.array_form) for g in gens_here]))
        self._targets: dict[tuple[int, int], np.ndarray] = {}

    def _counts_match(self, cur: np.ndarray, level: int, end: int) -> bool:
        key = (level, end)
        target = self._targets.get(key)
        ids = self.orbit_id[level]
        if target is None:
            # ``cur`` still holds base points 0 .. level-1 themselves (fixed: orbits of their own)
            target = np.bincount(ids[self.base[:end]], minlength=int(ids.max()) + 1)
            self._targets[key] = target
        return np.array_equal(np.bincount(ids[cur], minlength=len(target)), target)

    def _inverse(self, level: int, point: int) -> np.ndarray:
        key = (level, point)
        inv = self._inv.get(key)
        if inv is None:
            u = self.trans[level][point]
            inv = np.empty_like(u)
            inv[u] = np.arange(len(u))
            self._inv[key] = inv
        return inv

    def _sift(self, cur: np.ndarray, level: int, end: int, budget: list[int]) -> bool | None:
        """Is there an element of the stabiliser of base points 0 .. level-1 carrying base points level .. end-1,
        as a set, onto ``cur``? (The base points before ``level`` are assumed to be in place already.)"""
        if level == end:
            return True
        if not self._counts_match(cur, level, end):
            return False
        undecided = False
        here = self.trans[level]
        b = self.base[level]
        # the base point itself first (the identity): sets that are nearly the goal set are decided at once
        order = [b] if b in set(cur.tolist()) else []
        order += [int(p) for p in cur if int(p) != b]
        for p in order:
            if budget[0] <= 0:
                return None
            if p not in here:
                continue
            budget[0] -= 1
            found = self._sift(self._inverse(level, p)[cur], level + 1, end, budget)
            if found:
                return True
            undecided |= found is None
        return None if undecided else False

    def contains_points(self, pts: np.ndarray, budget: int | None = None) -> bool | None:
        """True / False: some element does / does not carry the goal set onto the set ``pts``; None: undecided."""
        pts = np.asarray(pts, dtype=np.int64)
        if len(pts) != self.levels:
            return False
        return self._sift(pts, 0, self.levels, [self.node_budget if budget is None else budget])

    def ordered_count(self, k: int | None = None) -> int:
        """|H| / |pointwise stabiliser of goal points 0 .. k-1|: the number of ordered images of those points."""
        k = self.levels if k is None else k
        return math.prod(self.lengths[:k])

    def set_factor(self, k: int | None = None, budget: int | None = None) -> int | None:
        """L: |setwise stabiliser| / |pointwise stabiliser| of goal points 0 .. k-1 (module docstring), or None."""
        k = self.levels if k is None else k
        target = self.goal[:k]
        in_target = set(target.tolist())
        per_call = self.node_budget if budget is None else budget
        total = 1
        for j in range(k):
            count = 0
            for p in self.trans[j]:
                if p not in in_target:
                    continue
                if p == self.base[j]:
                    count += 1                                  # the identity
                    continue
                found = self._sift(self._inverse(j, p)[target], j + 1, k, [per_call])
                if found is None:
                    return None
                count += bool(found)
            total *= count
        return total

    def orbit_size(self, k: int | None = None, budget: int | None = None) -> int | None:
        """How many sets the goal set (its first k points) is carried to: |H| / |setwise stabiliser|, or None."""
        factor = self.set_factor(k, budget)
        if factor is None:
            return None
        ordered = self.ordered_count(k)
        if ordered % factor:
            raise ArithmeticError("the setwise stabiliser's index does not divide the ordered orbit: a bug")
        return ordered // factor


class ReachGroup(GoalChain):
    """The group an action set generates on a rung's points, with a stabiliser chain based at the goal."""

    def __init__(self, quotient: Quotient, extra_perms: Sequence[np.ndarray] = (), node_budget: int = 20_000) -> None:
        self.q = quotient
        self.offset = point_layout(quotient.radix)
        feats = quotient.features
        perms = [table_point_perm(feats, t, self.offset) for t in quotient.actions.tables]
        perms += [np.asarray(p, dtype=np.int64) for p in extra_perms]
        goal = state_points(quotient.goal[None, :], self.offset)[0]
        super().__init__(perms, goal, node_budget=node_budget, degree=int(self.offset[-1]))

    def contains(self, state: np.ndarray) -> bool | None:
        """True / False: the state is / is not in the goal's orbit; None: undecided within the node budget."""
        return self.contains_points(state_points(np.asarray(state)[None, :], self.offset)[0])

    def check(self, states: np.ndarray) -> ReachReport:
        res = [self.contains(s) for s in states]
        unreachable = np.array([r is False for r in res])
        unknown = np.array([r is None for r in res])
        reach = np.array([r is True for r in res])
        return ReachReport(reach, unreachable, unknown, self.order_log2)


def check_reach(quotient: Quotient, states: np.ndarray, extra_perms: Sequence[np.ndarray] = (),
                node_budget: int = 20_000, log: Callable[[str], None] | None = None) -> ReachReport:
    t0 = time.time()
    group = ReachGroup(quotient, extra_perms, node_budget=node_budget)
    report = group.check(states)
    if log is not None:
        log(f"  reach: the rung's actions generate a group of 2^{group.order_log2:.2f} on its points; "
            f"{report.summary()} ({time.time() - t0:.1f} s)")
    return report


class Bridger:
    """Bridge words applied before a rung's search: while the state is outside the set the rung's actions reach,
    apply a bridge word or its inverse (a breadth-first search over at most ``depth`` of them)."""

    def __init__(self, model, quotient: Quotient, alg, words: Sequence[Sequence[int]], depth: int = 3,
                 group: ReachGroup | None = None) -> None:
        self.q = quotient
        self.offset = point_layout(quotient.radix)
        self.group = group if group is not None else ReachGroup(quotient)
        base = [tuple(int(m) for m in w) for w in words]
        self.words = base + [alg.invert(w) for w in base]
        self.costs = [int(model.word_cost(w)) for w in self.words]
        self.perms = [table_point_perm(quotient.features, model.compile(w), self.offset) for w in self.words]
        n = len(base)
        self.inverse = list(range(n, 2 * n)) + list(range(0, n))
        self.depth = depth

    def step(self, vec: np.ndarray, a: int) -> np.ndarray:
        pts = self.perms[a][self.offset[:-1] + np.asarray(vec, dtype=np.int64)]
        slot = np.searchsorted(self.offset, pts, side="right") - 1
        out = np.empty(len(pts), dtype=np.uint8)
        out[slot] = pts - self.offset[slot]
        return out

    def plan(self, vec: np.ndarray) -> list[int] | None:
        """Indices of ``self.words`` to apply in turn, [] when the state is reachable (or cannot be decided), None
        when no sequence of at most ``depth`` bridge words reaches it."""
        frontier: list[tuple[np.ndarray, list[int]]] = [(np.asarray(vec, dtype=np.uint8), [])]
        for d in range(self.depth + 1):
            nxt = []
            for v, path in frontier:
                if self.group.contains(v) is not False:
                    return path
                if d < self.depth:
                    for a in range(len(self.words)):
                        if not (path and a == self.inverse[path[-1]]):
                            nxt.append((self.step(v, a), path + [a]))
            frontier = nxt
        return None

    def bridge(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """States after their bridge words, the cost of those words, and whether each state could be bridged
        (one that could not is returned as it was)."""
        out, cost, ok = np.array(states, copy=True), np.zeros(len(states)), np.ones(len(states), dtype=bool)
        for i, s in enumerate(states):
            plan = self.plan(s)
            if plan is None:
                ok[i] = False
                continue
            for a in plan:
                out[i] = self.step(out[i], a)
                cost[i] += self.costs[a]
        return out, cost, ok


def close_gap(ladder, index: int, states: np.ndarray, existing: Sequence[Sequence[int]] = (), candidates: int = 40,
              max_bridges: int = 4, rounds: int = 3, seed: int = 0,
              log: Callable[[str], None] | None = None) -> tuple[list, ReachReport]:
    """Bridge words to add to learned rung ``index``'s ``existing`` ones so that every one of ``states`` (as the
    earlier rungs leave them) is carried into what the rung reaches. Returns the new words (empty when the rung
    already copes) and the report of the rung with all of them: ``reachable`` means bridged, ``unreachable`` not."""
    log = log or (lambda msg: None)
    rung = ladder.rungs[index]
    q, model = rung.quotient, ladder.model
    group = rung.bridger.group if rung.bridger is not None else ReachGroup(q)
    states = np.asarray(states)

    def report_with(words: list) -> ReachReport:
        bridger = Bridger(model, q, ladder.alg, words, group=group)
        ok = np.array([bridger.plan(s) is not None for s in states])
        return ReachReport(ok, ~ok, np.zeros(len(states), dtype=bool), group.order_log2)

    chosen: list = [tuple(w) for w in existing]
    report = report_with(chosen)
    log(f"  reach: the rung's actions generate a group of 2^{group.order_log2:.2f} on its points; "
        f"{int(report.reachable.sum())} of {len(states)} states are carried into it by its {len(chosen)} bridge words")
    if not report.unreachable.any():
        return [], report
    log(f"  reach: {int(report.unreachable.sum())} of {len(states)} states are outside what rung {index} "
        f"[{rung.spec.name}] can reach: its actions generate a subgroup of what the earlier rungs leave")
    new: list = []
    for round_ in range(rounds):
        pending = states[report.unreachable]
        t0 = time.time()
        words = ladder.bridge_candidates(index, candidates, seed=seed + round_)
        log(f"  reach: {len(words)} bridging words drawn (round {round_ + 1}), "
            f"{', '.join(str(model.word_cost(w)) for w in words[:6])}{' ...' if len(words) > 6 else ''} moves "
            f"({time.time() - t0:.0f} s)")
        while len(pending) and len(chosen) < len(existing) + max_bridges and words:
            gains = []
            for w in words:
                b = Bridger(model, q, ladder.alg, chosen + [w], depth=2, group=group)
                gains.append(sum(b.plan(s) is not None for s in pending))
            best = max(range(len(words)), key=lambda i: (gains[i], -model.word_cost(words[i])))
            if gains[best] == 0:
                break
            chosen.append(tuple(words[best]))
            new.append(tuple(words[best]))
            log(f"  reach: bridge of {model.word_cost(words[best])} moves carries {gains[best]} of {len(pending)} "
                "states still outside")
            del words[best]
            report = report_with(chosen)
            pending = states[report.unreachable]
        if not report.unreachable.any() or len(chosen) >= len(existing) + max_bridges:
            break
    report = report_with(chosen)
    log(f"  reach: with {len(chosen)} bridge words: {int(report.reachable.sum())} of {len(states)} states are carried in, "
        f"{int(report.unreachable.sum())} not")
    return new, report
