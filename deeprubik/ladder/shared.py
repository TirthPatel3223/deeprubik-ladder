"""Ladders that puzzles share: the same families of piece, in the same order, on every puzzle.

``propose_ladder`` (deeprubik/ladder/design.py) looks for the best ladder of one puzzle, and puzzles with the same pieces come
out with different rungs. Here the rungs are given by the family template (deeprubik/ladder/families.py) and only their moves
are searched for:

1. the puzzle's kinds of piece, their families, and the rungs the template makes of them;
2. a pool of short words and what comes of them: commutators that move one kind alone, quotients of words that do the same to the
   pieces already solved, conjugates of both (deeprubik/ladder/macros.py);
3. for every rung the cheapest macros that keep the earlier rungs looking solved and disturb few of the rung's own pieces;
4. a proof that they are enough: they generate the core of the rung's pieces (group orders), and the parities and twist sums they
   leave out are either invisible, impossible, or carried by the rung's bridge words (deeprubik/algebra/parity.py).

A rung keeps earlier pieces *looking* solved: pieces that look alike may change places.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from deeprubik.algebra.exchanges import exchanges, find_units
from deeprubik.algebra.kinds import Kind, find_kinds, tied
from deeprubik.algebra.parity import Classes, Lattice
from deeprubik.algebra.perm_model import PointModel
from deeprubik.algebra.schreier import Chain, members
from deeprubik.algebra.structure import Structure
from deeprubik.ladder.coset_table import build_table
from deeprubik.ladder.families import EXCEPTIONS, TEMPLATE, RungPlan, families, plan_rungs
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.macros import Pool, WordBall, inverse_rows, pure_macros, stabiliser_words
from deeprubik.ladder.quotient import ActionSet, Quotient
from deeprubik.ladder.specs import RungSpec
from deeprubik.updaters.walks import mixing_length


@dataclass
class SharedConfig:
    first_bits: float = 64.0          # most bits of a rung on the puzzle's own moves
    macro_bits: float = 80.0          # most bits of a rung on macros
    kind_bits: float = 66.5           # a kind of pieces with more is split, in the same way wherever it comes
    table_bits: float = 23.6          # rungs up to this size are solved by an exact table
    actions: int = 160                # macros per rung to start from
    ball: int = 100_000               # words in the ball
    ball_bytes: float = 2e8           # and its size at most
    pool_bytes: float = 8e8           # macros that no rung may need any more are forgotten beyond this
    long: float = 300.0               # beyond this many moves, a ladder may take its families in another order
    exception: float = 0.75           # if that makes its solutions this many times as long, or shorter
    rare: float = 0.1                 # a class that fewer of a learned rung's macros change than this is left to bridge words
    tied_bits: float = 4.0
    exact_bits: float = 18.4          # the solutions of tables up to this size are not estimated but looked up
    settle_from: float = 3.0          # dear words for a parity are looked for earlier in the ladder if they cost more on average
    mixing: int = 40                  # random macros after which a learned rung should be mixed: most that trained took 5 to 30,
    least_mixing: int = 7             # a few 52 to 114, one that never did 151, and a rung that mixes in 2 got lost


@dataclass
class SharedRung:
    plan: RungPlan
    spec: RungSpec
    mode: str
    macros: int
    mean_cost: float
    support: float
    moves: float                      # estimated length of its solution
    complete: bool                    # proven: actions and bridges reach every state the earlier rungs leave
    proof: str = ""
    mixing: int | None = None         # random actions after which walks from the goal are mixed (learned rungs)
    parity: float = 0.0               # the part of ``moves`` that goes to its dear words for a parity


@dataclass
class SharedLadder:
    rungs: list[SharedRung]
    kinds: list[Kind]
    names: list[str]
    exact: bool                       # the puzzle's group is all the cores and their classes, so that the proofs hold
    order: str = "dear"
    notes: list[str] = field(default_factory=list)

    @property
    def specs(self) -> list[RungSpec]:
        return [r.spec for r in self.rungs]

    @property
    def complete(self) -> bool:
        return all(r.complete for r in self.rungs)

    @property
    def moves(self) -> float:
        return sum(r.moves for r in self.rungs)

    def report(self) -> dict:
        """What was designed and how sure it is, as JSON-ready data (the rungs themselves are ``specs``)."""
        return {"complete": self.complete, "group_is_known": self.exact, "order": self.order, "moves": round(self.moves, 1),
                "kinds": [k.describe() for k in self.kinds], "families": list(self.names),
                "rungs": [{"family": r.plan.family, "kinds": sorted({p.kind for p in r.plan.parts}),
                           "bits": round(r.plan.bits, 2), "mode": r.mode,
                           "actions": r.macros, "mean_cost": round(r.mean_cost, 2),
                           "support": round(r.support, 2), "moves": round(r.moves, 1),
                           "parity": round(r.parity, 1), "mixing": r.mixing, "complete": r.complete,
                           "proof": r.proof} for r in self.rungs]}


class _Designer:
    def __init__(self, model: PointModel, structure: Structure, normals: np.ndarray | None, cfg: SharedConfig, log) -> None:
        self.model, self.structure, self.cfg, self.log = model, structure, cfg, log
        self.look = np.asarray(model.visible, dtype=np.int64)
        self.images = np.argsort(model.gens, axis=1).astype(np.int32)
        self.kinds = find_kinds(self.images, self.look, normals)
        self.names, self.together = families(self.kinds, self.look, tied(self.images, self.kinds), cfg.tied_bits)
        self.classes = Classes(self.images, self.kinds)
        order = math.log2(Chain(self.images).order)
        self.exact = abs(self.classes.expected_log2(range(len(self.kinds))) - order) < 1e-4
        ball = WordBall(model.gens, model.move_cost, model.inverse, min(cfg.ball, int(cfg.ball_bytes / 2 / model.n)))
        self.pool = Pool(ball, self.kinds, self.look)
        self.pure = pure_macros(self.pool)
        self._vectors = np.empty((0, 0), dtype=np.int64)
        self.own: dict[int, np.ndarray] = {}                     # the macros of the rungs made, by kind
        self.price: dict[int, float] = {}                        # moves it takes to put one piece of a finished kind right
        self.steps: list[tuple[np.ndarray, np.ndarray]] = []     # the places of every rung made, and what it looks at
        self.starts: list[dict[int, list[int]]] = []             # ``done`` as it was before every rung
        self.pending: list[tuple[int, int, Chain, np.ndarray]] = []     # parities that are put right early (see ``settle``)
        self._units: list[dict[int, np.ndarray]] | None = None
        self.gave_up = False                                     # it has, for this rung, and found none
        self.fetching = False                                    # may ``check`` search for elements that no macro does?
        self.done: dict[int, list[int]] = {}                     # kind -> slots whose pieces are home
        self.kept = np.arange(1, len(self.pool))                 # elements that keep the solved pieces looking solved
        self.weights = np.random.default_rng(5).integers(1, 2**63, size=(model.n, int(self.look.max()) + 2), dtype=np.uint64)

    def assume(self, kinds: Sequence[Kind], price: float = 8.0) -> None:
        """Take these kinds as solved: every rung from now on keeps them. ``price``: moves to put one of their pieces back."""
        for k in kinds:
            self.done[k.index] = list(range(k.n))
            self.price[k.index] = price
        self.advance(self.points(self.done), self.seen(self.done))

    # -- what a rung sees --------------------------------------------------------------------------------------------
    def seen(self, slots: dict[int, list[int]]) -> np.ndarray:
        """The colour of every sticker, and -1 where only the pieces with homes in ``slots`` are looked at."""
        out = np.full(self.model.n, -1, dtype=np.int64)
        for k, s in slots.items():
            p = self.kinds[k].slots[s].ravel()
            out[p] = self.look[p]
        return out

    def points(self, slots: dict[int, list[int]]) -> np.ndarray:
        return np.sort(np.concatenate([self.kinds[k].slots[s].ravel() for k, s in slots.items()]
                                      or [np.empty(0, int)])).astype(int)

    def keeping(self, rows: np.ndarray) -> np.ndarray:
        """Those of ``rows`` that leave the pieces done so far looking solved."""
        p = self.points(self.done)
        if not len(p) or not len(rows):
            return rows
        ok = np.ones(len(rows), dtype=bool)
        for c in range(0, len(rows), 50_000):
            t = self.pool.tables[rows[c:c + 50_000]][:, p]
            ok[c:c + 50_000] = (self.look[t] == self.look[p]).all(axis=1)
        return rows[ok]

    def key(self, rows: np.ndarray, points: np.ndarray, seen: np.ndarray) -> np.ndarray:
        out = np.zeros(len(rows), dtype=np.uint64)
        for c in range(0, len(rows), 50_000):
            t = self.pool.tables[rows[c:c + 50_000]][:, points]
            out[c:c + 50_000] = self.weights[points, seen[t] + 1].sum(axis=1, dtype=np.uint64)
        return out

    # -- a rung ------------------------------------------------------------------------------------------------------
    def rung(self, i: int, plan: RungPlan, mergeable: bool = False) -> SharedRung:
        cfg, pool = self.cfg, self.pool
        self.gave_up = False
        target: dict[int, list[int]] = {}
        for part in plan.parts:
            target.setdefault(part.kind, []).extend(part.slots)
        open_ = {k: [s for s in range(self.kinds[k].n) if s not in set(self.done.get(k, []))] for k in target}
        self.target, self.open = target, open_
        seen = self.seen({k: target[k] + self.done.get(k, []) for k in target})
        self.goal = seen
        ends = {k: sorted(target[k] + self.done.get(k, [])) for k in target}
        reps = np.concatenate([self.kinds[k].slots[open_[k]].ravel() for k in target])
        owner = np.concatenate([np.repeat(np.arange(len(open_[k])) + 1000 * j, self.kinds[k].s) for j, k in enumerate(target)])
        starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
        need = self.needed(target, ends)
        self.starts.append({k: list(s) for k, s in self.done.items()})
        table = plan.bits <= cfg.table_bits
        got = partial_got = None
        if not self.done:
            rows = self.first_moves()
            got = self.check(rows, need, table)
            # loops of a puzzle that changes shape can be lopsided
            if got[2] and not table and self.mixing(got[0]) > cfg.mixing:
                rows = np.union1d(rows, self.candidates(0, need))
                wrong = self.wrong(rows, reps, starts, seen)
                use = wrong.any(axis=1)
                trial = self.choose(rows[use], wrong[use], plan, need, table)
                got = self.stir(got, rows[use], need)
                if trial is not None and trial[2]:
                    got = min(got, trial, key=lambda g: self.score(plan, g, reps, starts, seen))
        for effort in range(6):
            self.fetching = effort > 1 and not mergeable and not self.gave_up
            if got is not None or (effort > 1 and mergeable and not self.exact):
                break
            rows = self.candidates(effort, need)
            wrong = self.wrong(rows, reps, starts, seen)
            use = wrong.any(axis=1)
            rows, wrong = rows[use], wrong[use]
            if len(rows):
                trial = self.choose(rows, wrong, plan, need, table)
                partial_got = trial if trial is not None else partial_got
                got = trial if trial is not None and trial[2] else None
        got = got if got is not None else partial_got
        if got is None:
            raise RuntimeError(f"rung {i} ({plan.family}): no macro found that changes it and keeps the earlier rungs")
        chosen, bridges, complete, proof = got
        costs = pool.cost[chosen]
        w = self.wrong(chosen, reps, starts, seen)
        support = float(w.sum(axis=1)[w.any(axis=1)].mean())
        moves = self.moves(plan, got, reps, starts, seen)
        dear = [int(r) for r in chosen[self.dear(chosen)]] if table else list(bridges)
        plain = np.setdiff1d(chosen, dear) if table else chosen
        parity = self.dear_cost(dear, plain if table else None)
        self.last = need, plain, dear, parity
        name = plan.family.replace("/", "-") + f"-{i}"
        spec = RungSpec(name, self.features(target, ends), "table" if table else "learned", action_words=self.words(chosen),
                        bits=round(plan.bits, 2), bridge_words=[list(map(int, pool.word(b))) for b in bridges] or None)
        partial = any(len(ends[k]) < self.kinds[k].n for k in ends)
        if partial:
            spec.classes = [int(x) for x in np.where(seen >= 0, seen, -1)]
            spec.features = [(o, "coset") for o, *_ in spec.features]
        mix = None if table else self.mixing(chosen)
        for k in target:
            self.done[k] = ends[k]
            self.own[k] = np.r_[self.own.get(k, np.empty(0, dtype=np.int64)), chosen]
            self.price[k] = float(costs.mean()) / max(1.0, min(support, 3.0) - 1)
        self.advance(reps, seen)
        exact = self.table_mean(spec) if table and complete and plan.bits <= cfg.exact_bits else None
        if exact is not None:
            moves, parity = exact, 0.0
        return SharedRung(plan, spec, spec.mode, len(spec.action_words), float(costs.mean()), support, float(moves), complete,
                          proof, mix, parity)

    def table_mean(self, spec: RungSpec, actions: Sequence[int] | None = None) -> float | None:
        """Average moves of a table rung's shortest solutions with its actions (or some of them), from its exact table. None:
        its states are too wide for the table."""
        words = spec.action_words if actions is None else [spec.action_words[a] for a in actions]
        ladder = Ladder(self.model, self.structure, [spec], log=lambda text: None)
        quotient = Quotient(ladder._features(spec), ActionSet.from_words(self.model, [tuple(w) for w in words]))
        return float(build_table(quotient).dist.mean()) if quotient.packable else None

    def dear_cost(self, dear: Sequence[int], plain: np.ndarray | None = None) -> float:
        """Moves that a table's dear words, or bridge words, cost on average: those that the actions ``plain`` and the cheaper
        ones of them cannot replace are needed half the time."""
        costs = self.pool.cost[np.asarray(dear, dtype=int)]
        if plain is None:
            return 0.5 * float(costs.sum())
        points = self.points(self.open)
        rows, total = np.asarray(plain), 0.0
        for a in np.argsort(costs, kind="stable"):
            if not members(Chain(self.restricted(rows, points)), self.restricted(np.array([dear[a]]), points))[0]:
                rows, total = np.r_[rows, dear[a]], total + 0.5 * float(costs[a])
        return total

    def moves(self, plan: RungPlan, got: tuple, reps: np.ndarray, starts: np.ndarray, seen: np.ndarray) -> float:
        """Estimated length of the rung's solution with the actions and bridge words of ``check``'s answer; half the time a bridge
        word is not needed."""
        rows, bridges = got[0], list(got[1])
        dear = self.dear(rows) if plan.bits <= self.cfg.table_bits else np.zeros(len(rows), dtype=bool)
        extra = self.dear_cost(bridges) + self.dear_cost(rows[dear], rows[~dear])
        rows = rows[~dear]
        w = self.wrong(rows, reps, starts, seen)
        support = float(w.sum(axis=1)[w.any(axis=1)].mean())
        return self.length(plan, self.target, self.pool.cost[rows], support,
                           len(rows)) + extra

    def dear(self, rows: np.ndarray) -> np.ndarray:
        """Which of an exact table's actions are its dear words for a parity: those that cost far more than the others, and that
        the others cannot replace."""
        cost = self.pool.cost[rows]
        out = cost > 3 * np.median(cost)
        if out.any():
            points = self.points(self.open)
            out[out] = ~members(Chain(self.restricted(rows[~out], points)), self.restricted(rows[out], points))
        return out

    def settle(self, i: int, rungs: list["SharedRung"]) -> None:
        """Put the parity right early that rung ``i`` has dear words for. By then hardly any freedom is left; but as soon as no
        rung changes the parity any more, a state's is known, and a word that keeps only the rungs before may be very short.
        The rung keeps its own words: they are needed where this does not work, and nothing proven changes."""
        pool, cfg = self.pool, self.cfg
        need, plain, dear, old = self.last
        if not dear or old < cfg.settle_from:
            return
        points = np.sort(np.concatenate([self.kinds[k].points for k in need.rung]))
        same = Chain(self.restricted(np.asarray(plain), points))

        def changes(words: list[list[int]], chain: Chain, where: np.ndarray) -> bool:
            at = np.full(self.model.n, -1, dtype=np.int64)
            at[where] = np.arange(len(where))
            t = np.stack([self.model.compile(tuple(w)) for w in words])[:, where]
            return not members(chain, np.argsort(at[t], axis=1).astype(np.int32)).all()

        j = i
        while j > 0:
            s = rungs[j - 1].spec
            if changes([*s.action_words, *(s.bridge_words or [])], same, points):
                break
            if j < i and any(changes(e["words"], same, points) for e in rungs[j].spec.settles or []):
                break                                            # those are played after this one would be
            j -= 1
        done, steps = self.done, self.steps
        words: list[int] = []
        try:
            while j < i:
                self.done, self.steps = self.starts[j], steps[:j]
                pending = [p for p in self.pending if p[1] <= j < p[0]]
                words = self.parity_words(need, plain, dear, same, points, pending, old)
                if words:
                    break
                j += 1
        finally:
            self.done, self.steps = done, steps
        if not words:
            return
        spec = rungs[i].spec
        index = [a for a, w in enumerate(spec.action_words) if not changes([w], same, points)]
        new = 0.5 * float(sum(pool.cost[r] for r in words))
        moves = rungs[i].moves + new - old
        small = rungs[i].mode == "table" and rungs[i].complete and rungs[i].plan.bits <= cfg.exact_bits
        exact = self.table_mean(spec, index) if small else None
        if exact is not None:
            moves = new + exact
        if moves >= rungs[i].moves:
            return
        early = rungs[j].spec
        early.settles = [*(early.settles or []),
                         {"rung": i, "actions": index, "words": [list(map(int, pool.word(r))) for r in words]}]
        self.pending.append((i, j, same, points))
        rungs[i].moves, rungs[i].parity = moves, new

    def parity_words(self, need: "Need", plain: np.ndarray, dear: list[int], same: Chain, points: np.ndarray,
                     pending: list[tuple], old: float) -> list[int]:
        """Cheap elements that keep what is done and do to a parity what the elements ``dear`` do, or none."""
        pool, words = self.pool, []
        kept = [r[self.kept_here(r)] for r in np.array_split(np.argsort(pool.cost, kind="stable"), 1 + len(pool) // 50_000)]
        rows = np.concatenate(kept)[:100_000]
        rows = rows[1:] if len(rows) and pool.cost[rows[0]] == 0 else rows
        for _, _, chain, where in pending:                       # must not spoil what was put right before
            rows = rows[members(chain, self.restricted(rows, where))]
        have = Lattice(need.width, need.hidden + [list(self.class_of(int(r), need.rung)) for r in plain]) if self.exact else None
        chain = same
        for _ in range(3):
            out = rows[~members(chain, self.restricted(rows, points))] if len(rows) else rows
            if have is not None:
                out = out[:2000]
                out = out[[list(self.class_of(int(r), need.rung)) not in have for r in out]] if len(out) else out
            best = int(out[0]) if len(out) else None
            if have is not None and (best is None or pool.cost[best] > 12):
                r = self.bridge(need, have, 60, 8.0)
                if r is not None and all(members(c, self.restricted(np.array([r]), w))[0] for _, _, c, w in pending):
                    best = r if best is None or pool.cost[r] < pool.cost[best] else best
            if best is None:
                return []
            words.append(best)
            if 0.5 * sum(pool.cost[r] for r in words) > 0.8 * old:
                return []
            chain = Chain(self.restricted(np.r_[plain, words], points))
            if have is not None:
                have.add(list(self.class_of(best, need.rung)))
            if members(chain, self.restricted(np.asarray(dear), points)).all():
                return words
        return []

    def kept_here(self, rows: np.ndarray) -> np.ndarray:
        """Which of ``rows`` leave the pieces done so far looking solved."""
        p = self.points(self.done) if self.done else np.empty(0, dtype=int)
        return (self.look[self.pool.tables[rows][:, p]] == self.look[p]).all(axis=1)

    def first_moves(self) -> np.ndarray:
        """The rows of the puzzle's own moves."""
        key = self.pool.ball.hash(np.asarray(self.model.gens, dtype=np.int16))
        order = np.argsort(self.pool.key, kind="stable")
        at = np.minimum(np.searchsorted(self.pool.key[order], key), len(order) - 1)
        assert (self.pool.key[order][at] == key).all(), "a move of the puzzle is not in the ball"
        return np.unique(order[at])

    def features(self, target: dict[int, list[int]], ends: dict[int, list[int]]) -> list[tuple]:
        """Enough of every kind's orbits (a piece may have stickers in several) that a piece looks right on all of its stickers
        when it looks right on those: the orbit that rules out most wrong pieces first."""
        out = []
        for k in target:
            kind = self.kinds[k]
            shown, home = self.look[kind.slots], np.arange(kind.n)
            orbit = self.structure.orbit_of_point[kind.slots[0]]
            # wrong[i, j, a, x]: piece j in place i, turned by a, shows a wrong colour with its sticker x
            wrong = np.stack([shown[None, :, :] != shown[:, None, turn] for turn in kind.turns], axis=2)
            wrong = wrong[home].reshape(-1, kind.s)
            left = wrong[wrong.any(axis=1)]
            while len(left):
                gain = {int(o): int(left[:, orbit == o].any(axis=1).sum()) for o in np.unique(orbit)}
                best = max(gain, key=lambda o: (gain[o], -o))
                out.append((best, "full"))
                left = left[~left[:, orbit == best].any(axis=1)]
        return out

    def wrong(self, rows: np.ndarray, points: np.ndarray, starts: np.ndarray, seen: np.ndarray) -> np.ndarray:
        out = []
        for c in range(0, len(rows), 50_000):
            t = self.pool.tables[rows[c:c + 50_000]][:, points]
            out.append(np.logical_or.reduceat(seen[t] != seen[points][None], starts, axis=1))
        return np.concatenate(out) if out else np.zeros((0, len(starts)), dtype=bool)

    def candidates(self, effort: int, need: "Need") -> np.ndarray:
        """Elements that keep what is done; each effort adds dearer ones."""
        pool, target = self.pool, list(self.target)
        if effort < 2:
            done = sum(1 << k for k in self.done if k not in self.target)
            for k in target:
                if effort:
                    pool.isolate(k, done)
                own = self.keeping(np.flatnonzero(((pool.mask & done) == 0) & ((pool.mask >> k) & 1 == 1)))
                own = own[np.argsort(pool.cost[own], kind="stable")][:20_000]
                moved = self.places_moved(own, k)
                few = [own[np.argsort(pool.cost[own], kind="stable")][:20], own[np.lexsort((pool.cost[own], moved))][:20],
                       own[np.argsort(pool.cost[own] * np.maximum(moved, 3), kind="stable")][:30]]
                pure = self.keeping(self.pure.get(k, np.empty(0, int)))
                own = np.unique(np.concatenate([*few, pure[np.argsort(pool.cost[pure], kind="stable")][:30]]))
                turns = np.arange(1, min(600 if effort else 200, len(pool.ball)))
                self.kept = np.r_[self.kept, own, self.keeping(pool.conjugate(own, turns))]
                if not effort:
                    self.kept = np.r_[self.kept, self.keeping(self.spread(k, done))]
        elif effort == 2:
            for k in target:                                     # the lightest macros, from many more places
                done = sum(1 << j for j in self.done if j not in self.target)
                own = np.flatnonzero(((pool.mask & done) == 0) & ((pool.mask >> k) & 1 == 1))
                own = own[np.lexsort((pool.cost[own], self.places_moved(own, k)))][:12]
                turns = np.arange(1, min(5000, len(pool.ball)))
                self.kept = np.r_[self.kept, self.keeping(own), self.keeping(pool.conjugate(own, turns)),
                                  self.keeping(self.spread(k, done, 18, 250_000))]
        elif effort == 3:
            p = self.points(self.done)
            rows = np.arange(1, min(20_000, len(pool.ball)))
            self.kept = np.r_[self.kept, self.keeping(pool.repeat(rows, p))]
        elif effort == 4:
            few = self.kept[np.argsort(pool.cost[self.kept], kind="stable")][:150]
            a, b = np.repeat(few, len(few)), np.tile(few, len(few))
            t = np.take_along_axis(pool.tables[a], inverse_rows(pool.tables[b]).astype(np.int64), axis=1)
            self.kept = np.r_[self.kept, self.keeping(pool.add(Pool.DIVIDE, a, b, pool.cost[a] + pool.cost[b], t))]
        else:
            self.kept = np.r_[self.kept, self.made()]
        self.kept = np.unique(self.kept)
        return self.kept[np.argsort(pool.cost[self.kept], kind="stable")][:400_000]

    def spread(self, k: int, done: int, seeds: int = 6, states: int = 80_000, most_moved: int = 30) -> np.ndarray:
        """The lightest macros of a kind that leave the kinds ``done`` alone, wherever else on the puzzle they can be played."""
        pool = self.pool
        rows = np.flatnonzero(((pool.mask & done) == 0) & ((pool.mask >> k) & 1 == 1))
        if not len(rows):
            return rows
        size = np.concatenate([(pool.tables[rows[c:c + 50_000]] != np.arange(self.model.n, dtype=np.int16)).sum(axis=1)
                               for c in range(0, len(rows), 50_000)])
        rows, size = rows[size <= most_moved], size[size <= most_moved]
        if not len(rows):
            return rows
        # small ones can be followed all over the puzzle, light ones do little to the kind, cheap ones make short solutions
        moved, cost = self.places_moved(rows, k), pool.cost[rows]
        ranks = np.lexsort((cost, size)), np.lexsort((cost, moved)), np.argsort(cost * np.maximum(moved, 3), kind="stable")
        rows = rows[list(dict.fromkeys(np.stack([r[:seeds] for r in ranks], axis=1).ravel().tolist()))[:seeds]]
        allowed = np.ones((self.model.n, self.model.n), dtype=bool)
        for points, seen in self.steps:
            allowed[points] &= seen[points][:, None] == seen[None]
        return np.concatenate([pool.spread(int(r), self.first_moves(), allowed, seen_most=states) for r in rows])

    def places_moved(self, rows: np.ndarray, k: int) -> np.ndarray:
        p = self.kinds[k].slots[:, 0]
        return (self.pool.tables[rows][:, p] != p).sum(axis=1)

    def advance(self, points: np.ndarray, seen: np.ndarray) -> None:
        """The elements that keep the rung just made too: old ones that do, and quotients of two that do the same to it. The
        same for every earlier rung in its place: elements that keep all but that one, and do the same to it."""
        pool = self.pool
        pairs = int(min(40_000, self.cfg.ball_bytes / 4 / self.model.n))
        self.steps.append((np.sort(points), seen))
        new = []
        ball = np.arange(len(pool.ball))
        p = self.points(self.done)
        new.append(pool.agree([], rows=ball, key=self.key(ball, p, self.look), max_pairs=pairs))
        pairs = int(pairs / max(1.0, len(self.steps) / 6))
        if len(self.steps) > 1:
            rows = np.arange(1, len(pool))
            bad = np.asarray([self.changed(rows, q, s) for q, s in self.steps])           # (rungs, rows)
            for j, (q, s) in enumerate(self.steps):
                old = rows[~np.delete(bad, j, axis=0).any(axis=0)]
                old = old[np.argsort(pool.cost[old], kind="stable")][:60_000]
                if len(old) > 1:
                    new.append(pool.agree([], rows=old, key=self.key(old, q, s), max_pairs=pairs))
        everything = np.arange(1, len(pool))
        self.kept = self.keeping(everything)
        if pool.tables.nbytes > self.cfg.pool_bytes:
            most = int(self.cfg.pool_bytes / 4 / pool.tables.shape[1])
            cheap = self.kept[np.argsort(pool.cost[self.kept], kind="stable")][:most]
            new = pool.compact(np.concatenate([cheap, *self.own.values(),
                                               *(np.asarray(v, dtype=np.int64)[:2000] for v in self.pure.values())]))
            old = np.flatnonzero(new >= 0)
            self._vectors = self._vectors[old[old < len(self._vectors)]] if len(self._vectors) else self._vectors
            self.kept = np.unique(new[cheap])
            self.own = {k: new[v] for k, v in self.own.items()}
            self.pure = {k: new[np.asarray(v, dtype=np.int64)][:2000] for k, v in self.pure.items()}

    def changed(self, rows: np.ndarray, points: np.ndarray, seen: np.ndarray) -> np.ndarray:
        out = np.zeros(len(rows), dtype=bool)
        for c in range(0, len(rows), 50_000):
            out[c:c + 50_000] = (seen[self.pool.tables[rows[c:c + 50_000]][:, points]] != seen[points]).any(axis=1)
        return out

    # -- are they enough ---------------------------------------------------------------------------------------------
    def needed(self, target: dict[int, list[int]], ends: dict[int, list[int]]) -> "Need":
        """The classes the earlier rungs leave on the rung's kinds, with those nobody can see."""
        rung = list(target)
        before = {k: self.classes.kinds[k].hidden(self.look, s) for k, s in self.done.items()}
        for k, s in self.done.items():                           # a part that is not placed yet hides everything it does
            if len(s) < self.kinds[k].n and k not in rung:
                before[k] = before[k] + self.free(k, s)
        now = {}
        for k in rung:
            now[k] = self.classes.kinds[k].hidden(self.look, ends[k])
            if len(ends[k]) < self.kinds[k].n:
                now[k] = now[k] + self.free(k, ends[k])
        solved = [k for k in self.done if k not in rung]
        left = self.classes.left_by(solved, rung, {**before, **now})
        core = sum(self.classes.kinds[k].core_log2(len(self.open[k])) for k in rung)
        return Need(rung, left, self.classes.relations(rung), self.classes.relations(rung, now), core)

    def free(self, k: int, placed: Sequence[int]) -> list[list[int]]:
        """Classes of what the pieces of a kind that are not looked at yet can do unseen."""
        kc, rest = self.classes.kinds[k], self.kinds[k].n - len(set(placed))
        out = [[0] + v for v in kc.vector.tolist() if any(v)] if rest else []
        return out + ([[1] + [0] * (kc.width - 1)] if rest > 1 else [])

    def class_of(self, row: int, rung: Sequence[int]) -> tuple[int, ...]:
        return tuple(self.classes.of(np.argsort(self.pool.tables[row]), rung))

    def restricted(self, rows: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Elements as permutations (image form) of the rung's open places."""
        at = np.full(self.model.n, -1, dtype=np.int64)
        at[points] = np.arange(len(points))
        return np.argsort(at[self.pool.tables[rows][:, points]], axis=1).astype(np.int32)

    def covers(self, rows: np.ndarray, points: np.ndarray) -> tuple[bool, str]:
        """For a puzzle outside the theory: do the actions A reach whatever the elements do that leave every earlier piece looking
        solved? They do when those elements lie in the group of A and the invisible exchanges Y of look-alikes, and A is normal
        in it, so that it is the product A Y."""
        at = np.full(self.model.n, -1, dtype=np.int64)
        at[points] = np.arange(len(points))
        acts = self.restricted(rows, points)
        unseen = self.exchanges(points)
        base = self.points({k: list(range(self.kinds[k].n)) for k in self.done if k not in self.target})
        held = [k for k in self.target if self.done.get(k)]
        base = np.sort(np.r_[base, self.points({k: self.done[k] for k in held})]).astype(int)
        free = Chain(self.images, base=base.tolist()).stabiliser_generators(len(base)) if len(base) else self.images
        free = np.unique(at[free[:, points]], axis=0).astype(np.int32)
        hidden = self.hidden_exchanges(points)
        if hidden is None:
            return False, "earlier look-alikes: cannot be decided this way"
        free = np.concatenate([free, hidden]).astype(np.int32)
        both = Chain(np.concatenate([acts, unseen])) if len(unseen) else Chain(acts)
        own, normal = Chain(acts), True
        if members(own, free).all():
            return True, "all that is left"
        inside = members(both, free)
        for g in np.concatenate([free, unseen]):                 # g a g^-1 for every action a
            back = np.argsort(g)
            normal = normal and bool(members(own, g[acts[:, back]].astype(np.int32)).all())
        if inside.all() and normal:
            return True, "all that is left, with look-alikes exchanged"
        return False, f"{int((~inside).sum())} of {len(free)} generators of what is left are outside" if not inside.all() else \
            "not normal: cannot be decided this way"

    def fetch(self, rows: np.ndarray, points: np.ndarray, tries: int = 2000, seconds: float = 40.0) -> int | None:
        """An element that does to the rung's places what the actions ``rows`` cannot, and leaves the earlier pieces looking
        solved: one that does it, and then the earlier pieces put back by elements that do not undo it."""
        pool, own = self.pool, Chain(self.restricted(rows, points))
        calm = np.concatenate([members(own, self.restricted(c, points))
                               for c in np.array_split(np.arange(len(pool)), 1 + len(pool) // 50_000)])
        odd = np.flatnonzero(~calm)
        odd = odd[np.argsort(pool.cost[odd] + self.repair(odd), kind="stable")]
        odd = self.mendable(odd, np.flatnonzero(calm))
        few = np.argsort(self.repair(odd), kind="stable")
        turns = np.stack([np.arange(len(odd)), few], axis=1).ravel()          # the cheap ones, and those that disturb little
        odd = odd[turns[np.sort(np.unique(turns, return_index=True)[1])]]
        found, start = None, time.time()
        for r in odd[:tries]:
            if time.time() - start > seconds:
                break
            fixed = self.put_back(int(r), calm)
            if fixed is None or not len(self.keeping(np.array([fixed]))) or \
                    members(own, self.restricted(np.array([fixed]), points))[0]:
                continue
            if found is None or pool.cost[fixed] < pool.cost[found]:
                found = fixed
        return found

    def mendable(self, rows: np.ndarray, calm: np.ndarray, most: int = 4096) -> np.ndarray:
        """Those of ``rows`` after which the elements ``calm`` can make the earlier pieces look solved again."""
        pool = self.pool
        whole = {k: s for k, s in self.done.items() if len(s) == self.kinds[k].n}
        if len(whole) < len(self.done) or not whole:
            return rows
        before = self.points(whole)
        a = len(before)
        cheap = calm[np.argsort(pool.cost[calm], kind="stable")]
        group = Chain(self.restricted(cheap[:300], before))
        for part in np.array_split(cheap, 1 + len(cheap) // 50_000):          # until they make all that the calm ones make
            while len(out := part[~members(group, self.restricted(part, before))]):
                group = Chain(np.concatenate([np.asarray(group.gens), self.restricted(out[:20], before)]))
        unseen = self.exchanges(before, whole)
        todo = [group.coset(np.arange(a))]
        fine = {todo[0].tobytes()}
        while todo and len(fine) < most:
            e = todo.pop()
            for swap in unseen:
                new = group.coset(swap[e])
                if new.tobytes() not in fine:
                    fine.add(new.tobytes())
                    todo.append(new)
        if todo:
            return rows
        out = []
        for part in np.array_split(rows, 1 + len(rows) // 2000):
            back = np.argsort(self.restricted(part, before), axis=1)
            out += [r for r, b in zip(part.tolist(), back, strict=True) if group.coset(b).tobytes() in fine]
            if len(out) >= 200:
                break
        return np.asarray(out, dtype=np.int64)

    def hidden_exchanges(self, points: np.ndarray, most: int = 4096) -> np.ndarray | None:
        """What the rung's places (``points``) undergo when earlier pieces that look alike are exchanged, or turned, unseen: one
        element for every way to do that, but for those that can be done without the rung's places. None: not known."""
        partial = {k: s for k, s in self.done.items() if k in self.target or len(s) < self.kinds[k].n}
        if any(self.kinds[k].alike > 1 or self.kinds[k].visible_turns < self.kinds[k].t for k in partial):
            return None
        whole = {k: s for k, s in self.done.items() if k not in partial}
        before = self.points(whole)
        unseen = self.exchanges(before, whole) if len(before) else np.empty((0, 0), dtype=np.int32)
        if not len(unseen):
            return np.empty((0, len(points)), dtype=np.int32)
        held = self.points(partial)
        group = Chain(self.images, base=held.tolist()).stabiliser_generators(len(held)) if len(held) else self.images
        both = np.r_[before, points]
        at = np.full(self.model.n, -1, dtype=np.int64)
        at[both] = np.arange(len(both))
        group = at[group[:, both]].astype(np.int32)
        a = len(before)
        alone = Chain(group, base=range(a, len(both))).stabiliser_generators(len(points))[:, :a]
        alone, lift = Chain(alone.reshape(-1, a)), Chain(group, base=range(a))
        first = alone.coset(np.arange(a))
        seen, todo, out = {first.tobytes()}, [first], []
        while todo:
            e = todo.pop()
            for swap in unseen:
                new = alone.coset(swap[e])
                if new.tobytes() in seen:
                    continue
                if len(seen) >= most:
                    return None
                seen.add(new.tobytes())
                todo.append(new)
                g = lift.with_images(new)
                if g is not None:
                    out.append(g[a:] - a)
        return np.unique(np.asarray(out, dtype=np.int32).reshape(-1, len(points)), axis=0)

    def exchanges(self, points: np.ndarray, places: dict[int, list[int]] | None = None) -> np.ndarray:
        """What can be done on the rung's open places (or ``places``) without anybody seeing it, as permutations of ``points``
        (image form)."""
        return exchanges(self.kinds, self.units(), self.look, points, self.open if places is None else places)

    def units(self) -> list[dict[int, np.ndarray]]:
        """Kinds whose pieces always move together."""
        if self._units is None:
            self._units = find_units(self.kinds, self.images)
        return self._units

    def check(self, rows: np.ndarray, need: "Need", table: bool, more: np.ndarray | None = None):
        """Grow ``rows`` with elements of ``more`` until they generate the core and, with bridge words, all classes that are
        left."""
        pool, points = self.pool, self.points(self.open)
        more = np.empty(0, dtype=np.int64) if more is None else more[~np.isin(more, rows)]
        rows, dropped = list(rows), []
        class_of = {}

        def cls(r: int) -> tuple[int, ...]:
            if r not in class_of:
                class_of[r] = self.class_of(r, need.rung)
            return class_of[r]

        if not table and self.done and self.exact:               # classes that hardly any macro changes go to the bridge words
            base = Lattice(need.width, need.relations)
            odd = [r for r in rows if cls(r) not in base]
            if 0 < len(odd) < self.cfg.rare * len(rows):
                rows, dropped = [r for r in rows if r not in set(odd)], odd
        full = False
        rng = np.random.default_rng(0)
        for _ in range(100):
            chain = Chain(self.restricted(np.asarray(rows), points))
            have = math.log2(chain.order)
            if self.exact:
                want = need.core + need.log2_classes([cls(r) for r in rows])
                # a kind that is partly placed may do more on its open places than its classes say: swaps of placed look-alikes
                full = have > want - 1e-4
            else:
                want = math.nan
                full = len(more) == 0
            if full or not len(more):
                break
            pick = more[:6000]
            out = pick[~members(chain, self.restricted(pick, points))]
            if self.exact and not table and self.done:           # only what does not bring a rare class back
                mine = Lattice(need.width, need.relations + [list(cls(r)) for r in rows])
                same = np.asarray([r for r in out[:400] if cls(r) in mine], dtype=np.int64)
                out = same if len(same) else out
            if not len(out):
                more = more[6000:]                              # these are all in the group already
                continue
            rows += out[:4].tolist() + (rng.choice(out[4:], min(6, len(out) - 4), replace=False).tolist() if len(out) > 4 else [])
            more = more[~np.isin(more, rows)]
        if not self.exact:
            fine, text = self.covers(np.asarray(rows), points)
            for _ in range(3):
                if fine or not self.done or not full or not self.fetching or self.gave_up:
                    break
                r = self.fetch(np.asarray(rows), points)
                if r is None:
                    self.gave_up = True
                    break
                rows.append(r)
                have = math.log2(Chain(self.restricted(np.asarray(rows), points)).order)
                fine, text = self.covers(np.asarray(rows), points)
            return np.asarray(rows), [], full and fine, f"2^{have:.1f} on the rung's places; {text}"
        if not full:
            return np.asarray(rows), [], False, f"2^{have:.2f} of 2^{want:.2f} on the rung's places"
        have_classes = Lattice(need.width, need.hidden + [list(cls(r)) for r in rows])
        bridges: list[int] = []
        gap = have_classes.index // need.left.index
        if gap > 1:
            for r in [*sorted(dropped, key=lambda r: pool.cost[r]), *more[:20_000].tolist()]:
                if cls(r) not in have_classes:
                    (rows if table else bridges).append(r)
                    have_classes.add(list(cls(r)))
                    if have_classes.index == need.left.index:
                        break
            while have_classes.index > need.left.index:
                r = self.bridge(need, have_classes)
                if r is None:
                    break
                (rows if table else bridges).append(r)
                have_classes.add(list(cls(r)))
        left = have_classes.index // need.left.index
        proof = f"core 2^{need.core:.1f} generated; classes to bridge {gap}" + (f", {left} not reached" if left > 1 else "")
        return np.asarray(rows), bridges, left == 1, proof

    def vectors(self) -> np.ndarray:
        """The class of every element of the pool, on all kinds: from the moves for a word, from its parts for the others."""
        pool = self.pool
        gens = np.asarray(self.classes.vectors, dtype=np.int64)
        done = len(self._vectors)
        if not done:
            ball = pool.ball
            out = np.zeros((len(ball), gens.shape[1]), dtype=np.int64)
            for i in np.argsort(ball.cost[:len(ball)], kind="stable"):
                w = ball.word(int(i))
                out[i] = gens[list(w)].sum(axis=0) if w else 0
            self._vectors, done = out % 5040, len(ball)
        out = np.concatenate([self._vectors, np.zeros((len(pool) - done, gens.shape[1]), dtype=np.int64)])
        while done < len(pool):                                  # a batch refers to rows before it only
            a, b, op = pool.a[done:], pool.b[done:], pool.op[done:]
            second = np.where(op == Pool.REPEAT, -1, b)
            late = np.flatnonzero((op != Pool.GIVEN) & ((a >= done) | (second >= done)))
            end = done + (int(late[0]) if len(late) else len(a))
            r = slice(done, end)
            a, b, op = pool.a[r], pool.b[r], pool.op[r][:, None]
            given = pool.op[r] == Pool.GIVEN
            va, vb = out[np.where(given, 0, a)], out[np.where(given | (pool.op[r] == Pool.REPEAT), 0, b)]
            out[r] = np.select([op == x for x in (Pool.DIVIDE, Pool.COMMUTE, Pool.CONJUGATE, Pool.REPEAT, Pool.FOLLOW)],
                               [va - vb, 0 * va, va, va * b[:, None], va + vb]) % 5040
            for i in np.flatnonzero(given):
                out[done + i] = gens[list(pool.given[int(pool.a[done + i])])].sum(axis=0) % 5040
            done = end
        self._vectors = out
        return out

    def bridge(self, need: "Need", have: Lattice, tries: int = 40, seconds: float = 40.0) -> int | None:
        """An element of a class outside ``have`` that keeps the earlier rungs: an element of such a class, and then the earlier
        pieces put back as the ladder would. It exists whenever the class is one the earlier rungs leave."""
        pool = self.pool
        solved = [k for k in self.done if k not in need.rung]
        both = solved + need.rung
        head = sum(self.classes.kinds[k].width for k in solved)
        before = {k: self.classes.kinds[k].hidden(self.look, s) + (self.free(k, s) if len(s) < self.kinds[k].n else [])
                  for k, s in self.done.items()}
        quiet = Lattice(head, self.classes.relations(solved, {k: before[k] for k in solved}))
        columns = [c for k in both for c in range(self.classes.start[k], self.classes.start[k + 1])]
        names, which = np.unique(self.vectors()[:, columns], axis=0, return_inverse=True)
        good = np.asarray([v[:head].tolist() in quiet and v[head:].tolist() not in have for v in names])
        rows = np.flatnonzero(good[which.ravel()])
        if not len(rows):
            return None
        still = Lattice(quiet.width + have.width, [r + [0] * have.width for r in quiet.rows.values()] +
                        [[0] * quiet.width + r for r in have.rows.values()])
        calm = np.asarray([v.tolist() in still for v in names])[which.ravel()]     # what does not change the class back
        rows = rows[np.argsort(pool.cost[rows] + self.repair(rows), kind="stable")]
        found, start = None, time.time()
        for r in rows[:tries]:
            if time.time() - start > seconds:
                break
            fixed = self.put_back(int(r), calm)
            if fixed is None or not len(self.keeping(np.array([fixed]))) or list(self.class_of(fixed, need.rung)) in have:
                continue
            if found is None or pool.cost[fixed] < pool.cost[found]:
                found = fixed
        return found

    def made(self) -> np.ndarray:
        """Elements that keep the earlier rungs, by Schreier's lemma. Unlike commutators they do everything the earlier rungs
        leave free, also on kinds of three or four pieces and on kinds that nearly every word moves in step with others."""
        pool = self.pool
        held, points = self.points(self.done), self.points(self.open)
        at = np.full(self.model.n, -1, dtype=np.int64)
        at[points] = np.arange(len(points))
        free = Chain(self.images, base=held.tolist()).stabiliser_generators(len(held))
        order = Chain(at[free[:, points]].astype(np.int32)).order

        def enough(images: np.ndarray) -> bool:
            few = images if len(images) <= 400 else images[np.random.default_rng(0).choice(len(images), 400, replace=False)]
            return Chain(at[few[:, points]].astype(np.int32)).order == order

        found = self.keeping(stabiliser_words(pool, held, points, self.first_moves(), enough))
        if not len(found):
            return found
        best = found[np.argsort(pool.cost[found], kind="stable")][:60]
        a, b = np.repeat(best, len(best)), np.tile(best, len(best))         # their commutators move fewer places
        t = [pool.tables[x].astype(np.int64) for x in (a, b)]
        there = np.take_along_axis(t[0], t[1], 1)
        t = np.take_along_axis(np.take_along_axis(there, inverse_rows(t[0]), 1), inverse_rows(t[1]), 1)
        more = self.keeping(pool.add(Pool.COMMUTE, a, b, 2 * (pool.cost[a] + pool.cost[b]), t.astype(np.int16)))
        return np.r_[found, more, self.keeping(pool.conjugate(best[:20], np.arange(1, min(200, len(pool.ball)))))]

    def repair(self, rows: np.ndarray, kinds: Sequence[int] | None = None) -> np.ndarray:
        """About how many moves it takes to put the finished pieces back that each element disturbs."""
        out = np.zeros(len(rows))
        for k in self.done if kinds is None else kinds:
            p = self.kinds[k].slots[self.done[k]]
            for c in range(0, len(rows), 50_000):
                t = self.pool.tables[rows[c:c + 50_000]][:, p]
                out[c:c + 50_000] += self.price[k] * (self.look[t] != self.look[p]).any(axis=2).sum(axis=1)
        return out

    def put_back(self, row: int, calm: np.ndarray, beam: int = 24, most: int = 3000) -> int | None:
        """The element followed by macros that bring the pieces done so far back, kind by kind in the ladder's order: a macro may
        disturb the kinds that are put back after its own. Kinds that always move together are put back together. ``calm``: which
        elements may be used."""
        pool, order = self.pool, []
        for k in self.done:
            unit = next(u for u in self.units() if k in u)
            order += [[j for j in unit if j in self.done]] if not any(k in o for o in order) else []
        for i, group in enumerate(order):
            k, unit = group[0], next(u for u in self.units() if group[0] in u)
            places = [q for q in range(self.kinds[k].n) if all(int(unit[j][q]) in self.done[j] for j in group)]
            p = np.concatenate([self.kinds[j].slots[unit[j][places]] for j in group], axis=1)         # (m, s)
            later = [j for o in order[i + 1:] for j in o]
            if (self.look[pool.tables[row][p]] == self.look[p]).all():
                continue
            earlier, mine = sum(1 << j for o in order[:i] for j in o), sum(1 << j for j in group)
            macros = np.flatnonzero(calm & ((pool.mask[:len(calm)] & earlier) == 0) & ((pool.mask[:len(calm)] & mine) != 0))
            if not len(macros):
                return None
            macros = macros[np.argsort(pool.cost[macros], kind="stable")][:100_000]
            price = pool.cost[macros] + self.repair(macros, later)
            best = np.argsort(price, kind="stable")
            # the cheapest of those that do the same to it
            _, first = np.unique(pool.places[macros[best]][:, group], axis=0, return_index=True)
            best = best[np.sort(first)]
            light = best[np.argsort(price[best] + self.price[k] * self.places_moved(macros[best], k), kind="stable")][:most]
            best = np.union1d(best[:most], light)                # the cheapest, and the cheapest of those that move few places
            macros, price = macros[best], price[best]
            # and the rung's own, which are known to be enough
            own = np.unique(np.concatenate([self.own.get(j, np.empty(0, dtype=np.int64)) for j in group]))
            own = own[(own < len(calm))]
            own = np.setdiff1d(own[calm[own]], macros)
            macros, price = np.r_[macros, own], np.r_[price, pool.cost[own] + self.repair(own, later)]
            points = np.sort(np.concatenate([self.kinds[j].points for j in group]))
            at = np.full(self.model.n, -1)
            at[points] = np.arange(len(points))
            q, look = at[p], self.look[points]
            tables = at[pool.tables[macros][:, points]]
            worth = max(1.5 * float(np.median(price)), self.price[k])
            states, answer = [(0.0, at[pool.tables[row][points]], ())], None
            fewest, idle = len(p) + 1, 0
            for _ in range(2 * len(p) + 2):
                ready = [s for s in states if (look[s[1]][q] == look[q]).all()]
                if ready:
                    answer = min(ready, key=lambda s: s[0])
                    break
                now = min(int((look[t][q] != look[q]).any(axis=1).sum()) for _, t, _ in states)
                fewest, idle = (now, 0) if now < fewest else (fewest, idle + 1)
                if idle > 6:
                    return None
                options = []
                for j, (c, t, _) in enumerate(states):
                    after = look[t[tables[:, q.ravel()]]].reshape(len(tables), *q.shape)
                    bad = (after != look[q][None]).any(axis=2).sum(axis=1)
                    total = c + price + worth * bad
                    options += [(float(total[m]), j, int(m)) for m in np.argsort(total, kind="stable")[:beam]]
                new, seen = [], set()
                for _, j, m in sorted(options):
                    c, t, path = states[j]
                    u = t[tables[m]]
                    if u.tobytes() not in seen:
                        seen.add(u.tobytes())
                        new.append((c + float(price[m]), u, path + (int(macros[m]),)))
                    if len(new) == beam:
                        break
                states = new
            if answer is None:
                return None
            for m in answer[2]:
                row = pool.follow(row, m)
        return row

    def choose(self, rows: np.ndarray, wrong: np.ndarray, plan: RungPlan, need: "Need", table: bool):
        """Macros under a cap on the places they disturb, some of them the cheapest and the others spread over all places: what
        promises the shortest solutions, and random walks that mix neither too slowly nor at once."""
        cost, d = self.pool.cost[rows], wrong.sum(axis=1)
        n, best = wrong.shape[1], None
        reach = wrong.any(axis=0)
        for cap in sorted({3, 6, max(8, n // 3), n}):
            q = np.flatnonzero(d <= cap)
            if not len(q):
                continue
            q = q[np.lexsort((d[q], cost[q]))]
            if (reach & ~wrong[q].any(axis=0)).any():
                continue
            for share in (0.0, 0.5, 0.85) if not table else (0.0,):
                pick = self.spread_evenly(q, wrong, cost, share)
                lack = np.flatnonzero(reach & ~wrong[pick].any(axis=0))
                pick = np.unique(np.r_[pick, [q[np.argmax(wrong[q, p])] for p in lack]]).astype(int)
                est = self.length(plan, self.target, cost[pick], float(d[pick].mean()), len(pick))
                if not table:
                    mix = self.mixing(rows[pick])
                    est *= max(1.0, mix / self.cfg.mixing) * (3.0 if mix < self.cfg.least_mixing else 1.0)
                if best is None or est < best[0]:
                    best = (est, pick, q)
                if len(q) <= self.cfg.actions:
                    break
        if best is None:
            return None
        order = np.r_[best[2], np.setdiff1d(np.arange(len(rows)), best[2])]
        got = self.check(rows[best[1]], need, table, rows[order])
        return got if table or not got[2] else self.stir(got, rows, need)

    def stir(self, got: tuple, rows: np.ndarray, need: "Need", rounds: int = 12, each: int = 12) -> tuple:
        """More macros for a rung whose walks mix too slowly: those that do most, per move, to what mixes slowest. That is an
        eigenvector of the walk of one sticker over the places, large on one part of them and small on another."""
        mix = self.mixing(got[0])
        if mix <= self.cfg.mixing:
            return got
        rows = rows[np.argsort(self.pool.cost[rows], kind="stable")][:60_000]
        points = np.sort(np.concatenate([self.kinds[k].points for k in self.target]))
        n, at = len(points), np.full(self.model.n, -1, dtype=np.int64)
        at[points] = np.arange(n)
        go, price = at[self.pool.tables[rows][:, points]], self.pool.cost[rows]
        mine, best = got[0], (mix, got)
        for _ in range(rounds):
            step = np.zeros((n, n))
            for t in at[self.pool.tables[mine][:, points]]:
                step[np.arange(n), t] += 0.5 / len(mine)
                step[t, np.arange(n)] += 0.5 / len(mine)
            value, vector = np.linalg.eigh(step)
            slow = vector[:, value > 1 - 1e-9]                   # constant on every orbit: not modes of the walk
            v = vector[:, np.flatnonzero(value <= 1 - 1e-9)[-3:]]
            assert slow.shape[1] + v.shape[1] <= n
            gain = np.zeros(len(rows))
            for j in range(v.shape[1]):
                gain += ((v[go, j] - v[:, j]) ** 2).sum(axis=1)
            gain = np.where(np.isin(rows, mine), 0.0, gain / price)
            mine = np.union1d(mine, rows[np.argsort(-gain, kind="stable")[:each]])
            mix = self.mixing(mine)
            if mix < 0.9 * best[0]:
                new = self.check(mine, need, False, rows)
                if new[2]:
                    best = self.mixing(new[0]), new
            if best[0] <= self.cfg.mixing:
                break
        return best[1]

    def score(self, plan: RungPlan, got: tuple, reps: np.ndarray, starts: np.ndarray, seen: np.ndarray) -> float:
        """Estimated length, longer for walks that mix too slowly or at once: what a rung's macros are compared by."""
        mix = self.mixing(got[0])
        slow, lost = max(1.0, mix / self.cfg.mixing), 3.0 if mix < self.cfg.least_mixing else 1.0
        return self.moves(plan, got, reps, starts, seen) * slow * lost

    def spread_evenly(self, q: np.ndarray, wrong: np.ndarray, cost: np.ndarray, share: float) -> np.ndarray:
        """``cfg.actions`` of the elements ``q``, cheapest first: that ``share`` of them is chosen for the places that the others
        disturb least. The cheapest alone are often all close to each other, and walks then take very long to mix the rest."""
        most = self.cfg.actions
        if len(q) <= most or not share:
            return q[:most]
        few = np.unique(np.r_[np.arange(min(len(q), 6000)), *(np.flatnonzero(wrong[q, p])[:100] for p in range(wrong.shape[1]))])
        q = q[few.astype(int)]
        w, price = wrong[q].astype(np.float32), cost[q].astype(np.float32)
        free = np.ones(len(q), dtype=bool)
        free[:int(most * (1 - share))] = False
        count = w[~free].sum(axis=0)
        quota = most * float(w[:most].sum(axis=1).mean()) / w.shape[1]
        for _ in range(most - int((~free).sum())):
            value = np.where(free, w @ np.maximum(quota - count, 0.02 * quota), -1.0) / price
            i = int(np.argmax(value))
            free[i] = False
            count += w[i]
        return q[~free]

    def mixing(self, rows: np.ndarray, walks: int = 512, longest: int = 300) -> int:
        """Random macros after which walks from the goal are mixed, as the trainer measures it (``deeprubik.updaters.walks``)."""
        points = np.sort(np.concatenate([self.kinds[k].points for k in self.target]))
        at = np.full(self.model.n, -1, dtype=np.int64)
        at[points] = np.arange(len(points))
        moves = at[self.pool.tables[rows][:, points]]
        moves = np.concatenate([moves, inverse_rows(moves)]).astype(np.int64)
        goal = self.goal[points]
        state, rng = np.tile(goal, (walks, 1)), np.random.default_rng(0)
        curve = np.empty(longest)
        for i in range(longest):
            state = np.take_along_axis(state, moves[rng.integers(len(moves), size=walks)], axis=1)
            curve[i] = (state == goal).mean()
        return mixing_length(curve)

    def length(self, plan: RungPlan, target: dict[int, list[int]], costs: np.ndarray, support: float, actions: int) -> float:
        """Estimated moves of the rung's solution: enough macros to tell the states apart, and to put the wrong pieces right."""
        places = wrong = 0.0
        for k, homes in target.items():
            kind = self.kinds[k]
            shown = [tuple(self.look[kind.slots[h]].tolist()) for h in homes]
            count: dict[tuple, int] = {}
            for s in shown:
                count[s] = count.get(s, 0) + 1
            n = max(1, len(self.open[k]))
            wrong += sum(1 - count[s] / (n * kind.visible_turns) for s in shown)
            places += n
        steps = 1.3 * plan.bits / math.log2(max(4, actions))
        if support < places / 2:
            steps = max(steps, 1.3 * wrong / max(1.7, support - 1))
        return steps * float(costs.mean())

    def words(self, rows: Sequence[int]) -> list[list[int]]:
        """The words of the elements and of their inverses, one for each."""
        out, seen = [], set()
        for r in sorted(rows, key=lambda r: self.pool.cost[r]):
            w = self.pool.word(r)
            for x in (w, self.pool.ball.back(w)):
                key = self.model.compile(x).tobytes()
                if key not in seen:
                    seen.add(key)
                    out.append([int(m) for m in x])
        return out


@dataclass
class Need:
    """What a rung's actions have to generate."""
    rung: list[int]
    left: Lattice                     # the classes the earlier rungs leave, with the invisible ones
    relations: list[list[int]]
    hidden: list[list[int]]           # the relations and the invisible classes
    core: float

    @property
    def width(self) -> int:
        return self.left.width

    def log2_classes(self, vectors: Sequence[Sequence[int]]) -> float:
        whole = Lattice(self.width, self.relations).index
        return math.log2(whole // Lattice(self.width, self.relations + [list(v) for v in vectors]).index)


ORDERS = ("dear", "cheap", "found", "back")


def best_shared(model: PointModel, structure: Structure, normals: np.ndarray | None = None, cfg: SharedConfig | None = None,
                log: Callable[[str], None] | None = None, orders: Sequence[str] = ORDERS, gain: float = 0.9) -> SharedLadder:
    """The template's ladder in the best order of the kinds within each family. The first order is the rule, another one has to
    make the solutions ``gain`` times as long. The order of the families is the same for all puzzles but the few whose solutions
    are longer than ``cfg.long`` moves and at most ``cfg.exception`` times as long in one of ``EXCEPTIONS``."""
    cfg, log, best, seen = cfg or SharedConfig(), log or (lambda text: None), None, set()
    for order in orders:
        try:
            new = design_shared(model, structure, normals, cfg, log, order, seen=seen,
                                longest=math.inf if best is None or not best.complete else gain * best.moves)
        except RuntimeError as err:
            log(f"order {order}: {err}")
            continue
        if new is None:                                          # the same rungs as an order before, or longer
            continue
        better = best is None or (new.moves < gain * best.moves if new.complete == best.complete else new.complete)
        if better:
            best = new
    if best is None or not best.complete or best.moves > cfg.long:
        usual = best
        for name, template in EXCEPTIONS.items():
            limit = math.inf if best is None or not best.complete else min(best.moves, cfg.exception * (usual or best).moves)
            try:
                new = design_shared(model, structure, normals, cfg, log, orders[0], template, seen, limit)
            except RuntimeError as err:
                log(f"{name}: {err}")
                continue
            if new is not None and (best is None or (new.complete, -new.moves) > (best.complete, -limit)):
                best, new.order = new, name
    if best is None:
        raise RuntimeError("no order of the kinds gives a ladder")
    return best


def design_shared(model: PointModel, structure: Structure, normals: np.ndarray | None = None, cfg: SharedConfig | None = None,
                  log: Callable[[str], None] | None = None, order: str = "dear",
                  template: Sequence[str] = TEMPLATE, seen: set | None = None, longest: float = math.inf,
                  plans: list[RungPlan] | None = None, given: Callable[[Kind], bool] | None = None) -> SharedLadder | None:
    """The template's ladder for one puzzle. ``normals`` say which way every sticker's place faces (None: colours stand in).
    ``order`` of the kinds within a family: those that are dear to move alone first ("dear"), last ("cheap"), or as found. None:
    ``seen`` already has these rungs, or their solutions are longer than ``longest``. ``plans``: these rungs, not the template's.
    ``given``: the kinds that are solved before the ladder starts. It has no rungs for them, and its rungs keep them solved.

    A rung whose macros cannot do all that is left to do (a parity that the rung before settles, on puzzles that tie different
    pieces together) is solved with the rung before, if the two are not too big for one."""
    cfg, log = cfg or SharedConfig(), log or (lambda text: None)
    d = _Designer(model, structure, normals, cfg, log)
    before = [k for k in d.kinds if given is not None and given(k)]
    if before:
        d.assume(before)
    alone = [float(d.pool.cost[d.pure[k.index][0]]) if len(d.pure.get(k.index, [])) else 1e6 for k in d.kinds]
    alone = {"dear": alone, "cheap": [-x for x in alone], "found": [-k.index for k in d.kinds],
             "back": [k.index for k in d.kinds]}[order]
    plans = plans or plan_rungs([k for k in d.kinds if k.index not in d.done], d.look, d.names, d.together,
                                cfg.kind_bits if before else cfg.first_bits, cfg.macro_bits, template, alone,
                                cfg.table_bits, cfg.kind_bits)
    plan_key = tuple(tuple(sorted((p.kind, tuple(sorted(p.slots))) for p in plan.parts)) for plan in plans)
    if seen is not None:                                         # tried already?
        if plan_key in seen:
            return None
        seen.add(plan_key)
    log(f"{len(d.kinds)} kinds of piece, {len(plans)} rungs; the group is {'' if d.exact else 'NOT '}all cores and their classes")
    out = SharedLadder([], d.kinds, d.names, d.exact, order)
    for i, plan in enumerate(plans):
        size = (plans[i - 1].bits if i else math.inf) + plan.bits
        mergeable = size <= (cfg.macro_bits if i > 1 else cfg.first_bits)
        r = d.rung(i, plan, mergeable)
        out.rungs.append(r)
        d.settle(i, out.rungs)
        log(f"rung {i} {plan.family:8s} {'+'.join(map(str, sorted({p.kind for p in plan.parts})))[:12]:5s} "
            f"{plan.bits:6.1f} bits {r.mode:7s} {r.macros:3d} actions of {r.mean_cost:5.1f} moves, "
            f"{r.support:4.1f} places, about {r.moves:4.0f} moves, mixed in {r.mixing}, "
            f"{len(r.spec.bridge_words or [])} bridges, parity {r.parity:.0f}; "
            f"{'complete' if r.complete else 'GAP'}: {r.proof}")
        if not r.complete and mergeable:
            log(f"rungs {i - 1} and {i} are made one")
            last = plans[i - 1]
            family = "/".join(dict.fromkeys(last.families + plan.families))
            both = [*plans[:i - 1], RungPlan(family, last.parts + plan.parts), *plans[i + 1:]]
            return design_shared(model, structure, normals, cfg, log, order, template, seen, longest, both, given)
        if out.moves > longest:
            log(f"order {order}: longer than the best already")
            return None
    return out
