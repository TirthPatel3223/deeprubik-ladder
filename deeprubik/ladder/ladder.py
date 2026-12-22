"""Subgroup ladders: build one rung after another, then solve by descending them.

A ladder is an ordered list of rungs. Rung i has

* features  F_i: what this rung puts right (a projection of the state);
* actions   S_i: words that keep F_0 .. F_(i-1) solved, with their costs;
* a heuristic: an exact cost table when the rung's coset space can be enumerated, or a
  trained network when it cannot (``deeprubik/heuristics``).

Building is sequential, because the actions of rung i are harvested from what came before:

1. Candidates for S_i are every known word that fixes F_0 .. F_(i-1): all such words of
   length <= 2R found by meet in the middle on a ball of radius R, plus Schreier generators
   of the previous rung's table (cheap ones as macros, random ones as witnesses that the
   candidates generate the whole stabiliser).
2. Two candidates that act identically on F_i are the same move as far as this rung is
   concerned, so only the cheapest is kept. The cheapest ``max_actions`` moves are taken,
   then more are added until they generate the same group on the rung's pieces as *all*
   candidates do. That check is what stops a rung from being silently unsolvable.
3. The rung's quotient puzzle is built and, in table mode, solved exactly.

Solving walks down the rungs. The result is a word in the primitive moves; callers replay
it on the reference simulator before trusting it.

Caching. Every file a build writes is stamped with a fingerprint (``deeprubik/utils/fingerprint.py``) of what
determined it: the puzzle's tables, the meet-in-the-middle radius and every earlier rung, then the rung's
own features and settings. A file is reused only when its stamp matches; otherwise it is renamed to
``*.stale-...`` (never deleted) and rebuilt. A learned rung's actions do not affect later rungs, so changing
its action settings leaves the later rungs' files valid. Files written before fingerprints existed carry no
stamp; they are trusted as they are, and the rungs that used them are listed in ``Ladder.legacy``.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from deeprubik.algebra.perm_model import PointModel, Word
from deeprubik.algebra.structure import Feature, Structure, restricted_perms
from deeprubik.algebra.words import WordAlgebra
from deeprubik.base.checkpoint import load_checkpoint, retire
from deeprubik.base.search import RungFailure, SearchSchedule, SearchTimeout
from deeprubik.heuristics import Heuristic, load_heuristic
from deeprubik.ladder.coset_table import CosetTable, build_table_auto, table_solve
from deeprubik.ladder.harvest import ball, collisions, schreier_elements
from deeprubik.ladder.label import CounterFeature
from deeprubik.ladder.landing import goal_factory
from deeprubik.ladder.quotient import ActionSet, Quotient
from deeprubik.ladder.reach import Bridger
from deeprubik.ladder.rung_env import RungEnv
from deeprubik.ladder.specs import RungSpec
from deeprubik.updaters.walks import match_curve, mixing_length
from deeprubik.utils.fingerprint import CACHE_VERSION, digest, feature_key, puzzle_fingerprint


@dataclass
class Rung:
    spec: RungSpec
    features: list[Feature]
    actions: ActionSet
    quotient: Quotient
    table: CosetTable | None = None
    heuristic: Heuristic | None = None   # a learned rung's network, once it is trained
    bridger: Bridger | None = None       # when the spec has bridge_words
    settlers: list[tuple[Quotient, Bridger]] = field(default_factory=list)     # later rungs' parities, put right before this
    info: dict = field(default_factory=dict)


def _signature(features: Sequence[Feature], table: np.ndarray) -> bytes:
    """How a permutation acts on the rung's feature vectors, as hashable bytes."""
    parts = []
    for f in features:
        src, lut = f.transition(table)
        parts.append(src.tobytes())
        parts.append(lut.tobytes())
    return b"".join(parts)


def feature_support(features: Sequence[Feature], table: np.ndarray) -> int:
    """How many of the rung's slots a move disturbs when it is applied at the goal."""
    n = 0
    for f in features:
        src, lut = f.transition(table)
        goal = np.asarray(f.goal).astype(np.int64)
        n += int((lut[np.arange(len(goal)), goal[src]] != goal).sum())
    return n


def _identity_signature(features: Sequence[Feature], n: int) -> bytes:
    return _signature(features, np.arange(n, dtype=np.int32))


def rung_stem(index: int, spec: RungSpec) -> str:
    """The name, without an ending, of every cache file of a rung."""
    return f"rung{index:02d}_{spec.name}"


class Ladder:
    def __init__(self, model: PointModel, structure: Structure, specs: Sequence[RungSpec],
                 mitm_radius: int = 7, log: Callable[[str], None] | None = None) -> None:
        self.model = model
        self.structure = structure
        self.specs = list(specs)
        self.mitm_radius = mitm_radius
        self.log = log if log is not None else (lambda msg: print(msg, flush=True))
        self.alg = WordAlgebra(model)
        self.rungs: list[Rung] = []
        self.legacy: list[str] = []          # rungs loaded from cache files that carry no fingerprint
        self.cache_dir: Path | None = None   # where ``build`` kept its tables and networks
        self._ball: tuple | None = None

    # -- fingerprints ------------------------------------------------------------------------------------------------
    def rung_fingerprints(self) -> list[dict]:
        """For every rung of the specification, the fingerprints of its candidate pool, its actions, its
        table (None for a learned rung) and the pool it hands to the next rung."""
        out: list[dict] = []
        pool = digest("pool0", CACHE_VERSION, puzzle_fingerprint(self.model.puzzle), self.mitm_radius)
        for i, spec in enumerate(self.specs):
            feats = [feature_key(fs) for fs in spec.features]
            actions = digest("actions", pool, i, feats, spec.max_actions, spec.max_cost, spec.check_sample,
                             spec.check_witnesses, spec.check_candidates, spec.max_bridges, spec.pool_cap)
            if spec.classes is not None or spec.action_words is not None:
                actions = digest(actions, spec.classes, spec.action_words)
            if spec.counter:
                actions = digest(actions, "counter", spec.counter)      # its network sees the slot; later rungs do not
            if spec.max_support is not None or spec.min_mixing is not None:
                # min_mixing joins the digest only when set, so a run that used max_support alone keeps its fingerprint
                actions = digest(actions, "support", spec.max_support, *([] if spec.min_mixing is None else [spec.min_mixing]))
            table = digest("table", actions, spec.max_states) if spec.mode == "table" else None
            # The next pool uses this rung's actions only through the Schreier words of its table.
            nxt = digest("pool", pool, i, feats, spec.mode, (actions, spec.schreier_cost) if spec.mode == "table" else None)
            out.append({"pool": pool, "actions": actions, "table": table, "next_pool": nxt})
            pool = nxt
        return out

    def fingerprint(self) -> str:
        """Fingerprint of the built ladder as a solver: every rung's actions and table, and how far each
        network has been trained. Two solves with equal fingerprints use the same heuristics."""
        parts = []
        for rung in self.rungs:
            fp = rung.info.get("fingerprint", {})
            h = rung.heuristic
            part = (fp.get("actions"), fp.get("table"), None if h is None else (h.update, h.itr))
            parts.append(part + (rung.spec.bridge_words,) if rung.spec.bridge_words else part)
        return digest("ladder", parts)

    # -- features ----------------------------------------------------------------------------------------------------
    def _features(self, spec: RungSpec) -> list[Feature]:
        if spec.classes is not None:
            feats = [self.structure.class_feature(fs[0], spec.classes) for fs in spec.features]
        else:
            feats = [self.structure.feature(*fs) for fs in spec.features]
        if spec.counter:
            feats.append(CounterFeature.from_json(self.structure, spec.counter))
        return feats

    def _fixes(self, features: Sequence[Feature], tables: np.ndarray) -> np.ndarray:
        """Which permutations leave the goal value of every feature unchanged."""
        ok = np.ones(len(tables), dtype=bool)
        for f in features:
            ok &= (f.compute(tables) == f.goal).all(axis=-1)
        return ok

    # -- building ----------------------------------------------------------------------------------------------------
    def _primitive_ball(self):
        if self._ball is None:
            t0 = time.time()
            prim = ActionSet.primitives(self.model)
            tables, words, _ = ball(self.model, prim, self.mitm_radius)
            self._ball = (tables, words)
            self.log(f"primitive ball of radius {self.mitm_radius}: {len(tables):,} elements ({time.time() - t0:.1f} s)")
        return self._ball

    def _walk_mixing(self, feats: list[Feature], words: list[Word]) -> int:
        """Random actions after which walks from the goal look well mixed, for these moves (with their inverses)
        on the rung's slots (deeprubik.updaters.walks.match_curve, the
        measure the trainer sizes its walks by)."""
        model = self.model
        sig = lambda w: _signature(feats, model.compile(w))  # noqa: E731
        out: list[Word] = []
        seen: dict[bytes, int] = {}
        for w in words:
            for cand in (w, self.alg.invert(w)):
                sg = sig(cand)
                if sg not in seen:
                    seen[sg] = len(out)
                    out.append(cand)
        actions = ActionSet.from_words(model, out)
        actions.inverse = np.array([seen[sig(self.alg.invert(w))] for w in out], dtype=np.int64)
        q = Quotient(feats, actions)
        return mixing_length(match_curve(RungEnv(q, "cpu"), n_walks=1024, max_len=300))

    def _support_cap(self, spec: RungSpec, feats: list[Feature], by_sig: dict[bytes, Word],
                     supports: dict[bytes, int]) -> int:
        """The loosest cap on a macro's support (slots it disturbs at the goal) whose cheapest ``max_actions``
        moves still mix the walks in at least ``spec.min_mixing`` actions. Walks that mix in 2 give a value
        network nothing to follow: it learns the last few steps and a beam search wanders in the rest. The
        cheapest moves are the most scrambling ones, so the cap takes the cheapest of the more local ones."""
        cost = self.model.word_cost
        levels = sorted(set(supports.values()))
        order = sorted(by_sig, key=lambda sg: (cost(by_sig[sg]), by_sig[sg]))

        def mixing_at(cap: int) -> int:
            words = [by_sig[sg] for sg in order if supports[sg] <= cap][:spec.max_actions]
            return self._walk_mixing(feats, words)

        lo, hi = 0, len(levels) - 1                    # the largest level index whose mixing is high enough
        best = None
        measured: dict[int, int] = {}
        while lo <= hi:
            mid = (lo + hi) // 2
            measured[levels[mid]] = mixing_at(levels[mid])
            if measured[levels[mid]] >= spec.min_mixing:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        cap = levels[best if best is not None else 0]
        self.log(f"  locality: walks need to mix in {spec.min_mixing}+ actions; support cap {cap} of "
                 f"{levels[0]}..{levels[-1]} (mixing {measured.get(cap, mixing_at(cap))}; measured "
                 f"{', '.join(f'{k}: {v}' for k, v in sorted(measured.items()))})")
        return cap

    def _select_actions(self, spec: RungSpec, feats: list[Feature], pool: list[Word]) -> ActionSet:
        """Cheapest distinct moves of the rung, completed so that they generate what the pool does."""
        model = self.model
        ident_sig = _identity_signature(feats, model.n)
        by_sig: dict[bytes, Word] = {}
        supports: dict[bytes, int] = {}
        auto_cap = spec.min_mixing is not None and spec.max_support is None and spec.mode == "learned"
        cost = model.word_cost                         # len(w) unless the puzzle's moves have costs
        pool = sorted(pool, key=cost)
        if len(pool) > spec.pool_cap:
            # The cheapest moves and the bridges are among the shortest words; the witnesses (random Schreier
            # generators) are the longest. Reading every word of a pool of millions takes many minutes.
            tail = spec.check_witnesses + spec.check_sample
            pool = pool[:spec.pool_cap] + pool[-tail:]
        for w in pool:
            if spec.max_cost is not None and cost(w) > spec.max_cost:
                break
            for cand in (w, self.alg.invert(w)):
                table = model.compile(cand)
                sig = _signature(feats, table)
                if sig != ident_sig and sig not in by_sig:
                    if spec.max_support is not None or auto_cap:
                        sup = feature_support(feats, table)
                        if spec.max_support is not None and sup > spec.max_support:
                            continue
                        supports[sig] = sup
                    by_sig[sig] = cand
        if auto_cap and by_sig:
            cap = self._support_cap(spec, feats, by_sig, supports)
            by_sig = {sg: w for sg, w in by_sig.items() if supports[sg] <= cap}
        ordered = sorted(by_sig.values(), key=lambda w: (cost(w), w))
        if not ordered:
            raise RuntimeError(f"rung {spec.name}: no candidate move changes its features")

        chosen = ordered[:spec.max_actions]
        rest = ordered[spec.max_actions:]
        # Generation check on the rung's own pieces. Every remaining candidate that the
        # chosen moves cannot already produce is added. The longest candidates are the
        # random Schreier generators, which generate the whole stabiliser with high
        # probability, so they are always tested.
        from sympy.combinatorics import Permutation, PermutationGroup

        def group_of(words: Sequence[Word]) -> "PermutationGroup":
            perms = restricted_perms(model, feats, model.compile_many(words))
            return PermutationGroup([Permutation(list(p)) for p in dict.fromkeys(perms)])

        def outside(group: "PermutationGroup", w: Word) -> bool:
            perm = restricted_perms(model, feats, model.compile(w)[None, :])[0]
            return not group.contains(Permutation(list(perm)))

        group = group_of(chosen)
        witnesses = rest[spec.check_sample:][-spec.check_witnesses:]
        added = 0
        if any(outside(group, w) for w in rest[:spec.check_sample] + witnesses):
            # The cheapest moves generate only a subgroup. One move from outside it would
            # restore generation, but then that one move is the only way between the
            # subgroup's cosets: random walks almost never take it, so a value network is
            # trained on a sliver of the rung, and a search has to find it again and again.
            # So every cheap candidate outside the subgroup is kept (up to max_bridges).
            capped = group
            capped_order = int(capped.order())
            bridges = [w for w in rest[:spec.check_candidates] if outside(capped, w)][:spec.max_bridges]
            chosen.extend(bridges)
            added += len(bridges)
            group = group_of(chosen)
            # then whatever is still missing, cheapest first
            for w in rest[:spec.check_candidates] + witnesses:
                if outside(group, w):
                    chosen.append(w)
                    added += 1
                    group = group_of(chosen)
            self.log(f"  the {spec.max_actions} cheapest moves reach only 1 / {int(group.order()) // capped_order:,} of the "
                     f"group; kept {len(bridges)} of the cheapest moves that leave that subgroup")
        order = int(group.order())
        # inverse closure (an inverse may have been cut off by the cap)
        have = {_signature(feats, model.compile(w)) for w in chosen}
        for w in list(chosen):
            inv = self.alg.invert(w)
            sig = _signature(feats, model.compile(inv))
            if sig not in have and sig != ident_sig:
                have.add(sig)
                chosen.append(inv)
        chosen.sort(key=lambda w: (cost(w), w))
        actions = ActionSet.from_words(model, chosen)
        # inverses as moves of this rung (two different words can be the same move here)
        sig_index = {_signature(feats, actions.tables[a]): a for a in range(len(actions))}
        for a in range(len(actions)):
            inv_sig = _signature(feats, model.compile(self.alg.invert(actions.words[a])))
            actions.inverse[a] = sig_index[inv_sig]
        actions.group_order = order
        self.log(f"  actions: {len(actions)} of {len(ordered)} distinct moves ({added} added for generation), "
                 f"costs {int(actions.costs.min())}..{int(actions.costs.max())}; "
                 f"group on the rung's pieces: 2^{np.log2(float(order)):.2f}")
        return actions

    def build(self, cache_dir: str | Path | None = None, upto: int | None = None) -> "Ladder":
        cache = self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        fps = self.rung_fingerprints()
        pool: list[Word] = [(m,) for m in range(self.model.num_moves)]
        fixed: list[Feature] = []                     # features of the rungs already built
        self.rungs: list[Rung] = []
        self.legacy = []
        for i, spec in enumerate(self.specs[:upto]):
            rung, pool = self._build_rung(i, spec, pool, fixed, cache, fps[i])
            fixed = fixed + rung.features
            self.rungs.append(rung)
        for rung in self.rungs:
            for s in rung.spec.settles or []:
                if s["rung"] < len(self.rungs):
                    later = self.rungs[s["rung"]]
                    plain = ActionSet.from_words(self.model, [tuple(later.spec.action_words[a]) for a in s["actions"]])
                    q = Quotient(later.features, plain, name=later.spec.name)
                    rung.settlers.append((q, Bridger(self.model, q, self.alg, [tuple(w) for w in s["words"]])))
        if cache is not None:
            for i in reversed(range(len(self.rungs))):        # the last first: a landing-aware rung needs the next one's
                self._load_network(i, cache)
        return self

    def rung_env(self, index: int, goal: str = "plain", device: str | None = None) -> RungEnv:
        """The graph rung ``index``'s network is trained on and searched in. ``goal`` is a lever string of
        ``deeprubik.factories.goal_factory``: ``plain``, or ``landing...`` (needs the next rung's network)."""
        following = self.rungs[index + 1] if index + 1 < len(self.rungs) else None
        return goal_factory.build(goal, self.rungs[index], following, device)

    def network_fingerprint(self, index: int, goal: str = "plain") -> str:
        """What a network of rung ``index`` was trained for: the rung's actions, and with a landing goal the next rung's."""
        own = self.rungs[index].info["fingerprint"]["actions"]
        if goal == "plain":
            return own
        return digest("goal", goal, own, self.rungs[index + 1].info["fingerprint"]["actions"])

    def _load_network(self, index: int, cache: Path) -> None:
        """Rung ``index``'s network from its cache file, if there is one and it was trained for this rung."""
        rung = self.rungs[index]
        if rung.spec.mode != "learned":
            return
        path = cache / f"{rung_stem(index, rung.spec)}.pt"
        if path.exists():
            data = load_checkpoint(path)
            goal, stamp = data.get("goal", "plain"), data.get("fingerprint")
            if goal != "plain" and (index + 1 >= len(self.rungs) or self.rungs[index + 1].heuristic is None):
                self.log(f"rung {index} [{rung.spec.name}]: {path.name} counts what the next rung costs, and the next rung "
                         f"has no network here: not loaded")
                return
            want = self.network_fingerprint(index, goal)
            if stamp == want or (stamp is None and rung.info["legacy"]):
                rung.heuristic = load_heuristic(self.rung_env(index, goal), data)
                rung.heuristic.fingerprint = want
                self.log(f"rung {index} [{rung.spec.name}]: loaded {path.name} ({rung.heuristic.kind}, goal {goal}, "
                         f"{rung.heuristic.update} updates)")
            else:
                self.log(f"rung {index} [{rung.spec.name}]: {path.name} was trained for other actions: set aside as "
                         f"{retire(path, stamp).name}")
        if rung.heuristic is None:
            self.log(f"rung {index} [{rung.spec.name}]: no trained network yet (python -m deeprubik train rung, or auto)")

    def _build_rung(self, i: int, spec: RungSpec, pool: list[Word], fixed: list[Feature], cache: Path | None,
                    fp: dict) -> tuple[Rung, list[Word]]:
        """Build rung i from the candidates ``pool`` (words that keep ``fixed`` solved), reusing cache files
        whose fingerprints match ``fp``. Returns the rung and the candidate pool for the next rung."""
        model = self.model
        t0 = time.time()
        feats = self._features(spec)
        self.log(f"rung {i} [{spec.name}]  features {[f.name for f in feats]}  mode {spec.mode}")
        stem = rung_stem(i, spec)
        words_file = cache / f"{stem}.json" if cache else None
        table_file = cache / f"{stem}.npz" if cache else None

        saved = json.loads(words_file.read_text()) if words_file is not None and words_file.exists() else None
        legacy = saved is not None and "fingerprint" not in saved
        stamp = (saved or {}).get("fingerprint") or {}
        actions: ActionSet | None = None
        next_pool: list[Word] | None = None
        if saved is not None and (legacy or stamp.get("actions") == fp["actions"]):
            actions = ActionSet.from_words(model, [tuple(w) for w in saved["words"]])
            actions.inverse = np.array(saved["inverse"], dtype=np.int64)
            self.log(f"  loaded {len(actions)} actions from {words_file.name}"
                     + (" (older cache file without a fingerprint: trusted as it is)" if legacy else ""))
        if saved is not None and (legacy or stamp.get("next_pool") == fp["next_pool"]):
            next_pool = [tuple(w) for w in saved["next_pool"]]
        if legacy:
            self.legacy.append(spec.name)
        if actions is None:
            if saved is not None:
                aside = retire(words_file, stamp.get("actions"))
                self.log(f"  {words_file.name} was built for other settings: set aside as {aside.name}")
                saved = None
            if spec.action_words is not None:
                actions = ActionSet.from_words(model, [tuple(w) for w in spec.action_words])
                self.log(f"  actions: the subgroup's {len(actions)} moves, costs "
                         f"{int(actions.costs.min())}..{int(actions.costs.max())}")
            else:
                # the counter slot is not a piece of the puzzle: the moves are chosen on the rung's pieces, as without it
                actions = self._select_actions(spec, [f for f in feats if not getattr(f, "is_counter", False)], pool)
            self.log(f"  (selection took {time.time() - t0:.1f} s)")

        quotient = Quotient(feats, actions, name=spec.name)
        rung = Rung(spec=spec, features=feats, actions=actions, quotient=quotient)
        if spec.bridge_words and spec.mode == "learned":
            rung.bridger = Bridger(model, quotient, self.alg, [tuple(w) for w in spec.bridge_words])
            self.log(f"  {len(spec.bridge_words)} bridge words of "
                     f"{', '.join(str(model.word_cost(tuple(w))) for w in spec.bridge_words)} moves, applied before the search")
        rung.info["fingerprint"] = dict(fp)
        rung.info["legacy"] = legacy

        if spec.mode == "table":
            table = None
            if table_file is not None and table_file.exists():
                table_stamp = CosetTable.read_fingerprint(table_file)
                if table_stamp == fp["table"] or (table_stamp is None and legacy):
                    table = CosetTable.load(table_file)
                else:
                    aside = retire(table_file, table_stamp)
                    self.log(f"  {table_file.name} was built for other actions: set aside as {aside.name}")
            if table is None:
                table = build_table_auto(quotient, max_states=spec.max_states)
                table.fingerprint = fp["table"]
                if table_file is not None and table.complete:
                    table.save(table_file)
            rung.table = table
            if not table.complete:
                raise RuntimeError(f"rung {spec.name}: more than {spec.max_states:,} cosets; split it or use mode='learned'")
            rung.info["cosets"] = len(table)
            rung.info["max_cost"] = int(table.dist.max())
            rung.info["mean_cost"] = float(table.dist.mean())
            self.log(f"  table: {len(table):,} cosets, worst {rung.info['max_cost']}, "
                     f"mean {rung.info['mean_cost']:.1f} moves")

        if next_pool is None:
            following = self.specs[i + 1:]
            if spec.action_words is not None and all(s.action_words is not None for s in following):
                next_pool = []                         # the later rungs bring their own actions: nothing to harvest
            else:
                next_pool = self._next_pool(i, spec, pool, fixed + feats, rung)
        want = {"actions": fp["actions"], "next_pool": fp["next_pool"]}
        if words_file is not None and not legacy and (saved is None or stamp != want):
            if words_file.exists():
                retire(words_file, stamp.get("actions"))
            words_file.parent.mkdir(parents=True, exist_ok=True)
            words_file.write_text(json.dumps({
                "name": spec.name, "fingerprint": {"actions": fp["actions"], "next_pool": fp["next_pool"]},
                "words": [list(w) for w in actions.words], "inverse": actions.inverse.tolist(),
                "next_pool": [list(w) for w in next_pool]}))
        rung.info["seconds"] = time.time() - t0
        self.log(f"  done in {rung.info['seconds']:.1f} s")
        return rung, next_pool

    def _next_pool(self, i: int, spec: RungSpec, pool: list[Word], fixed: list[Feature], rung: Rung) -> list[Word]:
        """Candidates for the next rung: every known word that keeps ``fixed`` solved."""
        model = self.model
        cost = model.word_cost                         # len(w) unless the puzzle's moves have costs
        found: dict[bytes, Word] = {}

        def offer(words: Sequence[Word]) -> None:
            if not len(words):
                return
            tabs = model.compile_many(words)
            ok = self._fixes(fixed, tabs)
            for w, t, good in zip(words, tabs, ok):
                if good:
                    key = t.tobytes()
                    if key not in found or cost(w) < cost(found[key]):
                        found[key] = w

        offer([w for w in pool if len(w) > 0])
        b_tables, b_words = self._primitive_ball()
        mitm = collisions(model, b_tables, b_words, fixed)
        for key16, w in mitm.items():
            key = np.frombuffer(key16, dtype=np.int16).astype(np.int32).tobytes()
            if key not in found or cost(w) < cost(found[key]):
                found[key] = w
        n_mitm = len(mitm)
        n_sch = 0
        if rung.table is not None:
            # the budget is in costs; scaled by the mean move cost it stays "about schreier_cost moves"
            budget = max(1, round(spec.schreier_cost * float(model.move_cost.mean())))
            sch = schreier_elements(model, rung.quotient, rung.table, max_cost=budget,
                                    max_count=20_000, n_random=40, seed=i)
            n_sch = len(sch)
            offer(sch)
        found.pop(model.identity().tobytes(), None)
        next_pool = sorted(found.values(), key=lambda w: (cost(w), w))
        self.log(f"  next-rung candidates: {len(next_pool):,} (meet in the middle {n_mitm:,}, Schreier {n_sch:,})")
        return next_pool

    # -- solving -----------------------------------------------------------------------------------------------------
    def descend(self, lab: np.ndarray, upto: int | None = None, beam: int | None = None,
                weight: float | None = None, deadline: float | None = None,
                schedule: SearchSchedule | None = None) -> tuple[np.ndarray, list[Word], list[int]]:
        """Solve the first ``upto`` rungs (all of them by default) of a labelled state.

        Returns the labels afterwards, the words applied and the cost spent per rung. With
        ``upto=i`` the result projected on rung i is a state exactly as the solver meets it,
        which is what a learned rung has to be tested on.
        ``beam`` and ``weight`` are for the searches of the learned rungs (None: each network's own), or
        ``schedule`` is the full list of searches they try. ``deadline`` (a ``time.time()`` value) is shared
        by all rungs. Raises ``RungFailure`` naming the rung and the reason when one cannot be solved."""
        lab = np.asarray(lab, dtype=np.int32)
        pieces: list[Word] = []
        per_rung: list[int] = []
        for rung in self.rungs[:upto]:
            q = rung.quotient
            name = rung.spec.name
            bridge_cost = 0
            for later, settler in rung.settlers:
                for a in settler.plan(later.project(lab)) or []:             # None: the later rung's own word is needed
                    lab = lab[self.model.compile(settler.words[a])]
                    pieces.append(settler.words[a])
                    bridge_cost += settler.costs[a]
            vec = q.project(lab)
            if rung.bridger is not None:
                plan = rung.bridger.plan(vec)
                if plan is None:
                    raise RungFailure(name, "outside_reach",
                                      f"rung {name}: state is outside what its actions reach, and its bridge words do not "
                                      "carry it in")
                for a in plan:
                    word = rung.bridger.words[a]
                    lab = lab[self.model.compile(word)]
                    pieces.append(word)
                    bridge_cost += rung.bridger.costs[a]
                if plan:
                    vec = q.project(lab)
            if rung.table is not None:
                acts = table_solve(q, rung.table, vec)
                if acts is None:
                    raise RungFailure(name, "outside_table",
                                      f"rung {name}: state is outside the table (its actions do not generate enough)")
            elif rung.heuristic is not None:
                try:
                    acts = rung.heuristic.solve(rung.heuristic.env.q.project(lab), width=beam, weight=weight,
                                                deadline=deadline, schedule=schedule)
                except SearchTimeout:
                    raise RungFailure(name, "timeout", f"rung {name}: out of time before a solution was found") from None
                if acts is None:
                    raise RungFailure(name, "search_exhausted", f"rung {name}: search found no solution")
            else:
                raise RuntimeError(f"rung {name} has no table and no trained heuristic")
            cost = bridge_cost
            for a in acts:
                lab = lab[rung.actions.tables[a]]
                pieces.append(rung.actions.words[a])
                cost += int(rung.actions.costs[a])
            per_rung.append(cost)
        return lab, pieces, per_rung

    def solve_labels(self, lab: np.ndarray, beam: int | None = None, weight: float | None = None,
                     deadline: float | None = None, schedule: SearchSchedule | None = None) -> tuple[Word, list[int]]:
        """Solve a labelled state. Returns the reduced primitive word (turns merged across rungs, and
        across commuting moves) and the cost spent per rung."""
        _, pieces, per_rung = self.descend(lab, beam=beam, weight=weight, deadline=deadline, schedule=schedule)
        return self.alg.simplify(self.alg.concat(*pieces)), per_rung

    def solve(self, state: np.ndarray, beam: int | None = None, weight: float | None = None,
              time_limit: float | None = None, schedule: SearchSchedule | None = None) -> tuple[Word, list[int]]:
        """Solve a visible state of the underlying GatherPuzzle, within ``time_limit`` seconds if given.
        Raises ``RungFailure`` (a ``LookupError``) naming the rung that could not be solved and why."""
        deadline = None if time_limit is None else time.time() + time_limit
        return self.solve_labels(self.structure.decode(state), beam=beam, weight=weight, deadline=deadline,
                                 schedule=schedule)

    def ready(self) -> bool:
        """True when every rung of the specification is built and has a table or a trained network."""
        return len(self.rungs) == len(self.specs) and all(r.table is not None or r.heuristic is not None for r in self.rungs)

    def bridge_candidates(self, index: int, n: int, seed: int = 0, min_depth: int = 5, max_depth: int = 14,
                          time_limit: float | None = 120.0) -> list[Word]:
        """Words that keep rungs 0 .. index-1 solved but do what the pool of candidate words never does: random
        short scrambles of the whole puzzle followed by the solution of rungs 0 .. index-1, as one word. The
        earlier rungs solve colour patterns, so which of several look-alike pieces ends up where is left to the
        path they take, and a word like this lands in any coset of the rung that the real scrambles reach. They
        are as long as the earlier rungs' solutions of a short scramble (on Skewby Copter Plus rung 6 about one in
        five changes the twist sum, the shortest of 98 cost 429 and none cost under 400; scrambles of 4 or fewer
        moves give words of 0-44 that change nothing), so the shortest of many is the one to use. Returns the simplified
        words, the shortest first."""
        puzzle = self.model.puzzle
        fixed = [f for r in self.rungs[:index] for f in r.features]
        rng = np.random.default_rng(seed)
        found: dict[bytes, Word] = {}
        failures = 0
        while len(found) < n and failures < 2 * n:
            depth = int(rng.integers(min_depth, max_depth + 1))
            scramble = rng.integers(0, puzzle.num_moves, size=depth).tolist()
            state = puzzle.apply_word(puzzle.goal, scramble)
            deadline = None if time_limit is None else time.time() + time_limit
            try:
                _, pieces, _ = self.descend(self.structure.decode(state), upto=index, deadline=deadline,
                                            schedule=SearchSchedule.standard())
            except RungFailure:
                failures += 1
                continue
            word = self.alg.simplify(self.alg.concat(tuple(scramble), *pieces))
            table = self.model.compile(word)
            if not self._fixes(fixed, table[None, :])[0] or not len(word):
                failures += 1
                continue
            found.setdefault(table.tobytes(), word)
        return sorted(found.values(), key=lambda w: (self.model.word_cost(w), w))

    def sample_rung_states(self, index: int, n: int, seed: int = 0, min_depth: int = 2000, max_depth: int = 5000,
                           time_limit: float | None = 120.0, max_failures: int | None = None,
                           quotient: Quotient | None = None) -> np.ndarray:
        """Feature vectors of rung ``index`` exactly as the solver meets them: random scrambles of the whole
        puzzle (depth uniform in min_depth..max_depth) with rungs 0 .. index-1 solved by this ladder.

        These, not random walks with the rung's own actions, are what a learned rung has to be tested on: if
        a few actions are the only link between large parts of the rung, walks stay in one part, and a
        network that solves every walk can still fail on almost every scramble. A scramble an earlier rung
        cannot solve (within ``time_limit`` seconds) is replaced by another; more than ``max_failures`` such
        scrambles (default n) raise the last ``RungFailure``. ``quotient`` gives the states with other features, such as those
        of a landing goal."""
        puzzle = self.model.puzzle
        q = quotient or self.rungs[index].quotient
        rng = np.random.default_rng(seed)
        out: list[np.ndarray] = []
        failures, limit = 0, n if max_failures is None else max_failures
        while len(out) < n:
            depth = int(rng.integers(min_depth, max_depth + 1))
            state = puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, size=depth).tolist())
            deadline = None if time_limit is None else time.time() + time_limit
            try:
                # the escalating schedule the solver and the acceptance test use: a rung that a 4,096-wide beam loses
                # on one scramble in seven is retried wider, not counted as a failed scramble
                lab, _, _ = self.descend(self.structure.decode(state), upto=index, deadline=deadline,
                                         schedule=SearchSchedule.standard())
            except RungFailure as err:
                failures += 1
                self.log(f"  sampling states for rung {index}: an earlier rung failed ({err}); drawing another scramble")
                if failures > limit:
                    raise
                continue
            out.append(q.project(lab))
        return np.stack(out) if out else np.empty((0, q.n_slots), dtype=np.uint8)
