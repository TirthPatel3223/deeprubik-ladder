"""Exact checks on the group: does a ladder cover every state, and is a given state a legal one?

1. The ladder certificate (``certify_ladder``)
----------------------------------------------
The acceptance test (deeprubik/ladder/acceptance.py) solves 100 random states, so it misses a gap that holds less than ~3% of the
states. This is the exact check it asks for. It proves, or refutes, that every legal state can be solved as far as
reachability goes: that each rung's actions reach every state the earlier rungs can hand to that rung.

Write G for the puzzle's group (labelled: a state is a permutation g of the points), Gamma_i for rung i's goal, and
S_i for the subgroup of states in which rungs 0 .. i-1 are at their goal (S_0 = G). Every feature is a function of
the visible state and every permutation acts on its values, so

* rung i is handed exactly the states X_i = S_i(Gamma_i): |X_i| = |S_i| / |S_(i+1)| of them;
* it can reach O_i = T_i(Gamma_i), T_i the group its actions generate (a search moves only inside that orbit, and in
  a finite group every element is a product of the actions); |O_i| is counted exactly on the rung's own points
  (``deeprubik.ladder.reach.GoalChain``: |T_i| over its setwise stabiliser, identical-looking pieces included);
* every action keeps rungs 0 .. i-1 at their goal (checked), so T_i <= S_i and O_i is a subset of X_i.

Hence prod |O_i| <= prod |X_i| = |G| / |S_(k+1)|, where S_(k+1) is the group of states with every rung at its goal.
When every feature at its goal means the puzzle is solved (checked slot by slot), S_(k+1) is the group C of
colour-preserving labellings (identical-looking pieces exchanged), and |G| / |C| is the number of visible states.

The proof is a sandwich. ``LabelChain.subgroup`` builds a subgroup K <= C from elements it finds, level by level up a
stabiliser chain of G (only *finding* an element is ever needed; a search that runs out of budget just adds nothing),
and |K| is exact (Schreier-Sims). Then

    prod |O_i|  <=  prod |X_i|  =  |G| / |C|  <=  |G| / |K|,

so prod |O_i| = |G| / |K| proves every rung complete (|O_i| = |X_i|) and K = C. When the two sides differ the ladder
is not proven; the search then measures every S_i (exact when no search ran out of budget, which a search that does
not miss an element shows: see ``subgroup``), and looks for a witness: an element of S_i whose rung-i state lies
outside O_i, i.e. a state the earlier rungs can hand rung i that no search of rung i can solve. A witness proves a
gap by itself.

Bridge words (deeprubik/ladder/reach.py) are applied before a rung's search. With them the rung reaches T'_i(Gamma_i),
T'_i = <T_i, bridges>, provided the Bridger finds a bridge for every state: it does when the words of at most
``depth`` bridges meet every left coset of T_i in T'_i, or, when T_i is normal in T'_i (an invariant such as a twist
sum or a parity), every one of the T_i-orbits they split T'_i(Gamma_i) into. Both are checked by enumerating words.

What it does not prove: that a learned rung's network and search *find* the path that exists (only the acceptance
test measures that), that they do so in time, or that the Bridger's own membership test (bounded by a node budget)
decides every state; a table rung has none of these risks.

2. Legal states (``StateCheck``)
-------------------------------
A visible state is legal when some element of G shows it: a labelling g with visible[g(p)] = colour(p) at every point
p. ``LabelChain`` decides it with a stabiliser chain of G: base point by base point it chooses where the point's label
comes from among the allowed ones, and backtracks; points that every later element fixes are compared as soon as
they are, so a wrong choice is dropped at once. A single twisted corner, or a swap the puzzle does not allow, is
refuted exactly; a state the search cannot decide within its node budget is reported as undecided.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from deeprubik.algebra.exchanges import unseen_subgroup
from deeprubik.algebra.kinds import find_kinds
from deeprubik.ladder.reach import ReachGroup, point_layout, table_point_perm

# -- the labelled group's stabiliser chain, and searches in it -------------------------------------------------------

@dataclass
class Subgroup:
    gens: list[np.ndarray]           # elements found (each a labelling: point p holds label g[p])
    order: int                       # |<gens>|, exact
    unsure: int                      # searches that ran out of budget: the true subgroup may be larger
    seconds: float = 0.0

    @property
    def exact(self) -> bool:
        return self.unsure == 0


class LabelChain:
    """A stabiliser chain of the puzzle's labelled group G, whose base starts with the first point of every piece,
    and constraint searches in it. A constraint ``allowed`` is an (n, n) boolean matrix: an element g satisfies it
    when allowed[p, g[p]] at every point p (and ``leaf(g)``, when given)."""

    def __init__(self, model, structure=None, node_budget: int = 200_000) -> None:
        from sympy.combinatorics import Permutation, PermutationGroup
        from sympy.combinatorics.util import _distribute_gens_by_base, _orbits_transversals_from_bsgs

        from deeprubik.algebra.structure import analyse

        self.model = model
        self.structure = structure if structure is not None else analyse(model)
        self.node_budget = node_budget
        n = self.n = model.n
        group = PermutationGroup([Permutation([int(x) for x in g]) for g in model.gens])
        # base: the first point of every piece, orbits with the most colours first (their choices are forced)
        prefix: list[int] = []
        for orb in sorted(self.structure.orbits, key=lambda o: -o.n_colours):
            prefix += [int(orb.pieces[b, 0]) for b in range(orb.n_pieces)]
        base, strong = group.schreier_sims_incremental(base=prefix)
        distr = _distribute_gens_by_base(base, strong)
        orbits, transversals = _orbits_transversals_from_bsgs(base, distr)
        self.base = [int(b) for b in base]
        self.order = math.prod(len(o) for o in orbits)
        # per level: (image, transversal element) pairs, the identity first
        self.trans: list[list[tuple[int, np.ndarray]]] = []
        for j, b in enumerate(self.base):
            items = [(int(p), np.asarray(u.array_form, dtype=np.int64)) for p, u in transversals[j].items()]
            items.sort(key=lambda t: t[0] != b)
            self.trans.append(items)
        self.trans_of = [dict(t) for t in self.trans]
        # points that every element of the stabiliser of base points 0 .. j fixes: compared once level j is chosen
        self.settled: list[np.ndarray] = []
        seen = np.zeros(n, dtype=bool)
        ident = np.arange(n)
        root = np.all(np.asarray(model.gens) == ident, axis=0)
        self.fixed_by_all = np.flatnonzero(root)
        seen |= root
        for j in range(len(base)):
            deeper = distr[j + 1] if j + 1 < len(distr) else []
            fixed = np.ones(n, dtype=bool)
            for g in deeper:
                fixed &= np.asarray(g.array_form) == ident
            self.settled.append(np.flatnonzero(fixed & ~seen))
            seen |= fixed
        # orbits of the stabiliser of base points 0 .. j-1, j = 0 .. len(base): the rest of an element permutes each
        from deeprubik.ladder.reach import _orbit_ids

        self.orbit_id = [_orbit_ids(n, [np.asarray(g.array_form) for g in (distr[j] if j < len(distr) else [])])
                         for j in range(len(base) + 1)]

    # -- one element -------------------------------------------------------------------------------------------------
    def holds(self, g: np.ndarray) -> bool:
        """Is this permutation of the points an element of the group?"""
        rest = np.asarray(g)
        for b, trans in zip(self.base, self.trans_of):
            u = trans.get(int(rest[b]))
            if u is None:
                return False
            rest = np.argsort(u)[rest]                           # u^-1 after it: the base point is home
        return np.array_equal(rest, np.arange(self.n))

    def _sift(self, acc: np.ndarray, j: int, allowed: np.ndarray, leaf, nodes: list[int], prune=None):
        """An element acc o g' (g' in the stabiliser of base points 0 .. j-1) that satisfies the constraint, False
        when there is none, None when the node budget ran out first."""
        if j == len(self.base):
            return acc if leaf is None or leaf(acc) else False
        row = allowed[self.base[j]]
        done = self.settled[j]
        undecided = False
        for x, u in self.trans[j]:
            if not row[acc[x]]:
                continue
            if nodes[0] <= 0:
                return None
            nodes[0] -= 1
            acc2 = acc[u]
            if len(done) and not allowed[done, acc2[done]].all():
                continue
            if prune is not None and not prune(acc2, j + 1):
                continue
            found = self._sift(acc2, j + 1, allowed, leaf, nodes, prune)
            if found is None:
                undecided = True
            elif found is not False:
                return found
        return None if undecided else False

    def find(self, allowed: np.ndarray, start: int = 0, first: int | None = None, leaf=None,
             budget: int | None = None, prune=None):
        """An element of the stabiliser of base points 0 .. start-1 that satisfies the constraint (and sends base
        point ``start`` to ``first``, when given): an array, False (none exists) or None (undecided). ``prune(acc, j)``,
        when given, is a necessary condition on the element chosen so far, before level j."""
        nodes = [self.node_budget if budget is None else budget]
        ident = np.arange(self.n)
        if first is None:
            if prune is not None and not prune(ident, start):
                return False
            return self._sift(ident, start, allowed, leaf, nodes, prune)
        if not allowed[self.base[start], first]:
            return False
        u = self.trans_of[start][first]
        done = self.settled[start]
        if len(done) and not allowed[done, u[done]].all():
            return False
        if prune is not None and not prune(u, start + 1):
            return False
        return self._sift(u, start + 1, allowed, leaf, nodes, prune)

    # -- a whole subgroup --------------------------------------------------------------------------------------------
    def subgroup(self, allowed: np.ndarray, leaf=None, budget: int | None = None,
                 log: Callable[[str], None] | None = None) -> Subgroup:
        """The subgroup of the elements that satisfy the constraint (which must define a subgroup: the states in
        which some features are at their goal), from the bottom of the chain up (Schreier-Sims by search).

        At level j, every allowed image x of base point j that the elements found so far (all of which fix base
        points 0 .. j-1) do not already reach is searched for; a found element is added and the orbit closed again.
        By induction from the bottom the elements found generate the subgroup, unless a search ran out of budget
        (``unsure``): then they generate a subgroup of it, which is all the certificate's sandwich needs."""
        t0 = time.time()
        found: list[np.ndarray] = []
        unsure = 0
        for j in reversed(range(len(self.base))):
            b = self.base[j]
            cands = [x for x, _ in self.trans[j] if x != b and allowed[b, x]]
            if not cands:
                continue
            orbit = _orbit(b, found, self.n)
            for x in cands:
                if orbit[x]:
                    continue
                g = self.find(allowed, start=j, first=x, leaf=leaf, budget=budget)
                if g is None:
                    unsure += 1
                elif g is not False:
                    found.append(g)
                    orbit = _orbit(b, found, self.n)
        order = _order(found, self.n)
        if log is not None:
            log(f"    subgroup: {len(found)} elements found, order 2^{math.log2(order):.2f}"
                + (f", {unsure} searches out of budget" if unsure else ", exact") + f" ({time.time() - t0:.1f} s)")
        return Subgroup(found, order, unsure, time.time() - t0)


def _orbit(b: int, gens: Sequence[np.ndarray], n: int) -> np.ndarray:
    seen = np.zeros(n, dtype=bool)
    seen[b] = True
    frontier = np.array([b])
    while len(frontier) and gens:
        nxt = np.unique(np.concatenate([g[frontier] for g in gens]))
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        frontier = nxt
    return seen


def _order(gens: Sequence[np.ndarray], n: int) -> int:
    from sympy.combinatorics import Permutation, PermutationGroup

    if not gens:
        return 1
    uniq = {g.tobytes(): g for g in gens}
    return int(PermutationGroup([Permutation(g.tolist()) for g in uniq.values()]).order())


def feature_constraint(n: int, features: Sequence) -> tuple[np.ndarray, Callable | None]:
    """The constraint "these features are at their goal": every slot's first point holds a content of the goal class;
    counter slots (deeprubik/ladder/label.py) are checked on the whole element."""
    allowed = np.ones((n, n), dtype=bool)
    counters = []
    for f in features:
        if getattr(f, "is_counter", False):
            counters.append(f)
            continue
        for s, p in enumerate(f.ref_pos):
            allowed[int(p)] &= np.asarray(f.table[s]) == int(f.goal[s])
    if not counters:
        return allowed, None
    return allowed, lambda g: all(int(c.compute(g[None, :])[0, 0]) == 0 for c in counters)


# -- 1. the ladder certificate ---------------------------------------------------------------------------------------

@dataclass
class RungCertificate:
    index: int
    name: str
    mode: str
    slots: int
    points: int
    handed: int | None               # |X_i|: states the earlier rungs can hand this rung (None: not known exactly)
    reached: int | None              # |O_i|: states its actions reach (with its bridge words, when it has any)
    actions_reached: int | None      # its actions alone
    group_log2: float                # log2 |T_i| on the rung's points
    actions_keep_earlier: bool       # every action (and bridge word) leaves rungs 0 .. i-1 at their goal
    bridges: int = 0
    bridges_cover: bool | None = None  # the Bridger finds a bridge for every state (None: no bridges)
    table_states: int | None = None    # a table rung: its table's size, which must equal ``actions_reached``
    witness: list[int] | None = None   # a visible state the earlier rungs can leave that this rung cannot solve
    notes: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if not self.actions_keep_earlier:
            return "BROKEN"              # an action undoes an earlier rung: the argument does not apply
        if self.table_states is not None and self.actions_reached is not None and self.table_states != self.actions_reached:
            return "BROKEN"
        if self.witness is not None or self.bridges_cover is False:
            return "GAP"
        if self.handed is None or self.reached is None:
            return "UNDECIDED"
        return "COMPLETE" if self.reached == self.handed else "GAP"

    @property
    def gap_fraction(self) -> float | None:
        if self.handed is None or self.reached is None:
            return None
        return 1.0 - self.reached / self.handed

    def row(self) -> dict:
        out = dict(self.__dict__)
        for k in ("handed", "reached", "actions_reached", "table_states"):
            if out[k] is not None:
                out[k] = str(out[k])                 # exact integers, too large for JSON numbers
        out["handed_log10"] = None if self.handed is None else round(math.log10(self.handed), 3)
        out["reached_log10"] = None if self.reached is None else round(math.log10(self.reached), 3)
        out["verdict"] = self.verdict
        out["gap_fraction"] = self.gap_fraction
        return out


@dataclass
class LadderCertificate:
    rungs: list[RungCertificate]
    group_order: int                 # |G|, labelled
    colour_subgroup: Subgroup        # K <= C: colour-preserving labellings found
    visible_bound: int               # |G| / |K| >= the number of visible states
    reached_product: int | None      # prod |O_i|
    goal_means_solved: bool
    unsolved_at_goal: list[str]      # what can still differ when every feature is at its goal
    seconds: float

    @property
    def proven(self) -> bool:
        """prod |O_i| = |G| / |K|: every rung reaches everything it can be handed."""
        return self.goal_means_solved and self.reached_product == self.visible_bound

    @property
    def visible_states(self) -> int | None:
        """The number of visible states, when it is known exactly."""
        if self.proven or (self.goal_means_solved and self.colour_subgroup.exact):
            return self.visible_bound
        return None

    @property
    def verdict(self) -> str:
        verdicts = [r.verdict for r in self.rungs]
        if "BROKEN" in verdicts:
            return "BROKEN"
        if not self.goal_means_solved:
            return "INCOMPLETE_GOAL"
        if "GAP" in verdicts:
            return "GAP"
        if self.proven and all(v == "COMPLETE" for v in verdicts):
            return "COMPLETE"
        if self.colour_subgroup.exact and self.reached_product is not None and self.reached_product < self.visible_bound:
            return "GAP"                 # the states are counted exactly and the rungs reach fewer of them
        return "UNDECIDED"

    def as_json(self) -> dict:
        vs = self.visible_states
        return {"verdict": self.verdict, "proven": self.proven,
                "visible_states": None if vs is None else str(vs),
                "visible_states_log10": None if vs is None else round(math.log10(vs), 3),
                "visible_bound": str(self.visible_bound), "reached_product": None if self.reached_product is None
                else str(self.reached_product), "group_order_log2": round(math.log2(self.group_order), 3),
                "colour_subgroup": {"order_log2": round(math.log2(self.colour_subgroup.order), 3),
                                    "generators": len(self.colour_subgroup.gens), "unsure": self.colour_subgroup.unsure},
                "goal_means_solved": self.goal_means_solved, "unsolved_at_goal": self.unsolved_at_goal,
                "seconds": round(self.seconds, 1), "rungs": [r.row() for r in self.rungs]}

    def summary(self) -> str:
        lines = [f"{'rung':<24s} {'mode':<8s} {'handed (log10)':>15s} {'reached (log10)':>16s}  verdict"]
        for r in self.rungs:
            h = "?" if r.handed is None else f"{math.log10(r.handed):.3f}"
            o = "?" if r.reached is None else f"{math.log10(r.reached):.3f}"
            extra = ""
            if r.verdict == "GAP" and r.handed is not None and r.reached:
                k = r.handed // r.reached if r.handed % r.reached == 0 else None
                extra = f"  ({k if k else '?'} cosets, {100 * r.gap_fraction:.2f}% unreachable)"
            if r.witness is not None:
                extra += "  [witness found]"
            lines.append(f"{r.index:>2d} {r.name:<21s} {r.mode:<8s} {h:>15s} {o:>16s}  {r.verdict}{extra}")
            for note in r.notes:
                lines.append(f"     note: {note}")
        vs = self.visible_states
        lines.append("visible states of the puzzle: " + ("?" if vs is None else f"10^{math.log10(vs):.3f} ({vs:,})"))
        if self.reached_product is not None:
            lines.append(f"product of the rungs' reach: 10^{math.log10(self.reached_product):.3f}; bound |G|/|K|: "
                         f"10^{math.log10(self.visible_bound):.3f}" + ("  (equal: proven)" if self.proven else ""))
        lines.append("every feature at its goal means solved: " + ("yes" if self.goal_means_solved else
                                                                     "NO: " + "; ".join(self.unsolved_at_goal[:5])))
        lines.append(f"verdict: {self.verdict}  ({self.seconds:.1f} s)")
        return "\n".join(lines)


def goal_means_solved(ladder) -> tuple[bool, list[str]]:
    """Does every feature at its goal value mean every slot shows its goal colours? (Checked slot by slot over every
    content the slot can hold.) Returns the answer and, if not, what can still differ.

    A piece may have stickers in several orbits, and a ladder need not watch all of them (``shared.py`` does not): where the
    check slot by slot fails, whole pieces are checked, in every place and turn they can have."""
    problems: list[str] = []
    feats = [f for r in ladder.rungs for f in r.features if not getattr(f, "is_counter", False)]
    for orb in ladder.structure.orbits:
        here = [f for f in feats if f.orbit.index == orb.index]
        for b in range(orb.n_pieces):
            goal_pattern = tuple(int(x) for x in orb.pattern[b, orb.ref_pos[b]])
            for content in orb.points:
                if orb.arrangement[b, content, 0] < 0:
                    continue
                if all(int(f.table[b, content]) == int(f.goal[b]) for f in here):
                    pattern = tuple(int(x) for x in orb.pattern[b, content])
                    if pattern != goal_pattern:
                        problems.append(f"orbit {orb.index} slot {b} can show {pattern} instead of {goal_pattern}"
                                        + ("" if here else " (no rung has a feature on this orbit)"))
                        break
    if problems and _pieces_look_solved(ladder.model, feats):
        problems = []
    return not problems, problems


def _pieces_look_solved(model, feats: Sequence) -> bool:
    """Do all stickers of the puzzle show their goal colours whenever the features are at their goals, piece by piece? That the
    stickers of a piece stay together, in one of its turns, is proven on every move; False also where it cannot be."""
    images, look = np.argsort(model.gens, axis=1), np.asarray(model.visible)
    kinds = find_kinds(images, look)
    loose = np.ones(model.n, dtype=bool)
    for kind in kinds:
        loose[kind.points] = False
        turns = {tuple(t) for t in kind.turns.tolist()}
        if tuple(range(kind.s)) not in turns or any(tuple(a[b]) not in turns for a in kind.turns for b in kind.turns):
            return False
        place, at = np.full(model.n, -1), np.full(model.n, -1)
        place[kind.slots], at[kind.slots] = np.arange(kind.n)[:, None], np.arange(kind.s)
        for g in images:                                         # every move takes a piece to one place, turned by one of them
            to = g[kind.slots]
            if (place[to] != place[to[:, :1]]).any() or (place[to[:, 0]] < 0).any():
                return False
            if not {tuple(t) for t in at[to].tolist()} <= turns:
                return False
    if (images[:, loose] != np.flatnonzero(loose)).any():        # a sticker that moves and belongs to no piece
        return False
    slot_at = []
    for f in feats:
        slots = np.full(model.n, -1)
        slots[f.orbit.ref_pos] = np.arange(f.n_slots)
        slot_at.append(slots)
    for kind in kinds:
        there = kind.slots[:, kind.turns][:, :, None, :]         # (place, turn, 1, sticker): where the sticker is
        piece = kind.slots[None, None, :, :]                     # (1, 1, piece, sticker): its home
        passes = np.ones((kind.n, kind.t, kind.n), dtype=bool)
        for f, slots in zip(feats, slot_at, strict=True):
            s = slots[there]
            passes &= ((s < 0) | (f.table[s, piece] == np.asarray(f.goal)[s])).all(axis=-1)
        if (passes & (look[there] != look[piece]).any(axis=-1)).any():
            return False
    return True


def _bridge_coverage(ladder, rung, depth: int, own: ReachGroup, orbits_needed: int | None,
                     max_words: int = 20_000) -> tuple[bool | None, str]:
    """Does the Bridger find, for every state <T, bridges> reaches, a word of at most ``depth`` bridge words (or
    inverses) that carries it into O = T(Gamma)? Returns (yes / no / undecided, how it was decided).

    Sufficient in general: the words meet every left coset w T of T in T' = <T, bridges> (a state t'(Gamma), t' in
    w T, is carried into O by w^-1, also such a word). Exact when T is normal in T' (an invariant such as a twist sum
    or a parity): the sets w(O) are then the T-orbits, all of one size, and the words must meet all
    ``orbits_needed`` = |T'(Gamma)| / |O| of them (two words meet the same one when r^-1 w (Gamma) lies in O)."""
    from sympy.combinatorics import Permutation, PermutationGroup

    q, model = rung.quotient, ladder.model
    off = point_layout(q.radix)
    act = [table_point_perm(q.features, t, off) for t in q.actions.tables]
    bridger = rung.bridger
    bperm = [table_point_perm(q.features, model.compile(w), off) for w in bridger.words]
    t_group = PermutationGroup([Permutation(p.tolist()) for p in act])
    full = PermutationGroup([Permutation(p.tolist()) for p in act + bperm])
    index = int(full.order()) // int(t_group.order())
    ident = np.arange(int(off[-1]))
    words: list[np.ndarray] = [ident]                # words of bridge words, as functions on the points
    frontier = [(ident, None)]
    for _ in range(depth):
        nxt = []
        for f, last in frontier:
            for a, p in enumerate(bperm):
                if last is not None and a == bridger.inverse[last]:
                    continue
                nxt.append((p[f], a))                # f first, then p
        words += [g for g, _ in nxt]
        frontier = nxt
        if len(words) > max_words:
            break

    def inverse(r: np.ndarray) -> np.ndarray:
        inv = np.empty_like(r)
        inv[r] = ident
        return inv

    reps: list[np.ndarray] = []                      # one element of every left coset met so far
    for g in words:
        if not any(t_group.contains(Permutation(inverse(r)[g].tolist())) for r in reps):   # r^-1 g in T: same coset
            reps.append(g)
            if len(reps) == index:
                return True, f"the bridge words meet all {index} cosets of the actions' group"
    if orbits_needed is None or not t_group.is_normal(full):
        return None, (f"the bridge words meet {len(reps)} of {index} cosets of the actions' group"
                      + ("" if orbits_needed is None else ", which is not normal in the group with the bridges"))
    met: list[np.ndarray] = []
    for g in reps:
        same = False
        for r in met:
            v = own.contains_points(inverse(r)[g][own.goal])
            if v is None:
                return None, "undecided: a membership test ran out of budget"
            if v:
                same = True
                break
        if not same:
            met.append(g)
            if len(met) == orbits_needed:
                return True, f"the bridge words reach all {orbits_needed} orbits of the actions' (normal) group"
    return False, f"the bridge words reach only {len(met)} of the {orbits_needed} orbits of the actions' (normal) group"


def count_orbit(q, max_states: int = 30_000_000, chunk: int = 100_000,
                log: Callable[[str], None] | None = None) -> int | None:
    """|O|, the states the quotient's actions reach from its goal, by breadth-first search (exact); None when there are
    more than ``max_states`` or they cannot be packed in 63 bits. Only the classes a slot can ever hold are packed
    (a closure over the actions), so slots the actions keep at their goal cost nothing."""
    S = q.n_slots
    can = [{int(g)} for g in q.goal]
    changed = True
    while changed:
        changed = False
        for a in range(q.n_actions):
            for s in range(S):
                new = {int(q.lut[a, s, c]) for c in can[int(q.src[a, s])]} - can[s]
                if new:
                    can[s] |= new
                    changed = True
    radix = [len(c) for c in can]
    total = math.prod(radix)
    if total >= 1 << 63:
        return None
    dense = np.zeros((S, q.n_classes), dtype=np.uint64)
    for s, c in enumerate(can):
        for k, v in enumerate(sorted(c)):
            dense[s, v] = k
    mult = np.ones(S, dtype=np.uint64)
    for s in range(1, S):
        mult[s] = mult[s - 1] * np.uint64(radix[s - 1])
    cols = np.arange(S)

    def key(v: np.ndarray) -> np.ndarray:
        return (dense[cols, v.astype(np.int64)] * mult).sum(axis=-1, dtype=np.uint64)

    visited = key(q.goal[None, :])
    frontier = q.goal[None, :].astype(np.uint8)
    t0 = time.time()
    while len(frontier):
        found_keys, found_vecs = [], []
        for k in range(0, len(frontier), chunk):
            nb = q.step_all(frontier[k:k + chunk]).reshape(-1, S)
            ks = key(nb)
            ks, first = np.unique(ks, return_index=True)
            pos = np.searchsorted(visited, ks)
            old = (pos < len(visited)) & (visited[np.minimum(pos, len(visited) - 1)] == ks)
            found_keys.append(ks[~old])
            found_vecs.append(nb[first[~old]])
        ks = np.concatenate(found_keys)
        vs = np.concatenate(found_vecs)
        ks, first = np.unique(ks, return_index=True)
        frontier = vs[first]
        visited = np.union1d(visited, ks)
        if len(visited) > max_states:
            return None
    if log is not None:
        log(f"    breadth-first count: {len(visited):,} states ({time.time() - t0:.1f} s)")
    return int(len(visited))


def _random_elements(gens: Sequence[np.ndarray], count: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Random products of the generators (product replacement): elements of the group they generate."""
    if not gens:
        return []
    pool = [g.copy() for g in gens] * max(1, 10 // len(gens) + 1)
    out = []
    for k in range(count + 30):
        i, j = rng.choice(len(pool), 2, replace=False)
        pool[i] = pool[i][pool[j]] if rng.random() < 0.5 else pool[j][pool[i]]
        if k >= 30:
            out.append(pool[i].copy())
    return out


def _count_exchanges(chain: LabelChain, allowed: np.ndarray, leaf: Callable | None,
                     log: Callable[[str], None]) -> Subgroup | None:
    """K when every feature at its goal means solved: the exchanges of look-alikes that the group contains, counted exactly.
    None if there are too many cases, or if a feature sees more than the colours.

    The designer finds the exchanges with the same code. A mistake in it could make K too large, and a ladder with a gap look
    complete, so every generator is tested here: it keeps every feature, and the chain of G holds it."""
    t0 = time.time()
    model = chain.model
    images = np.argsort(model.gens, axis=1).astype(np.int32)
    whole = unseen_subgroup(images, find_kinds(images, model.visible), np.asarray(model.visible, dtype=np.int64))
    if whole is None:
        return None
    gens = [np.argsort(g) for g in np.asarray(whole.gens).reshape(-1, model.n)]
    if not all(allowed[np.arange(model.n), g].all() and (leaf is None or leaf(g)) for g in gens):
        return None
    if not all(chain.holds(g) for g in gens):
        raise ArithmeticError("an exchange of look-alikes that the puzzle's group does not contain")
    log(f"  K is the exchanges of look-alikes the group contains: order 2^{math.log2(whole.order):.2f}, exact "
        f"({time.time() - t0:.1f} s)")
    return Subgroup(gens, whole.order, 0, time.time() - t0)


def certify_ladder(ladder, node_budget: int = 200_000, search_budget: int = 20_000, witness_samples: int = 200,
                   bfs_states: int = 30_000_000, log: Callable[[str], None] | None = None) -> LadderCertificate:
    """The certificate of a built ladder (module docstring). Networks are not needed: only actions, tables and
    bridge words are read. ``node_budget`` bounds each setwise question on a rung's points (when one is undecided,
    the rung's states are counted breadth-first, up to ``bfs_states``), ``search_budget`` each element search in the
    labelled group."""
    log = log or (lambda msg: None)
    t0 = time.time()
    model = ladder.model
    solved, problems = goal_means_solved(ladder)
    log("certify: every feature at its goal means solved: " + ("yes" if solved else f"NO ({problems[0]})"))

    certs: list[RungCertificate] = []
    groups: list[ReachGroup] = []
    earlier: list = []
    for i, rung in enumerate(ladder.rungs):
        t1 = time.time()
        q = rung.quotient
        notes: list[str] = []
        tables = list(rung.actions.tables)
        bridge_words = [tuple(w) for w in (rung.spec.bridge_words or [])]
        tables += [model.compile(w) for w in bridge_words]
        keep = bool(ladder._fixes(earlier, np.asarray(tables)).all()) if earlier and tables else True
        if not keep:
            notes.append("an action or bridge word changes an earlier rung's features")
        own = ReachGroup(q, node_budget=node_budget)
        actions_reached = own.orbit_size()
        if actions_reached is None:
            log(f"  rung {i}: the setwise count ran out of budget; counting its states breadth-first")
            actions_reached = count_orbit(q, max_states=bfs_states, log=log)
        reached, cover, reach_group = actions_reached, None, own
        if bridge_words and rung.bridger is not None:
            off = point_layout(q.radix)
            extra = [table_point_perm(q.features, model.compile(w), off) for w in bridge_words]
            reach_group = ReachGroup(q, extra_perms=extra, node_budget=node_budget)
            reached = reach_group.orbit_size()
            if reached is None:
                from deeprubik.ladder.quotient import ActionSet, Quotient

                both = Quotient(q.features, ActionSet.from_words(model, list(rung.actions.words) + bridge_words))
                reached = count_orbit(both, max_states=bfs_states, log=log)
            needed = None
            if reached is not None and actions_reached and reached % actions_reached == 0:
                needed = reached // actions_reached
            cover, how = _bridge_coverage(ladder, rung, rung.bridger.depth, own, needed)
            notes.append(f"words of at most {rung.bridger.depth} bridges: {how}")
        table_states = len(rung.table) if rung.table is not None else None
        if table_states is not None and actions_reached is not None and table_states != actions_reached:
            notes.append(f"the table has {table_states:,} states but the actions reach {actions_reached:,}")
        if actions_reached is None:
            notes.append("the setwise count on the rung's own points ran out of budget")
        certs.append(RungCertificate(index=i, name=rung.spec.name, mode=rung.spec.mode, slots=len(q.goal),
                                     points=int(point_layout(q.radix)[-1]), handed=None, reached=reached,
                                     actions_reached=actions_reached, group_log2=own.order_log2,
                                     actions_keep_earlier=keep, bridges=len(bridge_words), bridges_cover=cover,
                                     table_states=table_states, notes=notes))
        groups.append(reach_group)
        log(f"  rung {i} [{rung.spec.name}]: its actions reach "
            + ("?" if reached is None else f"10^{math.log10(reached):.3f}") + f" states ({time.time() - t1:.1f} s)")
        earlier = earlier + list(rung.features)      # a counter slot too: later rungs must keep its label at 0

    t1 = time.time()
    chain = LabelChain(model, ladder.structure, node_budget=search_budget)
    log(f"  |G| = 2^{math.log2(chain.order):.2f} (labelled, {len(chain.base)} base points, {time.time() - t1:.1f} s)")
    all_feats = [f for r in ladder.rungs for f in r.features]
    log("  colour-preserving subgroup K (every rung at its goal):")
    allowed, leaf = feature_constraint(model.n, all_feats)
    k_group = _count_exchanges(chain, allowed, leaf, log) if solved else None
    if k_group is None:                                          # not known to be the exchanges, or too many to go through
        k_group = chain.subgroup(allowed, leaf=leaf, log=log)
    if not solved:
        # The slot-by-slot check is sufficient, not necessary: pieces can be forced into place by the group (the
        # stickers of one cubie lying in several orbits). Decide it on the group: K is every state with all rungs at
        # their goal, and it is solved exactly when each generator preserves the colours.
        visible = np.asarray(model.visible, dtype=np.int64)
        bad = [g for g in k_group.gens if not np.array_equal(visible[g], visible)]
        if bad:
            problems = ["a state with every rung at its goal that is not solved (witness): "
                        + " ".join(str(int(x)) for x in model.labels_to_state(bad[0]))] + problems
        elif k_group.exact:
            solved, problems = True, []
            log("  every feature at its goal means solved: proved on the group (every element of K preserves colours)")
        else:
            problems = ["undecided: the search for K ran out of budget, and the slot-by-slot check fails"] + problems
    bound = chain.order // k_group.order
    product = math.prod(c.reached for c in certs) if all(c.reached is not None for c in certs) else None
    cert = LadderCertificate(rungs=certs, group_order=chain.order, colour_subgroup=k_group, visible_bound=bound,
                             reached_product=product, goal_means_solved=solved, unsolved_at_goal=problems,
                             seconds=0.0)
    if cert.proven:
        for c in certs:
            c.handed = c.reached
        log("  the rungs' reach multiplies to |G| / |K|: every rung reaches every state it can be handed")
    else:
        # locate: S_i for every rung (exact when no search ran out of budget), and witnesses
        log("  not proven by the sandwich; measuring what every rung is handed ...")
        subs: list[Subgroup | None] = [None]         # S_0 = G
        for i in range(1, len(ladder.rungs)):
            feats = [f for r in ladder.rungs[:i] for f in r.features]
            a_i, l_i = feature_constraint(model.n, feats)
            log(f"  S_{i} (rungs 0..{i - 1} at their goal):")
            subs.append(chain.subgroup(a_i, leaf=l_i, log=log))
        subs.append(k_group)
        orders = [chain.order] + [s.order for s in subs[1:]]
        exact = [True] + [s.exact for s in subs[1:]]
        rng = np.random.default_rng(0)
        for i, c in enumerate(certs):
            if exact[i] and exact[i + 1] and orders[i] % orders[i + 1] == 0:
                c.handed = orders[i] // orders[i + 1]
            if c.reached is not None and c.handed is not None and c.reached >= c.handed:
                continue
            gens = subs[i].gens if subs[i] is not None else [np.asarray(g, dtype=np.int64) for g in model.gens]
            q = ladder.rungs[i].quotient
            for g in list(gens) + _random_elements(gens, witness_samples, rng):
                if groups[i].contains(q.project(g)) is False:
                    c.witness = [int(x) for x in model.labels_to_state(g)]
                    c.notes.append("witness: a state the earlier rungs can leave (in 'witness') that this rung's "
                                   "actions cannot reach")
                    break
            log(f"  rung {i} [{c.name}]: handed " + ("?" if c.handed is None else f"10^{math.log10(c.handed):.3f}")
                + ", reached " + ("?" if c.reached is None else f"10^{math.log10(c.reached):.3f}")
                + (", witness found" if c.witness is not None else "") + f": {c.verdict}")
    cert.seconds = time.time() - t0
    return cert


# -- 2. legal states -------------------------------------------------------------------------------------------------

@dataclass
class StateVerdict:
    legal: bool | None               # None: undecided within the node budget
    reason: str
    labels: np.ndarray | None = None  # a labelling in the group that shows the state (when legal)


class StateCheck:
    """Is a visible state of a puzzle reachable from the solved state? (Module docstring, part 2.)"""

    def __init__(self, model, structure=None, node_budget: int = 1_000_000, chain: LabelChain | None = None) -> None:
        self.model = model
        self.chain = chain if chain is not None else LabelChain(model, structure, node_budget=node_budget)
        self.structure = self.chain.structure
        self.visible = np.asarray(model.visible, dtype=np.int64)

    def check(self, state: np.ndarray, budget: int | None = None) -> StateVerdict:
        model = self.model
        state = np.asarray(state)
        if state.shape != (model.puzzle.dim,):
            return StateVerdict(False, f"a state has {model.puzzle.dim} coordinates, not {state.shape[0] if state.ndim else 0}")
        try:
            self.structure.decode(state)
        except (ValueError, IndexError) as err:
            return StateVerdict(False, str(err))
        col = np.asarray(model.state_to_colours(state), dtype=np.int64)
        if sorted(col.tolist()) != sorted(self.visible.tolist()):
            return StateVerdict(False, "the state does not show the puzzle's stickers: the colour counts differ")
        fixed = self.chain.fixed_by_all
        if not np.array_equal(self.visible[fixed], col[fixed]):
            return StateVerdict(False, "a point no move changes shows another colour")
        allowed = self.visible[None, :] == col[:, None]          # allowed[p, x]: label x shows p's colour
        # the rest of the element permutes every orbit of the current stabiliser: on each, the colours its labels show
        # must already be the state's colours, as multisets
        width = int(max(self.visible.max(), col.max())) + 1
        ids = self.chain.orbit_id
        targets: dict[int, np.ndarray] = {}

        def prune(acc: np.ndarray, j: int) -> bool:
            t = targets.get(j)
            if t is None:
                t = targets[j] = np.bincount(ids[j] * width + col, minlength=(int(ids[j].max()) + 1) * width)
            return np.array_equal(np.bincount(ids[j] * width + self.visible[acc], minlength=len(t)), t)

        found = self.chain.find(allowed, budget=budget, prune=prune)
        if found is None:
            return StateVerdict(None, "undecided within the search budget")
        if found is False:
            return StateVerdict(False, "no element of the puzzle's group shows this state: it cannot be reached from "
                                       "the solved state (a parity, a twist or a swap the puzzle does not allow)")
        return StateVerdict(True, "reachable from the solved state", labels=found)
