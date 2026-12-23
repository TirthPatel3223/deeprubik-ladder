"""One ladder for the cubes, and one for the dodecahedral puzzles, of every order (docs/series.md).

The wings and centres of a large puzzle come in orbits (deeprubik/puzzles/series.py) of four types, and all orbits of a type move
in the same way: under turns of the outer layers and of the one or two inner layers that they lie in. So a rung is designed once
per type, on a *part*: the orbit, and one of each sort of piece that its layers disturb. A move is written with the role of its
layer, not with its depth:

    0    the outer layer        1    the orbit's layer a        2    layer b, of an oblique orbit

At order n every orbit gets the rungs of its type, with the depths put in for the roles. The rungs' states, moves and transitions
are then the same numbers at every order, so that one network serves all of them.

Why the earlier pieces stay solved at any order. The words of a rung turn layers of roles 0, 1 and 2 only. A piece moves with the
layers its stickers' depths name, and depths outside the roles never move it. So under such words every orbit of every order moves
like one of these, which the parts hold: x(1), x(2), t(1) (and all obliques (1, other)), t(2), the obliques (1, 2) and (2, 1), the
wing of layer 1, the edges (and the wings of all other layers), the corners; and the centres of other layers only turn with their
face, which nobody sees. ``unlike`` checks this for one order.

The order of the types on a cube: centres on the diagonal, on the middle line, oblique ones, edges, corners, wings. The first
needs no macros at all: x(a) looks solved after any turn of the other layers. On a minx the middle line goes first: no layer lies
there, and the shortest words that move those centres and keep the diagonal ones take 36 moves, the other way round 8. Edges and
corners are the 3x3x3's, or the megaminx's.

Even orders. A cube without fixed centres is solved to a chosen frame, with turns of all its layers, as if it had them. It has no
edges, so its corners may be left odd, which one turn of a face puts right.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from deeprubik.algebra.perm_model import PointModel, build_point_model
from deeprubik.algebra.schreier import Chain
from deeprubik.algebra.structure import Structure, analyse
from deeprubik.ladder.shared import SharedConfig, design_shared
from deeprubik.ladder.specs import RungSpec
from deeprubik.puzzles.series import Orbit, Series, rotations
from deeprubik.updaters.walks import mixing_length
from deeprubik.utils.paths import DATA

FOLDER = DATA / "series"
# part: the order it is cut from, its layers, the orbits that are solved before, and those that it solves
PARTS: dict[str, tuple[int, tuple[int, ...], tuple[str, ...], tuple[str, ...]]] = {
    "centre-x": (5, (1, 2), (), ("x(2, 2)",)),
    "centre-t": (5, (1, 2), ("x(2, 2)",), ("t(2, 3)",)),
    "centre-oblique": (7, (1, 2, 3), ("x(2, 2)", "x(3, 3)", "t(2, 4)", "t(3, 4)", "oblique(2, 3)*"), ("oblique(2, 3)",)),
    "outer": (3, (1,), (), ("edge", "corner")),
    "wing": (5, (1, 2), ("x(2, 2)", "t(2, 3)", "edge", "corner"), ("wing(1, 2)", "wing(1, 2)*")),
}

MINX = {"centre-t": (5, (1, 2), (), ("t(2, 3)",)), "centre-x": (5, (1, 2), ("t(2, 3)",), ("x(2, 2)",))}
# a cube's wings may be left odd, and all short words that keep the rest are even: this one swaps two wings of an edge
# (r2 B2 U2 l U2 r' U2 r U2 F2 r F2 l' B2 r2, r and l the inner layers beside R and L)
PARITY = "r r B B U U l U U r' U U r U U F F r F F l' B B r r"

WHOLE = SharedConfig(first_bits=1e9, macro_bits=1e9, kind_bits=1e9)      # no limit on the size of a rung

RoleMove = tuple[int, int, int]                                  # face, role, direction


@dataclass
class TypeRung:
    """One rung of a type, for every order."""
    part: str
    name: str
    classes: dict[str, list[int]]        # by orbit of the part it looks at: the class of every place, -1 if not looked at
    mode: str
    words: list[list[RoleMove]]
    bits: float
    bridges: list[list[RoleMove]] = field(default_factory=list)
    settles: list[dict] = field(default_factory=list)            # as RungSpec's, "rung" counted from this one
    moves: float = 0.0
    parity: float = 0.0
    mixing: int | None = None
    complete: bool = False


def parts(shape: str) -> dict[str, tuple]:
    """The parts of a shape, in the order they are solved."""
    return PARTS if shape == "cube" else {**MINX, **{k: v for k, v in PARTS.items() if k not in MINX}}


def orbit_index(s: Series) -> dict[str, int]:
    return {o.name: i for i, o in enumerate(s.orbits)}


def part_puzzle(shape: str, part: str) -> tuple[Series, PointModel, np.ndarray, dict[str, np.ndarray]]:
    """The part as a puzzle of its own, the sticker of every point, and the points of every orbit in the rotations' order."""
    n, depths, before, target = parts(shape)[part]
    s = Series(shape, n)
    names = orbit_index(s)
    chosen = [names[x] for x in (*before, *target)]
    puzzle, stickers = s.puzzle(chosen, depths)
    at = np.full(s.size, -1)
    at[stickers] = np.arange(len(stickers))
    return s, build_point_model(puzzle), stickers, {s.orbits[i].name: at[s.orbits[i].at] for i in chosen}


def design_part(shape: str, part: str, split: bool = False, log: Callable[[str], None] | None = None) -> list[TypeRung]:
    """The rungs of one type of piece: one for all of its orbit, on macros that are the same all round the puzzle
    (``symmetric``). ``split``: the orbit in several rungs, by colour, each under the size limits of ``SharedConfig``."""
    log = log or (lambda text: None)
    cfg = SharedConfig() if split else WHOLE
    _, depths, before, target = parts(shape)[part]
    s, model, stickers, points = part_puzzle(shape, part)
    solved = np.concatenate([points[x] for x in before]) if before else np.empty(0, dtype=int)
    normals = s.faces[s.face[stickers]]
    ladder = None
    for order in ("dear", "back"):
        new = design_shared(model, analyse(model), normals, cfg, log, order,
                            given=lambda k: bool(np.isin(k.points, solved).all()))
        if ladder is None or (new.complete, -new.moves) > (ladder.complete, -ladder.moves):
            ladder = new
        if len(target) == 1 or part == "wing":                   # one kind: there is no other order
            break
    moves = [(f, depths.index(d), sign) for f, d, sign in s.moves(depths)]
    role = lambda w: [moves[m] for m in w]  # noqa: E731
    out = []
    for i, r in enumerate(ladder.rungs):
        seen = np.full(model.n, -1)
        for p in r.plan.parts:                                   # with the parts of the same kind that are done
            for q in (q for e in ladder.rungs[:i + 1] for q in e.plan.parts if q.kind == p.kind):
                at = ladder.kinds[p.kind].slots[q.slots].ravel()
                seen[at] = model.visible[at]
        orbits = analyse(model).orbit_of_point
        used = {int(fs[0]) for fs in r.spec.features}
        classes = {x: seen[points[x]].tolist() for x in target if int(orbits[points[x][0]]) in used}
        settles = [{"rung": e["rung"] - i, "actions": e["actions"], "words": [role(w) for w in e["words"]]}
                   for e in r.spec.settles or []]
        out.append(TypeRung(part, f"{part}-{i}", classes, r.mode, [role(w) for w in r.spec.action_words], r.plan.bits,
                            [role(w) for w in r.spec.bridge_words or []], settles, r.moves, r.parity, r.mixing, r.complete))
    if not split:
        out = [symmetric(shape, r) for r in out]
    if shape == "cube" and part == "wing":
        add_parity(out)
    for r, verdict in zip(out, prove(shape, part, out), strict=True):
        r.complete = verdict == "complete"
        log(f"{r.name}: {verdict}")
    return out


def symmetric(shape: str, rung: TypeRung, most: int = 500) -> TypeRung:
    """The rung on whole families of macros: a word, all its rotations, and their inverses. No side of the puzzle is then nearer
    to its solution than another, and a state may be turned round for the network, in training and after. The families are those
    of the rung's own words; of them, the few (at most ``most`` actions) that promise the shortest solutions, as the designer
    counts them, and that ``prove`` finds complete."""
    s, model, _, points = part_puzzle(shape, rung.part)
    _, depths, *_ = parts(shape)[rung.part]
    at = {m: i for i, m in enumerate(s.moves(depths))}
    own = np.unique(np.concatenate([points[x] for x in rung.classes]))
    index = np.full(model.n, -1)
    index[own] = np.arange(len(own))
    goal = np.asarray(model.visible)[own]
    turns = rotations(shape)

    def does(word: list[RoleMove]) -> np.ndarray:
        """What a word does to the stickers of the rung."""
        return index[model.compile([at[f, depths[role], sign] for f, role, sign in word])[own]]

    families: list[tuple[list[list[RoleMove]], np.ndarray]] = []
    known: set[bytes] = {np.arange(len(own)).tobytes()}
    for word in sorted(rung.words, key=len):
        words, tables = [], []
        for g in turns:
            turned = [(int(g[f]), role, sign) for f, role, sign in word]
            for w in (turned, [(f, role, -sign) for f, role, sign in turned[::-1]]):
                table = does(w)
                if table.tobytes() not in known:
                    known.add(table.tobytes())
                    words.append(w), tables.append(table)
        if words:
            families.append((words, np.array(tables)))

    kind = rung.part if rung.part != "outer" else next(iter(rung.classes))
    sides = {"wing": 2, "edge": 2, "corner": 3}.get(kind, 1)
    pieces = len(own) // sides
    twists = sides if kind != "wing" else 1
    alike = pieces // len(s.faces) if sides == 1 else 1
    wrong = pieces * (1 - alike / (pieces * twists))             # pieces out of place in a scramble

    def score(chosen: Sequence[int]) -> tuple[float, float, int]:
        """(what to compare by, the moves of a solution, the random macros after which it is mixed)."""
        words = [w for i in chosen for w in families[i][0]]
        tables = np.concatenate([families[i][1] for i in chosen]).astype(np.int64)
        cost = sum(map(len, words)) / len(words)
        support = float((goal[tables] != goal).sum(axis=1).mean()) / sides
        steps = 1.3 * rung.bits / math.log2(len(words))
        if support < pieces / 2:
            steps = max(steps, 1.3 * wrong / max(1.7, support - 1))
        mix = mixing_of(tables, goal)
        return steps * cost * max(1.0, mix / SharedConfig().mixing), steps * cost, mix

    chosen: list[int] = []
    best: tuple[float, float, int] | None = None
    complete = False
    while True:
        size = sum(len(families[i][0]) for i in chosen)
        trials = [(score([*chosen, i]), i) for i, f in enumerate(families) if i not in chosen and size + len(f[0]) <= most]
        if not trials:
            break
        new, i = min(trials)
        if complete and best is not None and new[0] > 0.97 * best[0]:
            break
        chosen, best = [*chosen, i], new
        words = [w for j in chosen for w in families[j][0]]
        trial = TypeRung(**{**vars(rung), "words": words, "moves": best[1], "mixing": best[2]})
        complete = complete or _generates(shape, trial)
    if best is None or not complete:
        raise RuntimeError(f"{rung.name}: no {most} macros that are the same all round are enough")
    return trial


def _generates(shape: str, rung: TypeRung) -> bool:
    """Do the rung's words alone make every even arrangement of its orbit? (``prove`` without the earlier pieces.)"""
    if rung.part == "outer" and next(iter(rung.classes)) == "corner":        # on its own the part is solved in two rungs
        edges = np.arange(len(rung.classes["corner"]))
        before = TypeRung("outer", "outer-0", {"edge": edges.tolist()}, "learned", [], 1.0)
        return prove(shape, "outer", [before, rung])[1].startswith(("complete", "odd"))
    return prove(shape, rung.part, [rung])[0].startswith(("complete", "odd"))


def mixing_of(tables: np.ndarray, goal: np.ndarray, walks: int = 512, longest: int = 400) -> int:
    """Random macros after which walks from solved are mixed, as the trainer measures it (``deeprubik.updaters.walks``)."""
    state, rng = np.tile(goal, (walks, 1)), np.random.default_rng(0)
    curve = np.empty(longest)
    for i in range(longest):
        state = np.take_along_axis(state, tables[rng.integers(len(tables), size=walks)], axis=1)
        curve[i] = (state == goal).mean()
    return mixing_length(curve)


def add_parity(rungs: list[TypeRung]) -> None:
    """Give the last rung of the cube's wings the parity word, turned to where it swaps two wings that this rung solves."""
    s, model, _, points = part_puzzle("cube", "wing")
    at = {m: i for i, m in enumerate(s.moves(PARTS["wing"][1]))}
    word = [("RLUDFB".index(w[0].upper()), int(w[0].islower()), -1 if w.endswith("'") else 1) for w in PARITY.split()]
    done = np.full(model.n, False)
    for x, c in (rungs[-2].classes.items() if len(rungs) > 1 else ()):
        done[points[x]] = np.asarray(c) >= 0
    for g in rotations("cube"):
        turned = [(int(g[f]), role, sign) for f, role, sign in word]
        table = model.compile([at[f, role + 1, sign] for f, role, sign in turned])
        moved = table != np.arange(model.n)
        if (model.visible[table] == model.visible)[done].all() and moved[points["wing(1, 2)"]].sum() == 2:
            rungs[-1].bridges.append(turned)
            rungs[-1].parity = len(turned) / 2
            rungs[-1].moves += len(turned) / 2
            return


def prove(shape: str, part: str, rungs: Sequence[TypeRung]) -> list[str]:
    """Do the rungs reach everything? Shown apart from the designer, from the part and the words alone. Every word has to leave
    the
    earlier pieces looking solved, and the actions have to make every even permutation of the pieces that are not solved yet, with
    every turn of them that the puzzle's twist rule allows (``Chain`` counts the group they generate). Two pieces that look alike
    then make up for an odd one; where all pieces differ, an odd one needs an odd action or bridge, or an earlier rung that rules
    it out."""
    _, depths, before, target = parts(shape)[part]
    s, model, _, points = part_puzzle(shape, part)
    at = {m: i for i, m in enumerate(s.moves(depths))}
    look = np.asarray(model.visible)
    kept = np.sort(np.concatenate([points[x] for x in before])) if before else np.empty(0, dtype=int)
    out, turns = [], {"edge": 2, "corner": 3}
    placed: dict[str, np.ndarray] = {}
    for r in rungs:
        tables = [model.compile([at[f, depths[role], sign] for f, role, sign in w]) for w in [*r.words, *r.bridges]]
        spoiled = sum((look[t[kept]] != look[kept]).any() for t in tables)
        x = next(iter(r.classes))
        own = points[x]
        solved = placed.get(x, np.zeros(len(own), dtype=bool))
        open_ = np.unique(own[~solved])
        inside = bool(r.words) and all(np.isin(t[open_], open_).all() for t in tables)
        back = np.full(model.n, -1)
        back[open_] = np.arange(len(open_))
        pieces, t = len(open_) // turns.get(x, 1), turns.get(x, 1)
        images = np.array([np.argsort(back[t_[open_]]) for t_ in tables], dtype=np.int32) if inside else np.empty((0, 0))
        order = Chain(images[:len(r.words)]).order if inside else 0
        full = Chain(images).order if inside else 0              # with the bridge words
        even = math.factorial(pieces) // 2 * t ** (pieces - 1)
        alike = x.startswith(("x", "t", "oblique"))
        first = not before and not placed                        # nothing has ruled odd ones out yet
        odd_exists = shape == "cube" and (x.startswith("wing") or first)
        done = np.asarray(r.classes[x]) >= 0
        last = bool(done.all())
        if spoiled or not inside:
            out.append(f"{spoiled} words disturb earlier pieces" if spoiled else "words mix solved and open pieces")
        elif order % even:
            out.append(f"only {order} of {even}")
        elif odd_exists and last and not alike and full == even:
            out.append("odd states are not reached")
        else:
            out.append("complete")
        placed[x] = done
        kept = np.unique(np.r_[kept, own[done], *(points[y][np.asarray(c) >= 0] for y, c in r.classes.items())])
    return out


def save(shape: str, rungs: Sequence[TypeRung], folder: Path = FOLDER, split: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{shape}{'_split' if split else ''}.json"
    path.write_text(json.dumps([asdict(r) for r in rungs]), encoding="utf-8")
    return path


def load(shape: str, folder: Path = FOLDER, split: bool = False) -> list[TypeRung]:
    path = folder / f"{shape}{'_split' if split else ''}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}: design the types first "
                                f"(python -m deeprubik series {shape} --design{' --split' if split else ''})")
    return [TypeRung(**r) for r in json.loads(path.read_text(encoding="utf-8"))]


# -- a puzzle of any order ------------------------------------------------------------------------------------------------
def places(s: Series) -> list[tuple[str, tuple[int, ...], dict[str, Orbit]]]:
    """Every (part, depth of each role, the orbits that stand for the part's own) of a puzzle, in the order they are solved."""
    by = {o.name: o for o in s.orbits}
    inner = range(2, s.inner + 1)
    out: list = [("centre-x", (1, a), {"x(2, 2)": by[f"x({a}, {a})"]}) for a in inner]
    line = [("centre-t", (1, a), {"t(2, 3)": by[f"t({a}, {s.middle})"]}) for a in inner if s.middle]
    out = out + line if s.shape == "cube" else line + out
    for a in inner:
        for b in range(a + 1, s.inner + 1):
            # the mirror image of an oblique orbit is the orbit with its two layers in each other's place
            out += [("centre-oblique", (1, a, b), {"oblique(2, 3)": by[f"oblique({a}, {b})"]}),
                    ("centre-oblique", (1, b, a), {"oblique(2, 3)": by[f"oblique({a}, {b})*"]})]
    out.append(("outer", (1,), {x: by[x] for x in ("edge", "corner") if x in by}))
    return out + [("wing", (1, a), {f"wing(1, 2){m}": by[f"wing(1, {a}){m}"] for m in ("", "*")}) for a in inner]


@dataclass
class PlacedRung:
    """A type's rung on one orbit of a puzzle."""
    type: TypeRung
    depths: tuple[int, ...]
    orbits: dict[str, Orbit]

    @property
    def name(self) -> str:
        return self.type.name + "".join(f"_{d}" for d in self.depths[1:])


def series_ladder(s: Series, rungs: Sequence[TypeRung]) -> list[PlacedRung]:
    """The ladder of a puzzle from its types' rungs."""
    out = []
    for part, depths, orbits in places(s):
        for r in rungs:
            if r.part == part and set(r.classes) <= set(orbits):         # even orders have no edges
                out.append(PlacedRung(r, depths, orbits))
    return out


def specs(s: Series, ladder: Sequence[PlacedRung], model: PointModel, structure: Structure,
          stickers: np.ndarray) -> list[RungSpec]:
    """The ladder as the rest of the package reads it (``Ladder``, training, certificates)."""
    at = np.full(s.size, -1)
    at[stickers] = np.arange(len(stickers))
    move = {m: i for i, m in enumerate(s.moves())}
    out = []
    for i, p in enumerate(ladder):
        word = lambda w, d=p.depths: [move[f, d[role], sign] for f, role, sign in w]  # noqa: E731
        classes, features = np.full(model.n, -1), []
        for x, c in p.type.classes.items():
            points = at[p.orbits[x].at]
            classes[points] = c
            features.append((int(structure.orbit_of_point[points[0]]), "coset"))
        bridges = [word(w) for w in p.type.bridges]
        if p.type.name == "outer-1" and s.shape == "cube" and s.n % 2 == 0:
            bridges.append([0])                                  # no edges that would rule odd corners out
        out.append(RungSpec(p.name, list(dict.fromkeys(features)), p.type.mode, action_words=[word(w) for w in p.type.words],
                            classes=classes.tolist(), bits=round(p.type.bits, 2),
                            bridge_words=bridges or None,
                            settles=[{"rung": i + e["rung"], "actions": e["actions"], "words": [word(w) for w in e["words"]]}
                                     for e in p.type.settles] or None))
    return out


def ladder_of(shape: str, n: int, folder: Path = FOLDER, split: bool = False) -> list[RungSpec]:
    """The ladder of ``cube-n`` or ``minx-n`` as rung specifications of its puzzle."""
    s = Series(shape, n)
    puzzle, stickers = s.puzzle()
    model = build_point_model(puzzle)
    return specs(s, series_ladder(s, load(shape, folder, split)), model, analyse(model), stickers)


def type_of(rung_name: str) -> str:
    """The type a placed rung is of: ``centre-oblique-0_3_2`` is ``centre-oblique-0``."""
    return rung_name.split("_")[0]


def orbit_action(s: Series, orbit: Orbit, depths: Sequence[int], spin: int = 0) -> bytes:
    """What the layers of ``depths`` do to an orbit, on the names of its places: equal for orbits that move in the same way.
    ``spin``: the names begin at the sticker so many steps further round its face. That changes no colour."""
    turns = rotations(s.shape)
    spun = np.arange(len(turns))
    f, a, b = s.base
    step = next(g for g in turns if g[f] == f and g[a] == b)
    index = {tuple(g): i for i, g in enumerate(turns.tolist())}
    for _ in range(spin):
        spun = np.array([index[tuple(turns[i][step].tolist())] for i in spun])
    at, lab = orbit.at[spun], np.full(s.size, -1)
    lab[at[::-1]] = np.arange(len(at))[::-1]
    return np.concatenate([lab[s.turn(f, d, sign)[at]] for f, d, sign in s.moves(depths)]).astype(np.int16).tobytes()


def unlike(s: Series) -> list[str]:
    """The proof of the parts carries over to this order when every orbit moves, under every rung's layers, like one of its
    part's: the
    orbit that is solved exactly so, and those that are solved before it but for a spin of their places' names, or only with their
    faces, which nobody sees. The exceptions; there should be none."""
    known: dict[str, tuple[dict[str, bytes], set[bytes]]] = {}
    for part, (n, depths, before, target) in parts(s.shape).items():
        p = Series(s.shape, n)
        by = {o.name: o for o in p.orbits}
        known[part] = ({x: orbit_action(p, by[x], depths) for x in target},
                       {orbit_action(p, by[x], depths, spin) for x in (*before, *target) for spin in range(s.sides)})
    out, earlier = [], []
    for part, depths, orbits in places(s):
        own, others = known[part]
        out += [f"{part} {depths}: {o.name} itself" for x, o in orbits.items() if orbit_action(s, o, depths) != own[x]]
        for o in earlier:
            hidden = o.type in ("x", "t", "oblique") and all((s.face[s.turn(f, d, 1)[o.at]] == s.face[o.at]).all()
                                                             for f, d, sign in s.moves(depths) if sign > 0)
            if not hidden and orbit_action(s, o, depths) not in others:
                out.append(f"{part} {depths}: {o.name}")
        earlier += list(orbits.values())
    return out
