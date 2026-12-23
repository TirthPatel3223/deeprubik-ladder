"""A solver without networks for the ladders of deeprubik/ladder/series.py: a small beam search on the number of wrong places,
with a rung's own words and commutators of them. Its solutions are long; they show that the words solve real states."""
from __future__ import annotations

import functools

import numpy as np

from deeprubik.ladder.series import PlacedRung, TypeRung, parts, series_ladder
from deeprubik.puzzles.series import Series


def flip(word):
    return [(f, r, -s) for f, r, s in reversed(word)]


@functools.cache
def _part(shape: str, part: str):
    s = Series(shape, parts(shape)[part][0])
    return s, {o.name: o for o in s.orbits}


class Reference:
    def __init__(self, shape: str, rungs: list[TypeRung], solved_before: dict[str, np.ndarray] | None = None) -> None:
        self.shape, self.rungs, self.library = shape, rungs, {}
        for r in rungs:
            self.library[r.name] = self._library(r)

    def frame(self, r: TypeRung):
        """Stickers of the part that the rung looks at, in the rotations' order, each once: names (orbit, rotation)."""
        s, by = _part(self.shape, r.part)
        names, seen = [], set()
        for x in r.classes:
            for g, p in enumerate(by[x].at):
                if int(p) not in seen:
                    seen.add(int(p))
                    names.append((x, g))
        return s, by, names

    def _library(self, r: TypeRung, most: int = 2500):
        s, by, names = self.frame(r)
        depths = parts(self.shape)[r.part][1]
        at = np.full(s.size, -1)
        own = np.array([by[x].at[g] for x, g in names])
        at[own] = np.arange(len(own))
        goal = np.array([r.classes[x][g] for x, g in names])

        @functools.cache
        def move(m):
            return at[s.turn(m[0], depths[m[1]], -m[2])[own]]

        def table(word):
            t = np.arange(len(own))
            for m in word:
                t = t[move(tuple(m))]
            return t

        words = [[tuple(m) for m in w] for w in r.words]
        tables = np.array([table(w) for w in words])
        wrong = (goal[tables] != goal).sum(axis=1)
        few = 4 if r.part.startswith("centre") else 9 if "corner" in r.classes else 6              # the stickers of three pieces
        light = [w for w, bad in zip(words, wrong, strict=True) if 0 < bad <= few]
        if len(light) < 20:                                      # single moves: commutators of up to three with up to three
            two = [w + v for w in words for v in words] if len(words) <= 60 else []
            three = [w + v for w in two for v in words] if len(words) <= 24 else two
            us, vs = words + two + three, words
            tu, found = np.array([table(w) for w in us]), {}
            iu = np.argsort(tu, axis=1)
            for v in vs:
                tv = table(v)
                c = np.take_along_axis(tu[:, tv], iu, 1)[:, np.argsort(tv)]
                bad = (goal[c] != goal).sum(axis=1)
                for i in np.flatnonzero((bad > 0) & (bad <= (3 if r.part.startswith("centre") else 6))):
                    if len(found) < 3000:
                        found.setdefault(c[i].tobytes(), us[i] + v + flip(us[i]) + flip(v))
            light = sorted(found.values(), key=len)
        more = {t.tobytes(): w for t, w in zip(tables, words, strict=True)}
        first, small = tables[:150], np.array([table(w) for w in light[:400]])
        back = np.argsort(first, axis=1)
        rng = np.random.default_rng(0)
        for i in rng.permutation(len(first) * len(small))[:4 * most]:        # and wherever else the rung's words carry them
            u, w = divmod(int(i), len(small))
            more.setdefault(first[u][small[w]][back[u]].tobytes(), words[u] + light[w] + flip(words[u]))
            if len(more) >= most:
                break
        words = list(more.values())
        tables = np.array([table(w) for w in words])
        return words, tables, goal, names

    def solve_rung(self, r: TypeRung, state: np.ndarray) -> list:
        for seed, beam in enumerate((60, 200, 200, 600)):
            word = self._search(r, state, beam, seed)
            if word is not None:
                return word
        raise RuntimeError(f"{r.name}: not solved")

    def _search(self, r: TypeRung, state: np.ndarray, beam: int, seed: int, most: int = 70) -> list | None:
        words, tables, goal, _ = self.library[r.name]
        cost = np.array([len(w) for w in words])
        states, paths, spent = state[None], [()], np.zeros(1)
        rng = np.random.default_rng(seed)
        known = {state.tobytes()}
        for _ in range(most):
            wrong = (states != goal).sum(axis=1)
            if (wrong == 0).any():
                return [m for a in paths[int(np.argmin(wrong))] for m in words[a]]
            new = states[:, tables]                              # (beam, actions, places)
            bad = (new != goal).sum(axis=2) + 0.02 * (spent[:, None] + cost) + 0.3 * rng.random((len(states), len(tables)))
            keep, kept_paths, kept_spent = [], [], []
            for i in np.argsort(bad, axis=None):
                b, a = divmod(int(i), len(tables))
                key = new[b, a].tobytes()
                if key not in known:
                    known.add(key)
                    keep.append(new[b, a]), kept_paths.append((*paths[b], a)), kept_spent.append(spent[b] + cost[a])
                if len(keep) == beam:
                    break
            states, paths, spent = np.array(keep), kept_paths, np.array(kept_spent)
        return None

    def solve(self, s: Series, state: np.ndarray) -> np.ndarray:
        """Solve a whole puzzle, rung after rung. ``state[p]`` is the sticker at place p."""
        for q in series_ladder(s, self.rungs):
            _, _, names = self.frame(q.type)
            own = np.array([q.orbits[x].at[g] for x, g in names])
            classes = np.full(s.size, -1)
            for x, c in q.type.classes.items():
                classes[q.orbits[x].at] = c
            words = []
            if q.type.bridges and _odd(state, q.orbits["wing(1, 2)"].at[:, None]):
                words.append(q.type.bridges[0])
            if q.type.name == "outer-1" and s.shape == "cube" and s.n % 2 == 0:
                at = q.orbits["corner"].at
                corners = at[np.lexsort(np.sign(s.points[at]).T)].reshape(8, 3)
                words += [[(0, 0, 1)]] if _odd(state, corners) else []
            for word in words:
                state = play(s, q, state, word)
            state = play(s, q, state, self.solve_rung(q.type, classes[state[own]]))
            assert (classes[state[own]] == classes[own]).all()
        return state


def play(s: Series, q: PlacedRung, state: np.ndarray, word: list) -> np.ndarray:
    for face, role, sign in word:
        state = state[s.turn(face, q.depths[role], -sign)]
    return state


def _odd(state: np.ndarray, pieces: np.ndarray) -> bool:
    """Is the arrangement of these pieces (rows of stickers) an odd one?"""
    which = np.full(len(state), -1)
    which[pieces] = np.arange(len(pieces))[:, None]
    to, odd = which[state[pieces[:, 0]]], False
    for a in range(len(to)):
        odd ^= bool((to[:a] > to[a]).sum() % 2)
    return odd
