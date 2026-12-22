"""Words in a puzzle's moves: reduction, inversion, lengths and formatting."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from deeprubik.algebra.perm_model import PointModel, Word, move_orders


class WordAlgebra:
    """Free reduction of primitive words, with runs of one move reduced modulo its order."""

    def __init__(self, model: PointModel) -> None:
        self.model = model
        self.inverse = [int(x) for x in model.inverse]
        self.order = move_orders(model)
        # A "face" is a move together with its inverse; pick the smaller index as the base.
        self.base = [min(m, self.inverse[m]) for m in range(model.num_moves)]
        self.sign = [1 if m == self.base[m] else -1 for m in range(model.num_moves)]
        gens = [np.asarray(g) for g in model.gens]
        # commutes[a][b]: moves a and b commute (the Tangram Cube's two corner layers; no Maltese pair).
        self.commutes = [[bool(np.array_equal(ga[gb], gb[ga])) for gb in gens] for ga in gens]

    def simplify(self, word: Sequence[int]) -> Word:
        """``reduce``, and also merge a turn into an earlier turn of its face when every turn between
        them commutes with it: ``D' U' D`` is ``U'`` because the two corner layers commute. Only group
        identities are used, so the result is the same element; it is never longer."""
        runs: list[list[int]] = []                    # [base move, exponent modulo the order]
        for m in self.reduce(word):
            b, s = self.base[m], self.sign[m]
            if self.inverse[b] == b:
                s = 1
            j = len(runs) - 1
            while j >= 0 and runs[j][0] != b and self.commutes[runs[j][0]][b]:
                j -= 1
            if j >= 0 and runs[j][0] == b:
                runs[j][1] = (runs[j][1] + s) % self.order[b]
                if runs[j][1] == 0:
                    del runs[j]                       # every later run commutes with b, so none can merge now
            else:
                runs.append([b, s % self.order[b]])
        out: list[int] = []
        for b, e in runs:
            k = self.order[b]
            out.extend([b] * e if e <= k - e else [self.inverse[b]] * (k - e))
        return self.reduce(out)

    def reduce(self, word: Sequence[int]) -> Word:
        """Shortest word obtainable by merging adjacent turns of the same face."""
        runs: list[list[int]] = []                    # [base move, net exponent]
        for m in word:
            m = int(m)
            b, s = self.base[m], self.sign[m]
            if self.inverse[b] == b:                  # an involution: exponent modulo 2
                s = 1
            if runs and runs[-1][0] == b:
                runs[-1][1] += s
            else:
                runs.append([b, s])
            while runs:
                b2, e = runs[-1]
                e %= self.order[b2]
                if e == 0:
                    runs.pop()
                    if len(runs) >= 2 and runs[-1][0] == runs[-2][0]:
                        runs[-2][1] += runs[-1][1]
                        runs.pop()
                        continue
                else:
                    runs[-1][1] = e
                break
        out: list[int] = []
        for b, e in runs:
            k = self.order[b]
            if e <= k - e:
                out.extend([b] * e)
            else:
                out.extend([self.inverse[b]] * (k - e))
        return tuple(out)

    def invert(self, word: Sequence[int]) -> Word:
        return tuple(self.inverse[int(m)] for m in reversed(word))

    def runs(self, word: Sequence[int]) -> list[tuple[int, int]]:
        """The reduced word as (base move, signed exponent) runs, e.g. U U U' L' -> [(U, 1), (L, -1)]."""
        out: list[tuple[int, int]] = []
        for m in self.reduce(word):
            b, s = self.base[m], self.sign[m]
            if out and out[-1][0] == b:
                out[-1] = (b, out[-1][1] + s)
            else:
                out.append((b, s))
        return out

    def face_turns(self, word: Sequence[int]) -> int:
        """Length in the face-turn metric used for this family of puzzles: a single or double
        turn of a face counts one, a triple or quadruple turn counts two."""
        return sum(1 if abs(e) <= 2 else 2 for _, e in self.runs(word))

    def format(self, word: Sequence[int]) -> str:
        """Compact notation: U2 for two clockwise quarter turns, U'3 for three anticlockwise."""
        names = self.model.move_names
        parts = []
        for b, e in self.runs(word):
            name = names[b] if e > 0 else names[self.inverse[b]]
            parts.append(name if abs(e) == 1 else f"{name}{abs(e)}")
        return " ".join(parts)

    def concat(self, *words: Sequence[int]) -> Word:
        flat: list[int] = []
        for w in words:
            flat.extend(int(m) for m in w)
        return self.reduce(flat)
