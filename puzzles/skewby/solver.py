"""The whole MF8 Skewby Copter Plus solver: the learned shape rung, then the ladder of the home-shape puzzle.

1. **Shape.** A beam search with the masked-DAVI network (``scripts/train_skewby_shape.py``) over legal moves only
   (the batched oracle, ``puzzles/skewby/oracle.py``) until the puzzle is cube-shaped, in any twists.
2. **Home puzzle.** The cube-shape state as the 96 sticker colours (``plus_home.Stickers``), solved by the ladder that
   ``scripts/auto.py --puzzle skewby_copter_plus_home`` designed and trained.
3. **Expansion.** Each home-puzzle move is the physical word it stands for (half turns and jumbling loops).
4. **Shortening**, physically safe only: a turn followed by its exact inverse is dropped (the states around the
   pair are equal, so everything else stays legal).
5. **Replay.** The whole word is played from the scrambled state with every move checked by the oracle (a move must
   be what some token resolves to there), and the end must show one colour per face.

A blocked move or a wrong end is an error, never a result.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from core.masked_davi import MaskedDavi, MaskedDaviConfig
from puzzles.skewby.home import OUT, Stickers, load_home_puzzle
from puzzles.skewby.oracle import SkewbyOracle as CurvyOracle

ROOT = Path(__file__).resolve().parents[2]
SHAPE_CHECKPOINT = OUT / "shape_davi.pt"
LADDER_DIR = ROOT / "data" / "auto" / "skewby_copter_plus_home" / "auto_r4_cap64"


class SolveError(RuntimeError):
    pass


class ShapeEnv:
    """The oracle as a masked-DAVI environment whose goal is the cube shape."""

    def __init__(self, oracle: CurvyOracle) -> None:
        self.o = oracle
        self.device = oracle.device
        self.n_poses, self.n_pieces = oracle.n_poses, oracle.n_pieces
        self.inverse = oracle.turn_inverse

    def home(self, n: int) -> torch.Tensor:
        return self.o.home(n)

    def resolve(self, states: torch.Tensor) -> torch.Tensor:
        return self.o.resolve_known(states)

    def apply(self, states: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        return self.o.apply(states, moves)

    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        return self.o.is_home_shape(states)


def load_shape_rung(oracle: CurvyOracle, path: str | Path = SHAPE_CHECKPOINT) -> MaskedDavi:
    data = torch.load(Path(path), map_location=oracle.device, weights_only=False)
    cfg = MaskedDaviConfig(**data["cfg"])
    davi = MaskedDavi(ShapeEnv(oracle), cfg)
    davi.load(path)
    davi.net.eval()
    return davi


def load_home_ladder(ladder_dir: str | Path = LADDER_DIR, log=None):
    """The trained ladder of the home puzzle, from an auto run's ladder.json and rungs/."""
    from core.fingerprint import puzzle_fingerprint
    from core.ladder import Ladder, specs_from_json
    from core.perm_model import build_point_model
    from core.structure import analyse

    ladder_dir = Path(ladder_dir)
    home, words, meta = load_home_puzzle()
    saved = json.loads((ladder_dir / "ladder.json").read_text())
    if isinstance(saved, list):
        saved = {"specs": saved}
    fp = saved.get("puzzle_fingerprint")
    if fp is not None and fp != puzzle_fingerprint(home):
        raise SolveError(f"{ladder_dir / 'ladder.json'} was designed for another home puzzle")
    model = build_point_model(home)
    ladder = Ladder(model, analyse(model), specs_from_json(saved["specs"]), mitm_radius=saved.get("radius") or 7,
                    log=log or (lambda _m: None)).build(cache_dir=ladder_dir / "rungs")
    return ladder, home, words


def shorten(word: list[int], inverse: np.ndarray) -> list[int]:
    """Drop every turn that is followed by its exact inverse (repeatedly)."""
    out: list[int] = []
    for m in word:
        if out and int(inverse[out[-1]]) == m:
            out.pop()
        else:
            out.append(m)
    return out


def replay(oracle: CurvyOracle, state: np.ndarray, word: list[int]) -> tuple[np.ndarray, int]:
    """Play a word with every move checked; returns the end state and the index of the first blocked move (-1)."""
    s = torch.as_tensor(np.asarray(state)[None], device=oracle.device).long()
    for k, m in enumerate(word):
        if not bool((oracle.resolve(s)[0] == m).any()):
            return s[0].cpu().numpy(), k
        s = oracle.apply(s, torch.as_tensor([m], device=oracle.device))
    return s[0].cpu().numpy(), -1


@dataclass
class Solution:
    word: list[int]
    shape_moves: int
    home_moves: int           # physical moves of the expanded home-puzzle solution, before shortening
    seconds: float
    per_rung: list[int]


class SkewbySolver:
    def __init__(self, oracle: CurvyOracle, davi: MaskedDavi, ladder=None, words=None) -> None:
        self.o = oracle
        self.davi = davi
        self.ladder = ladder
        self.words = words
        self.stickers = Stickers(oracle)
        self.inverse = oracle.turn_inverse.cpu().numpy()

    def shape_phase(self, state: np.ndarray, width: int = 2000, max_steps: int = 150, weight: float = 0.6,
                    widen: int = 2) -> tuple[list[int] | None, int]:
        """The beam to the cube shape; if it fails, again up to ``widen`` times, each 5 times as wide. Returns the
        walk (or None) and the width that found it."""
        start = torch.as_tensor(np.asarray(state), device=self.o.device).long()
        for k in range(widen + 1):
            w = width * 5 ** k
            walk = self.davi.beam(start, w, max_steps, weight=weight)
            if walk is not None:
                return walk, w
        return None, w

    def solve(self, state: np.ndarray, shape_width: int = 2000, shape_steps: int = 150, beam: int | None = None,
              weight: float = 0.3, time_limit: float | None = None, widen: int = 2) -> Solution:
        t0 = time.time()
        state = np.asarray(state)
        walk, width = self.shape_phase(state, shape_width, shape_steps, widen=widen)
        if walk is None:
            raise SolveError(f"shape: beams up to width {width:,} did not reach the cube shape")
        self.last_shape_width = width
        cube, k = replay(self.o, state, walk)
        if k >= 0 or not bool(self.o.is_home_shape(torch.as_tensor(cube[None], device=self.o.device))[0]):
            raise SolveError("shape: the walk does not replay to the cube shape")
        if self.ladder is None:
            return Solution(walk, len(walk), 0, time.time() - t0, [len(walk)])
        colours = self.stickers.colours(cube[None])[0]
        inner, per_rung = self.ladder.solve(colours, beam=beam, weight=weight, time_limit=time_limit)
        physical = [m for h in inner for m in self.words[h]]
        word = shorten(walk + physical, self.inverse)
        end, k = replay(self.o, state, word)
        if k >= 0:
            raise SolveError(f"replay: move {k} of the solution is blocked")
        if not bool(self.o.is_home_shape(torch.as_tensor(end[None], device=self.o.device))[0]) or \
                not np.array_equal(self.stickers.colours(end[None])[0], self.stickers.goal):
            raise SolveError("replay: the solution does not end solved")
        return Solution(word, len(walk), len(physical), time.time() - t0, [len(walk)] + [int(c) for c in per_rung])
