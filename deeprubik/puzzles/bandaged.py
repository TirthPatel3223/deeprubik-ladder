"""Bandaged puzzles solved in two stages: back to the home shape, then the home-shape puzzle by a ladder.

``get_bandaged(name)`` gives everything the two stages need about one puzzle: the oracle that decides which moves are
possible, the home-shape puzzle with the physical word behind each of its moves, the simulator's own scrambles for
testing, and where its trained networks are kept. The training, the solver and the tests are the same for all of them
(``deeprubik/solvers/home_shape.py``).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deeprubik.sim.blocked_env import BlockedEnv
from deeprubik.utils.paths import DATA


class HomeShape:
    """A legality oracle with the home shape as its goal: every piece in a home placement, in any twist.

    Walks start at home, or, given a ``pool``, at random home-shape states drawn from it (the goal set in its spread of
    twists and arrangements)."""

    def __init__(self, oracle: Any, pool: torch.Tensor | None = None, seed: int = 0) -> None:
        self.oracle, self.pool = oracle, pool
        self.device, self.n_poses, self.n_pieces = oracle.device, oracle.n_poses, oracle.n_pieces
        self.inverse = oracle.turn_inverse
        # where a puzzle's tables do not hold every pose, the moves that leave them count as blocked
        self.resolve: Callable[[torch.Tensor], torch.Tensor] = getattr(oracle, "resolve_known", oracle.resolve)
        self.apply: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = oracle.apply
        self.is_goal: Callable[[torch.Tensor], torch.Tensor] = oracle.is_home_shape
        self._gen = torch.Generator(device=oracle.device).manual_seed(seed + 7)

    def home(self, n: int) -> torch.Tensor:
        if self.pool is None:
            return self.oracle.home(n)
        return self.pool[torch.randint(0, self.pool.shape[0], (n,), generator=self._gen, device=self.device)]


@dataclass(frozen=True)
class BandagedPuzzle:
    name: str
    title: str
    load_oracle: Callable[[], Any]
    load_home: Callable[[], tuple]                       # (home-shape GatherPuzzle, physical words, notes)
    stickers: Callable[[Any], Any]                       # oracle -> the colours of a home-shape state
    home_pool: Callable[..., torch.Tensor]               # (oracle, n, rounds=, seed=) -> random home-shape states
    scrambles: Callable[[Any, bool], tuple[list, np.ndarray]]      # (oracle, monitor set?) -> seeds, states
    ladder_run: str = "auto_r4_cap64"                    # the auto run that holds the home puzzle's trained ladder

    @property
    def data_dir(self) -> Path:
        return DATA / "partial" / self.name

    @property
    def shape_checkpoint(self) -> Path:
        return self.data_dir / "shape_davi.pt"

    @property
    def ladder_dir(self) -> Path:
        return DATA / "auto" / f"{self.name}_home" / self.ladder_run

    def shape_env(self, oracle: Any = None, pool: torch.Tensor | None = None, seed: int = 0) -> BlockedEnv:
        """The shape stage as an environment to train and search in."""
        return BlockedEnv(HomeShape(oracle if oracle is not None else self.load_oracle(), pool, seed))


def _curvy_copter_plus() -> BandagedPuzzle:
    from deeprubik.puzzles.curvy.oracle import load_oracle
    from deeprubik.puzzles.curvy.plus_home import Stickers, cube_shape_pool, load_home_puzzle
    from deeprubik.puzzles.curvy.scrambles import load_scrambles, scrambles_path

    def scrambles(oracle: Any, monitor: bool) -> tuple[list, np.ndarray]:
        path = scrambles_path(oracle.name)
        got = load_scrambles(oracle, path.with_name("scrambles_monitor.json") if monitor else path)
        return got["seeds"], got["states"]

    return BandagedPuzzle("curvy_copter_plus", "Curvy Copter Plus", lambda: load_oracle("curvy_copter_plus"),
                          load_home_puzzle, Stickers, cube_shape_pool, scrambles)


def _skewby_copter_plus() -> BandagedPuzzle:
    from deeprubik.puzzles.skewby.home import Stickers, cube_shape_pool, load_home_puzzle
    from deeprubik.puzzles.skewby.oracle import load_oracle

    def scrambles(oracle: Any, monitor: bool) -> tuple[list, np.ndarray]:
        every = oracle.facts.scrambles()
        some = every[:50] if monitor else every[50:]     # the first 50 are watched while training, the others are the test
        return [s["seed"] for s in some], np.asarray([s["final"] for s in some])

    return BandagedPuzzle("skewby_copter_plus", "MF8 Skewby Copter Plus", load_oracle, load_home_puzzle, Stickers,
                          cube_shape_pool, scrambles, ladder_run="auto_r4_cap64_local")


BANDAGED: dict[str, Callable[[], BandagedPuzzle]] = {
    "curvy_copter_plus": _curvy_copter_plus,
    "skewby_copter_plus": _skewby_copter_plus,
}


def get_bandaged(name: str) -> BandagedPuzzle:
    if name not in BANDAGED:
        raise KeyError(f"no two-stage bandaged puzzle {name!r}; there are {sorted(BANDAGED)}")
    return BANDAGED[name]()
