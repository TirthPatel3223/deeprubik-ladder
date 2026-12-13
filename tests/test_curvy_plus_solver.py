"""The whole Curvy Copter Plus solver on the simulator's own scrambles (needs the trained shape rung, the home
puzzle, the trained home ladder and the exported scrambles; skipped where any is missing)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from puzzles.curvy.oracle import FactsMissing


@pytest.fixture(scope="module")
def solver():
    from puzzles.curvy.oracle import load_oracle
    from puzzles.curvy.plus_home import OUT
    from puzzles.curvy.plus_solver import LADDER_DIR, SHAPE_CHECKPOINT, PlusSolver, load_home_ladder, load_shape_rung

    try:
        oracle = load_oracle("curvy_copter_plus")
    except FactsMissing:
        pytest.skip("no legality facts for the Curvy Copter Plus")
    if not SHAPE_CHECKPOINT.is_file() or not (OUT / "home_puzzle.npz").is_file() or \
            not (LADDER_DIR / "ladder.json").is_file():
        pytest.skip("the shape rung, the home puzzle or the home ladder is not trained")
    ladder, _home, words = load_home_ladder()
    if not ladder.ready():
        pytest.skip("the home ladder is not trained")
    return PlusSolver(oracle, load_shape_rung(oracle), ladder, words)


def test_the_solver_solves_simulator_scrambles(solver):
    """Shape rung, home ladder, expansion, shortening: every solution is replayed with the oracle (each move a
    token's turn) and ends with one colour per face."""
    from puzzles.curvy.plus_solver import replay
    from puzzles.curvy.scrambles import load_scrambles, scrambles_path

    if not scrambles_path(solver.o.name).is_file():
        pytest.skip("no simulator scrambles")
    sc = load_scrambles(solver.o)
    for state in sc["states"][:3]:
        sol = solver.solve(state)                               # raises SolveError on any failure
        end, blocked = replay(solver.o, state, sol.word)
        assert blocked == -1
        assert bool(solver.o.is_home_shape(torch.as_tensor(end[None], device=solver.o.device))[0])
        assert np.array_equal(solver.stickers.colours(end[None])[0], solver.stickers.goal)
