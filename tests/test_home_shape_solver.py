"""The two-stage bandaged solver on the simulator's own scrambles (needs the trained shape network, the home puzzle, the
trained home ladder and the exported scrambles; skipped where any is missing)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deeprubik.base.search import SearchTimeout
from deeprubik.puzzles.bandaged import BANDAGED, get_bandaged
from deeprubik.solvers.home_shape import HomeShapeSolver, SolveError, replay, shorten


@pytest.mark.parametrize("name", sorted(BANDAGED))
def test_the_solver_solves_simulator_scrambles(name) -> None:
    """Shape network, home ladder, expansion, shortening: every solution is replayed with the oracle (each move one it
    allows there) and ends with one colour per face."""
    puzzle = get_bandaged(name)
    try:
        solver = HomeShapeSolver.load(puzzle)
        _seeds, states = puzzle.scrambles(solver.oracle, False)
    except (FileNotFoundError, SolveError) as missing:
        pytest.skip(f"not exported or not trained here: {missing}")
    if solver.shape.update < 100:
        pytest.skip(f"its shape network has only been trained for {solver.shape.update} updates")
    with pytest.raises(SearchTimeout):
        solver.solve(states[0], time_limit=0.0)                 # the limit holds for the shape stage too
    for state in states[:3]:
        sol = solver.solve(state)                               # raises SolveError on any failure
        end, blocked = replay(solver.oracle, state, sol.word)
        assert blocked == -1
        assert bool(solver.oracle.is_home_shape(torch.as_tensor(end[None], device=solver.oracle.device))[0])
        assert np.array_equal(solver.stickers.colours(end[None])[0], solver.stickers.goal)


def test_shorten_cancels_nested_pairs() -> None:
    inverse = np.array([1, 0, 2])
    assert shorten([2, 0, 1, 2, 0], inverse) == [0]
    assert shorten([0, 0, 2], inverse) == [0, 0, 2]
