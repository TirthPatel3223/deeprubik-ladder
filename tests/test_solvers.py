"""Complete solvers and what is measured on them: opening and running a ladder, evaluations and their comparison, comparing
networks of one rung, and choosing puzzles from the corpus."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from deeprubik.base.search import RungFailure, SearchTimeout
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.rung_compare import CompareConfig, compare_networks
from deeprubik.ladder.specs import RungSpec
from deeprubik.puzzles.registry import find_ladder
from deeprubik.solvers.corpus import mark_duplicates, select
from deeprubik.solvers.evaluate import Answer, evaluate, lengths_of, paired
from deeprubik.solvers.ladder_solver import LadderSolver, NotTrained, rung_number, use_network
from tests.small_nets import make_value

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _quiet(_msg: str) -> None:
    pass


@pytest.fixture(scope="module")
def learned_toy(toy) -> Ladder:
    _, model, st = toy
    return Ladder(model, st, [RungSpec("all", [(0, "full")], mode="learned", max_actions=4)], mitm_radius=4, log=_quiet).build()


# -- a ladder as a solver --------------------------------------------------------------------------------------------

def test_a_registered_ladder_solves_and_replays(tmp_path) -> None:
    solver = LadderSolver.open(find_ladder("toy:table", None, _quiet), None, tmp_path, log=_quiet).require_ready()
    words = solver.scrambles(5, seed=3)
    assert words == solver.scrambles(5, seed=3) and words != solver.scrambles(5, seed=4)
    for word in words:
        state = solver.scrambled(word)
        solved, answer = solver.solve(state), solver.answer(state)
        assert np.array_equal(solver.puzzle.apply_word(state, list(solved.word)), solver.puzzle.goal)
        assert answer.length == solver.notation.lengths(solved.word)[solver.metric] and answer.stages == solved.stages
        assert len(solved.stages) == len(solver.stage_names)


def test_an_untrained_ladder_says_which_rungs_are_missing(tmp_path) -> None:
    solver = LadderSolver.open(find_ladder("toy:table", None, _quiet), None, tmp_path, log=_quiet)
    solver.ladder.rungs[-1].table = None
    with pytest.raises(NotTrained, match=solver.stage_names[-1]):
        solver.require_ready()


def test_rungs_go_by_name_or_number(learned_toy, tmp_path) -> None:
    assert rung_number(learned_toy, "all") == rung_number(learned_toy, "0") == 0
    with pytest.raises(KeyError, match="it has all"):
        rung_number(learned_toy, "1")
    value = make_value(learned_toy.rungs[0].quotient, DEVICE, res_dim=16, num_blocks=1)
    value.save(tmp_path / "v.pt")
    with pytest.raises(TypeError, match="rung_value"):                   # only Q-and-V networks are swapped in this way
        use_network(learned_toy, "all", tmp_path / "v.pt")


# -- evaluations -----------------------------------------------------------------------------------------------------

def test_an_evaluation_counts_failures_and_says_why(tmp_path) -> None:
    calls: list[int] = []

    def solve(state: np.ndarray) -> Answer:
        calls.append(int(state[0]))
        if state[0] == 1:
            raise SearchTimeout
        if state[0] == 2:
            raise RungFailure("ring", "search_exhausted", "nothing found")
        return Answer(10 + int(state[0]), [4, 6 + int(state[0])])

    out = tmp_path / "report.json"
    report = evaluate(solve, [np.array([i]) for i in range(4)], "moves", ["a", "b"], out=out, log=_quiet)
    assert calls == [0, 0, 1, 2, 3]                                       # the first solve is a warm-up and is not counted
    summary, rows = report["summary"], report["rows"]
    assert (summary["n"], summary["solved"], summary["mean_length"]) == (4, 2, 11.5)
    assert summary["mean_per_stage"] == {"a": 4.0, "b": 7.5}
    assert rows[1]["error"] == "out of time" and "nothing found" in rows[2]["error"]
    assert json.loads(out.read_text())["summary"]["solved"] == 2 and lengths_of(out)[0] == {0: 10, 3: 13}


def test_two_solvers_are_compared_on_the_states_both_solved() -> None:
    found = paired({0: 10, 1: 12, 2: 9, 5: 3}, {0: 12, 1: 12, 2: 13, 7: 1})
    assert (found.n, found.shorter, found.equal, found.longer) == (3, 2, 1, 0)
    assert found.mean_a - found.mean_b == pytest.approx(-2.0)
    assert found.standard_error == pytest.approx(np.std([-2, 0, -4], ddof=1) / np.sqrt(3))
    assert paired({0: 1}, {1: 1}).n == 0 and "no state" in paired({0: 1}, {1: 1}).describe("a", "b", "moves")


def test_networks_of_one_rung_are_compared_on_the_same_states(learned_toy, tmp_path) -> None:
    rung = learned_toy.rungs[0]
    nets = {name: make_value(rung.quotient, DEVICE, res_dim=16, num_blocks=1, seed=seed) for seed, name in enumerate("ab")}
    cfg = CompareConfig(deep=2, narrow=16, wide=256, narrow_seconds=5.0, wide_seconds=5.0)
    first = compare_networks(learned_toy, 0, nets, tmp_path, cfg, _quiet)
    assert list(first["networks"]) == ["a", "b"] and all(cost is not None for cost in first["start_costs"])
    assert all(len(n["wide"]) == len(first["starts"]) for n in first["networks"].values())
    again = compare_networks(learned_toy, 0, {"b": nets["b"]}, tmp_path, cfg, _quiet)      # the states are kept
    assert again["starts"] == first["starts"]
    assert again["networks"]["b"]["start_values"] == first["networks"]["b"]["start_values"]


# -- the corpus ------------------------------------------------------------------------------------------------------

def _row(name: str, family: str = "cube", positions: int = 24, **more) -> dict:
    return {"name": name, "ok": True, "family": family, "positions": positions, "moves": 9, "orbit_sizes": [positions],
            "ball": [1, 9], "order": "3674160", "log10_order": 6.6, **more}


def test_the_corpus_leaves_out_doubles_and_takes_the_smallest_of_each_family() -> None:
    rows = [_row("a"), _row("same_as_a"), _row("b", positions=48), _row("c", positions=54), _row("d", positions=72),
            _row("e", family="tetra", positions=36), _row("trivial", family="tetra", positions=6, log10_order=1.0),
            _row("large", family="tetra", positions=900), {"name": "broken", "ok": False}]
    mark_duplicates(rows)
    assert [r["name"] for r in rows if "duplicate_of" in r] == ["same_as_a"] and rows[1]["duplicate_of"] == "a"
    assert [r["name"] for r in select({"puzzles": rows}, per_family=2)] == ["a", "e", "b"]
