"""The training autopilot and the one-command driver, end to end on the toy puzzle."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from deeprubik.base.trainer import TrainerConfig
from deeprubik.cli.main import main
from deeprubik.heuristics.testing import calibration, plateaued, solve_states, stalled, time_per_state, values_settled
from deeprubik.ladder.acceptance import AcceptanceConfig
from deeprubik.ladder.auto import AutoConfig, run_auto
from deeprubik.ladder.autotrain import AutoTrainConfig, autotrain_rung
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.rung_env import RungEnv
from deeprubik.ladder.specs import RungSpec
from deeprubik.nnets.resnet_fc import ResnetConfig
from deeprubik.pathfinding.common import Solution
from deeprubik.puzzles.registry import PuzzleEntry, get_puzzle
from deeprubik.updaters.value import DaviConfig
from deeprubik.updaters.walks import match_curve, mixing_length
from tests.small_nets import make_value

TINY = AutoTrainConfig(test_states=8, final_states=8, min_depth=50, max_depth=200, round_minutes=0.05, eval_beam=64,
                       eval_time=10.0, stall_tests=2, min_updates_per_repair=2, plateau_tests=2, max_minutes=2.0, walk_min=5,
                       net=ResnetConfig(res_dim=64, num_blocks=1), up=DaviConfig(states_per_update=4000),
                       tr=TrainerConfig(batch_size=256, itrs_per_update=20, force_sync=4))
QUICK_ACCEPT = AcceptanceConfig(n_states=8, min_depth=50, max_depth=200, time_limit=20.0, extended_time_limit=20.0)
TOY_LEARNED = [RungSpec("place", [(0, "multiset")], max_actions=16),
               RungSpec("twist", [(0, "full")], mode="learned", max_actions=64)]


def _quiet(_msg: str) -> None:
    pass


def test_progress_rules() -> None:
    rows = lambda *xs: [{"solved": x, "mean_cost": c} for x, c in xs]  # noqa: E731
    assert not stalled(rows((0.1, None), (0.2, None)), 2)
    assert stalled(rows((0.5, None), (0.4, None), (0.5, None)), 2)
    assert not stalled(rows((0.5, None), (0.4, None), (0.6, None)), 2)
    assert not plateaued(rows((1.0, 50.0), (1.0, 45.0)), 2, 0.01, 1.0)
    assert plateaued(rows((1.0, 45.0), (1.0, 45.2), (1.0, 44.9)), 2, 0.01, 1.0)
    assert not plateaued(rows((1.0, 45.0), (1.0, 46.0), (1.0, 40.0)), 2, 0.01, 1.0)
    assert not plateaued(rows((0.9, 30.0), (1.0, 45.0), (1.0, 45.0)), 2, 0.01, 1.0)   # partial solves do not count


def test_values_settled_rule() -> None:
    """Phase B also waits for the values to stop rising (value / cost of the solutions found)."""
    rows = lambda *xs: [{"solved": 1.0, "mean_cost": 50.0, "mean_value": v} for v in xs]  # noqa: E731
    assert calibration({"mean_cost": 50.0, "mean_value": 40.0}) == pytest.approx(0.8)
    assert calibration({"mean_cost": None, "mean_value": 40.0}) is None
    assert not values_settled(rows(10.0, 20.0, 30.0), 2, 0.02, 1.0)          # still rising: keep training
    assert values_settled(rows(40.0, 40.5, 39.0), 2, 0.02, 1.0)              # flat
    assert not values_settled(rows(40.0), 2, 0.02, 1.0)                      # too few tests
    assert not values_settled([{"solved": 0.5, "mean_cost": 50.0, "mean_value": 40.0}] * 4, 2, 0.02, 1.0)


def test_test_states_get_time_in_proportion_to_the_moves() -> None:
    """A beam step scores every move, so a rung with more moves gets more time per test state, never less."""
    assert time_per_state(7) == 15.0 and time_per_state(72) == 15.0
    assert time_per_state(138) == pytest.approx(28.75)                    # the designed Maltese ring
    assert time_per_state(376) == pytest.approx(15.0 * 376 / 72)


def test_walk_length_rule_on_the_toy(toy) -> None:
    _, model, st = toy
    ladder = Ladder(model, st, TOY_LEARNED, mitm_radius=4, log=_quiet).build()
    curve = match_curve(RungEnv(ladder.rungs[1].quotient, "cpu"), n_walks=2048, max_len=300)
    # one twisting macro already scrambles the twists: the curve starts near its mixed value (1/3)
    assert curve[0] < 1.0 and abs(curve[-50:].mean() - 1 / 3) < 0.02
    assert 1 <= mixing_length(curve) <= 60


def test_autopilot_trains_a_rung_and_does_not_redo_it(toy, tmp_path) -> None:
    _, model, st = toy
    ladder = Ladder(model, st, TOY_LEARNED, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path)
    ladder, record = autotrain_rung(ladder, 1, tmp_path, TINY, log=_quiet)
    assert record["phase"] == "B" and record["final"]["solved"] == 1.0
    assert (tmp_path / "rung01_twist.train.json").exists() and (tmp_path / "rung01_twist.pt").exists()
    assert ladder.ready()

    again = Ladder(model, st, TOY_LEARNED, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path)
    updates = again.rungs[1].heuristic.update
    _, record2 = autotrain_rung(again, 1, tmp_path, TINY, log=_quiet)
    if record["status"] == "done":
        assert again.rungs[1].heuristic.update == updates                    # finished: not trained again
    assert record2["final"]["solved"] == 1.0


def test_a_given_bridge_is_played_before_the_tests(toy, tmp_path) -> None:
    """A designed rung brings its actions and its bridge words. It is tested on the states the solver hands its network: after the
    bridge, never on states its actions cannot reach."""
    _, model, st = toy
    plain = Ladder(model, st, TOY_LEARNED, mitm_radius=4, log=_quiet).build().rungs[1]
    changed = plain.quotient.step_all(plain.quotient.goal[None])[0][:, 0] != plain.quotient.goal[0]
    words = [[int(m) for m in w] for w in plain.actions.words]
    spec = replace(TOY_LEARNED[1], action_words=[w for w, c in zip(words, changed) if not c],
                   bridge_words=[words[int(np.argmax(changed))]])
    ladder = Ladder(model, st, [TOY_LEARNED[0], spec], mitm_radius=4, log=_quiet).build(cache_dir=tmp_path)
    ladder, record = autotrain_rung(ladder, 1, tmp_path, TINY, log=_quiet)
    assert record["bridge"]["states_bridged"] > 0 and record["bridge"]["unbridgeable"] == 0
    assert record["final"]["solved"] == 1.0 and not record["repairs"]


def test_action_repair_rebuilds_the_rung_and_keeps_the_network(toy, tmp_path) -> None:
    """Force the second repair (more actions) by allowing no walk repairs and a target nothing can reach."""
    _, model, st = toy
    ladder = Ladder(model, st, TOY_LEARNED, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path)
    cfg = replace(TINY, target=2.0, max_walk_repairs=0, max_width_repairs=0, max_minutes=0.6, stall_tests=1,
                  min_updates_per_repair=1)
    ladder, record = autotrain_rung(ladder, 1, tmp_path, cfg, log=_quiet)
    kinds = [r["kind"] for r in record["repairs"]]
    assert kinds[:1] == ["actions"]
    assert ladder.specs[1].max_actions == 128 and ladder.specs[1].max_bridges == 512
    assert record["fingerprint"] == ladder.rungs[1].info["fingerprint"]["actions"]


def test_one_command_on_a_hand_written_ladder(toy, tmp_path, capsys) -> None:
    puzzle, _, _ = toy
    toy_entry = get_puzzle("toy")
    entry = PuzzleEntry("toy", toy_entry.title, toy_entry.build, lambda: {"learned": TOY_LEARNED}, toy_entry.notation)
    cfg = AutoConfig(ladder="learned", radius=4, train=TINY, accept=QUICK_ACCEPT)
    summary = run_auto(entry, tmp_path, cfg, log=_quiet)
    assert summary["verdict"] == "PASS"
    for name in ("ladder.json", "acceptance.json", "report.md", "run.json", "auto.log"):
        assert (tmp_path / name).exists(), name
    assert json.loads((tmp_path / "ladder.json").read_text())["source"] == "registered:learned"
    assert "PASS" in (tmp_path / "report.md").read_text()
    again = run_auto(entry, tmp_path, cfg, log=_quiet)                         # everything resumes from files
    assert again["verdict"] == "PASS"
    assert again["started"] == summary["started"] and again["invocations"] == 2   # the time of both runs counts
    assert again["minutes"] >= summary["minutes"] and "over 2 runs" in (tmp_path / "report.md").read_text()

    # the command accept on the run folder: specs and build radius come from its ladder.json, so the trained rungs are used as
    # they are; another radius is refused rather than rebuilding every rung
    files = sorted(p.name for p in (tmp_path / "rungs").iterdir())
    out = tmp_path / "cli_acceptance.json"
    command = ["accept", str(tmp_path), "--test", "8n_50dmin_200dmax_20sec_20sec2", "--out", str(out)]
    assert main(command) == 0
    assert json.loads(out.read_text())["verdict"] == "PASS"
    assert sorted(p.name for p in (tmp_path / "rungs").iterdir()) == files      # nothing rebuilt or set aside
    capsys.readouterr()
    assert main([*command, "--radius", "5"]) == 2
    assert "radius 4" in capsys.readouterr().err


def test_one_command_with_an_automatic_ladder(tmp_path) -> None:
    cfg = AutoConfig(ladder="auto", radius=4, propose_radius=4, train=TINY, accept=QUICK_ACCEPT)
    summary = run_auto(get_puzzle("toy"), tmp_path, cfg, log=_quiet)
    assert summary["verdict"] == "PASS"
    assert summary["stages"]["ladder"]["rungs"] == ["first"]                 # the whole toy fits one exact table


def test_a_test_stops_early_only_after_a_failure(toy, monkeypatch) -> None:
    """With no time budget left, a test still runs to the end while every state is solved, and stops once one
    has failed: a weak network costs little, a perfect one is always checked on every state."""
    import numpy as np


    _, model, st = toy
    ladder = Ladder(model, st, TOY_LEARNED, mitm_radius=4, log=_quiet).build()
    q = ladder.rungs[1].quotient
    value = make_value(q, "cpu", res_dim=16, num_blocks=1)
    goal = q.goal[None, :]
    other = q.step(goal, 0)                                        # one action away: not the goal
    monkeypatch.setattr(value.search, "once", lambda guide, start, *a, **kw:
                        Solution([], 0.0) if bool(guide.env.is_goal(start[None])[0]) else None)

    # budget -1: already spent (a zero budget can read as unspent on a coarse clock)
    perfect = solve_states(value, np.repeat(goal, 20, axis=0), 64, 0.3, 5.0, give_up=8, budget=-1.0)
    assert perfect["complete"] and perfect["tested"] == 20 and perfect["solved"] == 1.0
    some = np.concatenate([np.repeat(goal, 10, axis=0), np.repeat(other, 20, axis=0)])
    mixed = solve_states(value, some, 64, 0.3, 5.0, give_up=8, budget=-1.0)
    assert not mixed["complete"] and mixed["tested"] == 11 and mixed["solved"] == 10 / 11
    assert mixed["time_cap"] == 5.0

    # with time in proportion to the moves a failing state can take long, so a test of a network that solves
    # nothing stops as soon as the budget is gone, and the final test stops after a number of failures
    none = np.repeat(other, 20, axis=0)
    spent = solve_states(value, none, 64, 0.3, 5.0, give_up=8, budget=-1.0)
    assert spent["tested"] == 1 and spent["solved"] == 0.0
    assert solve_states(value, none, 64, 0.3, 5.0, give_up=8)["tested"] == 8     # no budget: the first 8 decide
    final = solve_states(value, some, 64, 0.3, 5.0, give_up=len(some), max_failures=3)
    assert final["tested"] == 13 and final["solved"] == 10 / 13


def test_the_autopilot_gives_tests_time_in_proportion_to_the_moves(toy, tmp_path, monkeypatch) -> None:
    """Every test of the rung, the final one included, allows the time of ``time_per_state``."""
    import deeprubik.ladder.autotrain as at

    _, model, st = toy
    ladder = Ladder(model, st, TOY_LEARNED, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path)
    n = ladder.rungs[1].quotient.n_actions
    calls: list[tuple[bool, float]] = []

    def scripted(value, states, *a, **kw):
        calls.append(("budget" not in kw, a[2]))                    # (the final test?, seconds per state)
        return {"solved": 1.0, "tested": len(states), "n": len(states), "complete": True, "mean_cost": 40.0,
                "mean_actions": 5.0, "seconds_per_state": 0.0, "mean_value": 0.0}

    monkeypatch.setattr(at, "solve_states", scripted)
    cfg = replace(TINY, round_minutes=0.02, max_minutes=5.0, eval_time=10.0, eval_time_moves=max(1, n // 4))
    at.autotrain_rung(ladder, 1, tmp_path, cfg, log=_quiet)
    assert len(calls) >= 2 and calls[-1][0] and not calls[0][0]
    assert all(cap == pytest.approx(10.0 * n / max(1, n // 4)) for _, cap in calls) and calls[0][1] > 10.0


def test_the_best_network_is_kept(toy, tmp_path, monkeypatch) -> None:
    """Phase B keeps training while the cost falls; if later networks score worse, the best one is restored."""
    import deeprubik.ladder.autotrain as at

    _, model, st = toy
    ladder = Ladder(model, st, TOY_LEARNED, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path)
    scores = iter([50.0, 40.0, 45.0, 46.0, 47.0])              # TINY stops after 2 tests without a gain
    seen: list[int] = []

    def scripted(value, states, *a, **kw):
        if "budget" not in kw:                                  # the final test on the other states
            return {"solved": 1.0, "tested": len(states), "n": len(states), "complete": True, "mean_cost": 40.0,
                    "mean_actions": 5.0, "seconds_per_state": 0.0, "mean_value": 0.0, "update": value.update}
        seen.append(value.update)
        return {"solved": 1.0, "tested": len(states), "n": len(states), "complete": True, "mean_cost": next(scores),
                "mean_actions": 5.0, "seconds_per_state": 0.0, "mean_value": 0.0}

    monkeypatch.setattr(at, "solve_states", scripted)
    cfg = replace(TINY, round_minutes=0.02, max_minutes=5.0)
    ladder, record = at.autotrain_rung(ladder, 1, tmp_path, cfg, log=_quiet)
    assert record["status"] == "done" and record["best"]["mean_cost"] == 40.0
    assert ladder.rungs[1].heuristic.update == seen[1]                 # the network of the second test
    assert record["final"]["update"] == seen[1]


def test_the_best_network_is_kept_when_later_ones_fail_states(toy, tmp_path, monkeypatch) -> None:
    """The Maltese ring rung of the designed ladder: its best network was also the last one to solve every test
    state, and every later network failed some states until the time cap. The best one must still be kept."""
    import deeprubik.ladder.autotrain as at

    _, model, st = toy
    ladder = Ladder(model, st, TOY_LEARNED, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path)
    seen: list[int] = []

    def scripted(value, states, *a, **kw):
        row = {"n": len(states), "mean_actions": 5.0, "seconds_per_state": 0.0, "mean_value": 0.0}
        if "budget" not in kw:                                  # the final test on the other states
            return {**row, "solved": 1.0, "tested": len(states), "complete": True, "mean_cost": 40.0,
                    "update": value.update}
        seen.append(value.update)
        if len(seen) <= 2:                                      # every state solved: cost 50, then 40
            return {**row, "solved": 1.0, "tested": len(states), "complete": True, "mean_cost": 60.0 - 10 * len(seen)}
        return {**row, "solved": 0.9, "tested": 10, "complete": False, "mean_cost": 45.0}

    monkeypatch.setattr(at, "solve_states", scripted)
    cfg = replace(TINY, round_minutes=0.02, max_minutes=0.15)  # two full tests never plateau: the time cap ends it
    ladder, record = at.autotrain_rung(ladder, 1, tmp_path, cfg, log=_quiet)
    assert len(seen) > 2 and seen[-1] != seen[1]
    assert record["status"] == "done" and record["best"]["update"] == seen[1]
    assert ladder.rungs[1].heuristic.update == seen[1]
    assert record["final"]["update"] == seen[1] and record["updates"] == seen[1]


@pytest.mark.parametrize("bad", ["no_such_ladder"])
def test_unknown_registered_ladder_is_refused(tmp_path, bad) -> None:
    with pytest.raises(KeyError):
        run_auto(get_puzzle("toy"), tmp_path, AutoConfig(ladder=bad, radius=4), log=_quiet)
