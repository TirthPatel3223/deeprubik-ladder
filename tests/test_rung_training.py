"""Training one rung by hand: rounds, pausing, Q-and-V networks, landing goals, and giving a network to the ladder."""
from __future__ import annotations

import json

import pytest

from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.structure import analyse
from deeprubik.base.checkpoint import load_checkpoint
from deeprubik.base.levers import LeverError
from deeprubik.heuristics import RungQV, RungValue
from deeprubik.heuristics.plan import NetworkPlan
from deeprubik.heuristics.rounds import RoundConfig, SearchTestConfig
from deeprubik.heuristics.testing import beats
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.rung_training import RungRun, RungStatesConfig, copy_network
from deeprubik.ladder.specs import RungSpec
from deeprubik.puzzles.registry import get_puzzle

SMALL = NetworkPlan(net="64H_1B", up="2Kst", tr="256bs_10it")
ROUNDS = RoundConfig(minutes=0.1, round_minutes=0.05, test_states=4, plateau=0)
STATES = RungStatesConfig(final_states=4, min_depth=30, max_depth=60, train_starts=4)
TESTS = SearchTestConfig(width=64)
SPECS = [RungSpec("place", [(0, "multiset")], max_actions=16), RungSpec("twist", [(0, "full")], mode="learned", max_actions=64)]


def _quiet(_message: str) -> None:
    pass


@pytest.fixture(scope="module")
def parts() -> tuple:
    puzzle = get_puzzle("toy").build()
    model = build_point_model(puzzle)
    return model, analyse(model)


@pytest.fixture
def ladder(parts, tmp_path) -> Ladder:
    return Ladder(*parts, SPECS, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path / "rungs")


def _run(ladder: Ladder, path, plan: NetworkPlan = SMALL, rounds: RoundConfig = ROUNDS, **kw) -> RungRun:
    return RungRun(ladder, 1, path, plan, rounds, TESTS, STATES, device="cpu", log=kw.pop("log", _quiet), **kw)


def test_a_run_trains_beside_the_ladder_and_is_installed_when_it_is_better(ladder, tmp_path) -> None:
    run = _run(ladder, tmp_path / "run" / "a.pt")
    record = run.train()
    assert len(record["tests"]) >= 1 and record["rung"] == "twist" and not record["paused"]
    assert ladder.rungs[1].heuristic is None, "the ladder is not touched by training"
    assert run.install()
    assert isinstance(ladder.rungs[1].heuristic, RungValue)
    again = Ladder(ladder.model, ladder.structure, SPECS, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path / "rungs")
    assert again.ready(), "a fresh build finds the installed network"
    assert not run.install(), "the same network is not better than itself"


def test_a_paused_run_goes_on_and_a_fresh_one_keeps_the_old_files(ladder, tmp_path) -> None:
    path = tmp_path / "run" / "a.pt"
    first = _run(ladder, path, rounds=RoundConfig(minutes=0.05, round_minutes=0.05, test_states=4, plateau=0))
    first.train()
    updates = load_checkpoint(path)["update"]
    more = _run(ladder, path)
    assert more.network.update == updates > 0
    record = more.train()
    assert record["tests"][-1]["update"] > updates and record["tests"][0]["update"] <= updates
    fresh = _run(ladder, path, NetworkPlan(net=SMALL.net, up=SMALL.up, tr=SMALL.tr, fresh=True))
    assert fresh.network.update == 0 and list(path.parent.glob("a.pt.stale-*"))


def test_the_pause_file_stops_a_run_without_losing_the_network(ladder, tmp_path) -> None:
    path = tmp_path / "run" / "a.pt"
    messages: list[str] = []

    def log(message: str) -> None:
        messages.append(message)
        if message.startswith("    update"):
            path.with_name("a.pause").touch()

    record = _run(ladder, path, rounds=RoundConfig(minutes=5, round_minutes=5, test_states=4), log=log).train()
    assert record["paused"] and path.exists() and any("paused" in m for m in messages)


def test_levers_turn_a_network_that_is_gone_on_with_but_not_its_size(ladder, tmp_path) -> None:
    path = tmp_path / "run" / "a.pt"
    _run(ladder, path).train()
    run = _run(ladder, tmp_path / "run" / "b.pt", NetworkPlan(up="lhbl_33w", tr="1fs", init=path))
    assert run.network.up_cfg.target_mode == "lhbl" and run.network.up_cfg.walk_max == 33
    assert run.network.tr_cfg.force_sync == 1 and run.network.tr_cfg.batch_size == 256, "the rest stays as it was trained"
    assert run.network.update > 0 and run.network.state.trained_seconds == 0
    with pytest.raises(LeverError, match="size"):
        _run(ladder, tmp_path / "run" / "c.pt", NetworkPlan(net="128H", init=path))
    with pytest.raises(ValueError, match="not the qv network"):
        _run(ladder, tmp_path / "run" / "d.pt", NetworkPlan(kind="qv", init=path))


def test_a_q_network_is_distilled_from_the_ladders_value_network(ladder, tmp_path) -> None:
    with pytest.raises(ValueError, match="teacher"):
        _run(ladder, tmp_path / "q" / "none.pt", NetworkPlan(kind="qv", net="64H_1B", tr="256bs_10it")).train()
    value = _run(ladder, tmp_path / "run" / "a.pt")
    value.train()
    value.install(force=True)
    run = _run(ladder, tmp_path / "q" / "a.pt", NetworkPlan(kind="qv", net="64H_1B", up="2Kst_0sfrom_2sn_64sb", tr="256bs_10it"))
    record = run.train()
    assert isinstance(run.network, RungQV) and run.network.walk_max == value.network.walk_max
    assert record["reference"]["name"] == "teacher" and "vs_reference" in record["tests"][-1]
    assert not run.install(), "a Q network does not replace a value network by itself"
    assert run.install(force=True) and isinstance(ladder.rungs[1].heuristic, RungQV)


def test_an_exact_rung_has_nothing_to_train(ladder, tmp_path) -> None:
    with pytest.raises(ValueError, match="exact table"):
        RungRun(ladder, 0, tmp_path / "a.pt", log=_quiet)
    with pytest.raises(ValueError, match="last rung"):
        _run(ladder, tmp_path / "a.pt", goal="landing")


def test_a_network_carries_over_to_the_same_graph_only(ladder, parts, tmp_path) -> None:
    run = _run(ladder, tmp_path / "run" / "a.pt")
    run.train()
    run.install(force=True)
    old_record = {"fingerprint": "x", "status": "done", "rung": "twist"}
    (tmp_path / "rungs" / "rung01_twist.train.json").write_text(json.dumps(old_record))
    renamed = [SPECS[0], RungSpec("corners", [(0, "full")], mode="learned", max_actions=64)]
    other = Ladder(*parts, renamed, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path / "other")
    copy_network(ladder, 1, other, 1, log=_quiet)
    assert other.ready() and other.rungs[1].heuristic.update == ladder.rungs[1].heuristic.update
    record = json.loads((tmp_path / "other" / "rung01_corners.train.json").read_text())
    assert record["rung"] == "corners" and record["fingerprint"] == other.network_fingerprint(1)
    fewer = [SPECS[0], RungSpec("twist", [(0, "full")], mode="learned", max_actions=8)]
    small = Ladder(*parts, fewer, mitm_radius=4, log=_quiet).build(cache_dir=tmp_path / "small")
    with pytest.raises(ValueError, match="not the same graph"):
        copy_network(ladder, 1, small, 1, log=_quiet)


def test_beats() -> None:
    row = lambda solved, cost, value=0.0: {"solved": solved, "mean_cost": cost, "mean_value": value}  # noqa: E731
    assert beats(row(1.0, 50.0), None) and not beats(row(0.0, None), None)
    assert beats(row(1.0, 60.0), row(0.9, 50.0)) and not beats(row(0.9, 40.0), row(1.0, 50.0))
    assert beats(row(1.0, 49.0), row(1.0, 50.0)) and not beats(row(1.0, 50.5), row(1.0, 50.0))
    assert beats(row(1.0, 50.5, 40.0), row(1.0, 50.0, 20.0), by_values=True)
