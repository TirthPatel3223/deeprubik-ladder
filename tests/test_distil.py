"""Distilling teachers into one token network (deeprubik/tokens/distil): labels, search states, pools, losses, shares, runs."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from deeprubik.base.levers import lever_specs
from deeprubik.tokens.distil import run as distil_run
from deeprubik.tokens.distil import states as distil_states
from deeprubik.tokens.distil.catalog import LESSONS, SETS, lesson_names
from deeprubik.tokens.distil.config import (
    STUDENT,
    CheckConfig,
    DistilConfig,
    FitConfig,
    StatesConfig,
    SteerConfig,
    StopConfig,
)
from deeprubik.tokens.distil.losses import DistilLoss
from deeprubik.tokens.distil.pools import Pool, ReplayBuffer, make_pool
from deeprubik.tokens.distil.run import STUDENT_SEED, DistilRun
from deeprubik.tokens.distil.states import Recorder, beam_states, frontier_states, search_states
from deeprubik.tokens.distil.steering import cap_shares, mean_regrets, regret_shares, screen_progress, screen_weight
from deeprubik.tokens.net import TokenNet
from deeprubik.tokens.value import TokenValue
from deeprubik.whole.search import phased_beam_search
from deeprubik.whole.sources import CORPUS
from tests.small_tokens import DEVICE, built_here

SMALL = replace(STUDENT, d=64, layers=2, heads=4)
Q_HEAD = ("u.", "mu.", "a_e.", "a_x.", "a_p.", "a_out.")


def _lessons(*names: str):
    return built_here(lambda: {name: LESSONS[name].task(DEVICE) for name in names},
                      *(CORPUS / "ladders" / name for name in names if name.startswith("pg_")))


@pytest.fixture(scope="module")
def two():
    """A puzzle with a ladder, and a sliding puzzle, whose moves can be blocked."""
    return _lessons("pg_2x2x2", "tiles_8")


@pytest.fixture(scope="module")
def cube(two):
    return two["pg_2x2x2"]


@pytest.fixture(scope="module")
def multi():
    """Puzzles of several phases: the Pyraminx (tables only) and the 3x3x3 (learned rungs and a table)."""
    return _lessons("pg_pyraminx", "pg_3x3x3")


def _student(tasks, seed: int = 0, **settings) -> tuple[TokenNet, dict[str, TokenValue]]:
    torch.manual_seed(seed)
    net = TokenNet(replace(SMALL, **settings)).to(DEVICE)
    return net, {name: TokenValue(net, task.env, task.baseline, amp=False) for name, task in tasks.items()}


def _own(task, n: int) -> torch.Tensor:
    states = task.sampler.sample(n)
    return states[~task.env.is_goal(states)]


def _starts(task, n: int, seed: int = STUDENT_SEED) -> list[torch.Tensor]:
    return [task.env.from_visible(state) for state in task.source.scrambles(seed, n)]


# -- pools -----------------------------------------------------------------------------------------------------------

def test_pool_labels(two) -> None:
    """The values in a pool are the teacher's, of the states and of their best children; the tiles' best children are legal."""
    for task in two.values():
        env = task.env
        pool = make_pool(task, 3000, None)
        assert torch.allclose(pool.v, task.teacher(pool.states))
        assert torch.allclose(pool.best_v, task.teacher(env.step(pool.states, pool.best)))
        assert torch.all(pool.best_v <= pool.v - 1 + 1e-4)                # each move costs 1: a best child is closer
        for k, a, b in pool.slices:
            legal = env.legal(pool.states[a:b], k)
            if legal is not None:
                at = (env.phase_actions[k][None, :] == pool.best[a:b, None]).float().argmax(1)
                assert bool(legal.gather(1, at[:, None]).all())


def test_q_labels_in_the_pool(two) -> None:
    """``keep_q`` keeps the teacher's value of every child, for the walk rows and the student's own rows alike."""
    for task in two.values():
        env = task.env
        torch.manual_seed(3)
        pool = make_pool(task, 2000, None, _own(task, 200), 0.2, keep_q=True)
        assert pool.slices[0][1] == 0 and pool.slices[-1][2] == len(pool)
        assert all(x[2] == y[1] for x, y in zip(pool.slices, pool.slices[1:]))
        assert pool.q is not None
        for (k, a, _b), q in zip(pool.slices, pool.q):
            states = pool.states[a:a + 50]
            kids = env.children(states, k)
            want = env.phase_costs[k][None, :] + task.teacher(kids.reshape(-1, kids.shape[-1])).reshape(states.shape[0], -1)
            got = q[:50].float()
            possible = torch.isfinite(got)
            assert bool(possible.any(1).all()) and torch.allclose(got[possible], want[possible], atol=0.1)
            legal = env.legal(states, k)
            assert legal is None or torch.equal(possible, legal)
    assert make_pool(two["pg_2x2x2"], 500, None).q is None


def test_student_states_in_the_pool(cube) -> None:
    """The student's states are labelled by the teacher and get their share of the draws."""
    torch.manual_seed(1)
    own = _own(cube, 300)
    pool = make_pool(cube, 3000, None, own, 0.25)
    a = pool.own_from
    assert a is not None and len(pool) - a == own.shape[0]
    assert sorted(map(tuple, pool.states[a:].tolist())) == sorted(map(tuple, own.tolist()))
    assert torch.allclose(pool.v[a:], cube.teacher(pool.states[a:]))
    for rungs in (None, np.ones(cube.env.K) / cube.env.K):
        rows = pool.draw(4000, rungs)
        assert rows.size == 4000 and int((rows >= a).sum()) == 1000 and int(rows.max()) < len(pool)
    plain = make_pool(cube, 3000, None, own, 0.0)
    assert plain.own_from is None and plain.draw(100).max() < len(plain)


def test_row_phases_and_rung_weights(multi) -> None:
    """The phases a pool knows on the host are the states'; rung weights decide how many rows each phase gives."""
    for task in multi.values():
        env = task.env
        torch.manual_seed(8)
        pool = make_pool(task, 3000, None, _own(task, 500), 0.3)
        assert (pool.row_phase == env.phase(pool.states).cpu().numpy()).all()
        assert len(set(pool.row_phase.tolist())) == env.K
        only_last = np.zeros(env.K)
        only_last[-1] = 1.0
        plain = Pool(pool.states, pool.v, pool.best, pool.best_v, pool.slices)
        assert set(plain.row_phase[plain.draw(500, only_last)].tolist()) == {env.K - 1}


def test_replay_buffer() -> None:
    """The buffer keeps the newest states, oldest dropped first; a sample has no repeats."""
    def numbered(a: int, b: int) -> torch.Tensor:
        return torch.arange(a, b, dtype=torch.uint8)[:, None].repeat(1, 3)

    buffer = ReplayBuffer(8)
    assert len(buffer) == 0
    buffer.add(numbered(0, 10))
    assert buffer.states[:, 0].tolist() == list(range(2, 10))
    buffer.add(numbered(10, 16))
    assert buffer.states[:, 0].tolist() == list(range(8, 16))
    some = buffer.sample(5, torch.device("cpu"))
    assert some.shape == (5, 3) and len(set(some[:, 0].tolist())) == 5
    assert buffer.sample(100, torch.device("cpu")).shape[0] == 8


# -- the states of searches ------------------------------------------------------------------------------------------

def test_teacher_states_are_shared_among_the_scrambles(cube, monkeypatch) -> None:
    """By default the first search's first states fill the cap; ``even`` gives every search its share, drawn from the whole of
    that search."""
    def fake_search(_env, value, start, *_args, **_kw):                   # 40 steps of 100 states marked (start, step)
        for step in range(40):
            value(torch.tensor([[int(start), step]]).repeat(100, 1))

    class OnePhase:
        K = 1

        @staticmethod
        def phase(x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], dtype=torch.long)

    class FakeTask:
        env, max_steps, time_limit = OnePhase(), 40, 60.0
        beam = staticmethod(lambda width: None)
        teacher = staticmethod(lambda x: x[:, 0])

    monkeypatch.setattr(distil_states, "search_once", fake_search)
    torch.manual_seed(0)
    first = search_states(FakeTask(), [0, 1, 2, 3], keep=1.0, cap=2000)
    assert first.shape[0] == 2000 and set(first[:, 0].tolist()) == {0} and int(first[:, 1].max()) == 19
    even = search_states(FakeTask(), [0, 1, 2, 3], keep=1.0, cap=2000, even=True)
    assert even.shape[0] == 2000
    for i in range(4):
        steps = even[even[:, 0] == i][:, 1]
        assert steps.shape[0] == 500
        assert float((steps >= 20).float().mean()) == pytest.approx(0.5, abs=0.1)     # late states as likely as early ones


def test_recorder_caps_each_phase(multi) -> None:
    task = multi["pg_pyraminx"]
    states = task.sampler.sample(4000)
    recorder = Recorder(task.teacher, task.env, keep=1.0, cap=300)
    assert torch.equal(recorder(states), task.teacher(states))
    counts = torch.bincount(task.env.phase(recorder.states()), minlength=task.env.K)[:task.env.K]
    assert int(counts.max()) <= 300 // task.env.K and int(counts.min()) > 0


def test_beam_states_are_what_the_search_keeps(cube) -> None:
    """Watching the beams does not change a search; the states are what its search kept, at most the cap."""
    env, start, cfg = cube.env, _starts(cube, 1)[0], cube.beam(16)
    beams: list[torch.Tensor] = []
    settings = dict(width=16, weight=cfg.weight, max_steps=cube.max_steps, rung_keys=True)
    assert phased_beam_search(env, cube.teacher, start, on_beam=beams.append, **settings) == \
        phased_beam_search(env, cube.teacher, start, **settings)
    assert beams and all(0 < b.shape[0] <= 16 for b in beams)

    states, log = beam_states(env, cube.teacher, [start], cfg, cube.max_steps, 60.0, 10_000)
    assert (log.searched, log.solved) == (1, 1) and torch.equal(states, torch.cat(beams))
    assert beam_states(env, cube.teacher, [start], cfg, cube.max_steps, 60.0, 20)[0].shape[0] == 20
    states, log = beam_states(env, cube.teacher, [start], cfg, cube.max_steps, 0.0, 20)
    assert log.searched == 0 and states.numel() == 0


def test_frontier_states_record_what_the_search_sees(cube) -> None:
    """Kept states, one unselected child of each in the same order, and the valued states; a search stops at its own limit."""
    env, starts, cfg = cube.env, _starts(cube, 3), cube.beam(16)
    torch.manual_seed(0)
    (kept, free, short), log = frontier_states(env, cube.teacher, starts, cfg, cube.max_steps, 60.0, 30.0, 8)
    assert (log.searched, log.solved, log.capped) == (3, 3, 0)
    assert kept.shape[0] == free.shape[0] > 0 and short.shape[0] > 0
    for parent, child, k in zip(kept, free, env.phase(kept).tolist()):
        assert bool((env.children(parent[None], k)[0] == child).all(1).any())
    assert not bool(env.is_goal(kept).any())
    _, log = frontier_states(env, cube.teacher, starts, cfg, cube.max_steps, 60.0, 0.0, 8)
    assert log.capped == log.searched == 3 and log.solved == 0
    _, log = frontier_states(env, cube.teacher, starts, cfg, cube.max_steps, 0.0, 30.0, 8)
    assert log.searched == 0


def test_frontier_states_with_the_q_head(cube) -> None:
    """With the Q head shortlisting, V values at most rerank x width states a step, and the shortlist is sampled."""
    value = _student({"cube": cube})[1]["cube"]
    valued: list[int] = []

    def watched(states: torch.Tensor) -> torch.Tensor:
        valued.append(states.shape[0])
        return value.value(states)

    sets, log = frontier_states(cube.env, watched, _starts(cube, 1), cube.beam(16, rerank=2), cube.max_steps, 30.0, 30.0, 5,
                                child_score=value.child_score)
    assert log.searched == 1 and valued and max(valued) <= 32
    assert 0 < sets.short.shape[0] <= 5 * len(valued)


def test_no_scramble_is_used_twice(cube) -> None:
    """The student's scrambles are none of the test states', the held-out ones' or the teacher's."""
    fixed = {tuple(state.tolist()) for seed in (distil_run.SCREEN_SEED, distil_run.HELD_OUT_SEED, distil_run.TRAIN_SEED)
             for state in cube.source.scrambles(seed, 4)}
    for step in (0, 500, 25_572):
        assert not fixed & {tuple(state.tolist()) for state in cube.source.scrambles(STUDENT_SEED + step, 4)}


# -- the loss --------------------------------------------------------------------------------------------------------

def test_accumulation_is_one_big_batch(cube) -> None:
    """Four micro-batches, each loss weighted by its share, give the gradient of one batch: the network has no batch
    statistics."""
    net, values = _student({"cube": cube})
    value = values["cube"]
    pool = make_pool(cube, 4000, None)
    states, target = pool.states[:2048], pool.v[:2048]

    def gradient(parts: int) -> torch.Tensor:
        net.zero_grad(set_to_none=True)
        for x, y in zip(states.chunk(parts), target.chunk(parts)):
            r = value.encode(x).r
            (F.smooth_l1_loss(r.float() / cube.env.scale, (y - value.potential(x)) / cube.env.scale) / parts).backward()
        return torch.cat([p.grad.reshape(-1) for p in net.parameters() if p.grad is not None])

    assert torch.allclose(gradient(1), gradient(4), rtol=1e-4, atol=1e-6)


def test_children_are_labelled_with_the_teachers_values(multi, two) -> None:
    for task in (multi["pg_3x3x3"], two["tiles_8"]):
        torch.manual_seed(9)
        np.random.seed(9)
        pool = make_pool(task, 2000, None)
        loss = DistilLoss(task, _student({"x": task})[1]["x"], FitConfig(best_child=0.25))
        rows = pool.draw(512)
        kids, v = loss._children(pool, rows, torch.as_tensor(rows, device=DEVICE))
        assert torch.allclose(v, task.teacher(kids), atol=1e-3)
        best = (kids == task.env.step(pool.states[rows], pool.best[rows])).all(1).float().mean()
        assert 0.2 < float(best) < 0.6                     # a quarter by choice, more because several can be best


@pytest.mark.parametrize("settings", [dict(q_weight=0.0), dict(q_weight=1.0), dict(q_weight=1.0, dec_layers=2)])
def test_training_lowers_the_losses(two, settings) -> None:
    """V learns on both puzzles at once. The Q head learns only when it is asked to, by the MLP or the decoder, and the blocked
    moves of the sliding puzzle carry no loss."""
    np.random.seed(0)
    cfg = FitConfig(q_weight=settings["q_weight"])
    net, _ = _student(two, dec_layers=settings.get("dec_layers", 0))
    values = {name: TokenValue(net, task.env, task.baseline) for name, task in two.items()}
    losses = {name: DistilLoss(task, values[name], cfg) for name, task in two.items()}
    pools = {name: make_pool(task, 8000, None, keep_q=True) for name, task in two.items()}
    head = {name: p.detach().clone() for name, p in net.named_parameters()
            if name.startswith(Q_HEAD if not net.cfg.dec_layers else ("dec.", "act_in.", "a_hid.", "a_out."))}
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    log: dict[str, list[float]] = {}
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        for name in two:
            loss = losses[name](pools[name], 256)
            (loss.total * 0.5).backward()
            for part, x in loss.parts.items():
                log.setdefault(f"{name} {part}", []).append(float(x.detach()))
        opt.step()
    assert set(log) == {f"{name} {part}" for name in two for part in (("v", "q") if cfg.q_weight else ("v",))}
    for part, values_ in log.items():
        assert np.mean(values_[-20:]) < 0.8 * np.mean(values_[:3]), part
    changed = {name for name, p in net.named_parameters() if name in head and not torch.equal(p.detach(), head[name])}
    assert changed == (set(head) if cfg.q_weight else set())


def test_q_loss_absolute_weight(cube) -> None:
    """``q_absolute`` changes only the absolute term of the Q head's loss."""
    value = _student({"cube": cube})[1]["cube"]
    torch.manual_seed(5)
    pool = make_pool(cube, 500, None, keep_q=True)
    found = []
    for weight in (0.0, 0.5, 1.0):
        torch.manual_seed(6)
        np.random.seed(6)
        found.append(float(DistilLoss(cube, value, FitConfig(q_weight=1.0, q_absolute=weight))(pool, 128).parts["q"].detach()))
    assert found[0] < found[1] < found[2]
    assert found[2] - found[1] == pytest.approx(found[1] - found[0], rel=1e-3)


# -- shares ----------------------------------------------------------------------------------------------------------

def test_screen_weights() -> None:
    """Excess length is compared on the states both solved; weights stay between the floor and the cap."""
    student = [{"solved": True, "length": 12}, {"solved": False}, {"solved": True, "length": 30}, {"solved": True, "length": 9}]
    teacher = [{"solved": True, "length": 10}, {"solved": True, "length": 50}, {"solved": True, "length": 30},
               {"solved": False}]
    unsolved, excess = screen_progress(student, teacher)
    assert unsolved == pytest.approx(0.25) and excess == pytest.approx(42 / 40 - 1)                # states 0 and 2 only
    assert screen_progress([{"solved": False}], [{"solved": True, "length": 5}]) == (1.0, None)
    cfg = SteerConfig(floor=0.03, cap=0.5)
    assert screen_weight({"unsolved": 0.0, "excess": 0.0}, cfg) == 0.03                            # learned: the floor
    assert screen_weight({"unsolved": 0.0, "excess": 0.10}, cfg) == pytest.approx(0.10)
    assert screen_weight({"unsolved": 0.125, "excess": 0.98}, cfg) == 0.5
    # a result written before the excess was kept: the mean lengths
    assert screen_weight({"solved": 16, "n": 16, "mean_length": 52.8, "teacher_length": 48.0}, cfg) == pytest.approx(0.10)


def test_regret_shares_go_to_what_can_improve() -> None:
    """A rung above what another run achieved gets the training; an equal one gets only its uniform part."""
    def diagnosis(a0: float, a1: float, b0: float) -> dict:
        return {"tasks": {"a": {"0": {"regret": a0}, "1": {"regret": a1}}, "b": {"0": {"regret": b0}}}}

    cfg = SteerConfig(by="regret", uniform=0.2, noise=0.0, window=2, cap=0.95)
    reference = mean_regrets([diagnosis(1.0, 1.0, 3.0)], 1)
    shares = regret_shares([diagnosis(1.0, 2.0, 3.0)] * 2, reference, {"a": [10, 10], "b": [10]}, cfg)
    assert shares.puzzles["a"] == pytest.approx(0.9) and shares.puzzles["b"] == pytest.approx(0.1)
    assert shares.rungs["a"].tolist() == pytest.approx([0.05 / 0.9, 0.85 / 0.9])
    assert cap_shares({"a": 0.8, "b": 0.1, "c": 0.1}, 0.5) == pytest.approx({"a": 0.5, "b": 0.25, "c": 0.25})


# -- whole runs ------------------------------------------------------------------------------------------------------

def _config(source: str, **fit) -> DistilConfig:
    return DistilConfig(
        FitConfig(**{**dict(minutes=0.12, batch_size=128, q_weight=0.5, warmup=5, mix="quota", min_micro=16), **fit}),
        StatesConfig(source=source, pool=1500, round_minutes=0.03, cap=600, scrambles=1, head="q", width=16, seconds=0.5,
                     start_minutes=0.0, buffer_min=10, buffer_draw=200),
        SteerConfig(by="regret" if source == "frontier" else "screen"),
        StopConfig(rule="plateau" if source == "frontier" else "clock", min_minutes=0.0, patience=1, gain=0.99, lr_drops=1,
                   gate_states=1),
        CheckConfig(diag_minutes=0.05, diag_states=50, screen_minutes=0.06, states=2, width=64, head="q", time_factor=0.02))


@pytest.fixture
def half_second_steps(monkeypatch) -> None:
    """A run's clock on which a training step takes half a second and nothing else takes any time: how many steps a run gets
    then does not depend on how busy the computer is."""
    now, step = [1e6], DistilRun.train_step

    def timed(self: DistilRun, sums: dict) -> None:
        step(self, sums)
        now[0] += 0.5

    monkeypatch.setattr("deeprubik.tokens.distil.run.time", SimpleNamespace(time=lambda: now[0]))
    monkeypatch.setattr(DistilRun, "train_step", timed)


@pytest.mark.parametrize("source", ["teacher", "both", "frontier"])
def test_a_run_pauses_resumes_and_finishes(two, tmp_path, source, half_second_steps) -> None:
    tasks, cfg = list(two.values()), _config(source)
    logged: list[str] = []

    def make(**more) -> DistilRun:
        return DistilRun(tasks, cfg, tmp_path, "small", SMALL, log=logged.append, **more)

    first = make()
    assert first.run(pause_at=0.04) is None                                     # paused, and saved
    assert first.step > 0 and first.files.resume.exists() and not first.files.record.exists()
    second = make()
    assert second.step == first.step and second.seen == first.seen
    assert all(torch.equal(p, q) for p, q in zip(first.net.parameters(), second.net.parameters()))
    record = second.run()
    assert record is not None and record["steps"] > first.step and second.finished
    assert [row["label"] for row in record["screens"]][-1] == "final"
    assert all(result["n"] == 2 for result in record["screens"][-1]["tasks"].values())
    assert all(two[name].source.metric for name in record["tasks"])
    if source != "teacher":
        assert second.progress["student_search"]
    if source == "frontier":
        assert all(len(buffer) for buffer in second.buffers.values()) and second.stopping["events"]
    assert make().finished                                                       # a finished run stays finished
    with pytest.raises(ValueError, match="another network"):
        DistilRun(tasks, cfg, tmp_path, "small", replace(SMALL, layers=1), log=logged.append)
    assert make(fresh=True).step == 0


def test_pausing_does_not_bring_the_plateau_nearer(two, tmp_path, half_second_steps) -> None:
    """Every resumed run starts with a diagnostic. Without training since the last one it must not count as a try without gain:
    resuming three times would otherwise lower the learning rate and end this run."""
    cfg = replace(_config("teacher", minutes=10.0), stop=_config("frontier").stop)

    def resumed() -> DistilRun:
        return DistilRun([two["tiles_8"]], cfg, tmp_path, "pauses", SMALL, log=lambda _m: None)

    first = resumed()
    assert first.run(pause_at=0.04) is None and first.stopping["waste"] == []    # an untrained network is not judged
    for _ in range(3):
        again = resumed()
        assert again.run(pause_at=0.0) is None                                   # one step, and paused again
    assert again.step == first.step + 3 and len(again.stopping["waste"]) == 1 and not again.stopping["events"]
    last = resumed()
    assert last.run() is not None and last.clock.minutes < 1.0                   # training does count, and ends the run
    assert [event["action"][:4] for event in last.stopping["events"]] == ["lear", "stop"]


def test_a_pause_file_stops_a_run_and_a_stop_file_ends_it(two, tmp_path) -> None:
    tasks = [two["tiles_8"]]
    cfg = _config("teacher", minutes=10.0)
    run = DistilRun(tasks, cfg, tmp_path, "files", SMALL, log=lambda _m: None)
    run.files.pause.touch()
    assert run.run() is None                                                     # before the first screen's first search
    run.files.pause.unlink()
    run.files.stop.touch()
    again = DistilRun(tasks, replace(cfg, check=replace(cfg.check, screen_minutes=99.0)), tmp_path, "files", SMALL,
                      log=lambda _m: None)
    assert again.run() is not None and again.clock.minutes < 1.0


def test_starting_from_a_network_with_another_head(two, tmp_path) -> None:
    """From a network with the MLP advantage head to one with a decoder: every trained tensor loads, the decoder's are new and
    get their own learning rate, and A starts at 0 again. The run still continues without naming the network again."""
    tasks = [two["tiles_8"]]
    old, _ = _student(two)
    with torch.no_grad():
        old.a_out.weight.normal_(0, 0.1)
    path = tmp_path / "old.pt"
    torch.save({"net": old.state_dict(), "config": vars(old.cfg)}, path)
    cfg = _config("teacher", new_lr=2.5)
    decoder = replace(SMALL, dec_layers=2, d_dec=32)
    run = DistilRun(tasks, cfg, tmp_path, "decoder", decoder, init=path, log=lambda _m: None)
    assert {"a_out.weight", "a_out.bias", "act_in.weight", "dec.0.q.weight", "dec.1.kv.weight"} <= run.new_tensors
    assert not any(name.startswith(("blocks.0.", "inp.", "v1.", "v2.", "u.", "mu.")) for name in run.new_tensors)
    assert torch.count_nonzero(run.net.a_out.weight) == 0 and torch.count_nonzero(run.net.a_out.bias) == 0
    now = run.net.state_dict()
    assert all(torch.equal(now[name], p) for name, p in old.state_dict().items() if name in now and name not in run.new_tensors)
    assert [group["lr_mult"] for group in run.opt.param_groups] == [1.0, 2.5]
    assert {id(p) for p in run.opt.param_groups[1]["params"]} == \
        {id(p) for name, p in run.net.named_parameters() if name in run.new_tensors}
    assert run.run(pause_at=0.02) is None
    again = DistilRun(tasks, cfg, tmp_path, "decoder", decoder, log=lambda _m: None)
    assert again.step == run.step and again.new_tensors == run.new_tensors and again.started_trained

    same = DistilRun(tasks, cfg, tmp_path, "same", SMALL, init=path, log=lambda _m: None)
    assert not same.new_tensors and torch.equal(same.net.a_out.weight, old.a_out.weight) and len(same.opt.param_groups) == 1


# -- settings --------------------------------------------------------------------------------------------------------

def test_lessons_and_levers() -> None:
    assert lesson_names("smoke, tiles_15,pg_2x2x2") == ["pg_2x2x2", "pg_skewb", "tiles_8", "tiles_15"]
    with pytest.raises(ValueError, match="unknown puzzle"):
        lesson_names("pg_9x9x9")
    assert {name for names in SETS.values() for name in names} <= set(LESSONS)
    for cfg in (FitConfig, StatesConfig, SteerConfig, StopConfig, CheckConfig):
        assert lever_specs(cfg)
