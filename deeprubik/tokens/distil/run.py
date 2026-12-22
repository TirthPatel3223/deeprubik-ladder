"""A distillation run: one token network taught by many teachers, resumable at any moment.

    rounds of ``round_minutes``: the student searches (if its own states are wanted), every puzzle's states are labelled
        steps: micro-batches of one puzzle each, their gradients added up to one batch, so nothing is padded; the network has no
               batch statistics, so that is the same update as one big batch, whatever the network's size
        diagnostics and screens now and then; they set the puzzles' shares of the training, and may end it
    a last full screen

**Pausing.** ``<tag>.pause`` saves and exits, as does Ctrl+C or reaching ``pause_at`` minutes; the same command continues.
``<tag>.stop`` ends the training early and goes on to the last screen. Everything is in ``<out>/<tag>.*``: the network (``.pt``),
what is needed to continue (``.resume.pt``), the diagnostics and screens so far (``.progress.json``) and the final record
(``.json``). A teacher's searches of the test states are kept in ``teacher_<puzzle>_w<width>.json`` for every run.
"""
from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deeprubik.base.checkpoint import load_checkpoint, save_checkpoint
from deeprubik.base.trainer import cosine_factor
from deeprubik.tokens.distil.config import STUDENT, DistilConfig
from deeprubik.tokens.distil.losses import DistilLoss
from deeprubik.tokens.distil.measure import diagnostics, run_searches
from deeprubik.tokens.distil.pools import Pool, ReplayBuffer, make_pool
from deeprubik.tokens.distil.states import SearchLog, beam_states, frontier_states, label, search_states
from deeprubik.tokens.distil.steering import (
    Regrets,
    Shares,
    mean_regrets,
    regret_shares,
    screen_progress,
    screen_weight,
    size_shares,
    waste,
)
from deeprubik.tokens.net import TokenNet, TokenNetConfig
from deeprubik.tokens.tasks import DistilTask
from deeprubik.tokens.value import TokenValue

TRAIN_SEED, HELD_OUT_SEED, SCREEN_SEED = 11, 7, 1         # of the scrambles the teacher searches, and of the tests
STUDENT_SEED = 1_000_000                                  # + the step: the student's own scrambles
FRONTIER_SCRAMBLES = 48                                   # more than a round's seconds ever get through


class Paused(Exception):
    """The run saves and exits, to continue when it is started again."""


class RunFiles:
    def __init__(self, folder: str | Path, tag: str) -> None:
        self.folder, self.tag = Path(folder), tag
        self.folder.mkdir(parents=True, exist_ok=True)
        self.network, self.resume = self._named("pt"), self._named("resume.pt")
        self.progress, self.record = self._named("progress.json"), self._named("json")
        self.pause, self.stop = self._named("pause"), self._named("stop")

    def _named(self, ending: str) -> Path:
        return self.folder / f"{self.tag}.{ending}"

    def teacher(self, puzzle: str, width: int) -> Path:
        return self.folder / f"teacher_{puzzle}_w{width}.json"


class Clock:
    """Training time. Networks whose searches differ in speed then get equal training, and the learning rate follows it."""

    def __init__(self, seconds: float = 0.0) -> None:
        self.began = time.time() - seconds

    @property
    def seconds(self) -> float:
        return time.time() - self.began

    @property
    def minutes(self) -> float:
        return self.seconds / 60

    @contextlib.contextmanager
    def testing(self) -> Iterator[None]:
        """What happens inside is not training."""
        began = time.time()
        try:
            yield
        finally:
            self.began += time.time() - began


class Every:
    """Whether ``minutes`` have passed since the last time."""

    def __init__(self, minutes: float, at_once: bool) -> None:
        self.seconds, self.last = 60 * minutes, -math.inf if at_once else time.time()

    def due(self) -> bool:
        return time.time() - self.last > self.seconds

    def done(self) -> None:
        self.last = time.time()


class DistilRun:
    def __init__(self, tasks: Sequence[DistilTask], cfg: DistilConfig, folder: str | Path, tag: str,
                 net: TokenNetConfig | None = None, init: str | Path | None = None, init_buffer: str | Path | None = None,
                 reference: str | Path | None = None, fresh: bool = False, log: Callable[[str], None] | None = None) -> None:
        """``init`` starts from another network's weights; ``init_buffer`` from another run's replay buffers and teacher states;
        ``reference`` is another run's ``.progress.json``, whose last regrets say what is achievable (steering by regret)."""
        self.tasks = {task.name: task for task in tasks}
        self.names = list(self.tasks)
        self.cfg, self.files = cfg, RunFiles(folder, tag)
        self.log = log or (lambda message: print(message, flush=True))
        self.device = tasks[0].env.device
        unknown = {*cfg.own_puzzles, *cfg.own_seconds} - set(self.names)
        if unknown:
            raise ValueError(f"not among the puzzles of this run: {', '.join(sorted(unknown))}")
        self.files.pause.unlink(missing_ok=True)
        if fresh:
            self.files.resume.unlink(missing_ok=True)
            self.files.progress.unlink(missing_ok=True)
        torch.manual_seed(cfg.fit.seed)
        np.random.seed(cfg.fit.seed)
        self.net_cfg = net or STUDENT
        self.net = TokenNet(self.net_cfg).to(self.device)
        self.started_trained = init is not None
        saved = load_checkpoint(self.files.resume, self.device) if self.files.resume.exists() else None
        if saved is not None and "new_tensors" in saved:               # a resumed run needs no ``init``
            self.new_tensors = set(saved["new_tensors"])
        else:
            self.new_tensors = self._init_from(init) if init is not None else set()
        self.values = {name: TokenValue(self.net, task.env, task.baseline) for name, task in self.tasks.items()}
        if cfg.fit.compile:
            self.net.encode = torch.compile(self.net.encode, dynamic=True)                      # type: ignore[method-assign]
        self.losses = {name: DistilLoss(task, self.values[name], cfg.fit) for name, task in self.tasks.items()}
        self.opt = torch.optim.AdamW(self._param_groups(), lr=cfg.fit.lr, weight_decay=cfg.fit.weight_decay,
                                     fused=self.device.type == "cuda")

        self.step, self.finished = 0, False
        self.shares = Shares(dict.fromkeys(self.names, 1.0))
        self.seen = dict.fromkeys(self.names, 0)                       # states trained on, per puzzle
        self.teacher_states: dict[str, torch.Tensor] = {}
        self.held_states: dict[str, torch.Tensor] = {}
        self.even = False                                              # the teacher states are shared evenly among its searches
        self.buffers = {name: ReplayBuffer(cfg.states.buffer) for name in self.names}
        self.pools: dict[str, Pool] = {}
        self._trained_before = self._resume(saved, init_buffer)         # seconds, in earlier sessions
        self.clock = Clock(self._trained_before)
        self.progress: dict[str, Any] = {"screens": [], "diagnostics": []}
        if self.files.progress.exists():
            self.progress = json.loads(self.files.progress.read_text())
        self.stopping = self.progress.setdefault("stopping", {"mode": cfg.stop.rule, "drops": 0, "waste": [], "events": []})
        self.reference: Regrets | None = None
        if reference is not None:
            self.reference = mean_regrets(json.loads(Path(reference).read_text())["diagnostics"], cfg.steer.window)
        self.log(f"student: {sum(p.numel() for p in self.net.parameters()) / 1e6:.2f} M parameters, {asdict(self.net_cfg)}")
        self._first_shares()

    # -- the network -------------------------------------------------------------------------------------------------
    def _init_from(self, path: str | Path) -> set[str]:
        """Load the weights of a saved network where the names match, and return the names it did not have. When the Q head
        changes form (the MLP <-> the action decoder), the output layer they share starts at zero again, so that A(s,a) = 0 at
        first rather than a layer trained on other features reading new ones."""
        saved = load_checkpoint(path, self.device)
        state = saved["net"]
        if saved.get("config", {}).get("dec_layers", 0) != self.net_cfg.dec_layers:
            state = {name: v for name, v in state.items() if not name.startswith("a_out.")}
        missing, unused = self.net.load_state_dict(state, strict=False)
        self.log(f"started from {path}: {len(missing)} new tensors, {len(unused)} unused"
                 + (f"; the new ones learn at {self.cfg.fit.new_lr:g}x the learning rate"
                    if missing and self.cfg.fit.new_lr != 1.0 else ""))
        return set(missing)

    def _param_groups(self) -> list[dict]:
        named, new = list(self.net.named_parameters()), self.new_tensors
        if not new or self.cfg.fit.new_lr == 1.0:
            return [{"params": [p for _, p in named], "lr_mult": 1.0}]
        return [{"params": [p for name, p in named if name not in new], "lr_mult": 1.0},
                {"params": [p for name, p in named if name in new], "lr_mult": self.cfg.fit.new_lr}]

    # -- saving and resuming -----------------------------------------------------------------------------------------
    def _resume(self, saved: dict[str, Any] | None, init_buffer: str | Path | None) -> float:
        """Continue from the run's own file, if there is one. Returns the seconds trained."""
        if saved is not None:
            if saved["config"] != asdict(self.net_cfg) or saved["tasks"] != self.names:
                raise ValueError(f"{self.files.resume} is for another network or list of puzzles; start fresh or use another tag")
            if len(saved["opt"]["param_groups"]) != len(self.opt.param_groups):
                raise ValueError(f"{self.files.resume} was started from another network whose new tensors learn at their own "
                                 "rate: give the same init and new_lr again")
            self.net.load_state_dict(saved["net"])
            self.opt.load_state_dict(saved["opt"])
            self.step, self.finished = saved["step"], saved.get("done", False)
            self.started_trained = self.started_trained or saved.get("started_trained", False)
            self.shares.puzzles, self.seen = saved["weights"], saved["seen"]
            self._take_states(saved)
            torch.set_rng_state(saved["rng_torch"].cpu())
            np.random.set_state(saved["rng_numpy"])
            self.log(f"resuming {self.files.tag}: step {self.step}, {saved['elapsed'] / 60:.1f} of {self.cfg.fit.minutes:g} min "
                     f"trained{', training finished' if self.finished else ''}")
            return float(saved["elapsed"])
        if init_buffer is not None:
            saved = load_checkpoint(init_buffer)
            if saved["tasks"] != self.names:
                raise ValueError(f"{init_buffer} is for another list of puzzles")
            self._take_states(saved)
            self.log(f"the teacher's search states and replay buffers from {init_buffer}: "
                     + ", ".join(f"{name} {len(buffer):,}" for name, buffer in self.buffers.items()))
        return 0.0

    def _take_states(self, saved: dict[str, Any]) -> None:
        self.teacher_states = {name: x.to(self.device) for name, x in saved["search"].items()}
        self.held_states = {name: x.to(self.device) for name, x in saved["held"].items()}
        self.even = saved.get("search_even", False)
        for name, states in saved.get("own_buffer", {}).items():
            self.buffers[name] = ReplayBuffer(self.cfg.states.buffer, states)

    def save(self) -> None:
        config = asdict(self.net_cfg)
        save_checkpoint(self.files.network, {"net": self.net.state_dict(), "config": config, "tasks": self.names,
                                             "steps": self.step})
        save_checkpoint(self.files.resume, {
            "net": self.net.state_dict(), "opt": self.opt.state_dict(), "config": config, "tasks": self.names, "step": self.step,
            "elapsed": self.clock.seconds, "weights": self.shares.puzzles, "seen": self.seen, "done": self.finished,
            "new_tensors": sorted(self.new_tensors), "started_trained": self.started_trained,
            "search": {name: x.cpu() for name, x in self.teacher_states.items()},
            "held": {name: x.cpu() for name, x in self.held_states.items()}, "search_even": self.even,
            "own_buffer": {name: b.states for name, b in self.buffers.items() if len(b)},
            "rng_torch": torch.get_rng_state(), "rng_numpy": np.random.get_state()})

    def write_progress(self) -> None:
        tmp = self.files.progress.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.progress, indent=1))
        tmp.replace(self.files.progress)

    def check_pause(self) -> None:
        if self.files.pause.exists():
            raise Paused

    # -- shares ------------------------------------------------------------------------------------------------------
    def _first_shares(self) -> None:
        steer = self.cfg.steer
        if steer.by == "regret":
            self._steer_by_regret()
        elif steer.by == "bits":
            self.shares = size_shares(self.tasks)
        else:                                            # a resumed run: by today's rules from the last screen that set them
            screens = [row for row in self.progress["screens"]
                       if row.get("reweight", not row["label"].startswith("gate")) and set(self.names) <= set(row["tasks"])]
            if not screens:
                return
            self.shares.puzzles = {name: screen_weight(screens[-1]["tasks"][name], steer) for name in self.names}
        self.log(f"shares of the training: {self.shares.describe()}")

    def _steer_by_regret(self) -> None:
        depths = {name: list(task.cfg.depths) for name, task in self.tasks.items()}
        self.shares = regret_shares(self.progress["diagnostics"], self.reference, depths, self.cfg.steer)

    # -- states ------------------------------------------------------------------------------------------------------
    def collect_teacher_states(self) -> None:
        """The states of the teachers' own searches, to train on and held out. The held-out ones stay as first collected, so that
        diagnostics stay comparable."""
        cfg, began = self.cfg.states, time.time()
        evenly = cfg.source != "teacher"
        again = evenly and not self.even and not cfg.keep_teacher
        collected_evenly = again or (evenly and not self.teacher_states)
        for name, task in self.tasks.items():
            def starts(seed: int, n: int, task: DistilTask = task) -> list[torch.Tensor]:
                return [task.env.from_visible(state) for state in task.source.scrambles(seed, n)]

            if name not in self.teacher_states or again:
                self.teacher_states[name] = search_states(task, starts(TRAIN_SEED, cfg.scrambles), cfg.keep, cfg.cap, even=evenly)
            elif name in self.held_states:
                continue
            if name not in self.held_states:
                self.held_states[name] = search_states(task, starts(HELD_OUT_SEED, 2), cfg.keep,
                                                       4 * self.cfg.check.diag_states * task.env.K)
            self.log(f"  {name}: {self.teacher_states[name].shape[0]} search states for training, "
                     f"{self.held_states[name].shape[0]} held out")
        self.even = self.even or collected_evenly
        self.held_out = {name: label(task.env, task.teacher, self.held_states[name]) for name, task in self.tasks.items()}
        self.log(f"search states ready ({time.time() - began:.0f} s)")

    def refresh_pools(self) -> None:
        """A new round: the student's own searches, then every puzzle's labelled states."""
        cfg = self.cfg.states
        self.pools = {}
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        own = self._own_states() if cfg.source != "teacher" else {}
        began = time.time()
        for name, task in self.tasks.items():
            self.pools[name] = make_pool(task, cfg.pool, self.teacher_states[name], own.get(name), cfg.share,
                                         self.cfg.fit.q_weight > 0)
        self.log("  pools: " + ", ".join(f"{name} {len(pool)}" for name, pool in self.pools.items())
                 + f" labelled in {time.time() - began:.0f} s")

    def _own_states(self) -> dict[str, torch.Tensor]:
        """The states of the student's own searches to train on this round. The searches count as training time."""
        cfg = self.cfg.states
        frontier = cfg.source == "frontier"
        trained = self.step > 0 or self.started_trained
        names = list(self.cfg.own_puzzles) or self.names if frontier else self.names
        out: dict[str, torch.Tensor] = {}
        if trained and (not frontier or self.clock.minutes >= cfg.start_minutes):
            row: dict[str, Any] = {"step": self.step, "minutes": round(self.clock.minutes, 1), "head": cfg.head,
                                   "width": cfg.width, "tasks": {}}
            for name in names:
                self.check_pause()
                states, row["tasks"][name] = self._frontier(name) if frontier else self._beams(name)
                if frontier:
                    self.buffers[name].add(states)
                    row["tasks"][name]["buffer"] = len(self.buffers[name])
                else:
                    out[name] = states
                self.log(f"  the student's searches of {name}: {_own_line(self.tasks[name], row['tasks'][name])}")
            self.progress.setdefault("student_search", []).append(row)
            self.write_progress()
        if frontier:
            out = {name: self.buffers[name].sample(cfg.buffer_draw, self.device) for name in names
                   if len(self.buffers[name]) >= max(1, cfg.buffer_min)}
        return out

    def _student_search(self, name: str, scrambles: int) -> dict[str, Any]:
        cfg, task, value = self.cfg.states, self.tasks[name], self.values[name]
        by_q = cfg.head == "q"
        return {"env": task.env, "value": value.value, "max_steps": task.max_steps,
                "starts": [task.env.from_visible(state) for state in task.source.scrambles(STUDENT_SEED + self.step, scrambles)],
                "cfg": task.beam(cfg.width, cfg.rerank if by_q else 1), "child_score": value.child_score if by_q else None}

    def _beams(self, name: str) -> tuple[torch.Tensor, dict[str, Any]]:
        """The states its beams keep, and how far V is from the teacher's on them. The scrambles are new, so that gap is measured
        before the network has trained on any of these states."""
        cfg, task = self.cfg.states, self.tasks[name]
        states, done = beam_states(**self._student_search(name, cfg.own_scrambles), seconds=cfg.seconds, cap=cfg.own_cap)
        phases = {}
        if states.numel():
            phase = task.env.phase(states)
            gap = self._gap(name, states)
            for k in torch.unique(phase).tolist():
                here = phase == k
                phases[str(k)] = {"states": int(here.sum()), "gap": float(gap[here].mean())}
        return states, _own_row(done, states, phases)

    def _frontier(self, name: str) -> tuple[torch.Tensor, dict[str, Any]]:
        """What its searches choose from. Per phase of the kept parent: the student's V minus the teacher's on each kind of state,
        and the correlation between a kept state's gap and its unselected child's. Near 1, the search sits in a region the
        network misjudges as a whole; near 0, its errors are independent per state."""
        cfg, task = self.cfg.states, self.tasks[name]
        sets, done = frontier_states(**self._student_search(name, FRONTIER_SCRAMBLES),
                                     seconds=self.cfg.own_seconds.get(name, cfg.seconds), per_search=cfg.search_seconds,
                                     per_step=cfg.per_step)
        phases = {}
        if sets.kept.numel():
            kept, free = self._gap(name, sets.kept), self._gap(name, sets.free)
            phase = task.env.phase(sets.kept)
            short = self._gap(name, sets.short) if sets.short.numel() else None
            short_phase = task.env.phase(sets.short) if sets.short.numel() else None
            for k in torch.unique(phase).tolist():
                here = phase == k
                row: dict[str, Any] = {"states": int(here.sum())}
                for kind, gap in (("kept", kept[here]), ("free", free[here])):
                    row[kind] = float(gap.mean())
                    row[kind + "_sd"] = float(gap.std()) if gap.numel() > 1 else 0.0
                if short is not None and short_phase is not None and bool((short_phase == k).any()):
                    row["short"] = float(short[short_phase == k].mean())
                if row["states"] > 2:
                    c = torch.corrcoef(torch.stack([kept[here].double(), free[here].double()]))[0, 1]
                    row["corr"] = float(c) if bool(torch.isfinite(c)) else None
                phases[str(k)] = row
        states = sets.together().cpu()
        return states, _own_row(done, states, phases)

    @torch.no_grad()
    def _gap(self, name: str, states: torch.Tensor) -> torch.Tensor:
        return self.values[name].value(states) - self.tasks[name].teacher(states)

    # -- tests -------------------------------------------------------------------------------------------------------
    def diagnose(self) -> dict[str, Any]:
        """The regret of the student's move choices on held-out states, which steering by regret and the plateau rule read."""
        row: dict[str, Any] = {"step": self.step, "minutes": round(self.clock.minutes, 1), "tasks": {}}
        with_q = self.cfg.fit.q_weight > 0
        for name, task in self.tasks.items():
            found = diagnostics(task.env, self.values[name], self.held_out[name], self.cfg.check.diag_states, q_head=with_q)
            row["tasks"][name] = {str(k): result["v_children"] for k, result in found.items()}
            if with_q:
                row.setdefault("q_head", {})[name] = {str(k): result["q_head"] for k, result in found.items()}
            self.log(f"  regret on {name}: " + "; ".join(
                f"{task.env.wp.phases[k].name} {result['v_children']['regret']:.2f}"
                + (f" (Q head {result['q_head']['regret']:.2f})" if with_q else "") for k, result in found.items()))
        self.progress["diagnostics"].append(row)
        self.write_progress()
        if self.cfg.steer.by == "regret":
            self._steer_by_regret()
            self.log(f"  shares of the training: {self.shares.describe()}")
        return row

    def screen(self, what: str, full: bool, states: int | None = None, reweight: bool = True) -> dict[str, Any]:
        """The student searches every puzzle's test states; its teacher searches the same ones, once for all runs. ``reweight``
        sets the puzzles' shares from the result (not for the few states of a gate)."""
        cfg = self.cfg.check
        row: dict[str, Any] = {"label": what, "step": self.step, "minutes": round(self.clock.minutes, 1), "tasks": {},
                               "reweight": reweight}
        by_q = cfg.head == "q"
        for name, task in self.tasks.items():
            n = cfg.states if full or name not in self.cfg.slow_puzzles else cfg.slow_states
            cases = task.source.scrambles(SCREEN_SEED, n if states is None else min(n, states))
            limit = task.time_limit * cfg.time_factor
            teacher = self._teacher_rows(name, cases, limit)
            value = self.values[name]
            found = run_searches(task, value.value, cases, task.beam(cfg.width, cfg.rerank if by_q else 1), limit,
                                 value.child_score if by_q else None, before_each=self.check_pause)
            unsolved, excess = screen_progress(found["rows"], teacher)
            lengths = [r["length"] for r in teacher if r["solved"]]
            row["tasks"][name] = result = {
                "solved": found["solved"], "n": found["n"], "mean_length": found["mean_length"],
                "teacher_length": float(np.mean(lengths)) if lengths else None, "seconds_per_state": found["seconds_per_state"],
                "unsolved": unsolved, "excess": excess,
                "rows": [{"solved": r["solved"], "length": r.get("length"), "seconds": round(r["seconds"], 1)}
                         for r in found["rows"]]}
            self.log(f"  screen {what}, {name}: solved {found['solved']}/{found['n']}, {_number(found['mean_length'])} "
                     f"{task.source.metric} (teacher {_number(result['teacher_length'])}), "
                     f"{_number(found['seconds_per_state'])} s per state")
            if reweight and self.cfg.steer.by == "screen":
                self.shares.puzzles[name] = screen_weight(result, self.cfg.steer)
        row["weights"] = dict(self.shares.puzzles)
        self.progress["screens"].append(row)
        self.write_progress()
        if reweight and self.cfg.steer.by == "screen":
            self.log(f"  shares of the training: {self.shares.describe()}")
        return row

    def _teacher_rows(self, name: str, cases: Sequence[np.ndarray], limit: float) -> list[dict]:
        task, width = self.tasks[name], self.cfg.check.width
        path = self.files.teacher(name, width)
        rows = json.loads(path.read_text()).get("rows", []) if path.exists() else []
        if len(rows) < len(cases):
            rows = run_searches(task, task.teacher, cases, task.beam(width), limit, rows=rows,
                                save=lambda done: path.write_text(json.dumps({"rows": done}, indent=1)),
                                before_each=self.check_pause)["rows"]
        return rows[:len(cases)]

    # -- when to stop ------------------------------------------------------------------------------------------------
    def plateaued(self, diagnosis: dict[str, Any]) -> bool:
        """The plateau rule, after a diagnostic: whether training should end.

        The network is scored by its *waste*, the moves its greedy choices waste per move of cost, averaged over phases and
        puzzles. When ``patience`` diagnostics in a row have not lowered the best waste by ``gain``, a gate screen runs. If every
        puzzle solves all of its states about as short as its teacher, training ends; otherwise the learning rate drops and it
        goes on, until a plateau after the last drop ends it. A fixed clock fits no set of puzzles: the Maltese specialist needed
        382 minutes, Tangram Extreme and the 15-puzzle were done well inside 60.

        A diagnostic soon after the last one says nothing about learning, so it is not judged: a resumed run starts with one, and
        one follows every long screen."""
        cfg, state, minutes = self.cfg.stop, self.stopping, self.clock.minutes
        if "judged" in state and minutes - state["judged"] < self.cfg.check.diag_minutes / 2:
            return False
        state["judged"] = minutes
        costs = {name: [float(c.float().mean()) for c in task.env.phase_costs] for name, task in self.tasks.items()}
        now = float(np.mean([waste(costs[name], diagnosis["tasks"][name]) for name in self.names]))
        state["waste"].append(now)
        history = state["waste"]
        self.write_progress()
        self.log(f"  waste {now:.3f} moves per move of cost (best before: {_number(min(history[:-1], default=None), 3)})")
        if minutes < cfg.min_minutes or len(history) <= cfg.patience or \
                min(history[-cfg.patience:]) < min(history[:-cfg.patience]) * (1 - cfg.gain):
            return False
        gate = self.screen(f"gate {minutes:.0f} min", full=True, states=cfg.gate_states, reweight=False)
        met = all(r["solved"] == r["n"] and r["teacher_length"] and r["mean_length"] is not None
                  and r["mean_length"] <= r["teacher_length"] * (1 + cfg.gate_excess) for r in gate["tasks"].values())
        event = {"minutes": round(minutes, 1), "step": self.step, "waste": now, "gate_met": met}
        if met:
            event["action"] = "stop: gate met"
        elif state["drops"] < cfg.lr_drops:
            state["drops"] += 1
            state["waste"] = [now]                                      # the next plateau is judged from here
            event["action"] = f"learning rate x{cfg.lr_drop ** state['drops']:.2g}"
        else:
            event["action"] = "stop: diminishing returns after the last learning-rate drop"
        state["events"].append(event)
        self.write_progress()
        self.log(f"  plateau at {minutes:.0f} min: gate {'met' if met else 'not met'} -> {event['action']}")
        return event["action"].startswith("stop")

    # -- training ----------------------------------------------------------------------------------------------------
    def learning_rate(self) -> float:
        fit, stop = self.cfg.fit, self.cfg.stop
        now = fit.lr * min(1.0, (self.step + 1) / fit.warmup)
        if stop.rule == "plateau":
            return now * stop.lr_drop ** self.stopping["drops"]
        return now * cosine_factor(self.clock.seconds / (60 * fit.minutes), fit.lr_min)

    def plan(self) -> Iterator[tuple[str, int, float]]:
        """One step's micro-batches: (puzzle, states, share of the step)."""
        fit = self.cfg.fit
        weight = np.array([self.shares.puzzles[name] for name in self.names], dtype=float)
        weight = weight / weight.sum()

        def most(name: str) -> int:
            pieces = self.tasks[name].env.pieces
            assert pieces is not None
            return max(64, fit.micro_tokens // max(1, pieces.D))

        if fit.mix == "draw":
            left = fit.batch_size
            while left > 0:
                name = self.names[int(np.random.choice(len(self.names), p=weight))]
                n = min(left, most(name))
                yield name, n, n / fit.batch_size
                left -= n
            return
        quotas = []
        for name, share in zip(self.names, weight):
            quota = share * fit.batch_size
            if quota >= fit.min_micro:
                quotas.append((name, int(round(quota))))
            elif quota > 0 and np.random.rand() < quota / fit.min_micro:           # its share is kept, on average
                quotas.append((name, fit.min_micro))
        quotas = quotas or [(self.names[int(np.argmax(weight))], fit.batch_size)]
        total = sum(n for _, n in quotas)
        for name, n in quotas:
            for start in range(0, n, most(name)):
                part = min(n - start, most(name))
                yield name, part, part / total

    def train_step(self, sums: dict[str, list[torch.Tensor]]) -> None:
        """One optimiser step; each micro-batch's losses are added to ``sums`` (read when logged: no wait for the GPU)."""
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        for name, n, share in self.plan():
            loss = self.losses[name](self.pools[name], n, self.shares.rungs.get(name))
            (loss.total * share).backward()
            for part, value in loss.parts.items():
                sums.setdefault(f"{name} {part}", []).append(value.detach())
            self.seen[name] += n
        now = self.learning_rate()
        for group in self.opt.param_groups:
            group["lr"] = now * group.get("lr_mult", 1.0)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.fit.grad_clip)
        self.opt.step()
        self.step += 1

    def train(self, pause_at: float | None = None) -> None:
        """Until the stop rule says so. Raises ``Paused`` when the run is to stop and continue later."""
        cfg, clock = self.cfg, self.clock
        rounds, diagnose = Every(cfg.states.round_minutes, at_once=True), Every(cfg.check.diag_minutes, at_once=True)
        screens, files = Every(cfg.check.screen_minutes, at_once=False), Every(0.5, at_once=False)
        sums: dict[str, list[torch.Tensor]] = {}
        while clock.minutes < cfg.fit.minutes:
            if rounds.due():
                if self.step:
                    self.save()
                self.refresh_pools()
                rounds.done()
            if diagnose.due():
                with clock.testing():
                    diagnosis = self.diagnose()
                    over = cfg.stop.rule == "plateau" and self.step > 0 and self.plateaued(diagnosis)
                diagnose.done()
                if over:
                    break
            if screens.due():
                with clock.testing():
                    self.save()
                    self.screen(f"{clock.minutes:.0f} min",
                                full=cfg.stop.rule == "clock" and len(self.progress["screens"]) % 2 == 1)
                screens.done()
            self.train_step(sums)
            if self.step % 500 == 0:
                self.log(f"  step {self.step:6d}  {clock.minutes:6.1f} min  lr {self.learning_rate():.2e}  "
                         + "  ".join(f"{part} {float(torch.stack(values).mean()):.4f}" for part, values in sums.items()))
                sums.clear()
            if pause_at is not None and clock.minutes >= pause_at:
                raise Paused
            if self.step % 500 == 0 or files.due():
                files.done()
                self.check_pause()
                if self.files.stop.exists():
                    self.log(f"  {self.files.stop.name} found")
                    break

    def run(self, pause_at: float | None = None, eval_only: bool = False) -> dict[str, Any] | None:
        """The whole run. Returns the final record, or None if it was paused."""
        self.clock = Clock(self._trained_before)
        try:
            if not (self.finished or eval_only):
                with self.clock.testing():
                    self.collect_teacher_states()
                self.train(pause_at)
                self.finished = True
                self.save()
                self.log(f"trained {self.step} steps in {self.clock.minutes:.1f} min; states per puzzle {self.seen}")
            self.pools = {}
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.screen("final", full=True)
        except (Paused, KeyboardInterrupt):
            if not (self.finished or eval_only):
                self.save()
            self.log(f"paused at step {self.step} after {self.clock.minutes:.1f} min; run the same command to continue")
            return None
        record = {"tasks": self.names, "config": asdict(self.net_cfg), "steps": self.step, "seen": self.seen,
                  "parameters": sum(p.numel() for p in self.net.parameters()), "args": asdict(self.cfg),
                  "screens": self.progress["screens"], "diagnostics": self.progress["diagnostics"]}
        self.files.record.write_text(json.dumps(record, indent=1))
        self.log(f"written {self.files.record}")
        return record


def _number(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _own_row(done: SearchLog, states: torch.Tensor, phases: dict[str, Any]) -> dict[str, Any]:
    return {**asdict(done), "states": int(states.shape[0]), "phases": phases}


def _own_line(task: DistilTask, row: dict[str, Any]) -> str:
    """What a round of the student's searches found: solved, and per phase V minus the teacher's value."""
    gaps = []
    for k, found in row["phases"].items():
        name = task.env.wp.phases[int(k)].name
        gaps.append(f"{name} {found['gap']:+.1f}" if "gap" in found else
                    f"{name} kept {found['kept']:+.1f} short {found.get('short', math.nan):+.1f} free {found['free']:+.1f} "
                    f"(sd {found['free_sd']:.1f}, corr {found.get('corr') or 0:.2f})")
    return (f"{row['solved']}/{row['searched']} solved, {row['seconds']:.0f} s, {row['states']} states; "
            f"V minus the teacher's: {'; '.join(gaps) or 'no states'}")
