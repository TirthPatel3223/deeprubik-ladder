"""Puzzles as a token network meets them, and what training on one needs.

``Task``          a puzzle (``deeprubik.whole.sources``) on a device: its paired states, its potential H and its stratified
                  walks. A network learns a task by itself (``deeprubik.tokens.qlearning``).
``DistilTask``    a task with a teacher that knows the answers (``deeprubik.tokens.distil``): the ladder's own tables and
                  networks, an exact table, or a whole-puzzle network.

Every distillation task is seen exactly as the network that solved the Maltese saw it: piece tokens, never stickers; every
position with a 3D frame, and every rigid move with its axis; the goal only through equality, and no puzzle id. The teacher, the
potential and the phases are scaffolding for training and search only.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from deeprubik.base.checkpoint import load_checkpoint
from deeprubik.base.env import ValueFn
from deeprubik.base.levers import known_fields
from deeprubik.ladder.acceptance import solve_time_limit
from deeprubik.tokens.env import PairedEnv
from deeprubik.tokens.pieces import build_piece_spec
from deeprubik.tokens.spec import build_token_spec
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.ladder_teacher import LadderTeacher
from deeprubik.whole.search import PhasedBeamConfig
from deeprubik.whole.shaping import Baseline, ShapingConfig
from deeprubik.whole.sources import PuzzleSource, TileSource
from deeprubik.whole.teacher_check import tile_fingerprint
from deeprubik.whole.tiles import TableTeacher
from deeprubik.whole.value import WholeValue
from deeprubik.whole.walks import PhaseSampler, PhaseWalkConfig

Log = Callable[[str], None]


def _silent(_message: str) -> None:
    pass


def paired_env(source: PuzzleSource, device: str | torch.device | None, pieces: bool) -> PairedEnv:
    """A puzzle's paired states; ``pieces`` adds what a network of piece tokens reads."""
    return PairedEnv(source.wp, build_token_spec(source.wp, source.placement, name=source.name), device,
                     build_piece_spec(source.wp, source.placement) if pieces else None)


@dataclass
class TaskConfig(PhaseWalkConfig, ShapingConfig):
    """The training walks of a task and the potential its network's output is added to."""


class Task:
    """See the module docstring. What ``cfg`` leaves open is measured. ``weight`` is its share of the training, against the other
    tasks of the same network; ``record`` is kept with the network."""

    def __init__(self, source: PuzzleSource, env: PairedEnv, cfg: TaskConfig, log: Log = _silent) -> None:
        self.source, self.env, self.cfg = source, env, cfg
        self.sampler = PhaseSampler(env, cfg, log)
        if not cfg.depths or not cfg.mix_walks:
            self.sampler.measure_walks()
        if cfg.baseline == "smooth" and not cfg.mixed_unsolved:
            cfg.mixed_unsolved = tuple(self.sampler.mixed_unsolved(k) for k in range(env.K))
        self.sampler.prepare()
        self.baseline = Baseline(cfg, env)
        self.weight = 1.0
        self.record: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return self.source.name

    @property
    def family(self) -> str:
        return self.source.family

    @property
    def max_steps(self) -> int:
        """Search steps before a beam gives up: a few times the longest walks of all phases together."""
        return int(max(200, 4 * sum(self.cfg.depths)))

    def describe(self) -> str:
        """One line for a log."""
        env = self.env
        read = f"{env.pieces.D} piece tokens" if env.pieces is not None else f"{env.D} tokens"
        return (f"{self.name}: {read}, {env.spec.n_generators} generators, phases "
                + ", ".join(f"{p.name} {len(p.actions)}" for p in env.wp.phases) + f"; walks {self.cfg.depths}")


def learning_task(source: PuzzleSource, device: str | torch.device | None = None, cfg: TaskConfig | None = None,
                  pieces: bool = False, log: Log = _silent) -> Task:
    """A task without a teacher. A potential that needs the rungs' mean costs takes the measured ones, or those of the ladder's
    exact tables; by default it is ``gated`` where they are known, and there is none otherwise (it is only a head start)."""
    if source.wp.entries:
        raise NotImplementedError(f"{source.name}: its rungs start with bridge words, which training without a teacher ignores")
    costs = source.mean_costs()
    cfg = cfg or TaskConfig(baseline="gated" if costs else "none")
    if cfg.baseline != "none" and not cfg.rung_costs:
        cfg.rung_costs = costs
    return Task(source, paired_env(source, device, pieces), cfg, log)


# -- teachers --------------------------------------------------------------------------------------------------------

class Teacher(Protocol):
    """Anything that values whole feature vectors (N, >= S)."""
    def value(self, states: torch.Tensor) -> torch.Tensor: ...


@dataclass
class Taught:
    """A teacher, the walks and potential that go with it, and what its test report must name
    (``deeprubik.whole.teacher_check``)."""
    teacher: Teacher
    cfg: TaskConfig
    kind: str
    fingerprint: str | None = field(default=None)


class DistilTask(Task):
    """See the module docstring. ``teacher`` values paired states; ``time_limit`` is the seconds a test state may take, and
    ``budget`` the most children per kept state and step of its searches."""

    def __init__(self, source: PuzzleSource, env: PairedEnv, taught: Taught, time_limit: float | None = None,
                 budget: float | None = None) -> None:
        super().__init__(source, env, taught.cfg)
        n = env.n_slots
        self.teacher: ValueFn = lambda states: taught.teacher.value(states[:, :n])
        self.teacher_kind, self.teacher_fingerprint = taught.kind, taught.fingerprint
        self.time_limit = solve_time_limit(source.puzzle) if time_limit is None else time_limit
        self.budget = budget

    def beam(self, width: int, rerank: int = 1) -> PhasedBeamConfig:
        """How the task is searched by its teacher and by its student alike."""
        return PhasedBeamConfig(width=width, rerank=rerank, rung_keys=True, budget=self.budget)

    def describe(self) -> str:
        return f"{super().describe()}; teacher {self.teacher_kind}; {self.time_limit:.0f} s per test state"


def ladder_teacher(source: PuzzleSource, env: PhasedEnv, walks_of: str | Path | None = None, log: Log = _silent) -> Taught:
    """The ladder's own tables and networks (``deeprubik.whole.ladder_teacher``), with a potential that joins its rungs up.
    ``walks_of`` is a whole-puzzle network trained on the same ladder, whose walks and mean costs to use again."""
    mixed = None
    if walks_of is not None:
        path = Path(walks_of)
        cfg = known_fields(TaskConfig, WholeValue.modern_settings(load_checkpoint(path)))
        record = path.with_name(path.stem.removesuffix(".best") + ".train.json")
        mixed = json.loads(record.read_text())["teacher"]["mixed"] if record.exists() else None
        sampler = PhaseSampler(env, cfg, log)
    else:
        cfg = TaskConfig(baseline="smooth")
        sampler = PhaseSampler(env, cfg, log).prepare()
    teacher = LadderTeacher(source.ladder, env, sampler, log=log)
    if mixed is not None:
        teacher.set_mixed(mixed)
    cfg.rung_costs = tuple(round(m, 3) for m in teacher.mixed)
    return Taught(teacher, cfg, "ladder", source.ladder.fingerprint())


def tile_teacher(source: TileSource, device: str | torch.device | None, network: str | Path | None = None) -> Taught:
    """The exact table of a small board, or the whole-puzzle ``network`` trained on a larger one."""
    if network is None:
        table = TableTeacher(source.wp, device)
        return Taught(table, TaskConfig(baseline="none"), "TableTeacher", tile_fingerprint(table))
    value = WholeValue.from_checkpoint(PhasedEnv(source.wp, device), network)
    return Taught(value, known_fields(TaskConfig, vars(value.up_cfg)), "WholeValue", tile_fingerprint(value))


def distil_task(source: PuzzleSource, device: str | torch.device | None = None, walks_of: str | Path | None = None,
                network: str | Path | None = None, time_limit: float | None = None, budget: float | None = None,
                log: Log = _silent) -> DistilTask:
    """A task with its teacher: the ladder (``ladder_teacher``), or a sliding puzzle's table or ``network``
    (``tile_teacher``)."""
    if source.placement.frames is None:
        raise ValueError(f"{source.name}: every training puzzle needs 3D frames (one representation for all)")
    env = paired_env(source, device, pieces=True)
    if isinstance(source, TileSource):
        taught = tile_teacher(source, env.device, network)
    else:
        taught = ladder_teacher(source, env.whole, walks_of, log)
    return DistilTask(source, env, taught, time_limit, budget)


# -- shares of the training ------------------------------------------------------------------------------------------

def size_weights(tasks: Sequence[Task], temperature: float) -> None:
    """Weight every task in proportion to (its phases' mean number of actions) ^ ``temperature``, the recipe of multilingual
    pretraining; 0 is uniform."""
    for task in tasks:
        task.weight = float(np.mean([actions.shape[0] for actions in task.env.phase_actions])) ** temperature


def progress_weights(tasks: Sequence[Task], floor: float = 0.1) -> None:
    """After a test: weight by what is left to learn, (1 - solved share) + the relative excess of the latest solution cost over
    the best seen, with a floor so no task is forgotten."""
    for task in tasks:
        last = task.record.get("last_test")
        if not last:
            continue
        best = task.record.get("best_cost")
        excess = 0.0 if not best or last.get("mean_cost") is None else max(0.0, last["mean_cost"] / best - 1.0)
        task.weight = max(floor, 1.0 - last["solved"] + excess)
