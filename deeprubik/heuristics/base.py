"""A trained (or training) network for one ``Env``: its values, its training, its search and its file.

A heuristic is put together from four independent choices, each a config with its own levers:

    network    how large it is                                   (``deeprubik.nnets``)
    updater    which states it is trained on, with which targets (``deeprubik.updaters``)
    trainer    how it is fitted to them                          (``deeprubik.base.trainer``)
    search     how it is used to solve                           (``deeprubik.pathfinding.searches``)

and an ``Env``, which says what is being solved (a rung, a landing-aware rung, a bandaged shape).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import torch

from deeprubik.base.checkpoint import load_checkpoint, save_checkpoint
from deeprubik.base.env import Env, ValueFn
from deeprubik.base.levers import known_fields
from deeprubik.base.search import SearchSchedule
from deeprubik.base.trainer import Log, Stop, Trainer, TrainerConfig, TrainState
from deeprubik.base.updater import Updater
from deeprubik.nnets.resnet_fc import ResnetConfig, ResnetFC, evaluate, fuse
from deeprubik.updaters.walks import WalkConfig

H = TypeVar("H", bound="Heuristic")


class Learner(ABC):
    """A network with its target copy, its optimiser and its clock, and the one way to train it."""
    state: TrainState
    tr_cfg: TrainerConfig

    @property
    def net(self) -> Any:
        return self.state.net

    @property
    def update(self) -> int:
        return self.state.update

    @property
    def itr(self) -> int:
        return self.state.itr

    @property
    def history(self) -> list[dict]:
        return self.state.history

    @abstractmethod
    def _ready_updater(self) -> Updater:
        """The updater its config describes, made on the first call."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Everything needed to continue."""

    def test(self) -> dict:
        """Numbers for the log on states of the network's own."""
        return {}

    def train(self, updates: int | None = None, minutes: float | None = None, checkpoint: str | Path | None = None,
              pause_file: str | Path | None = None, run_minutes: float | None = None,
              test: Callable[[], dict] | None = None, snapshots: Mapping[int, str | Path] | None = None,
              log: Log | None = None) -> None:
        """Train for ``updates`` more updates or ``minutes`` more minutes (by default up to the trainer's max_updates), as one
        round of a run of ``run_minutes`` if that is given. The network is saved to ``checkpoint`` as it goes and when it stops
        for any reason, and to the paths in ``snapshots`` when it reaches those update counts."""
        trainer = Trainer(self.state, self._ready_updater(), self.tr_cfg, log)
        trainer.train(Stop(updates, minutes, pause_file, run_minutes),
                      save=None if checkpoint is None else lambda: self.save(checkpoint), test=test or self.test,
                      snapshots={at: (lambda p=path: self.save(p)) for at, path in (snapshots or {}).items()})


class Heuristic(Learner):
    """See the module docstring. Subclasses say what the network's outputs mean and which updater and search fit it."""
    kind: ClassVar[str]                        # the checkpoint's format name
    updater_config: ClassVar[type[WalkConfig]]
    default_net: ClassVar[ResnetConfig]
    default_trainer: ClassVar[TrainerConfig]
    fixed_settings: ClassVar[tuple[str, ...]] = ()        # fields of the updater's config that a trained network keeps

    def __init__(self, env: Env, net: ResnetConfig | None = None, up: WalkConfig | None = None,
                 tr: TrainerConfig | None = None) -> None:
        self.env = env
        self.net_cfg = net or known_fields(ResnetConfig, asdict(self.default_net))
        self.up_cfg = up or self.updater_config()
        self.tr_cfg = tr or known_fields(TrainerConfig, asdict(self.default_trainer))
        self.device = env.device
        torch.manual_seed(self.tr_cfg.seed)
        self.state = TrainState(self._make_net(), self.tr_cfg)
        self.updater: Updater | None = None    # made by the first ``train``
        self._kept: dict[str, Any] = {}        # what a checkpoint holds for it until then
        self.search: Any = self._default_search()
        self.fingerprint: str | None = None    # what it was trained for (deeprubik/utils/fingerprint.py)

    def _make_net(self) -> torch.nn.Module:
        return ResnetFC(self.net_cfg, self.env.encoding, out_dim=self._out_dim(), scale=self.env.scale).to(self.env.device)

    # -- what a subclass says ----------------------------------------------------------------------------------------
    @abstractmethod
    def _out_dim(self) -> int:
        """Outputs of the network."""

    @abstractmethod
    def _default_search(self) -> Any:
        """The search it is solved with unless another is given."""

    @abstractmethod
    def _make_updater(self) -> Updater:
        """The updater its config describes."""

    @abstractmethod
    def value(self, states: torch.Tensor) -> torch.Tensor:
        """Estimated cost-to-go of states (N, S), never negative; exactly what the goal is worth at a goal."""

    # -- values ------------------------------------------------------------------------------------------------------
    @property
    def walk_max(self) -> int:
        return self.up_cfg.walk_max

    @property
    def max_steps(self) -> int:
        """Search steps before a beam gives up: a few times the longest training walk."""
        return max(200, 6 * self.walk_max)

    def _first_output(self, network: torch.nn.Module, states: torch.Tensor) -> torch.Tensor:
        v = evaluate(network, states, amp=self.tr_cfg.amp)[:, 0].clamp_(min=0)
        return self.env.with_goal(states, v)

    def frozen(self) -> ValueFn:
        """``value`` of the network as it is now, by its faster inference copy: for a teacher that is not trained."""
        network = fuse(self.net) or self.net.eval()
        return lambda states: self._first_output(network, states)

    def _ready_updater(self) -> Updater:
        if self.updater is None:
            self.updater = self._make_updater()
            self.updater.load_state_dict(self._kept)
        return self.updater

    # -- solving -----------------------------------------------------------------------------------------------------
    def solve(self, state: Any, width: int | None = None, weight: float | None = None, max_steps: int | None = None,
              deadline: float | None = None, schedule: SearchSchedule | None = None) -> list[int] | None:
        """Moves taking ``state`` to the goal, or None. Raises ``SearchTimeout`` when ``deadline`` (a ``time.time()``
        value) passes first."""
        dtype = self.env.goal_batch(1).dtype
        start = torch.as_tensor(state, dtype=dtype, device=self.device)
        steps = self.max_steps if max_steps is None else max_steps
        found = self.search.solve(self, start, steps, width=width, weight=weight, deadline=deadline, schedule=schedule)
        return None if found is None else found.moves

    # -- persistence -------------------------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        save_checkpoint(path, self.checkpoint())

    def checkpoint(self) -> dict[str, Any]:
        """What ``save`` writes."""
        extra = self.updater.state_dict() if self.updater is not None else self._kept
        return {
            "kind": self.kind, "goal": self.env.goal_name, **self.state.state_dict(), "fingerprint": self.fingerprint,
            "cfg": {**asdict(self.net_cfg), **asdict(self.up_cfg), **asdict(self.tr_cfg)}, "scale": self.net.scale,
            "n_actions": self.env.n_actions, "n_slots": self.env.encoding.n_slots, "search": asdict(self.search.cfg),
            **extra}

    def load(self, path: str | Path) -> "Heuristic":
        """Continue from a checkpoint: network, target copy, optimiser, history and the updater's kept labels."""
        return self._restore(load_checkpoint(path, self.device), str(path))

    def _restore(self, data: Mapping[str, Any], name: str) -> "Heuristic":
        want = {"n_actions": self.env.n_actions, "n_slots": self.env.encoding.n_slots}
        wrong = {k: (data[k], v) for k, v in want.items() if k in data and data[k] != v}
        if wrong:
            raise ValueError(f"{name} is for another rung: " + ", ".join(f"{k} {a}, not {b}" for k, (a, b) in wrong.items()))
        self.state.load_state_dict(data)
        self.set_scale(float(data.get("scale", self.env.scale)))
        self.fingerprint = data.get("fingerprint")
        labels = data.get("path")
        self._kept = {"path": labels and {k: v.to(self.device) for k, v in labels.items()}}
        if self.updater is not None:
            self.updater.load_state_dict(self._kept)
        return self

    def set_scale(self, scale: float) -> None:
        """The unit of the network's output. It stays the one the network was trained with when its actions change."""
        self.state.net.scale = self.state.target.scale = scale

    @classmethod
    def from_checkpoint(cls: type[H], env: Env, path: str | Path) -> H:
        """Rebuild a trained heuristic; the size of its network and its settings come from the file."""
        return cls.from_data(env, load_checkpoint(path), str(path))

    @classmethod
    def from_data(cls: type[H], env: Env, data: Mapping[str, Any], name: str = "the checkpoint") -> H:
        """``from_checkpoint`` for a file that has been read already."""
        saved = cls.modern_settings(data)
        made = cls(env, known_fields(ResnetConfig, saved), known_fields(cls.updater_config, saved),
                   known_fields(TrainerConfig, saved))
        made._restore(data, name)
        made._restore_search(data)
        return made

    def _restore_search(self, data: Mapping[str, Any]) -> None:
        if data.get("search"):
            self.search = type(self.search)(known_fields(type(self.search.cfg), data["search"]))

    @classmethod
    def modern_settings(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """The settings in a checkpoint under today's names."""
        return dict(data["cfg"])
