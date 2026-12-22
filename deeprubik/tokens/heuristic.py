"""One token network that learns by itself, on one puzzle or on many: its training state and its file."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from deeprubik.base.checkpoint import load_checkpoint, save_checkpoint
from deeprubik.base.levers import known_fields
from deeprubik.base.trainer import TrainerConfig, TrainState
from deeprubik.heuristics.base import Learner
from deeprubik.tokens.net import TokenNet, TokenNetConfig
from deeprubik.tokens.qlearning import TokenQConfig, TokenQUpdater
from deeprubik.tokens.spec import SPEC_VERSION
from deeprubik.tokens.tasks import Task
from deeprubik.tokens.value import TokenValue
from deeprubik.utils.fingerprint import digest

DEFAULT_TRAINER = TrainerConfig(batch_size=512, itrs_per_update=64, lr=3e-4, lr_schedule="flat", loss_thresh=0.05, force_sync=4,
                                grad_clip=1.0, weight_decay=0.01, test_every=0)


def task_fingerprint(task: Task) -> str:
    """What a network trained on a task depends on: its actions and phases, and how its tokens are made."""
    return digest("token-q", SPEC_VERSION, task.env.wp.fingerprint(), task.env.spec.name)


class TokenQ(Learner):
    """``value_of(name)`` is the network on one of its puzzles, a guide for the phased search."""
    kind = "token_q/2"

    def __init__(self, tasks: Sequence[Task], net: TokenNetConfig | None = None, up: TokenQConfig | None = None,
                 tr: TrainerConfig | None = None) -> None:
        self.tasks = {task.name: task for task in tasks}
        if len(self.tasks) != len(tasks):
            raise ValueError("two tasks have the same name")
        self.net_cfg, self.up_cfg = net or TokenNetConfig(), up or TokenQConfig()
        self.tr_cfg = tr or known_fields(TrainerConfig, asdict(DEFAULT_TRAINER))
        self.device = tasks[0].env.device
        torch.manual_seed(self.tr_cfg.seed)
        self.state = TrainState(TokenNet(self.net_cfg).to(self.device), self.tr_cfg)
        self.updater = TokenQUpdater(self.up_cfg, tasks, self.state, self.tr_cfg.amp)

    def _ready_updater(self) -> TokenQUpdater:
        return self.updater

    def value_of(self, name: str | None = None) -> TokenValue:
        return self.updater.online[name if name is not None else next(iter(self.tasks))]

    # -- persistence -------------------------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        save_checkpoint(path, {
            "kind": self.kind, **self.state.state_dict(), "net_config": asdict(self.net_cfg),
            "cfg": {**asdict(self.up_cfg), **asdict(self.tr_cfg)},
            "tasks": {name: {"family": task.family, "weight": task.weight, "fingerprint": task_fingerprint(task),
                             "record": task.record} for name, task in self.tasks.items()}})

    def load(self, path: str | Path, strict: bool = False) -> TokenQ:
        """Network, target copy, optimiser and history from a checkpoint. A puzzle it was not trained on starts fresh; with
        ``strict`` every puzzle it was trained on must be among the tasks."""
        data = load_checkpoint(path, self.device)
        for name, info in self._trained_on(data).items():
            if name not in self.tasks:
                if strict:
                    raise ValueError(f"{path} was also trained on {name}, which is not among the tasks")
                continue
            if info["fingerprint"] != task_fingerprint(self.tasks[name]):
                raise ValueError(f"{path} was trained on {name} with another ladder or other tokens")
            self.tasks[name].record = info.get("record", {})
        self.state.load_state_dict(data)
        if "trained_seconds" not in data:
            self.state.trained_seconds = float(sum(row.get("seconds", 0.0) for row in self.state.history))
        return self

    def _trained_on(self, data: Mapping[str, Any]) -> dict[str, dict]:
        """name -> its entry. A file from before many puzzles shared a network has the fingerprint of its one puzzle."""
        if "tasks" in data:
            return data["tasks"]
        if len(self.tasks) != 1:
            raise ValueError("this network was trained on one puzzle: give that task alone, or start from it")
        return {next(iter(self.tasks)): {"fingerprint": data.get("fingerprint")}}

    def start_from(self, path: str | Path) -> TokenQ:
        """Begin with another network's weights (a distilled or a pretrained one), which are also the first target copy."""
        self.net.load_state_dict(load_checkpoint(path, self.device)["net"])
        self.state.start_target()
        return self

    @classmethod
    def from_checkpoint(cls, tasks: Sequence[Task], path: str | Path) -> TokenQ:
        """The trained network and its settings, on these tasks."""
        data = load_checkpoint(path)
        saved = dict(data["cfg"])
        saved.setdefault("batch_size", saved.get("batch", DEFAULT_TRAINER.batch_size))
        defaults = asdict(DEFAULT_TRAINER)
        made = cls(tasks, net_config(data), known_fields(TokenQConfig, saved), known_fields(TrainerConfig, {**defaults, **saved}))
        return made.load(path)


def net_config(data: Mapping[str, Any]) -> TokenNetConfig:
    """The size of the network in a token checkpoint, whichever of the package's programs wrote it."""
    return known_fields(TokenNetConfig, data.get("net_config") or data["config"])


def load_network(path: str | Path, device: str | torch.device) -> TokenNet:
    """The network of any token checkpoint, ready to value states."""
    data = load_checkpoint(path, device)
    net = TokenNet(net_config(data)).to(device)
    net.load_state_dict(data["net"])
    return net.eval()
