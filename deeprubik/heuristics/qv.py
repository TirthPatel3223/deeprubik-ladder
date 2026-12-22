"""Q and V in one network: V(s), and Q(s, a) for every action, from one evaluation of the state."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from deeprubik.base.env import Env, ValueFn
from deeprubik.base.trainer import TrainerConfig
from deeprubik.heuristics.base import Heuristic
from deeprubik.nnets.resnet_fc import ResnetConfig, evaluate
from deeprubik.pathfinding.searches import QBeamConfig, QBeamSearch
from deeprubik.updaters.qv import QVConfig, QVUpdater, Starts

_RENAMED = {"itrs_per_round": "itrs_per_update", "states_per_round": "states_per_update", "sync_every": "force_sync"}


class RungQV(Heuristic):
    """A Q-and-V network (``deeprubik.updaters.qv``), solved with a Q* beam search. ``teacher`` and ``starts`` are only
    needed to train it: set them before ``train``."""
    kind = "rung_qv/2"
    updater_config = QVConfig
    default_net = ResnetConfig(res_dim=512)
    default_trainer = TrainerConfig(itrs_per_update=200, lr_schedule="cosine", loss_thresh=0.0, force_sync=1)

    up_cfg: QVConfig

    def __init__(self, env: Env, net: ResnetConfig | None = None, up: QVConfig | None = None,
                 tr: TrainerConfig | None = None, teacher: ValueFn | None = None, starts: Starts | None = None) -> None:
        self.teacher, self.starts = teacher, starts
        self.backend: Callable[[torch.Tensor], torch.Tensor] | None = None      # computes the outputs in place of ``net``
        super().__init__(env, net, up, tr)

    def _out_dim(self) -> int:
        return 1 + self.env.n_actions

    def _default_search(self) -> QBeamSearch:
        return QBeamSearch(QBeamConfig())

    def _make_updater(self) -> QVUpdater:
        return QVUpdater(self.up_cfg, self.env, self.state, self.qv, self.teacher, self.starts, self.tr_cfg.batch_size,
                         self.tr_cfg.amp)

    def qv(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(V (N,), Q (N, A)): V what the goal is worth at a goal, Q never below the action's cost. A blocked action's Q
        is a number like any other: the search masks it."""
        out = self.backend(states) if self.backend else evaluate(self.net, states, chunk=1 << 15, amp=self.tr_cfg.amp)
        v = self.env.with_goal(states, out[:, 0].clamp(min=0))
        return v, torch.maximum(out[:, 1:], self.env.costs[None, :])

    def value(self, states: torch.Tensor) -> torch.Tensor:
        return self.qv(states)[0]

    @classmethod
    def modern_settings(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        saved = {_RENAMED.get(k, k): v for k, v in data["cfg"].items()}
        if data.get("kind") in ("qrung/1", "masked_qrung/1"):
            saved["lr_schedule"] = "cosine"
        return saved

    def _restore_search(self, data: Mapping[str, Any]) -> None:
        if "search" in data:
            super()._restore_search(data)
        else:                                                    # files that kept only these two
            self.search = QBeamSearch(QBeamConfig(width=int(data.get("width", 1024)), rerank=int(data.get("rerank", 4)),
                                                  weight=0.6 if data.get("kind") == "masked_qrung/1" else 0.3))
