"""V: one number per state, its cost-to-go."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from deeprubik.base.trainer import TrainerConfig
from deeprubik.heuristics.base import Heuristic
from deeprubik.nnets.resnet_fc import ResnetConfig
from deeprubik.pathfinding.rollout import greedy_rollout
from deeprubik.pathfinding.searches import BeamConfig, BeamSearch
from deeprubik.updaters.value import DaviConfig, DaviUpdater


class RungValue(Heuristic):
    """A value network trained by value iteration (``deeprubik.updaters.value``), solved with a beam search."""
    kind = "rung_value/2"
    updater_config = DaviConfig
    default_net = ResnetConfig()
    default_trainer = TrainerConfig()

    up_cfg: DaviConfig

    def _out_dim(self) -> int:
        return 1

    def _default_search(self) -> BeamSearch:
        return BeamSearch(BeamConfig())

    def _make_updater(self) -> DaviUpdater:
        return DaviUpdater(self.up_cfg, self.env, self.state, self.value, self.tr_cfg.batch_size, self.tr_cfg.amp)

    def value(self, states: torch.Tensor) -> torch.Tensor:
        return self._first_output(self.net, states)

    def test(self) -> dict:
        """Greedy rollouts from fresh walk states: the share solved and their mean cost."""
        states, _bound = self.updater.walks.ends(self.tr_cfg.test_states)
        solved, cost = greedy_rollout(self.env, self.value, states, max_steps=4 * self.up_cfg.walk_max)
        return {"greedy_solved": float(solved.float().mean()),
                "greedy_cost": float(cost[solved].mean()) if bool(solved.any()) else float("nan")}

    @classmethod
    def modern_settings(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        saved = dict(data["cfg"])
        if "n_poses" in data.get("net_config", {}):       # a bandaged shape network from before the refactor counted
            saved.pop("search_chunk", None)               # searches there, not children
        return saved
