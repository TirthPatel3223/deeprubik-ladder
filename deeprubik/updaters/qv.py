"""Training data for a Q-and-V network: one network, column 0 the cost-to-go V(s), column 1 + a the cost Q(s, a) of
action a plus the cost-to-go from where it leads.

Why: a value search runs the network once for every child of every beam state, a Q search once for every beam state
(``deeprubik.pathfinding.beam``). On the Tangram Cube Extreme's rungs of 163 and 192 macros that is the difference between
minutes and seconds on a CPU, which is what solving in a browser needs.

Two ways to label a state, by the ``teacher`` and ``self`` levers:

``teacher``  distillation from a trained value network: V = V_T(s), Q(s, a) = cost(a) + V_T(s . a).
``self``     value iteration on the network's own target copy: Q(s, a) = cost(a) + V(s . a), V = min over a of Q(s, a),
             capped by the cost of the walk that made the state and by the paths its own searches solved.
             ``anchor`` keeps a share of the teacher's labels.

The states are random walks and, from ``sfrom`` minutes on, the states the network's own Q searches visit, kept in a
replay buffer: the network is trained where its search goes. The loss is V's error, Q's error, and the error of Q with
each state's mean removed, which is what ranks a state's actions against each other.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from deeprubik.base.env import Env, QVFn, ValueFn
from deeprubik.base.levers import lever
from deeprubik.base.search import SearchTimeout
from deeprubik.base.trainer import TrainState
from deeprubik.base.updater import Loss, TrainingData, Updater
from deeprubik.factories import updater_factory
from deeprubik.nnets.resnet_fc import evaluate
from deeprubik.pathfinding.beam import q_beam_search
from deeprubik.updaters.backup import child_values
from deeprubik.updaters.replay import Batches, PathLabels, ReplayBuffer
from deeprubik.updaters.value import path_labels
from deeprubik.updaters.walks import WalkConfig, WalkSampler

Starts = torch.Tensor | Callable[[int], torch.Tensor]


@dataclass
class QVConfig(WalkConfig):
    """Where a Q-and-V network's training states and labels come from."""
    walk_max: int = lever(40, "w", "longest random walk, in actions")
    labels: str = lever("teacher", "labels", "who labels the states: a trained value network, or the network's own target "
                        "copy", choices={"teacher": "teacher", "self": "self"})
    teacher_weight: float = lever(0.0, "anchor", "with self labels: share of the walk states the teacher still labels")
    walk_pool: int = lever(0, "pool", "labelled walk states kept across updates (teacher labels only); 0 uses each "
                                      "update's own")
    search_from: float = lever(5.0, "sfrom", "minutes of training before the network's own searches feed the buffer")
    search_starts: int = lever(24, "sn", "Q searches per update; 0 is off")
    search_width: int = lever(1024, "sb", "their beam width")
    search_rerank: int = lever(4, "sr", "their shortlist, in beam widths")
    search_weight: float = lever(0.3, "sw", "their weight on the cost so far")
    search_seconds: float = lever(6.0, "sec", "seconds allowed for each search")
    search_share: float = lever(0.5, "ss", "share of every batch drawn from the states those searches visited")
    buffer_size: int = lever(1_000_000, "rb", "visited states kept in the replay buffer")
    v_weight: float = lever(1.0, "vw", "weight of V's error in the loss")
    centred_weight: float = lever(1.0, "cw", "weight of the error of Q with each state's mean removed: the ranking of a "
                                             "state's actions")


@updater_factory.register("qv", QVConfig, "labels for a Q-and-V network: distilled from a value network, or its own")
class QVUpdater(Updater):
    def __init__(self, cfg: QVConfig, env: Env, state: TrainState, qv_fn: QVFn, teacher: ValueFn | None = None,
                 starts: Starts | None = None, batch_size: int = 8192, amp: bool = True,
                 gen: torch.Generator | None = None) -> None:
        """``starts``: states as the solver meets them (a tensor to draw from, or a function that makes n of them). Half
        of the searches start there, the other half from long walks; all of them when ``starts`` is a function."""
        if teacher is None and (cfg.labels == "teacher" or cfg.teacher_weight > 0):
            raise ValueError("these labels need a teacher: a trained value network of the same environment")
        self.cfg, self.env, self.state, self.qv_fn, self.teacher = cfg, env, state, qv_fn, teacher
        self.starts, self.batch_size, self.amp, self.gen = starts, batch_size, amp, gen
        self.scale = env.scale
        self.walks = WalkSampler(env, cfg, gen)
        self.paths = PathLabels(size=2_000_000)
        self.visited = ReplayBuffer(cfg.buffer_size, (None, None, torch.float16))
        self.pool = ReplayBuffer(max(1, cfg.walk_pool), (None, None, torch.float16))

    # -- labels ------------------------------------------------------------------------------------------------------
    def label_teacher(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """V = V_T(s), Q = cost + V_T(child)."""
        q = self.env.costs[None, :] + child_values(self.env, states, self.teacher)
        v = self.env.with_goal(states, self.teacher(states).reshape(-1).clamp(min=0))
        return v, q

    def label_self(self, states: torch.Tensor, bound: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Q = cost + V_target(child), V = min over a of Q, both capped by what solved paths cost, V also by ``bound``."""
        env = self.env

        def target_v(x: torch.Tensor) -> torch.Tensor:
            if self.state.target_is_zero:
                return torch.zeros(x.shape[0], device=x.device)
            v = evaluate(self.state.target, x, amp=self.amp)[:, 0].clamp(min=0)
            return torch.minimum(v, self.paths.lookup(env.hash(x))) if len(self.paths) else v

        q = env.costs[None, :] + child_values(env, states, target_v)
        v = q.min(dim=1).values
        if bound is not None and env.reversible:
            v = torch.minimum(v, bound)
        if len(self.paths):
            v = torch.minimum(v, self.paths.lookup(env.hash(states)))
        return env.with_goal(states, v), q

    def label(self, states: torch.Tensor, bound: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.labels == "teacher":
            return self.label_teacher(states)
        k = 0 if bound is None else int(states.shape[0] * self.cfg.teacher_weight)
        if k == 0:
            return self.label_self(states, bound)
        parts = self.label_teacher(states[:k]), self.label_self(states[k:], bound[k:])
        return torch.cat([parts[0][0], parts[1][0]]), torch.cat([parts[0][1], parts[1][1]])

    # -- data --------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def new_data(self, update: int, trained_seconds: float) -> TrainingData:
        cfg = self.cfg
        self.walks.trained_seconds = trained_seconds
        states, bound = self.walks.update_states()
        if states.shape[0] > cfg.states_per_update:                    # trails can give more than asked for
            pick = torch.randperm(states.shape[0], device=states.device, generator=self.gen)[:cfg.states_per_update]
            states, bound = states[pick], bound[pick]
        v, q = self.label(states, bound)
        stats: dict[str, float] = {}
        if trained_seconds / 60.0 >= cfg.search_from and cfg.search_starts > 0:
            stats = self._search(update)
        main = (states, v, q)
        if cfg.walk_pool > 0 and cfg.labels == "teacher":               # own labels go stale as the network moves
            self.pool.add(*main)
            main = self.pool.columns
        side = self.visited.columns if len(self.visited) >= self.batch_size else None
        return TrainingData(Batches(main, side, cfg.search_share, self.gen), v, stats)

    def _search_starts(self) -> torch.Tensor:
        cfg, n = self.cfg, self.cfg.search_starts
        if callable(self.starts):
            return self.starts(n)
        parts = []
        half = n // 2 if self.starts is not None else 0
        if half:
            pick = torch.randint(0, self.starts.shape[0], (half,), device=self.env.device, generator=self.gen)
            parts.append(self.starts[pick])
        parts.append(self.walks.ends(n - half, longest=cfg.walk_max, shortest=cfg.walk_max // 2)[0])
        return torch.cat(parts)

    def _search(self, update: int) -> dict[str, float]:
        """The network's own Q searches: the states they visit go into the replay buffer, their paths into the labels."""
        cfg, env = self.cfg, self.env
        starts = self._search_starts()
        visited: list[torch.Tensor] = []
        costs = []
        for start in starts:
            try:
                found = q_beam_search(env, self.qv_fn, start, width=cfg.search_width, rerank=cfg.search_rerank,
                                      weight=cfg.search_weight, max_steps=max(200, 6 * cfg.walk_max),
                                      deadline=time.time() + cfg.search_seconds, on_beam=visited.append)
            except SearchTimeout:
                continue
            if found is None:
                continue
            costs.append(found.cost)
            if cfg.labels == "self" and found.moves:
                path, left = path_labels(env, start, found.moves)
                self.paths.add(path, left, env.hash(path), update)
        if visited:
            x = torch.cat(visited)
            x = x[torch.randperm(x.shape[0], device=x.device, generator=self.gen)[:max(1, cfg.states_per_update // 2)]]
            self.visited.add(x, *self.label(x))
        return {"search_solved": len(costs) / max(1, starts.shape[0]),
                "search_cost": sum(costs) / len(costs) if costs else float("nan"), "visited": len(self.visited)}

    # -- loss --------------------------------------------------------------------------------------------------------
    def loss(self, batch: tuple) -> Loss:
        states, v, q = batch
        out = self.state.net(states).float() / self.scale
        q = q.float() / self.scale
        legal = torch.isfinite(q) if self.env.can_block else None
        return qv_loss(out[:, 0], out[:, 1:], v.float() / self.scale, q, legal, self.cfg.v_weight,
                       self.cfg.centred_weight)


def qv_loss(v: torch.Tensor, q: torch.Tensor, v_target: torch.Tensor, q_target: torch.Tensor,
            legal: torch.Tensor | None = None, v_weight: float = 1.0, centred_weight: float = 1.0) -> Loss:
    """Squared errors of V, of Q, and of Q centred on each state's mean. With ``legal`` (N, A) the blocked actions, which
    have no Q, count nowhere."""
    loss_v = F.mse_loss(v, v_target)
    if legal is None:
        loss_q = F.mse_loss(q, q_target)
        centred = F.mse_loss(q - q.mean(1, keepdim=True), q_target - q_target.mean(1, keepdim=True))
    else:
        w = legal.float()
        per_state = w.sum(1, keepdim=True).clamp(min=1)
        target = torch.where(legal, q_target, torch.zeros_like(q_target))
        loss_q = ((q - target).pow(2) * w).sum() / w.sum().clamp(min=1)
        q0 = q - (q * w).sum(1, keepdim=True) / per_state
        t0 = target - (target * w).sum(1, keepdim=True) / per_state
        centred = ((q0 - t0).pow(2) * w).sum() / w.sum().clamp(min=1)
    return Loss(v_weight * loss_v + loss_q + centred_weight * centred,
                {"loss_v": loss_v, "loss_q": loss_q, "loss_centred": centred})
