"""Q-learning for a token network, on one puzzle or on many at once (docs/universal_network.md, section 3.5 and Gates D and E).

The network is ``deeprubik.tokens.net.TokenNet``: V(s) = H(s) + r(s) and Q(s,a) = c(a) + H(child) + r(s) + A(s,a). Training states
come from the stratified walks of ``deeprubik.whole.walks`` on paired states.

**Targets.** For every training state:
- The online network scores every action of the state's phase, in one pass. The ``top`` actions it ranks best and ``explore``
  random ones are chosen.
- Each chosen child gets y(s,a) = c(a) + V_target(child): the target network's value of that one child, 0 at the goal. It is not a
  minimum over the child's own Q outputs: a minimum over hundreds of noisy outputs is biased low, and that bias sank the
  single Maltese network (docs/one_network.md).
- r(s) learns the least y among the online network's ``top`` choices, minus H(s) (``v_target`` min_top): a minimum over a few
  values, not hundreds. The pure double estimator (greedy: y at the online network's greedy action alone) is the other choice.
- Every rule is biased high while the online ranking is poor: its top choices miss the best action, so their least target is too
  high. On the toy (4 minutes each) greedy and the top-4 minimum both ran about +2, the top-8 minimum +1.4.
- Q(s,a) learns y(s,a) for the chosen actions.

One target pass per chosen child makes the cost of an update independent of the phase's number of actions; value iteration needs
one value pass per action. While the target copy is still zero, V_target = H and the first targets are the shaped potential.

**Many puzzles.** Each update draws ``puzzles_per_update`` tasks by their weights, makes each one's targets on its own fresh
states, and trains on a mix of them, one puzzle per batch: the token count and the action set are then fixed in a batch, so
nothing is padded, while the optimiser sees every drawn puzzle in turn. Losses are in each puzzle's own cost units, so a puzzle
with long solutions does not drown the others.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from deeprubik.base.env import ValueFn
from deeprubik.base.levers import lever
from deeprubik.base.trainer import TrainState
from deeprubik.base.updater import Loss, TrainingData, Updater
from deeprubik.factories import updater_factory
from deeprubik.tokens.tasks import Task
from deeprubik.tokens.value import TokenValue


@dataclass
class TokenQConfig:
    """Where the targets of a token network come from when it learns by itself."""
    states_per_update: int = lever(32768, "st", "training states per update, shared by the puzzles drawn")
    puzzles_per_update: int = lever(4, "ppu", "puzzles drawn per update when there are several")
    top: int = lever(4, "top", "actions per state chosen as the network's best ...")
    explore: int = lever(4, "ex", "... and chosen at random among the phase's actions")
    all_below: int = lever(0, "all", "a phase with at most this many actions has every action chosen, so its targets are value "
                                     "iteration's; 0 is never")
    v_target: str = lever("min_top", "vt", "the target of V: the least of the top choices', or the greedy choice's alone",
                          choices={"minTop": "min_top", "greedy": "greedy"})
    rank_weight: float = lever(0.0, "rw", "weight of a loss on the order of each state's chosen actions; the other losses weigh "
                                          "every action alike, but a search only needs the best few in the right order")
    rank_tau: float = lever(0.15, "rt", "its temperature, in mean action costs: smaller looks only at the very best actions")
    horizon: int = lever(1, "hz", "2 looks one action further for a cheaper way (limited-horizon targets)")
    h_top: int = lever(8, "ht", "horizon 2: children per state, the network's best, whose own actions are valued ...")
    h_inner: int = lever(4, "hi", "... over this many of those actions, the network's best")
    batch_children: int = lever(1 << 17, "bc", "most states times actions in a training step; lower it if memory runs out")


def rank_loss(q: torch.Tensor, q_target: torch.Tensor, tau: float) -> torch.Tensor:
    """Listwise ranking loss over each row's actions (ListNet, as a KL divergence).

    It compares the teacher's softmax over -Q / tau with the student's, for (n, m) action values per row. The actions within a
    few tau of the best carry almost all the weight, so errors on actions a search would not take hardly count. The loss is 0
    when the two rank the same with the same gaps, and it ignores a constant shift of a row."""
    target = torch.softmax(-q_target.float() / tau, dim=1)
    return F.kl_div(torch.log_softmax(-q.float() / tau, dim=1), target, reduction="batchmean")


class PhaseTargets(NamedTuple):
    """The training rows of one puzzle's phase k."""
    parents: torch.Tensor          # (n, W)
    chosen: torch.Tensor           # (n, m) positions in the phase's actions
    y: torch.Tensor                # (n, m) their targets
    v: torch.Tensor                # (n,) the target of V


class QTargets:
    """The targets of one puzzle: ``online`` chooses the actions, ``child_value`` values their children."""

    def __init__(self, cfg: TokenQConfig, online: TokenValue, child_value: ValueFn) -> None:
        self.cfg, self.online, self.env, self.child_value = cfg, online, online.env, child_value

    @torch.no_grad()
    def __call__(self, states: torch.Tensor, chunk: int = 2048) -> dict[int, PhaseTargets]:
        """Per phase, the rows of its states. Goal states are left out."""
        env, cfg = self.env, self.cfg
        phase = env.phase(states)
        out = {}
        for k in range(env.K):
            rows = torch.nonzero(phase == k).reshape(-1)
            if rows.numel() == 0:
                continue
            n_act = env.phase_actions[k].shape[0]
            every = n_act <= cfg.all_below
            top = n_act if every else min(cfg.top, n_act)
            parts = []
            for some in rows.split(chunk):
                parents = states[some]
                n = parents.shape[0]
                q, _ = self.online.q_values(parents, k)
                chosen = torch.topk(q, top, dim=1, largest=False).indices                       # column 0 is greedy
                if not every:
                    random = torch.randint(0, n_act, (n, cfg.explore), device=env.device)
                    chosen = torch.cat([chosen, random], 1)                                     # (n, m)
                m = chosen.shape[1]
                kids = env.step(parents.repeat_interleave(m, 0), env.phase_actions[k][chosen].reshape(-1))
                cost = env.phase_costs[k][chosen]
                y = cost + self.child_value(kids).reshape(n, m)
                if cfg.horizon >= 2:
                    y = torch.minimum(y, cost + self.lookahead(kids.reshape(n, m, -1), min(cfg.h_top, top)))
                v = y[:, :top].min(1).values if cfg.v_target == "min_top" else y[:, 0]
                parts.append(PhaseTargets(parents, chosen, y, v))
            out[k] = PhaseTargets(*(torch.cat(columns) for columns in zip(*parts)))
        return out

    @torch.no_grad()
    def lookahead(self, kids: torch.Tensor, h_top: int, goal_chunk: int = 1 << 20, q_chunk: int = 1024) -> torch.Tensor:
        """The second step of a limited-horizon target, for children (n, m, W) of n parents, best first.

        Returns (n, m): the least cost-to-go of each child found one step further, or inf.
        - Every child: c(b) of each of its own actions b (its phase's, as the mask allows) that reaches the goal. Only stepping,
          no network, so the states two moves from the goal get exact targets.
        - The first ``h_top`` children of each parent: also c(b) + the value of the grandchild over the ``h_inner`` actions the
          online network ranks best for that child. One network picks and another values, as a double estimator, so the least of
          the few values is not a least over the valuing network's own noise.
        A goal child gets inf: its target c(a) is already exact."""
        env = self.env
        n, m, width = kids.shape
        flat = kids.reshape(n * m, width)
        best = torch.full((n * m,), float("inf"), device=env.device)
        phase = env.phase(flat)
        valued = torch.zeros(n, m, dtype=torch.bool, device=env.device)
        valued[:, :h_top] = True
        valued = valued.reshape(-1)
        for k in torch.unique(phase).tolist():
            if k >= env.K:
                continue                                          # the goal: nothing to add
            rows = torch.nonzero(phase == k).reshape(-1)
            n_act, cost = env.phase_actions[k].shape[0], env.phase_costs[k].float()
            for some in rows.split(max(1, goal_chunk // n_act)):
                after = env.children(flat[some], k)
                hit = env.is_goal(after.reshape(-1, width)).reshape(some.numel(), n_act)
                inf = torch.full(hit.shape, float("inf"), device=env.device)
                best[some] = torch.minimum(best[some], torch.where(hit, cost[None, :].expand_as(inf), inf).min(1).values)
            inner = min(self.cfg.h_inner, n_act)
            chosen_rows = rows[valued[rows]]
            for some in chosen_rows.split(q_chunk) if chosen_rows.numel() else ():
                q, _ = self.online.q_values(flat[some], k)
                pick = torch.topk(q, inner, dim=1, largest=False).indices
                after = env.step(flat[some].repeat_interleave(inner, 0), env.phase_actions[k][pick].reshape(-1))
                v = (cost[pick] + self.child_value(after).reshape(some.numel(), inner)).min(1).values
                best[some] = torch.minimum(best[some], v)
        return best.reshape(n, m)


class _PuzzleBatches:
    """Batches of one puzzle's phase each, drawn in proportion to the rows it has."""

    def __init__(self, rows: dict[tuple[str, int], PhaseTargets], actions: dict[tuple[str, int], int],
                 batch_children: int) -> None:
        self.rows, self.actions, self.batch_children = rows, actions, batch_children
        self.keys = list(rows)
        size = np.array([rows[key].parents.shape[0] for key in self.keys], dtype=float)
        self.share = size / size.sum()

    def draw(self, size: int) -> tuple:
        name, k = self.keys[int(np.random.choice(len(self.keys), p=self.share))]
        data = self.rows[name, k]
        b = max(16, min(size, self.batch_children // self.actions[name, k]))
        rows = torch.randint(0, data.parents.shape[0], (b,), device=data.parents.device)
        return name, k, *(column[rows] for column in data)


@updater_factory.register("token_q", TokenQConfig, "Q-learning for one token network on one or many puzzles")
class TokenQUpdater(Updater):
    def __init__(self, cfg: TokenQConfig, tasks: Sequence[Task], state: TrainState, amp: bool = True) -> None:
        blocked = [task.name for task in tasks if task.env.wp.legality is not None]
        if blocked:
            raise ValueError(f"Q-learning takes every action to be possible, but moves of {', '.join(blocked)} can be blocked: "
                             "distil a teacher instead (deeprubik.tokens.distil)")
        self.cfg, self.state = cfg, state
        self.tasks = {task.name: task for task in tasks}
        self.online = {name: TokenValue(state.net, task.env, task.baseline, amp) for name, task in self.tasks.items()}
        self.target = {name: TokenValue(state.target, task.env, task.baseline, amp) for name, task in self.tasks.items()}
        self.targets = {name: QTargets(cfg, self.online[name], self._child_value(name)) for name in self.tasks}

    def _child_value(self, name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        """V_target of a puzzle's states: H alone while the target copy is still zero."""
        online, target = self.online[name], self.target[name]

        def value(states: torch.Tensor) -> torch.Tensor:
            if not self.state.target_is_zero:
                return target.value(states)
            v = online.potential(states).clamp(min=0)
            return torch.where(online.env.is_goal(states), torch.zeros_like(v), v)

        return value

    def _draw(self) -> list[str]:
        names = list(self.tasks)
        if len(names) == 1:
            return names
        weight = np.array([self.tasks[name].weight for name in names], dtype=float)
        n = min(self.cfg.puzzles_per_update, len(names))
        return [str(name) for name in np.random.choice(names, size=n, replace=False, p=weight / weight.sum())]

    def new_data(self, update: int, trained_seconds: float) -> TrainingData:
        drawn = self._draw()
        each = max(256, self.cfg.states_per_update // len(drawn))
        rows = {(name, k): data for name in drawn
                for k, data in self.targets[name](self.tasks[name].sampler.sample(each)).items()}
        actions = {(name, k): self.tasks[name].env.phase_actions[k].shape[0] for name, k in rows}
        return TrainingData(_PuzzleBatches(rows, actions, self.cfg.batch_children), torch.cat([data.v for data in rows.values()]))

    def loss(self, batch: tuple) -> Loss:
        name, k, parents, chosen, y, v = batch
        value, cfg = self.online[name], self.cfg
        scale = value.env.scale
        q, r = value.q_values(parents, k, grad=True)
        q = q.gather(1, chosen)
        fit = (F.smooth_l1_loss(q / scale, y / scale)
               + F.smooth_l1_loss(r / scale, (v - value.potential(parents)) / scale))
        total = fit
        if cfg.rank_weight > 0:
            tau = cfg.rank_tau * float(value.env.phase_costs[k].float().mean())
            total = fit + cfg.rank_weight * rank_loss(q, y, tau)
        return Loss(total, {name: fit} if len(self.tasks) > 1 else {}, fit)
