"""One value network for the whole puzzle: its values, where its training targets come from, and its file.

The value is V(s) = H(s) + r(s), with H the potential of ``deeprubik.whole.shaping`` and r the network's output. Training is the
package's one loop (``deeprubik.base.trainer``) on the stratified walks of ``deeprubik.whole.walks``. What a state's target is
depends on ``labels``:

``bellman``  the best of its phase's actions by the target copy of the network, as DeepCubeA. There is no walk-cost bound: under
             the mask the reversed walk is not always a legal path (an action can solve a later rung by accident and change
             the phase), so the bound could be wrong.
``teacher``  a teacher's value (``deeprubik.whole.ladder_teacher``: the ladder's own tables and rung networks). Each sampled state
             brings the child the teacher rates cheapest and ``kids`` random ones, so that the network learns the differences
             between siblings, which is what the search ranks.

The minimum over hundreds of noisy children is biased low, by more the more actions a phase has. Three levers act on that:
``double`` lets the online network choose the action and the target copy value it; ``twin`` trains two networks, each choosing the
children the other values; ``cw`` mixes the chooser's own value back in, because a chosen child is biased high instead.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch.nn import functional as F

from deeprubik.base.levers import lever
from deeprubik.base.trainer import TrainerConfig, TrainState
from deeprubik.base.updater import Loss, TrainingData, Updater
from deeprubik.factories import updater_factory
from deeprubik.heuristics.base import Heuristic
from deeprubik.nnets.resnet_fc import ResnetConfig, evaluate, fuse
from deeprubik.updaters.replay import Batches
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.puzzle import WholePuzzle
from deeprubik.whole.search import PhasedBeamConfig, PhasedBeamSearch
from deeprubik.whole.shaping import Baseline, ShapingConfig
from deeprubik.whole.walks import PhaseSampler, PhaseWalkConfig


class WholeTeacher(Protocol):
    def value(self, states: torch.Tensor) -> torch.Tensor: ...
    def child_values(self, parents: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class WholeConfig(PhaseWalkConfig, ShapingConfig):
    """Where a whole-puzzle network's training states and targets come from."""
    states_per_update: int = lever(200_000, "st", "training states made per update")
    labels: str = lever("bellman", "labels", "who says what a state costs: the network itself, or a teacher (the ladder)",
                        choices={"bellman": "bellman", "teacher": "teacher"})
    kids: int = lever(4, "kids", "teacher: random children trained on with each state, besides the teacher's best one")
    double: bool = lever(False, "double", "the online network chooses the action of a target, the target copy values it")
    twin: bool = lever(False, "twin", "two networks, each valuing the children the other chooses")
    twin_search: str = lever("a", "ts", "the twin's value in a search: one network alone, or the mean of both",
                             choices={"twinA": "a", "twinMean": "mean"})
    cross_weight: float = lever(1.0, "cw", "with double or twin: share of a target that is the other network's value of the "
                                           "chosen child; the rest is the chooser's own")
    target_children: int = lever(1 << 22, "tc", "children valued at once for the targets; lower it if memory runs out")


class TwinNet(torch.nn.Module):
    """Two value networks, ``a`` and ``b``, with their own weights and their own half of every update's states.

    Each one's targets take the action it values cheapest and the other network's value of that child, so a child chosen
    because one network underrates it is not also valued by that network: the double estimator of double Q-learning and
    TD3. The output, used by the search, is ``a`` alone or the mean of both."""

    def __init__(self, make: Callable[[], torch.nn.Module], mean: bool = False) -> None:
        super().__init__()
        self.a, self.b, self.mean = make(), make(), mean

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return (self.a(states) + self.b(states)) / 2 if self.mean else self.a(states)

    @property
    def scale(self) -> float:
        return self.a.scale

    @scale.setter
    def scale(self, value: float) -> None:
        self.a.scale = self.b.scale = value


class ShapedValues:
    """V = H + r of whole states by any network, through an inference copy that follows the network's training."""

    def __init__(self, env: PhasedEnv, baseline: Baseline, state: TrainState, amp: bool = True) -> None:
        self.env, self.baseline, self.state, self.amp = env, baseline, state, amp
        self._copies: dict[int, tuple[tuple, torch.nn.Module | None]] = {}      # id(network) -> (version, inference copy)

    def __call__(self, states: torch.Tensor, net: torch.nn.Module | None) -> torch.Tensor:
        """H + r, at least 0 and exactly 0 at the goal. ``net`` None means r = 0 (the target copy before its first refresh)."""
        unsolved = self.env.unsolved(states)
        phase = self.env.phase(unsolved=unsolved)
        v = self.baseline(unsolved, phase)
        if net is not None:
            v = v + evaluate(self.inference_copy(net) or net, states, amp=self.amp).reshape(-1)
        v = v.clamp_(min=0)
        return torch.where(phase == self.env.K, torch.zeros_like(v), v)

    def inference_copy(self, net: torch.nn.Module) -> torch.nn.Module | None:
        """A fused copy (``deeprubik.nnets.resnet_fc.FusedResnet``) of a network of this training state, made again when that
        network has changed: the online one after every step, the target copy at every refresh. None for any other module, or
        off the GPU."""
        version = self._version(net)
        if version is None:
            return None
        known = self._copies.get(id(net))
        if known is not None and known[0] == version:
            return known[1]
        if isinstance(net, TwinNet):
            pair = [fuse(net.a), fuse(net.b)]
            copy = None if None in pair else TwinNet(lambda: pair.pop(0), mean=net.mean)
        else:
            copy = fuse(net)
        self._copies[id(net)] = (version, copy)
        return copy

    def _version(self, net: torch.nn.Module) -> tuple | None:
        state = self.state

        def part_of(whole: torch.nn.Module) -> bool:
            return net is whole or isinstance(whole, TwinNet) and (net is whole.a or net is whole.b)

        if part_of(state.net):
            return "online", state.itr
        return ("target", state.target_version) if part_of(state.target) else None


class _TwinBatches:
    """Each network fits its own half of the states: every batch holds as many rows for ``a`` as for ``b``."""

    def __init__(self, states: torch.Tensor, targets: torch.Tensor) -> None:
        half = states.shape[0] // 2
        self.halves = Batches((states[:half], targets[:half])), Batches((states[half:], targets[half:]))

    def draw(self, size: int) -> tuple:
        return tuple(half.draw(size) for half in self.halves)


@updater_factory.register("whole", WholeConfig, "value iteration, or a teacher's labels, for one network over a whole puzzle")
class WholeUpdater(Updater):
    def __init__(self, cfg: WholeConfig, env: PhasedEnv, state: TrainState, values: ShapedValues, sampler: PhaseSampler,
                 teacher: WholeTeacher | None = None) -> None:
        if cfg.labels == "teacher" and teacher is None:
            raise ValueError("labels of a teacher need a teacher: set the heuristic's before training it")
        self.cfg, self.env, self.state, self.values, self.sampler, self.teacher = cfg, env, state, values, sampler, teacher
        self.scale = env.scale

    # -- data --------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def new_data(self, update: int, trained_seconds: float) -> TrainingData:
        if self.cfg.labels == "teacher":
            assert self.teacher is not None
            states = self.with_children(self.cfg.states_per_update)
            targets = self.teacher.value(states)
        else:
            states = self.sampler.sample(self.cfg.states_per_update)
            targets = self.training_targets(states)
        unsolved = self.env.unsolved(states)
        rest = targets - self.values.baseline(unsolved, self.env.phase(unsolved=unsolved))      # the network learns r = V - H
        return TrainingData(_TwinBatches(states, rest) if self.cfg.twin else Batches((states, rest)), targets)

    def with_children(self, n: int) -> torch.Tensor:
        """About ``n`` states: walk states, each with the child the teacher rates cheapest and ``kids`` random ones."""
        assert self.teacher is not None
        parents = self.sampler.sample(n // (2 + self.cfg.kids))
        phase = self.env.phase(parents)
        parts = [parents]
        for k in range(self.env.K):
            rows = parents[phase == k]
            for some in rows.split(2048):
                kids, q = self.teacher.child_values(some, k)
                m, n_act = q.shape
                row = torch.arange(m, device=self.env.device)
                parts.append(kids[row, q.argmin(1)])
                pick = torch.randint(0, n_act, (m, self.cfg.kids), device=self.env.device)
                parts.append(kids[row[:, None], pick].reshape(-1, kids.shape[-1]))
        states = torch.cat(parts)
        return states[torch.randperm(states.shape[0], device=self.env.device)]

    # -- targets -----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def training_targets(self, states: torch.Tensor) -> torch.Tensor:
        """The targets of one update. With twin networks the first half of the states is network a's: a chooses each action
        and b values the child; the second half is b's, the other way round."""
        target = self.state.target
        if self.state.target_is_zero:
            return self.bellman_targets(states, None)
        if self.cfg.twin:
            half = states.shape[0] // 2
            return torch.cat([self.bellman_targets(states[:half], target.b, chooser=target.a),
                              self.bellman_targets(states[half:], target.a, chooser=target.b)])
        return self.bellman_targets(states, target, chooser=self.state.net if self.cfg.double else None)

    @torch.no_grad()
    def bellman_targets(self, states: torch.Tensor, net: torch.nn.Module | None,
                        chooser: torch.nn.Module | None = None) -> torch.Tensor:
        """min over the phase's possible actions of cost + V(child), 0 at the goal. ``net`` None values with H alone.

        With a ``chooser`` the action is the one it values cheapest, and the target ``net``'s value of that child (a double
        backup), mixed with the chooser's own by ``cross_weight`` as in weighted double Q-learning (Zhang, Pan and
        Kochenderfer 2017)."""
        env, cfg = self.env, self.cfg
        phase = env.phase(states)
        out = torch.zeros(states.shape[0], device=env.device)
        for k in range(env.K):
            n_act = env.phase_actions[k].shape[0]
            for rows in torch.nonzero(phase == k).reshape(-1).split(max(1, cfg.target_children // n_act)):
                n = rows.shape[0]
                if n == 0:
                    continue
                kids, entry = env.enter(env.children(states[rows], k).reshape(n * n_act, -1), k)
                cost = (env.phase_costs[k].repeat(n) + entry).reshape(n, n_act)
                q = cost + self.values(kids, net if chooser is None else chooser).reshape(n, n_act)
                legal = env.legal(states[rows], k)
                if legal is not None:
                    q = torch.where(legal, q, torch.full_like(q, float("inf")))
                best = q.min(dim=1)
                if chooser is None:
                    out[rows] = best.values
                    continue
                action = best.indices
                child = kids.reshape(n, n_act, -1)[torch.arange(n, device=env.device), action]
                other = cost[torch.arange(n, device=env.device), action] + self.values(child, net)
                w = cfg.cross_weight
                out[rows] = other if w >= 1.0 else w * other + (1.0 - w) * best.values
        return out

    # -- loss --------------------------------------------------------------------------------------------------------
    def loss(self, batch: tuple) -> Loss:
        net = self.state.net
        if not self.cfg.twin:
            return Loss(self._error(net, *batch))
        for_a, for_b = batch
        return Loss((self._error(net.a, *for_a) + self._error(net.b, *for_b)) / 2)

    def _error(self, net: torch.nn.Module, states: torch.Tensor, rest: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(net(states).reshape(-1).float() / self.scale, rest / self.scale)


class WholeValue(Heuristic):
    """The whole puzzle's value network, its training and its search. What ``up`` leaves open (walk lengths, the phases' shares,
    the smooth potential's fractions) is measured when it is made. ``teacher`` is only needed to train on its labels."""
    kind = "whole_value/2"
    updater_config = WholeConfig
    default_net = ResnetConfig()
    default_trainer = TrainerConfig(force_sync=4)
    fixed_settings = ("baseline", "twin", "labels")

    env: PhasedEnv
    up_cfg: WholeConfig

    def __init__(self, env: PhasedEnv, net: ResnetConfig | None = None, up: WholeConfig | None = None,
                 tr: TrainerConfig | None = None, teacher: WholeTeacher | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        up = up or WholeConfig()
        self.twin = up.twin
        self._twin_mean = up.twin_search == "mean"
        super().__init__(env, net, up, tr)
        self.teacher = teacher
        self.sampler = PhaseSampler(env, up, log)
        measured = bool(up.depths and up.mix_walks)
        if not measured:
            self.sampler.measure_walks()
        if up.baseline == "smooth" and not up.mixed_unsolved:
            up.mixed_unsolved = tuple(self.sampler.mixed_unsolved(k) for k in range(env.K))
        self.sampler.prepare()
        self.values = ShapedValues(env, Baseline(up, env), self.state, self.tr_cfg.amp)
        self.fingerprint = env.wp.fingerprint()

    def _out_dim(self) -> int:
        return 1

    def _make_net(self) -> torch.nn.Module:
        return TwinNet(super()._make_net, mean=self._twin_mean) if self.twin else super()._make_net()

    def _default_search(self) -> PhasedBeamSearch:
        return PhasedBeamSearch(PhasedBeamConfig())

    def _make_updater(self) -> WholeUpdater:
        return WholeUpdater(self.up_cfg, self.env, self.state, self.values, self.sampler, self.teacher)

    @property
    def walk_max(self) -> int:
        return max(self.up_cfg.depths)

    @property
    def max_steps(self) -> int:
        """Search steps before a beam gives up: a few times the longest walks of all phases together."""
        return int(max(200, 4 * sum(self.up_cfg.depths)))

    @torch.no_grad()
    def value(self, states: torch.Tensor) -> torch.Tensor:
        """Estimated cost to solve the whole puzzle: by the online network, or with ``tau`` by its running average (the
        target copy), which averages out the step-to-step jitter of training."""
        averaged = self.tr_cfg.target_tau > 0 and not self.state.target_is_zero
        return self.values(states, self.state.target if averaged else self.state.net)

    def _restore(self, data: Mapping[str, Any], name: str) -> Heuristic:
        want = self.fingerprint
        if data.get("fingerprint") != want:
            raise ValueError(f"{name} was trained for other actions or phases than this ladder's")
        super()._restore(data, name)
        self.fingerprint = want
        return self


def whole_value(wp: WholePuzzle, device: str | None = None, **parts: Any) -> WholeValue:
    """A fresh whole-puzzle network on a device; ``parts`` are ``WholeValue``'s configs."""
    return WholeValue(PhasedEnv(wp, device), **parts)
