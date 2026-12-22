"""Value iteration: training data for a cost-to-go network V.

This is DeepCubeA's deep approximate value iteration (Agostinelli et al.; DeepXube is MIT licensed,
https://github.com/forestagostinelli/deepxube) on one ``Env``: states from random walks of the environment's own moves,
and the target of a state is the best of its children by the target copy of the network. Its levers, each off or at
DeepCubeA's setting by default except the first:

``ub``      caps every target by the cost of the walk that made the state, a true upper bound on its cost-to-go. It makes
            the first targets informative before the bootstrap has propagated.
``lhbl``    takes a share of the states from limited-horizon searches and backs their targets up from the search's
            frontier (``deeprubik.pathfinding.limited_horizon``). A region where the network is too low is raised in one
            update instead of one action per target refresh.
``search1`` the states of those searches with one-step targets: LHBL's own ablation.
``cur``     grows the longest walk over the first minutes of training.
``wk``      keeps every state along each walk.
``ps``      runs beam searches with the network being trained and labels every state on the paths they find with the cost
            that was still spent from it (``deeprubik.updaters.replay.PathLabels``).

What a goal is worth and where walks start belong to the environment, so all of these also work when the goal is the next
rung's value (``deeprubik.ladder.landing``) and when moves can be blocked.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from deeprubik.base.env import Env, ValueFn
from deeprubik.base.levers import lever
from deeprubik.base.search import SearchTimeout
from deeprubik.base.trainer import TrainState
from deeprubik.base.updater import Loss, TrainingData, Updater
from deeprubik.factories import updater_factory
from deeprubik.nnets.resnet_fc import evaluate
from deeprubik.pathfinding.beam import beam_search
from deeprubik.pathfinding.limited_horizon import limited_horizon_search
from deeprubik.updaters.backup import one_step_targets
from deeprubik.updaters.replay import Batches, PathLabels
from deeprubik.updaters.walks import WalkConfig, WalkSampler


@dataclass
class DaviConfig(WalkConfig):
    """Where a value network's training states and targets come from."""
    ub_walk: bool = lever(True, "ub", "cap every target by the cost of the walk that made the state")
    target_mode: str = lever("one_step", "target", "how targets are made: from one action, backed up from a search "
                             "(LHBL), or from one action on the search's states",
                             choices={"one": "one_step", "lhbl": "lhbl", "search1": "search_one_step"})
    search_expansions: int = lever(20, "se", "states expanded by each of those searches: the horizon")
    search_weight: float = lever(0.3, "sw", "their weight on the cost so far: 0 greedy best-first, 1 A*")
    # A search picks the states the network values low. With nothing else to hold the others the values drift high
    # (docs/lhbl.md): at 1.0 a short exact rung ended 2.3 moves too high, at 0.1 within 0.2.
    search_share: float = lever(0.2, "ss", "share of an update's states taken from those searches; near 1 the values "
                                           "drift high")
    search_chunk: int = lever(1 << 17, "sc", "children valued at once by those searches; lower it if memory runs out")
    path_searches: int = lever(0, "ps", "beam searches per update whose solution paths are used as labels; 0 is off")
    path_width: int = lever(1024, "pw", "beam width of the path searches")
    path_seconds: float = lever(2.0, "pt", "seconds allowed for each path search")
    path_share: float = lever(0.15, "pshare", "share of every batch drawn from the labelled path states")
    path_buffer: int = lever(100_000, "pbuf", "labelled path states kept")
    target_chunk: int = lever(8192, "tc", "states whose targets are computed at once; lower it if memory runs out")


@updater_factory.register("davi", DaviConfig, "value iteration for a V network: one-step, LHBL and path-label targets")
class DaviUpdater(Updater):
    def __init__(self, cfg: DaviConfig, env: Env, state: TrainState, value_fn: ValueFn, batch_size: int = 8192,
                 amp: bool = True, gen: torch.Generator | None = None) -> None:
        """``value_fn`` is the value function of the network being trained, for the path searches."""
        self.cfg, self.env, self.state, self.value_fn = cfg, env, state, value_fn
        self.batch_size, self.amp, self.gen = batch_size, amp, gen
        self.scale = env.scale
        self.walks = WalkSampler(env, cfg, gen)
        self.paths = PathLabels(cfg.path_buffer)

    # -- targets -----------------------------------------------------------------------------------------------------
    def target_value(self, states: torch.Tensor) -> torch.Tensor:
        """The target copy's cost-to-go, never negative; 0 before its first refresh."""
        if self.state.target_is_zero:
            return torch.zeros(states.shape[0], device=self.env.device)
        return evaluate(self.state.target, states, amp=self.amp).reshape(-1).clamp_(min=0)

    def bounded(self, targets: torch.Tensor, bound: torch.Tensor) -> torch.Tensor:
        return torch.minimum(targets, bound) if self.cfg.ub_walk and self.env.reversible else targets

    def one_step(self, states: torch.Tensor) -> torch.Tensor:
        return one_step_targets(self.env, states, self.target_value, self.cfg.target_chunk)

    # -- data --------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def new_data(self, update: int, trained_seconds: float) -> TrainingData:
        cfg = self.cfg
        self.walks.trained_seconds = trained_seconds
        stats: dict[str, float] = {}
        if cfg.target_mode == "one_step":
            states, bound = self.walks.update_states()
            targets = self.bounded(self.one_step(states), bound)
        else:
            states, targets, stats = self._search_data()
        if not bool(torch.isfinite(targets).all()):
            raise RuntimeError("a training state has no legal move")
        if cfg.walk_curriculum > 0:
            stats["walk"] = self.walks.longest()
        side = None
        if cfg.path_searches > 0:
            stats |= self._search_paths(update)
            if len(self.paths) >= self.batch_size:           # once it holds a batch's worth of states
                side = (self.paths.states, self.paths.labels)
        return TrainingData(Batches((states, targets), side, cfg.path_share, self.gen), targets, stats)

    def _search_data(self) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """The states of limited-horizon searches for ``search_share`` of the update, walk states with one-step targets for
        the rest. Also how far the backup moved the search states from their one-step targets."""
        cfg, env = self.cfg, self.env
        if cfg.walkers > 0:                                  # starts and plain states both come from one set of trails
            pool, pool_bound = self.walks.update_states()
            n = pool.shape[0]

            def walk_states(k: int) -> tuple[torch.Tensor, torch.Tensor]:
                pick = torch.randint(0, n, (k,), device=env.device, generator=self.gen)
                return pool[pick], pool_bound[pick]
        else:
            n = cfg.states_per_update
            walk_states = self.walks.ends
        need = max(1, round(n * cfg.search_share))
        most = max(1, cfg.search_chunk // env.n_actions)
        all_states, all_targets, lifts = [], [], []
        got = searches = 0
        while got < need:                                    # a search that reaches the goal early gives fewer states
            per_search = got / searches if searches else cfg.search_expansions
            k = min(most, max(64, math.ceil((need - got) / max(1.0, per_search))))
            starts, bound = walk_states(k)
            nodes = limited_horizon_search(env, self.target_value, starts, cfg.search_expansions, cfg.search_weight)
            targets = nodes.backed_up if cfg.target_mode == "lhbl" else nodes.one_step
            targets = self.bounded(targets, bound[:, None] + nodes.g)      # back along the path, then along the walk
            take = nodes.valid.nonzero()
            if take.shape[0] > need - got:                   # a random part, not the first searches' nodes
                take = take[torch.randperm(take.shape[0], device=env.device, generator=self.gen)[:need - got]]
            i, t = take[:, 0], take[:, 1]
            all_states.append(nodes.states[i, t])
            all_targets.append(targets[i, t])
            lifts.append((nodes.backed_up - nodes.one_step)[i, t])
            got += take.shape[0]
            searches += k
        n_plain = round(n * (1 - cfg.search_share))
        if n_plain > 0:
            plain, bound = walk_states(n_plain)
            all_states.append(plain)
            all_targets.append(self.bounded(self.one_step(plain), bound))
        lift = torch.cat(lifts)
        return torch.cat(all_states), torch.cat(all_targets), {
            "search_lift": float(lift.mean()), "search_raised": float((lift > 1e-3).float().mean())}

    def _search_paths(self, update: int) -> dict[str, float]:
        """Beam searches with the current network from walks of half to full length; every state on a solution path is
        labelled with the cost the path still spent from it."""
        cfg, env = self.cfg, self.env
        longest = self.walks.longest()
        starts, _bound = self.walks.ends(cfg.path_searches, longest=longest, shortest=max(1, longest // 2))
        costs = []
        states, labels = [], []
        for start in starts:
            try:
                found = beam_search(env, self.value_fn, start, width=cfg.path_width, max_steps=max(200, 6 * cfg.walk_max),
                                    weight=cfg.search_weight, deadline=time.time() + cfg.path_seconds)
            except SearchTimeout:
                continue
            if found is None or not found.moves:
                continue
            path, left = path_labels(env, start, found.moves)
            states.append(path)
            labels.append(left)
            costs.append(float(left[0]))
        if states:
            x = torch.cat(states)
            self.paths.add(x, torch.cat(labels), env.hash(x), update)
        return {"paths_solved": len(costs) / max(1, starts.shape[0]),
                "path_cost": sum(costs) / len(costs) if costs else float("nan"), "path_states": len(self.paths)}

    # -- loss --------------------------------------------------------------------------------------------------------
    def loss(self, batch: tuple) -> Loss:
        states, targets = batch
        values = self.state.net(states).reshape(-1)
        return Loss(F.mse_loss(values.float() / self.scale, targets / self.scale))

    # -- persistence -------------------------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"path": self.paths.state_dict()}

    def load_state_dict(self, data: dict) -> None:
        self.paths.load_state_dict(data.get("path"))


def path_labels(env: Env, start: torch.Tensor, moves: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """The states along a solution, without its goal, and the cost the path still spent from each (what its goal is
    worth included): an upper bound on each state's cost-to-go."""
    path = env.follow(start, moves)
    costs = env.move_costs(torch.as_tensor(moves, dtype=torch.long, device=env.device)).float()
    _at, worth = env.goal_mask(path[-1:])
    return path[:-1], torch.flip(torch.cumsum(torch.flip(costs, [0]), 0), [0]) + worth
