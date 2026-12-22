"""Training the shape network of a bandaged puzzle: from any shape back to the home shape, over the moves that are possible.

    run = ShapeRun(get_bandaged("curvy_copter_plus"), "data/partial/curvy_copter_plus/runs/shape.pt")
    run.train()                        # in rounds; stop it any time, the same call goes on
    run.install()                      # give it to the solver if it beats the network the solver has

A value network learns by value iteration on walks from the home shape, every state along each walk (making a move is the slow
part here). A Q-and-V network (``NetworkPlan(kind="qv")``) is distilled from the trained value network for fast solving. Either is
tested by its own search on the simulator's scrambles that are set aside for watching; the final test's are others.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from deeprubik.base.checkpoint import retire
from deeprubik.base.levers import format_levers, lever
from deeprubik.base.trainer import Log, TrainerConfig, print_log
from deeprubik.heuristics import Heuristic, RungQV
from deeprubik.heuristics.plan import Defaults, NetworkPlan, planned_network
from deeprubik.heuristics.rounds import RoundConfig, SearchRounds, SearchTestConfig
from deeprubik.heuristics.testing import beats, solve_states, time_per_state
from deeprubik.nnets.resnet_fc import ResnetConfig
from deeprubik.pathfinding.searches import BeamSearch, QBeamConfig, QBeamSearch
from deeprubik.puzzles.bandaged import BandagedPuzzle
from deeprubik.solvers.home_shape import SHAPE_BEAM, load_shape_network
from deeprubik.updaters.qv import QVConfig
from deeprubik.updaters.value import DaviConfig


@dataclass
class ShapeConfig:
    """Where the walks of a shape network start and which states it is tested on."""
    pool: int = lever(0, "pool", "walks start from this many random home-shape states instead of from the solved one, so the "
                                 "goal is seen in its spread of twists and arrangements; 0 is off")
    pool_rounds: int = lever(30, "pr", "random home-puzzle moves behind each of them")
    tests: str = lever("simulator", "tests", "the test states: the simulator's own scrambles, or walks of prop proposed moves, "
                       "which are far harder", choices={"sim": "simulator", "deep": "deep"})
    starts: str = lever("walks", "starts", "where the searches of a Q-and-V network start while it trains: the ends of its "
                        "walks, or deep walks of prop proposed moves", choices={"walks": "walks", "far": "deep"})
    proposals: int = lever(40_000, "prop", "moves proposed in a deep walk; the blocked ones are skipped")


def shape_defaults(kind: str, teacher: Heuristic | None = None) -> Defaults:
    """The settings the Curvy Copter Plus was trained with. A Q-and-V network walks as far as its teacher did."""
    if kind == "qv":
        up = QVConfig(walkers=4000, walk_max=80 if teacher is None else teacher.walk_max, walk_pool=2_000_000, search_from=3.0,
                      search_starts=16, search_width=1000, search_weight=0.6)
        return Defaults(replace(RungQV.default_net), up, replace(RungQV.default_trainer))
    return Defaults(ResnetConfig(), DaviConfig(walkers=8000, walk_max=50), TrainerConfig(test_states=1000, test_every=20))


def shape_tests(kind: str) -> SearchTestConfig:
    """The searches a shape network is tested with: the first ones the solver makes."""
    return SearchTestConfig(width=1000 if kind == "qv" else SHAPE_BEAM.width, weight=SHAPE_BEAM.weight)


class ShapeRun:
    """One training run, kept in ``checkpoint`` and the files beside it (``deeprubik.heuristics.rounds``)."""

    def __init__(self, puzzle: BandagedPuzzle, checkpoint: str | Path, plan: NetworkPlan | None = None,
                 rounds: RoundConfig | None = None, tests: SearchTestConfig | None = None, cfg: ShapeConfig | None = None,
                 teacher: str | Path | None = None, log: Log | None = None) -> None:
        self.puzzle, self.plan, self.cfg = puzzle, plan or NetworkPlan(), cfg or ShapeConfig()
        self.checkpoint, self.rounds = Path(checkpoint), rounds or RoundConfig()
        self.tests = tests or shape_tests(self.plan.kind)
        self.log = log or print_log
        self.oracle = puzzle.load_oracle()
        pool = None
        if self.cfg.pool > 0:
            self.log(f"making {self.cfg.pool:,} home-shape states to start from")
            pool = puzzle.home_pool(self.oracle, self.cfg.pool, rounds=self.cfg.pool_rounds)
        self.env = puzzle.shape_env(self.oracle, pool)
        self.teacher = None
        if self.plan.kind == "qv" and (teacher is not None or puzzle.shape_checkpoint.exists()):
            self.teacher = load_shape_network(puzzle, self.oracle, teacher)
        self.network = planned_network(self.env, self.plan, self.checkpoint, shape_defaults(self.plan.kind, self.teacher), None,
                                       self.log)
        self.network.search = (QBeamSearch(QBeamConfig(width=1000, weight=SHAPE_BEAM.weight)) if self.plan.kind == "qv"
                               else BeamSearch(replace(SHAPE_BEAM)))

    def _deep(self, n: int, seed: int) -> torch.Tensor:
        """Walks of many proposed moves that did not end in the home shape."""
        gen = torch.Generator(device=self.oracle.device).manual_seed(seed)
        states = self.oracle.walk(n, self.cfg.proposals, generator=gen)
        return states[~self.oracle.is_home_shape(states)]

    def test_states(self) -> torch.Tensor:
        n = self.rounds.test_states
        return self._deep(n, 12345) if self.cfg.tests == "deep" else self._watched(0, n)

    def _watched(self, first: int, n: int) -> torch.Tensor:
        """The simulator's scrambles that are set aside for watching a run, from number ``first`` on."""
        return torch.as_tensor(self.puzzle.scrambles(self.oracle, True)[1][first:first + n], device=self.oracle.device).long()

    def train(self) -> dict:
        """Rounds of training and testing. Returns the run's record (``"paused": True`` in it when it was paused)."""
        net, env = self.network, self.env
        self.log(f"{self.puzzle.title}, shape: {env.encoding.n_classes} poses, {env.n_actions} moves, on {env.device}")
        self.log(f"network {self.plan.kind} {format_levers(net.net_cfg) or 'default'}; updater "
                 f"{format_levers(net.up_cfg) or 'default'}; trainer {format_levers(net.tr_cfg) or 'default'}")
        if isinstance(net, RungQV):
            net.teacher = None if self.teacher is None else self.teacher.frozen()
            net.starts = self._deep(256, 4242) if self.cfg.starts == "deep" else None
        about: dict[str, Any] = {"puzzle": self.puzzle.name, "kind": net.kind, "shape": vars(self.cfg)}
        loop = SearchRounds(net, self.test_states(), self.checkpoint, self.rounds, self.tests, about, self.log)
        if self.teacher is not None:
            loop.reference("teacher", self.teacher, SHAPE_BEAM.width, SHAPE_BEAM.weight)
        return loop.run()

    def install(self, force: bool = False) -> bool:
        """Give the run's best network to the solver if it solves more of the watched scrambles that this run was not tested on
        than the network the solver has, or as many in fewer moves. That one is set aside, not deleted."""
        best_file = self.checkpoint.with_name(self.checkpoint.stem + ".best.pt")
        path = self.puzzle.shape_checkpoint
        new = load_shape_network(self.puzzle, self.oracle, best_file if best_file.exists() else self.checkpoint)
        if not force:
            states = self._watched(self.rounds.test_states, 32)
            after = self._final(new, states, "the new network")
            before = None
            if path.exists():
                before = self._final(load_shape_network(self.puzzle, self.oracle), states, "the solver's network")
            if not beats(after, before):
                self.log("not better: the solver keeps its network")
                return False
        if path.exists():
            self.log(f"the old network is kept as {retire(path, 'replaced').name}")
        new.save(path)
        self.log(f"installed as {path}; run the solver's test again")
        return True

    def _final(self, network: Heuristic, states: torch.Tensor, name: str) -> dict:
        tests = shape_tests("qv" if isinstance(network, RungQV) else "v")
        out = solve_states(network, states, tests.width, tests.weight, time_per_state(network.env.n_actions), give_up=len(states))
        cost = "-" if out["mean_cost"] is None else f"{out['mean_cost']:.1f}"
        self.log(f"{name} on {out['n']} other scrambles: solved {out['solved']:.0%}, mean {cost} moves")
        return out
