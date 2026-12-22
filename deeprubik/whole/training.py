"""Training one value network for a whole puzzle, by itself or from its ladder's answers.

    run = WholeRun(open_source("maltese"), "data/whole/maltese/a.pt", NetworkPlan(up="gated"))
    run.train()                        # in rounds; stop it any time, the same call goes on

With ``labels`` ``teacher`` the ladder's own tables and rung networks say what every state costs, and the network learns to do in
one search what the ladder does rung by rung; the record then also has how far its choices are from the teacher's on held-out
states (``deeprubik.whole.diagnose``). Without it the network learns by value iteration, on a potential made of the rungs' mean
costs where they are known.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from deeprubik.base.levers import format_levers, lever_values
from deeprubik.base.trainer import Log, print_log
from deeprubik.heuristics.plan import Defaults, NetworkPlan, planned_network
from deeprubik.heuristics.rounds import RoundConfig
from deeprubik.nnets.resnet_fc import ResnetConfig
from deeprubik.whole.diagnose import HeldOut
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.ladder_teacher import LadderTeacher
from deeprubik.whole.rounds import PuzzleRounds
from deeprubik.whole.search import PhasedBeamConfig, PhasedBeamSearch
from deeprubik.whole.solver import WholeSolver
from deeprubik.whole.sources import PuzzleSource, TileSource
from deeprubik.whole.value import WholeConfig, WholeValue
from deeprubik.whole.walks import PhaseSampler

LADDER, TEACHER = "ladder_reference", "teacher_test"       # the record's names of the two solvers it is compared with


def whole_defaults(source: PuzzleSource, taught: bool = False) -> Defaults:
    """The settings the Tangram Cube Extreme (by itself) and the Maltese Gear Cube (from its ladder) were trained with."""
    if taught:
        return Defaults(ResnetConfig(res_dim=2000), WholeConfig(labels="teacher", baseline="smooth"),
                        replace(WholeValue.default_trainer, lr_decay=0.99998))
    costs = source.mean_costs() if not isinstance(source, TileSource) else ()
    up = WholeConfig(baseline="gated", rung_costs=costs) if costs else WholeConfig()
    return Defaults(ResnetConfig(), up, replace(WholeValue.default_trainer))


def test_search(taught: bool) -> PhasedBeamConfig:
    """The search the tests use. A ladder's phases have very different numbers of actions, which ``budget`` evens out."""
    return PhasedBeamConfig(budget=250.0 if taught else None)


class WholeRun:
    """One training run, kept in ``checkpoint`` and the files beside it (``deeprubik.heuristics.rounds``)."""

    def __init__(self, source: PuzzleSource, checkpoint: str | Path, plan: NetworkPlan | None = None,
                 rounds: RoundConfig | None = None, search: PhasedBeamConfig | None = None, held_out: int = 512,
                 device: str | None = None, log: Log | None = None) -> None:
        self.source, self.checkpoint, self.plan = source, Path(checkpoint), plan or NetworkPlan()
        self.rounds, self.log = rounds or RoundConfig(), log or print_log
        self.env = PhasedEnv(source.wp, device)
        taught = lever_values(WholeConfig, self.plan.up).get("labels") == "teacher"
        fresh = self.plan.init is None and (self.plan.fresh or not self.checkpoint.exists())
        defaults, teacher = whole_defaults(source, taught), None
        if taught and fresh:
            teacher = self._teacher(defaults.up)
            defaults.up.rung_costs = tuple(round(m, 3) for m in teacher.mixed)
        self.network = planned_network(self.env, self.plan, self.checkpoint, defaults, source.wp.fingerprint(), self.log,
                                       WholeValue)
        taught = self.network.up_cfg.labels == "teacher"
        if taught and teacher is None:                                    # gone on with: the potential it was trained on stays
            teacher = self._teacher(self.network.up_cfg)
            teacher.set_mixed(self.network.up_cfg.rung_costs)
        self.network.teacher = self.teacher = teacher
        self.search = search or test_search(taught)
        self.network.search = PhasedBeamSearch(self.search)
        self.diagnose: Callable[[], dict] | None = None
        if teacher is not None:
            held = HeldOut(teacher, self.network.sampler, held_out)
            self.diagnose = lambda: held.measure(self.network)

    def _teacher(self, walks: WholeConfig) -> LadderTeacher:
        return LadderTeacher(self.source.ladder, self.env, PhaseSampler(self.env, walks, self.log).prepare(), log=self.log)

    def train(self, against_ladder: bool = True, against_teacher: bool = False) -> dict:
        """Rounds of training and testing. The test states are first solved by the ladder, and, if asked, by the network's search
        with the teacher's own values, which is the best the network could become. Returns the run's record."""
        net, wp = self.network, self.source.wp
        size = sum(p.numel() for p in net.net.parameters()) / 1e6
        self.log(f"{self.source.name}: a whole state of {wp.quotient.n_slots} slots, {len(wp.actions)} actions, phases "
                 + ", ".join(f"{p.name} {len(p.actions)}" for p in wp.phases) + f"; walks {net.up_cfg.depths}")
        self.log(f"network {format_levers(net.net_cfg) or 'default'} ({size:.2f} M parameters); updater "
                 f"{format_levers(net.up_cfg) or 'default'}, rung costs {net.up_cfg.rung_costs or '-'}; trainer "
                 f"{format_levers(net.tr_cfg) or 'default'}; search {format_levers(self.search) or 'default'}")
        about: dict[str, Any] = {"kind": net.kind, "init": None if self.plan.init is None else str(self.plan.init),
                                 "config": {**vars(net.net_cfg), **vars(net.up_cfg), **vars(net.tr_cfg)}}
        if self.teacher is not None:
            about["teacher"] = {"kinds": self.teacher.kinds, "mixed": list(self.teacher.mixed)}
        loop = PuzzleRounds(self.source, net, WholeSolver(self.source, net), self.checkpoint, self.rounds, about, self.diagnose,
                            self.log)
        ladder = self.source.ladder
        if against_ladder and ladder.ready():
            loop.reference(LADDER, ladder)
        if against_teacher and self.teacher is not None:
            guide = _Guide(self.teacher, self.env, source_fingerprint=ladder.fingerprint())
            loop.reference(TEACHER, WholeSolver(self.source, guide, net.search, net.max_steps))
        return loop.run()


class _Guide:
    """A teacher's values as something to search with."""

    def __init__(self, teacher: LadderTeacher, env: PhasedEnv, source_fingerprint: str) -> None:
        self.env, self.fingerprint, self.value = env, source_fingerprint, teacher.value
