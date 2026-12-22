"""Training one token network by itself, on one puzzle or on several at once.

    run = TokenRun([open_source("tangram_extreme")], "data/universal/tokens/tangram_extreme/a.pt")
    run.train()                        # in rounds; stop it any time, the same call goes on

The network of several puzzles is distilled from their teachers instead with ``deeprubik.tokens.distil``. ``init`` starts from any
token network's weights: one that was distilled on other puzzles, to see how fast it adapts to these.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from deeprubik.base.checkpoint import load_checkpoint, retire
from deeprubik.base.levers import LeverError, format_levers, parse_levers
from deeprubik.base.trainer import Log, TrainerConfig, print_log
from deeprubik.heuristics.plan import NetworkPlan, run_files
from deeprubik.heuristics.rounds import Rounds
from deeprubik.tokens.heuristic import DEFAULT_TRAINER, TokenQ, net_config
from deeprubik.tokens.net import TokenNetConfig
from deeprubik.tokens.qlearning import TokenQConfig
from deeprubik.tokens.rounds import ManyRounds, ManyRoundsConfig, token_solver
from deeprubik.tokens.tasks import TaskConfig, learning_task, size_weights
from deeprubik.whole.rounds import PuzzleRounds
from deeprubik.whole.search import PhasedBeamConfig, PhasedBeamSearch
from deeprubik.whole.sources import PuzzleSource


class TokenRun:
    """One training run, kept in ``checkpoint`` and the files beside it (``deeprubik.heuristics.rounds``). ``task`` holds levers
    of ``TaskConfig`` for every puzzle; ``temperature`` says how much more of the training a puzzle with more actions gets."""

    def __init__(self, sources: Sequence[PuzzleSource], checkpoint: str | Path, plan: NetworkPlan | None = None, task: str = "",
                 rounds: ManyRoundsConfig | None = None, search: PhasedBeamConfig | None = None, temperature: float = 0.3,
                 device: str | None = None, log: Log | None = None) -> None:
        self.checkpoint, self.plan, self.log = Path(checkpoint), plan or NetworkPlan(), log or print_log
        self.rounds = rounds or ManyRoundsConfig()
        self.search = PhasedBeamSearch(search or PhasedBeamConfig(width=4096 if len(sources) == 1 else 1024))
        if self.plan.fresh:
            for path in run_files(self.checkpoint):
                if path.exists():
                    self.log(f"{path.name} is set aside as {retire(path, 'earlier-run').name}")
        going_on = self.checkpoint.exists()
        start = self.checkpoint if going_on else self.plan.init
        saved = None if start is None else net_config(load_checkpoint(start))
        net = parse_levers(TokenNetConfig, self.plan.net, saved)
        if saved is not None and net != saved:
            raise LeverError(f"{start} is a network of another shape: only a new one can have {self.plan.net}")
        self.tasks = [learning_task(s, device, self._task_config(s, task), net.pieces, self.log) for s in sources]
        if len(self.tasks) > 1:
            size_weights(self.tasks, temperature)
        self.network = TokenQ(self.tasks, net, parse_levers(TokenQConfig, self.plan.up),
                              parse_levers(TrainerConfig, self.plan.tr, replace(DEFAULT_TRAINER)))
        if going_on:
            self.network.load(self.checkpoint, strict=True)
            self.log(f"going on with {self.checkpoint} (update {self.network.update})")
        elif self.plan.init is not None:
            self.network.start_from(self.plan.init)
            self.log(f"starting from {self.plan.init}")

    @staticmethod
    def _task_config(source: PuzzleSource, levers: str) -> TaskConfig | None:
        """None leaves the potential to ``learning_task``."""
        if not levers:
            return None
        costs = source.mean_costs()
        default = TaskConfig(baseline="gated" if costs else "none")
        return parse_levers(TaskConfig, levers, default)

    def train(self) -> dict:
        """Rounds of training and testing. Returns the run's record."""
        net = self.network
        for task in self.tasks:
            self.log(task.describe() + ("" if len(self.tasks) == 1 else f"; weight {task.weight:.2f}"))
        self.log(f"one network of {sum(p.numel() for p in net.net.parameters()) / 1e6:.2f} M parameters: "
                 f"{format_levers(net.net_cfg) or 'default'}; updater {format_levers(net.up_cfg) or 'default'}; trainer "
                 f"{format_levers(net.tr_cfg) or 'default'}; search {format_levers(self.search.cfg) or 'default'}")
        about: dict[str, Any] = {"kind": net.kind, "net": asdict(net.net_cfg), "q": asdict(net.up_cfg),
                                 "trainer": asdict(net.tr_cfg), "init": None if self.plan.init is None else str(self.plan.init)}
        loop: Rounds
        if len(self.tasks) == 1:
            task = self.tasks[0]
            loop = PuzzleRounds(task.source, net, token_solver(net, task, self.search), self.checkpoint, self.rounds, about,
                                log=self.log)
        else:
            loop = ManyRounds(self.tasks, net, self.search, self.checkpoint, self.rounds, about, self.log)
        return loop.run()
