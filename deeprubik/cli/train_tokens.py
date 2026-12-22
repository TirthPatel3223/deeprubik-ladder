"""Token networks: one network that reads any puzzle."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from deeprubik.cli.common import OK, Command, UsageError, lever_option, levers, user_input
from deeprubik.heuristics.plan import NetworkPlan
from deeprubik.tokens.distil.catalog import LESSONS, lesson_names
from deeprubik.tokens.distil.config import (
    STUDENT,
    CheckConfig,
    DistilConfig,
    FitConfig,
    StatesConfig,
    SteerConfig,
    StopConfig,
)
from deeprubik.tokens.distil.run import DistilRun
from deeprubik.tokens.net import TokenNetConfig
from deeprubik.tokens.rounds import ManyRoundsConfig
from deeprubik.tokens.training import TokenRun
from deeprubik.utils.log import tee
from deeprubik.utils.paths import DATA
from deeprubik.whole.search import PhasedBeamConfig
from deeprubik.whole.sources import open_source
from deeprubik.whole.teacher_check import verify


class TrainTokens(Command):
    """Train a token network by itself, on one puzzle or on several at once.

        python -m deeprubik train tokens tangram_extreme
        python -m deeprubik train tokens tangram_extreme maltese pg_3x3x3 --tag three --rounds 60min_8n
        python -m deeprubik train tokens pg_skewb --init data/universal/multi/run.pt --rounds until --tag adapt

    --init starts from any token network's weights, for example one that was distilled on other puzzles, and the round lever until
    stops at the first perfect test: how fast a network adapts to a new puzzle. It trains in rounds; stop it any time, and the
    same command goes on. Runs are kept in data/universal/tokens/. Test the result with accept --tokens.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("ladders", nargs="+", metavar="ladder", help="puzzles or ladders, as for the other commands")
        lever_option(ap, "--net", "nnet.tokens", "the network's size and inputs")
        lever_option(ap, "--up", "updater.token_q", "the training targets")
        lever_option(ap, "--tr", "trainer", "the optimiser")
        lever_option(ap, "--task", "task", "the walks and the potential of every puzzle")
        lever_option(ap, "--rounds", "rounds.many", "how long, and how it is tested")
        lever_option(ap, "--search", "search.beam_phased", "the search of the tests")
        ap.add_argument("--temperature", type=float, default=0.3, help="several puzzles: how much more training one with more "
                                                                       "actions gets; 0 is the same for all")
        ap.add_argument("--init", default=None, metavar="FILE", help="start from this network's weights")
        ap.add_argument("--fresh", action="store_true", help="start over: a run that is there is set aside")
        ap.add_argument("--tag", default="own", help="name of the run")
        ap.add_argument("--out", default=None, metavar="FILE", help="the run's checkpoint, if not in the usual place")

    def run(self, args: argparse.Namespace) -> None:
        rounds = levers(ManyRoundsConfig, args.rounds)
        search = levers(PhasedBeamConfig, args.search, PhasedBeamConfig(width=4096 if len(args.ladders) == 1 else 1024))
        with user_input():
            sources = [open_source(text) for text in args.ladders]
            folder = DATA / "universal" / "tokens" / (sources[0].name if len(sources) == 1 else "several")
            run = TokenRun(sources, args.out or folder / f"{args.tag}.pt",
                           NetworkPlan("qv", args.net, args.up, args.tr, args.init, args.fresh), args.task, rounds, search,
                           args.temperature)
        run.train()


class TrainDistil(Command):
    """Train one token network to choose moves as the teachers of many puzzles do (docs/universal_network.md).

        python -m deeprubik train distil pilot --tag pilot_a --fit 240min
        python -m deeprubik train distil maltese,davids_gear --tag gears --net 384D_6L --stop plateau
        python -m deeprubik train distil pilot --tag pilot_q --fit 0.3qw --states frontier_byQ_8R --check byQ_8R
        python -m deeprubik train distil pilot --tag pilot_a --eval-only

    The puzzles are those of the catalogue (info lists none of them; an unknown name here does) or a set of them: smoke, pilot,
    full, holdout. The run keeps <tag>.* in data/universal/multi. A file <tag>.pause saves and stops it, <tag>.stop ends the
    training and tests; the same command goes on.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("puzzles", help="puzzles and sets of the catalogue, joined by commas")
        ap.add_argument("--tag", default="run", help="name of the run")
        ap.add_argument("--out", default=None, help="folder of the run")
        lever_option(ap, "--net", "nnet.tokens", "the student's size")
        lever_option(ap, "--fit", "distil.fit", "how it is fitted to its teachers")
        lever_option(ap, "--states", "distil.states", "which states it learns from")
        lever_option(ap, "--steer", "distil.steer", "which puzzles and rungs get the training")
        lever_option(ap, "--stop", "distil.stop", "when the run ends")
        lever_option(ap, "--check", "distil.check", "how it is measured")
        ap.add_argument("--slow", default="maltese", help="puzzles whose searches are slow, tested on fewer states in between")
        ap.add_argument("--own-puzzles", default="", help="states from the student's searches: only of these puzzles")
        ap.add_argument("--own-seconds", default="", metavar="PUZZLE=S,...", help="... and that long per round")
        ap.add_argument("--init", default=None, metavar="FILE", help="start from this network's weights")
        ap.add_argument("--init-buffer", default=None, metavar="FILE", help="start from the replay buffers of this run")
        ap.add_argument("--reference", default=None, metavar="FILE", help="a run's .progress.json that says what is achievable, "
                                                                          "for the lever byRegret")
        ap.add_argument("--fresh", action="store_true", help="start over")
        ap.add_argument("--pause-at", type=float, default=None, metavar="MIN", help="save and stop after this much training")
        ap.add_argument("--eval-only", action="store_true", help="no training: the final tests of the saved network")
        ap.add_argument("--require-teachers", action="store_true", help="refuse to start unless every teacher passed its test")

    def run(self, args: argparse.Namespace) -> int:
        with user_input():
            names = lesson_names(args.puzzles)
            seconds = {k: float(v) for k, _, v in (item.partition("=") for item in _listed(args.own_seconds))}
            cfg = DistilConfig(levers(FitConfig, args.fit), levers(StatesConfig, args.states), levers(SteerConfig, args.steer),
                               levers(StopConfig, args.stop), levers(CheckConfig, args.check), tuple(_listed(args.slow)),
                               tuple(_listed(args.own_puzzles)), seconds)
        net = levers(TokenNetConfig, args.net, STUDENT)
        folder = Path(args.out) if args.out else DATA / "universal" / "multi"
        log = tee(folder / f"{args.tag}.log")
        with user_input():
            tasks = [LESSONS[name].task(log=log) for name in names]
        if args.require_teachers:
            passed, lines = verify(names, {task.name: task.teacher_fingerprint for task in tasks})
            log("teachers' tests:\n" + "\n".join(lines))
            if not passed:
                raise UsageError("a teacher has not passed its test (command accept)")
        for task in tasks:
            log(task.describe())
        with user_input():
            run = DistilRun(tasks, cfg, folder, args.tag, net, args.init, args.init_buffer, args.reference, args.fresh, log)
        run.run(args.pause_at, args.eval_only)
        return OK


def _listed(text: str) -> Sequence[str]:
    return [part.strip() for part in text.split(",") if part.strip()]
