"""One network for a whole puzzle."""
from __future__ import annotations

import argparse
from pathlib import Path

from deeprubik.cli.common import Command, ladder_arguments, lever_option, levers, user_input
from deeprubik.heuristics.plan import NetworkPlan
from deeprubik.heuristics.rounds import RoundConfig
from deeprubik.utils.paths import DATA
from deeprubik.whole.puzzle import MASKS
from deeprubik.whole.search import PhasedBeamConfig
from deeprubik.whole.sources import open_source
from deeprubik.whole.training import WholeRun, test_search


class TrainWhole(Command):
    """Train one value network that solves a puzzle in one search, over the actions of a ladder's rungs.

        python -m deeprubik train whole tangram_extreme
        python -m deeprubik train whole maltese --up teacher --tag distil --rounds 240min_30round
        python -m deeprubik train whole maltese --up gated_double --tag gated_double
        python -m deeprubik train whole tiles_15 --net 512H_3B --out data/universal/teachers/tiles_15/teacher.pt

    With the lever teacher of --up the ladder's own tables and networks label the states, and the record also says how far the
    network's choices are from theirs on held-out states. Otherwise it learns by value iteration. It trains in rounds; stop it
    any time, and the same command goes on. Runs are kept in data/whole/<puzzle>/. Test the result with accept --whole.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap, build=False)
        ap.add_argument("--radius", type=int, default=7, help="radius a registered ladder was built with")
        ap.add_argument("--mask", choices=MASKS, default="rung", help="the actions a state may take: its rung's; also "
                                                                      "every later rung's; or all")
        ap.add_argument("--penalty", type=float, default=0.0, help="cost added to an action outside the rung's (looser masks)")
        lever_option(ap, "--net", "nnet.resnet_fc", "the network's size")
        lever_option(ap, "--up", "updater.whole", "the training states, the potential and the targets")
        lever_option(ap, "--tr", "trainer", "the optimiser")
        lever_option(ap, "--rounds", "rounds", "how long, and how it is tested")
        lever_option(ap, "--search", "search.beam_phased", "the search of the tests")
        ap.add_argument("--held-out", type=int, default=512, help="with a teacher: held-out states per phase")
        ap.add_argument("--teacher-test", action="store_true", help="also search the test states with the teacher's own values")
        ap.add_argument("--no-ladder-test", action="store_true", help="do not solve the test states with the ladder first")
        ap.add_argument("--init", default=None, metavar="FILE", help="start from this network's weights")
        ap.add_argument("--fresh", action="store_true", help="start over: a run that is there is set aside")
        ap.add_argument("--tag", default="whole", help="name of the run")
        ap.add_argument("--out", default=None, metavar="FILE", help="the run's checkpoint, if not in the usual place")

    def run(self, args: argparse.Namespace) -> None:
        taught = "teacher" in args.up.lower().split("_")
        search, rounds = levers(PhasedBeamConfig, args.search, test_search(taught)), levers(RoundConfig, args.rounds)
        with user_input():
            source = open_source(args.ladder, args.puzzle, args.radius, args.mask, args.penalty)
            out = Path(args.out) if args.out else DATA / "whole" / source.name / f"{args.tag}.pt"
            run = WholeRun(source, out, NetworkPlan("v", args.net, args.up, args.tr, args.init, args.fresh), rounds, search,
                           args.held_out)
        run.train(not args.no_ladder_test, args.teacher_test)
