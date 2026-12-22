"""The shape network of a bandaged puzzle."""
from __future__ import annotations

import argparse
from pathlib import Path

from deeprubik.cli.common import NEGATIVE, OK, Command, lever_option, levers, user_input
from deeprubik.cli.train_rung import network_arguments, plan_of
from deeprubik.heuristics import RungQV
from deeprubik.heuristics.plan import NetworkPlan
from deeprubik.heuristics.rounds import RoundConfig, SearchTestConfig
from deeprubik.puzzles.bandaged import BANDAGED, get_bandaged
from deeprubik.solvers.home_shape import load_shape_network
from deeprubik.solvers.shape_training import ShapeConfig, ShapeRun, shape_tests


class TrainShape(Command):
    """Train the network that brings a bandaged puzzle back to its home shape, beside the solver's own, which stays as it is until
    install shape. The home-shape puzzle is then solved by a ladder of its own (auto curvy_copter_plus_home).

        python -m deeprubik train shape curvy_copter_plus
        python -m deeprubik train shape curvy_copter_plus --up lhbl_0.0sw --tag lhbl --rounds 120min
        python -m deeprubik train shape curvy_copter_plus --kind qv --net 512H_2B
        python -m deeprubik train shape skewby_copter_plus --shape 20Kpool --install

    It trains in rounds, tested on scrambles of the puzzle's simulator. Stop it any time; the same command goes on. Runs are kept
    in data/partial/<puzzle>/runs/.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("puzzle", choices=sorted(BANDAGED), help="the bandaged puzzle")
        lever_option(ap, "--shape", "shape", "where walks start, and the test states")
        network_arguments(ap)

    def run(self, args: argparse.Namespace) -> int:
        rounds, tests = levers(RoundConfig, args.rounds), levers(SearchTestConfig, args.tests, shape_tests(args.kind))
        cfg, puzzle = levers(ShapeConfig, args.shape), get_bandaged(args.puzzle)
        out = Path(args.out) if args.out else puzzle.data_dir / "runs" / f"{args.tag or f'shape_{args.kind}'}.pt"
        with user_input():
            run = ShapeRun(puzzle, out, plan_of(args), rounds, tests, cfg, args.teacher)
        record = run.train()
        if args.install and not record["paused"]:
            run.install()
        return OK


class InstallShape(Command):
    """Give a network of train shape to its solver if it solves more of 32 other scrambles than the solver's own, or as many in
    fewer moves. The old network is set aside, not deleted.

        python -m deeprubik install shape curvy_copter_plus data/partial/curvy_copter_plus/runs/lhbl.pt
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("puzzle", choices=sorted(BANDAGED), help="the bandaged puzzle")
        ap.add_argument("run_file", metavar="run", help="the run's checkpoint; its best network is taken")
        ap.add_argument("--force", action="store_true", help="whatever the comparison says")

    def run(self, args: argparse.Namespace) -> int:
        puzzle = get_bandaged(args.puzzle)
        with user_input():
            network = load_shape_network(puzzle, puzzle.load_oracle(), args.run_file)
            run = ShapeRun(puzzle, args.run_file, NetworkPlan("qv" if isinstance(network, RungQV) else "v"))
        return OK if run.install(args.force) else NEGATIVE
