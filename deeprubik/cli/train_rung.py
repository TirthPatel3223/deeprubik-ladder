"""Networks of single rungs: training, installing, copying, comparing and timing them."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from deeprubik.base.checkpoint import load_checkpoint
from deeprubik.base.levers import format_levers
from deeprubik.base.trainer import TrainerConfig
from deeprubik.cli.common import (
    NEGATIVE,
    OK,
    Command,
    UsageError,
    ladder_arguments,
    lever_option,
    levers,
    named_files,
    user_input,
)
from deeprubik.heuristics import RungQV, load_heuristic
from deeprubik.heuristics.plan import KINDS, NetworkPlan
from deeprubik.heuristics.rounds import RoundConfig, SearchTestConfig
from deeprubik.ladder.rung_compare import CompareConfig, compare_networks, describe
from deeprubik.ladder.rung_training import RungRun, RungStatesConfig, copy_network
from deeprubik.nnets.resnet_fc import ResnetConfig
from deeprubik.puzzles.registry import find_ladder
from deeprubik.solvers.ladder_solver import LadderSolver
from deeprubik.utils.paths import DATA


def open_ladder(args: argparse.Namespace) -> LadderSolver:
    with user_input():
        return LadderSolver.open(find_ladder(args.ladder, args.puzzle, print), args.radius, args.cache, log=print)


def network_arguments(ap: argparse.ArgumentParser) -> None:
    """The levers of a rung's or a shape's network, and where its weights come from."""
    ap.add_argument("--kind", choices=sorted(KINDS), default="v", help="v: a value network; qv: Q and V in one network, which "
                                                                       "searches faster and is distilled from a value network")
    lever_option(ap, "--net", "nnet.resnet_fc", "the network's size")
    lever_option(ap, "--up", "updater.davi, or updater.qv for --kind qv", "the training states and targets")
    lever_option(ap, "--tr", "trainer", "the optimiser")
    lever_option(ap, "--rounds", "rounds", "how long, and how it is tested")
    lever_option(ap, "--tests", "tests", "the search of the tests")
    ap.add_argument("--teacher", default=None, metavar="FILE", help="qv: the value network that labels its states (default: the "
                                                                    "solver's own)")
    ap.add_argument("--init", default=None, metavar="FILE", help="start from this network's weights")
    ap.add_argument("--fresh", action="store_true", help="start over: a run that is there is set aside")
    ap.add_argument("--tag", default=None, help="name of the run (default: what it trains, and the kind)")
    ap.add_argument("--out", default=None, metavar="FILE", help="the run's checkpoint, if not in the usual place")
    ap.add_argument("--install", action="store_true", help="install the network afterwards if it is better")


def plan_of(args: argparse.Namespace) -> NetworkPlan:
    return NetworkPlan(args.kind, args.net, args.up, args.tr, args.init, args.fresh)


class TrainRung(Command):
    """Train a network for one rung of a built ladder, beside the ladder's own, which stays as it is until install rung.

        python -m deeprubik train rung maltese ring
        python -m deeprubik train rung maltese ring --up lhbl --tag ring_lhbl --rounds 60min
        python -m deeprubik train rung maltese ring --kind qv --net 512H_2B --install
        python -m deeprubik train rung maltese gear_col --goal landing.0.5nss --rounds 120min

    It trains in rounds and is tested after each on states as the solver meets them. Stop it any time (Ctrl+C, or a file
    <run>.pause); the same command goes on. The command auto trains every rung of a ladder by itself; this one is for trying a
    lever on one of them. Runs are kept in data/rungs/<puzzle>/<ladder>/.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        ap.add_argument("rung", help="its name or its number")
        ap.add_argument("--goal", default="plain", help="plain: this rung solved; landing.LEVERS: counting also what the next "
                                                        "rung then costs (see: info levers goal.landing)")
        lever_option(ap, "--states", "rung.states", "the test states")
        network_arguments(ap)

    def run(self, args: argparse.Namespace) -> int:
        rounds, tests = levers(RoundConfig, args.rounds, RoundConfig(test_states=32)), levers(SearchTestConfig, args.tests)
        states = levers(RungStatesConfig, args.states)
        solver = open_ladder(args)
        with user_input():
            index = solver.rung(args.rung)
            name = args.tag or f"{solver.rung_names[index]}_{args.kind}" + ("" if args.goal == "plain" else "_landing")
            out = Path(args.out) if args.out else DATA / "rungs" / solver.entry.name / solver.label / f"{name}.pt"
            run = RungRun(solver.ladder, index, out, plan_of(args), rounds, tests, states, args.goal, args.teacher)
        record = run.train()
        if args.install and not record["paused"]:
            run.install()
        return OK


class InstallRung(Command):
    """Give a network of train rung to its ladder if it solves more of 64 other states than the ladder's own, or as many in fewer
    moves. The old network is set aside, not deleted.

        python -m deeprubik install rung maltese ring data/rungs/maltese/learned_r7/ring_lhbl.pt
        python -m deeprubik install rung maltese ring data/rungs/maltese/learned_r7/ring_qv.pt --force

    A network of another kind or goal than the ladder's is not compared on the rung alone: compare whole solutions first
    (evaluate --use), then install it with --force. The ladder has to be accepted again afterwards.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        ap.add_argument("rung", help="its name or its number")
        ap.add_argument("run_file", metavar="run", help="the run's checkpoint; its best network is taken")
        ap.add_argument("--force", action="store_true", help="whatever the comparison says")

    def run(self, args: argparse.Namespace) -> int:
        solver = open_ladder(args)
        with user_input():
            index = solver.rung(args.rung)
            data = load_checkpoint(args.run_file)
            goal = data.get("goal") or "plain"
            network = load_heuristic(solver.ladder.rung_env(index, goal), data)
            kind = "qv" if isinstance(network, RungQV) else "v"
            run = RungRun(solver.ladder, index, args.run_file, NetworkPlan(kind), goal=goal)
        return OK if run.install(args.force) else NEGATIVE


class CopyNetwork(Command):
    """Use a rung's trained network in another ladder that has the very same rung (the same pieces, actions and costs), so that it
    is not trained again.

        python -m deeprubik copy network data/auto/megaminx-faces/a 2 data/auto/megaminx-faces/b 3
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("source", help="the ladder that has the network")
        ap.add_argument("rung", help="its rung, by name or number")
        ap.add_argument("target", help="the ladder that gets it")
        ap.add_argument("to", nargs="?", default=None, help="the rung there (default: the same name or number)")

    def run(self, args: argparse.Namespace) -> None:
        with user_input():
            source, target = LadderSolver.open(args.source), LadderSolver.open(args.target)
            copy_network(source.ladder, source.rung(args.rung), target.ladder, target.rung(args.to or args.rung))


class CompareNetworks(Command):
    """Compare networks of one rung on the same states: after short scrambles, after deep ones, and probes, states with few
    pieces wrong that are far from solved, where a network may value a state far too low.

        python -m deeprubik compare networks maltese ring --use a=data/rungs/maltese/learned_r7/a.pt --use b=data/rungs/b.pt
        python -m deeprubik compare networks maltese ring --own --use b=data/rungs/maltese/learned_r7/b.pt --states 8n

    The states are made once and kept with the report in data/experiments/rungs/<puzzle>_<ladder>_<rung>/.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        ap.add_argument("rung", help="its name or its number")
        ap.add_argument("--own", action="store_true", help="the ladder's own network too, first")
        ap.add_argument("--use", action="append", metavar="NAME=FILE", help="a network; the first one shows where to probe")
        lever_option(ap, "--states", "rung.compare", "the states and the searches")
        ap.add_argument("--out", default=None, help="folder of the report")

    def run(self, args: argparse.Namespace) -> None:
        cfg, solver = levers(CompareConfig, args.states), open_ladder(args)
        with user_input():
            index = solver.rung(args.rung)
            networks = {}
            if args.own:
                own = solver.ladder.rungs[index].heuristic
                if own is None:
                    raise ValueError("the ladder has no network for this rung")
                networks["own"] = own
            for name, path in named_files(args.use, "NAME").items():
                networks[name] = load_heuristic(solver.ladder.rung_env(index), path)
        if not networks:
            raise UsageError("give networks to compare: --own, --use NAME=FILE")
        folder = Path(args.out) if args.out else (DATA / "experiments" / "rungs"
                                                  / f"{solver.entry.name}_{solver.label}_{solver.rung_names[index]}")
        print(describe(compare_networks(solver.ladder, index, networks, folder, cfg)))
        print(f"report: {folder / 'compare.json'}")


class Time(Command):
    """How fast a rung's network trains on this machine: seconds of walks, of targets and of fitting per update. For choosing a
    size, or comparing two graphics cards.

        python -m deeprubik time maltese ring
        python -m deeprubik time maltese ring --net 2000H --up lhbl --seconds 30
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        ap.add_argument("rung", help="its name or its number")
        ap.add_argument("--kind", choices=sorted(KINDS), default="v", help="v: a value network; qv: Q and V in one")
        lever_option(ap, "--net", "nnet.resnet_fc", "the network's size")
        lever_option(ap, "--up", "updater.davi, or updater.qv for --kind qv", "the training states and targets")
        lever_option(ap, "--tr", "trainer", "the optimiser")
        ap.add_argument("--seconds", type=float, default=60.0, help="how long to measure")

    def run(self, args: argparse.Namespace) -> None:
        solver = open_ladder(args)
        with user_input():
            index = solver.rung(args.rung)
            env, kind = solver.ladder.rung_env(index), KINDS[args.kind]
            net, tr = levers(ResnetConfig, args.net, kind.default_net), levers(TrainerConfig, args.tr, kind.default_trainer)
            network = kind(env, net, levers(kind.updater_config, args.up), tr)
            if isinstance(network, RungQV):
                teacher = solver.ladder.rungs[index].heuristic
                network.teacher = None if teacher is None else teacher.frozen()

        def wait() -> None:
            if env.device.type == "cuda":
                torch.cuda.synchronize()

        network.train(updates=2, log=lambda _m: None)                          # kernels and memory are set up
        wait()
        began, first = time.time(), len(network.history)
        network.train(minutes=args.seconds / 60, log=lambda _m: None)
        wait()
        seconds, rows = time.time() - began, network.history[first:]
        where = torch.cuda.get_device_name() if env.device.type == "cuda" else "the processor"
        print(f"rung {solver.rung_names[index]} on {where}: {env.n_actions} actions, network "
              f"{format_levers(network.net_cfg) or 'default'}")
        print(f"{len(rows) / seconds * 60:.1f} updates per minute ({seconds / max(1, len(rows)):.2f} s each, of which "
              f"{sum(r.get('data_seconds', 0.0) for r in rows) / max(1, len(rows)):.2f} s make the states and targets)")
