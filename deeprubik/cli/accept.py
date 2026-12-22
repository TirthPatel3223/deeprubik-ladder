"""The acceptance test of every kind of solver."""
from __future__ import annotations

import argparse
from pathlib import Path

from deeprubik.cli.common import NEGATIVE, OK, Command, ladder_arguments, lever_option, levers, user_input
from deeprubik.ladder.acceptance import AcceptanceConfig, run_acceptance
from deeprubik.puzzles.registry import find_ladder
from deeprubik.solvers.evaluate import lengths_of, paired
from deeprubik.solvers.ladder_solver import LadderSolver
from deeprubik.tokens.distil.catalog import LESSONS
from deeprubik.tokens.saved import open_token_solver
from deeprubik.utils.paths import DATA, ROOT
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.puzzle import MASKS
from deeprubik.whole.search import PhasedBeamConfig, PhasedBeamSearch
from deeprubik.whole.solver import WholeSolver
from deeprubik.whole.sources import TileSource, open_source
from deeprubik.whole.teacher_check import N_STATES, TEST_SEED, accept_tiles
from deeprubik.whole.tiles import TableTeacher
from deeprubik.whole.value import WholeValue


class Accept(Command):
    """The acceptance test: 100 deep scrambles, a time limit each, a second chance for at most 10 of them.

        python -m deeprubik accept maltese
        python -m deeprubik accept data/auto/davids_gear_cube/auto_r7 --test 50n_120sec
        python -m deeprubik accept maltese --whole data/whole/maltese/distil_2000x4.best.pt --search 250bud
        python -m deeprubik accept maltese --tokens data/universal/multi/run.pt --compare runs/acceptance/maltese_learned_r7.json
        python -m deeprubik accept tiles_15

    PASS: every state solved in time. PASS_SLOW: at least 90, and the rest with more time and wider searches. FAIL: anything else.
    What the test can and cannot show is in deeprubik/ladder/acceptance.py; certify proves what it cannot. The report is written
    after every state, so an interrupted test goes on where it stopped. A sliding puzzle is tested as a teacher is, on 50 states.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        network = ap.add_mutually_exclusive_group()
        network.add_argument("--whole", default=None, metavar="FILE", help="test this whole-puzzle network, not the ladder")
        network.add_argument("--tokens", default=None, metavar="FILE", help="test this token network, not the ladder")
        lever_option(ap, "--search", "search.beam_phased", "how that network is searched")
        ap.add_argument("--mask", choices=MASKS, default="rung", help="--whole: the actions a state may take")
        lever_option(ap, "--test", "accept", "the protocol")
        ap.add_argument("--rerun", action="store_true", help="start over even if the report has a verdict")
        ap.add_argument("--compare", default=None, metavar="REPORT", help="also compare with this report, state by state")
        ap.add_argument("--out", default=None, help="the report (default: runs/acceptance/<puzzle>_<what>.json)")

    def run(self, args: argparse.Namespace) -> int:
        if args.ladder.startswith("tiles_"):
            return self._tiles(args)
        cfg = levers(AcceptanceConfig, args.test)
        with user_input():
            if args.whole or args.tokens:
                solver, puzzle, notation, label = self._network(args)
            else:
                opened = LadderSolver.open(find_ladder(args.ladder, args.puzzle, print), args.radius, args.cache, log=print)
                opened.require_ready()
                solver, puzzle, notation = opened.engine, opened.puzzle, opened.notation
                label = f"{opened.entry.name}_{opened.label}"
                if opened.ladder.legacy:
                    print(f"note: rungs {opened.ladder.legacy} come from files without fingerprints and are trusted as they are")
        out = Path(args.out) if args.out else ROOT / "runs" / "acceptance" / f"{label}.json"
        report = run_acceptance(solver, puzzle, cfg, out, notation, args.rerun)
        print(f"report: {out}")
        if args.compare:
            with user_input():
                (a, metric, _), (b, _, _) = lengths_of(out), lengths_of(args.compare)
            print(paired(a, b).describe("this", Path(args.compare).stem, metric))
        return OK if report["verdict"] in ("PASS", "PASS_SLOW") else NEGATIVE

    @staticmethod
    def _network(args: argparse.Namespace) -> tuple:
        turned = args.search.replace(".", "p")
        if args.tokens:
            search = levers(PhasedBeamConfig, args.search, None if args.ladder not in LESSONS else
                            PhasedBeamConfig(rung_keys=True, budget=LESSONS[args.ladder].budget))
            solver = open_token_solver(args.ladder, args.tokens, args.puzzle, search)
            source, path = solver.source, Path(args.tokens)
        else:
            source, path = open_source(args.ladder, args.puzzle, args.radius or 7, args.mask), Path(args.whole)
            network = WholeValue.from_checkpoint(PhasedEnv(source.wp), path)
            search = levers(PhasedBeamConfig, args.search)
            solver = WholeSolver(source, network, PhasedBeamSearch(search))
        label = "_".join([source.name, "tokens" if args.tokens else "whole", path.stem,
                          *([turned] if turned else []), *([args.mask] if args.mask != "rung" else [])])
        return solver, source.puzzle, source.notation, label

    @staticmethod
    def _tiles(args: argparse.Namespace) -> int:
        cfg = levers(AcceptanceConfig, args.test, AcceptanceConfig(n_states=N_STATES, seed=TEST_SEED, time_limit=60.0))
        with user_input():
            source = open_source(args.ladder)
            assert isinstance(source, TileSource)
            path = args.whole
            if path is None and source.n > 3:
                path = DATA / "universal" / "teachers" / source.name / "teacher.best.pt"
            teacher = TableTeacher(source.wp) if path is None else WholeValue.from_checkpoint(PhasedEnv(source.wp), path)
        report = accept_tiles(source, teacher, args.out, cfg.n_states, cfg.seed, cfg.beam, cfg.time_limit or 60.0)
        return OK if report["verdict"] == "PASS" else NEGATIVE
