"""Checks of what the training stands on: exported models, move rules, subgroup steps and teachers."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch

from deeprubik.algebra.groupoid import group_order, prepare
from deeprubik.algebra.perm_model import build_point_model
from deeprubik.cli.common import NEGATIVE, OK, Command, lever_option, levers, user_input
from deeprubik.cli.design import SOURCE_HELP
from deeprubik.io.engine import load_engine
from deeprubik.ladder.auto import AutoConfig
from deeprubik.ladder.autotrain import rung_calibrations
from deeprubik.ladder.subgroup_steps import measure_steps
from deeprubik.puzzles.bandaged import BANDAGED
from deeprubik.puzzles.curvy import oracle as curvy
from deeprubik.puzzles.curvy.scrambles import load_scrambles
from deeprubik.puzzles.registry import open_puzzle
from deeprubik.puzzles.skewby import oracle as skewby
from deeprubik.tokens.distil.catalog import LESSONS, lesson_names
from deeprubik.utils.paths import DATA
from deeprubik.whole.teacher_check import MAX_DEPTH, MIN_DEPTH, N_STATES, verify


class CheckEngine(Command):
    """Verify puzzles exported from their apps' engines: every array against its checksum, every move against its inverse, every
    legal move of every shape against the engine's own answers.

        python -m deeprubik check engine ../Cube_Modeling/tools/export/out/engine/megaminx-faces
        python -m deeprubik check engine ../Cube_Modeling/tools/export/out/engine/curvy-copter --count
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("folders", nargs="+", help="export folders, each with a header.json")
        ap.add_argument("--count", action="store_true", help="also count the states of the home shape")
        ap.add_argument("--allow-incomplete", action="store_true", help="accept an export whose shapes are not all explored")

    def run(self, args: argparse.Namespace) -> int:
        code = OK
        for folder in args.folders:
            began, name = time.time(), Path(folder).name
            try:
                loaded = load_engine(folder, allow_incomplete=args.allow_incomplete)
                line = f"ok   {name}: {type(loaded.puzzle).__name__}, {loaded.report}"
                if args.count:
                    _full, home, front = prepare(loaded.puzzle)
                    model = build_point_model(home)
                    order = front.report["group_order"] if front is not None else group_order(list(model.gens), model.n)
                    line += f", {order:,} states of the home shape (10^{math.log10(order):.2f})"
            except Exception as err:                       # whatever is wrong with one, the others are still checked
                code, line = NEGATIVE, f"BAD  {name}: {type(err).__name__}: {err}"
            print(f"{line} ({time.time() - began:.1f} s)", flush=True)
        return code


class CheckOracle(Command):
    """Verify the rules that say which moves of a bandaged puzzle are possible, against the answers its simulator exported, and
    measure their speed.

        python -m deeprubik check oracle curvy_copter_plus
        python -m deeprubik check oracle skewby_copter_plus
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("puzzle", choices=sorted(BANDAGED), help="the bandaged puzzle")

    def run(self, args: argparse.Namespace) -> int:
        with user_input():
            oracle = curvy.load_oracle(args.puzzle) if args.puzzle.startswith("curvy") else skewby.load_oracle()
        module = curvy if args.puzzle.startswith("curvy") else skewby
        found = module.check_against_export(oracle)
        print(f"on {oracle.device}: {found}")
        wrong = sum(int(count) for name, count in found.items() if name.endswith("mismatches"))
        if module is skewby:
            replayed = skewby.replay_scrambles(oracle)
            wrong += replayed["wrong_final_state"]
            print(f"scrambles: {replayed}")
        else:
            print(f"scrambles: {len(load_scrambles(oracle)['states'])} replayed as the simulator made them")
        home = bool(oracle.is_home_shape(oracle.home())[0])
        print(f"the solved state is in its home shape: {home}")
        states = oracle.walk(4096, 30)

        def seconds(times: int) -> float:
            if oracle.device.type == "cuda":
                torch.cuda.synchronize()
            began = time.perf_counter()
            for _ in range(times):
                oracle.resolve(states)
            if oracle.device.type == "cuda":
                torch.cuda.synchronize()
            return time.perf_counter() - began

        seconds(1)
        print(f"speed: {5 * 4096 / seconds(5):,.0f} states per second, every move of each")
        print("PASS" if wrong == 0 and home else "FAIL")
        return OK if wrong == 0 and home else NEGATIVE


class CheckSteps(Command):
    """Measure every step a subgroup ladder could take, on all processor cores, into the run folder that auto then designs the
    ladder in. On a big cube one check takes half a minute, and the search for a chain would make them one after another.

        python -m deeprubik check steps pg_5x5x5 --out data/auto/pg_5x5x5/subgroup_r7
        python -m deeprubik auto pg_5x5x5 --ladder subgroup --design known_build --out data/auto/pg_5x5x5/subgroup_r7
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("source", help=SOURCE_HELP)
        ap.add_argument("--out", default=None, help="run folder (default: the one auto uses)")
        ap.add_argument("--workers", type=int, default=None, help="processes (default: all cores but two)")
        lever_option(ap, "--design", "auto", "the designer's rules: basis and largest learned rung")

    def run(self, args: argparse.Namespace) -> None:
        cfg = levers(AutoConfig, args.design)
        with user_input():
            entry = open_puzzle(args.source, log=print)
        folder = Path(args.out) if args.out else DATA / "auto" / entry.name / f"subgroup_r{cfg.radius}"
        _full, puzzle, _front = prepare(entry, cache_dir=folder.parent / "front", log=print)
        cap = 64.0 if cfg.max_single_move_bits is None else cfg.max_single_move_bits
        measure_steps(build_point_model(puzzle), folder, cfg.subgroup_basis, cap, args.workers)


class CheckValues(Command):
    """Whether the networks of a run folder are fit to teach a student. A wide search solves even with values that are far too
    low, but a student distilled from them cannot rank moves, so the values must be at least half the cost of the solutions found.

        python -m deeprubik check values data/auto/davids_gear_cube/auto_r7
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("run_folder", help="a run folder of the command auto")
        ap.add_argument("--least", type=float, default=0.5, help="least value / cost of a rung")

    def run(self, args: argparse.Namespace) -> int:
        rows, fit = rung_calibrations(args.run_folder), True
        for name, value, status in rows:
            good = value is not None and value >= args.least and status == "done"
            fit &= good
            shown = "-" if value is None else f"{value:.2f}"
            print(f"  {name:40s} {status:8s} values/cost {shown}  {'ok' if good else 'NOT FIT'}")
        print("every learned rung is fit to teach" if fit and rows else "no student should learn from this ladder")
        return OK if fit and rows else NEGATIVE


class CheckTeachers(Command):
    """Whether the teachers of a distillation have passed their tests: 50 states of 2,000 to 5,000 random moves, all solved.

        python -m deeprubik check teachers full,holdout
        python -m deeprubik check teachers pilot --build

    Without --build only the reports are read. With it every teacher is loaded too, and a report counts only if it is about the
    teacher as it is now.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("puzzles", nargs="?", default="full,holdout", help="puzzles and sets of the catalogue, joined by commas")
        ap.add_argument("--build", action="store_true", help="load the teachers, and check that the reports are about them")

    def run(self, args: argparse.Namespace) -> int:
        with user_input():
            names = lesson_names(args.puzzles)
        prints: dict[str, str | None] = {}
        for name in names if args.build else []:
            try:
                prints[name] = LESSONS[name].task().teacher_fingerprint
            except Exception as err:                       # one that is not trained yet cannot be loaded
                print(f"  {name}: cannot be loaded ({type(err).__name__}: {err})")
                prints[name] = "cannot be loaded"
        passed, lines = verify(names, prints)
        print(f"teachers' tests ({N_STATES} states, {MIN_DEPTH:,} to {MAX_DEPTH:,} random moves each):")
        print("\n".join(lines))
        print("all passed" if passed else "NOT all passed")
        return OK if passed else NEGATIVE
