"""From a puzzle to a ladder."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from deeprubik.algebra.groupoid import group_order, prepare
from deeprubik.algebra.perm_model import PointModel, build_point_model
from deeprubik.algebra.structure import Structure, analyse
from deeprubik.cli.common import NEGATIVE, OK, Command, UsageError, ladder_arguments, lever_option, levers, user_input
from deeprubik.ladder.acceptance import AcceptanceConfig
from deeprubik.ladder.auto import AutoConfig, default_out_dir, design_ladder, run_auto
from deeprubik.ladder.autotrain import AutoTrainConfig
from deeprubik.ladder.certify import certify_ladder
from deeprubik.ladder.design import generator_periods, linked_orbits
from deeprubik.ladder.subgroup_chain import (
    SizeCache,
    VisibleCounter,
    best_chains,
    build_lattice,
    describe_chain,
    lazy_chain,
    subgroup_sizes,
)
from deeprubik.nnets.resnet_fc import ResnetConfig
from deeprubik.puzzles.registry import find_ladder, open_puzzle
from deeprubik.solvers.evaluate import describe, evaluate
from deeprubik.solvers.ladder_solver import LadderSolver
from deeprubik.updaters.value import DaviConfig
from deeprubik.utils.log import tee
from deeprubik.utils.paths import DATA, ROOT

SOURCE_HELP = ("a registered puzzle, a puzzle of the corpus (pg_3x3x3), a puzzle of the collection (4x4-mixup), "
               "move tables (.json or .npz), a cubing.js model, or an "
               "engine export folder")


class Analyse(Command):
    """The structure of a puzzle, read from its moves alone: its pieces, its number of states, what a rung could solve, and the
    ladder that would be designed. Nothing is built or trained.

        python -m deeprubik analyse maltese
        python -m deeprubik analyse pg_megaminx --ladder none
        python -m deeprubik analyse pg_3x3x3 --ladder subgroup --design slices --out data/corpus/designs/pg_3x3x3
        python -m deeprubik analyse pg_7x7x7 --ladder lazy

    A puzzle whose moves can be blocked is reduced to its home-shape puzzle first. --ladder subgroup makes the rungs cosets of
    move-restricted subgroups; it also lists the best chains whose steps are not checked to be exact. --ladder lazy measures only
    the subgroups its search visits, for lattices too large to measure whole.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("source", help=SOURCE_HELP)
        ap.add_argument("--ladder", choices=("auto", "subgroup", "shared", "lazy", "none"), default="auto",
                        help="which design to show")
        ap.add_argument("--no-count", action="store_true", help="do not count the states, which takes minutes on a large puzzle")
        ap.add_argument("--out", default=None, help="folder for the design and what was measured (default data/designs/<puzzle>)")
        lever_option(ap, "--design", "auto", "the designer's rules")

    def run(self, args: argparse.Namespace) -> None:
        cfg = levers(AutoConfig, args.design, AutoConfig(ladder="subgroup" if args.ladder == "lazy" else args.ladder))
        with user_input():
            entry = open_puzzle(args.source, log=print)
        out = Path(args.out) if args.out else DATA / "designs" / entry.name
        log = tee(out / "design.log")
        full, puzzle, front = prepare(entry, cache_dir=DATA / "auto" / entry.name / "front", log=log)
        if front is not None:
            log(f"moves can be blocked: this is the home-shape puzzle ({puzzle.num_moves} moves) of {full.name}")
        model = build_point_model(puzzle)
        structure = analyse(model)
        log(f"{entry.title}: {puzzle.num_moves} moves ({' '.join(puzzle.move_names)}), state length {puzzle.dim}")
        log(structure.describe())
        log(f"orbits that move as the same pieces: {linked_orbits(model, structure)}")
        log(f"order of every move on each orbit: {generator_periods(model, structure)}")
        log("what a rung could solve (name, slots, values per slot):")
        for f in structure.candidate_features():
            log(f"  {f.name:18s} {f.n_slots:3d} slots, {sorted(set(f.radix.tolist()))} values")
        if not args.no_count:
            order = group_order(list(model.gens), model.n)
            log(f"states, with every piece told apart: {order:,} (10^{math.log10(order):.2f})")
        if args.ladder == "none":
            return
        began = time.time()
        if args.ladder == "lazy":
            self._lazy(model, structure, cfg, out, log)
        else:
            if args.ladder == "subgroup":
                self._unchecked(model, structure, cfg, out, log)
            for i, spec in enumerate(design_ladder(entry, model, structure, out, cfg, log)):
                log(f"  rung {i}: {spec.name:18s} {spec.mode:8s} {spec.features}")
        log(f"designed in {time.time() - began:.0f} s, in {out}")

    @staticmethod
    def _bits(cfg: AutoConfig) -> tuple[float, float]:
        return (64.0 if cfg.max_single_move_bits is None else cfg.max_single_move_bits), math.log2(cfg.table_budget)

    def _unchecked(self, model: PointModel, structure: Structure, cfg: AutoConfig, out: Path, log) -> None:
        lattice = build_lattice(model, structure.orbit_of_point, cfg.subgroup_basis)
        sizes = subgroup_sizes(lattice, VisibleCounter(model), cache=out / "subgroup.sizes.json", log=log)
        for name, chain in best_chains(lattice, sizes, *self._bits(cfg)).items():
            log(f"best chain for {name}, its steps not checked:\n{describe_chain(lattice, chain)}")

    def _lazy(self, model: PointModel, structure: Structure, cfg: AutoConfig, out: Path, log) -> None:
        lattice, counter = build_lattice(model, structure.orbit_of_point, cfg.subgroup_basis), VisibleCounter(model)
        cache = SizeCache(lattice, counter, out / "subgroup.lazy_sizes.json", log=log)
        log(f"symmetry of the axes: {'used' if cache.check_axis_symmetry() else 'not used'}")
        chain = lazy_chain(lattice, cache, *self._bits(cfg), log=log)
        if chain is None:
            log("no chain meets the caps")
            return
        log(describe_chain(lattice, chain))
        log("its subgroups counted again, exactly:")
        for vec in [chain[0].upper, *(step.lower for step in chain)]:
            visible = counter.count(lattice.generators(vec), exact=True)["visible"]
            log(f"  {lattice.describe(vec)}: 2^{math.log2(visible) if visible and visible > 1 else 0:.2f} (first count "
                f"2^{cache.bits(vec):.2f})")


class Auto(Command):
    """One command from a puzzle to a tested solver: analyse, design a ladder, build it, train the rungs too large for a table,
    test the whole on 100 deep scrambles, and train the rungs that failed again.

        python -m deeprubik auto maltese
        python -m deeprubik auto my_puzzle.json --out data/auto/my_puzzle/first
        python -m deeprubik auto ../Cube_Modeling/tools/export/out/engine/megaminx-faces --ladder subgroup --design build
        python -m deeprubik auto 4x4-mixup --ladder shared --design build
        python -m deeprubik auto tangram_extreme --train 60min_5rm --net 512H_2B --up lhbl --test 50n

    Everything is kept in the run folder, and the same command goes on where it was stopped. The verdict is PASS, PASS_SLOW, FAIL,
    or BUILT when the levers of --design end the run before the training.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("source", help=SOURCE_HELP)
        ap.add_argument("--ladder", default="auto", help="auto: designed by measurement; subgroup: a chain of move-restricted "
                                                         "subgroups; shared: rungs like every other puzzle's; or the name of a "
                                                         "hand-written ladder")
        ap.add_argument("--out", default=None, help="run folder (default data/auto/<puzzle>/<ladder>_r<radius>)")
        lever_option(ap, "--design", "auto", "the designer's rules, and what happens when the test fails")
        lever_option(ap, "--train", "auto.train", "when a rung's training stops, and how it is repaired")
        lever_option(ap, "--net", "nnet.resnet_fc", "the rungs' networks")
        lever_option(ap, "--up", "updater.davi", "their training targets")
        lever_option(ap, "--tr", "trainer", "their optimiser")
        lever_option(ap, "--test", "accept", "the acceptance test")

    def run(self, args: argparse.Namespace) -> int:
        cfg = levers(AutoConfig, args.design, AutoConfig(ladder=args.ladder))
        cfg.train = train = levers(AutoTrainConfig, args.train)
        train.net, train.up = levers(ResnetConfig, args.net, train.net), levers(DaviConfig, args.up, train.up)
        train.tr, cfg.accept = levers(type(train.tr), args.tr, train.tr), levers(AcceptanceConfig, args.test)
        with user_input():
            entry = open_puzzle(args.source, log=print)
        if args.ladder not in ("auto", "subgroup", "shared", *entry.ladders()):
            raise UsageError(f"{entry.title} has no ladder {args.ladder!r}: give auto, subgroup, shared"
                             + "".join(f" or {name}" for name in entry.ladders()))
        summary = run_auto(entry, args.out or default_out_dir(entry, cfg), cfg)
        print(f"verdict: {summary['verdict']}")
        return OK if summary["verdict"] in ("PASS", "PASS_SLOW", "BUILT") else NEGATIVE


class Build(Command):
    """Build a ladder's macros and exact tables, or read them from where they are kept, and try it on random scrambles.

        python -m deeprubik build maltese:table
        python -m deeprubik build tangram_extreme:table --test 20
        python -m deeprubik build maltese:learned --upto 2

    The command auto builds by itself; this one is for hand-written ladders.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        ap.add_argument("--upto", type=int, default=None, metavar="N", help="only the first N rungs")
        ap.add_argument("--test", type=int, default=100, metavar="N", help="random scrambles to solve afterwards")
        ap.add_argument("--length", type=int, default=None, help="moves of each (default: the puzzle's)")

    def run(self, args: argparse.Namespace) -> int:
        began = time.time()
        with user_input():
            solver = LadderSolver.open(find_ladder(args.ladder, args.puzzle, print), args.radius, args.cache, print, print,
                                       args.upto)
        print(solver.ladder.structure.describe())
        print(f"built in {time.time() - began:.0f} s, kept in {solver.ladder.cache_dir}")
        if args.upto is not None and args.upto < len(solver.ladder.specs):
            return OK
        if solver.untrained():
            print(f"not trained yet: {', '.join(solver.untrained())}")
            return OK
        if not args.test:
            return OK
        states = [solver.scrambled(word) for word in solver.scrambles(args.test, 0, args.length)]
        report = evaluate(solver.answer, states, solver.metric, solver.stage_names, log=lambda _m: None)
        print(describe(report["summary"]))
        return OK if report["summary"]["solved"] == len(states) else NEGATIVE


class Certify(Command):
    """Prove that a ladder can solve every state of its puzzle, whatever its networks do, or find a state it cannot.

        python -m deeprubik certify maltese
        python -m deeprubik certify data/auto/skewby_copter_plus_home/auto_r4_cap64_local --puzzle data/skewby_home.npz

    Every rung is proven to receive only states its actions reach (docs/certificate.md). The networks are not needed. The report
    is certificate.json in the run folder, or runs/certificates/<puzzle>_<ladder>.json for a registered ladder.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        ap.add_argument("--budget", type=int, default=200_000, help="search steps per question before it stays undecided")
        ap.add_argument("--out", default=None, help="the report, if not in the usual place")

    def run(self, args: argparse.Namespace) -> int:
        with user_input():
            choice = find_ladder(args.ladder, args.puzzle, print)
            solver = LadderSolver.open(choice, args.radius, args.cache, log=print)
        if solver.front is not None:
            print("moves can be blocked: this certifies the ladder of the home-shape puzzle; the search before it reaches every "
                  "shape by construction")
        certificate = certify_ladder(solver.ladder, node_budget=args.budget, log=print)
        print(certificate.summary())
        usual = (ROOT / "runs" / "certificates" / f"{solver.entry.name}_{solver.label}.json" if choice.run is None
                 else choice.run / "certificate.json")
        out = Path(args.out) if args.out else usual
        out.parent.mkdir(parents=True, exist_ok=True)
        report = {"puzzle": solver.entry.name, "ladder": solver.label, "cache": str(solver.ladder.cache_dir),
                  **certificate.as_json()}
        out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"report: {out}")
        return OK if certificate.verdict == "COMPLETE" else NEGATIVE
