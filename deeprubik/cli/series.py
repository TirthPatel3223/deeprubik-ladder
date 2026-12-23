"""Cubes and dodecahedral puzzles of any order, on one ladder each."""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.structure import analyse
from deeprubik.cli.common import NEGATIVE, OK, Command, UsageError, user_input
from deeprubik.ladder import series
from deeprubik.ladder.certify import certify_ladder
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.rung_training import copy_network
from deeprubik.ladder.saved import DESIGN_FILE, LadderDesign, load_ladder
from deeprubik.puzzles.registry import SERIES, open_puzzle
from deeprubik.puzzles.series import SHAPES, Series
from deeprubik.utils.fingerprint import puzzle_fingerprint
from deeprubik.utils.paths import DATA


class SeriesCommand(Command):
    """One ladder for the cubes of every order, and one for the dodecahedral puzzles (docs/series.md): the wings and centres are
    split into the few types that come back at every order, and each type has its own rungs.

        python -m deeprubik series cube --design
        python -m deeprubik series minx
        python -m deeprubik series minx-9
        python -m deeprubik series cube-5 --certify
        python -m deeprubik auto cube-5 --ladder series
        python -m deeprubik series cube-9 --networks data/auto/cube-5/series_r7

    ``cube`` or ``minx`` lists the types' rungs; ``--design`` makes them first (about a minute). ``cube-7`` shows the ladder of
    one order and checks that all its pieces move like those that the rungs were proven on. ``--networks`` fills that order's run
    folder with the networks trained at another order: nothing is trained again. """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("name", help="cube, minx, or one of them with its order: cube-7, minx-9")
        ap.add_argument("--design", action="store_true", help="design the rungs of the shape's types")
        ap.add_argument("--split", action="store_true", help="the fallback: large sets of pieces in several rungs, by colour")
        ap.add_argument("--jobs", type=int, default=3, help="processes that design at the same time")
        ap.add_argument("--certify", action="store_true", help="count the states every rung of this order reaches (small orders)")
        ap.add_argument("--networks", metavar="RUN", help="a run folder of another order to take networks from")

    def run(self, args: argparse.Namespace) -> int:
        shape, _, n = args.name.partition("-")
        if args.name not in SHAPES and not SERIES.fullmatch(args.name):
            raise UsageError(f"{args.name!r} is no series: give cube, minx, cube-7 or minx-9")
        if args.design:
            began, parts = time.time(), list(series.parts(shape))
            with ProcessPoolExecutor(args.jobs) as pool:
                rungs = [r for made in pool.map(series.design_part, [shape] * len(parts), parts, [args.split] * len(parts))
                         for r in made]
            print(f"designed in {time.time() - began:.0f} s: {series.save(shape, rungs, split=args.split)}")
        with user_input():
            rungs = series.load(shape, split=args.split)
        if not n:
            self._types(rungs)
            return OK if all(r.complete for r in rungs) else NEGATIVE
        s = Series(shape, int(n))
        ladder = series.series_ladder(s, rungs)
        size = sum(r.type.bits for r in ladder) * math.log10(2)
        types = len({r.type.name for r in ladder})
        print(f"{args.name}: {len(s.orbits)} orbits of stickers, {len(ladder)} rungs of {types} types, "
              f"about {sum(r.type.moves for r in ladder):.0f} moves, at most 10^{size:.1f} states")
        for part, depths, _ in series.places(s):
            mine = [r for r in ladder if r.type.part == part and r.depths == depths]
            sizes = ", ".join(f"10^{r.type.bits * math.log10(2):.1f}" for r in mine)
            print(f"  {part:15s} layers {', '.join(map(str, depths)):8s} {sizes}")
        wrong = series.unlike(s)
        print("every piece moves like one the rungs were proven on" if not wrong else f"NOT covered by the proof: {wrong}")
        good = not wrong and all(r.complete for r in rungs)
        if args.certify:
            good &= self._certify(args.name, "series_split" if args.split else "series")
        if args.networks:
            self._networks(args.name, args.networks)
        return OK if good else NEGATIVE

    @staticmethod
    def _types(rungs: list[series.TypeRung]) -> None:
        for r in rungs:
            cost = sum(map(len, r.words)) / len(r.words)
            print(f"  {r.name:18s} 10^{r.bits * math.log10(2):4.1f}  {len(r.words):3d} actions of {cost:4.1f} moves, "
                  f"about {r.moves:3.0f} moves, {'one bridge word, ' if r.bridges else ''}"
                  f"{'complete' if r.complete else 'NOT COMPLETE'}")

    @staticmethod
    def _certify(name: str, which: str) -> bool:
        entry = open_puzzle(name)
        model = build_point_model(entry.build())
        ladder = Ladder(model, analyse(model), entry.ladders()[which], mitm_radius=2, log=lambda _m: None).build()
        certificate = certify_ladder(ladder)
        print(certificate.summary())
        return certificate.verdict == "COMPLETE"

    @staticmethod
    def _networks(name: str, run: str) -> None:
        with user_input():
            source = load_ladder(open_puzzle(LadderDesign.read(run).puzzle).build(), run)
        entry, folder = open_puzzle(name), DATA / "auto" / name / "series_r7"
        if not (folder / DESIGN_FILE).exists():
            design = LadderDesign(entry.ladders()["series"], 7, "registered:series", name, puzzle_fingerprint(entry.build()))
            design.write(folder / DESIGN_FILE)
            entry.write_source(folder)
        copied, lack = copy_networks(source, load_ladder(entry.build(), folder))
        rest = f"; still to train: {', '.join(lack)}" if lack else ": every rung has one"
        print(f"{copied} networks in {Path(folder)}{rest}")


def copy_networks(source: Ladder, target: Ladder) -> tuple[int, list[str]]:
    """Give every rung of ``target`` that has no network the one of its type in ``source``: how many, and the types without."""
    have = {series.type_of(r.spec.name): i for i, r in enumerate(source.rungs) if r.heuristic is not None}
    copied, lack = 0, []
    for i, r in enumerate(target.rungs):
        kind = series.type_of(r.spec.name)
        if r.heuristic is not None or r.spec.mode != "learned":
            continue
        if kind in have:
            copy_network(source, have[kind], target, i, log=lambda _m: None)
            copied += 1
        elif kind not in lack:
            lack.append(kind)
    return copied, lack
