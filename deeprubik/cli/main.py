"""``python -m deeprubik <command> [arguments]``.

Every command is a class in this package. The table below names them, so listing the commands loads none of their modules.
"""
from __future__ import annotations

import argparse
import difflib
import importlib
import inspect
import io
import sys
from collections.abc import Sequence

from deeprubik.base.levers import LeverError
from deeprubik.cli.common import USAGE, Command, UsageError

COMMANDS: dict[str, tuple[str, str]] = {
    "info": ("info:Info", "what there is: puzzles, components, and every lever with what it does"),
    # a puzzle to a solver
    "analyse": ("design:Analyse", "the structure of a puzzle, its number of states, and the ladder that would be designed"),
    "auto": ("design:Auto", "one command from a puzzle to a tested solver: design, build, train, repair, test"),
    "build": ("design:Build", "build a ladder's macros and exact tables"),
    "certify": ("design:Certify", "prove that a ladder can solve every state, or show one it cannot"),
    # using and measuring solvers
    "solve": ("solve:Solve", "solve a scramble or a state"),
    "evaluate": ("solve:Evaluate", "solution lengths, times and memory over many scrambles, with any networks"),
    "compare": ("solve:Compare", "two reports on the same scrambles, state by state"),
    "accept": ("accept:Accept", "the acceptance test: 100 deep scrambles, PASS or FAIL"),
    # networks
    "train rung": ("train_rung:TrainRung", "train a network for one rung"),
    "train shape": ("train_shape:TrainShape", "train the shape network of a bandaged puzzle"),
    "train whole": ("train_whole:TrainWhole", "train one network for a whole puzzle"),
    "train tokens": ("train_tokens:TrainTokens", "train a token network by itself, on one or more puzzles"),
    "train distil": ("train_tokens:TrainDistil", "train a token network from the teachers of many puzzles"),
    "install rung": ("train_rung:InstallRung", "give a trained network to its ladder if it is better"),
    "install shape": ("train_shape:InstallShape", "give a trained shape network to its solver if it is better"),
    "copy network": ("train_rung:CopyNetwork", "use a rung's network in another ladder that has the same rung"),
    "compare networks": ("train_rung:CompareNetworks", "networks of one rung on the same states, near and far from solved"),
    "time": ("train_rung:Time", "how fast a rung's network trains on this machine"),
    # checks
    "check engine": ("check:CheckEngine", "verify puzzles exported from their apps' engines"),
    "check oracle": ("check:CheckOracle", "verify a bandaged puzzle's move rules against its simulator"),
    "check steps": ("check:CheckSteps", "measure every step of a subgroup lattice, on all cores"),
    "check values": ("check:CheckValues", "whether a ladder's networks are fit to teach a student"),
    "check teachers": ("check:CheckTeachers", "whether the teachers of a distillation have passed their tests"),
    # many puzzles, and the browser
    "collect": ("collection:Collect", "bring every puzzle of Cube_Modeling to one form"),
    "shared": ("collection:Shared", "design the ladders whose rungs all puzzles share, for the collection"),
    "series": ("series:SeriesCommand", "one ladder for cubes, and one for minxes, of every order"),
    "corpus measure": ("corpus:Measure", "compile and check the cubing.js models, and write their manifest"),
    "corpus unlock": ("corpus:Unlock", "free the models whose goal the exporter locked without need"),
    "corpus ladders": ("corpus:Ladders", "design and build ladders for a selection of them"),
    "import": ("corpus:Import", "verify, build and certify many exported puzzles"),
    "export rung": ("export:ExportRung", "a rung's network and tables for the browser solver"),
    "export shape": ("export:ExportShape", "a shape network for the browser solver"),
    "export oracle": ("export:ExportOracle", "the Curvy Copter Plus's move rules for the browser solver"),
}


def load(name: str) -> Command:
    where = COMMANDS[name][0]
    module, _, cls = where.partition(":")
    return getattr(importlib.import_module(f"deeprubik.cli.{module}"), cls)()


def parser(name: str) -> argparse.ArgumentParser:
    command = load(name)
    ap = argparse.ArgumentParser(prog=f"python -m deeprubik {name}", description=inspect.getdoc(type(command)),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    command.arguments(ap)
    ap.set_defaults(command=command)
    return ap


def overview(group: str = "") -> str:
    names = [n for n in COMMANDS if n.startswith(group)]
    wide = max(len(n) for n in names)
    return "\n".join(["usage: python -m deeprubik <command> [arguments]     (<command> --help says more)", "",
                      *(f"  {n:<{wide}}  {COMMANDS[n][1]}" for n in names)])


def split(argv: Sequence[str]) -> tuple[str, list[str]]:
    """(command, its arguments). A command has one word or two."""
    for words in (2, 1):
        name = " ".join(argv[:words])
        if len(argv) >= words and name in COMMANDS:
            return name, list(argv[words:])
    group = f"{argv[0]} "
    if any(n.startswith(group) for n in COMMANDS):
        raise UsageError(f"{argv[0]} what?\n\n{overview(group)}")
    close = difflib.get_close_matches(argv[0], {n.split()[0] for n in COMMANDS}, n=3)
    hint = f"Did you mean {' or '.join(close)}? " if close else ""
    raise UsageError(f"no command {argv[0]!r}. {hint}python -m deeprubik lists them.")


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if isinstance(sys.stdout, io.TextIOWrapper):                       # so that a log file shows how far a run is
        sys.stdout.reconfigure(line_buffering=True)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(overview())
        return 0
    try:
        name, rest = split(argv)
        args = parser(name).parse_args(rest)
        return args.command.run(args) or 0
    except (UsageError, LeverError) as err:
        print(f"error: {err}", file=sys.stderr)
        return USAGE
