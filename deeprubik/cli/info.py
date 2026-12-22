"""What there is to choose from: puzzles, components and levers."""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path

from deeprubik.base.levers import describe_levers, lever_rows
from deeprubik.base.trainer import TrainerConfig
from deeprubik.cli.common import Command, UsageError
from deeprubik.factories import FACTORIES, load_components
from deeprubik.heuristics.rounds import RoundConfig, SearchTestConfig
from deeprubik.ladder.acceptance import AcceptanceConfig
from deeprubik.ladder.auto import AutoConfig
from deeprubik.ladder.autotrain import AutoTrainConfig
from deeprubik.ladder.rung_compare import CompareConfig
from deeprubik.ladder.rung_training import RungStatesConfig
from deeprubik.puzzles.bandaged import BANDAGED
from deeprubik.puzzles.registry import PUZZLES
from deeprubik.solvers.shape_training import ShapeConfig
from deeprubik.tokens.distil.config import CheckConfig, FitConfig, StatesConfig, SteerConfig, StopConfig
from deeprubik.tokens.rounds import ManyRoundsConfig
from deeprubik.tokens.tasks import TaskConfig
from deeprubik.utils.paths import CORPUS

# the levers that belong to no component: name -> (config, the options that take them)
SETTINGS: dict[str, tuple[type, str]] = {
    "trainer": (TrainerConfig, "--tr of every train command"),
    "rounds": (RoundConfig, "--rounds of train rung, train shape and train whole"),
    "rounds.many": (ManyRoundsConfig, "--rounds of train tokens"),
    "tests": (SearchTestConfig, "--tests of train rung and train shape"),
    "rung.states": (RungStatesConfig, "--states of train rung"),
    "rung.compare": (CompareConfig, "--states of compare networks"),
    "shape": (ShapeConfig, "--shape of train shape"),
    "task": (TaskConfig, "--task of train tokens"),
    "distil.fit": (FitConfig, "--fit of train distil"),
    "distil.states": (StatesConfig, "--states of train distil"),
    "distil.steer": (SteerConfig, "--steer of train distil"),
    "distil.stop": (StopConfig, "--stop of train distil"),
    "distil.check": (CheckConfig, "--check of train distil"),
    "auto": (AutoConfig, "--design of auto and analyse"),
    "auto.train": (AutoTrainConfig, "--train of auto"),
    "accept": (AcceptanceConfig, "--test of accept and auto"),
}

# which options turn a registered component
OPTIONS = {"nnet.resnet_fc": "--net of train rung, train shape and train whole", "nnet.tokens": "--net of train tokens and train "
           "distil", "updater.davi": "--up of train rung and train shape (--kind v)",
           "updater.qv": "--up of train rung and train shape (--kind qv)", "updater.whole": "--up of train whole",
           "updater.token_q": "--up of train tokens", "search.beam_q": "--search of evaluate",
           "search.beam_phased": "--search of accept, train whole and train tokens", "goal.landing": "--goal of train rung",
           "search.beam": "the search of a value network; its settings follow the tests and the acceptance test"}


def lever_groups() -> dict[str, tuple[type, str]]:
    """Every group of levers: name -> (config, where it is used)."""
    load_components()
    parts = {f"{kind}.{entry.name}": (entry.config, OPTIONS.get(f"{kind}.{entry.name}", entry.summary))
             for kind, factory in FACTORIES.items() for entry in factory}
    return {**{name: found for name, found in parts.items() if lever_rows(found[0])}, **SETTINGS}


def first_line(config: type) -> str:
    return (inspect.getdoc(config) or "").split("\n\n")[0].replace("\n", " ").replace("``", "`")


def levers_page() -> str:
    """docs/levers.md."""
    lines = ["# Levers", "",
             "Every setting of the pipeline that can be turned from the command line, and what it changes. This page is written "
             "by `python -m deeprubik info levers --markdown docs/levers.md` from the code, so change the code, not the page.",
             "",
             "Levers are written as one string, joined by `_`, in any order: `512H_2B_nobn`. Names ignore case, whole numbers "
             "may end in K or M, and what is not mentioned keeps its default. The idea and the format are DeepXube's "
             "(https://github.com/forestagostinelli/deepxube, MIT licence).", ""]
    groups = lever_groups()
    lines += ["| Group | Used by | What it sets |", "| --- | --- | --- |"]
    lines += [f"| [{name}](#{name.replace('.', '').replace(' ', '-')}) | {where} | {first_line(config)} |"
              for name, (config, where) in groups.items()]
    for name, (config, where) in groups.items():
        lines += ["", f"## {name}", "", f"{first_line(config)} Used by: {where}.", "", "| Lever | Default | What it does |",
                  "| --- | --- | --- |"]
        lines += [f"| `{usage.replace('|', chr(92) + '|')}` | `{default}` | {text.replace('|', chr(92) + '|')} |"
                  for usage, _field, default, text in lever_rows(config)]
    return "\n".join(lines) + "\n"


class Info(Command):
    """What there is to choose from.

        python -m deeprubik info puzzles
        python -m deeprubik info components
        python -m deeprubik info levers
        python -m deeprubik info levers updater.davi
        python -m deeprubik info levers --markdown docs/levers.md
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("what", choices=("puzzles", "components", "levers"), help="what to list")
        ap.add_argument("name", nargs="?", default=None, help="levers: one group of them")
        ap.add_argument("--markdown", default=None, metavar="FILE", help="levers: write all of them as a page")

    def run(self, args: argparse.Namespace) -> None:
        if args.what == "puzzles":
            print(self._puzzles())
        elif args.what == "components":
            load_components()
            for kind, factory in FACTORIES.items():
                print(f"{kind}:\n{factory.help()}")
        elif args.markdown:
            Path(args.markdown).write_text(levers_page(), encoding="utf-8", newline="\n")
            print(f"wrote {args.markdown}")
        elif args.name:
            groups = lever_groups()
            if args.name not in groups:
                raise UsageError(f"no levers {args.name!r}; there are {', '.join(groups)}")
            config, where = groups[args.name]
            print(f"{args.name}: {first_line(config)}\nUsed by: {where}\n{describe_levers(config)}")
        else:
            groups = lever_groups()
            wide = max(map(len, groups))
            print("\n".join(f"  {name:<{wide}}  {first_line(config)}" for name, (config, _where) in groups.items()))

    def _puzzles(self) -> str:
        lines = ["registered puzzles, with their hand-written ladders (the first is the default):"]
        for entry in PUZZLES.values():
            ladders = sorted(entry.ladders(), key=lambda name, first=entry.default_ladder: name != first)
            lines.append(f"  {entry.name:22s} {entry.title} ({', '.join(ladders) or 'designed automatically'})")
        lines.append("bandaged puzzles solved by shape first (train shape, evaluate):")
        lines += [f"  {name:22s} {make().title}" for name, make in BANDAGED.items()]
        models = sorted(p.stem for p in (CORPUS / "pg").glob("pg_*.json") if not p.name.endswith(".locked.json"))
        lines.append(f"puzzles of the corpus: {len(models)}" + (f", {models[0]} to {models[-1]}" if models else ""))
        lines.append("sliding puzzles (train whole, accept): tiles_8, tiles_15, ...")
        return "\n".join(lines)
