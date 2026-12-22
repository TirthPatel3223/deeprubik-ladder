"""What the commands share: their base class, lever options, and turning a user's mistake into a short message."""
from __future__ import annotations

import argparse
import contextlib
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import TypeVar

from deeprubik.base.levers import parse_levers

C = TypeVar("C")

OK, NEGATIVE, USAGE = 0, 1, 2                  # exit codes: done, a verdict that is not a pass, a mistake in the command


class UsageError(Exception):
    """The command cannot do what it was asked. The message is for the user."""


@contextlib.contextmanager
def user_input() -> Iterator[None]:
    """Around code that reads what the user typed: its errors are the user's to mend, so they are shown without a traceback."""
    try:
        yield
    except (LookupError, ValueError, TypeError, FileNotFoundError) as err:
        raise UsageError(str(err.args[0]) if isinstance(err, KeyError) and err.args else str(err)) from err


class Command(ABC):
    """One command. Its docstring is the help text; every example in it is checked by tests/test_cli.py."""

    @abstractmethod
    def arguments(self, ap: argparse.ArgumentParser) -> None:
        """Declare the arguments."""

    @abstractmethod
    def run(self, args: argparse.Namespace) -> int | None:
        """Do it. Returns the exit code (None is 0)."""


def lever_option(ap: argparse.ArgumentParser, flag: str, group: str, what: str) -> None:
    """An option that takes a lever string. ``group`` is the name ``python -m deeprubik info levers`` knows the levers by."""
    ap.add_argument(flag, default="", metavar="LEVERS", help=f"{what} (see: info levers {group})")


def levers(config: type[C], text: str, base: C | None = None) -> C:
    with user_input():
        return parse_levers(config, text, base)


def ladder_arguments(ap: argparse.ArgumentParser, build: bool = True) -> None:
    """The ladder, as ``deeprubik.puzzles.registry.find_ladder`` reads it."""
    ap.add_argument("ladder", help="a registered puzzle (maltese), one of its ladders (maltese:table), a run folder of the "
                                   "command auto, or a puzzle of the corpus (pg_3x3x3)")
    ap.add_argument("--puzzle", default=None, help="the puzzle of a run folder that does not say which one it is for")
    if build:
        ap.add_argument("--radius", type=int, default=None, help="radius a registered ladder is built with (default 7)")
        ap.add_argument("--cache", default=None, help="where its tables and networks are kept, if not in the usual place")


def named_files(items: list[str] | None, what: str) -> dict[str, Path]:
    """``["ring=a.pt"]`` -> {"ring": a.pt}."""
    out = {}
    for item in items or []:
        name, equals, path = item.partition("=")
        if not equals:
            raise UsageError(f"{item!r}: write {what}=FILE")
        out[name] = Path(path)
    return out
