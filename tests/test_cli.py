"""The command line: every command loads, explains itself, and every example anywhere in the project is one it accepts."""
from __future__ import annotations

import argparse
import importlib
import json
import re
import shlex
from pathlib import Path

import pytest

from deeprubik.cli import info
from deeprubik.cli.main import COMMANDS, main, parser, split
from deeprubik.utils.paths import PACKAGE

PROJECT = PACKAGE.parent
PLACEHOLDER = re.compile(r"[<>]|\.\.\.|\[")


def examples() -> list[tuple[str, str]]:
    """(file, arguments) of every line with ``python -m deeprubik`` in the code and the documents."""
    files = [*sorted((PROJECT / "deeprubik").rglob("*.py")), PROJECT / "README.md", *sorted((PROJECT / "docs").glob("*.md"))]
    out = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            found = re.match(r"^\s*python -m deeprubik (.+)$", line)
            if found:
                command = re.split(r"(?:^|\s)#", found[1])[0].strip()
                if command and not PLACEHOLDER.search(command):
                    out.append((path.relative_to(PROJECT).as_posix(), command))
    return out


@pytest.mark.parametrize("name", COMMANDS)
def test_every_command_explains_itself_with_an_example(name):
    ap = parser(name)
    assert ap.description and f"python -m deeprubik {name}" in ap.description
    for action in ap._actions:
        assert action.help, f"{name} {action.dest} has no help"


@pytest.mark.parametrize("name", COMMANDS)
def test_lever_options_name_a_group_that_exists(name):
    groups = info.lever_groups()
    for action in parser(name)._actions:
        found = re.search(r"info levers ([a-z_.]+)", action.help or "")
        if action.metavar == "LEVERS":
            assert found and found[1] in groups, f"{name} {action.option_strings}"


def test_every_example_is_accepted():
    found = examples()
    assert len(found) > 60
    for path, command in found:
        name, rest = split(shlex.split(command))
        try:
            parser(name).parse_args(rest)
        except (SystemExit, argparse.ArgumentError) as err:
            raise AssertionError(f"{path}: python -m deeprubik {command}") from err


def test_the_levers_in_examples_can_be_read():
    from deeprubik.base.levers import parse_levers

    groups = info.lever_groups()
    checked = 0
    for path, command in examples():
        name, rest = split(shlex.split(command))
        ap = parser(name)
        args = ap.parse_args(rest)
        for action in ap._actions:
            text = getattr(args, action.dest, None)
            if action.metavar != "LEVERS" or not text:
                continue
            group = re.search(r"info levers ([a-z_.]+)", action.help)[1]
            if group == "updater.davi" and getattr(args, "kind", "v") == "qv":
                group = "updater.qv"
            try:
                parse_levers(groups[group][0], text)
            except ValueError as err:
                raise AssertionError(f"{path}: {command}: {err}") from err
            checked += 1
    assert checked > 15


def test_the_levers_page_is_up_to_date():
    page = PROJECT / "docs" / "levers.md"
    assert page.read_text(encoding="utf-8") == info.levers_page(), \
        "run: python -m deeprubik info levers --markdown docs/levers.md"


def test_mistakes_get_a_short_answer(capsys):
    assert main(["trian"]) == 2
    assert "Did you mean train" in capsys.readouterr().err
    assert main(["solve", "maltez", "--random", "1"]) == 2
    assert "no ladder 'maltez'" in capsys.readouterr().err
    assert main(["train", "rung", "toy", "0", "--net", "12Q"]) == 2
    assert "error" in capsys.readouterr().err
    assert main([]) == 0


def test_a_ladder_from_the_command_line(tmp_path, capsys):
    cache = ["--cache", str(tmp_path / "toy")]
    assert main(["build", "toy", "--test", "5", *cache]) == 0
    assert "solved 5/5" in capsys.readouterr().out
    assert main(["solve", "toy", "--random", "3", *cache]) == 0
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for out in (a, b):
        assert main(["evaluate", "toy", "--n", "4", "--min-depth", "20", "--max-depth", "40", "--out", str(out), *cache]) == 0
    assert json.loads(a.read_text())["summary"]["solved"] == 4
    capsys.readouterr()
    assert main(["compare", str(a), str(b)]) == 0
    assert "equal on 4" in capsys.readouterr().out
    assert main(["accept", "toy", "--test", "5n", "--out", str(tmp_path / "accept.json"), *cache]) == 0
    assert main(["certify", "toy", "--out", str(tmp_path / "certificate.json"), *cache]) == 0


def test_no_command_module_is_forgotten():
    named = {where.partition(":")[0] for where, _ in COMMANDS.values()}
    present = {p.stem for p in Path(importlib.import_module("deeprubik.cli").__file__).parent.glob("*.py")}
    assert present - named == {"__init__", "common", "main"}
