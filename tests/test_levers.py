"""Lever strings: parsing, formatting, help, and the errors a mistyped lever gives."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from deeprubik.base.factory import Factory, split_name
from deeprubik.base.levers import LeverError, describe_levers, format_levers, known_fields, lever, lever_values, parse_levers


@dataclass
class Demo:
    width: int = lever(1000, "H", "width of the network")
    blocks: int = lever(4, "B", "residual blocks")
    norm: bool = lever(True, "bn", "batch normalisation")
    trace: bool = lever(False, "tr", "record a trace")
    rate: float = lever(1e-3, "lr", "learning rate")
    mode: str = lever("one_step", "mode", "how targets are made", choices={"one": "one_step", "lhbl": "lhbl"})
    cap: float | None = lever(None, "cap", "upper bound on a target")
    measured: tuple[int, ...] = ()


@pytest.mark.parametrize("text, expected", [
    ("", {}),
    ("512H_2B", {"width": 512, "blocks": 2}),
    ("512h_2b_NOBN", {"width": 512, "blocks": 2, "norm": False}),
    ("400KH", {"width": 400_000}),
    ("1.5KH", {"width": 1500}),
    ("2MH_tr", {"width": 2_000_000, "trace": True}),
    ("1e-4lr", {"rate": 1e-4}),
    ("lhbl_0.5cap", {"mode": "lhbl", "cap": 0.5}),
    ("nocap", {"cap": None}),
])
def test_a_lever_string_turns_the_fields_it_names(text, expected):
    assert lever_values(Demo, text) == expected
    cfg = parse_levers(Demo, text)
    for name, value in expected.items():
        assert getattr(cfg, name) == value


@pytest.mark.parametrize("cfg", [
    Demo(), Demo(width=512, blocks=2, norm=False), Demo(mode="lhbl", rate=3e-4), Demo(width=400_000, trace=True, cap=0.25),
])
def test_formatting_a_config_gives_the_string_that_rebuilds_it(cfg):
    assert parse_levers(Demo, format_levers(cfg)) == cfg


def test_only_turned_levers_are_written():
    assert format_levers(Demo()) == ""
    assert format_levers(Demo(width=512, norm=False, mode="lhbl")) == "512H_nobn_lhbl"


def test_a_base_config_keeps_what_the_string_does_not_name():
    assert parse_levers(Demo, "2B", base=Demo(width=64)) == Demo(width=64, blocks=2)


@pytest.mark.parametrize("text, message", [
    ("512Q", "unknown lever"),
    ("H", "needs a value"),
    ("abcH", "not a valid int"),
    ("1.2345KH", "not a valid int"),
    ("5bn", "unknown lever"),
    ("512H_256H", "twice"),
    ("512H__2B", "unknown lever"),
    ("lhbk", "Did you mean 'lhbl'"),
])
def test_a_wrong_lever_is_named_in_the_error(text, message):
    with pytest.raises(LeverError, match=message):
        parse_levers(Demo, text)


def test_help_lists_every_lever_with_its_default():
    text = describe_levers(Demo)
    for part in ("<int>H", "bn | nobn", "one | lhbl", "<float>cap | nocap", "(default: 1K)",
                 "width of the network"):
        assert part in text
    assert "measured" not in text                    # a field that is not a lever


def test_levers_that_could_be_confused_are_refused():
    @dataclass
    class Twice:
        a: int = lever(1, "x", "one")
        b: int = lever(1, "X", "two")

    @dataclass
    class Scaled:
        a: int = lever(1, "b", "one")
        b: int = lever(1, "mb", "two")

    for bad in (Twice, Scaled):
        with pytest.raises(TypeError):
            parse_levers(bad, "1x")


def test_saved_settings_load_into_a_changed_class():
    cfg = known_fields(Demo, {"width": 8, "gone": 3, "measured": [1, 2]})
    assert cfg == Demo(width=8, measured=(1, 2))


def test_a_factory_builds_from_a_name_and_levers():
    factory: Factory[tuple] = Factory("widget")

    @factory.register("demo", Demo, "a widget")
    def build(cfg: Demo, size: int) -> tuple:
        return cfg.width, size

    assert split_name("demo.0.5cap_2B") == ("demo", "0.5cap_2B")
    assert factory.build("demo.512H", 3) == (512, 3)
    assert factory.build("demo", 3) == (1000, 3)
    assert factory.format("demo", Demo(blocks=2)) == "demo.2B"
    assert "a widget" in factory.help() and "<int>B" in factory.help("demo")
    with pytest.raises(LeverError, match="known: demo"):
        factory.build("other")
    with pytest.raises(LeverError, match="widget 'demo.9Z'"):
        factory.build("demo.9Z")
    with pytest.raises(ValueError, match="already registered"):
        factory.register("demo", Demo, "again")(build)
