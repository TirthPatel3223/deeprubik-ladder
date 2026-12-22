"""Levers: every setting of a component, declared once and turned from the command line.

A component's settings are a dataclass whose fields are made with ``lever``::

    @dataclass
    class ResnetConfig:
        res_dim: int = lever(1000, "H", "width of every residual layer")
        num_blocks: int = lever(4, "B", "number of residual blocks")
        batch_norm: bool = lever(True, "bn", "batch normalisation after every linear layer")

From that one declaration come

* the **lever string** a user types, ``512H_2B_nobn`` (``parse_levers``);
* the shortest string that rebuilds a config, for logs and checkpoints (``format_levers``);
* the printed help (``describe_levers``) and docs/levers.md, which therefore cannot disagree with the code.

The format is DeepXube's (Agostinelli et al., MIT licence, https://github.com/forestagostinelli/deepxube,
``deepxube/base/factory.py``): tokens joined by ``_``, each ``<value><name>``, names matched without regard to case and
the longest name first. What is added here: the parser is derived from the dataclass instead of being written beside
it, an on/off lever that is on by default can be turned off (``no<name>``), a lever with named choices is set by the
choice's own word (``lhbl``), and whole numbers may be written ``400K`` or ``2M``.
"""
from __future__ import annotations

import dataclasses
import difflib
import types
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

DELIMITER = "_"
_KEY = "lever"
_SCALE = {"k": 1_000, "m": 1_000_000}
_ON_OFF = ("true", "false")

C = TypeVar("C")


class LeverError(ValueError):
    """A lever string that cannot be read. The message says which token, why, and what is accepted."""


@dataclass(frozen=True)
class Lever:
    """One setting: its short name in a lever string, what turning it does, and its named choices."""
    token: str
    help: str
    choices: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class LeverSpec:
    """A lever as found on a config class: the declaration plus the field's name, type and default."""
    lever: Lever
    field: str
    kind: type
    optional: bool
    default: Any

    @property
    def words(self) -> dict[str, Any]:
        """Whole tokens that set this lever, and the value each one sets."""
        token = self.lever.token.lower()
        if self.lever.choices is not None:
            return {word.lower(): value for word, value in self.lever.choices.items()}
        if self.kind is bool:
            return {token: True, f"no{token}": False}
        return {f"no{token}": None} if self.optional else {}

    @property
    def takes_value(self) -> bool:
        return self.lever.choices is None and self.kind is not bool

    @property
    def usage(self) -> str:
        """How the lever is written, e.g. ``<int>H``, ``bn | nobn`` or ``one | lhbl``."""
        if self.lever.choices is not None:
            return " | ".join(self.lever.choices)
        if self.kind is bool:
            return f"{self.lever.token} | no{self.lever.token}"
        usage = f"<{self.kind.__name__}>{self.lever.token}"
        return f"{usage} | no{self.lever.token}" if self.optional else usage


def lever(default: Any, token: str, help: str, choices: Mapping[str, Any] | None = None) -> Any:
    """A dataclass field that is a lever. ``choices`` maps the words a user may write to the values they set."""
    return field(default=default, metadata={_KEY: Lever(token, help, choices)})


def lever_specs(config: type) -> list[LeverSpec]:
    """Every lever of a config class, in the order the fields are declared. Raises if two could be confused."""
    hints = get_type_hints(config)
    specs = []
    for f in dataclasses.fields(config):
        declared = f.metadata.get(_KEY)
        if declared is None:
            continue
        if f.default is MISSING:
            raise TypeError(f"lever {config.__name__}.{f.name} needs a default")
        kind, optional = _value_type(hints[f.name])
        if declared.choices is None and kind not in (int, float, bool, str):
            raise TypeError(f"lever {config.__name__}.{f.name}: a {kind} cannot be written in a lever string")
        specs.append(LeverSpec(declared, f.name, kind, optional, f.default))
    _check_unambiguous(config, specs)
    return specs


def _value_type(hint: Any) -> tuple[type, bool]:
    """(type, may be None) of an annotation such as ``int`` or ``float | None``."""
    if get_origin(hint) in (Union, types.UnionType):
        inner = [a for a in get_args(hint) if a is not type(None)]
        if len(inner) == 1:
            return inner[0], True
    return hint, False


def _check_unambiguous(config: type, specs: list[LeverSpec]) -> None:
    seen: dict[str, str] = {}
    for spec in specs:
        for word in [*spec.words, *([spec.lever.token.lower()] if spec.takes_value else [])]:
            if DELIMITER in word or not word:
                raise TypeError(f"{config.__name__}.{spec.field}: {word!r} is not a usable lever name")
            if word in seen:
                raise TypeError(f"{config.__name__}: {word!r} names both {seen[word]} and {spec.field}")
            seen[word] = spec.field
    # "5Mb" must not be readable both as 5 million of b and as 5 of mb
    numeric = {s.lever.token.lower(): s.field for s in specs if s.takes_value and s.kind is int}
    for token, name in numeric.items():
        for scale in _SCALE:
            if scale + token in seen:
                raise TypeError(f"{config.__name__}: {scale + token!r} ({seen[scale + token]}) could also be read as a "
                                f"scaled value of {token!r} ({name})")


def _read_value(text: str, spec: LeverSpec) -> Any:
    if spec.kind is str:
        return text
    if spec.kind is float:
        return float(text)
    scale = _SCALE.get(text[-1:].lower(), 1)
    number = text[:-1] if scale != 1 else text
    value = float(number) * scale if scale != 1 else int(number)
    if value != int(value):
        raise ValueError(f"{text} is not a whole number")
    return int(value)


def _write_value(value: Any, spec: LeverSpec) -> str:
    if spec.kind is int:
        for suffix, scale in (("M", 1_000_000), ("K", 1_000)):
            if value and value % scale == 0:
                return f"{value // scale}{suffix}"
        return str(value)
    return repr(value) if spec.kind is float else str(value)


def lever_values(config: type, text: str) -> dict[str, Any]:
    """The settings a lever string turns, by field name; everything it does not mention is left out."""
    specs = lever_specs(config)
    words = {word: (spec, value) for spec in specs for word, value in spec.words.items()}
    named = sorted(((s.lever.token.lower(), s) for s in specs if s.takes_value), key=lambda kv: -len(kv[0]))
    out: dict[str, Any] = {}
    for token in text.split(DELIMITER) if text else []:
        low = token.lower()
        if low in words:
            spec, value = words[low]
        else:
            spec = next((s for name, s in named if low.endswith(name)), None)
            if spec is None:
                raise LeverError(_unknown(config, token, specs))
            number = token[:len(token) - len(spec.lever.token)]
            if not number:
                raise LeverError(f"{token!r} needs a value in front of it, as in {spec.usage}: {spec.lever.help}")
            try:
                value = _read_value(number, spec)
            except ValueError as error:
                raise LeverError(f"{token!r}: {number!r} is not a valid {spec.kind.__name__} for {spec.usage} "
                                 f"({spec.lever.help})") from error
        if spec.field in out:
            raise LeverError(f"{text!r} sets {spec.field} twice")
        out[spec.field] = value
    return out


def _unknown(config: type, token: str, specs: list[LeverSpec]) -> str:
    known = [w for s in specs for w in (*s.words, s.lever.token)]
    letters = token.lstrip("0123456789.+-") or token
    close = difflib.get_close_matches(letters, known, n=3, cutoff=0.5)
    hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
    return f"unknown lever {token!r}.{hint}\n{describe_levers(config)}"


def parse_levers(config: type[C], text: str = "", base: C | None = None) -> C:
    """The config a lever string describes: the class's defaults (or ``base``) with the named levers turned."""
    values = lever_values(config, text)
    return dataclasses.replace(base, **values) if base is not None else config(**values)


def format_levers(cfg: Any) -> str:
    """The shortest lever string that rebuilds ``cfg`` from its class's defaults ('' when nothing is turned)."""
    out = []
    for spec in lever_specs(type(cfg)):
        value = getattr(cfg, spec.field)
        if value == spec.default:
            continue
        word = next((w for w, v in _written_words(spec) if v == value and type(v) is type(value)), None)
        if word is None and not spec.takes_value:
            raise LeverError(f"{type(cfg).__name__}.{spec.field} = {value!r} is not one of {spec.usage}")
        out.append(word if word is not None else _write_value(value, spec) + spec.lever.token)
    return DELIMITER.join(out)


def _written_words(spec: LeverSpec) -> list[tuple[str, Any]]:
    """``spec.words`` as a user would write them (a choice keeps its capitals)."""
    if spec.lever.choices is not None:
        return list(spec.lever.choices.items())
    return [(w if w.startswith("no") else spec.lever.token, v) for w, v in spec.words.items()]


def lever_rows(config: type) -> list[tuple[str, str, str, str]]:
    """(usage, field, default, help) of every lever, for tables."""
    rows = []
    for spec in lever_specs(config):
        default = next((w for w, v in _written_words(spec) if v == spec.default and type(v) is type(spec.default)), None)
        if default is None:
            default = _write_value(spec.default, spec) if spec.takes_value else str(spec.default)
        rows.append((spec.usage, spec.field, default, spec.lever.help))
    return rows


def describe_levers(config: type) -> str:
    """The help text of a config class: one line per lever, with its default and what it changes."""
    rows = lever_rows(config)
    if not rows:
        return "(no levers)"
    wide = max(len(r[0]) for r in rows)
    lines = [f"Levers are joined by '{DELIMITER}'; names ignore case; whole numbers may end in K or M."]
    lines += [f"  {usage:<{wide}}  {help} (default: {default})" for usage, _field, default, help in rows]
    return "\n".join(lines)


def known_fields(config: type[C], values: Mapping[str, Any]) -> C:
    """A config from saved settings, taking the fields this class has and ignoring the rest (an older or a wider
    checkpoint). Lists saved in place of tuples are turned back."""
    out = {}
    for f in dataclasses.fields(config):
        if f.name in values:
            value = values[f.name]
            out[f.name] = tuple(value) if isinstance(value, list) and isinstance(f.default, tuple) else value
    return config(**out)
