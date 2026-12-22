"""A registry of components of one kind, built from strings such as ``resnet_fc.512H_2B``.

Every kind of component (networks, searches, updaters, trainers, ...) has one ``Factory`` in ``deeprubik.factories``.
A component registers itself under a name together with the dataclass of its levers (``deeprubik.base.levers``)::

    @nnet_factory.register("resnet_fc", ResnetConfig, "fully connected residual network")
    class ResnetFC(nn.Module): ...

A user then writes ``name`` or ``name.levers``: ``nnet_factory.parse("resnet_fc.512H_2B")`` gives the name and the
filled-in config, and ``deeprubik info nnet`` prints what is registered. The idea and the ``name.args`` form are
DeepXube's (MIT licence, https://github.com/forestagostinelli/deepxube).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from deeprubik.base.levers import LeverError, describe_levers, format_levers, parse_levers

T = TypeVar("T")


@dataclass(frozen=True)
class Entry(Generic[T]):
    """One registered component: what to build, the dataclass of its levers, and a line saying what it is."""
    name: str
    build: Callable[..., T]
    config: type
    summary: str


def split_name(text: str) -> tuple[str, str]:
    """``"name.levers"`` -> ``("name", "levers")``. Only the first dot separates: lever values may contain dots."""
    name, _dot, levers = text.partition(".")
    return name, levers


class Factory(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, Entry[T]] = {}

    def register(self, name: str, config: type, summary: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Decorator: register a class (or a function) that is called as ``build(config, ...)``."""
        def add(build: Callable[..., T]) -> Callable[..., T]:
            if name in self._entries:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._entries[name] = Entry(name, build, config, summary)
            return build
        return add

    def __iter__(self) -> Iterator[Entry[T]]:
        return iter(self._entries.values())

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    @property
    def names(self) -> list[str]:
        return list(self._entries)

    def entry(self, name: str) -> Entry[T]:
        if name not in self._entries:
            raise LeverError(f"unknown {self.kind} {name!r}; known: {', '.join(sorted(self._entries)) or 'none'}")
        return self._entries[name]

    def parse(self, text: str, base: Any = None) -> tuple[str, Any]:
        """``"name.levers"`` -> (name, config). ``base`` replaces the config class's defaults."""
        name, levers = split_name(text)
        entry = self.entry(name)
        try:
            return name, parse_levers(entry.config, levers, base)
        except LeverError as error:
            raise LeverError(f"{self.kind} {text!r}: {error}") from None

    def build(self, text: str, *args: Any, **kwargs: Any) -> T:
        """The component a string describes, called with its config and then the given arguments."""
        name, cfg = self.parse(text)
        return self._entries[name].build(cfg, *args, **kwargs)

    def format(self, name: str, cfg: Any) -> str:
        """The string that ``parse`` turns back into ``cfg``."""
        self.entry(name)
        levers = format_levers(cfg)
        return f"{name}.{levers}" if levers else name

    def help(self, name: str | None = None) -> str:
        """What is registered, or the levers of one component."""
        if name is not None:
            entry = self.entry(name)
            return f"{entry.name}: {entry.summary}\n{describe_levers(entry.config)}"
        wide = max((len(n) for n in self._entries), default=0)
        return "\n".join(f"  {e.name:<{wide}}  {e.summary}" for e in self)
