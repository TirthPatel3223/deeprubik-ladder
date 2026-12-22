"""The registries: one ``Factory`` per kind of component.

Components register themselves where they are defined. ``load_components`` imports them all, so that the command line can
list and build any of them by name; library code imports what it uses directly.
"""
from __future__ import annotations

import importlib
from typing import Any

from deeprubik.base.factory import Factory

nnet_factory: Factory[Any] = Factory("network")
search_factory: Factory[Any] = Factory("search")
updater_factory: Factory[Any] = Factory("updater")
goal_factory: Factory[Any] = Factory("goal")

FACTORIES: dict[str, Factory[Any]] = {
    "nnet": nnet_factory, "search": search_factory, "updater": updater_factory,
    "goal": goal_factory,
}

_COMPONENTS = ("deeprubik.nnets.resnet_fc", "deeprubik.pathfinding.searches", "deeprubik.updaters.value",
               "deeprubik.updaters.qv", "deeprubik.ladder.landing", "deeprubik.whole.search", "deeprubik.whole.value",
               "deeprubik.tokens.net", "deeprubik.tokens.qlearning")


def load_components() -> dict[str, Factory[Any]]:
    """Import every module that registers a component, and return the registries by name."""
    for module in _COMPONENTS:
        importlib.import_module(module)
    return FACTORIES
