"""Trained networks for one environment, and reading them back from their files."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from deeprubik.base.checkpoint import load_checkpoint
from deeprubik.base.env import Env
from deeprubik.heuristics.base import Heuristic
from deeprubik.heuristics.qv import RungQV
from deeprubik.heuristics.value import RungValue

__all__ = ["Heuristic", "RungQV", "RungValue", "load_heuristic"]

_KINDS = {"rung_value/2": RungValue, "rung_qv/2": RungQV, "qrung/1": RungQV, "masked_qrung/1": RungQV}


def load_heuristic(env: Env, source: str | Path | Mapping[str, Any]) -> Heuristic:
    """The heuristic in a checkpoint (a path, or the data read from it), whichever kind it is. Files without a kind are
    value networks (from before the refactor of 2026-12-21)."""
    data = source if isinstance(source, Mapping) else load_checkpoint(source)
    kind = data.get("kind", RungValue.kind)
    if kind not in _KINDS:
        raise ValueError(f"a {kind!r} checkpoint does not hold a rung's network")
    return _KINDS[kind].from_data(env, data)
