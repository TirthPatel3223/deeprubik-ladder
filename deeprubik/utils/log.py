"""Logging to the screen and to a file at once."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path


def tee(path: str | Path, log: Callable[[str], None] | None = None) -> Callable[[str], None]:
    """A log function that also appends every message to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    echo = log or (lambda message: print(message, flush=True))

    def both(message: str) -> None:
        echo(message)
        with path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")
    return both
