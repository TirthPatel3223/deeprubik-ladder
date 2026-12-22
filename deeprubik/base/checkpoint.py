"""Writing and reading checkpoints: whole or not at all, so an interrupted save never costs a trained network."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: str | Path, data: dict[str, Any]) -> None:
    """Write to a temporary file beside ``path``, then put it in place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=device, weights_only=False)


def retire(path: Path, stamp: str | None) -> Path:
    """Move a file out of the way (``<name>.stale-<stamp>-<time>``) instead of deleting it."""
    base = f"{path.name}.stale-{stamp or 'unstamped'}-{time.strftime('%Y%m%d%H%M%S')}"
    target, k = path.with_name(base), 0
    while target.exists():
        k += 1
        target = path.with_name(f"{base}-{k}")
    path.rename(target)
    return target
