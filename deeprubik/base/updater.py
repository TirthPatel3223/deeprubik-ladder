"""Updaters make the data a network is trained on; trainers fit the network to it.

An updater answers "which states, with which targets?" once per update, and "how wrong is the network on this batch?"
once per training step. Everything else (learning rate, target copies, stopping, checkpoints, logs) is the trainer's
and is the same for every network (``deeprubik.base.trainer``). The split is DeepXube's.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol

import torch


class BatchSource(Protocol):
    def draw(self, size: int) -> tuple:
        """A random batch of about ``size`` training examples."""


@dataclass
class TrainingData:
    """One update's data: batches to draw from, its targets (for the log) and anything worth reporting."""
    batches: BatchSource
    targets: torch.Tensor
    stats: dict[str, float] = field(default_factory=dict)


@dataclass
class Loss:
    """What to minimise, and named parts of it for the log. ``fit`` is the part that says how well the targets are fitted, on
    which the target copy's refresh is decided; None is the total."""
    total: torch.Tensor
    parts: dict[str, torch.Tensor] = field(default_factory=dict)
    fit: torch.Tensor | None = None


class Updater(ABC):
    @abstractmethod
    def new_data(self, update: int, trained_seconds: float) -> TrainingData:
        """The training data of update number ``update``; ``trained_seconds`` is the training time so far."""

    @abstractmethod
    def loss(self, batch: tuple) -> Loss:
        """The network's loss on one batch, in units of the mean action cost."""

    def state_dict(self) -> dict:
        """What a checkpoint must keep for training to go on where it stopped."""
        return {}

    def load_state_dict(self, data: dict) -> None:  # noqa: B027  (most updaters keep nothing)
        """Inverse of ``state_dict``; missing keys are left as they are."""
