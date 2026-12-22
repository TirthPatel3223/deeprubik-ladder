"""The training loop, once, for every network in the package.

    repeat
        states and targets from the updater                          (deeprubik.base.updater)
        ``itrs_per_update`` steps of Adam on batches of them
        copy the network into its target copy when the loss is low enough, or it has not been for a while
        log, test, save

It is DeepXube's loop (MIT licence, https://github.com/forestagostinelli/deepxube, ``Train.update_step``) with
everything on one GPU. The target copy is what the updater bootstraps from; it returns 0 until its first refresh.

Every run can be stopped without losing its network: at a time limit, by creating the pause file, or with Ctrl+C, the
loop saves before it returns.
"""
from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from deeprubik.base.levers import lever
from deeprubik.base.updater import Updater

Log = Callable[[str], None]


def print_log(message: str) -> None:
    print(message, flush=True)


@dataclass
class TrainerConfig:
    """How a network is fitted to the data its updater makes."""
    batch_size: int = lever(8192, "bs", "training examples per step")
    itrs_per_update: int = lever(100, "it", "training steps per update; more reuses each update's data longer")
    max_updates: int = lever(100, "mu", "updates to train for, when no time is given")
    lr: float = lever(1e-3, "lr", "learning rate at the start")
    lr_schedule: str = lever("decay", "sched", "how the learning rate falls: by dec every step, along a half cosine to "
                             "min over the run, or not at all",
                             choices={"decay": "decay", "cosine": "cosine", "flat": "flat"})
    lr_decay: float = lever(0.99995, "dec", "factor on the learning rate per step (schedule decay)")
    lr_min: float = lever(0.05, "min", "share of the learning rate left at the end of the run (schedule cosine)")
    loss_thresh: float = lever(0.06, "lt", "refresh the target copy when the loss is below this; lower waits for a better "
                                           "fit before bootstrapping from it")
    sync_on: str = lever("last", "on", "which loss that is: the last step's, or the update's mean, steadier when batches come "
                                       "from different puzzles", choices={"onLast": "last", "onMean": "mean"})
    force_sync: int = lever(2, "fs", "... or after this many updates without a refresh; higher is steadier and slower")
    target_tau: float = lever(0.0, "tau", "after the first refresh, let the target copy follow the network as a running "
                                          "average with this rate instead of being replaced; 0 is off")
    grad_clip: float = lever(0.0, "clip", "largest gradient norm of a step; 0 is no limit")
    weight_decay: float = lever(0.0, "wd", "decoupled weight decay (AdamW); 0 is plain Adam")
    amp: bool = lever(True, "amp", "16-bit arithmetic on the GPU: faster, slightly rounded values")
    test_states: int = lever(500, "ts", "walk states the network is tested on by greedy rollout")
    test_every: int = lever(5, "te", "updates between two tests; 0 tests only after the last update")
    checkpoint_every: int = lever(5, "ck", "updates between two saves")
    seed: int = lever(0, "seed", "seed of the network's first weights and of the training data")


class TrainState:
    """A network being trained: its target copy, its optimiser, its clock and its history."""

    def __init__(self, net: nn.Module, cfg: TrainerConfig) -> None:
        self.net = net
        self.target = copy.deepcopy(net).eval()
        self.target_is_zero = True
        fused = next(net.parameters()).is_cuda            # one kernel per step for all parameters: 1.15-1.5x faster
        make = torch.optim.AdamW if cfg.weight_decay > 0 else torch.optim.Adam
        extra = {"weight_decay": cfg.weight_decay} if cfg.weight_decay > 0 else {}
        self.opt = make(net.parameters(), lr=cfg.lr, fused=fused, **extra)
        self.itr = 0
        self.update = 0
        self.target_updates = 0
        self.target_version = 0                           # changes whenever the target copy does
        self.since_sync = 0
        self.trained_seconds = 0.0
        self.history: list[dict] = []

    def refresh_target(self) -> None:
        self.start_target()
        self.target_updates += 1
        self.since_sync = 0

    def start_target(self) -> None:
        """Bootstrap from the network as it is now (a pretrained or a distilled one) from the first update on."""
        self.target.load_state_dict(self.net.state_dict())
        self.target_is_zero = False
        self.target_version += 1

    @torch.no_grad()
    def follow(self, tau: float) -> None:
        """target += tau * (net - target), for the weights and the batch-norm statistics."""
        self.target_version += 1
        for t, o in zip(self.target.parameters(), self.net.parameters()):
            t.lerp_(o, tau)
        for t, o in zip(self.target.buffers(), self.net.buffers()):
            if t.dtype.is_floating_point:
                t.lerp_(o, tau)
            else:
                t.copy_(o)

    def state_dict(self) -> dict[str, Any]:
        return {"net": self.net.state_dict(), "target": self.target.state_dict(), "opt": self.opt.state_dict(),
                "itr": self.itr, "update": self.update, "target_updates": self.target_updates,
                "since_sync": self.since_sync, "target_is_zero": self.target_is_zero, "history": self.history,
                "trained_seconds": self.trained_seconds}

    def load_state_dict(self, data: Mapping[str, Any]) -> None:
        """Also reads the older files that kept only the network (then training goes on with a fresh optimiser) or
        counted steps and rounds under other names."""
        self.net.load_state_dict(data["net"])
        self.target.load_state_dict(data.get("target", data["net"]))
        self.target_version += 1
        self.target_is_zero = data.get("target_is_zero", False)
        if "opt" in data:
            self.opt.load_state_dict(data["opt"])
        self.itr = int(data.get("itr", data.get("steps", 0)))
        self.history = list(data.get("history", []))
        self.update = int(data.get("update", len(self.history)))
        self.target_updates = int(data.get("target_updates", 0))
        self.since_sync = int(data.get("since_sync", 0))
        self.trained_seconds = float(data.get("trained_seconds", 0.0))


@dataclass
class Stop:
    """When training ends: after ``updates`` more updates, ``minutes`` more minutes, or when a file appears. When this is one
    round of a longer run, ``run_minutes`` is the length of the whole run, which the cosine learning rate falls along."""
    updates: int | None = None
    minutes: float | None = None
    pause_file: str | Path | None = None
    run_minutes: float | None = None


class Trainer:
    def __init__(self, state: TrainState, updater: Updater, cfg: TrainerConfig, log: Log | None = None) -> None:
        self.state, self.updater, self.cfg = state, updater, cfg
        self.log = log or print_log
        self.device = next(state.net.parameters()).device

    def train(self, stop: Stop | None = None, save: Callable[[], None] | None = None,
              test: Callable[[], dict] | None = None, snapshots: Mapping[int, Callable[[], None]] | None = None) -> None:
        """Train until ``stop`` says so. ``save`` writes the checkpoint, ``test`` returns numbers for the log every
        ``test_every`` updates, and ``snapshots`` maps an update count to a function that keeps that network."""
        cfg, state = self.cfg, self.state
        stop = stop or Stop()
        if stop.updates is None and stop.minutes is None:
            stop = replace(stop, updates=max(0, cfg.max_updates - state.update))
        last_update = None if stop.updates is None else state.update + stop.updates
        began, seconds_before, update_before = time.time(), state.trained_seconds, state.update
        budget = None if stop.minutes is None else 60.0 * stop.minutes
        try:
            while last_update is None or state.update < last_update:
                state.trained_seconds = seconds_before + (time.time() - began)
                if stop.pause_file is not None and Path(stop.pause_file).exists():
                    self.log(f"    pause file found: stopping after {state.update} updates")
                    break
                if stop.run_minutes is not None:
                    done = state.trained_seconds / (60 * stop.run_minutes)
                elif budget is not None:
                    done = (time.time() - began) / budget if budget > 0 else 1.0
                else:
                    done = (state.update - update_before) / max(1, stop.updates or 1)
                row = self._one_update(min(1.0, done))
                final = last_update is not None and state.update == last_update
                if test is not None and (final or cfg.test_every > 0 and state.update % cfg.test_every == 0):
                    row.update(test())
                state.history.append(row)
                self.log("    " + describe(row))
                state.trained_seconds = seconds_before + (time.time() - began)
                if save is not None and (state.update % cfg.checkpoint_every == 0):
                    save()
                if snapshots and state.update in snapshots:
                    snapshots[state.update]()
                if budget is not None and time.time() - began > budget:
                    self.log(f"    stopped at the time limit after {state.update} updates")
                    break
        finally:                                              # also on Ctrl+C or an error: the network is kept
            state.trained_seconds = seconds_before + (time.time() - began)
            if save is not None:
                save()

    def _one_update(self, done: float) -> dict:
        cfg, state = self.cfg, self.state
        t0 = time.time()
        data = self.updater.new_data(state.update, state.trained_seconds)
        t_data = time.time() - t0
        mean_loss, fit, parts = self._fit(data.batches, done)
        state.update += 1
        state.since_sync += 1
        synced = False
        if cfg.target_tau > 0 and not state.target_is_zero:
            state.since_sync = 0                              # the average follows every step: no copies after the first
        elif fit < cfg.loss_thresh or state.since_sync >= cfg.force_sync:
            state.refresh_target()
            synced = True
        return dict(update=state.update, itr=state.itr, loss=mean_loss, **parts, target_mean=float(data.targets.mean()),
                    target_max=float(data.targets.max()), synced=synced, target_updates=state.target_updates,
                    data_seconds=t_data, seconds=time.time() - t0, minutes=round(state.trained_seconds / 60, 2),
                    **data.stats)

    def _fit(self, batches: Any, done: float) -> tuple[float, float, dict[str, float]]:
        """``itrs_per_update`` steps. Returns the mean loss, the loss that ``sync_on`` names, and the mean of each named part
        over the steps that had it."""
        cfg, state, net = self.cfg, self.state, self.state.net
        net.train()
        # the losses are summed on the GPU and read once: reading one every step makes the CPU wait for the GPU, which
        # leaves a small network's GPU idle most of the time
        total: torch.Tensor | None = None
        fit_sum: torch.Tensor | None = None
        parts: dict[str, torch.Tensor] = {}
        counts: dict[str, int] = {}
        for _ in range(cfg.itrs_per_update):
            batch = batches.draw(cfg.batch_size)
            for group in state.opt.param_groups:
                group["lr"] = self.learning_rate(done)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.amp and self.device.type == "cuda"):
                loss = self.updater.loss(batch)
            state.opt.zero_grad(set_to_none=True)
            loss.total.backward()
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            state.opt.step()
            if cfg.target_tau > 0 and not state.target_is_zero:
                state.follow(cfg.target_tau)
            now = loss.total.detach()
            fit = now if loss.fit is None else loss.fit.detach()
            total = now.clone() if total is None else total + now
            fit_sum = fit.clone() if fit_sum is None else fit_sum + fit
            for name, value in loss.parts.items():
                parts[name] = parts.get(name, 0.0) + value.detach()
                counts[name] = counts.get(name, 0) + 1
            state.itr += 1
        assert total is not None and fit_sum is not None, "itrs_per_update must be at least 1"
        n = cfg.itrs_per_update
        return (float(total) / n, float(fit) if cfg.sync_on == "last" else float(fit_sum) / n,
                {name: float(value) / counts[name] for name, value in parts.items()})

    def learning_rate(self, done: float) -> float:
        """The learning rate now; ``done`` is the share of this run that is over."""
        cfg = self.cfg
        if cfg.lr_schedule == "decay":
            return cfg.lr * cfg.lr_decay ** self.state.itr
        return cfg.lr * cosine_factor(done, cfg.lr_min) if cfg.lr_schedule == "cosine" else cfg.lr


def cosine_factor(done: float, floor: float) -> float:
    """1 at ``done`` 0, falling along a half cosine to ``floor`` at ``done`` 1 and after."""
    done = min(max(done, 0.0), 1.0)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * done))


_SHOWN = ("update", "loss", "target_mean", "target_max", "synced", "target_updates", "data_seconds", "seconds", "minutes",
          "itr")


def describe(row: Mapping[str, Any]) -> str:
    """One log line for a row of the history: the usual columns, then whatever else the update reported."""
    line = (f"update {row['update']:4d}  loss {row['loss']:.4f}  target mean {row['target_mean']:6.2f} max "
            f"{row['target_max']:6.1f}  sync {row['target_updates']:3d}{'*' if row['synced'] else ' '}  "
            f"data {row['data_seconds']:4.1f}s  total {row['seconds']:4.1f}s")
    extra = [f"{k.replace('_', ' ')} {v:.3g}" if isinstance(v, float) else f"{k.replace('_', ' ')} {v}"
             for k, v in row.items() if k not in _SHOWN]
    return line + ("  " + "  ".join(extra) if extra else "")
