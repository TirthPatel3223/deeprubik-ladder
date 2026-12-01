"""One token network trained on many puzzles at once (docs/universal_network.md, Gates D and E).

A *task* is one puzzle as the token network sees it: its ladder (macros and phases), its ``TokenSpec`` and
``TorchPair``, its potential H and its stratified sampler. Every task gets a ``core.token_q.TokenQ``, and they all
share one online network, one target network and one optimiser.

Each update does the following:
- it draws ``puzzles_per_update`` tasks by their weights;
- it makes each one's targets on its own fresh states (core/token_q.py);
- it trains on a mix of all of them, one puzzle per batch: one puzzle per batch keeps the token count and action
  set fixed, so nothing is padded, while the optimiser sees every drawn puzzle in turn.

The target network is shared, so it is refreshed for all tasks at once, by core/whole.py's rule. Losses are in
each puzzle's own cost units (``TorchPair.scale``), so a puzzle with long solutions does not drown the others.

**Task weights** follow the multilingual-pretraining recipe: the task's share of the training states is
proportional to (number of phase actions)^``temperature``. A temperature of 0 is uniform.
``core.token_multi.progress_weights`` reweights by measured progress after each test.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from core.ladder import Ladder, specs_from_json
from core.perm_model import build_point_model
from core.structure import analyse
from core.token_net import TokenNet
from core.token_q import TokenQ, TokenQConfig
from core.tokens import TorchPair, build_token_spec
from core.whole import PhaseSampler, TorchBaseline, WholeConfig, WholePuzzle


@dataclass
class Task:
    """One puzzle for the shared network."""
    name: str
    family: str
    ladder: Ladder
    tp: TorchPair
    baseline: TorchBaseline
    sampler: PhaseSampler
    max_steps: int
    weight: float = 1.0
    record: dict = field(default_factory=dict)


def make_task(name: str, family: str, ladder: Ladder, frames: np.ndarray | None, empty: int | None, device: str,
              rung_costs: tuple[float, ...] | None = None, log: Callable[[str], None] = lambda _m: None,
              axes: dict | None = None) -> Task:
    """A task from a built ladder. With ``rung_costs`` the potential is ``gated``. Without them it is too, when every
    rung is an exact table: each counts its table's mean distance. Otherwise there is no shaping, which is only a
    head start."""
    wp = WholePuzzle(ladder, mask="rung")
    spec = build_token_spec(wp, frames, empty, name=name, axes=axes)
    tp = TorchPair(wp, spec, device)
    if rung_costs is None:
        means = [r.info.get("mean_cost") for r in ladder.rungs]
        rung_costs = tuple(float(m) for m in means) if all(m is not None for m in means) else ()
    cfg = WholeConfig(baseline="gated" if rung_costs else "none", rung_costs=tuple(rung_costs))
    sampler = PhaseSampler(tp, cfg, log)
    sampler.measure_walks()
    d = np.asarray(cfg.depths, dtype=float)
    cfg.phase_weights = tuple((d / d.sum()).tolist())
    baseline = TorchBaseline(cfg.baseline, cfg.rung_costs, tp.tw)
    return Task(name=name, family=family, ladder=ladder, tp=tp, baseline=baseline, sampler=sampler,
                max_steps=int(max(200, 4 * sum(cfg.depths))))


def corpus_task(geometry_file: str | Path, ladder_dir: str | Path, family: str, device: str, radius: int = 7,
                log: Callable[[str], None] = lambda _m: None) -> Task:
    """A corpus puzzle whose ladder ``scripts/auto.py --stop-after build`` has built in ``ladder_dir``."""
    from core.geometry import compile_geometry, load_geometry
    from core.tokens import geometry_axes

    compiled = compile_geometry(load_geometry(geometry_file))
    model = build_point_model(compiled.puzzle)
    structure = analyse(model)
    saved = json.loads((Path(ladder_dir) / "ladder.json").read_text())
    ladder = Ladder(model, structure, specs_from_json(saved["specs"]), mitm_radius=saved.get("radius", radius),
                    log=lambda _m: None).build(cache_dir=Path(ladder_dir) / "rungs")
    return make_task(compiled.geometry.name, family, ladder, compiled.frames, compiled.empty, device, log=log,
                     axes=geometry_axes(compiled.geometry))


def registered_task(name: str, ladder_name: str, device: str, radius: int = 7, rung_costs=None,
                    log: Callable[[str], None] = lambda _m: None) -> Task:
    """A registered puzzle (puzzles/registry.py) with one of its hand-written ladders."""
    from core.tokens import geometry_for
    from puzzles.registry import get_puzzle

    entry = get_puzzle(name)
    model = build_point_model(entry.build())
    ladder = Ladder(model, analyse(model), entry.ladders()[ladder_name], mitm_radius=radius,
                    log=lambda _m: None).build(cache_dir=entry.cache_dir(ladder_name, radius))
    frames, empty, axes = geometry_for(name)
    return make_task(name, name, ladder, frames, empty, device, rung_costs=rung_costs, log=log, axes=axes)


def size_weights(tasks: list[Task], temperature: float) -> None:
    """Weight of each task proportional to (its phases' mean action count) ^ temperature."""
    for t in tasks:
        n = float(np.mean([ids.shape[0] for ids in t.tp.ids]))
        t.weight = n ** temperature


def progress_weights(tasks: list[Task], floor: float = 0.1) -> None:
    """After a test: weight by what is left to learn, (1 - solved share) + the relative excess of the latest
    solution cost over the best seen, with a floor so no task is forgotten."""
    for t in tasks:
        last = t.record.get("last_test")
        if not last:
            continue
        unsolved = 1.0 - last["solved"]
        best = t.record.get("best_cost")
        excess = 0.0 if not best or last.get("mean_cost") is None else max(0.0, last["mean_cost"] / best - 1.0)
        t.weight = max(floor, unsolved + excess)


class MultiTokenQ:
    """One network and its target, trained on many tasks."""

    def __init__(self, net: TokenNet, tasks: list[Task], cfg: TokenQConfig | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        self.net, self.tasks = net, {t.name: t for t in tasks}
        self.cfg = cfg or TokenQConfig()
        self.log = log or (lambda msg: print(msg, flush=True))
        self.target_net = copy.deepcopy(net).eval()
        self.opt = torch.optim.AdamW(net.parameters(), lr=self.cfg.lr, weight_decay=0.01)
        self.q = {t.name: TokenQ(t.tp, net, t.baseline, t.sampler, self.cfg, self.log, target_net=self.target_net,
                                 opt=self.opt) for t in tasks}
        self.update = 0
        self.itr = 0
        self.since_sync = 0
        self.target_updates = 0
        self.history: list[dict] = []

    def start_target_from_online(self) -> None:
        self.target_net.load_state_dict(self.net.state_dict())
        for q in self.q.values():
            q.target_is_zero = False

    def _draw(self, n: int) -> list[str]:
        names = list(self.tasks)
        w = np.array([self.tasks[k].weight for k in names], dtype=float)
        n = min(n, len(names))
        return list(np.random.choice(names, size=n, replace=False, p=w / w.sum()))

    def train(self, max_updates: int, time_limit: float | None = None, puzzles_per_update: int = 4,
              checkpoint: str | Path | None = None, log_every: int = 1) -> None:
        cfg = self.cfg
        t_start = time.time()
        stop_at = self.update + max_updates
        while self.update < stop_at:
            t0 = time.time()
            drawn = self._draw(puzzles_per_update)
            per = max(256, cfg.states_per_update // len(drawn))
            data = {name: self.q[name].targets(self.tasks[name].sampler.sample(per)) for name in drawn}
            t_data = time.time() - t0
            keys = [(name, k) for name in drawn for k in data[name]]
            w = np.array([data[name][k][0].shape[0] for name, k in keys], dtype=float)
            self.net.train()
            loss_sum, last, by_task = 0.0, 0.0, {name: [] for name in drawn}
            for _ in range(cfg.itrs_per_update):
                name, k = keys[int(np.random.choice(len(keys), p=w / w.sum()))]
                q_task, tp = self.q[name], self.tasks[name].tp
                par, pos, y, y_v = data[name][k]
                b = max(16, min(cfg.batch, cfg.batch_children // tp.ids[k].shape[0]))
                idx = torch.randint(0, par.shape[0], (b,), device=tp.device)
                q, r = q_task.online.q_values(par[idx], k, grad=True)
                h = q_task.online.potential(par[idx])
                sc = tp.scale
                loss = (F.smooth_l1_loss(q.gather(1, pos[idx]) / sc, y[idx] / sc)
                        + F.smooth_l1_loss(r / sc, (y_v[idx] - h) / sc))
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip)
                self.opt.step()
                last = float(loss.detach())
                loss_sum += last
                by_task[name].append(last)
                self.itr += 1
            self.update += 1
            self.since_sync += 1
            synced = False
            recent = np.mean([np.mean(v) for v in by_task.values() if v]) if any(by_task.values()) else last
            if recent < cfg.loss_thresh or self.since_sync >= cfg.force_sync:
                self.start_target_from_online()
                self.target_updates += 1
                self.since_sync = 0
                synced = True
            row = dict(update=self.update, itr=self.itr, loss=loss_sum / cfg.itrs_per_update, drawn=drawn,
                       task_loss={k: float(np.mean(v)) for k, v in by_task.items() if v}, synced=synced,
                       seconds=time.time() - t0, data_seconds=t_data)
            self.history.append(row)
            if self.update % log_every == 0:
                self.log(f"    update {self.update:5d}  loss {row['loss']:.4f}  sync {self.target_updates:4d}"
                         f"{'*' if synced else ' '}  data {t_data:5.1f}s  total {row['seconds']:5.1f}s  "
                         + " ".join(f"{k} {v:.3f}" for k, v in row["task_loss"].items()))
            if checkpoint is not None and self.update % 5 == 0:
                self.save(checkpoint)
            if time_limit is not None and time.time() - t_start > time_limit:
                break
        if checkpoint is not None:
            self.save(checkpoint)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"net": self.net.state_dict(), "target": self.target_net.state_dict(), "opt": self.opt.state_dict(),
                    "net_config": asdict(self.net.cfg), "cfg": asdict(self.cfg), "update": self.update, "itr": self.itr,
                    "since_sync": self.since_sync, "target_updates": self.target_updates,
                    "tasks": {n: {"family": t.family, "weight": t.weight, "fingerprint": self.q[n].fingerprint(),
                                  "record": t.record} for n, t in self.tasks.items()},
                    "history": self.history[-2000:]}, tmp)
        tmp.replace(path)

    def load(self, path: str | Path, strict_tasks: bool = False) -> "MultiTokenQ":
        """Network, target and optimiser from a checkpoint. Tasks not in it start fresh (a new puzzle); with
        ``strict_tasks`` every task must match the one it was trained as."""
        data = torch.load(Path(path), map_location=next(self.net.parameters()).device, weights_only=False)
        self.net.load_state_dict(data["net"])
        self.target_net.load_state_dict(data["target"])
        self.opt.load_state_dict(data["opt"])
        self.update, self.itr = data["update"], data["itr"]
        self.since_sync, self.target_updates = data["since_sync"], data["target_updates"]
        self.history = data.get("history", [])
        for name, info in data.get("tasks", {}).items():
            if name in self.tasks:
                if info["fingerprint"] != self.q[name].fingerprint():
                    raise ValueError(f"task {name} was trained with another ladder or token spec")
                self.tasks[name].record = info.get("record", {})
            elif strict_tasks:
                raise ValueError(f"the checkpoint has task {name}, which is not given")
        for q in self.q.values():
            q.target_is_zero = False
        return self
