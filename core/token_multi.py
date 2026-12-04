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


# -- distillation tasks: one V network, many puzzles, each labelled by its own teacher ---------------------------
#
# The multi-puzzle test (docs/universal_network.md; plan of 2026-11-30). Every training puzzle goes through
# ``build_distil_task``, so every one is seen exactly as the network that solved the Maltese saw it:
#   - piece tokens (core/pieces.py), never sticker tokens;
#   - every position with a 3D frame (centre + normal), every rigid move with its axis (per-generator flag);
#   - the goal only through equality, no puzzle id;
#   - V_T from the puzzle's own teacher (core/ladder_teacher.py for ladders, an exact table, or a whole-puzzle
#     network), the potential H and the phases as training and search scaffolding only.

STUDENT_CONFIG = dict(d=192, layers=4, heads=8, ff_mult=4, d_effect=32, hidden=128, home=False, generators=True,
                      dec_layers=0, pieces=True)
"""The Maltese network's config (data/universal/probe/maltese/pieces_vonly_192x4_382min_w1024.json). A larger joint
network may change d, layers and heads only."""


@dataclass
class DistilTask:
    """One puzzle for the V-only multi-puzzle distillation (scripts/distil_multi.py)."""
    name: str
    family: str
    tp: TorchPair
    teacher: Callable[[torch.Tensor], torch.Tensor]      # paired states -> V_T
    teacher_kind: str
    baseline: TorchBaseline
    sampler: PhaseSampler
    cfg: object                                            # its WholeConfig: walks, phase weights, potential
    max_steps: int
    time_limit: float                                      # seconds per test state
    metric: str
    cases: Callable[[int, int], list]                      # (seed, n) -> visible test states
    check: Callable[[np.ndarray, list[int]], int]          # (visible state, actions) -> length; raises if unsolved
    weight: float = 1.0
    record: dict = field(default_factory=dict)
    teacher_fingerprint: str | None = None                 # what its test report must name (core/teacher_check.py)


def _ladder_teacher(ladder, tp, teacher_config, log):
    """V_T and its WholeConfig exactly as scripts/probe_qhead.py --teacher ladder builds them."""
    from core.ladder_teacher import LadderTeacher
    from core.whole import WholeConfig, WholeValue

    record = None
    if teacher_config:
        cfg = WholeValue.read_config(teacher_config)
        rec_path = Path(teacher_config).with_name(Path(teacher_config).stem.removesuffix(".best") + ".train.json")
        record = json.loads(rec_path.read_text()) if rec_path.exists() else None
        t_sampler = PhaseSampler(tp.tw, cfg, log)
    else:
        cfg = WholeConfig(baseline="smooth")
        t_sampler = PhaseSampler(tp.tw, cfg, log)
        t_sampler.measure_walks()
        d = np.asarray(cfg.depths, dtype=float)
        cfg.phase_weights = tuple((d / d.sum()).tolist())
    lt = LadderTeacher(ladder, tp.tw, t_sampler, log=log)
    if record is not None:
        lt.set_mixed(record["teacher"]["mixed"])
    cfg.rung_costs = tuple(round(m, 3) for m in lt.mixed)
    if cfg.baseline == "smooth" and not cfg.mixed_unsolved:
        cfg.mixed_unsolved = tuple(t_sampler.mixed_unsolved(k) for k in range(tp.K))
    s_slots = tp.n_slots
    return (lambda states: lt.value(states[:, :s_slots])), cfg, lt


def _plain_teacher_config(tp, log, cfg=None):
    """Walks and phase weights for a teacher that is not a ladder (an exact table, a whole-puzzle network)."""
    from core.whole import WholeConfig

    cfg = cfg or WholeConfig(baseline="none")
    if not cfg.depths or not cfg.mix_walks:
        PhaseSampler(tp.tw, cfg, log).measure_walks()
    if not cfg.phase_weights:
        d = np.asarray(cfg.depths, dtype=float)
        cfg.phase_weights = tuple((d / d.sum()).tolist())
    return cfg


def build_distil_task(name: str, family: str, puzzle, ladder: Ladder, frames: np.ndarray, axes: dict | None,
                      empty: int | None, device: str, teacher="ladder", teacher_config: str | None = None,
                      legality=None, notation=None, cases=None, check=None, time_limit: float | None = None,
                      teacher_fingerprint: str | None = None,
                      log: Callable[[str], None] = lambda _m: None) -> DistilTask:
    """The one builder (module comment above). ``teacher`` is "ladder" (core/ladder_teacher.py, with
    ``teacher_config`` a distil_whole.py checkpoint whose walks and teacher means to reuse), or an object with a
    ``value(whole_states)`` method and optionally a ``cfg`` (an exact table, a whole-puzzle network)."""
    from core.acceptance import AcceptanceConfig, deep_scrambles, solve_time_limit
    from core.pieces import build_piece_spec

    if frames is None:
        raise ValueError(f"{name}: every training puzzle needs 3D frames (one representation for all)")
    wp = WholePuzzle(ladder, mask="rung")
    wp.legality = legality
    spec = build_token_spec(wp, frames, empty, name=name, axes=axes)
    tp = TorchPair(wp, spec, device, pieces=build_piece_spec(wp, frames, axes))
    if isinstance(teacher, str):
        if teacher != "ladder":
            raise ValueError(f"unknown teacher {teacher!r}")
        teacher_fn, cfg, _lt = _ladder_teacher(ladder, tp, teacher_config, log)
        kind = "ladder"
        teacher_fingerprint = ladder.fingerprint()
    else:
        s_slots = tp.n_slots
        teacher_fn = (lambda states, t=teacher: t.value(states[:, :s_slots]))
        cfg = _plain_teacher_config(tp, log, getattr(teacher, "cfg", None))
        kind = type(teacher).__name__
    baseline = TorchBaseline(cfg.baseline, cfg.rung_costs, tp.tw, cfg.mixed_unsolved)
    sampler = PhaseSampler(tp, cfg, lambda _m: None)
    max_steps = int(max(200, 4 * sum(cfg.depths)))
    if notation is None:
        from core.notation import PlainNotation

        notation = PlainNotation(ladder.alg)
    metric = notation.metrics[0][0]
    if cases is None:
        def cases(seed: int, n: int) -> list:
            return [puzzle.apply_word(puzzle.goal, moves)
                    for _d, moves in deep_scrambles(AcceptanceConfig(n_states=n, seed=seed), puzzle.num_moves)]
    if check is None:
        def check(vis: np.ndarray, acts: list[int]) -> int:
            word = ladder.alg.simplify(ladder.alg.concat(*[wp.actions.words[a] for a in acts]))
            if not np.array_equal(puzzle.apply_word(vis, list(word)), puzzle.goal):
                raise AssertionError(f"{name}: a solution does not reach the goal on the simulator")
            return int(notation.lengths(word)[metric])
    return DistilTask(name=name, family=family, tp=tp, teacher=teacher_fn, teacher_kind=kind, baseline=baseline,
                      sampler=sampler, cfg=cfg, max_steps=max_steps,
                      time_limit=time_limit if time_limit is not None else solve_time_limit(puzzle), metric=metric,
                      cases=cases, check=check, teacher_fingerprint=teacher_fingerprint)


def _build_ladder(model, specs, radius: int, cache_dir: Path) -> Ladder:
    return Ladder(model, analyse(model), specs, mitm_radius=radius, log=lambda _m: None).build(cache_dir=cache_dir)


def registry_distil_task(name: str, device: str, family: str, ladder_name: str = "learned", radius: int = 7,
                         teacher_config: str | None = None, log: Callable[[str], None] = lambda _m: None) -> DistilTask:
    """A registered puzzle with its 3D model (Maltese, Tangram Extreme, original Tangram) and a registered ladder."""
    from core.tokens import geometry_for
    from puzzles.registry import get_puzzle

    entry = get_puzzle(name)
    puzzle = entry.build()
    model = build_point_model(puzzle)
    ladder = _build_ladder(model, entry.ladders()[ladder_name], radius, entry.cache_dir(ladder_name, radius))
    frames, empty, axes = geometry_for(entry.name)
    return build_distil_task(name, family, puzzle, ladder, frames, axes, empty, device, teacher="ladder",
                             teacher_config=teacher_config, notation=entry.notation(ladder.alg), log=log)


def _saved_specs(run_dir: Path):
    saved = json.loads((run_dir / "ladder.json").read_text())
    return specs_from_json(saved["specs"]), int(saved.get("radius", 7))


def corpus_distil_task(name: str, device: str, family: str, root: str | Path = "data/corpus",
                       log: Callable[[str], None] = lambda _m: None) -> DistilTask:
    """A cubing.js corpus puzzle (data/corpus/pg/<name>.json, after core/goal_lock.py) with the ladder that
    scripts/auto.py built and trained in data/corpus/ladders/<name>."""
    from core.geometry import compile_geometry, load_geometry
    from core.tokens import geometry_axes

    root = Path(root)
    compiled = compile_geometry(load_geometry(root / "pg" / f"{name}.json"))
    model = build_point_model(compiled.puzzle)
    run = root / "ladders" / name
    specs, radius = _saved_specs(run)
    ladder = _build_ladder(model, specs, radius, run / "rungs")
    return build_distil_task(name, family, compiled.puzzle, ladder, compiled.frames, geometry_axes(compiled.geometry),
                             compiled.empty, device, teacher="ladder", log=log)


def tables_distil_task(name: str, tables: str | Path, run_dir: str | Path, device: str, family: str,
                       log: Callable[[str], None] = lambda _m: None) -> DistilTask:
    """A puzzle exported as gather tables with its 3D frames (David's Gear Cube: puzzles/davids_gear/tables.json)
    and the ladder scripts/auto.py built for it."""
    from core.puzzle_io import load_tables
    from core.tokens import geometry_for

    puzzle, _added = load_tables(tables)
    model = build_point_model(puzzle)
    specs, radius = _saved_specs(Path(run_dir))
    ladder = _build_ladder(model, specs, radius, Path(run_dir) / "rungs")
    frames, empty, axes = geometry_for(puzzle.name)
    return build_distil_task(name, family, puzzle, ladder, frames, axes, empty, device, teacher="ladder", log=log)


def tile_distil_task(n: int, device: str, family: str = "tiles", teacher_path: str | Path | None = None,
                     log: Callable[[str], None] = lambda _m: None) -> DistilTask:
    """An n x n sliding puzzle (puzzles/tiles.py). Teacher: the exact table (n = 3) or a whole-puzzle network
    trained with the legality rule (scripts/train_tile_teacher.py)."""
    from core.whole import WholeValue
    from puzzles import tiles

    puzzle, gap, model, ladder, wp0 = tiles.build_whole(n)
    if teacher_path is None:
        teacher = tiles.TableTeacher(wp0, device)
    else:
        teacher = WholeValue.from_checkpoint(wp0, teacher_path, device=device, log=lambda _m: None)

    def cases(seed: int, k: int) -> list:
        return tiles.scrambles(puzzle, gap, k, seed=seed)

    def check(vis: np.ndarray, acts: list[int]) -> int:
        word = [int(wp0.actions.words[a][0]) for a in acts]
        if not np.array_equal(tiles.replay(puzzle, gap, vis, word), puzzle.goal):
            raise AssertionError(f"tiles {n}x{n}: a solution does not reach the goal")
        return len(word)

    return build_distil_task(f"tiles_{n * n - 1}", family, puzzle, ladder, tiles.frames(n), {}, None, device,
                             teacher=teacher, legality=wp0.legality, cases=cases, check=check,
                             teacher_fingerprint=tiles.teacher_fingerprint(teacher), log=log)
