"""Comparing networks of one rung on the same states, near the goal and far from it.

A network that solves deep scrambles can still value some states far too low, and then waste moves there. So besides the rung's
states after deep scrambles this takes those after short ones, and *probes*: states with few pieces wrong that are yet far from
solved, found on the narrow searches of the first network given. For every network it reports its values, and the cost of a narrow
and a wide search from each state. The reference cost of a state is the cheapest solution that any of the networks found, an upper
bound on the true one.
"""
from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deeprubik.base.levers import lever
from deeprubik.base.search import SearchSchedule, SearchTimeout
from deeprubik.base.trainer import Log, print_log
from deeprubik.heuristics import Heuristic
from deeprubik.ladder.acceptance import AcceptanceConfig, deep_scrambles
from deeprubik.ladder.ladder import Ladder

SHORT = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)             # lengths drawn, three scrambles each; the first ones are not used


@dataclass
class CompareConfig:
    """Which states the networks are compared on, and how they search."""
    deep: int = lever(16, "n", "states after deep scrambles")
    deep_seed: int = lever(1, "seed", "of those scrambles")
    short_seed: int = lever(20261216, "sseed", "of the short scrambles")
    shortest: int = lever(10, "short", "fewest moves of a short scramble; there are three of 10, 12, 15 and 20 moves each")
    few: int = lever(11, "few", "a probe has at most this many slots wrong")
    narrow: int = lever(256, "nB", "beam that shows where the values are wrong")
    wide: int = lever(4096, "B", "beam the solver uses")
    weight: float = lever(0.3, "wt", "weight on the cost so far")
    narrow_seconds: float = lever(60.0, "nsec", "longest a narrow search may take")
    wide_seconds: float = lever(90.0, "sec", "longest a wide search may take")


@dataclass
class RungStates:
    starts: torch.Tensor
    start_names: list[str]
    probes: torch.Tensor
    probe_names: list[str]


def short_scrambles(inverse: Sequence[int], cfg: CompareConfig) -> list[tuple[str, list[int]]]:
    """Random moves of which none undoes the one before."""
    rng = np.random.default_rng(cfg.short_seed)
    out = []
    for n in SHORT:
        for copy in range(3):
            moves: list[int] = []
            while len(moves) < n:
                m = int(rng.integers(0, len(inverse)))
                if not moves or m != int(inverse[moves[-1]]):
                    moves.append(m)
            if n >= cfg.shortest:
                out.append((f"short {n}-{copy}", moves))
    return out


def search(network: Heuristic, start: torch.Tensor, width: int, weight: float, seconds: float, few: int) -> dict[str, Any]:
    """One beam: its cost, its steps, and how many of them were in states with ``few`` or fewer slots wrong."""
    began = time.time()
    env = network.env
    start = start.to(env.device)
    try:
        found = network.search.once(network, start, network.max_steps, width, weight, began + seconds)
    except SearchTimeout:
        found = None
    if found is None:
        return {"cost": None, "seconds": round(time.time() - began, 1)}
    path = [start[None]]
    for action in found.moves:
        path.append(env.step(path[-1], torch.tensor([action], device=env.device)))
    states = torch.cat(path)
    wrong = (states != env.goal_batch(1)).sum(1)
    return {"cost": float(found.cost), "steps": len(found.moves), "few_steps": int(((wrong > 0) & (wrong <= few)).sum()),
            "seconds": round(time.time() - began, 1), "states": states.cpu(), "wrong": wrong.cpu()}


def compare_states(ladder: Ladder, index: int, first: Heuristic, cfg: CompareConfig, path: Path, log: Log) -> RungStates:
    """The states, made once and kept in ``path``: the rung's own after the ladder solved the rungs before it, and the probes."""
    if path.exists():
        return RungStates(**torch.load(path, weights_only=False))
    puzzle, quotient = ladder.model.puzzle, ladder.rungs[index].quotient
    deep = deep_scrambles(AcceptanceConfig(n_states=cfg.deep, seed=cfg.deep_seed), puzzle)
    named = short_scrambles(puzzle.inverse, cfg) + [(f"deep {i}", moves) for i, (_depth, moves) in enumerate(deep)]
    starts, names = [], []
    for name, moves in named:
        labels = ladder.structure.decode(puzzle.apply_word(puzzle.goal, moves))
        labels, _pieces, _costs = ladder.descend(labels, upto=index, schedule=SearchSchedule.standard())
        state = np.asarray(quotient.project(labels))
        if (state != quotient.goal).any():
            starts.append(torch.as_tensor(state, dtype=torch.uint8))
            names.append(name)
    if not starts:
        raise ValueError(f"every scramble has rung {ladder.rungs[index].spec.name} solved: there is nothing to compare on")
    probes, probe_names = [], []
    for name, start in zip(names, starts):
        found = search(first, start, cfg.narrow, cfg.weight, cfg.narrow_seconds, cfg.few)
        if found["cost"] is None or found["steps"] <= 40:
            continue
        near = torch.nonzero((found["wrong"] > 0) & (found["wrong"] <= cfg.few)).reshape(-1)
        for k in np.linspace(len(near) // 4, len(near) - 1, 3).astype(int) if len(near) >= 3 else []:
            probes.append(found["states"][near[k]])
            probe_names.append(f"{name} step {int(near[k])}")
    made = RungStates(torch.stack(starts), names, torch.stack(probes) if probes else torch.empty((0, quotient.n_slots),
                                                                                                 dtype=torch.uint8), probe_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vars(made), path)
    log(f"made {len(names)} states and {len(probe_names)} probes, kept in {path}")
    return made


def compare_networks(ladder: Ladder, index: int, networks: Mapping[str, Heuristic], folder: str | Path,
                     cfg: CompareConfig | None = None, log: Log = print_log) -> dict[str, Any]:
    """The report, also written to ``compare.json`` in ``folder`` after every network. The first network makes the probes."""
    cfg, folder = cfg or CompareConfig(), Path(folder)
    states = compare_states(ladder, index, next(iter(networks.values())), cfg, folder / "compare_states.pt", log)
    report: dict[str, Any] = {"rung": ladder.rungs[index].spec.name, "config": vars(cfg), "starts": states.start_names,
                              "probes": states.probe_names, "networks": {}}
    for name, network in networks.items():
        began = time.time()

        def beams(rows: torch.Tensor, width: int, seconds: float, network: Heuristic = network) -> list[dict]:
            found = [search(network, row, width, cfg.weight, seconds, cfg.few) for row in rows]
            return [{k: v for k, v in f.items() if k not in ("states", "wrong")} for f in found]

        report["networks"][name] = {
            "updates": network.update, "trained_minutes": round(network.state.trained_seconds / 60, 1),
            "start_values": _values(network, states.starts), "probe_values": _values(network, states.probes),
            "narrow": beams(states.starts, cfg.narrow, cfg.narrow_seconds),
            "wide": beams(states.starts, cfg.wide, cfg.wide_seconds),
            "probe_wide": beams(states.probes, cfg.wide, cfg.wide_seconds)}
        log(f"{name}: compared in {time.time() - began:.0f} s")
        report["start_costs"] = _cheapest(report, ("narrow", "wide"), len(states.start_names))
        report["probe_costs"] = _cheapest(report, ("probe_wide",), len(states.probe_names))
        (folder / "compare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def _values(network: Heuristic, states: torch.Tensor) -> list[float]:
    return network.value(states.to(network.env.device)).cpu().tolist() if len(states) else []


def _cheapest(report: dict, searches: Sequence[str], n: int) -> list[float | None]:
    costs = [[row[kind][i]["cost"] for row in report["networks"].values() for kind in searches] for i in range(n)]
    return [min((c for c in found if c is not None), default=None) for found in costs]


def _median(values: Sequence[float | None]) -> str:
    known = [v for v in values if v is not None]
    return f"{np.median(known):.1f}" if known else "-"


def describe(report: dict) -> str:
    """The medians as a table for a person."""
    rows = [["network", "updates", "value", "value/cost", "narrow", "near-goal steps", "wide", "probe value", "value/cost",
             "wide"]]
    for name, r in report["networks"].items():
        found = [f for f in r["narrow"] if f["cost"] is not None]
        near = np.mean([f["few_steps"] / max(1, f["steps"]) for f in found]) if found else 0.0

        def ratio(values: Sequence[float], costs: Sequence[float | None]) -> str:
            known = [v / c for v, c in zip(values, costs) if c]
            return f"{np.median(known):.2f}" if known else "-"

        rows.append([name, str(r["updates"]), _median(r["start_values"]), ratio(r["start_values"], report["start_costs"]),
                     _median([f["cost"] for f in r["narrow"]]), f"{near:.0%}", _median([f["cost"] for f in r["wide"]]),
                     _median(r["probe_values"]), ratio(r["probe_values"], report["probe_costs"]),
                     _median([f["cost"] for f in r["probe_wide"]])])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.rjust(w) if i else cell.ljust(w) for i, (cell, w) in enumerate(zip(row, widths)))
                     for row in rows)
