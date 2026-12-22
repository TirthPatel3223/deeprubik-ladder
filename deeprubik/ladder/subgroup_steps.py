"""Measuring every step of a subgroup lattice at once, on all processor cores (rule 6, ``deeprubik.ladder.subgroup_chain``).

The search for the best chain checks steps one after another, and on a big cube a check takes half a minute. Here all the steps a
learned rung could take are measured in parallel and kept where the search looks for them, so that it then answers at once. Steps
that are the same up to a turn of the whole puzzle are measured once.
"""
from __future__ import annotations

import itertools
import json
import multiprocessing
import time
from collections.abc import Callable
from pathlib import Path

from deeprubik.algebra.perm_model import PointModel
from deeprubik.algebra.structure import analyse
from deeprubik.ladder.subgroup_chain import Lattice, StepChecker, VisibleCounter, build_lattice, size_bits, subgroup_sizes

Vector = tuple[int, ...]
SAVE_EVERY = 10

_checker: StepChecker | None = None                       # of a worker process


def _key(a: Vector, b: Vector) -> str:
    return ",".join(map(str, a)) + ">" + ",".join(map(str, b))


def _start_worker(model: PointModel, basis: str, sizes_file: Path) -> None:
    global _checker
    lattice, counter = build_lattice(model, analyse(model).orbit_of_point, basis), VisibleCounter(model)
    sizes = subgroup_sizes(lattice, counter, cache=sizes_file, log=lambda _m: None)
    _checker = StepChecker(lattice, counter, sizes, None, log=lambda _m: None)


def _measure(step: tuple[Vector, Vector]) -> tuple[str, dict]:
    assert _checker is not None
    _checker.factor(*step)
    key = _key(*step)
    return key, _checker.cache[key]


def axis_symmetries(lattice: Lattice, bits: dict[Vector, float]) -> list[Callable[[Vector], Vector]]:
    """The permutations of the puzzle's axes that leave every subgroup's size as it is; only the identity when some do not, or
    when the axes have different kinds of layers."""
    cell_of = {(lattice.classes[cell[0]].kind, lattice.classes[cell[0]].axis): i for i, cell in enumerate(lattice.cells)}
    axes, kinds = sorted({a for _, a in cell_of}), {k for k, _ in cell_of}

    def permuted(to: tuple[int, ...]) -> Callable[[Vector], Vector]:
        source = {cell_of[(kind, axes[to[axes.index(axis)]])]: i for (kind, axis), i in cell_of.items()}
        return lambda v: tuple(v[source[i]] for i in range(len(v)))

    if all((k, a) in cell_of for k in kinds for a in axes):
        every = [permuted(to) for to in itertools.permutations(range(len(axes)))]
        if all(abs(bits[turn(v)] - bits[v]) < 1e-9 for v in bits for turn in every):
            return every
    return [lambda v: v]


def measure_steps(model: PointModel, folder: str | Path, basis: str = "moves", max_learned_bits: float = 64.0,
                  workers: int | None = None, log: Callable[[str], None] = print) -> dict[str, dict]:
    """Measure the hidden factor of every step of at most ``max_learned_bits``, into ``subgroup.steps.json`` of the run folder
    that ``python -m deeprubik auto`` then designs the ladder in. What is measured already is not measured again."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sizes_file, steps_file = folder / "subgroup.sizes.json", folder / "subgroup.steps.json"
    lattice = build_lattice(model, analyse(model).orbit_of_point, basis)
    sizes = subgroup_sizes(lattice, VisibleCounter(model), cache=sizes_file, log=log)
    bits = size_bits(sizes)
    distinct: dict[bytes, Vector] = {}                                  # one vector per set of generators
    for v in sorted(sizes, key=sum):
        distinct.setdefault(b"".join(sorted(g.tobytes() for g in lattice.generators(v))), v)
    nodes = sorted(distinct.values())
    turns = axis_symmetries(lattice, bits)
    steps = {min((turn(a), turn(b)) for turn in turns) for a in nodes for b in nodes
             if a != b and lattice.leq(a, b) and 1e-9 < bits[a] - bits[b] <= max_learned_bits + 1e-9}
    known: dict[str, dict] = json.loads(steps_file.read_text()) if steps_file.exists() else {}
    todo = [step for step in sorted(steps) if _key(*step) not in known]
    workers = workers or max(1, multiprocessing.cpu_count() - 2)
    log(f"{len(nodes)} subgroups, {len(steps)} steps ({len(turns)} symmetries of the axes used), {len(todo)} to measure with "
        f"{workers} processes")
    began = time.time()
    if todo:
        with multiprocessing.get_context("spawn").Pool(workers, _start_worker, (model, basis, sizes_file)) as pool:
            for done, (key, entry) in enumerate(pool.imap_unordered(_measure, todo), 1):
                known[key] = entry
                if done % SAVE_EVERY == 0 or done == len(todo):
                    steps_file.write_text(json.dumps(known, indent=0))
                    exact = sum(e["colourings"] == e["cosets"] for e in known.values())
                    log(f"  {done}/{len(todo)} measured, {exact} exact ({time.time() - began:.0f} s)")
    for a, b in steps:                                                  # the chain search looks for a step in any orientation
        for turn in turns:
            known.setdefault(_key(turn(a), turn(b)), known[_key(a, b)])
    steps_file.write_text(json.dumps(known, indent=0))
    return known
