"""Measure the hidden factor of every step of a subgroup lattice in parallel (rule 6, core/subgroup_chain.py).

    python scripts/check_subgroup_steps.py --geometry data/corpus/pg/pg_5x5x5.json --out data/corpus/designs/pg_5x5x5_exact

Reads <out>.sizes.json (every subgroup measured, as design_subgroup_chain.py writes it) and adds to <out>.steps.json
every step within the learned-rung cap, one per axis permutation class when the puzzle's axes are interchangeable
(checked on the sizes). Then ``design_subgroup_chain.py --exact`` finds its chain from the cache without waiting.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_W: dict = {}


def _init(geometry: str, basis: str, sizes_path: str) -> None:
    from core.perm_model import build_point_model
    from core.puzzle_io import load_geometry_puzzle
    from core.structure import analyse
    from core.subgroup_chain import StepChecker, VisibleCounter, build_lattice, subgroup_sizes

    model = build_point_model(load_geometry_puzzle(geometry))
    lat = build_lattice(model, analyse(model).orbit_of_point, basis)
    counter = VisibleCounter(model)
    sizes = subgroup_sizes(lat, counter, cache=Path(sizes_path), log=lambda _m: None)
    _W["checker"] = StepChecker(lat, counter, sizes, None, log=lambda _m: None)


def _check(pair):
    a, b = pair
    chk = _W["checker"]
    chk.factor(a, b)
    key = ",".join(map(str, a)) + ">" + ",".join(map(str, b))
    return key, chk.cache[key]


def main() -> None:
    from core.perm_model import build_point_model
    from core.puzzle_io import load_geometry_puzzle
    from core.structure import analyse
    from core.subgroup_chain import _bits, build_lattice

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--basis", choices=["moves", "slices"], default="moves")
    ap.add_argument("--max-learned-bits", type=float, default=64.0)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    args = ap.parse_args()
    out = Path(args.out)
    sizes_path = out.with_suffix(".sizes.json")
    steps_path = out.with_suffix(".steps.json")
    model = build_point_model(load_geometry_puzzle(args.geometry))
    lat = build_lattice(model, analyse(model).orbit_of_point, args.basis)
    raw = json.loads(sizes_path.read_text())
    sizes = {tuple(int(x) for x in k.split(",")): v for k, v in raw.items()}
    bits = {v: _bits({"labelled": int(e["labelled"]), "visible": None if e["visible"] is None else int(e["visible"])})
            for v, e in sizes.items()}
    # one vector per generator set
    by_group: dict[bytes, tuple] = {}
    for v in sorted(sizes, key=sum):
        by_group.setdefault(b"".join(sorted(g.tobytes() for g in lat.generators(v))), v)
    nodes = sorted(set(by_group.values()))
    # axis permutations (cells are (kind, axis)); used only if every subgroup's size is invariant
    cell_of = {(lat.classes[c[0]].kind, lat.classes[c[0]].axis): i for i, c in enumerate(lat.cells)}
    axes = sorted({a for _, a in cell_of})
    kinds = sorted({k for k, _ in cell_of})
    sigmas = [list(range(len(axes)))]
    if all((k, a) in cell_of for k in kinds for a in axes):
        def perm(v, s):
            o = list(v)
            for (k, a), ci in cell_of.items():
                o[cell_of[(k, axes[s[axes.index(a)]])]] = v[ci]
            return tuple(o)
        cand = [list(s) for s in itertools.permutations(range(len(axes)))]
        if all(abs(bits[perm(v, s)] - bits[v]) < 1e-9 for v in sizes for s in cand):
            sigmas = cand
    else:
        def perm(v, s):
            return v
    print(f"{len(nodes)} distinct subgroups; axis symmetry {'used' if len(sigmas) > 1 else 'not used'}", flush=True)
    pairs = set()
    for a in nodes:
        for b in nodes:
            if a != b and lat.leq(a, b) and 1e-9 < bits[a] - bits[b] <= args.max_learned_bits + 1e-9:
                pairs.add(min((perm(a, s), perm(b, s)) for s in sigmas))
    cache = json.loads(steps_path.read_text()) if steps_path.exists() else {}
    todo = [p for p in sorted(pairs) if ",".join(map(str, p[0])) + ">" + ",".join(map(str, p[1])) not in cache]
    print(f"{len(pairs)} steps up to symmetry, {len(todo)} to measure with {args.workers} workers", flush=True)
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init, initargs=(args.geometry, args.basis, str(sizes_path))) as pool:
        for k, (key, entry) in enumerate(pool.imap_unordered(_check, todo, chunksize=1), 1):
            cache[key] = entry
            if k % 10 == 0 or k == len(todo):
                steps_path.write_text(json.dumps(cache, indent=0))
                exact = sum(1 for e in cache.values() if e["colourings"] == e["cosets"])
                print(f"  {k}/{len(todo)} measured, {exact} exact steps in the cache ({time.time() - t0:.0f} s)", flush=True)
    # every symmetric image gets the same entry, so the chain search finds it under any orientation
    for a, b in pairs:
        key = ",".join(map(str, a)) + ">" + ",".join(map(str, b))
        for s in sigmas:
            k2 = ",".join(map(str, perm(a, s))) + ">" + ",".join(map(str, perm(b, s)))
            cache.setdefault(k2, cache[key])
    steps_path.write_text(json.dumps(cache, indent=0))
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
