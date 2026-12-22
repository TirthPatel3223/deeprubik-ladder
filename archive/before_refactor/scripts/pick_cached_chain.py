"""Rule 6 when the A* chain search is too slow: pick the best chain among the exact steps already checked.

    python scripts/pick_cached_chain.py --engine DIR --out data/auto/<id>/subgroup_r7 [--max-learned-bits 64] [--write]

Reads <out>/subgroup.sizes.json and <out>/subgroup.steps.json (written by ``scripts/auto.py --ladder subgroup``), checks
every step from the smallest groups reached so far to each smaller group (these checks are cheap), then runs a
shortest path over the exact steps with the A* search's objective (fewest learned rungs, then rungs, then predicted
cost). With --write the chain goes to <out>/ladder.json, which ``scripts/auto.py --ladder subgroup`` then resumes from.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.auto import _save_design  # noqa: E402
from core.engine_io import load_engine  # noqa: E402
from core.fingerprint import puzzle_fingerprint  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.structure import analyse  # noqa: E402
from core.subgroup_chain import (StepChecker, VisibleCounter, _make_step, build_lattice, chain_specs,  # noqa: E402
                                 describe_chain, size_bits)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-learned-bits", type=float, default=64.0)
    ap.add_argument("--table-budget", type=int, default=10_000_000)
    ap.add_argument("--extend-below-bits", type=float, default=80.0,
                    help="check every step from reached groups of at most this many bits to each smaller group")
    ap.add_argument("--objective", choices=("tables", "rungs"), default="tables",
                    help="tables: fewest learned rungs, then rungs, then cost (the A* search's); rungs: fewest rungs first")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    loaded = load_engine(args.engine)
    model = build_point_model(loaded.puzzle)
    structure = analyse(model)
    lat = build_lattice(model, structure.orbit_of_point, "moves")
    raw = json.loads((out / "subgroup.sizes.json").read_text())
    sizes = {tuple(map(int, k.split(","))): v for k, v in raw.items()}
    bits = size_bits(sizes)
    checker = StepChecker(lat, VisibleCounter(model), sizes, out / "subgroup.steps.json")
    table_bits = math.log2(args.table_budget)

    def exact_edges() -> dict:
        edges: dict = {}
        for key, e in checker.cache.items():
            if e["colourings"] != "0" and int(e["colourings"]) == int(e["cosets"]):
                a, b = (tuple(map(int, s.split(","))) for s in key.split(">"))
                edges.setdefault(a, []).append(b)
        return edges

    # groups reached from the top through exact steps
    edges = exact_edges()
    reached, todo = {lat.top}, [lat.top]
    while todo:
        a = todo.pop()
        for b in edges.get(a, []):
            if b not in reached:
                reached.add(b)
                todo.append(b)
    # extend: from every small reached group, check the steps to each smaller group (one representative per group)
    small = sorted([v for v in reached if bits[v] <= args.extend_below_bits], key=lambda v: -bits[v])
    frontier = list(small)
    seen = set(frontier)
    while frontier:
        a = frontier.pop()
        for b in sizes:
            if not lat.leq(a, b) or _make_step(lat, bits, a, b, args.max_learned_bits, table_bits) is None:
                continue
            if checker.factor(a, b) <= 1 + 1e-9 and b not in seen:
                seen.add(b)
                frontier.append(b)
    edges = exact_edges()

    bottom = min(sizes, key=lambda v: bits[v])
    def key(t: tuple) -> tuple:                          # t = (learned rungs, rungs, predicted cost)
        return (t[1], t[0], t[2]) if args.objective == "rungs" else t

    best: dict = {lat.top: ((0, 0, 0.0), [])}
    heap = [(key((0, 0, 0.0)), 0, lat.top)]
    tie = 1
    while heap:
        k, _, a = heapq.heappop(heap)
        tot = best[a][0]
        if key(tot) < k:
            continue
        for b in edges.get(a, []):
            s = _make_step(lat, bits, a, b, args.max_learned_bits, table_bits)
            if s is None:
                continue
            nt = (tot[0] + (s.mode == "learned"), tot[1] + 1, tot[2] + s.predicted_cost)
            if b not in best or key(nt) < key(best[b][0]):
                best[b] = (nt, best[a][1] + [s])
                heapq.heappush(heap, (key(nt), tie, b))
                tie += 1
    if bottom not in best:
        raise SystemExit("no chain of checked exact steps reaches the solved state")
    tot, chain = best[bottom]
    print(f"chain: {tot[0]} learned rungs, {tot[1]} rungs, predicted cost {tot[2]:.1f}")
    print(describe_chain(lat, chain))
    if args.write:
        specs = chain_specs(lat, chain, checker.look_groups, structure)
        entry_name = loaded.header["name"]

        class _E:
            name = entry_name
        _save_design(out / "ladder.json", _E, puzzle_fingerprint(model.puzzle), "subgroup", 7, specs)
        print(f"wrote {out / 'ladder.json'}")


if __name__ == "__main__":
    main()
