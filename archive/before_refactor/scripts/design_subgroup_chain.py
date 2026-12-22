"""Design a subgroup-chain ladder only (rule 6, core/subgroup_chain.py): no build, no training. For review.

    python scripts/design_subgroup_chain.py --geometry data/corpus/pg/pg_3x3x3.json --out data/corpus/designs/pg_3x3x3_chain

Writes <out>.log (the move classes, every subgroup's exact visible size, the best chains) and <out>.sizes.json (the
size cache: a rerun skips the subgroups already measured).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.perm_model import build_point_model  # noqa: E402
from core.puzzle_io import load_geometry_puzzle  # noqa: E402
from core.structure import analyse  # noqa: E402
from core.subgroup_chain import (SizeCache, StepChecker, VisibleCounter, best_chains, build_lattice,  # noqa: E402
                                 describe_chain, exact_chain, lazy_chain, subgroup_sizes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-learned-bits", type=float, default=64.0)
    ap.add_argument("--table-budget", type=int, default=10_000_000)
    ap.add_argument("--basis", choices=["moves", "slices"], default="slices",
                    help="lattice generators: the primitive moves, or each axis's single layers (default)")
    ap.add_argument("--exact", action="store_true",
                    help="only steps whose goal colouring is exact (hidden factor 1); checks cached in <out>.steps.json")
    ap.add_argument("--objective", default="tables", choices=["tables", "rungs", "cost"])
    ap.add_argument("--lazy", action="store_true",
                    help="measure only the subgroups the search visits (for lattices too large to measure whole)")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)
        out.with_suffix(".log").write_text("\n".join(lines) + "\n")

    t0 = time.time()
    model = build_point_model(load_geometry_puzzle(args.geometry))
    structure = analyse(model)
    log(structure.describe())
    lat = build_lattice(model, structure.orbit_of_point, args.basis)
    log(f"{len(lat.classes)} move classes, {len(lat.cells)} cells, {math.prod(len(lv) for lv in lat.levels):,} subgroups")
    for ci, cell in enumerate(lat.cells):
        c0 = lat.classes[cell[0]]
        names = [model.word_str(lat.classes[c].word) for c in cell]
        log(f"  cell {ci}: axis {c0.axis} kind {c0.kind}, order {c0.order}, levels {lat.levels[ci]}, "
            f"signature {c0.signature}: {names}")
    counter = VisibleCounter(model)
    log(f"look-alike points: {len(counter.look_points)}; group: labelled 2^{math.log2(counter.group_order):.2f}")
    if args.lazy:
        cache = SizeCache(lat, counter, out.with_suffix(".sizes.json"), log=log)
        log(f"axis symmetry: {'used' if cache.check_axis_symmetry() else 'not used'}")
        chain = lazy_chain(lat, cache, max_learned_bits=args.max_learned_bits, table_bits=math.log2(args.table_budget),
                           log=log)
        if chain is None:
            log("no chain meets the caps")
        else:
            log(f"\nlazy chain (learned rungs <= 2^{args.max_learned_bits:g}, tables <= {args.table_budget:,}):")
            log(describe_chain(lat, chain))
            log("exact recount of the chain's subgroups (deterministic Schreier-Sims):")
            for v in [chain[0].upper] + [s.lower for s in chain]:
                r = counter.count(lat.generators(v), exact=True)
                vis = r["visible"]
                log(f"  {lat.describe(v)}: visible 2^{math.log2(vis) if vis and vis > 1 else 0:.2f} ({r['how']}), "
                    f"randomised said 2^{cache.bits(v):.2f}")
        log(f"designed in {time.time() - t0:.0f} s")
        return
    sizes = subgroup_sizes(lat, counter, cache=out.with_suffix(".sizes.json"), log=log)
    if args.exact:
        checker = StepChecker(lat, counter, sizes, out.with_suffix(".steps.json"), log=log)
        chain = exact_chain(lat, sizes, checker, objective=args.objective, max_learned_bits=args.max_learned_bits,
                            table_bits=math.log2(args.table_budget), log=log)
        log(f"\nbest exact chain, objective '{args.objective}' (every step of hidden factor 1):")
        log(describe_chain(lat, chain) if chain else "none")
        log(f"designed in {time.time() - t0:.0f} s")
        return
    chains = best_chains(lat, sizes, max_learned_bits=args.max_learned_bits,
                         table_bits=math.log2(args.table_budget))
    log(f"\nbest chains (learned rungs <= 2^{args.max_learned_bits:g}, tables <= {args.table_budget:,}):")
    for name, ch in chains.items():
        log(f"objective '{name}' (fewest {'learned rungs' if name == 'tables' else name} first):")
        log(describe_chain(lat, ch))
    if not chains:
        log("no chain meets the caps")
    log(f"designed in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
