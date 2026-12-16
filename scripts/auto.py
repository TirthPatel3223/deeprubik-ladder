"""From a puzzle to a certified solver in one command: design, build, train and accept its ladder.

    python scripts/auto.py --tables my_puzzle.npz                      # any puzzle, ladder designed automatically
    python scripts/auto.py --geometry my_puzzle.json                   # ... or from its 3D model
    python scripts/auto.py --puzzle tangram_extreme                    # a registered puzzle, automatic ladder
    python scripts/auto.py --puzzle maltese --ladder learned           # a registered puzzle, its hand-written ladder

Everything is written to --out (default data/auto/<puzzle>/<ladder>_r<radius>/): ladder.json (the rungs),
rungs/ (macros, tables, networks and training records), acceptance.json, report.md, run.json and auto.log.
Every stage resumes, so the same command continues an interrupted run. The stages and the rules that replace
the hand-made decisions are in core/auto.py, core/autotrain.py and core/acceptance.py.

Exit code 0 when the acceptance test passes (PASS or PASS_SLOW), 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import AcceptanceConfig  # noqa: E402
from core.auto import AutoConfig, run_auto  # noqa: E402
from core.autotrain import AutoTrainConfig  # noqa: E402
from core.davi import add_target_arguments, target_arguments  # noqa: E402
from puzzles.registry import add_puzzle_arguments, entry_from_args  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_puzzle_arguments(ap)
    ap.add_argument("--ladder", default="auto",
                    help="'auto' (designed from the move tables), 'subgroup' (rule 6: a chain of move-restricted "
                         "subgroups, core/subgroup_chain.py) or a registered ladder")
    ap.add_argument("--subgroup-basis", choices=("moves", "slices"), default="moves",
                    help="rule 6: the lattice's generators (default: the primitive moves)")
    ap.add_argument("--out", default=None, help="output directory (default data/auto/<puzzle>/<ladder>_r<radius>)")
    ap.add_argument("--radius", type=int, default=7, help="meet-in-the-middle radius of the build")
    ap.add_argument("--propose-radius", type=int, default=6, help="meet-in-the-middle radius of the ladder design")
    ap.add_argument("--max-single-move-bits", type=float, default=None,
                    help="design rule 5: largest learned rung solved with single moves, in log2 cosets (default: no cap)")
    ap.add_argument("--max-macro-rung-bits", type=float, default=None,
                    help="design rule 5: largest learned rung solved with macros, in log2 cosets (default: no cap)")
    ap.add_argument("--max-rung-mixing", type=int, default=None,
                    help="design rule 5: most random actions a learned rung's walks may need to mix (default: no cap)")
    ap.add_argument("--min-rung-mixing", type=int, default=None,
                    help="design rule 7: a learned rung's macros are the cheapest whose walks still mix in this many "
                         "random actions (7 or more; default: the cheapest macros, however scrambling)")
    t, a = AutoTrainConfig(), AcceptanceConfig()
    ap.add_argument("--rung-minutes", type=float, default=t.max_minutes, help="training cap per learned rung")
    ap.add_argument("--round-minutes", type=float, default=t.round_minutes, help="training between two tests")
    ap.add_argument("--test-states", type=int, default=t.test_states, help="test states per learned rung")
    add_target_arguments(ap)
    ap.add_argument("--repair-rounds", type=int, default=AutoConfig.repair_rounds)
    ap.add_argument("--accept-n", type=int, default=a.n_states)
    ap.add_argument("--accept-seed", type=int, default=a.seed, help="seed of the acceptance scrambles")
    ap.add_argument("--accept-time-limit", type=float, default=a.time_limit,
                    help="seconds per acceptance state (default: 60 s scaled by the puzzle's size)")
    ap.add_argument("--accept-extended-time-limit", type=float, default=a.extended_time_limit,
                    help="seconds per state of the second pass (default: 300 s scaled)")
    ap.add_argument("--stop-after", choices=("build",), default=None,
                    help="'build': design and build the ladder, train nothing (corpus preparation)")
    args = ap.parse_args()

    entry = entry_from_args(args, default="maltese")
    cfg = AutoConfig(ladder=args.ladder, subgroup_basis=args.subgroup_basis, radius=args.radius, propose_radius=args.propose_radius,
                     max_single_move_bits=args.max_single_move_bits, max_macro_rung_bits=args.max_macro_rung_bits,
                     max_rung_mixing=args.max_rung_mixing, min_rung_mixing=args.min_rung_mixing,
                     repair_rounds=args.repair_rounds, stop_after=args.stop_after,
                     train=replace(t, max_minutes=args.rung_minutes, round_minutes=args.round_minutes,
                                   test_states=args.test_states, **target_arguments(args)),
                     accept=replace(a, n_states=args.accept_n, seed=args.accept_seed, time_limit=args.accept_time_limit,
                                    extended_time_limit=args.accept_extended_time_limit))
    summary = run_auto(entry, args.out, cfg)
    sys.exit(0 if summary.get("verdict") in ("PASS", "PASS_SLOW", "BUILT") else 1)


if __name__ == "__main__":
    main()
