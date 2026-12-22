"""Exact coverage certificate of a built ladder: does every rung reach every state the earlier rungs can hand it?

    python scripts/certify_ladder.py --puzzle maltese --ladder-file data/auto/maltese/auto_r7/ladder.json
    python scripts/certify_ladder.py --puzzle skewby_copter_plus_home \
        --ladder-file data/auto/skewby_copter_plus_home/auto_r4_cap64_local/ladder.json
    python scripts/certify_ladder.py --puzzle toy                     # a registered ladder

The argument and what it does not cover are in core/certify.py. Per rung it prints how many states the earlier
rungs can hand it and how many its actions (and bridge words) reach, both exact; the verdict is COMPLETE (every
rung reaches everything it can be handed and every feature at its goal means solved), GAP (some rung cannot reach
part of what it is handed: no network or search can fix that), INCOMPLETE_GOAL (the rungs can all be at their goal
while the puzzle is not solved), BROKEN (an action undoes an earlier rung, or a table disagrees with its actions)
or UNDECIDED (a count did not finish within the search budget). The exit code is 0 for COMPLETE, 1 otherwise.

The report is written as JSON next to the ladder file (certificate.json) or to --out. Networks are not needed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.certify import certify_ladder  # noqa: E402
from core.fingerprint import puzzle_fingerprint  # noqa: E402
from core.groupoid import prepare  # noqa: E402
from core.ladder import Ladder, specs_from_json  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.structure import analyse  # noqa: E402
from puzzles.registry import add_puzzle_arguments, entry_from_args  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_puzzle_arguments(ap)
    ap.add_argument("--ladder", default=None, help="a registered ladder of the puzzle (default: the puzzle's)")
    ap.add_argument("--ladder-file", default=None, help="a ladder specification written by scripts/auto.py (ladder.json)")
    ap.add_argument("--radius", type=int, default=None, help="meet-in-the-middle radius of the build (default: the file's, else 7)")
    ap.add_argument("--cache", default=None, help="ladder cache (default: the registered one, or 'rungs' next to --ladder-file)")
    ap.add_argument("--budget", type=int, default=200_000, help="search steps per setwise question before it is undecided")
    ap.add_argument("--out", default=None, help="JSON report (default: certificate.json next to the ladder file)")
    args = ap.parse_args()

    entry = entry_from_args(args)
    front_dir = (Path(args.ladder_file).parent.parent if args.ladder_file else Path("data") / "auto" / entry.name) / "front"
    _full, puzzle, front = prepare(entry, cache_dir=front_dir, log=lambda msg: print(msg, flush=True))
    model = build_point_model(puzzle)
    if args.ladder_file:
        saved = json.loads(Path(args.ladder_file).read_text())
        if isinstance(saved, list):
            saved = {"specs": saved}
        fp = saved.get("puzzle_fingerprint")
        if fp is not None and fp != puzzle_fingerprint(puzzle):
            ap.error(f"{args.ladder_file} was designed for another puzzle than {entry.title}")
        radius = saved.get("radius") or args.radius or 7
        specs = specs_from_json(saved["specs"])
        cache = Path(args.cache) if args.cache else Path(args.ladder_file).parent / "rungs"
        out = Path(args.out) if args.out else Path(args.ladder_file).parent / "certificate.json"
    else:
        radius = args.radius if args.radius is not None else 7
        ladders = entry.ladders()
        name = args.ladder or entry.default_ladder
        if name not in ladders:
            ap.error(f"{entry.title} has the ladders {sorted(ladders)}; give --ladder-file for an automatic one")
        specs = ladders[name]
        cache = Path(args.cache) if args.cache else entry.cache_dir(name, radius)
        out = Path(args.out) if args.out else Path("runs") / "certificates" / f"{entry.name}_{name}_r{radius}.json"
    ladder = Ladder(model, analyse(model), specs, mitm_radius=radius, log=lambda _msg: None).build(cache_dir=cache)
    if front is not None:
        print(f"{entry.title} has blocked moves: this certifies the ladder of its home-shape puzzle; the shape stage "
              "(core/groupoid.py) reaches every shape by construction (breadth-first search)", flush=True)

    cert = certify_ladder(ladder, node_budget=args.budget, log=lambda msg: print(msg, flush=True))
    print(cert.summary(), flush=True)
    report = {"puzzle": entry.name, "ladder_file": args.ladder_file, "cache": str(cache), **cert.as_json()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"report: {out}", flush=True)
    sys.exit(0 if cert.verdict == "COMPLETE" else 1)


if __name__ == "__main__":
    main()
