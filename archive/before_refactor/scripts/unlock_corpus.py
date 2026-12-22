"""Apply the goal-locking rule (core/goal_lock.py) to exported corpus puzzles.

    python scripts/unlock_corpus.py                       # the multi-puzzle test's corpus puzzles
    python scripts/unlock_corpus.py --names pg_3x3x3,pg_megaminx

tools/pg_export/export.mjs locks the piece farthest from the centre on every puzzle. This keeps that lock only where
the moves could otherwise turn the whole puzzle (a cut through the centre, or a larger group without it), and
otherwise rewrites data/corpus/pg/<name>.json with each cut's side away from the centre, keeping the exporter's
version as <name>.locked.json. A built ladder of a rewritten puzzle no longer matches it and is reported.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.goal_lock import choose_lock  # noqa: E402

DEFAULT = ("pg_2x2x2,pg_3x3x3,pg_5x5x5,pg_skewb,pg_pyraminx,pg_helicopter,pg_little_chop,pg_pentultimate,"
           "pg_4x4x4,pg_6x6x6")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", default=DEFAULT)
    ap.add_argument("--src", default="data/corpus/pg")
    ap.add_argument("--ladders", default="data/corpus/ladders")
    ap.add_argument("--manifest", default="data/corpus/manifest.json")
    args = ap.parse_args()
    src = Path(args.src)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    rows = {r["name"]: r for r in manifest["puzzles"]} if manifest else {}
    for name in [n for n in args.names.split(",") if n]:
        path = src / f"{name}.json"
        locked_path = src / f"{name}.locked.json"
        # always decide from the exporter's version, so running this twice changes nothing
        data = json.loads((locked_path if locked_path.exists() else path).read_text())
        chosen, report = choose_lock(data, log=print)
        if report["lock"] == "none" and chosen is not data:
            if not locked_path.exists():
                locked_path.write_text(path.read_text())
            path.write_text(json.dumps(chosen))
            if (Path(args.ladders) / name).exists():
                print(f"  NOTE: {Path(args.ladders) / name} was built for the locked version; rebuild it")
        if name in rows:
            rows[name]["goal_lock"] = {k: v for k, v in report.items() if k != "through_centre"}
    if manifest:
        manifest_path.write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
