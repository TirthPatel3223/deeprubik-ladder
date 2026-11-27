"""Give corpus puzzles their ladders, without training anything (docs/universal_network.md, Gate C).

    python scripts/prepare_corpus.py --per-family 3 --max-positions 150

From the manifest of scripts/build_corpus.py, this takes the unique puzzles that compiled. It goes smallest first,
taking at most ``--per-family`` per family and only puzzles of at most ``--max-positions`` positions. For each it
runs the one-command driver with ``stop_after="build"``: the ladder is designed, its macros harvested and its exact
tables built, and nothing is trained.

The ladder goes to ``--ladders/NAME``. That is what ``core.token_multi.corpus_task`` (and so scripts/train_multi.py
``--corpus``) reads. A puzzle whose design or build fails is recorded with the reason and left out. The status of
every puzzle is written to ``--ladders/status.json``; a puzzle already built is not built again.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.auto import AutoConfig, run_auto  # noqa: E402
from core.puzzle_io import load_geometry_puzzle  # noqa: E402
from puzzles.registry import file_entry  # noqa: E402


def select(manifest: dict, per_family: int, max_positions: int, names: list[str] | None,
           min_log10: float = 4.0) -> list[dict]:
    rows = [r for r in manifest["puzzles"] if r.get("ok") and "duplicate_of" not in r]
    if names:
        return [r for r in rows if r["name"] in names]
    rows = [r for r in rows if r["positions"] <= max_positions
            and (r.get("log10_order") is None or r["log10_order"] >= min_log10)]   # no trivially small groups
    rows.sort(key=lambda r: (r["positions"], r["moves"], r["name"]))
    taken: dict[str, int] = defaultdict(int)
    out = []
    for r in rows:
        if taken[r["family"]] < per_family:
            taken[r["family"]] += 1
            out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/corpus/manifest.json")
    ap.add_argument("--src", default="data/corpus/pg")
    ap.add_argument("--ladders", default="data/corpus/ladders")
    ap.add_argument("--per-family", type=int, default=3)
    ap.add_argument("--max-positions", type=int, default=150)
    ap.add_argument("--names", default="", help="comma-separated puzzle names instead of the selection rule")
    ap.add_argument("--min-log10", type=float, default=4.0, help="skip puzzles with fewer than 10^this states (when known)")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--propose-radius", type=int, default=6)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    chosen = select(manifest, args.per_family, args.max_positions, [x for x in args.names.split(",") if x] or None,
                    args.min_log10)
    status_path = Path(args.ladders) / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    print(f"{len(chosen)} puzzles: " + ", ".join(f"{r['name']} ({r['family']}, {r['positions']})" for r in chosen), flush=True)
    for r in chosen:
        name = r["name"]
        if status.get(name, {}).get("verdict") == "BUILT":
            continue
        t0 = time.time()
        out = Path(args.ladders) / name
        try:
            entry = file_entry(load_geometry_puzzle(Path(args.src) / r["file"]), title=r.get("title"))
            summary = run_auto(entry, out, AutoConfig(radius=args.radius, propose_radius=args.propose_radius,
                                                      stop_after="build"), log=lambda _m: None)
            verdict = summary.get("verdict")
            rungs = summary.get("stages", {}).get("build", {}).get("rungs", [])
            status[name] = {"verdict": verdict, "family": r["family"], "positions": r["positions"],
                            "rungs": [(x["name"], x["mode"], x["actions"]) for x in rungs],
                            "minutes": round((time.time() - t0) / 60, 1)}
        except Exception as err:                                    # a puzzle the designer cannot take: record it
            status[name] = {"verdict": "ERROR", "family": r["family"], "positions": r["positions"],
                            "error": f"{type(err).__name__}: {str(err)[:300]}", "minutes": round((time.time() - t0) / 60, 1)}
        s = status[name]
        print(f"  {name:36s} {s['verdict']:6s} {s.get('rungs', s.get('error'))} ({s['minutes']} min)", flush=True)
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status, indent=1))
    built = [n for n, s in status.items() if s.get("verdict") == "BUILT"]
    print(f"{len(built)} puzzles have ladders: {','.join(built)}")


if __name__ == "__main__":
    main()
