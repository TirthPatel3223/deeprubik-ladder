"""Import puzzles exported from their apps' engines and analyse each one: verify, design + build, certify.

    python scripts/import_engine_puzzles.py --exports <Cube_Modeling>/tools/export/out/engine [--only id,id] [--jobs 2]

For every export folder (puzzle-engine/1, core/engine_io.py):
  1. verify it with the loader (tables, shape graph, the engine's check walks);
  2. design and build its ladder with no training: ``scripts/auto.py --engine DIR --stop-after build`` (the macros, the
     phases, the exact tables);
  3. run the coverage certificate on the built ladder (``scripts/certify_ladder.py``, core/certify.py).
Each step's output goes to data/auto/<id>/ (auto_r<radius>/auto.log, certificate.json, import.log) and one row per
puzzle to --summary (default data/engine_import/summary.json), rewritten after every puzzle, so an interrupted run
resumes: a puzzle whose row is final for the same export hash is skipped (``--redo`` to run it again).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.engine_io import EngineExportError, load_engine, read_header  # noqa: E402

LOCK = Lock()


def run(cmd: list[str], log: Path, timeout: float) -> tuple[int | None, float]:
    t0 = time.time()
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        try:
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = None
            f.write(f"\n[timed out after {timeout:.0f} s]\n")
    return code, time.time() - t0


def analyse(d: Path, args) -> dict:
    row: dict = {"id": d.name, "export": str(d), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = ROOT / "data" / "auto" / d.name
    out.mkdir(parents=True, exist_ok=True)
    log = out / "import.log"
    try:
        header = read_header(d)
    except (FileNotFoundError, EngineExportError) as err:
        return {**row, "stage": "export", "status": "bad_export", "error": str(err)}
    row.update(title=header.get("title"), app=header.get("source", {}).get("app"), hash=header.get("hash"),
               counts=header.get("counts"), complete=header.get("complete"), findings=header.get("findings"))
    if not header.get("complete"):
        return {**row, "stage": "export", "status": "shape_graph_incomplete", "error": header.get("reason")}
    try:
        t0 = time.time()
        loaded = load_engine(d)
        row.update(kind="group" if loaded.report["always_legal"] else "partial", load=loaded.report,
                   load_seconds=round(time.time() - t0, 1))
    except Exception as err:  # noqa: BLE001
        return {**row, "stage": "verify", "status": "verify_failed", "error": f"{type(err).__name__}: {err}"}
    ladder_dir = out / f"auto_r{args.radius}"
    code, sec = run([sys.executable, "scripts/auto.py", "--engine", str(d), "--stop-after", "build", "--radius",
                     str(args.radius), "--out", str(ladder_dir)], log, args.build_timeout)
    row["build_seconds"] = round(sec, 1)
    if code != 0 or not (ladder_dir / "ladder.json").exists():
        return {**row, "stage": "build", "status": "build_failed" if code is not None else "build_timeout",
                "error": f"exit {code}; see {log}"}
    spec = json.loads((ladder_dir / "ladder.json").read_text())
    row["rungs"] = [{"name": s["name"], "mode": s["mode"]} for s in spec["specs"]]
    cert_file = ladder_dir / "certificate.json"
    code, sec = run([sys.executable, "scripts/certify_ladder.py", "--engine", str(d), "--ladder-file",
                     str(ladder_dir / "ladder.json"), "--out", str(cert_file)], log, args.certify_timeout)
    row["certify_seconds"] = round(sec, 1)
    if not cert_file.exists():
        return {**row, "stage": "certify", "status": "certify_failed" if code is not None else "certify_timeout",
                "error": f"exit {code}; see {log}"}
    cert = json.loads(cert_file.read_text())
    row.update(stage="done", status=cert["verdict"], visible_states_log10=cert.get("visible_states_log10"),
               certificate=str(cert_file),
               rung_verdicts=[{"name": r["name"], "mode": r["mode"], "verdict": r["verdict"],
                               "handed_log10": r["handed_log10"], "reached_log10": r["reached_log10"],
                               "gap_fraction": r["gap_fraction"]} for r in cert["rungs"]])
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exports", required=True, help="folder holding one export folder per puzzle")
    ap.add_argument("--only", default=None, help="comma-separated ids (default: every export with a header.json)")
    ap.add_argument("--skip", default=None, help="comma-separated ids to leave out")
    ap.add_argument("--summary", default=str(ROOT / "data" / "engine_import" / "summary.json"))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--build-timeout", type=float, default=3 * 3600)
    ap.add_argument("--certify-timeout", type=float, default=3600)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    dirs = sorted(p.parent for p in Path(args.exports).glob("*/header.json"))
    if args.only:
        want = set(args.only.split(","))
        dirs = [d for d in dirs if d.name in want]
    if args.skip:
        skip = set(args.skip.split(","))
        dirs = [d for d in dirs if d.name not in skip]
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    todo = []
    for d in dirs:
        old = summary.get(d.name)
        if old and not args.redo and old.get("hash") == read_header(d).get("hash") and old.get("stage") in ("done", "export"):
            continue
        todo.append(d)
    print(f"{len(todo)} puzzles to analyse ({len(dirs) - len(todo)} already done)", flush=True)

    def one(d: Path) -> None:
        t0 = time.time()
        print(f"{time.strftime('%H:%M:%S')} start {d.name}", flush=True)
        try:
            row = analyse(d, args)
        except Exception as err:  # noqa: BLE001
            row = {"id": d.name, "stage": "driver", "status": "driver_error", "error": f"{type(err).__name__}: {err}"}
        row["seconds"] = round(time.time() - t0, 1)
        with LOCK:
            current = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            current[d.name] = row
            summary_path.write_text(json.dumps(current, indent=1))
        print(f"{time.strftime('%H:%M:%S')} {d.name}: {row.get('status')} ({row['seconds']:.0f} s)"
              + (f" - {row.get('error')}" if row.get("error") else ""), flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(one, todo))


if __name__ == "__main__":
    main()
