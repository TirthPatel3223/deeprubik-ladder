"""Importing puzzles that were exported from their apps' engines: verify each one, design and build its ladder, certify it.

Every step runs as a command of its own (``python -m deeprubik ...``), so one puzzle that runs out of time or memory does not take
the others with it. One row per puzzle goes to the summary file after each, and a puzzle whose row is final for the same export is
not done again.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from deeprubik.base.trainer import Log, print_log
from deeprubik.io.engine import EngineExportError, load_engine, read_header
from deeprubik.ladder.saved import DESIGN_FILE, LadderDesign
from deeprubik.utils.paths import DATA, ROOT

SUMMARY = DATA / "engine_import" / "summary.json"
CERTIFICATE = "certificate.json"


@dataclass(frozen=True)
class ImportLimits:
    radius: int = 7
    build_seconds: float = 3 * 3600
    certify_seconds: float = 3600


def find_exports(folder: str | Path, only: Sequence[str] = (), skip: Sequence[str] = ()) -> list[Path]:
    """The puzzle folders (those with a ``header.json``) in an export folder."""
    found = sorted(p.parent for p in Path(folder).glob("*/header.json"))
    return [d for d in found if (not only or d.name in only) and d.name not in skip]


def _command(args: Sequence[str], log_file: Path, seconds: float) -> tuple[int | None, float]:
    """(exit code, or None when the time ran out; seconds taken)."""
    began = time.time()
    with log_file.open("a", encoding="utf-8") as out:
        out.write(f"\n$ python -m deeprubik {' '.join(args)}\n")
        out.flush()
        try:
            code: int | None = subprocess.run([sys.executable, "-m", "deeprubik", *args], cwd=ROOT, stdout=out,
                                              stderr=subprocess.STDOUT, timeout=seconds).returncode
        except subprocess.TimeoutExpired:
            code = None
            out.write(f"\n[stopped after {seconds:.0f} s]\n")
    return code, round(time.time() - began, 1)


def import_one(export: Path, limits: ImportLimits) -> dict:
    """The row of one puzzle: ``stage`` says how far it came, ``status`` is its certificate's verdict or what went wrong."""
    row: dict = {"id": export.name, "export": str(export), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        header = read_header(export)
    except (FileNotFoundError, EngineExportError) as err:
        return {**row, "stage": "export", "status": "bad_export", "error": str(err)}
    row.update(title=header.get("title"), app=header.get("source", {}).get("app"), hash=header.get("hash"),
               counts=header.get("counts"), complete=header.get("complete"), findings=header.get("findings"))
    if not header.get("complete"):
        return {**row, "stage": "export", "status": "shape_graph_incomplete", "error": header.get("reason")}
    began = time.time()
    try:
        loaded = load_engine(export)
    except Exception as err:                                            # any failure is what this step is there to find
        return {**row, "stage": "verify", "status": "verify_failed", "error": f"{type(err).__name__}: {err}"}
    row.update(kind="group" if loaded.report["always_legal"] else "partial", load=loaded.report,
               load_seconds=round(time.time() - began, 1))

    run = DATA / "auto" / export.name / f"auto_r{limits.radius}"
    run.mkdir(parents=True, exist_ok=True)
    log_file = run.parent / "import.log"
    code, row["build_seconds"] = _command(["auto", str(export), "--design", f"{limits.radius}r_build", "--out", str(run)],
                                          log_file, limits.build_seconds)
    if code != 0 or not (run / DESIGN_FILE).exists():
        return {**row, "stage": "build", "status": "build_timeout" if code is None else "build_failed",
                "error": f"exit {code}; see {log_file}"}
    row["rungs"] = [{"name": s.name, "mode": s.mode} for s in LadderDesign.read(run).specs]
    code, row["certify_seconds"] = _command(["certify", str(run), "--puzzle", str(export)], log_file, limits.certify_seconds)
    if not (run / CERTIFICATE).exists():
        return {**row, "stage": "certify", "status": "certify_timeout" if code is None else "certify_failed",
                "error": f"exit {code}; see {log_file}"}
    certificate = json.loads((run / CERTIFICATE).read_text(encoding="utf-8"))
    keep = ("name", "mode", "verdict", "handed_log10", "reached_log10", "gap_fraction")
    return {**row, "stage": "done", "status": certificate["verdict"], "certificate": str(run / CERTIFICATE),
            "visible_states_log10": certificate.get("visible_states_log10"),
            "rung_verdicts": [{key: rung[key] for key in keep} for rung in certificate["rungs"]]}


def import_engines(exports: Sequence[Path], summary_file: str | Path = SUMMARY, limits: ImportLimits | None = None, jobs: int = 2,
                   redo: bool = False, log: Log = print_log) -> dict[str, dict]:
    """Import every export, ``jobs`` at a time. Returns the summary."""
    summary_file, limits, lock = Path(summary_file), limits or ImportLimits(), Lock()
    summary_file.parent.mkdir(parents=True, exist_ok=True)

    def read() -> dict[str, dict]:
        return json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}

    known = read()
    done = {name for name, row in known.items() if row.get("stage") in ("done", "export")} if not redo else set()
    todo = [d for d in exports if d.name not in done or known[d.name].get("hash") != read_header(d).get("hash")]
    log(f"{len(todo)} puzzles to import ({len(exports) - len(todo)} done already)")

    def one(export: Path) -> None:
        began = time.time()
        log(f"{time.strftime('%H:%M:%S')} start {export.name}")
        try:
            row = import_one(export, limits)
        except Exception as err:                                        # the other puzzles go on
            row = {"id": export.name, "stage": "driver", "status": "driver_error", "error": f"{type(err).__name__}: {err}"}
        row["seconds"] = round(time.time() - began, 1)
        with lock:
            summary_file.write_text(json.dumps({**read(), export.name: row}, indent=1), encoding="utf-8")
        log(f"{time.strftime('%H:%M:%S')} {export.name}: {row['status']} ({row['seconds']:.0f} s)"
            + (f": {row['error']}" if row.get("error") else ""))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, todo))
    return read()
