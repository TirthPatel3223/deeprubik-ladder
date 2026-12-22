"""All the puzzles of Cube_Modeling in one form, and the ladders whose rungs they share."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.structure import analyse
from deeprubik.cli.common import NEGATIVE, OK, Command, UsageError
from deeprubik.ladder.auto import sticker_normals
from deeprubik.ladder.catalogue import catalogue
from deeprubik.ladder.certify import certify_ladder
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.saved import DESIGN_FILE, LadderDesign
from deeprubik.ladder.shared import ORDERS, best_shared
from deeprubik.puzzles.collection import collect, sources
from deeprubik.puzzles.registry import open_puzzle
from deeprubik.puzzles.solved_shape import FOLDER, SolvedShape
from deeprubik.utils.fingerprint import puzzle_fingerprint
from deeprubik.utils.log import tee
from deeprubik.utils.paths import DATA

REPORT_FILE = "shared.json"
CERTIFICATE_FILE = "certificate.json"


def design_hash(folder: Path) -> str:
    return hashlib.sha256((folder / DESIGN_FILE).read_bytes()).hexdigest()


def certified(folder: Path) -> str | None:
    """The verdict of the certificate beside a design; None if there is none, or it is for an earlier design."""
    path = folder / CERTIFICATE_FILE
    if not path.exists():
        return None
    certificate = json.loads(path.read_text(encoding="utf-8"))
    return certificate["verdict"] if certificate.get("design") == design_hash(folder) else None


class Collect(Command):
    """Bring every puzzle of Cube_Modeling, and of the corpus, to one form: the states of its solved shape as a permutation
    puzzle, with the place and direction of every sticker. A puzzle that changes shape gets its loops for moves, words that
    leave the solved shape and come back. Kept in data/collection, one file per puzzle.

        python -m deeprubik collect
        python -m deeprubik collect 4x4-mixup kilominx --redo
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("names", nargs="*", help="puzzles (default: all)")
        ap.add_argument("--redo", action="store_true", help="also those that are there already")

    def run(self, args: argparse.Namespace) -> int:
        wrong = set(args.names) - set(sources())
        if wrong:
            raise UsageError(f"no such puzzles: {', '.join(sorted(wrong))}")
        rows = collect(args.names, args.redo)
        failed = [name for name in (args.names or rows) if "error" in rows.get(name, {})]
        print(f"{len(rows) - len(failed)} puzzles" + (f"; not {', '.join(failed)}" if failed else ""))
        return NEGATIVE if failed else OK


class Shared(Command):
    """Design the shared ladder (docs/shared_ladders.md) of many puzzles: pieces of the same family are solved by the same kind of
    rung, in the same order, on every puzzle. Nothing is built or trained; the command auto goes on from the design:

        python -m deeprubik shared
        python -m deeprubik shared 4x4-mixup megaminx-faces --redo
        python -m deeprubik auto 4x4-mixup --ladder shared
        python -m deeprubik shared --certify
        python -m deeprubik shared --report docs/shared_ladders_catalogue.md

    Each design goes to data/auto/<puzzle>/shared_r7, with what is proven about it in shared.json. A puzzle that is done, or that
    another process is at, is left alone: start the command several times to use more cores. ``--certify`` counts the states that
    every rung of the designs reaches (deeprubik/ladder/certify.py) and keeps certificate.json beside each, with the hash of the
    design it is for.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("names", nargs="*", help="puzzles of the collection (default: all but the corpus)")
        ap.add_argument("--orders", nargs="*", default=list(ORDERS), choices=ORDERS,
                        help="orders of the kinds within a family to try")
        ap.add_argument("--out", default=str(DATA / "auto"), help="the folder of the puzzles' folders")
        ap.add_argument("--redo", action="store_true", help="also those that are done")
        ap.add_argument("--certify", action="store_true", help="design nothing: certify the designs that are there")
        ap.add_argument("--report", metavar="FILE", help="design nothing: write which rungs the puzzles designed so far share")

    def run(self, args: argparse.Namespace) -> int:
        everything = sorted(p.stem for p in FOLDER.glob("*.npz"))
        names = args.names or [name for name in everything if not name.startswith("pg_")]
        if args.report:                                          # with those of the corpus that were asked for by name
            found = {name: Path(args.out) / name / "shared_r7" / REPORT_FILE for name in args.names or everything}
            rows = [self._row(f) for f in found.values() if f.exists()]
            missing = [name for name in names if not found[name].exists()]
            Path(args.report).write_text(catalogue(rows), encoding="utf-8", newline="\n")
            print(f"{len(rows)} puzzles: {args.report}" + (f"; no ladder yet: {', '.join(missing)}" if missing else ""))
            return OK
        bad = []
        for name in names:
            folder = Path(args.out) / name / "shared_r7"
            if args.certify and not (folder / REPORT_FILE).exists():
                print(f"{name}: no design to certify")
                bad.append(name)
                continue
            if not args.redo and (certified(folder) is not None if args.certify else (folder / REPORT_FILE).exists()):
                continue
            folder.mkdir(parents=True, exist_ok=True)
            lock = folder / "designing.lock"
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                print(f"{name}: another process is at it ({lock})")
                continue
            try:
                if args.certify:
                    verdict = self._certify(name, folder)
                    print(f"{name}: {verdict}", flush=True)
                    if verdict != "COMPLETE":
                        bad.append(name)
                    continue
                row = self._design(name, folder, args.orders)
                (folder / "error.txt").unlink(missing_ok=True)
                print(f"{name}: {len(row['rungs'])} rungs, about {row['moves']:.0f} moves, "
                      f"{'complete' if row['complete'] else 'NOT PROVEN COMPLETE'}", flush=True)
                if not row["complete"]:
                    bad.append(name)
            except Exception as err:                             # one puzzle that fails must not stop the others
                if not args.certify:
                    (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"{name}: {type(err).__name__}: {err}", flush=True)
                bad.append(name)
            finally:
                lock.unlink()
        return NEGATIVE if bad else OK

    @staticmethod
    def _row(report: Path) -> dict:
        """What the catalogue needs of a design: its report, its certificate and where its puzzle comes from."""
        row = json.loads(report.read_text(encoding="utf-8"))
        shape = SolvedShape.load(FOLDER / f"{row['puzzle']}.npz")
        home = row["puzzle"].endswith("_home")                   # a registered puzzle that stands for one that changes shape
        loops = shape.route in ("graph", "ball", "loops") or home
        sure = not loops or shape.route == "graph" and bool(shape.report.get("complete"))
        app = "corpus" if row["puzzle"].startswith("pg_") else shape.app
        return {**row, "app": app, "changes_shape": loops, "certificate": certified(report.parent),
                "group": "proven" if sure else "cores" if row["group_is_known"] else "found"}

    @staticmethod
    def _certify(name: str, folder: Path) -> str:
        design = LadderDesign.read(folder)
        model = build_point_model(open_puzzle(name).build())
        if design.puzzle_fingerprint != puzzle_fingerprint(model.puzzle):
            raise ValueError("designed for another version of the puzzle: design it again")
        # a small radius: no rung is searched with, and a table is built whole whatever it is
        ladder = Ladder(model, analyse(model), design.specs, mitm_radius=3, log=lambda _m: None).build()
        certificate = certify_ladder(ladder)
        report = {"puzzle": name, "design": design_hash(folder), **certificate.as_json()}
        (folder / CERTIFICATE_FILE).write_text(json.dumps(report, indent=1), encoding="utf-8")
        return certificate.verdict

    @staticmethod
    def _design(name: str, folder: Path, orders: list[str]) -> dict:
        began = time.time()
        entry = open_puzzle(name)
        model = build_point_model(entry.build())
        (folder / "design.log").unlink(missing_ok=True)                # the log of an earlier design would only mislead
        ladder = best_shared(model, analyse(model), sticker_normals(entry, model),
                             log=tee(folder / "design.log", lambda _m: None),
                             orders=orders)
        LadderDesign(ladder.specs, 7, "shared", entry.name, puzzle_fingerprint(model.puzzle)).write(folder / DESIGN_FILE)
        entry.write_source(folder)
        row = {"puzzle": name, "title": entry.title, **ladder.report(), "seconds": round(time.time() - began)}
        (folder / REPORT_FILE).write_text(json.dumps(row, indent=1), encoding="utf-8")
        return row
