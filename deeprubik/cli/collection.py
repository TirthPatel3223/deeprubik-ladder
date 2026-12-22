"""All the puzzles of Cube_Modeling in one form, and the ladders whose rungs they share."""
from __future__ import annotations

import argparse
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
from deeprubik.ladder.saved import DESIGN_FILE, LadderDesign
from deeprubik.ladder.shared import ORDERS, best_shared
from deeprubik.puzzles.collection import collect, sources
from deeprubik.puzzles.registry import open_puzzle
from deeprubik.puzzles.solved_shape import FOLDER
from deeprubik.utils.fingerprint import puzzle_fingerprint
from deeprubik.utils.log import tee
from deeprubik.utils.paths import DATA

REPORT_FILE = "shared.json"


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
        python -m deeprubik shared --report docs/shared_ladders_catalogue.md

    Each design goes to data/auto/<puzzle>/shared_r7, with what is proven about it in shared.json. A puzzle that is done, or that
    another process is at, is left alone: start the command several times to use more cores.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("names", nargs="*", help="puzzles of the collection (default: all but the corpus)")
        ap.add_argument("--orders", nargs="*", default=list(ORDERS), choices=ORDERS,
                        help="orders of the kinds within a family to try")
        ap.add_argument("--out", default=str(DATA / "auto"), help="the folder of the puzzles' folders")
        ap.add_argument("--redo", action="store_true", help="also those that are done")
        ap.add_argument("--report", metavar="FILE", help="design nothing: write which rungs the puzzles designed so far share")

    def run(self, args: argparse.Namespace) -> int:
        everything = sorted(p.stem for p in FOLDER.glob("*.npz"))
        names = args.names or [name for name in everything if not name.startswith("pg_")]
        if args.report:                                          # with those of the corpus that were asked for by name
            found = {name: Path(args.out) / name / "shared_r7" / REPORT_FILE for name in args.names or everything}
            rows = [json.loads(f.read_text(encoding="utf-8")) for f in found.values() if f.exists()]
            missing = [name for name in names if not found[name].exists()]
            Path(args.report).write_text(catalogue(rows), encoding="utf-8")
            print(f"{len(rows)} puzzles: {args.report}" + (f"; no ladder yet: {', '.join(missing)}" if missing else ""))
            return OK
        bad = []
        for name in names:
            folder = Path(args.out) / name / "shared_r7"
            if (folder / REPORT_FILE).exists() and not args.redo:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            lock = folder / "designing.lock"
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                print(f"{name}: another process is at it ({lock})")
                continue
            try:
                row = self._design(name, folder, args.orders)
                (folder / "error.txt").unlink(missing_ok=True)
                print(f"{name}: {len(row['rungs'])} rungs, about {row['moves']:.0f} moves, "
                      f"{'complete' if row['complete'] else 'NOT PROVEN COMPLETE'}", flush=True)
                if not row["complete"]:
                    bad.append(name)
            except Exception as err:                             # one puzzle that fails must not stop the others
                (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"{name}: {type(err).__name__}: {err}", flush=True)
                bad.append(name)
            finally:
                lock.unlink()
        return NEGATIVE if bad else OK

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
