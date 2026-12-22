"""Many puzzles at once: the cubing.js corpus, and exports from the puzzles' own apps."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from deeprubik.cli.common import NEGATIVE, OK, Command, UsageError, lever_option, levers, user_input
from deeprubik.ladder.auto import AutoConfig
from deeprubik.solvers.corpus import build_ladders, measure_corpus, read_manifest, select, unlock
from deeprubik.solvers.engine_import import SUMMARY, ImportLimits, find_exports, import_engines
from deeprubik.utils.paths import CORPUS


def corpus_argument(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--root", default=str(CORPUS), help="the corpus folder: models in pg/, ladders in ladders/")


class Measure(Command):
    """Compile every model of the corpus, which proves that no move cuts a piece, and write the manifest: sizes, orbits, group
    orders (checked against the published ones), families, and which puzzles are the same under another name.

        python -m deeprubik corpus measure

    The models come from tools/pg_export (node export.mjs).
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        corpus_argument(ap)
        ap.add_argument("--order-points", type=int, default=400, help="largest puzzle, in positions, whose states are counted")
        ap.add_argument("--ball", type=int, default=3, help="moves around the solved state that are counted")
        ap.add_argument("--max-stickers", type=int, default=400, help="larger models are skipped")

    def run(self, args: argparse.Namespace) -> int:
        with user_input():
            summary = measure_corpus(args.root, args.order_points, args.ball, args.max_stickers)["summary"]
        return OK if not summary["failed"] and not summary["order_mismatches"] else NEGATIVE


class Unlock(Command):
    """The exporter holds one piece of every puzzle fixed. Keep that only where the moves could otherwise turn the whole puzzle
    (deeprubik/io/goal_lock.py). The exporter's version of a model that changes is kept as <name>.locked.json.

        python -m deeprubik corpus unlock pg_3x3x3 pg_megaminx
        python -m deeprubik corpus unlock --all
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        corpus_argument(ap)
        ap.add_argument("names", nargs="*", help="models of the corpus")
        ap.add_argument("--all", action="store_true", help="every model of the manifest that compiles")

    def run(self, args: argparse.Namespace) -> None:
        manifest = read_manifest(args.root)
        names = [r["name"] for r in manifest["puzzles"] if r["ok"]] if args.all and manifest else args.names
        if not names:
            raise UsageError("give names, or --all (which needs the manifest of corpus measure)")
        with user_input():
            for name, report in unlock(names, args.root).items():
                print(f"{name}: lock {report['lock']}")


class Ladders(Command):
    """Design a ladder for a selection of the corpus, the smallest different puzzles of every family, and build its macros and
    exact tables. Nothing is trained.

        python -m deeprubik corpus ladders --per-family 3
        python -m deeprubik corpus ladders --names pg_3x3x3 pg_skewb --design 6r

    A puzzle that is built already is left alone, so it can be stopped and started again. The outcome of each is in
    ladders/status.json.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        corpus_argument(ap)
        ap.add_argument("--names", nargs="*", default=None, help="these puzzles instead of a selection")
        ap.add_argument("--per-family", type=int, default=3, help="most puzzles of one family")
        ap.add_argument("--max-positions", type=int, default=150, help="largest puzzle taken")
        ap.add_argument("--min-states", type=float, default=4.0, help="log10 of the fewest states worth taking")
        lever_option(ap, "--design", "auto", "the designer's rules")

    def run(self, args: argparse.Namespace) -> int:
        cfg = levers(AutoConfig, args.design)
        cfg.stop_after = "build"
        manifest = read_manifest(args.root)
        if manifest is None:
            raise UsageError(f"{args.root} has no manifest: run corpus measure first")
        if args.names:
            rows = [r for r in manifest["puzzles"] if r["name"] in args.names]
            missing = set(args.names) - {r["name"] for r in rows}
            if missing:
                raise UsageError(f"not in the manifest: {', '.join(sorted(missing))}")
        else:
            rows = select(manifest, args.per_family, args.max_positions, args.min_states)
        print(f"{len(rows)} puzzles in {len({r['family'] for r in rows})} families: {', '.join(r['name'] for r in rows)}")
        status = build_ladders(rows, cfg, args.root)
        built = [r["name"] for r in rows if status[r["name"]]["verdict"] == "BUILT"]
        print(f"{len(built)} of {len(rows)} built")
        return OK if len(built) == len(rows) else NEGATIVE


class Import(Command):
    """Take puzzles exported from their apps' engines through verifying, designing, building and certifying, a few at a time.

        python -m deeprubik import ../Cube_Modeling/tools/export/out/engine
        python -m deeprubik import ../Cube_Modeling/tools/export/out/engine --only megaminx-faces skewb --redo

    Each puzzle's ladder goes to data/auto/<id>/auto_r<radius>, its log to data/auto/<id>/import.log, and one row to the
    summary. Puzzles whose row is final for the same export are not done again. Nothing is trained: the command auto does that.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        limits = ImportLimits()
        ap.add_argument("folder", help="the export folder, with one folder per puzzle")
        ap.add_argument("--only", nargs="*", default=(), help="these puzzles")
        ap.add_argument("--skip", nargs="*", default=(), help="not these")
        ap.add_argument("--jobs", type=int, default=2, help="puzzles at a time")
        ap.add_argument("--radius", type=int, default=limits.radius, help="radius of the ball macros are made from")
        ap.add_argument("--build-seconds", type=float, default=limits.build_seconds, help="longest build")
        ap.add_argument("--certify-seconds", type=float, default=limits.certify_seconds, help="longest certificate")
        ap.add_argument("--summary", default=str(SUMMARY), help="the summary file")
        ap.add_argument("--redo", action="store_true", help="also the ones that are done")

    def run(self, args: argparse.Namespace) -> int:
        exports = find_exports(args.folder, args.only, args.skip)
        if not exports:
            raise UsageError(f"no exported puzzle in {args.folder} (one folder each, with a header.json)")
        rows = import_engines(exports, Path(args.summary), ImportLimits(args.radius, args.build_seconds, args.certify_seconds),
                              args.jobs, args.redo)
        found = Counter(rows[d.name]["status"] for d in exports if d.name in rows)
        print("; ".join(f"{status} {n}" for status, n in found.most_common()))
        return OK if set(found) == {"COMPLETE"} else NEGATIVE
