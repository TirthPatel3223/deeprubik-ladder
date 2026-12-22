"""What the browser solver needs (tools/browser_solver)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from deeprubik.cli.common import Command, UsageError, ladder_arguments, user_input
from deeprubik.cli.train_rung import open_ladder
from deeprubik.export.browser import export_network, export_rung
from deeprubik.export.curvy_oracle import export_oracle
from deeprubik.heuristics import Heuristic, RungQV, load_heuristic
from deeprubik.puzzles.bandaged import BANDAGED, get_bandaged
from deeprubik.puzzles.curvy.oracle import load_oracle
from deeprubik.puzzles.curvy.scrambles import load_scrambles
from deeprubik.solvers.home_shape import load_shape_network
from deeprubik.utils.paths import DATA


def onnx_folder(checkpoint: str, out: str | None) -> Path:
    return Path(out) if out else Path(checkpoint).parent / "onnx"


def only_qv(network: Heuristic, checkpoint: str) -> RungQV:
    if not isinstance(network, RungQV):
        raise UsageError(f"{checkpoint} is a value network: the browser searches with Q-and-V networks (train --kind qv)")
    return network


class ExportRung(Command):
    """A rung's Q-and-V network as ONNX files, whole and 8-bit, with the rung's tables and search settings.

        python -m deeprubik export rung maltese ring data/qrung/maltese/ring.pt
        python -m deeprubik export rung maltese ring data/rungs/maltese/learned_r7/ring_qv.best.pt --starts states.npz

    The files go beside the checkpoint, in onnx/. --starts adds held-out states that test_qsearch.mjs solves.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        ap.add_argument("rung", help="its name or its number")
        ap.add_argument("checkpoint", help="the trained Q-and-V network")
        ap.add_argument("--starts", default=None, metavar="FILE", help="states of the rung (.pt or .npy, or the .npz of a "
                                                                       "training run)")
        ap.add_argument("--out", default=None, help="folder of the files")

    def run(self, args: argparse.Namespace) -> None:
        solver = open_ladder(args)
        with user_input():
            index = solver.rung(args.rung)
            network = only_qv(load_heuristic(solver.ladder.rung_env(index, device="cpu"), args.checkpoint), args.checkpoint)
            starts = None if args.starts is None else self._states(Path(args.starts))
        report = export_rung(solver.rung_names[index], solver.ladder.rungs[index].quotient, network,
                             onnx_folder(args.checkpoint, args.out), Path(args.checkpoint).stem, starts)
        print(json.dumps(report, indent=1))

    @staticmethod
    def _states(path: Path) -> np.ndarray:
        if path.suffix == ".pt":
            return np.asarray(torch.load(path, weights_only=False))
        found = np.load(path)
        return found if isinstance(found, np.ndarray) else found[found.files[0]]


class ExportShape(Command):
    """The Q-and-V shape network of a bandaged puzzle as ONNX files.

        python -m deeprubik export shape curvy_copter_plus data/qrung/curvy_copter_plus/shape.pt
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("puzzle", choices=sorted(BANDAGED), help="the bandaged puzzle")
        ap.add_argument("checkpoint", help="the trained Q-and-V network")
        ap.add_argument("--out", default=None, help="folder of the files (default: onnx/ beside the checkpoint)")

    def run(self, args: argparse.Namespace) -> None:
        puzzle = get_bandaged(args.puzzle)
        with user_input():
            network = only_qv(load_shape_network(puzzle, puzzle.load_oracle(), args.checkpoint), args.checkpoint)
        print(json.dumps(export_network(network, onnx_folder(args.checkpoint, args.out), Path(args.checkpoint).stem), indent=1))


class ExportOracle(Command):
    """The rules that say which moves of the Curvy Copter Plus are possible, as tables for the browser, with test states.

        python -m deeprubik export oracle
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("--out", default=str(DATA / "qrung" / "curvy_copter_plus" / "onnx"), help="folder of the files")

    def run(self, args: argparse.Namespace) -> None:
        with user_input():
            oracle = load_oracle("curvy_copter_plus")
            print(json.dumps(export_oracle(oracle, load_scrambles(oracle)["states"], args.out), indent=1))
