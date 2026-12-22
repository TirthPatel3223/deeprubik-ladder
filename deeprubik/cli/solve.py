"""Solving, and measuring how well."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deeprubik.base.search import RungFailure
from deeprubik.cli.common import (
    NEGATIVE,
    OK,
    Command,
    UsageError,
    ladder_arguments,
    lever_option,
    levers,
    named_files,
    user_input,
)
from deeprubik.export.ort import OrtNetwork
from deeprubik.heuristics import Heuristic, RungQV
from deeprubik.ladder.acceptance import AcceptanceConfig, deep_scrambles
from deeprubik.ladder.certify import StateCheck
from deeprubik.pathfinding.searches import QBeamConfig, QBeamSearch
from deeprubik.puzzles.bandaged import BANDAGED, get_bandaged
from deeprubik.puzzles.registry import find_ladder
from deeprubik.solvers.evaluate import Answer, describe, evaluate, lengths_of, paired
from deeprubik.solvers.home_shape import HomeShapeSolver, SolveError
from deeprubik.solvers.ladder_solver import LadderSolver, Solved, as_browser, use_network


class Solve(Command):
    """Solve a scramble, a state, or a number of random scrambles. Every solution is replayed on the simulator.

        python -m deeprubik solve maltese --scramble "U L' F2 U' L F"
        python -m deeprubik solve maltese --random 20 --seed 1
        python -m deeprubik solve tangram_extreme --state state.json --beam 8192
        python -m deeprubik solve maltese --scramble "U L F" --markdown solutions/example.md

    A state is a list of the puzzle's coordinates, typed or in a .json or .npy file; it is first checked to be one that the moves
    can reach. --replay-json writes the solutions in the notation of the 3D model (Tangram puzzles), whose own engine can then
    replay them (tools/export/replay.gen.ts in Cube_Modeling).
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        what = ap.add_mutually_exclusive_group(required=True)
        what.add_argument("--scramble", default=None, help="moves in the puzzle's notation")
        what.add_argument("--state", default=None, help="coordinates, or a file of them")
        what.add_argument("--random", type=int, default=None, metavar="N", help="this many random scrambles")
        ap.add_argument("--length", type=int, default=None, help="moves of a random scramble (default: the puzzle's)")
        ap.add_argument("--seed", type=int, default=0, help="seed of the random scrambles")
        ap.add_argument("--beam", type=int, default=4096, help="states kept per search step: shorter solutions, more time")
        ap.add_argument("--weight", type=float, default=None, help="weight on the cost so far (default: each network's own)")
        ap.add_argument("--markdown", default=None, metavar="FILE", help="write the solution of --scramble as a page")
        ap.add_argument("--replay-json", default=None, metavar="FILE", help="write scrambles and solutions for the 3D model")

    def run(self, args: argparse.Namespace) -> int:
        with user_input():
            solver = LadderSolver.open(find_ladder(args.ladder, args.puzzle, print), args.radius, args.cache, log=print)
            solver.require_ready()
        if args.replay_json and solver.entry.geometry_variant is None:
            raise UsageError(f"{solver.entry.title} has no 3D model to replay on")
        replays: list[dict] = []

        def solve(word: Sequence[int]) -> Solved:
            solved = solver.solve(solver.scrambled(word), beam=args.beam, weight=args.weight)
            replays.append({"variant": solver.entry.geometry_variant, "scramble": solver.notation.format(word),
                            "solution": solver.notation.format(solved.word)})
            return solved

        code = OK
        if args.random is not None:
            words = {k: w for k, w in enumerate(solver.scrambles(args.random, args.seed, args.length))}
            order = iter(words.values())

            def answer(_state: np.ndarray) -> Answer:
                solved = solve(next(order))
                lengths = solver.notation.lengths(solved.word)
                return Answer(int(lengths[solver.metric]), solved.stages, {"lengths": lengths})

            report = evaluate(answer, [np.empty(0)] * args.random, solver.metric, solver.stage_names, warm_up=False)
            print(describe(report["summary"]))
            code = OK if report["summary"]["solved"] == args.random else NEGATIVE
        else:
            word = None
            if args.scramble is not None:
                with user_input():
                    word = solver.notation.parse(args.scramble)
                print(f"scramble: {solver.notation.format(word)} ({solver.notation.describe(word)})")
            else:
                state = self._state(solver, args.state)
            try:
                solved = solve(word) if word is not None else solver.solve(state, beam=args.beam, weight=args.weight)
            except RungFailure as err:
                print(f"no solution found: {err}. Try a larger --beam")
                return NEGATIVE
            print(f"solution: {solver.notation.format(solved.word)}")
            print(f"length: {solver.notation.describe(solved.word)}, found in {solved.seconds:.1f} s, replayed on the simulator")
            print(f"{solver.metric} per rung: " + ", ".join(f"{n} {c}" for n, c in zip(solver.stage_names, solved.stages)))
            if args.markdown and word is not None:
                self._page(Path(args.markdown), solver, word, solved, args.beam)
                print(f"wrote {args.markdown}")
        if args.replay_json:
            Path(args.replay_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.replay_json).write_text(json.dumps(replays, indent=1), encoding="utf-8")
            print(f"wrote {len(replays)} solutions to {args.replay_json}")
        return code

    @staticmethod
    def _state(solver: LadderSolver, text: str) -> np.ndarray:
        """The state typed or in a file, if the moves can reach it."""
        path, goal = Path(text), solver.puzzle.goal
        with user_input():
            if path.suffix == ".npy":
                values = np.load(path)
            elif path.suffix == ".json":
                values = np.array(json.loads(path.read_text(encoding="utf-8")))
            else:
                values = np.array([int(v) for v in text.replace(",", " ").split()])
            if values.shape != goal.shape:
                raise ValueError(f"a state of {solver.entry.title} has {goal.size} coordinates, not {values.size}")
        state = values.astype(goal.dtype)
        if solver.front is None:
            verdict = StateCheck(solver.ladder.model, solver.ladder.structure).check(state)
            print(f"reachable: {verdict.legal} ({verdict.reason})")
            if verdict.legal is False:
                raise UsageError("the moves cannot reach this state from the solved one")
        return state

    @staticmethod
    def _page(path: Path, solver: LadderSolver, scramble: Sequence[int], solved: Solved, beam: int) -> None:
        notation = solver.notation
        moves = notation.format(solved.word).split()
        lines = [f"{k // 4 + 1:3d}. " + " ".join(moves[k:k + 4]) for k in range(0, len(moves), 4)]
        text = [f"# {solver.entry.title} solution", "",
                f"Solved with the ladder {solver.label} (beam {beam}), then replayed on the reference simulator: the result is "
                "the solved state.", "",
                f"- Scramble ({notation.describe(scramble)}): `{notation.format(scramble)}`",
                f"- Solution: {len(moves)} moves as written below ({notation.describe(solved.word)})",
                f"- Per rung, in {solver.metric} before merging across rungs: "
                + ", ".join(f"{n} {c}" for n, c in zip(solver.stage_names, solved.stages)),
                *([f"- Notation: {notation.legend}"] if getattr(notation, "legend", "") else []),
                "- Read left to right, top to bottom, 4 moves per line.", "", "```", *lines, "```", ""]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(text), encoding="utf-8")


class Evaluate(Command):
    """Solve many deep scrambles and report lengths, times and memory. Networks other than the solver's own can be tried, and Q
    networks can be run as a browser would run them. There is no verdict (that is the command accept).

        python -m deeprubik evaluate maltese --n 50 --out runs/maltese_baseline.json
        python -m deeprubik evaluate maltese --use ring=data/qrung/maltese/ring_r16.pt --search 1024B_16R_3rc
        python -m deeprubik evaluate maltese --use ring=data/qrung/maltese/ring.pt --backend ort --int8 --threads 4
        python -m deeprubik evaluate curvy_copter_plus --n 20
        python -m deeprubik evaluate curvy_copter_plus --shape-only --shape data/qrung/curvy_copter_plus/shape.pt

    A bandaged puzzle solved by shape first (curvy_copter_plus, skewby_copter_plus) is tested on scrambles of its own simulator.
    With --backend ort the networks named are read from the ONNX files that export wrote, beside their checkpoints or in --onnx.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ladder_arguments(ap)
        ap.add_argument("--n", type=int, default=50, help="scrambles")
        ap.add_argument("--seed", type=int, default=1, help="seed of the scrambles")
        ap.add_argument("--min-depth", type=int, default=2000, help="shortest scramble, in moves")
        ap.add_argument("--max-depth", type=int, default=5000, help="longest scramble, in moves")
        ap.add_argument("--time-limit", type=float, default=120.0, help="seconds per state")
        ap.add_argument("--beam", type=int, default=None, help="beam of every rung (default: each network's own)")
        ap.add_argument("--weight", type=float, default=None, help="weight on the cost so far (default: each network's own)")
        ap.add_argument("--use", action="append", metavar="RUNG=FILE", help="solve this rung with this Q-and-V network")
        lever_option(ap, "--search", "search.beam_q", "how the networks of --use are searched")
        ap.add_argument("--shape", default=None, metavar="FILE", help="bandaged: the shape network")
        ap.add_argument("--shape-only", action="store_true", help="bandaged: stop at the home shape")
        ap.add_argument("--shape-steps", type=int, default=150, help="bandaged: most steps of the shape search")
        ap.add_argument("--monitor", action="store_true", help="bandaged: the scrambles that training is watched on")
        ap.add_argument("--backend", choices=("torch", "ort"), default="torch", help="ort: ONNX Runtime on the processor")
        ap.add_argument("--int8", action="store_true", help="ort: the 8-bit files")
        ap.add_argument("--threads", type=int, default=4, help="ort: processor threads")
        ap.add_argument("--onnx", default=None, help="ort: folder of the ONNX files")
        ap.add_argument("--out", default=None, help="write the report here (JSON, for compare)")

    def run(self, args: argparse.Namespace) -> int:
        networks = named_files(args.use, "RUNG")
        backends: list[OrtNetwork] = []

        def in_browser(network: Heuristic, checkpoint: Path) -> None:
            if args.backend == "ort":
                if not isinstance(network, RungQV):
                    raise UsageError(f"{checkpoint} is a value network; only Q-and-V networks are exported")
                with user_input():
                    backends.append(as_browser(network, checkpoint, args.int8, args.threads, args.onnx))

        if args.backend == "ort":
            torch.set_num_threads(args.threads)
        about: dict[str, Any] = {"puzzle": args.ladder, "seed": args.seed, "min_depth": args.min_depth,
                                 "max_depth": args.max_depth, "networks": {k: str(v) for k, v in networks.items()},
                                 "backend": args.backend, "int8": args.int8, "beam": args.beam}
        solve: Callable[[np.ndarray], Answer]
        if args.ladder in BANDAGED:
            solve, states, metric, stages = self._home_shape(args, networks, in_browser)
            about.update(seed="monitor" if args.monitor else "simulator", min_depth=None, max_depth=None)
        else:
            with user_input():
                solver = LadderSolver.open(find_ladder(args.ladder, args.puzzle, print), args.radius, args.cache, log=print)
                for rung, path in networks.items():
                    in_browser(solver.use_network(rung, path, self._search(args, solver.ladder, rung, path)), path)
                solver.require_ready()
            cfg = AcceptanceConfig(args.n, args.min_depth, args.max_depth, args.seed)
            states = [solver.scrambled(word) for _depth, word in deep_scrambles(cfg, solver.puzzle)]
            about["puzzle"], metric, stages = solver.puzzle.name, solver.metric, solver.stage_names

            def solve(state: np.ndarray) -> Answer:
                return solver.answer(state, beam=args.beam, weight=args.weight, time_limit=args.time_limit)

        report = evaluate(solve, states, metric, stages, backends, about=about, out=args.out)
        print(describe(report["summary"]))
        if args.out:
            print(f"report: {args.out}")
        return OK if report["summary"]["solved"] == len(states) else NEGATIVE

    @staticmethod
    def _search(args: argparse.Namespace, ladder: Any, rung: str, path: Path) -> QBeamConfig:
        """The network's own search settings with the levers of --search turned."""
        network = use_network(ladder, rung, path)
        return levers(QBeamConfig, args.search, network.search.cfg)

    def _home_shape(self, args: argparse.Namespace, networks: dict[str, Path], in_browser: Callable[[Heuristic, Path], None]
                    ) -> tuple[Callable[[np.ndarray], Answer], list[np.ndarray], str, list[str]]:
        puzzle = get_bandaged(args.ladder)
        with user_input():
            try:
                solver = HomeShapeSolver.load(puzzle, args.shape, shape_only=args.shape_only)
            except SolveError as err:
                raise UsageError(str(err)) from err
            if args.shape is not None:
                in_browser(solver.shape, Path(args.shape))
            for rung, path in networks.items():
                if solver.ladder is None:
                    raise ValueError("--shape-only solves no rungs: leave out --use")
                in_browser(use_network(solver.ladder, rung, path, self._search(args, solver.ladder, rung, path)), path)
        if isinstance(solver.shape, RungQV) and args.search:
            solver.shape.search = QBeamSearch(levers(QBeamConfig, args.search, solver.shape.search.cfg))

        def solve(state: np.ndarray) -> Answer:
            found = solver.solve(state, args.shape_steps, args.beam, args.weight, args.time_limit)
            return Answer(len(found.word), found.per_rung, {"shape_moves": found.shape_moves, "home_moves": found.home_moves})

        states = list(puzzle.scrambles(solver.oracle, args.monitor)[1][:args.n])
        stages = ["shape", *([] if solver.ladder is None else [r.spec.name for r in solver.ladder.rungs])]
        return solve, states, "moves", stages


class Compare(Command):
    """Compare two reports state by state, which needs far fewer scrambles than comparing two means.

        python -m deeprubik compare runs/a.json runs/b.json

    The reports are those of evaluate or accept, on the same scrambles.
    """

    def arguments(self, ap: argparse.ArgumentParser) -> None:
        ap.add_argument("a", help="a report")
        ap.add_argument("b", help="the report it is compared with")

    def run(self, args: argparse.Namespace) -> None:
        with user_input():
            (a, metric, of_a), (b, other, of_b) = lengths_of(args.a), lengths_of(args.b)
        if metric and other and metric != other:
            raise UsageError(f"{args.a} counts {metric}, {args.b} counts {other}")
        if of_a[1:] != of_b[1:]:
            raise UsageError(f"the reports are about different scrambles (seed and depths): {of_a} and {of_b}")
        print(paired(a, b).describe(Path(args.a).stem, Path(args.b).stem, metric or other))
