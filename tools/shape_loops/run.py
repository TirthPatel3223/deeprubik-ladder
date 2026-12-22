"""Find the loops of a puzzle that changes shape (ball.ts) and put them beside its engine export, where ``collect`` reads them.

    python tools/shape_loops/run.py sunflower [--depth 5] [--out loops.json]
    python tools/shape_loops/run.py andromeda

With ``--parts n`` (Andromeda: 5) n processes, of 1 GB each, look one turn further than ``--depth``, for the loops of 2 depth +
1 turns. Those that move at most two kinds of piece are kept, and for every parity those that move the fewest pieces. Loops that
are in the file already are kept unless there are shorter ones. Needs node, and Cube_Modeling with its packages and the engine
exporters (its branch ``engine-adapters-minx``): ``--cube`` or the environment variable ``CUBE_MODELING`` is the folder of that
checkout.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from deeprubik.puzzles.collection import LOOPS_FILE, exports_folder
from deeprubik.utils.paths import ROOT

PUZZLES = {"sunflower": ("lanlan-sunflower-cube", 5, 0), "andromeda": ("lanlan-andromeda-cube", 4, 5)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("puzzle", choices=PUZZLES)
    ap.add_argument("--cube", type=Path, default=os.environ.get("CUBE_MODELING", ROOT.parent / "Cube_Modeling"))
    ap.add_argument("--depth", type=int, help="turns from the solved shape (default: what has been run)")
    ap.add_argument("--parts", type=int, help="processes that look one turn further; 0: do not (default: what has been run)")
    ap.add_argument("--out", type=Path, help="default: beside the engine export")
    args = ap.parse_args()
    name, depth, parts = PUZZLES[args.puzzle]
    depth, parts = args.depth or depth, parts if args.parts is None else args.parts
    cube, node, here = Path(args.cube).resolve(), shutil.which("node"), Path(__file__).resolve().parent
    if node is None or not (cube / f"tools/export/engine/adapters/{name}.ts").exists():
        raise SystemExit(f"needs node, and the engine exporters in {cube}")
    known = exports_folder() / name / LOOPS_FILE
    with tempfile.TemporaryDirectory() as tmp:
        program = Path(tmp) / "ball.mjs"
        options = {"input": str(here / "ball.ts"), "platform": "node",
                   "resolve": {"alias": {"@cube": cube.as_posix(), "@puzzle": (here / f"{args.puzzle}.ts").as_posix()}},
                   "output": {"file": str(program), "format": "esm"}}
        bundle = f"import('rolldown').then((r) => r.build({json.dumps(options)}))"     # the bundler that comes with its vite
        subprocess.run([node, "-e", bundle], cwd=cube, check=True)
        start = [node, "--max-old-space-size=6000", str(program)]
        found = [Path(tmp) / f"part{k}.json" for k in range(parts)]
        runs = [subprocess.Popen([*start, str(f), str(depth), "", f"{k}/{parts}"]) for k, f in enumerate(found)]
        if any([run.wait() for run in runs]):
            raise SystemExit("a part failed")
        subprocess.run([*start, str((args.out or known).resolve()), str(depth), ",".join(map(str, [known, *found]))], check=True)


if __name__ == "__main__":
    main()
