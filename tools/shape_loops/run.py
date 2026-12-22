"""Find the loops of a puzzle that changes shape and put them beside its engine export, where ``collect`` reads them.

    python tools/shape_loops/run.py lanlan-sunflower-cube [--depth 5] [--out loops.json]
    python tools/shape_loops/run.py lanlan-andromeda-cube
    python tools/shape_loops/run.py cuboid-3x3x5-trio

There are two ways to look. A puzzle with a file here (``GEOMETRY``) is searched with its engine's geometry (ball.ts), which knows
every turn, also those that the exporter's adapter leaves out, and shapes that only look different to the exporter. Of the others
(``TABLES``) the export's own tables are searched (search.py), and the loops then played on the engine (replay.ts).

With ``--parts n`` (Andromeda: 5) n processes, of 1 GB each, look one turn further than ``--depth``, for the loops of 2 depth +
1 turns. Those that move at most two kinds of piece are kept, and for every parity those that move the fewest pieces. ``--most``
is how many loops are kept (``choose`` in search.py). Loops that are in the file already are kept unless there are shorter ones.
Needs node, and Cube_Modeling with its packages and the engine exporters (its branch ``engine-adapters-minx``): ``--cube`` or
the environment variable ``CUBE_MODELING`` is the folder of that checkout.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import search

from deeprubik.puzzles.collection import LOOPS_FILE, exports_folder
from deeprubik.utils.paths import ROOT

# the file here, depth, parts, loops kept (0: all)
GEOMETRY = {"lanlan-sunflower-cube": ("sunflower", 5, 0, 0), "lanlan-andromeda-cube": ("andromeda", 4, 5, 0),
            "dayan-shuangfeiyan": ("shuangfeiyan", 5, 0, 0),
            "mf8-quantum-cube-v1": ("quantum", 10, 0, 2500), "mf8-quantum-cube-v2": ("quantum", 9, 0, 2500),
            "mf8-quantum-cube-v3": ("quantum", 10, 0, 2500), "mf8-quantum-cube-v4": ("quantum", 8, 0, 2500)}
# the adapter's file in Cube_Modeling, depth, loops kept
TABLES = {"cuboid-3x3x5-trio": ("cuboids", 5, 2500), "cuboid-3x5x7-extended": ("cuboids", 5, 2500),
          "4x4x3-mixup-plus": ("mixup-catalog", 5, 2500), "mf8-sun-cube-bandaged": ("mf8-sun-cubes", 7, 2500),
          "mfjs-meilong-skewb-mixup-3": ("mfjs-meilong-skewb-mixups", 7, 2500)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("puzzle", choices=[*GEOMETRY, *TABLES])
    ap.add_argument("--cube", type=Path, default=os.environ.get("CUBE_MODELING", ROOT.parent / "Cube_Modeling"))
    ap.add_argument("--depth", type=int, help="turns from the solved shape (default: what has been run)")
    ap.add_argument("--parts", type=int, help="processes that look one turn further; 0: do not (default: what has been run)")
    ap.add_argument("--most", type=int, help="loops to keep; 0: all (default: what has been run)")
    ap.add_argument("--out", type=Path, help="default: beside the engine export")
    args = ap.parse_args()
    name, cube, node = args.puzzle, Path(args.cube).resolve(), shutil.which("node")
    if node is None or not (cube / "tools/export/engine/adapters").exists():
        raise SystemExit(f"needs node, and the engine exporters in {cube}")
    here, known = Path(__file__).resolve().parent, exports_folder() / name / LOOPS_FILE
    out = (args.out or known).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        if name in TABLES:
            adapter, depth, most = TABLES[name]
            most = most if args.most is None else args.most
            program = bundle(node, cube, here / "replay.ts", cube / f"tools/export/engine/adapters/{adapter}.ts", Path(tmp))
            search.main(known.parent, args.depth or depth, most or 10 ** 9, Path(tmp) / "found.json")
            subprocess.run([*program, name, str(Path(tmp) / "found.json"), str(out), str(known)], check=True)
            return
        file, depth, parts, most = GEOMETRY[name]
        depth, parts = args.depth or depth, parts if args.parts is None else args.parts
        most = most if args.most is None else args.most
        program = bundle(node, cube, here / "ball.ts", here / f"{file}.ts", Path(tmp))
        os.environ["PUZZLE_ID"] = name
        found = [Path(tmp) / f"part{k}.json" for k in range(parts)]
        runs = [subprocess.Popen([*program, str(f), str(depth), "", f"{k}/{parts}"]) for k, f in enumerate(found)]
        if any([run.wait() for run in runs]):
            raise SystemExit("a part failed")
        subprocess.run([*program, str(out), str(depth), ",".join(map(str, [known, *found]))], check=True)
        if most:
            search.thin(out, known.parent, most, print)


def bundle(node: str, cube: Path, program: Path, puzzle: Path, folder: Path) -> list[str]:
    """The command that runs a program of this folder on a puzzle, made one file by the bundler in Cube_Modeling's vite."""
    out = folder / f"{program.stem}.mjs"
    options = {"input": str(program), "platform": "node",
               "resolve": {"alias": {"@cube": cube.as_posix(), "@puzzle": puzzle.as_posix()}},
               "output": {"file": str(out), "format": "esm"}}
    subprocess.run([node, "-e", f"import('rolldown').then((r) => r.build({json.dumps(options)}))"], cwd=cube, check=True)
    return [node, "--max-old-space-size=8000", str(out)]


if __name__ == "__main__":
    main()
