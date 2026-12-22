"""Find the loops of the LanLan Sunflower Cube (ball.ts) and put them beside its engine export, where ``collect`` reads them.

    python tools/sunflower_loops/run.py [--depth 5] [--out loops.json]

Needs node, and Cube_Modeling with its packages and the engine exporters (its branch ``engine-adapters-minx``): ``--cube`` or the
environment variable ``CUBE_MODELING`` is the folder of that checkout.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", type=Path, default=os.environ.get("CUBE_MODELING", ROOT.parent / "Cube_Modeling"))
    ap.add_argument("--depth", type=int, default=5, help="turns from the solved shape (5: 1.6 million shapes, 600 MB)")
    ap.add_argument("--out", type=Path, default=exports_folder() / "lanlan-sunflower-cube" / LOOPS_FILE)
    args = ap.parse_args()
    cube, node = Path(args.cube).resolve(), shutil.which("node")
    if node is None or not (cube / "tools/export/engine/adapters/lanlan-sunflower-cube.ts").exists():
        raise SystemExit(f"needs node, and the engine exporters in {cube}")
    with tempfile.TemporaryDirectory() as tmp:
        program = Path(tmp) / "ball.mjs"
        options = {"input": str(Path(__file__).resolve().with_name("ball.ts")), "platform": "node",
                   "resolve": {"alias": {"@cube": cube.as_posix()}}, "output": {"file": str(program), "format": "esm"}}
        bundle = f"import('rolldown').then((r) => r.build({json.dumps(options)}))"     # the bundler that comes with its vite
        subprocess.run([node, "-e", bundle], cwd=cube, check=True)
        subprocess.run([node, "--max-old-space-size=6000", str(program), str(args.out.resolve()), str(args.depth)], check=True)


if __name__ == "__main__":
    main()
