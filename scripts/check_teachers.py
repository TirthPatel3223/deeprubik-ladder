"""Which teachers have passed their test? 50 random states, each scrambled by 2,000 to 5,000 random moves, solved by the
teacher's own search with every solution replayed (core/teacher_check.py).

    python scripts/check_teachers.py                     # the training set and the held-out puzzle, from the reports
    python scripts/check_teachers.py --tasks pilot --build

Without --build only the reports are read. With --build every task is built as the trainer builds it, and a report
counts only if it names the teacher as it is now (a teacher retrained after its test fails the check). Exit code 0 when
every teacher passed. scripts/distil_multi.py --require-teachers runs the same check before training.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import teacher_check  # noqa: E402
from distil_multi import TASKS, parse_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="full,holdout")
    ap.add_argument("--build", action="store_true", help="build each task and check the report names its teacher")
    args = ap.parse_args()
    names = parse_tasks(args.tasks)
    fps = {}
    if args.build:
        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for name in names:
            try:
                fps[name] = TASKS[name][1](dev, lambda _m: None).teacher_fingerprint
            except Exception as e:                         # a teacher not trained yet cannot be built
                print(f"  {name}: cannot build ({type(e).__name__}: {e})", flush=True)
                fps[name] = "unbuildable"
    ok, lines = teacher_check.verify(names, fps)
    print("teacher tests (50 states, 2,000-5,000 random moves each):")
    print("\n".join(lines))
    print("all passed" if ok else "NOT all passed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
