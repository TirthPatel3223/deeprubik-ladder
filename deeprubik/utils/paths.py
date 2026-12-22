"""Where the project's data lives.

Paths inside the package are relative to the repository root, so every command works from any directory. Set
``DEEPRUBIK_ROOT`` to keep the data (``data/``, ``runs/``) somewhere else, for example on a Colab drive.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DEEPRUBIK_ROOT", PACKAGE.parent))
DATA = ROOT / "data"
CORPUS = DATA / "corpus"            # puzzles of cubing.js (tools/pg_export) and their ladders
