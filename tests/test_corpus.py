"""The corpus exporter (tools/pg_export, cubing.js PuzzleGeometry) and the compiler, end to end.

Skipped when Node or the exporter's packages are missing (``cd tools/pg_export && npm install``)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from deeprubik.algebra.groupoid import group_order
from deeprubik.algebra.perm_model import build_point_model
from deeprubik.io.geometry import compile_geometry, load_geometry
from deeprubik.solvers.corpus import KNOWN_ORDERS, family

TOOL = Path(__file__).resolve().parents[1] / "tools" / "pg_export"
pytestmark = pytest.mark.skipif(shutil.which("node") is None or not (TOOL / "node_modules" / "cubing").exists(),
                                reason="node and tools/pg_export/node_modules are needed")


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("pg")
    for desc, name in (("c f 0", "2x2x2"), ("c f 0.333333333333333", "3x3x3"), ("c v 0", "skewb"),
                       ("t v 0.333333333333333 v 1.66666666666667", "pyraminx")):
        subprocess.run(["node", "export.mjs", "--desc", desc, "--name", name, "--out", str(out)], cwd=TOOL, check=True,
                       capture_output=True)
    return out


@pytest.mark.parametrize("name", ["2x2x2", "3x3x3", "skewb", "pyraminx"])
def test_exported_puzzles_compile_to_their_published_group_orders(exported, name) -> None:
    compiled = compile_geometry(load_geometry(exported / f"pgd_{name}.json"))
    model = build_point_model(compiled.puzzle)
    assert group_order(list(model.gens), model.n) == KNOWN_ORDERS[f"pg_{name}"]


def test_the_reference_piece_never_moves(exported) -> None:
    compiled = compile_geometry(load_geometry(exported / "pgd_3x3x3.json"))
    idx = compiled.puzzle.idx
    fixed = (idx == np.arange(idx.shape[1])[None, :]).all(0)
    assert fixed.sum() == 3                         # the three stickers of the fixed corner, and nothing else


def test_family_reads_the_solid_and_cut_types() -> None:
    assert family("c f 0.333 v 0.5")["family"] == "cube:f+v"
    assert family("d f 0.7")["family"] == "dodecahedron:f"
    assert family("hello")["family"] == "other"
