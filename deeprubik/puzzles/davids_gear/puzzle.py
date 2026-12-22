"""David's Gear Cube from its exported tables (``tables.json``, made from its 3D model).

U, F and L are rigid turns. G twists every corner about its own diagonal and turns the centres, so it is not one rotation and
has no axis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from deeprubik.io.geometry import Placement, rigid_axes
from deeprubik.io.tables import load_tables
from deeprubik.sim.gather import GatherPuzzle

TABLES = Path(__file__).with_name("tables.json")
FACE_NORMALS = {"U": (0, 1, 0), "D": (0, -1, 0), "F": (0, 0, 1), "B": (0, 0, -1), "R": (1, 0, 0), "L": (-1, 0, 0)}


def build_davids_gear() -> GatherPuzzle:
    return load_tables(TABLES)[0]


def davids_gear_placement() -> Placement:
    """Each position's real sticker centroid (``centroid_3d``, not the unit-sphere projection, so the radii vary as the Maltese's
    do) and its face's outward normal, and the axes of the moves that are rigid turns."""
    positions = sorted(json.loads(TABLES.read_text())["positions"], key=lambda row: row["index"])
    centres = np.array([row["centroid_3d"] for row in positions], dtype=float)
    normals = np.array([FACE_NORMALS[row["face"]] for row in positions], dtype=float)
    return Placement(np.concatenate([centres, normals], 1), None, rigid_axes(build_davids_gear(), centres))
