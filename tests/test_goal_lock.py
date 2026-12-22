"""The goal-locking rule (deeprubik/io/goal_lock.py): lock a piece only where the moves could otherwise turn the whole puzzle."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deeprubik.io.goal_lock import choose_lock, natural_sides

PG = Path(__file__).resolve().parents[1] / "data" / "corpus" / "pg"


def exported(name: str) -> dict:
    """The exporter's (locked) version of a corpus puzzle."""
    for p in (PG / f"{name}.locked.json", PG / f"{name}.json"):
        if p.exists():
            return json.loads(p.read_text())
    pytest.skip(f"corpus file {name} not exported here (data/corpus is not versioned)")


def stats(data: dict) -> tuple[int, int, int]:
    """(points no move touches, piece tokens, moves)."""
    from deeprubik.algebra.perm_model import build_point_model
    from deeprubik.algebra.structure import analyse
    from deeprubik.io.geometry import compile_geometry, geometry_from_dict

    model = build_point_model(compile_geometry(geometry_from_dict(data)).puzzle)
    gens = np.asarray(model.gens)
    fixed = int(np.all(gens == np.arange(gens.shape[1])[None], axis=0).sum())
    st = analyse(model)
    return fixed, sum(st.feature(o, "full").n_slots for o in range(len(st.orbits))), len(gens)


def test_odd_cube_keeps_its_centres() -> None:
    """3x3x3: unlocked; the six centres never move; 8 corners + 12 edges = 20 tokens; still 12 moves."""
    data = exported("pg_3x3x3")
    chosen, report = choose_lock(data)
    assert report["lock"] == "none"
    assert report["log10_natural"] == report["log10_locked"] == pytest.approx(19.636, abs=1e-3)
    fixed, tokens, moves = stats(chosen)
    assert (fixed, tokens, moves) == (6, 20, 12)
    assert stats(data)[:2] == (3, 22)                    # the locked export: a corner fixed, a centre "frame" orbit


def test_cuts_through_the_centre_keep_the_lock() -> None:
    """2x2x2 (and every deep-cut puzzle): a cut through the centre has no side away from it."""
    data = exported("pg_2x2x2")
    natural, through = natural_sides(data)
    assert through == len(data["moves"]) // 2 * 2 or through > 0
    chosen, report = choose_lock(data)
    assert report["lock"] == "kept" and chosen is data


def test_rule_is_idempotent() -> None:
    """Deciding from an already unlocked file changes nothing."""
    data = exported("pg_pyraminx")
    once, r1 = choose_lock(data)
    twice, r2 = choose_lock(once)
    assert r1["lock"] == "none" and r2["lock"] == "none"
    assert twice["moves"] == once["moves"]
