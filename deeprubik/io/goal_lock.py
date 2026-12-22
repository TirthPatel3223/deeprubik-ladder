"""One goal per puzzle: lock a piece only where the moves could otherwise turn the whole puzzle.

A puzzle must have exactly one solved state. If its moves can turn the whole puzzle, every reorientation of the
goal is a goal too (docs/autonomy.md; measured on a 2x2x2: 24 goals). The usual cure is to lock one piece: on an
even-layered cube no centre stays put, so one corner is kept fixed and only three faces turn (the Maltese Gear Cube
and David's Gear Cube are modelled that way).

The cubing.js exporter (tools/pg_export/export.mjs) locks the piece farthest from the centre on *every* puzzle: each
cut's half-space is the side away from that piece. Where pieces never move under the puzzle's own turns (the centres
of an odd cube, the Pyraminx's axial pieces) that lock is not needed and only distorts the puzzle: the centres become
a moving "frame" (an orbit of their own and an extra rung of 24 cosets on the 3x3x3), and one corner is frozen.

The rule here (the user's, 2026-11-30), decided from the moves alone:

1. take each cut's side away from the puzzle's centre (the centre of the solid is the origin of the export);
2. keep the exporter's lock instead if any cut passes through the centre (then neither side is "away"), or if the
   group of the natural moves is larger than the locked one's: then a whole-puzzle rotation is reachable and the
   goal would not be unique (4x4x4: 24x larger).

Equal group orders mean the two move sets reach the same number of arrangements of the labelled points, and since
the locked set's goal is unique, so is the natural one's. Each physical turn is one action either way: the exporter
gives a locked side's turn as the complementary block (on the 5x5x5, 4Uw for D), so only the frame in which the state
is written changes.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Callable

ZERO = 1e-9


def natural_sides(data: dict) -> tuple[dict, int]:
    """A copy of a ``puzzle-geometry/1`` export with every move's region on the side away from the centre, and the
    number of moves whose cut passes through the centre (left as they are)."""
    out = copy.deepcopy(data)
    through = 0
    for m in out["moves"]:
        r = m["region"]
        if abs(float(r["offset"])) <= ZERO:
            through += 1
        elif float(r["offset"]) < 0:                       # the region holds the centre: take the other side
            r["normal"] = [-float(x) for x in r["normal"]]
            r["offset"] = -float(r["offset"])
    return out, through


def group_log10(data: dict, origin: str = "the model") -> float:
    """log10 of the order of the group the moves generate on the labelled points (exact, Schreier-Sims)."""
    from deeprubik.algebra.perm_model import build_point_model, perm_group_order
    from deeprubik.io.geometry import compile_geometry, geometry_from_dict

    model = build_point_model(compile_geometry(geometry_from_dict(data, origin=origin)).puzzle)
    return math.log10(perm_group_order([tuple(int(x) for x in g) for g in model.gens]))


def choose_lock(data: dict, log: Callable[[str], None] | None = None) -> tuple[dict, dict]:
    """The export to use, and a report: ``{"lock": "none" | "kept", "reason": ..., "log10_locked": ...,
    "log10_natural": ...}``. With ``lock == "none"`` the returned data has the natural sides and records that in its
    ``source``; otherwise it is ``data`` unchanged."""
    log = log or (lambda _m: None)
    name = data.get("name", "puzzle")
    natural, through = natural_sides(data)
    report: dict = {"lock": "kept", "through_centre": through}
    if through:
        report["reason"] = f"{through} moves cut through the centre: neither side is away from it"
        log(f"{name}: lock kept ({report['reason']})")
        return data, report
    if natural["moves"] == data["moves"]:
        report["reason"] = "every move already turns the side away from the centre"
        report["lock"] = "none"
        log(f"{name}: nothing locked already")
        return data, report
    locked = group_log10(data, origin=name)
    free = group_log10(natural, origin=name + " (natural sides)")
    report.update(log10_locked=round(locked, 6), log10_natural=round(free, 6))
    if free > locked + 1e-9:
        report["reason"] = (f"the natural moves reach {10 ** (free - locked):.0f}x more arrangements: a whole-puzzle "
                            f"rotation is reachable, so the goal would not be unique")
        log(f"{name}: lock kept ({report['reason']})")
        return data, report
    report["lock"] = "none"
    report["reason"] = "same group order with the natural moves: the goal is unique without a lock"
    natural.setdefault("source", {})["goal_lock"] = {"lock": "none", "rule": "deeprubik/io/goal_lock.py",
                                                     "log10_order": report["log10_natural"]}
    log(f"{name}: unlocked ({report['reason']}, 10^{free:.2f})")
    return natural, report
