"""The Curvy Copter Plus's legality oracle as tables for the browser (``tools/browser_solver/curvy_oracle.mjs``).

The Python oracle (``deeprubik/puzzles/curvy/oracle.py``) decides which turn each move token makes with dense matrix
products over all 696 poses, which suits a GPU and is slow on a processor. A state occupies only 68 poses, so the browser
does the same test sparsely: for unlocking, it reads the columns of the unlock matrix that each occupied pose touches;
for collisions, one set of 696 bits per (axis, deep straddler, stop, direction), only at the stops the unlocking chose.

``export_oracle`` writes ``curvy_oracle.json`` (a header with the small tables), ``curvy_oracle.bin`` (the large tables,
little-endian, at the offsets in the header) and ``curvy_oracle_tests.json``: states with this oracle's answers, which
``test_curvy.mjs`` compares with the JavaScript.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deeprubik.puzzles.curvy.oracle import NAX, NTOK, CurvyOracle

FORMAT = "curvy-oracle/1"
NEVER = 1 << 20                                 # the rank of a stop that cannot be used


def _unlocking(oracle: CurvyOracle) -> dict[str, np.ndarray]:
    """For each pose, the columns (axis * 4 + kind) * U + candidate where its row of the unlock matrix is 1."""
    rows, columns = np.nonzero(oracle.unlock_mat.cpu().numpy() > 0.5)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=oracle.n_poses))])
    return {"unlock_ptr": ptr.astype(np.int32), "unlock_col": columns.astype(np.int32)}


def _collisions(oracle: CurvyOracle) -> np.ndarray:
    """For each column ((axis * D + straddler) * TA + stop) * 2 + direction, the poses that straddler hits, as bits."""
    hits = oracle.collide_mat.cpu().numpy() > 0.5
    bits = np.zeros((hits.shape[1], (oracle.n_poses + 31) // 32), dtype=np.uint32)
    poses, columns = np.nonzero(hits)
    np.bitwise_or.at(bits, (columns, poses // 32), np.uint32(1) << (poses % 32).astype(np.uint32))
    return bits


def _test_states(oracle: CurvyOracle, scrambles: np.ndarray, seed: int = 7) -> dict[str, Any]:
    gen = torch.Generator(device=oracle.device).manual_seed(seed)
    states = torch.cat([oracle.home(1), torch.as_tensor(scrambles[:50], device=oracle.device).long(),
                        *(oracle.walk(40, n, generator=gen) for n in (1, 3, 10, 40, 200))])
    turns = oracle.resolve(states)
    children = oracle.apply(states.repeat_interleave(NTOK, 0), torch.where(turns >= 0, turns, -1).reshape(-1))
    checksum = ((children + 1) * torch.arange(1, oracle.n_pieces + 1, device=oracle.device)).sum(-1)
    return {"states": states.tolist(), "resolve": turns.tolist(), "home_shape": oracle.is_home_shape(states).int().tolist(),
            "children_sum": checksum.reshape(-1, NTOK).tolist(), "scrambles": scrambles.tolist()}


def export_oracle(oracle: CurvyOracle, scrambles: np.ndarray, folder: str | Path) -> dict[str, Any]:
    """Write the three files. ``scrambles`` are deep states (poses) for the tests."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    unlocks = oracle.col_turn.cpu().numpy()                                      # (axes, candidates, stops)
    bits = _collisions(oracle)
    tables = {**_unlocking(oracle), "collide_bits": bits.reshape(-1),
              "dest": oracle.dest[:, :oracle.n_turns].cpu().numpy().astype(np.int16).reshape(-1)}       # -2: outside the tables
    header = {
        "format": FORMAT, "puzzle": oracle.name, "n_poses": oracle.n_poses, "n_pieces": oracle.n_pieces,
        "n_turns": oracle.n_turns, "NAX": NAX, "NTOK": NTOK, "TA": oracle.TA, "U": oracle.U, "D": oracle.D,
        "words": bits.shape[1], "blocked": -1,
        "turn_of": oracle.turn_of.tolist(),                                      # (axes, stops), -1 padding
        "rank": oracle.rank.clamp(max=NEVER).tolist(),                           # (axes, 2, stops)
        "half": oracle.half.tolist(),
        "col_turn": np.where(unlocks.any(axis=2), unlocks.argmax(axis=2), -1).tolist(),
        "deep_idx": oracle.deep_idx.tolist(),                                    # (axes, D), n_poses: none
        "home_pose": oracle.home_placement_mask[oracle.pose_placement].int().tolist(),
        "home_pieces": oracle.home_pieces.tolist(), "turn_inverse": oracle.turn_inverse.tolist(), "blobs": {}}
    offset = 0
    with (folder / "curvy_oracle.bin").open("wb") as f:
        for name, table in tables.items():
            header["blobs"][name] = {"offset": offset, "dtype": table.dtype.name, "length": int(table.size)}
            raw = table.astype(table.dtype.newbyteorder("<")).tobytes()
            raw += b"\0" * (-len(raw) % 8)
            f.write(raw)
            offset += len(raw)
    (folder / "curvy_oracle.json").write_text(json.dumps(header), encoding="utf-8")
    tests = _test_states(oracle, scrambles)
    (folder / "curvy_oracle_tests.json").write_text(json.dumps(tests), encoding="utf-8")
    return {"bytes": offset, "unlock_entries": int(tables["unlock_col"].size), "collision_sets": int(bits.shape[0]),
            "test_states": len(tests["states"])}
