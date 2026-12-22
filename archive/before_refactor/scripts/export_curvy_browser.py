"""Export the Curvy Copter Plus legality oracle for the browser solver (tools/browser_solver/curvy_oracle.mjs).

    python scripts/export_curvy_browser.py

The Python oracle (puzzles/curvy/oracle.py) decides which turn each of the 36 move tokens makes with dense
matrix products over all 696 poses, which suits a GPU and is slow on a CPU. A state occupies only 68 poses, so the
browser does the same test sparsely: for unlocking, the unlock-matrix columns each occupied pose touches; for
collisions, one 696-bit set per (axis, deep straddler, stop, direction) ANDed with the occupied poses, only at
the stops the unlocking chose. This writes those tables, and test vectors (states and the Python oracle's answers)
that tools/browser_solver/test_curvy.mjs checks the JavaScript against.

Writes data/qrung/curvy_copter_plus/onnx/curvy_oracle.json (header and small tables), curvy_oracle.bin (the large
tables, little-endian, offsets in the header) and curvy_oracle_tests.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from puzzles.curvy.oracle import NAX, NTOK, CurvyOracle, load_facts  # noqa: E402
from puzzles.curvy.scrambles import load_scrambles  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "qrung" / "curvy_copter_plus" / "onnx"


def main() -> None:
    o = CurvyOracle(load_facts("curvy_copter_plus"))
    X, T, TA, U, D = o.n_poses, o.n_turns, o.TA, o.U, o.D
    W = (X + 31) // 32
    blobs: list[tuple[str, np.ndarray]] = []

    # unlocking: per pose, the columns (a * 4 + k) * U + u where its unlock-matrix row is 1
    um = (o.unlock_mat.cpu().numpy() > 0.5)
    rows, cols = np.nonzero(um)
    ptr = np.zeros(X + 1, dtype=np.int32)
    np.add.at(ptr, rows + 1, 1)
    ptr = np.cumsum(ptr).astype(np.int32)
    blobs += [("unlock_ptr", ptr), ("unlock_col", cols.astype(np.int32))]
    # which turn index (0..TA-1) each candidate column (a, u) unlocks, -1 for padding
    ct = o.col_turn.cpu().numpy()                                       # (NAX, U, TA)
    col_turn = np.where(ct.any(axis=2), ct.argmax(axis=2), -1).astype(np.int32)
    # collisions: column ((a * D + s) * TA + tl) * 2 + d is the set of poses j that straddler s hits
    cm = (o.collide_mat.cpu().numpy() > 0.5)                            # (X, NAX * D * TA * 2)
    ncol = cm.shape[1]
    bits = np.zeros((ncol, W), dtype=np.uint32)
    jj, cc = np.nonzero(cm)
    np.bitwise_or.at(bits, (cc, jj // 32), (np.uint32(1) << (jj % 32).astype(np.uint32)))
    blobs.append(("collide_bits", bits.reshape(-1)))
    dest = o.dest[:, :T].cpu().numpy().astype(np.int16)                 # (X, T), -2: outside the tables
    blobs.append(("dest", dest.reshape(-1)))

    home_pose = o.home_placement_mask[o.pose_placement].cpu().numpy().astype(np.uint8)
    header = {
        "format": "curvy-oracle/1", "puzzle": "curvy_copter_plus",
        "n_poses": X, "n_pieces": o.n_pieces, "n_turns": T, "NAX": NAX, "NTOK": NTOK, "TA": TA, "U": U, "D": D,
        "words": W, "blocked": -1,
        "turn_of": o.turn_of.cpu().numpy().tolist(),                     # (NAX, TA), -1 padding
        "rank": np.minimum(o.rank.cpu().numpy(), 1 << 20).tolist(),       # (NAX, 2, TA), 1 << 20: not usable
        "half": o.half.cpu().numpy().tolist(),                           # (NAX,)
        "col_turn": col_turn.tolist(),                                   # (NAX, U)
        "deep_idx": o.deep_idx.cpu().numpy().tolist(),                   # (NAX, D), n_poses: none
        "home_pose": home_pose.tolist(),                                 # (X,) 1: pose is in a home placement
        "home_pieces": o.home_pieces.cpu().numpy().tolist(),
        "turn_inverse": o.turn_inverse.cpu().numpy().tolist(),
        "blobs": {},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    off = 0
    with open(OUT / "curvy_oracle.bin", "wb") as f:
        for name, arr in blobs:
            b = np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes()
            header["blobs"][name] = {"offset": off, "dtype": arr.dtype.name, "length": int(arr.size)}
            f.write(b)
            pad = (-len(b)) % 8
            f.write(b"\0" * pad)
            off += len(b) + pad
    (OUT / "curvy_oracle.json").write_text(json.dumps(header))

    # test vectors: home, the 50 acceptance scrambles, random walks of several lengths
    g = torch.Generator(device=o.device).manual_seed(7)
    sc = load_scrambles(o)
    states = [o.home(1), torch.as_tensor(np.asarray(sc["states"][:50]), device=o.device).long()]
    for n in (1, 3, 10, 40, 200):
        states.append(o.walk(40, n, generator=g))
    states = torch.cat(states)
    res = o.resolve(states)
    kids = o.apply(states.repeat_interleave(NTOK, 0), torch.where(res >= 0, res, -1).reshape(-1))
    tests = {"states": states.cpu().numpy().tolist(), "resolve": res.cpu().numpy().tolist(),
             "home_shape": o.is_home_shape(states).cpu().numpy().astype(int).tolist(),
             # per (state, token) a checksum of the child: sum over pieces of (pose + 1) * (piece + 1)
             "children_sum": ((kids + 1) * torch.arange(1, o.n_pieces + 1, device=o.device)).sum(-1)
             .reshape(states.shape[0], NTOK).cpu().numpy().tolist(),
             "scrambles": np.asarray(sc["states"]).tolist()}
    (OUT / "curvy_oracle_tests.json").write_text(json.dumps(tests))
    print(json.dumps({"bin_bytes": off, "unlock_entries": int(cols.size), "collide_columns": int(ncol), "words": W,
                      "tests": int(states.shape[0]), "out": str(OUT)}))


if __name__ == "__main__":
    main()
