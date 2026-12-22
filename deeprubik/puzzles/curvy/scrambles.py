"""Test states from the simulator's own scramble generator (Cube_Modeling ``tools/export/partial/scrambles.gen.ts``).

The Curvy Copter Plus cannot be scrambled by random turns alone: the simulator scrambles it the way the user does
by hand, with half turns, the corner-swapping combo, the triangle-splitting algorithm, the shape-shifting
algorithm and then free jumbling. Those states are test inputs only; nothing here is learned from them.

``load_scrambles`` reads the file, turns each final state into a pose per piece (the oracle's ids) and replays
every scramble move with the oracle: each move must be what the oracle resolves its token to (same axis, same
exact turn), and the replay must end on the same poses as the simulator. So every test state is also a check of
the oracle against the simulator on states no random walk was sampled from.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from deeprubik.puzzles.curvy.oracle import NTOK, CurvyOracle
from deeprubik.utils.paths import ROOT  # noqa: E402

VARIANT_DIR = {"curvy_copter": "curvy-copter", "curvy_copter_plus": "curvy-copter-plus"}


class ScrambleMismatch(AssertionError):
    """The oracle disagrees with the simulator on a scramble move or its final state."""


def scrambles_path(name: str) -> Path:
    return ROOT.parent / "Cube_Modeling" / "tools" / "export" / "out" / "partial" / VARIANT_DIR[name] / "scrambles.json"


def load_scrambles(oracle: CurvyOracle, path: str | Path | None = None) -> dict:
    """The simulator's scrambles as oracle states, every move replayed and checked. Returns ``states`` (S, n_pieces),
    ``words`` (the oracle's turn ids), ``texts``, ``cube_shape`` and the move counts."""
    path = Path(path) if path else scrambles_path(oracle.name)
    data = json.loads(path.read_text())
    if data["format"] != "curvy-scrambles/1":
        raise ValueError(f"{path}: unknown format {data['format']!r}")
    h = oracle.facts.header
    den = float(h["denominator"])
    rot = np.asarray([p["rotation"] for p in h["poses"]], dtype=np.float64) / den
    pose_kind = np.asarray([p["kind"] for p in h["poses"]])
    piece_kind = np.asarray([p["kind"] for p in h["pieces"]])
    home = np.asarray(data["home"], dtype=np.float64).reshape(-1, 3, 3)
    if len(home) != oracle.n_pieces:
        raise ValueError(f"{path}: {len(home)} pieces, the facts have {oracle.n_pieces}")
    # the home state must map to the home poses
    edges = list(h["edges"])
    turn_axis = oracle.turn_axis.cpu().numpy()
    turn_cs = np.asarray([[t["cos"], t["sin"]] for t in h["turns"]], dtype=np.float64)

    def poses_of(orient: np.ndarray) -> np.ndarray:
        xf = orient.reshape(-1, 3, 3)                                                   # the engine's matrix(i)
        out = np.empty(len(xf), dtype=np.int64)
        for i, m in enumerate(xf):
            cand = np.flatnonzero(pose_kind == piece_kind[i])
            d = np.abs(rot[cand] - m).max(axis=(1, 2))
            j = int(np.argmin(d))
            if d[j] > 1e-6:
                raise ScrambleMismatch(f"piece {i}'s orientation is no pose of the facts (off by {d[j]:.2e})")
            out[i] = cand[j]
        return out

    if not np.array_equal(poses_of(home), oracle.home_pieces.cpu().numpy()):
        raise ScrambleMismatch("the simulator's home state is not the facts' home")
    scr = data["scrambles"]
    S, L = len(scr), max(len(sc["moves"]) for sc in scr)
    tok = np.full((S, L), -1, dtype=np.int64)                     # every scramble in lockstep, padded
    cs = np.zeros((S, L, 2))
    for i, sc in enumerate(scr):
        for k, mv in enumerate(sc["moves"]):
            tok[i, k] = edges.index(mv["edge"]) * 3 + (2 if mv["kind"] == "half" else (0 if mv["dir"] > 0 else 1))
            cs[i, k] = (mv["c"], mv["s"])
    s = oracle.home(S)
    words = np.full((S, L), -1, dtype=np.int64)
    for k in range(L):
        act = np.flatnonzero(tok[:, k] >= 0)
        a_t = torch.as_tensor(act, device=oracle.device)
        turns = oracle.resolve(s[a_t])
        t = turns[torch.arange(len(act), device=oracle.device), torch.as_tensor(tok[act, k], device=oracle.device)]
        t = t.cpu().numpy()
        for j in np.flatnonzero(t < 0):
            i = act[j]
            raise ScrambleMismatch(f"scramble {scr[i]['seed']} move {k} ({scr[i]['moves'][k]}): the oracle blocks it, "
                                   "the simulator made it")
        bad = (turn_axis[t] != tok[act, k] // 3) | (np.abs(turn_cs[t] - cs[act, k]).max(axis=1) > 1e-6)
        for j in np.flatnonzero(bad):
            i = act[j]
            raise ScrambleMismatch(f"scramble {scr[i]['seed']} move {k}: the oracle turns {oracle.turn_names[t[j]]}, "
                                   f"the simulator {scr[i]['moves'][k]}")
        s[a_t] = oracle.apply(s[a_t], torch.as_tensor(t, device=oracle.device))
        words[act, k] = t
    got_all = s.cpu().numpy()
    shape_ok = oracle.is_home_shape(s).cpu().numpy()
    states, texts, shaped, lengths, word_list = [], [], [], [], []
    for i, sc in enumerate(scr):
        want = poses_of(np.asarray(sc["orient"], dtype=np.float64))
        got = got_all[i]
        if not np.array_equal(want, got):
            bad = np.flatnonzero(want != got)
            raise ScrambleMismatch(f"scramble {sc['seed']}: the replay ends on other poses than the simulator's "
                                   f"(pieces {bad.tolist()[:10]})")
        if bool(shape_ok[i]) != bool(sc["cube_shape"]):
            raise ScrambleMismatch(f"scramble {sc['seed']}: cube shape {sc['cube_shape']} in the simulator")
        states.append(got)
        word_list.append([int(x) for x in words[i] if x >= 0])
        texts.append(sc["text"])
        shaped.append(bool(sc["cube_shape"]))
        lengths.append(len(sc["moves"]))
    words = word_list
    return {"states": np.stack(states), "words": words, "texts": texts, "cube_shape": np.asarray(shaped),
            "lengths": np.asarray(lengths), "seeds": [sc["seed"] for sc in data["scrambles"]],
            "options": data["options"]}


__all__ = ["load_scrambles", "scrambles_path", "ScrambleMismatch", "NTOK"]
