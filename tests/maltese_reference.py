"""The Maltese token inputs as the 2.75 M piece-token network was trained on them: the regression reference.

``python -m tests.maltese_reference`` writes tests/data/maltese_token_reference.json from the code as it stands; it was run on
commit 8dc6e37, before one network served many puzzles. ``tests/test_uniform_representation.py`` rebuilds the same
inputs with the current code and compares: every static tensor bit for bit (by hash), and the network's V on a fixed
batch of states (on a GPU, to bf16 rounding).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from deeprubik.tokens.env import PairedEnv
from deeprubik.tokens.heuristic import load_network
from deeprubik.tokens.tasks import paired_env
from deeprubik.tokens.value import TokenValue
from deeprubik.utils.paths import DATA
from deeprubik.whole.shaping import Baseline, ShapingConfig
from deeprubik.whole.sources import PuzzleSource

REFERENCE = Path(__file__).parent / "data" / "maltese_token_reference.json"
CHECKPOINT = DATA / "universal" / "probe" / "maltese" / "pieces_vonly_192x4_382min_w1024.pt"
SPEC_FIELDS = ("goal", "tok", "rel", "match_mask", "src", "add", "dest", "shift", "cost", "moved", "phi", "dist", "gen",
               "pg", "gg", "ag", "act")
PIECE_FIELDS = ("orbit", "goal", "radix", "tok", "rel", "home", "cand", "turn", "share", "dest", "moved", "lut_dest",
                "phi", "gen", "pg", "gg", "ag", "act")


def digest(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha1(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()[:16]


def maltese_env(device: str) -> PairedEnv:
    """The Maltese with its 'learned' ladder at radius 7, and piece tokens."""
    return paired_env(PuzzleSource.registered("maltese"), device, pieces=True)


def fixed_states(env: PairedEnv, n: int = 64, steps: int = 60, seed: int = 0) -> torch.Tensor:
    """n states by random actions from the goal, the same on every machine (numpy draws the actions)."""
    rng = np.random.default_rng(seed)
    x = env.goal_batch(n)
    for _ in range(steps):
        x = env.step(x, torch.as_tensor(rng.integers(0, len(env.wp.actions), n), device=x.device))
    return x


def network_values(env: PairedEnv, states: torch.Tensor) -> np.ndarray:
    value = TokenValue(load_network(CHECKPOINT, env.device), env, Baseline(ShapingConfig(), env))
    with torch.no_grad(), value.autocast():
        r = value.encode(states).r
    return r.float().cpu().numpy()


def build_reference(device: str) -> dict:
    env = maltese_env(device)
    states = fixed_states(env)
    return {"commit": "8dc6e37",
            "spec": {f: digest(getattr(env.spec, f)) for f in SPEC_FIELDS},
            "pieces": {f: digest(getattr(env.pieces.spec, f)) for f in PIECE_FIELDS},
            "states": digest(states.cpu().numpy()),
            "r": network_values(env, states).round(5).tolist() if device == "cuda" else None}


if __name__ == "__main__":
    ref = build_reference("cuda" if torch.cuda.is_available() else "cpu")
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE.write_text(json.dumps(ref, indent=1))
    print(f"written {REFERENCE}: {len(ref['spec'])} spec and {len(ref['pieces'])} piece tensors, "
          f"{'with' if ref['r'] else 'without'} network values")
