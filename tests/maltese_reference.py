"""The Maltese token inputs as the 2.75 M piece-token network was trained on them: the regression reference.

``python tests/maltese_reference.py`` writes tests/data/maltese_token_reference.json from the code as it stands; it was
run on commit 8dc6e37, before the multi-puzzle refactor. ``tests/test_uniform_representation.py`` rebuilds the same
inputs with the current code and compares: every static tensor bit for bit (by hash), and the network's V on a fixed
batch of states (on a GPU, to bf16 rounding).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REFERENCE = ROOT / "tests" / "data" / "maltese_token_reference.json"
CHECKPOINT = ROOT / "data" / "universal" / "probe" / "maltese" / "pieces_vonly_192x4_382min_w1024.pt"
SPEC_FIELDS = ("goal", "tok", "rel", "match_mask", "src", "add", "dest", "shift", "cost", "moved", "phi", "dist", "gen",
               "pg", "gg", "ag", "act")
PIECE_FIELDS = ("orbit", "goal", "radix", "tok", "rel", "home", "cand", "turn", "share", "dest", "moved", "lut_dest",
                "phi", "gen", "pg", "gg", "ag", "act")


def digest(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha1(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()[:16]


def maltese_pair(device: str):
    """The Maltese task exactly as scripts/probe_qhead.py builds it (ladder 'learned', radius 7, piece tokens)."""
    from core.ladder import Ladder
    from core.perm_model import build_point_model
    from core.pieces import build_piece_spec
    from core.structure import analyse
    from core.tokens import TorchPair, build_token_spec, geometry_for
    from core.whole import WholePuzzle
    from puzzles.registry import get_puzzle

    entry = get_puzzle("maltese")
    model = build_point_model(entry.build())
    ladder = Ladder(model, analyse(model), entry.ladders()["learned"], mitm_radius=7, log=lambda _m: None)
    ladder.build(cache_dir=entry.cache_dir("learned", 7))
    wp = WholePuzzle(ladder, mask="rung")
    frames, empty, axes = geometry_for(entry.name)
    spec = build_token_spec(wp, frames, empty, name=entry.name, axes=axes)
    pieces = build_piece_spec(wp, frames, axes)
    return spec, pieces, TorchPair(wp, spec, device, pieces=pieces)


def fixed_states(tp, n: int = 64, steps: int = 60, seed: int = 0) -> torch.Tensor:
    """n states by random actions from the goal, the same on every machine (numpy draws the actions)."""
    rng = np.random.default_rng(seed)
    x = tp.tq.goal_batch(n)
    for _ in range(steps):
        a = torch.as_tensor(rng.integers(0, len(tp.wp.actions), n), device=x.device)
        x = tp.tq.step(x, a)
    return x


def network_values(tp, states: torch.Tensor) -> np.ndarray:
    from core.token_net import TokenNet, TokenNetConfig, TokenValue

    saved = torch.load(CHECKPOINT, map_location=tp.device, weights_only=False)
    net = TokenNet(TokenNetConfig(**saved["config"])).to(tp.device)
    net.load_state_dict(saved["net"])
    net.eval()
    tv = TokenValue(net, tp, None)
    with torch.no_grad(), tv._autocast():
        _, _, r = net.encode(*tv.inputs(states))
    return r.float().cpu().numpy()


def build_reference(device: str) -> dict:
    spec, pieces, tp = maltese_pair(device)
    states = fixed_states(tp)
    return {"commit": "8dc6e37",
            "spec": {f: digest(getattr(spec, f)) for f in SPEC_FIELDS},
            "pieces": {f: digest(getattr(pieces, f)) for f in PIECE_FIELDS},
            "states": digest(states.cpu().numpy()),
            "r": network_values(tp, states).round(5).tolist() if device == "cuda" else None}


if __name__ == "__main__":
    ref = build_reference("cuda" if torch.cuda.is_available() else "cpu")
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE.write_text(json.dumps(ref, indent=1))
    print(f"written {REFERENCE}: {len(ref['spec'])} spec and {len(ref['pieces'])} piece tensors, "
          f"{'with' if ref['r'] else 'without'} network values")
