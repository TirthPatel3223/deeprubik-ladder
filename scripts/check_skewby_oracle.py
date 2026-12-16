"""Check the Skewby Copter Plus legality oracle against the exporter's check set and the simulator's scrambles.

    python scripts/check_skewby_oracle.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from puzzles.skewby.oracle import check_against_export, load_facts, replay_scrambles, SkewbyOracle  # noqa: E402


def main() -> None:
    facts = load_facts()
    h = facts.header
    print(f"facts from {facts.directory}: {len(h['poses'])} poses, {len(h['placements'])} placements, "
          f"{len(h['turns'])} turns, {len(h['tokens'])} tokens, seeds {h['seeds']}", flush=True)
    oracle = SkewbyOracle(facts)
    print(f"device {oracle.device}; {oracle.S} unlock columns; unknown (pose, turn) pairs {oracle.unknown_pairs}", flush=True)
    r = check_against_export(oracle)
    print("check set:", json.dumps(r), flush=True)
    s = replay_scrambles(oracle)
    print("scrambles:", json.dumps(s), flush=True)
    home = oracle.home()
    print("home shape:", bool(oracle.is_home_shape(home)[0]), "legal tokens at home:",
          int((oracle.resolve(home) >= 0).sum()), flush=True)
    # speed
    import time
    st = oracle.walk(4096, 30)
    torch.cuda.synchronize() if oracle.device.type == "cuda" else None
    t0 = time.perf_counter()
    for _ in range(5):
        oracle.resolve(st)
    torch.cuda.synchronize() if oracle.device.type == "cuda" else None
    dt = (time.perf_counter() - t0) / 5
    print(f"speed: {4096 / dt:,.0f} states/s with all {oracle.n_tokens} tokens; unknown moves met in the walk: "
          f"{oracle.unknown_moves}", flush=True)
    ok = r["token_mismatches"] == 0 and r["next_state_mismatches"] == 0 and s["wrong_final_state"] == 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
