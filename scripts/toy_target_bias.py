"""Which Q-learning target rule gives unbiased values? Measured on the toy, where the exact cost-to-go is known.

    python scripts/toy_target_bias.py --minutes 4

For each rule, a small token network is trained from scratch for ``--minutes`` by core/token_q.py. Then:
- its V on fresh training states is compared with the exact cost-to-go (mean signed error, which is the bias,
  and RMS);
- the 16 test states (seed 1) are searched with its Q head, and the mean cost is compared with the optimum.

The rules (core.token_q.TokenQConfig) are:
- greedy: r learns the target of the online network's best action (the pure double estimator);
- min_top: the least target among the online top 4 (the default);
- min_top+all: as min_top, but every action of a phase with at most 8 actions (``all_below``);
- top8: the least among the online top 8.

The results are written to data/universal/toy_target_bias.json and summarised in docs/universal_network.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import AcceptanceConfig, deep_scrambles  # noqa: E402
from core.ladder import Ladder, RungFailure  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.structure import analyse  # noqa: E402
from core.token_net import TokenNet, TokenNetConfig  # noqa: E402
from core.token_q import TokenQ, TokenQConfig, TokenSolver  # noqa: E402
from core.tokens import TorchPair, build_token_spec  # noqa: E402
from core.whole import PhaseSampler, TorchBaseline, WholeConfig, WholePuzzle  # noqa: E402
from puzzles.toy.two_face_corners import LADDER, build_two_face_corners  # noqa: E402
from tests.test_whole import exact_values  # noqa: E402

RULES = {
    "greedy": dict(v_target="greedy"),
    "min_top": dict(v_target="min_top"),
    "min_top+all": dict(v_target="min_top", all_below=8),
    "top8": dict(v_target="min_top", top=8),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=4.0)
    ap.add_argument("--rules", default=",".join(RULES))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
    puzzle = build_two_face_corners()
    model = build_point_model(puzzle)
    ladder = Ladder(model, analyse(model), LADDER, mitm_radius=4, log=lambda _m: None).build()
    wp = WholePuzzle(ladder)
    tp = TorchPair(wp, build_token_spec(wp), dev)
    _, keys, J = exact_values(wp)
    quot, s_slots = wp.quotient, tp.n_slots

    def exact(states: torch.Tensor) -> torch.Tensor:
        pos = np.searchsorted(keys, quot.pack(states[:, :s_slots].cpu().numpy()))
        return torch.as_tensor(J[pos], dtype=torch.float32, device=states.device)

    scrambles = deep_scrambles(AcceptanceConfig(n_states=16, seed=1), puzzle.num_moves)
    optimum = float(np.mean([float(exact(tp.pair_from_visible(puzzle.apply_word(puzzle.goal, m))[None])[0])
                             for _d, m in scrambles]))
    results = {"optimum": optimum, "rules": {}}
    for name in [r for r in args.rules.split(",") if r]:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        wcfg = WholeConfig(baseline="none")
        sampler = PhaseSampler(tp, wcfg, lambda _m: None)
        sampler.measure_walks()
        d = np.asarray(wcfg.depths, dtype=float)
        wcfg.phase_weights = tuple((d / d.sum()).tolist())
        baseline = TorchBaseline("none", (), tp.tw)
        net = TokenNet(TokenNetConfig(d=64, layers=3, heads=4, d_effect=16, hidden=64)).to(dev)
        trainer = TokenQ(tp, net, baseline, sampler, TokenQConfig(states_per_update=8192, itrs_per_update=32,
                                                                  **RULES[name]), log=lambda _m: None)
        trainer.train(max_updates=10**9, time_limit=60 * args.minutes)
        states = sampler.sample(8192)
        live = ~tp.tq.is_goal(states)
        err = (trainer.online.value(states) - exact(states))[live]
        solver = TokenSolver(ladder, trainer.online, rerank=2, max_steps=200)
        costs = []
        for _d, moves in scrambles:
            try:
                _, per_phase = solver.solve(puzzle.apply_word(puzzle.goal, moves), beam=256, time_limit=20)
                costs.append(sum(per_phase))
            except RungFailure:
                pass
        row = {"updates": trainer.update, "bias": float(err.mean()), "rms": float(err.pow(2).mean().sqrt()),
               "solved": len(costs), "mean_cost": float(np.mean(costs)) if costs else None,
               "exact_mean": float(exact(states)[live].mean())}
        results["rules"][name] = row
        print(f"{name:12s} updates {row['updates']:4d}  bias {row['bias']:+6.2f}  RMS {row['rms']:5.2f}  "
              f"solved {row['solved']}/16  mean cost {row['mean_cost']}  (optimum {optimum:.2f})", flush=True)
    out = Path("data/universal/toy_target_bias.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
