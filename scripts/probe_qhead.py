"""Probe: can the token network's effect head rank children as well as valuing every child?

    python scripts/probe_qhead.py --puzzle toy --teacher exact --minutes 3                      # Gate 0
    python scripts/probe_qhead.py --puzzle tangram_extreme \\
        --teacher data/whole/tangram_extreme/learned_gated.best.pt --minutes 60                   # Gate A

docs/universal_network.md, section 4. A teacher labels training states with V_T(s) and with
Q_T(s,a) = c(a) + V_T(child) for every action of the state's phase. The teacher is the exact cost-to-go on the
toy (value iteration over all 29,160 states), or a trained whole-puzzle network. The token network
(core/token_net.py) is fitted to those labels by supervised learning only. That measures what the architecture
can represent, apart from what reinforcement learning makes of it.

**Training states**: stratified walks (``core.whole.PhaseSampler``), plus states the teacher's own search visits
on scrambles of their own (seed 11).

**Diagnostics** are taken on held-out states that the teacher's search visits on other scrambles (seed 7):
- the centred RMS of Q_S - Q_T, per state and over its actions;
- the greedy regret, Q_T(s, argmin Q_S) - min Q_T;
- recall@8, how often the teacher's best action is among the student's 8 best;
- the same three for the student's own V on every child.

**Searches** run on the 16 test states (deep scrambles, seed 1, as in scripts/train_whole.py):
- A, the teacher;
- B, the student's V on every child, on fewer states, since it values every child;
- C, the student's Q head with kappa = 1, 2, 4.

**Loss**: Huber on r, on the centred Q (siblings against each other) and, at half weight, on the absolute Q.
Optional:
- ``--rank-weight`` adds the listwise ranking loss ``core.token_q.rank_loss``, which weighs the actions near each
  state's best. The centred loss weighs all of them alike, though a search only needs the best few in order.
- ``--lr-decay cosine`` decays the learning rate over the training time to ``--lr-min`` times ``--lr``.

Everything is written to data/universal/probe/<puzzle>/<tag>.json, and the student to <tag>.pt. ``--load <tag>.pt``
evaluates a saved student again without training it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import AcceptanceConfig, deep_scrambles, solve_time_limit  # noqa: E402
from core.ladder import Ladder  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.search_schedule import SearchTimeout  # noqa: E402
from core.structure import analyse  # noqa: E402
from core.token_net import TokenNet, TokenNetConfig, TokenValue  # noqa: E402
from core.token_q import cosine_factor, rank_loss  # noqa: E402
from core.tokens import TorchPair, build_token_spec, frames_for  # noqa: E402
from core.whole import PhaseSampler, TorchBaseline, WholeConfig, WholePuzzle, WholeValue, phased_beam_search  # noqa: E402
from puzzles.registry import get_puzzle  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


class Recorder:
    """A value function that also keeps a random share of the states it is asked to value (search-visited states)."""

    def __init__(self, fn, keep: float, cap: int) -> None:
        self.fn, self.keep, self.cap = fn, keep, cap
        self.rows: list[torch.Tensor] = []
        self.n = 0

    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        if self.n < self.cap and states.shape[0]:
            pick = torch.rand(states.shape[0], device=states.device) < self.keep
            if bool(pick.any()):
                self.rows.append(states[pick].clone())
                self.n += int(pick.sum())
        return self.fn(states)

    def states(self) -> torch.Tensor:
        return torch.cat(self.rows)[:self.cap] if self.rows else torch.empty(0)


def chunked(fn, states: torch.Tensor, chunk: int = 1 << 18) -> torch.Tensor:
    return torch.cat([fn(states[s:s + chunk]) for s in range(0, states.shape[0], chunk)])


@torch.no_grad()
def label(tp: TorchPair, teacher, states: torch.Tensor, children: int = 1 << 21) -> dict:
    """Per phase k: (states, V_T, Q_T (n_k, A_k))."""
    ph = tp.phase(states)
    v = chunked(teacher, states)
    out = {}
    for k in range(tp.K):
        rows = torch.nonzero(ph == k).reshape(-1)
        if rows.numel() == 0:
            continue
        n_act = tp.ids[k].shape[0]
        step = max(1, children // n_act)
        qs = []
        for s in range(0, rows.numel(), step):
            r = rows[s:s + step]
            kids = tp.step_all_phase(states[r], k)
            qs.append(tp.costs[k][None, :] + teacher(kids.reshape(-1, kids.shape[-1])).reshape(r.numel(), n_act))
        out[k] = (states[rows], v[rows], torch.cat(qs))
    return out


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, (s, v, q) in b.items():
        out[k] = (torch.cat([out[k][0], s]), torch.cat([out[k][1], v]), torch.cat([out[k][2], q])) if k in out else (s, v, q)
    return out


def search_states(tp, teacher, puzzle, seed: int, n_scrambles: int, keep: float, cap: int, width: int,
                  max_steps: int, time_limit: float) -> torch.Tensor:
    """States the teacher's search values on ``n_scrambles`` deep scrambles of seed ``seed``."""
    rec = Recorder(teacher, keep, cap)
    for _depth, moves in deep_scrambles(AcceptanceConfig(n_states=n_scrambles, seed=seed), puzzle.num_moves):
        start = tp.pair_from_visible(puzzle.apply_word(puzzle.goal, moves))
        try:
            phased_beam_search(tp, rec, start, width=width, weight=0.3, max_steps=max_steps,
                               deadline=time.time() + time_limit)
        except SearchTimeout:
            pass
    return rec.states()


@torch.no_grad()
def diagnostics(tp: TorchPair, tv: TokenValue, pools: dict, n_max: int, top: int = 8, children: bool = True) -> dict:
    """The metrics of the module docstring per phase; ``children=False`` skips the costly V on every child."""
    out = {}
    for k, (states, _v, qt_all) in pools.items():
        n = min(states.shape[0], n_max)
        s, qt = states[:n], qt_all[:n]
        tv.net.eval()
        heads = [("q_head", torch.cat([tv.q_values(s[i:i + 512], k)[0] for i in range(0, n, 512)]))]
        if children:                                    # in chunks of parents: 2,000 x 192 children at once ran out
            qv = []                                     # of GPU memory beside the training pools
            for i in range(0, n, 256):
                kids = tp.step_all_phase(s[i:i + 256], k)
                qv.append(tp.costs[k][None, :] + tv.value(kids.reshape(-1, kids.shape[-1])).reshape(kids.shape[0], -1))
            heads.append(("v_children", torch.cat(qv)))
        best_t = qt.argmin(1)
        row = {"states": n, "actions": int(qt.shape[1])}
        for name, q in heads:
            centred = (q - q.mean(1, keepdim=True)) - (qt - qt.mean(1, keepdim=True))
            pick = q.argmin(1)
            regret = qt.gather(1, pick[:, None]).squeeze(1) - qt.min(1).values
            kk = min(top, q.shape[1])
            recall = (torch.topk(q, kk, dim=1, largest=False).indices == best_t[:, None]).any(1).float()
            row[name] = {"centred_rms": float(centred.pow(2).mean().sqrt()),
                         "abs_rms": float((q - qt).pow(2).mean().sqrt()),
                         "regret": float(regret.mean()), f"recall@{top}": float(recall.mean())}
        out[int(k)] = row
    return out


def run_searches(name, tp, value_fn, child_score, rerank, puzzle, ladder, wp, notation, scrambles, width,
                 max_steps, time_limit) -> dict:
    metric = notation.metrics[0][0]
    rows = []
    for _depth, moves in scrambles:
        vis = puzzle.apply_word(puzzle.goal, moves)
        start = tp.pair_from_visible(vis)
        t0 = time.time()
        try:
            found = phased_beam_search(tp, value_fn, start, width=width, weight=0.3, max_steps=max_steps,
                                       deadline=t0 + time_limit, child_score=child_score, rerank=rerank)
        except SearchTimeout:
            found = None
        seconds = time.time() - t0
        if found is None:
            rows.append({"solved": False, "seconds": seconds})
            continue
        acts, cost = found
        word = ladder.alg.simplify(ladder.alg.concat(*[wp.actions.words[a] for a in acts]))
        if not np.array_equal(puzzle.apply_word(vis, list(word)), puzzle.goal):
            raise AssertionError(f"{name}: a solution does not reach the goal on the simulator")
        rows.append({"solved": True, "cost": float(cost), "length": int(notation.lengths(word)[metric]),
                     "seconds": seconds})
    ok = [r for r in rows if r["solved"]]
    res = {"name": name, "width": width, "rerank": rerank, "solved": len(ok), "n": len(rows),
           "mean_length": float(np.mean([r["length"] for r in ok])) if ok else None,
           "mean_cost": float(np.mean([r["cost"] for r in ok])) if ok else None,
           "seconds_per_state": float(np.mean([r["seconds"] for r in rows])), "rows": rows}
    log(f"  {name:22s} width {width:5d}: solved {res['solved']}/{res['n']}, mean {res['mean_length']} {metric}, "
        f"cost {res['mean_cost']}, {res['seconds_per_state']:.1f} s per state")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", default="toy")
    ap.add_argument("--ladder", default="learned")
    ap.add_argument("--radius", type=int, default=None, help="meet-in-the-middle radius (default 4 for the toy, else 7)")
    ap.add_argument("--teacher", default="exact", help="'exact' (toy only) or a whole-puzzle checkpoint")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-effect", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-decay", choices=("none", "cosine"), default="none")
    ap.add_argument("--lr-min", type=float, default=0.05, help="the decayed rate at the end, as a fraction of --lr")
    ap.add_argument("--rank-weight", type=float, default=0.0, help="weight of the listwise ranking loss; 0 = off")
    ap.add_argument("--rank-tau", type=float, default=0.15,
                    help="its temperature, in units of the mean action cost of the phase")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--batch-children", type=int, default=1 << 17, help="cap on batch x actions per step")
    ap.add_argument("--pool", type=int, default=200_000, help="sampled training states per round")
    ap.add_argument("--round-minutes", type=float, default=5.0, help="training on one pool before a fresh one")
    ap.add_argument("--search-scrambles", type=int, default=4)
    ap.add_argument("--search-keep", type=float, default=0.02)
    ap.add_argument("--search-cap", type=int, default=200_000)
    ap.add_argument("--eval-states", type=int, default=2000)
    ap.add_argument("--diag-every", type=float, default=0.0,
                    help="minutes between Q-head diagnostics on 500 held-out states per phase during training; 0 = off")
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--time", type=float, default=None, help="seconds per test state (default: 60 s scaled by the puzzle's size, core.acceptance.solve_time_limit)")
    ap.add_argument("--kappas", default="1,2,4")
    ap.add_argument("--b-states", type=int, default=4, help="test states for the student's V on every child")
    ap.add_argument("--b-width", type=int, default=1024)
    ap.add_argument("--b-time", type=float, default=None, help="seconds per state of search B (default: 10 x --time)")
    ap.add_argument("--test-states", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load", default=None, help="evaluate this saved student instead of training one (its own size)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"

    entry = get_puzzle(args.puzzle)
    radius = args.radius if args.radius is not None else (4 if args.puzzle == "toy" else 7)
    puzzle = entry.build()
    model = build_point_model(puzzle)
    ladder = Ladder(model, analyse(model), entry.ladders()[args.ladder], mitm_radius=radius, log=lambda _m: None)
    ladder.build(cache_dir=entry.cache_dir(args.ladder, radius))
    notation = entry.notation(ladder.alg)
    if args.time is None:
        args.time = solve_time_limit(puzzle)
    if args.b_time is None:
        args.b_time = 10 * args.time
    wp = WholePuzzle(ladder, mask="rung")
    frames, empty = frames_for(entry.name)
    t0 = time.time()
    spec = build_token_spec(wp, frames, empty, name=entry.name)
    tp = TorchPair(wp, spec, dev)
    log(f"{entry.title}: {spec.n_tokens} tokens ({'with' if frames is not None else 'no'} geometry), "
        f"{spec.n_actions} actions, phases " + ", ".join(f"{p.name} {len(p.actions)}" for p in wp.phases)
        + f"; spec in {time.time() - t0:.1f}s")

    s_slots = tp.n_slots
    if args.teacher == "exact":
        from tests.test_whole import exact_values

        _, keys, J = exact_values(wp)
        quot = wp.quotient

        def teacher(states: torch.Tensor) -> torch.Tensor:
            pos = np.searchsorted(keys, quot.pack(states[:, :s_slots].cpu().numpy()))
            return torch.as_tensor(J[pos], dtype=torch.float32, device=states.device)

        cfg = WholeValue(wp, WholeConfig(baseline="none", res_dim=32, num_blocks=1), device=dev, log=lambda _m: None).cfg
    else:
        whole = WholeValue.from_checkpoint(wp, args.teacher, device=dev, log=lambda _m: None)

        def teacher(states: torch.Tensor) -> torch.Tensor:
            return whole.value(states[:, :s_slots])

        cfg = whole.cfg
    baseline = TorchBaseline(cfg.baseline, cfg.rung_costs, tp.tw, cfg.mixed_unsolved)
    sampler = PhaseSampler(tp, cfg, lambda _m: None)
    max_steps = int(max(200, 4 * sum(cfg.depths)))
    log(f"teacher {args.teacher}: baseline {cfg.baseline}, walks {cfg.depths}, mixing {cfg.mix_walks}")

    saved = torch.load(args.load, map_location=dev, weights_only=False) if args.load else None
    net_cfg = (TokenNetConfig(**saved["config"]) if saved else
               TokenNetConfig(d=args.d, layers=args.layers, heads=args.heads, d_effect=args.d_effect, hidden=args.hidden))
    net = TokenNet(net_cfg).to(dev)
    if saved:
        net.load_state_dict(saved["net"])
        log(f"loaded the student {args.load} ({saved.get('steps')} training steps); evaluating only")
    tv = TokenValue(net, tp, baseline)
    log(f"student: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, {asdict(net.cfg)}")

    # search-visited states: seed 11 for training, seed 7 held out for the diagnostics
    t0 = time.time()
    train_search = torch.empty(0) if saved else search_states(tp, teacher, puzzle, 11, args.search_scrambles,
                                                              args.search_keep, args.search_cap, args.width,
                                                              max_steps, args.time)
    eval_search = search_states(tp, teacher, puzzle, 7, 2, args.search_keep, 4 * args.eval_states, args.width,
                                max_steps, args.time)
    search_pool = label(tp, teacher, train_search) if train_search.numel() else {}
    eval_pool = label(tp, teacher, eval_search)
    log(f"search states: {train_search.shape[0]} for training, {eval_search.shape[0]} held out "
        f"({time.time() - t0:.0f}s)")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    t_start = time.time()
    step, pool, pool_t, diag_t = (int(saved.get("steps", 0)) if saved else 0), None, -1e9, time.time()
    sums: dict[str, float] = {}
    while not saved and time.time() - t_start < 60 * args.minutes:
        if time.time() - pool_t > 60 * args.round_minutes:
            t0 = time.time()
            pool = merge(label(tp, teacher, sampler.sample(args.pool)), search_pool)
            counts = {k: int(v[0].shape[0]) for k, v in pool.items()}
            pool_t = time.time()
            log(f"  pool: {counts} labelled in {pool_t - t0:.0f}s")
        if args.diag_every > 0 and time.time() - diag_t > 60 * args.diag_every:
            d = diagnostics(tp, tv, eval_pool, 500, children=False)
            log("  diag at step " + str(step) + ": " + "; ".join(
                f"{wp.phases[k].name} regret {m['regret']:.2f} recall@8 {m['recall@8']:.2f} centred {m['centred_rms']:.2f}"
                for k, m in ((k, row["q_head"]) for k, row in d.items())))
            diag_t = time.time()
        phases = sorted(pool)
        w = np.array([pool[k][0].shape[0] for k in phases], dtype=float)
        k = phases[int(np.random.choice(len(phases), p=w / w.sum()))]
        states, v_t, q_t = pool[k]
        n_act = q_t.shape[1]
        b = max(16, min(args.batch, args.batch_children // n_act))
        idx = torch.randint(0, states.shape[0], (b,), device=states.device)
        net.train()
        q, r = tv.q_values(states[idx], k, grad=True)
        sc = tp.scale
        qt = q_t[idx]
        h = tv.potential(states[idx])
        l_r = F.smooth_l1_loss(r / sc, (v_t[idx] - h) / sc)
        l_c = F.smooth_l1_loss((q - q.mean(1, keepdim=True)) / sc, (qt - qt.mean(1, keepdim=True)) / sc)
        l_a = F.smooth_l1_loss(q / sc, qt / sc)
        loss = l_r + l_c + 0.5 * l_a
        terms = [("r", l_r), ("centred", l_c), ("abs", l_a)]
        if args.rank_weight > 0:
            l_k = rank_loss(q, qt, args.rank_tau * float(tp.costs[k].float().mean()))
            loss = loss + args.rank_weight * l_k
            terms.append(("rank", l_k))
        lr = args.lr * min(1.0, (step + 1) / 300)
        if args.lr_decay == "cosine":
            lr *= cosine_factor((time.time() - t_start) / (60 * args.minutes), args.lr_min)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        for name, val in terms:
            sums[name] = sums.get(name, 0.0) + float(val.detach())
        if step % 500 == 0:
            log(f"  step {step:6d}  {(time.time() - t_start) / 60:5.1f} min  lr {lr:.2e}  "
                + "  ".join(f"{'loss ' if name == 'r' else ''}{name} {v / 500:.4f}" for name, v in sums.items()))
            sums = {}
    if not saved:
        log(f"trained {step} steps in {(time.time() - t_start) / 60:.1f} min")
    pool = search_pool = None                           # free the training labels before the evaluation
    if dev == "cuda":
        torch.cuda.empty_cache()

    tag = args.tag or f"{args.d}x{args.layers}_{int(args.minutes)}min"
    out_dir = Path("data") / "universal" / "probe" / entry.name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not saved:
        torch.save({"net": net.state_dict(), "config": asdict(net.cfg), "puzzle": entry.name, "teacher": args.teacher,
                    "steps": step}, out_dir / f"{tag}.pt")

    diag = diagnostics(tp, tv, eval_pool, args.eval_states)
    for k, row in diag.items():
        log(f"  phase {k} [{wp.phases[k].name}] ({row['states']} states, {row['actions']} actions): "
            + "; ".join(f"{h}: centred RMS {m['centred_rms']:.3f}, abs RMS {m['abs_rms']:.3f}, regret {m['regret']:.3f}, "
                        f"recall@8 {m['recall@8']:.3f}" for h, m in ((h, row[h]) for h in ("q_head", "v_children"))))

    scrambles = deep_scrambles(AcceptanceConfig(n_states=args.test_states, seed=1), puzzle.num_moves)
    results = [run_searches("A teacher", tp, teacher, None, 1, puzzle, ladder, wp, notation, scrambles, args.width,
                            max_steps, args.time)]
    for kappa in [int(x) for x in args.kappas.split(",") if x]:
        results.append(run_searches(f"C student Q, kappa {kappa}", tp, tv.value, tv.child_score, kappa, puzzle, ladder,
                                    wp, notation, scrambles, args.width, max_steps, args.time))
    if args.b_states > 0:
        results.append(run_searches("B student V on children", tp, tv.value, None, 1, puzzle, ladder, wp, notation,
                                    scrambles[:args.b_states], args.b_width, max_steps, args.b_time))
        results.append(run_searches("A teacher (B's states)", tp, teacher, None, 1, puzzle, ladder, wp, notation,
                                    scrambles[:args.b_states], args.b_width, max_steps, args.b_time))
    if args.teacher == "exact":
        opt_cost = [float(teacher(tp.pair_from_visible(puzzle.apply_word(puzzle.goal, m))[None])[0])
                    for _d, m in scrambles]
        log(f"  exact optimum of the test states under the mask: mean cost {np.mean(opt_cost):.2f}")
    else:
        opt_cost = None

    record = {"puzzle": entry.name, "teacher": args.teacher, "args": vars(args), "student": asdict(net.cfg),
              "parameters": sum(p.numel() for p in net.parameters()), "steps": step,
              "diagnostics": diag, "searches": results, "optimal_costs": opt_cost}
    (out_dir / f"{tag}.json").write_text(json.dumps(record, indent=1))
    log(f"written {out_dir / (tag + '.json')}")
    _ = math


if __name__ == "__main__":
    main()
