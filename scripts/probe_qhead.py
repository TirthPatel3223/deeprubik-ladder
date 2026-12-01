"""Probe: can the token network's effect head rank children as well as valuing every child?

    python scripts/probe_qhead.py --puzzle toy --teacher exact --minutes 3                      # Gate 0
    python scripts/probe_qhead.py --puzzle tangram_extreme \\
        --teacher data/whole/tangram_extreme/learned_gated.best.pt --minutes 60                   # Gate A

docs/universal_network.md, section 4. A teacher labels training states with V_T(s) and with
Q_T(s,a) = c(a) + V_T(child) for every action of the state's phase. The teacher is the exact cost-to-go on the
toy (value iteration over all 29,160 states), a trained whole-puzzle network, or the ladder itself (``--teacher
ladder``: core/ladder_teacher.py, its tables and rung networks, as scripts/distil_whole.py uses it). The token network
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
- ``--once`` uses every label for exactly one gradient step: each pool is gone through once without replacement and
  then replaced by a fresh one, with ``--search-every`` adding states from new teacher searches. A Q head trained on
  its own V's labels, pools of 47,000 states seen about 30 times, fitted its training states and not held-out ones.

Everything is written to data/universal/probe/<puzzle>/<tag>.json, and the student to <tag>.pt. ``--load <tag>.pt``
evaluates a saved student again without training it.

**Pausing.** A run can be stopped at any time and continues where it was when started again with the same ``--tag``
(``--fresh`` starts over):
- training saves <tag>.resume.pt (network, optimiser, step, the training time used, the search states) every round
  (``--round-minutes``); creating <tag>.pause saves at once and exits, and Ctrl+C or killing the process loses at
  most one round;
- the evaluation saves the diagnostics and every finished test-state search to <tag>.progress.json, and a restart
  skips what is there;
- the teacher's test searches are shared by every run with the same teacher and search settings
  (teacher_<hash>.json), so each later run skips them.
"""
from __future__ import annotations

import argparse
import hashlib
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
from core.pieces import build_piece_spec  # noqa: E402
from core.tokens import TorchPair, build_token_spec, geometry_for  # noqa: E402
from core.whole import PhaseSampler, TorchBaseline, WholeConfig, WholePuzzle, WholeValue, phased_beam_search  # noqa: E402
from puzzles.registry import get_puzzle  # noqa: E402


RUNG_KEYS = False          # set by --rung-keys
BUDGET = None              # set by --budget


def log(msg: str) -> None:
    print(msg, flush=True)


class Recorder:
    """A value function that also keeps a random share of the states it is asked to value (search-visited states).

    The cap is per phase (``cap`` / number of phases each), so a search that values a million children a step in an
    early phase does not fill it before reaching the later ones."""

    def __init__(self, fn, keep: float, cap: int, phase=None, n_phases: int = 1) -> None:
        self.fn, self.keep, self.phase = fn, keep, phase
        self.per = max(1, cap // max(1, n_phases)) if phase is not None else cap
        self.rows: dict[int, list[torch.Tensor]] = {}
        self.n: dict[int, int] = {}

    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        if states.shape[0]:
            pick = torch.rand(states.shape[0], device=states.device) < self.keep
            if bool(pick.any()):
                kept = states[pick]
                ph = self.phase(kept) if self.phase is not None else torch.zeros(kept.shape[0], dtype=torch.long,
                                                                                device=kept.device)
                for k in torch.unique(ph).tolist():
                    room = self.per - self.n.get(k, 0)
                    if room > 0:
                        rows = kept[ph == k][:room].clone()
                        self.rows.setdefault(k, []).append(rows)
                        self.n[k] = self.n.get(k, 0) + rows.shape[0]
        return self.fn(states)

    def states(self) -> torch.Tensor:
        parts = [torch.cat(v) for v in self.rows.values() if v]
        return torch.cat(parts) if parts else torch.empty(0)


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
    rec = Recorder(teacher, keep, cap, phase=tp.phase, n_phases=tp.K)
    for _depth, moves in deep_scrambles(AcceptanceConfig(n_states=n_scrambles, seed=seed), puzzle.num_moves):
        start = tp.pair_from_visible(puzzle.apply_word(puzzle.goal, moves))
        try:
            phased_beam_search(tp, rec, start, width=width, weight=0.3, max_steps=max_steps,
                               deadline=time.time() + time_limit, rung_keys=RUNG_KEYS, budget=BUDGET)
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


class Paused(Exception):
    """The pause file was found: the run saves and exits, to continue when started again."""


def run_searches(name, tp, value_fn, child_score, rerank, puzzle, ladder, wp, notation, scrambles, width,
                 max_steps, time_limit, rows: list | None = None, save=None, pause=None) -> dict:
    """``rows`` holds the states already searched (resumed); ``save(rows)`` is called after each new one, and
    ``pause()`` before it, which raises ``Paused`` when the run is to stop."""
    metric = notation.metrics[0][0]
    rows = list(rows or [])
    for _depth, moves in scrambles[len(rows):]:
        if pause is not None:
            pause()
        vis = puzzle.apply_word(puzzle.goal, moves)
        start = tp.pair_from_visible(vis)
        t0 = time.time()
        try:
            found = phased_beam_search(tp, value_fn, start, width=width, weight=0.3, max_steps=max_steps,
                                       deadline=t0 + time_limit, child_score=child_score, rerank=rerank,
                                       rung_keys=RUNG_KEYS, budget=BUDGET)
        except SearchTimeout:
            found = None
        seconds = time.time() - t0
        if found is None:
            rows.append({"solved": False, "seconds": seconds})
            if save is not None:
                save(rows)
            continue
        acts, cost = found
        word = ladder.alg.simplify(ladder.alg.concat(*[wp.actions.words[a] for a in acts]))
        if not np.array_equal(puzzle.apply_word(vis, list(word)), puzzle.goal):
            raise AssertionError(f"{name}: a solution does not reach the goal on the simulator")
        rows.append({"solved": True, "cost": float(cost), "length": int(notation.lengths(word)[metric]),
                     "seconds": seconds})
        if save is not None:
            save(rows)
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
    ap.add_argument("--teacher", default="exact", help="'exact' (toy only), 'ladder', or a whole-puzzle checkpoint")
    ap.add_argument("--teacher-config", default=None,
                    help="with --teacher ladder: a distil_whole.py checkpoint whose walks, potential and teacher means "
                         "to reuse (its .train.json beside it), so the targets are the same; default: measure them")
    ap.add_argument("--budget", type=float, default=None,
                    help="every search: children per beam state per step (core.whole.phased_beam_search)")
    ap.add_argument("--rung-keys", action="store_true",
                    help="every search: duplicates by the phase's own slots (core.whole.phased_beam_search)")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-effect", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--home", action="store_true", help="also give the student the home distances (core/tokens.py)")
    ap.add_argument("--generators", action="store_true", help="group 2: generator tokens in the encoder (core/token_net.py)")
    ap.add_argument("--dec-layers", type=int, default=0, help="group 3: action-token decoder blocks (0 = the MLP advantage head)")
    ap.add_argument("--d-dec", type=int, default=96, help="width of the action tokens")
    ap.add_argument("--dec-heads", type=int, default=4)
    ap.add_argument("--pieces", action="store_true", help="group 1 as piece tokens (core/pieces.py) instead of stickers")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-decay", choices=("none", "cosine"), default="none")
    ap.add_argument("--lr-min", type=float, default=0.05, help="the decayed rate at the end, as a fraction of --lr")
    ap.add_argument("--rank-weight", type=float, default=0.0, help="weight of the listwise ranking loss; 0 = off")
    ap.add_argument("--rank-tau", type=float, default=0.15,
                    help="its temperature, in units of the mean action cost of the phase")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--v-batch", type=int, default=0,
                    help="also fit V each step on this many states, half pool states and half their children (the "
                         "teacher's best or a random one), as scripts/distil_whole.py trains; 0 = off")
    ap.add_argument("--v-weight", type=float, default=1.0, help="weight of that V loss")
    ap.add_argument("--phase-scale", action="store_true",
                    help="V's errors in units of each state's phase mean action cost, not the puzzle's: on the Maltese "
                         "a corner move costs 1 and the unit is 11.1, so a one-move error in corners weighed about "
                         "120x less than one in a macro phase (per-task normalisation, as PopArt)")
    ap.add_argument("--no-q", action="store_true",
                    help="train V only, on --v-batch states a step (no Q head); diagnostics and searches use V on "
                         "every child")
    ap.add_argument("--batch-children", type=int, default=1 << 17, help="cap on batch x actions per step")
    ap.add_argument("--pool", type=int, default=200_000, help="sampled training states per round")
    ap.add_argument("--round-minutes", type=float, default=5.0,
                    help="training on one pool before a fresh one (with --once: minutes between checkpoints)")
    ap.add_argument("--once", action="store_true",
                    help="every labelled state trains exactly one gradient step, as fresh data each step: pools of "
                         "--pool states are gone through once in random order without replacement, then dropped. The "
                         "starting search states join the first pool only; --search-every adds fresh ones")
    ap.add_argument("--search-every", type=int, default=0,
                    help="with --once: every this many pools the teacher searches one new scramble (seeds 1001, "
                         "1002, ...) and the states it visits join the next pool; 0 = never")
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
    ap.add_argument("--fresh", action="store_true", help="ignore a paused run of this tag and start over")
    ap.add_argument("--init", default=None,
                    help="stage 2: start from this trained student's weights (the encoder and V head; new parts, such "
                         "as an action decoder, start fresh)")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="with --init: train only the Q head (effect projection, advantage head, action decoder)")
    ap.add_argument("--self-teacher", action="store_true",
                    help="with --init: the teacher is the loaded student's own V (Q target c(a) + V(child)); the "
                         "encoder is frozen, so V does not move. The 'A teacher' search is then the student's V on "
                         "every child, the level the Q head should reach")
    ap.add_argument("--load", default=None, help="evaluate this saved student instead of training one (its own size)")
    args = ap.parse_args()
    global RUNG_KEYS, BUDGET
    RUNG_KEYS, BUDGET = args.rung_keys, args.budget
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
    frames, empty, axes = geometry_for(entry.name)
    t0 = time.time()
    spec = build_token_spec(wp, frames, empty, name=entry.name, axes=axes)
    tp = TorchPair(wp, spec, dev, pieces=build_piece_spec(wp, frames, axes) if args.pieces else None)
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
    elif args.teacher == "ladder":
        from core.ladder_teacher import LadderTeacher

        record = None
        if args.teacher_config:
            cfg = WholeValue.read_config(args.teacher_config)
            rec_path = Path(args.teacher_config).with_name(Path(args.teacher_config).stem.removesuffix(".best")
                                                           + ".train.json")
            record = json.loads(rec_path.read_text()) if rec_path.exists() else None
            t_sampler = PhaseSampler(tp.tw, cfg, log)
        else:
            cfg = WholeConfig(baseline="smooth")
            t_sampler = PhaseSampler(tp.tw, cfg, log)
            t_sampler.measure_walks()
            d = np.asarray(cfg.depths, dtype=float)
            cfg.phase_weights = tuple((d / d.sum()).tolist())
        lt = LadderTeacher(ladder, tp.tw, t_sampler, log=log)
        if record is not None:
            lt.set_mixed(record["teacher"]["mixed"])
        cfg.rung_costs = tuple(round(m, 3) for m in lt.mixed)
        if cfg.baseline == "smooth" and not cfg.mixed_unsolved:
            cfg.mixed_unsolved = tuple(t_sampler.mixed_unsolved(k) for k in range(tp.K))

        def teacher(states: torch.Tensor) -> torch.Tensor:
            return lt.value(states[:, :s_slots])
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
               TokenNetConfig(d=args.d, layers=args.layers, heads=args.heads, d_effect=args.d_effect, hidden=args.hidden,
                              home=args.home,
                             generators=args.generators, dec_layers=args.dec_layers, d_dec=args.d_dec,
                             dec_heads=args.dec_heads, pieces=args.pieces))
    net = TokenNet(net_cfg).to(dev)
    if saved:
        net.load_state_dict(saved["net"])
        log(f"loaded the student {args.load} ({saved.get('steps')} training steps); evaluating only")
    if args.init and not saved:
        init = torch.load(args.init, map_location=dev, weights_only=False)
        missing, unexpected = net.load_state_dict(init["net"], strict=False)
        log(f"stage 2 from {args.init} ({init.get('steps')} steps): {len(init['net']) - len(unexpected)} tensors loaded, "
            f"{len(missing)} new" + (f", {len(unexpected)} not used" if unexpected else ""))
    q_parts = ("u.", "mu.", "a_", "act_", "eff_bias", "ag_bias", "dec", "a_hid")
    if net.cfg.dec_layers > 0 and net.cfg.generators:
        # the last block's generator feed-forward: new in a decoder network (nothing read the generator tokens after
        # the last attention without one) and read only by the decoder, never by V's pooling over the positions
        q_parts += (f"blocks.{net.cfg.layers - 1}.ff_gen.",)
    if args.freeze_encoder or args.self_teacher:
        for name, prm in net.named_parameters():
            prm.requires_grad_(name.startswith(q_parts))
        log(f"encoder frozen: training {sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6:.2f} M of "
            f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters")
    tv = TokenValue(net, tp, baseline)
    if args.self_teacher:
        if not args.init:
            raise SystemExit("--self-teacher needs --init")

        def teacher(states: torch.Tensor) -> torch.Tensor:          # the frozen student's own V
            return tv.value(states, chunk=8192)
    log(f"student: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters, {asdict(net.cfg)}")

    tag = args.tag or f"{args.d}x{args.layers}_{int(args.minutes)}min"
    out_dir = Path("data") / "universal" / "probe" / entry.name
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = out_dir / f"{tag}.stop"            # create it to end the training early; the evaluation still runs
    pause_file = out_dir / f"{tag}.pause"          # create it to save and exit; run again with the same tag to go on
    resume_path, progress_path = out_dir / f"{tag}.resume.pt", out_dir / f"{tag}.progress.json"
    if args.fresh:
        for f in (resume_path, progress_path):
            f.unlink(missing_ok=True)
    if pause_file.exists():
        pause_file.unlink()                        # the pause file of the last stop
    resume = None
    if not saved and resume_path.exists():
        resume = torch.load(resume_path, map_location=dev, weights_only=False)
        if resume["config"] != asdict(net.cfg):
            raise SystemExit(f"{resume_path} is for another network {resume['config']}; use --fresh or another tag")
        net.load_state_dict(resume["net"])
        log(f"resuming {tag}: step {resume['steps']}, {resume['elapsed'] / 60:.1f} of {args.minutes} min trained"
            + (", training finished" if resume.get("done") else ""))
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}

    def write_progress() -> None:
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(progress, indent=1))
        tmp.replace(progress_path)

    def check_pause() -> None:
        if pause_file.exists():
            raise Paused()

    # search-visited states: seed 11 for training, seed 7 held out for the diagnostics (kept in the resume file)
    t0 = time.time()
    done = bool(saved) or bool(resume and resume.get("done"))
    if resume is not None and "train_search" in resume:
        train_search, eval_search = resume["train_search"].to(dev), resume["eval_search"].to(dev)
    else:
        train_search = torch.empty(0) if done else search_states(tp, teacher, puzzle, 11, args.search_scrambles,
                                                                 args.search_keep, args.search_cap, args.width,
                                                                 max_steps, args.time)
        eval_search = search_states(tp, teacher, puzzle, 7, 2, args.search_keep, 4 * args.eval_states, args.width,
                                    max_steps, args.time)
    search_pool = label(tp, teacher, train_search) if train_search.numel() and not done else {}
    eval_pool = label(tp, teacher, eval_search)
    log(f"search states: {train_search.shape[0]} for training, {eval_search.shape[0]} held out "
        f"({time.time() - t0:.0f}s)")

    trainable = [prm for prm in net.parameters() if prm.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    step = int(saved.get("steps", 0)) if saved else 0
    elapsed0 = 0.0
    if resume is not None:
        opt.load_state_dict(resume["opt"])
        step, elapsed0 = int(resume["steps"]), float(resume["elapsed"])
        torch.set_rng_state(resume["rng_torch"].cpu())           # loaded onto the device with the rest
        np.random.set_state(resume["rng_numpy"])
    t_start = time.time() - elapsed0               # the training clock counts the time trained before a pause

    def save_student() -> None:
        torch.save({"net": net.state_dict(), "config": asdict(net.cfg), "puzzle": entry.name, "teacher": args.teacher,
                    "steps": step}, out_dir / f"{tag}.pt")

    def save_resume(finished: bool = False) -> None:
        tmp = resume_path.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "config": asdict(net.cfg), "steps": step,
                    "elapsed": time.time() - t_start, "done": finished, "rng_torch": torch.get_rng_state(),
                    "rng_numpy": np.random.get_state(), "train_search": train_search.cpu(),
                    "eval_search": eval_search.cpu()}, tmp)
        tmp.replace(resume_path)

    def v_loss(n: int) -> torch.Tensor:
        """V's loss on n states drawn across the pool's phases: half the pool states themselves, half a child of
        each, the teacher's best (one in four) or a random action, whose V_T is Q_T - c(a) from the same labels."""
        sizes = np.array([pool[k][0].shape[0] for k in sorted(pool)], dtype=float)
        counts = np.random.multinomial(n, sizes / sizes.sum())
        xs, ys, us = [], [], []
        for k, m in zip(sorted(pool), counts):
            if m == 0:
                continue
            st_k, v_k, q_k = pool[k]
            idx = torch.randint(0, st_k.shape[0], (int(m),), device=st_k.device)
            half = int(m) // 2
            xs.append(st_k[idx[:half]])
            ys.append(v_k[idx[:half]])
            unit = float(tp.costs[k].float().mean()) if args.phase_scale else tp.scale
            us.append(torch.full((int(m),), unit, device=st_k.device))
            ci = idx[half:]
            a = torch.randint(0, q_k.shape[1], (ci.numel(),), device=st_k.device)
            best = torch.rand(ci.numel(), device=st_k.device) < 0.25
            a = torch.where(best, q_k[ci].argmin(1), a)
            xs.append(tp.tq.step(st_k[ci], tp.ids[k][a]))
            ys.append(q_k[ci, a] - tp.costs[k][a].float())
        x, y, u = torch.cat(xs), torch.cat(ys), torch.cat(us)
        view, vis = tv.inputs(x)
        with tv._autocast():
            _, _, r_v = net.encode(view, vis)
        y = torch.where(tp.tq.is_goal(x), torch.zeros_like(y), y)
        return F.smooth_l1_loss(r_v / u, (y - tv.potential(x)) / u)

    def q_step():
        """The Q head's step: one phase's states with every action's teacher label, plus V on --v-batch states."""
        # --once: phases by the states they have left, so every state of the pool is drawn exactly once
        phases = [k for k in sorted(pool) if not args.once or left(k) >= 16]
        w = np.array([left(k) if args.once else pool[k][0].shape[0] for k in phases], dtype=float)
        k = phases[int(np.random.choice(len(phases), p=w / w.sum()))]
        states, v_t, q_t = pool[k]
        n_act = q_t.shape[1]
        b = max(16, min(args.batch, args.batch_children // n_act))
        if args.once:
            b = min(b, left(k))
            idx = order[k][cursor[k]:cursor[k] + b]
            cursor[k] += b
        else:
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
        if args.v_batch > 0:
            l_v = v_loss(args.v_batch)
            loss = loss + args.v_weight * l_v
            terms.append(("v", l_v))
        if args.rank_weight > 0:
            l_k = rank_loss(q, qt, args.rank_tau * float(tp.costs[k].float().mean()))
            loss = loss + args.rank_weight * l_k
            terms.append(("rank", l_k))
        return loss, terms

    pool, pool_t, diag_t, save_t = None, -1e9, time.time(), time.time()
    order: dict[int, torch.Tensor] = {}
    cursor: dict[int, int] = {}
    pending: dict = {}                                 # --once: fresh search states for the next pool
    n_pools, n_used, t_label = 0, 0, 0.0

    def left(k: int) -> int:
        return int(pool[k][0].shape[0]) - cursor.get(k, 0)

    sums: dict[str, float] = {}
    try:
        while not done and time.time() - t_start < 60 * args.minutes:
            if args.once:
                new_pool = pool is None or all(left(k) < 16 for k in pool)
            else:
                new_pool = time.time() - pool_t > 60 * args.round_minutes
            if new_pool:
                if step and (not args.once or time.time() - save_t > 60 * args.round_minutes):
                    save_student()                     # a checkpoint each round, so a stopped run keeps its student
                    save_resume()
                    save_t = time.time()
                t0 = time.time()
                # free the last pool and the cached blocks first: labelling beside them ran the 12 GB card out of
                # memory twice, with 5 GB reserved but unused (expandable segments do not work on Windows)
                pool = None
                if dev == "cuda" and not args.once:
                    torch.cuda.empty_cache()
                fresh = label(tp, teacher, sampler.sample(args.pool), children=1 << 20)
                if args.once:
                    pool = merge(fresh, search_pool if n_pools == 0 else pending)
                    pending = {}
                    order = {k: torch.randperm(v[0].shape[0], device=v[0].device) for k, v in pool.items()}
                    cursor = {k: 0 for k in pool}
                else:
                    pool = merge(fresh, search_pool)
                n_pools += 1
                counts = {k: int(v[0].shape[0]) for k, v in pool.items()}
                if args.once and args.search_every and n_pools % args.search_every == 0:
                    found = search_states(tp, teacher, puzzle, 1000 + n_pools // args.search_every, 1,
                                          args.search_keep, args.search_cap, args.width, max_steps, args.time)
                    pending = label(tp, teacher, found, children=1 << 20) if found.numel() else {}
                pool_t = time.time()
                t_label += pool_t - t0
                n_used += sum(counts.values())
                if not args.once:
                    log(f"  pool: {counts} labelled in {pool_t - t0:.0f}s")
                elif n_pools % 20 == 1:
                    log(f"  pool {n_pools}: {counts} in {pool_t - t0:.1f}s; {n_used / 1e6:.2f} M states labelled so "
                        f"far, each trained once; labelling {100 * t_label / max(1e-9, time.time() - t_start):.0f}% "
                        f"of the time")
            if args.diag_every > 0 and time.time() - diag_t > 60 * args.diag_every:
                head_name = "v_children" if args.no_q else "q_head"
                d = diagnostics(tp, tv, eval_pool, 300 if args.no_q else 500, children=args.no_q)
                log(f"  diag at step {step} ({head_name}): " + "; ".join(
                    f"{wp.phases[k].name} regret {m['regret']:.2f} recall@8 {m['recall@8']:.2f} "
                    f"centred {m['centred_rms']:.2f}" for k, m in ((k, row[head_name]) for k, row in d.items())))
                diag_t = time.time()
            net.train()
            if args.no_q:                                 # V only: one large batch of states and children
                l_v = v_loss(args.v_batch)
                loss, terms = l_v, [("v", l_v)]
            else:
                loss, terms = q_step()
            lr = args.lr * min(1.0, (step + 1) / 300)
            if args.lr_decay == "cosine":
                lr *= cosine_factor((time.time() - t_start) / (60 * args.minutes), args.lr_min)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            step += 1
            for name, val in terms:
                sums[name] = sums.get(name, 0.0) + float(val.detach())
            if step % 500 == 0:
                log(f"  step {step:6d}  {(time.time() - t_start) / 60:5.1f} min  lr {lr:.2e}  "
                    + "  ".join(f"{'loss ' if name == 'r' else ''}{name} {v / 500:.4f}" for name, v in sums.items()))
                sums = {}
                check_pause()
                if stop_file.exists():
                    log(f"  {stop_file.name} found: training ends at step {step}")
                    break
    except (Paused, KeyboardInterrupt):
        save_student()
        save_resume()
        log(f"paused at step {step} after {(time.time() - t_start) / 60:.1f} min of training; run the same command "
            f"again to continue")
        return
    if not done:
        log(f"trained {step} steps in {(time.time() - t_start) / 60:.1f} min")
        save_student()
        save_resume(finished=True)
    pool = search_pool = None                           # free the training labels before the evaluation
    if dev == "cuda":
        torch.cuda.empty_cache()

    scrambles = deep_scrambles(AcceptanceConfig(n_states=args.test_states, seed=1), puzzle.num_moves)
    searches = progress.setdefault("searches", {})

    def search(name, value_fn, child_score, rerank, scr, width, limit, path: Path | None = None) -> dict:
        store = json.loads(path.read_text()) if path is not None and path.exists() else (
            {} if path is not None else searches)
        rows = store.get(name, [])
        if rows:
            log(f"  {name}: {min(len(rows), len(scr))} of {len(scr)} states already searched")

        def save(rs: list) -> None:
            store[name] = rs
            if path is not None:
                path.write_text(json.dumps(store, indent=1))
            else:
                write_progress()
        return run_searches(name, tp, value_fn, child_score, rerank, puzzle, ladder, wp, notation, scr, width,
                            max_steps, limit, rows=rows[:len(scr)], save=save, pause=check_pause)

    try:
        if "diagnostics" in progress:
            diag = {int(k): v for k, v in progress["diagnostics"].items()}
        else:
            check_pause()
            diag = diagnostics(tp, tv, eval_pool, args.eval_states)
            progress["diagnostics"] = diag
            write_progress()
        for k, row in diag.items():
            log(f"  phase {k} [{wp.phases[k].name}] ({row['states']} states, {row['actions']} actions): "
                + "; ".join(f"{h}: centred RMS {m['centred_rms']:.3f}, abs RMS {m['abs_rms']:.3f}, regret "
                            f"{m['regret']:.3f}, recall@8 {m['recall@8']:.3f}"
                            for h, m in ((h, row[h]) for h in ("q_head", "v_children"))))
        # the teacher's searches are the same in every run with these settings, so they are shared between tags
        key = json.dumps([args.teacher, args.init if args.self_teacher else None, args.ladder, radius, args.test_states, args.width, args.time, RUNG_KEYS,
                          BUDGET, args.b_width, args.b_time])
        teacher_cache = out_dir / f"teacher_{hashlib.sha1(key.encode()).hexdigest()[:10]}.json"
        log(f"  teacher searches cached in {teacher_cache.name}")
        results = [search("A teacher", teacher, None, 1, scrambles, args.width, args.time, teacher_cache)]
        for kappa in [int(x) for x in args.kappas.split(",") if x]:
            results.append(search(f"C student Q, kappa {kappa}", tv.value, tv.child_score, kappa, scrambles,
                                  args.width, args.time))
        if args.b_states > 0:
            results.append(search("B student V on children", tv.value, None, 1, scrambles[:args.b_states],
                                  args.b_width, args.b_time))
            results.append(search("A teacher (B's states)", teacher, None, 1, scrambles[:args.b_states],
                                  args.b_width, args.b_time, teacher_cache))
    except (Paused, KeyboardInterrupt):
        log("paused during the evaluation; run the same command again to continue")
        return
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
