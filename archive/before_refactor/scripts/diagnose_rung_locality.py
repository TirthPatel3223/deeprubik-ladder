"""Why does a learned rung's network get lost? Measure how local the rung's macros are, and how a more local choice
of macros changes the walks.

    python scripts/diagnose_rung_locality.py --puzzle skewby_copter_plus_home --run data/auto/skewby_copter_plus_home/auto_r4_cap64 --rung 1

For every candidate macro of the rung (the words that keep the earlier rungs solved) it computes how many of the
rung's slots the macro disturbs when applied at the goal (its support). The designer picks the cheapest macros
(fewest moves); this reports the support of that choice against the other candidates, the measured mixing length
of the walks, and the same for choices of the most local macros that still generate the rung's group.
CPU only: it does not touch the GPU a training run may be using.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.autotrain import match_curve, mixing_length  # noqa: E402
from core.groupoid import prepare  # noqa: E402
from core.ladder import Ladder, _restricted_perms, _signature, specs_from_json  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.quotient import ActionSet, Quotient, TorchQuotient  # noqa: E402
from core.structure import analyse  # noqa: E402
from puzzles.registry import add_puzzle_arguments, entry_from_args  # noqa: E402


def quiet(_msg: str) -> None:
    pass


def mixing(model, feats, words, inverse_of) -> tuple[int, Quotient]:
    actions = ActionSet.from_words(model, words)
    actions.inverse = np.array(inverse_of, dtype=np.int64)
    q = Quotient(feats, actions)
    return mixing_length(match_curve(TorchQuotient(q, torch.device("cpu")), n_walks=1024, max_len=300)), q


def close_under_inverse(ladder, model, feats, words):
    """Words plus their inverses (as this rung's moves), and each action's inverse index."""
    sig = lambda w: _signature(feats, model.compile(w))  # noqa: E731
    out, seen = [], {}
    for w in words:
        s = sig(w)
        if s not in seen:
            seen[s] = len(out)
            out.append(w)
    for w in list(out):
        iw = ladder.alg.invert(w)
        s = sig(iw)
        if s not in seen:
            seen[s] = len(out)
            out.append(iw)
    inv = [seen[sig(ladder.alg.invert(w))] for w in out]
    return out, inv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_puzzle_arguments(ap)
    ap.add_argument("--run", required=True, help="the ladder's run directory")
    ap.add_argument("--rung", type=int, required=True)
    ap.add_argument("--radius", type=int, default=4)
    ap.add_argument("--caps", type=int, nargs="*", default=[3, 6, 9, 12, 15, 18])
    args = ap.parse_args()
    run = Path(args.run)

    entry = entry_from_args(args, default="maltese")
    _full, puzzle, _front = prepare(entry, cache_dir=run.parent / "front", log=quiet)
    model = build_point_model(puzzle)
    structure = analyse(model)
    specs = specs_from_json(json.loads((run / "ladder.json").read_text())["specs"])
    ladder = Ladder(model, structure, specs, mitm_radius=args.radius, log=quiet)
    spec = specs[args.rung]
    feats = ladder._features(spec)
    rungs = sorted((run / "rungs").glob("rung*.json"))
    rungs = [r for r in rungs if not r.name.endswith(".train.json")]
    chosen_file = [r for r in rungs if r.name.startswith(f"rung{args.rung:02d}_")][0]
    chosen = json.loads(chosen_file.read_text())
    prev = [r for r in rungs if r.name.startswith(f"rung{args.rung - 1:02d}_")][0]
    pool = [tuple(w) for w in json.loads(prev.read_text())["next_pool"]]
    cost = model.word_cost
    print(f"rung {args.rung} [{spec.name}]: {len(chosen['words'])} chosen actions, candidate pool {len(pool):,} words")

    # support of every distinct candidate, at the goal
    q0 = Quotient(feats, ActionSet.from_words(model, [pool[0]]))
    goal = q0.goal.astype(np.int64)
    idx = np.arange(q0.n_slots)
    by_sig: dict[bytes, tuple[int, int, tuple]] = {}
    tables = model.compile_many(pool)
    for w, t in zip(pool, tables):
        for cand, tab in ((w, t),):
            sig = _signature(feats, tab)
            c = cost(cand)
            if sig not in by_sig or c < by_sig[sig][1]:
                src = np.concatenate([f.transition(tab)[0] + 0 for f in feats[:1]])
                lut = feats[0].transition(tab)[1]
                new = lut[idx, goal[src]]
                by_sig[sig] = (int((new != goal).sum()), c, cand)
    cands = sorted(by_sig.values(), key=lambda x: (x[0], x[1], x[2]))
    print(f"distinct candidates: {len(cands):,}")
    sup = Counter(s for s, _, _ in cands)
    print("support (slots disturbed at the goal) of the candidates: count, cheapest cost")
    for s in sorted(sup):
        cheapest = min(c for ss, c, _ in cands if ss == s)
        print(f"  support {s:2d}: {sup[s]:7,} candidates, cheapest {cheapest} moves")
    chosen_words = [tuple(w) for w in chosen["words"]]
    chosen_sup = Counter()
    sig_to = {_signature(feats, model.compile(w)): s for s, _, w in cands}
    for w in chosen_words:
        chosen_sup[sig_to.get(_signature(feats, model.compile(w)), -1)] += 1
    print("support of the designer's chosen actions:", dict(sorted(chosen_sup.items())))
    m0, q = mixing(model, feats, chosen_words, chosen["inverse"])
    print(f"designer's actions: {len(chosen_words)}, mixing length {m0}")

    # group of the designer's choice
    from sympy.combinatorics import Permutation, PermutationGroup

    def group_of(words):
        perms = _restricted_perms(model, feats, model.compile_many(list(words)))
        return PermutationGroup([Permutation(list(p)) for p in dict.fromkeys(perms)])

    target = int(group_of(chosen_words).order())
    print(f"group order of the designer's actions: 2^{np.log2(float(target)):.2f}")

    for cap in args.caps:
        pick = [w for s, c, w in cands if s <= cap]
        if not pick:
            print(f"cap {cap}: no candidates")
            continue
        order = int(group_of(pick[:2000]).order()) if len(pick) > 2000 else int(group_of(pick).order())
        gen = "generates the full group" if order == target else f"generates only 2^{np.log2(float(order)):.2f}"
        # keep the cheapest few hundred of the local ones
        keep = sorted([(c, w) for s, c, w in cands if s <= cap])[:200]
        words, inv = close_under_inverse(ladder, model, feats, [w for _, w in keep])
        m, _ = mixing(model, feats, words, inv)
        costs = [cost(w) for w in words]
        print(f"cap {cap:2d}: {len(pick):7,} candidates; first {len(words)} (cheapest, with inverses) cost "
              f"{min(costs)}..{max(costs)}, mixing length {m}; the {min(len(pick), 2000)} considered {gen}")


if __name__ == "__main__":
    main()
