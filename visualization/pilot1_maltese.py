"""Pilot 1 on the Maltese Gear Cube, which it never saw (zero-shot).

    python visualization/pilot1_maltese.py attention     # attention maps and their similarity (CPU)
    python visualization/pilot1_maltese.py infer         # values and move choices against the Maltese teacher

Compared with:
  specialist  the network of the same size and config trained only on the Maltese (the 16/16 one)
  untrained   the same network with random weights (what the inputs draw by themselves; its value is the ladder
              potential H alone, because its value head starts at zero)
  bias only   pilot 1's attention with the token contents removed: softmax of the relation and colour-match bias
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "visualization" / "output" / "pilot1"
PILOT = ROOT / "data" / "universal" / "multi" / "pilot_192x4.pt"
SPECIALIST = ROOT / "data" / "universal" / "probe" / "maltese" / "pieces_vonly_192x4_382min_w1024.pt"
STAGES = ("corners", "gear_parity", "gear_rot", "gear_col", "ring")
NAMES = {"Corners": "corners", "Centres": "centres", "Edges": "edges", "GearCol": "gear colour",
         "GearRot": "gear turn", "Gen": "moves"}
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2 = "#191919", "#666666"
SEED = 0


def paths() -> None:
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)


# -- attention (CPU) -------------------------------------------------------------------------------------------------

def attention(n_states: int) -> None:
    paths()
    # first import: it hides the GPU
    from visualization.extract import (configure_cpu_threads, load_maltese_cpu, load_token_net_cpu,
                                       sample_stage_states, trace_encode)
    import torch
    from deeprubik.tokens.net import TokenNet, TokenNetConfig

    configure_cpu_threads(4)
    ctx = load_maltese_cpu(verify_reference=True)           # hash-checked against the training representation
    pilot, saved = load_token_net_cpu(PILOT)
    assert "maltese" not in saved["tasks"], "pilot 1 was trained on the Maltese: this is not a zero-shot test"
    specialist, spec_saved = load_token_net_cpu(SPECIALIST)
    assert saved["config"] == spec_saved["config"], "the two networks must have the same config"
    torch.manual_seed(1)
    untrained = TokenNet(TokenNetConfig(**saved["config"])).eval()
    states = sample_stage_states(ctx, n_per_stage=n_states, seed=SEED)

    meta = ctx.meta
    order = meta.order
    out: dict[str, np.ndarray] = {}
    for name, net in (("pilot", pilot), ("specialist", specialist), ("untrained", untrained)):
        for k, s in states.items():
            attn = pool = bias_only = 0
            for part in s.split(16):
                t = trace_encode(net, ctx.env, part, verify=True)
                attn = attn + t["enc_attn"].sum(0)
                pool = pool + t["pool_w"].sum(0)
                if name == "pilot":
                    bias = t["enc_static_bias"][None] + t["enc_match_bias"]
                    bias_only = bias_only + torch.softmax(bias, -1).sum(0)
            out[f"attn_{name}_{k}"] = (attn / len(s)).numpy()[..., order, :][..., order].astype(np.float32)
            out[f"pool_{name}_{k}"] = (pool / len(s)).numpy().astype(np.float32)[meta.piece_order]
            if name == "pilot":
                out[f"bias_{k}"] = (bias_only / len(s)).numpy()[..., order, :][..., order].astype(np.float32)
        print(f"{name}: traced {len(states)} stages x {n_states} states", flush=True)
    groups = [(NAMES[g], sl.stop - sl.start) for g, sl in meta.group_slices.items()]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "maltese.npz", groups=json.dumps(groups), states=n_states, **out)
    plot()
    similarity()


def load():
    z = np.load(OUT / "maltese.npz")
    groups = [(g, int(n)) for g, n in json.loads(str(z["groups"]))]
    attn = {n: np.stack([z[f"attn_{n}_{k}"] for k in range(len(STAGES))])        # (stage, layer, head, N, N)
            for n in ("pilot", "specialist", "untrained")}
    bias = np.stack([z[f"bias_{k}"] for k in range(len(STAGES))])                # (stage, head, N, N)
    pool = {n: np.stack([z[f"pool_{n}_{k}"] for k in range(len(STAGES))]) for n in attn}
    return attn, bias, pool, groups, int(z["states"])


def draw(ax, m: np.ndarray, groups, vmax: float, cmap, xlabels: bool, ylabels: bool):
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    edges = np.cumsum([0] + [c for _, c in groups])
    for e in edges[1:-1]:
        heavy = e == edges[-2]                      # between the pieces and the moves
        ax.axhline(e - 0.5, color=INK2, lw=1.1 if heavy else 0.5)
        ax.axvline(e - 0.5, color=INK2, lw=1.1 if heavy else 0.5)
    centres = (edges[:-1] + edges[1:]) / 2 - 0.5
    labels = [g.replace(" ", "\n") for g, _ in groups]          # two lines, so that none is cut off
    ax.set_xticks(centres, labels if xlabels else [""] * len(groups), rotation=90, fontsize=8, color=INK2)
    ax.set_yticks(centres, labels if ylabels else [""] * len(groups), fontsize=8, color=INK2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color("#c2c2c2")
    return im


def figure(maps, titles, rows: int, cols: int, groups, vmax, title: str, file: str, size: float,
           row_names=None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols + 1.4, size * rows + (1.8 if rows == 1 else 1.1)), squeeze=False,
                             layout="constrained")
    for i in range(rows):
        for j in range(cols):
            im = draw(axes[i, j], maps[i][j], groups, vmax, cmap, i == rows - 1, j == 0)
            if titles[i][j]:
                axes[i, j].set_title(titles[i][j], fontsize=11, color=INK)
        if row_names:
            axes[i, 0].set_ylabel(row_names[i], fontsize=12, color=INK)
    cb = fig.colorbar(im, ax=axes, extend="max", shrink=0.7, pad=0.008)
    cb.set_label("attention relative to uniform (1 = 1/N)", color=INK2)
    fig.suptitle(title, fontsize=13, color=INK)
    fig.savefig(OUT / file, dpi=120)
    plt.close(fig)
    print(f"written {OUT / file}")


def plot() -> None:
    attn, bias, _pool, groups, states = load()
    n = attn["pilot"].shape[-1]
    mean = {k: v.mean((0, 1, 2)) * n for k, v in attn.items()}
    mean["bias"] = bias.mean((0, 1)) * n
    vmax = float(np.percentile(np.stack([mean["pilot"], mean["specialist"]]), 99))
    what = f"Maltese Gear Cube, {states} states per stage; row reads column"

    figure([[mean["pilot"], mean["specialist"], mean["untrained"], mean["bias"]]],
           [["Pilot 1 (never saw it)", "Maltese specialist (trained on it)", "Untrained (random weights)",
             "Pilot 1, bias only (no token contents)"]],
           1, 4, groups, vmax, f"{what}\nmean over all stages, 4 layers and 8 heads", "maltese_00_compare.png", 4.6)

    by_stage = [[attn[k][s].mean((0, 1)) * n for s in range(len(STAGES))] for k in ("pilot", "specialist")]
    vs = float(np.percentile(np.array(by_stage), 99))
    figure(by_stage, [[f"stage: {s}" for s in STAGES], [""] * len(STAGES)], 2, len(STAGES), groups, vs,
           f"{what}\nby solving stage, mean over 4 layers and 8 heads", "maltese_01_by_stage.png", 3.9,
           row_names=["Pilot 1", "Specialist"])

    for key, label, file in (("pilot", "Pilot 1", "maltese_02_pilot_layers_heads.png"),
                             ("specialist", "Maltese specialist", "maltese_03_specialist_layers_heads.png")):
        grid = attn[key].mean(0) * n                                     # (layer, head, N, N)
        figure([list(row) for row in grid],
               [[f"head {j + 1}" if i == 0 else "" for j in range(grid.shape[1])] for i in range(grid.shape[0])],
               grid.shape[0], grid.shape[1], groups, float(np.percentile(grid, 99)),
               f"{label} on the {what}; every layer and head, mean over stages", file, 2.5,
               row_names=[f"layer {i + 1}" for i in range(grid.shape[0])])


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two attention maps off the diagonal."""
    off = ~np.eye(a.shape[-1], dtype=bool)
    return float(np.corrcoef(a[off], b[off])[0, 1])


def similarity() -> None:
    attn, bias, pool, groups, _ = load()
    spec = attn["specialist"].mean(0)                                    # (layer, head, N, N)
    heads = spec.reshape(-1, *spec.shape[-2:])
    print("\nSimilarity to the specialist's attention (correlation, 1 = same pattern)")
    print(f"{'':34s}{'all layers/heads':>17s}{'per layer':>11s}{'best-matching head':>20s}")
    others = {"pilot 1": attn["pilot"].mean(0), "untrained": attn["untrained"].mean(0),
              "pilot 1, bias only": bias.mean(0)[None]}
    for name, a in others.items():
        flat = a.reshape(-1, *a.shape[-2:])
        whole = corr(flat.mean(0), heads.mean(0))
        layer = np.mean([corr(a[l].mean(0), spec[l].mean(0)) for l in range(len(a))]) if len(a) > 1 else np.nan
        best = np.mean([max(corr(h, g) for g in flat) for h in heads])
        print(f"  {name:32s}{whole:17.2f}{layer:11.2f}{best:20.2f}")
    n_pieces = sum(c for g, c in groups if g != "moves")
    target = heads.mean(0)[:n_pieces, :n_pieces]
    print("  without the move tokens: " + ", ".join(
        f"{name} {corr(a.reshape(-1, *a.shape[-2:]).mean(0)[:n_pieces, :n_pieces], target):.2f}"
        for name, a in others.items()))
    p = attn["pilot"].mean((0, 1, 2))
    print(f"\npilot 1's attention against its own bias-only map: {corr(p, bias.mean((0, 1))):.2f}")

    print("\nDoes the attention follow the solving stage? Correlation between the maps of two stages (1 = no change)")
    for name, a in (("pilot 1", attn["pilot"].mean((1, 2))), ("specialist", attn["specialist"].mean((1, 2)))):
        pairs = [corr(a[i], a[j]) for i in range(len(STAGES)) for j in range(i)]
        print(f"  {name:12s} mean {np.mean(pairs):.2f}, lowest {min(pairs):.2f}")

    pieces = [(g, c) for g, c in groups if g != "moves"]
    edges = np.cumsum([0] + [c for _, c in pieces])
    print("\nValue pooling: share of each kind of piece in the value readout (mean over stages)")
    print(f"{'':14s}{'pieces':>8s}{'even':>8s}{'pilot 1':>10s}{'specialist':>12s}{'untrained':>11s}")
    for i, (g, c) in enumerate(pieces):
        row = [pool[n].mean(0)[edges[i]:edges[i + 1]].sum() for n in ("pilot", "specialist", "untrained")]
        print(f"  {g:12s}{c:8d}{c / edges[-1]:8.0%}{row[0]:10.0%}{row[1]:12.0%}{row[2]:11.0%}")


# -- inference against the teacher -----------------------------------------------------------------------------------

def infer(n_states: int) -> None:
    paths()
    import torch
    from scipy.stats import spearmanr
    from deeprubik.tokens.distil.catalog import LESSONS
    from deeprubik.tokens.distil.states import label
    from deeprubik.tokens.net import TokenNet, TokenNetConfig
    from deeprubik.tokens.value import TokenValue

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"building the Maltese ladder and its teacher on {dev} ...", flush=True)
    task = LESSONS["maltese"].task(dev)
    env, cfg = task.env, task.cfg
    tvs = {}
    for name, path in (("pilot 1", PILOT), ("specialist", SPECIALIST)):
        saved = torch.load(path, map_location=dev, weights_only=False)
        net = TokenNet(TokenNetConfig(**saved["config"])).to(dev)
        net.load_state_dict(saved["net"])
        tvs[name] = TokenValue(net.eval(), env, task.baseline)

    def h_only(states):
        v = tvs["pilot 1"].potential(states).clamp(min=0)
        return torch.where(env.is_goal(states), torch.zeros_like(v), v)

    values = {"H only (untrained)": h_only, "pilot 1": tvs["pilot 1"].value, "specialist": tvs["specialist"].value}
    result = {}
    for k in range(env.K):
        rows, need = [], n_states
        while need > 0:                                     # states of stage k, walked as training walked them
            m = need * 3
            x = env.goal_batch(m)
            if k + 1 < env.K:
                x = task.sampler.walk(x, k + 1, torch.full((m,), cfg.mix_walks[k + 1], device=env.device))
            x = task.sampler.walk(x, k, torch.randint(1, cfg.depths[k] + 1, (m,), device=env.device))
            x = x[env.phase(x) == k][:need]
            rows.append(x)
            need -= x.shape[0]
        states, v_t, q_t = label(env, task.teacher, torch.cat(rows))[k]
        best = q_t.min(1).values
        res = {"actions": int(q_t.shape[1]), "random_regret": float((q_t.mean(1) - best).mean())}
        for name, value in values.items():
            q = []
            for part in states.split(max(1, 4096 // q_t.shape[1])):
                kids = env.children(part, k)
                v = value(kids.reshape(-1, kids.shape[-1])).reshape(part.shape[0], -1)
                q.append(env.phase_costs[k][None, :] + v)
            q = torch.cat(q)
            # greedy choice; moves that tie for the lowest value count equally, as if picked at random among them
            tied = (q <= q.min(1, keepdim=True).values + 1e-4).float()
            regret = (q_t * tied).sum(1) / tied.sum(1) - best
            res[name] = {"regret": float(regret.mean()),
                         "rank_corr": float(spearmanr(value(states).cpu().numpy(), v_t.cpu().numpy())[0])}
        res["teacher_std"] = float(v_t.std())
        for name, tv in tvs.items():                        # r: what the network adds to the ladder potential H
            with torch.no_grad(), tv.autocast():
                res[name]["r_std"] = float(tv.net.encode(*tv.inputs(states))[2].std())
        result[STAGES[k]] = res
        print(f"  {STAGES[k]}: done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "maltese_infer.json").write_text(json.dumps({"states_per_stage": n_states, "seed": SEED,
                                                        "stages": result}, indent=1))
    names = list(values)
    print("\nGreedy move choice: share of a random choice's waste removed (100% = the teacher's choice, 0% = random)")
    print(f"{'stage':13s}{'moves':>6s}" + "".join(f"{n:>21s}" for n in names))
    for s, r in result.items():
        print(f"{s:13s}{r['actions']:6d}"
              + "".join(f"{1 - r[n]['regret'] / r['random_regret']:21.0%}" for n in names))
    print("\nValue ordering of states: rank correlation with the teacher's value (1 = same order)")
    print(f"{'stage':19s}" + "".join(f"{n:>21s}" for n in names))
    for s, r in result.items():
        print(f"{s:19s}" + "".join(f"{r[n]['rank_corr']:21.2f}" for n in names))
    print("\nSpread (std) over states of what each network adds to H, against the spread of the teacher's value")
    print(f"{'stage':19s}{'teacher value':>21s}{'pilot 1':>21s}{'specialist':>21s}")
    for s, r in result.items():
        print(f"{s:19s}{r['teacher_std']:21.1f}{r['pilot 1']['r_std']:21.1f}{r['specialist']['r_std']:21.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("attention", "infer", "plot"))
    ap.add_argument("--states", type=int, default=None, help="per stage (attention: 64, infer: 256)")
    args = ap.parse_args()
    if args.what == "attention":
        attention(args.states or 64)
    elif args.what == "infer":
        infer(args.states or 256)
    else:
        plot()
        similarity()


if __name__ == "__main__":
    main()
