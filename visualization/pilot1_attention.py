"""Encoder self-attention heatmaps of the pilot 1 network (data/universal/multi/pilot_192x4.pt, 4 layers x 8 heads)
on its 8 training puzzles. CPU only.

    python visualization/pilot1_attention.py                        # extract, then plot
    python visualization/pilot1_attention.py --plot-only            # redraw from the saved arrays
    python visualization/pilot1_attention.py --puzzles pg_3x3x3     # one puzzle

Each puzzle's attention is the mean over states drawn the way training drew them (its PhaseSampler). The tokens are
the puzzle's piece slots, grouped by kind of piece, then its move generators. A row is the token that is reading, a
column the token it reads. Cells show attention x N, so 1 means "what uniform attention over the N tokens would give",
which makes puzzles of different sizes comparable.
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
CHECKPOINT = ROOT / "data" / "universal" / "multi" / "pilot_192x4.pt"
TITLES = {"pg_2x2x2": "2x2x2", "pg_skewb": "Skewb", "pg_pyraminx": "Pyraminx", "pg_3x3x3": "3x3x3",
          "pg_helicopter": "Helicopter Cube", "tiles_8": "8-puzzle", "davids_gear": "David's Gear",
          "tangram_extreme": "Tangram Extreme"}
# one hue, light to dark; zero is the page colour
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2 = "#191919", "#666666"


# -- extraction (needs torch) ----------------------------------------------------------------------------------------

def groups_of(tp) -> list[tuple[str, int]]:
    """(label, number of tokens) of each block of tokens, in the network's own order: the piece slots of each kind of
    piece ("slots x positions per slot"), then the move generators."""
    orbit = tp.pieces_spec.orbit
    kinds = tp.wp.ladder.structure.orbits
    out = [(f"{int((orbit == o).sum())}×{kinds[o].k}", int((orbit == o).sum())) for o in range(len(kinds))]
    return out + [("moves", int(tp.pview.gen.shape[0]))]


def extract(names: list[str], n_states: int, seed: int) -> None:
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    os.chdir(ROOT)                                  # the task loaders use paths relative to the repository
    # first import: it hides the GPU, so a running training job is not touched
    from visualization.extract import configure_cpu_threads, load_token_net_cpu, trace_encode
    import torch
    from distil_multi import TASKS

    configure_cpu_threads(4)
    net, saved = load_token_net_cpu(CHECKPOINT)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name not in saved["tasks"]:
            raise SystemExit(f"{name} is not one of pilot 1's puzzles: {', '.join(saved['tasks'])}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        print(f"{name}: building ...", flush=True)
        task = TASKS[name][1]("cpu", lambda _m: None)
        tp = task.tp
        states = task.sampler.sample(n_states)
        total = 0
        for part in states.split(16):
            # verify: the traced pass must give the same value and tokens as the network's own encode()
            total = total + trace_encode(net, tp, part, verify=True)["enc_attn"].sum(0)
        attn = (total / states.shape[0]).numpy().astype(np.float32)          # (layers, heads, N, N)
        groups = groups_of(tp)
        assert sum(n for _, n in groups) == attn.shape[-1], f"{name}: groups {groups} for {attn.shape[-1]} tokens"
        np.savez_compressed(OUT / f"{name}.npz", attn=attn, groups=json.dumps(groups), states=states.shape[0])
        print(f"{name}: {attn.shape[-1]} tokens {groups}, {states.shape[0]} states", flush=True)


# -- plots (numpy and matplotlib only) -------------------------------------------------------------------------------

def load(name: str) -> tuple[np.ndarray, list[tuple[str, int]], int]:
    z = np.load(OUT / f"{name}.npz")
    return z["attn"], [(g, int(n)) for g, n in json.loads(str(z["groups"]))], int(z["states"])


def draw(ax, m: np.ndarray, groups, vmax: float, cmap, xlabels: bool, ylabels: bool):
    n = m.shape[0]
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    edges = np.cumsum([0] + [c for _, c in groups])
    for e in edges[1:-1]:
        heavy = e == edges[-2]                      # between the pieces and the moves
        ax.axhline(e - 0.5, color=INK2, lw=1.1 if heavy else 0.5)
        ax.axvline(e - 0.5, color=INK2, lw=1.1 if heavy else 0.5)
    centres = (edges[:-1] + edges[1:]) / 2 - 0.5
    # blocks are in orbit order, so the position is the orbit number the ladders use (orbit2_full = block "o2")
    labels = [g if g == "moves" else f"o{i} {g}" for i, (g, _) in enumerate(groups)]
    labels = [t if c >= 0.07 * n else "" for t, (_, c) in zip(labels, groups)]   # none on a very thin block
    ax.set_xticks(centres, labels if xlabels else [""] * len(groups), rotation=90, fontsize=8, color=INK2)
    ax.set_yticks(centres, labels if ylabels else [""] * len(groups), fontsize=8, color=INK2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color("#c2c2c2")
    return im


def plot(names: list[str]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    data = {n: load(n) for n in names}
    written = []

    # 1. one panel per puzzle: the mean over layers, heads and states
    mean = {n: d[0].mean((0, 1)) * d[0].shape[-1] for n, d in data.items()}
    vmax = float(np.percentile(np.concatenate([m.ravel() for m in mean.values()]), 99))
    cols = min(4, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.7 * rows + 1.2), squeeze=False,
                             layout="constrained")
    for ax, n in zip(axes.flat, names):
        im = draw(ax, mean[n], data[n][1], vmax, cmap, True, True)
        ax.set_title(f"{TITLES.get(n, n)}  ({mean[n].shape[0]} tokens)", fontsize=12, color=INK)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes, extend="max", shrink=0.6, pad=0.01)
    cb.set_label("attention relative to uniform (1 = 1/N)", color=INK2)
    fig.suptitle("Pilot 1 encoder self-attention, mean over 4 layers, 8 heads and the sampled states\n"
                 "row = token that reads, column = token it reads;  block label = orbit number, piece slots × positions per slot;  "
                 "'moves' = move generators;  thin unlabelled blocks = kinds with only 1-3 slots",
                 fontsize=13, color=INK)
    path = OUT / "00_all_puzzles.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    written.append(path)

    # 2. per puzzle: every layer and head
    for n, (attn, groups, states) in data.items():
        layers, heads, size, _ = attn.shape
        rel = attn * size
        vmax = float(np.percentile(rel, 99))
        fig, axes = plt.subplots(layers, heads, figsize=(2.5 * heads + 1, 2.5 * layers + 0.9), squeeze=False,
                                 layout="constrained")
        for i in range(layers):
            for j in range(heads):
                im = draw(axes[i, j], rel[i, j], groups, vmax, cmap, i == layers - 1, j == 0)
                if i == 0:
                    axes[i, j].set_title(f"head {j + 1}", fontsize=11, color=INK)
            axes[i, 0].set_ylabel(f"layer {i + 1}", fontsize=12, color=INK)
        cb = fig.colorbar(im, ax=axes, extend="max", shrink=0.6, pad=0.008)
        cb.set_label("attention relative to uniform (1 = 1/N)", color=INK2)
        fig.suptitle(f"Pilot 1 on {TITLES.get(n, n)}: encoder self-attention by layer and head "
                     f"(mean over {states} states; row reads column)", fontsize=14, color=INK)
        path = OUT / f"{n}_layers_heads.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        written.append(path)
    return written


def summary(names: list[str]) -> None:
    """For the piece tokens' rows, by layer: the attention they put on themselves, on the other pieces of their kind
    and on the move tokens, each over what uniform attention would put there (1 = uniform)."""
    print("\npuzzle            layer   self   same kind   moves")
    for n in names:
        attn, groups, _ = load(n)
        size = attn.shape[-1]
        kind = np.concatenate([np.full(c, i) for i, (_, c) in enumerate(groups)])
        pieces = kind < len(groups) - 1
        eye = np.eye(size, dtype=bool)
        masks = [eye, (kind[:, None] == kind[None, :]) & ~eye, np.broadcast_to(~pieces[None, :], (size, size))]
        for layer, a in enumerate(attn.mean(1)):
            ratio = [a[pieces][m[pieces]].sum() / (m[pieces].sum() / size) for m in masks]
            print(f"{TITLES.get(n, n):16s}  {layer + 1:5d}  {ratio[0]:5.1f}  {ratio[1]:10.2f}  {ratio[2]:6.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzles", default=",".join(TITLES))
    ap.add_argument("--states", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    names = [p for p in args.puzzles.split(",") if p]
    if not args.plot_only:
        extract(names, args.states, args.seed)
    for path in plot(names):
        print(f"written {path}")
    summary(names)


if __name__ == "__main__":
    main()
