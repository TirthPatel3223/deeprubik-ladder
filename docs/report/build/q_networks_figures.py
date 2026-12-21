"""Figure for the Q-network summary (four puzzles). Every number is read from data/qrung/mem/*.json."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

OUT, QDIR = sys.argv[1], sys.argv[2]
FD = os.path.join(os.environ["LOCALAPPDATA"], "Microsoft", "Windows", "Fonts")
for f in ("lmroman10-regular-tt.ttf", "lmroman10-bold-tt.ttf", "lmroman10-italic-tt.ttf"):
    font_manager.fontManager.addfont(os.path.join(FD, f))
plt.rcParams.update({"font.family": "LM Roman TT", "mathtext.fontset": "cm", "font.size": 10.5,
                     "axes.edgecolor": "#000000", "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.color": "#333333", "ytick.color": "#333333"})
DARK, LIGHT = "#3d3d3d", "#d9d9d9"
KEYS = ["megaminx", "tangram", "maltese", "curvy"]
LABELS = ["Megaminx", "Tangram\nExtreme", "Maltese", "Curvy\nCopter Plus"]
PARAMS_V = [7.820312, 16.560002, 15.166002, 12.057724]
PARAMS_Q = [2.738744, 4.681591, 5.042644, 7.192731]


def load(name):
    p = os.path.join(QDIR, "mem", name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def lens(run):
    return [r.get("length", r.get("moves")) for r in run["rows"] if r["ok"]]


R = {k: {t: load(f"{k}_{t}") for t in ("base_gpu", "q_gpu", "base_cpu", "q_cpu")} for k in KEYS}
x = np.arange(len(KEYS))
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
axes = axes.ravel()


def pair(ax, a, b, ylabel, title, log=False, fmt="{:.1f}", la="value", lb="Q"):
    ax.bar(x - 0.19, [v if v is not None else 0 for v in a], 0.38, color=LIGHT, edgecolor="#000000", lw=0.7, label=la)
    ax.bar(x + 0.19, b, 0.38, color=DARK, edgecolor="#000000", lw=0.7, label=lb)
    for i, (u, v) in enumerate(zip(a, b)):
        for xx, val in ((i - 0.19, u), (i + 0.19, v)):
            if val is None:
                continue
            ax.text(xx, val * (1.1 if log else 1.0) + (0 if log else 0.01 * ax.get_ylim()[1]), fmt.format(val),
                    ha="center", va="bottom", fontsize=8.6)
    if log:
        ax.set_yscale("log")
    ax.set_xticks(x, LABELS, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.6, loc="upper left")


ax = axes[0]
ax.set_ylim(0, 21)
pair(ax, PARAMS_V, PARAMS_Q, "parameters (millions)", "(a) network size")

ax = axes[1]
bcpu = [np.mean([r["seconds"] for r in R[k]["base_cpu"]["rows"]]) if R[k]["base_cpu"] else None for k in KEYS]
qcpu = [np.mean([r["seconds"] for r in R[k]["q_cpu"]["rows"]]) for k in KEYS]
ax.set_ylim(0.5, 3000)
pair(ax, bcpu, qcpu, "seconds per solve", "(b) time per solve, CPU", log=True,
     fmt="{:.3g}")

ax = axes[2]
bram = [R[k]["base_cpu"]["summary"]["ram_peak_mb"] / 1024 if R[k]["base_cpu"] else None for k in KEYS]
qram = [R[k]["q_cpu"]["summary"]["ram_peak_mb"] / 1024 for k in KEYS]
ax.set_ylim(0, max([v for v in bram + qram if v]) * 1.3)
pair(ax, bram, qram, "peak RAM (GB)", "(c) peak RAM, CPU", fmt="{:.1f}")

ax = axes[3]
diffs, ses = [], []
for k in KEYS:
    b, q = R[k]["base_gpu"], R[k]["q_gpu"]
    dl = [rq.get("length", rq.get("moves")) - rb.get("length", rb.get("moves"))
          for rb, rq in zip(b["rows"], q["rows"]) if rb["ok"] and rq["ok"]]
    base = np.mean(lens(b))
    diffs.append(100 * np.mean(dl) / base)
    ses.append(100 * np.std(dl, ddof=1) / np.sqrt(len(dl)) / base)
ax.bar(x, diffs, 0.5, color=DARK, edgecolor="#000000", lw=0.7, yerr=ses, capsize=3, error_kw={"lw": 0.8})
ax.axhline(0, color="#000000", lw=0.7)
for i, v in enumerate(diffs):
    ax.text(i, v + ses[i] + 0.6, f"{v:+.1f}%".replace("-", "\u2212"), ha="center", va="bottom", fontsize=8.2)
ax.set_ylim(min(0, min(diffs)) - 3, max(diffs) + 6)
ax.set_xticks(x, LABELS, fontsize=9)
ax.set_ylabel("Q − value, % of value length")
ax.set_title("(d) solution length change (GPU)", fontsize=10.5)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "q_networks_fig1.png"), dpi=200, bbox_inches="tight", facecolor="white")
print("wrote", os.path.join(OUT, "q_networks_fig1.png"))
