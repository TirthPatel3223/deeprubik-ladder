"""Figure for the Megaminx Q-network summary. Every number is read from data/qrung/megaminx/*.json."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

OUT, DATA = sys.argv[1], sys.argv[2]
FD = os.path.join(os.environ["LOCALAPPDATA"], "Microsoft", "Windows", "Fonts")
for f in ("lmroman10-regular-tt.ttf", "lmroman10-bold-tt.ttf", "lmroman10-italic-tt.ttf"):
    font_manager.fontManager.addfont(os.path.join(FD, f))
plt.rcParams.update({"font.family": "LM Roman TT", "mathtext.fontset": "cm", "font.size": 10.5,
                     "axes.edgecolor": "#000000", "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.color": "#333333", "ytick.color": "#333333"})
DARK, LIGHT = "#3d3d3d", "#d9d9d9"


def load(name):
    return json.load(open(os.path.join(DATA, name)))


base_gpu, q_gpu = load("ladder_baseline_gpu.json"), load("ladder_q_gpu.json")
base_cpu, q_cpu = load("ladder_baseline_cpu_n10.json"), load("ladder_q_cpu_int8.json")

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), gridspec_kw={"width_ratios": [1, 1, 1.25]})

# (a) parameters per learned rung
ax = axes[0]
rungs = ["rung 1", "rung 2", "rung 3"]
v_par = [2.180104, 2.512904, 3.127304]
q_par = [0.700952, 0.865810, 1.171982]
x = np.arange(3)
ax.bar(x - 0.19, v_par, 0.38, color=LIGHT, edgecolor="#000000", lw=0.7, label="value net (512×3)")
ax.bar(x + 0.19, q_par, 0.38, color=DARK, edgecolor="#000000", lw=0.7, label="Q net (256×3)")
ax.set_xticks(x, rungs)
ax.set_ylabel("parameters (millions)")
ax.set_title("(a) network size", fontsize=10.5)
ax.legend(frameon=False, fontsize=8.8, loc="upper left")
ax.set_ylim(0, 3.9)

# (b) seconds per solve, log scale
ax = axes[1]
vals = [[base_gpu["summary"]["mean_seconds"], q_gpu["summary"]["mean_seconds"]],
        [base_cpu["summary"]["mean_seconds"], q_cpu["summary"]["mean_seconds"]]]
x = np.arange(2)
ax.bar(x - 0.19, [v[0] for v in vals], 0.38, color=LIGHT, edgecolor="#000000", lw=0.7, label="value ladder")
ax.bar(x + 0.19, [v[1] for v in vals], 0.38, color=DARK, edgecolor="#000000", lw=0.7, label="Q ladder")
for i, (a, b) in enumerate(vals):
    ax.text(i - 0.19, a * 1.12, f"{a:.2f}" if a < 10 else f"{a:.1f}", ha="center", va="bottom", fontsize=8.6)
    ax.text(i + 0.19, b * 1.12, f"{b:.2f}", ha="center", va="bottom", fontsize=8.6)
ax.set_yscale("log")
ax.set_ylim(0.2, 200)
ax.set_xticks(x, ["GPU", "CPU, 4 threads\n(Q: int8)"])
ax.set_ylabel("seconds per solve")
ax.set_title("(b) time per solve", fontsize=10.5)
ax.legend(frameon=False, fontsize=8.8, loc="upper left")

# (c) moves per rung, paired on the same 100 scrambles
ax = axes[2]
pb = np.array([r["per_rung"] for r in base_gpu["rows"]], float)
pq = np.array([r["per_rung"] for r in q_gpu["rows"]], float)
x = np.arange(4)
ax.bar(x - 0.19, pb.mean(0), 0.38, color=LIGHT, edgecolor="#000000", lw=0.7, label="value ladder")
ax.bar(x + 0.19, pq.mean(0), 0.38, color=DARK, edgecolor="#000000", lw=0.7, label="Q ladder")
d = pq - pb
for i in range(4):
    if i == 0:
        ax.text(i, pb[:, 0].mean() + 1.5, "table\n(same)", ha="center", va="bottom", fontsize=8.4)
        continue
    se = d[:, i].std(ddof=1) / np.sqrt(len(d))
    ax.text(i, max(pb[:, i].mean(), pq[:, i].mean()) + 1.2, f"{d[:, i].mean():+.1f} ± {se:.1f}".replace("-", "\u2212"),
            ha="center", va="bottom", fontsize=8.4)
ax.set_xticks(x, ["rung 0", "rung 1", "rung 2", "rung 3"])
ax.set_ylabel("mean moves in the rung")
ax.set_ylim(0, 52)
ax.set_title("(c) solution length per rung (GPU, n = 100)", fontsize=10.5)
ax.legend(frameon=False, fontsize=8.8, loc="upper left")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "megaminx_q_fig1.png"), dpi=200, bbox_inches="tight", facecolor="white")
print("wrote", os.path.join(OUT, "megaminx_q_fig1.png"))
