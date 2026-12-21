"""Figures for the project report. Every number is copied from docs/*.md or the project notes."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]
from matplotlib import font_manager
import os
FD = os.path.join(os.environ["LOCALAPPDATA"], "Microsoft", "Windows", "Fonts")
for f in ("lmroman10-regular-tt.ttf", "lmroman10-bold-tt.ttf", "lmroman10-italic-tt.ttf", "lmroman10-bolditalic-tt.ttf"):
    font_manager.fontManager.addfont(os.path.join(FD, f))
BLUE, ORANGE, AQUA = "#3d3d3d", "#000000", "#b3b3b3"      # network, Q / third series, table
INK, INK2, GRID = "#000000", "#333333", "#e6e6e6"
FILL_BLUE, FILL_ORANGE, FILL_AQUA, FILL_GREY = "#d9d9d9", "#f2f2f2", "#ececec", "#ffffff"
plt.rcParams.update({"font.family": "LM Roman TT", "mathtext.fontset": "cm", "font.size": 10.5,
                     "axes.edgecolor": "#000000", "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": True, "axes.spines.right": True})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, title, body="", fill=FILL_GREY, edge="#000000", tsize=10, bsize=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0.0",
                                fc=fill, ec="#000000", lw=0.9))
    if body:
        ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=tsize, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.42, body, ha="center", va="top", fontsize=bsize, color=INK2, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, weight="bold", color=INK)


def arrow(ax, x1, y1, x2, y2, color="#000000", style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13, color=color, lw=1.3,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


# 1. End-to-end pipeline --------------------------------------------------------------------------------------------
fig, ax = canvas(12, 7.6)
ax.text(0.2, 7.35, "A. From a puzzle description to a proven ladder", fontsize=11, weight="bold", color=INK)
row1 = [("1. Input", "move tables (.npz)\n3D model, simulator\nexport, cubing.js"),
        ("2. Compile", "moves become\npermutations;\nwalks replay exactly"),
        ("3. Structure", "orbits, pieces,\norientations, features\n(from moves only)"),
        ("4. Ladder design", "rungs ordered by\nrules 0-7, measured\non the move tables"),
        ("5. Macros", "meet in the middle\n+ Schreier generators\n+ membership test"),
        ("6. Certificate", "exact group orders;\nCOMPLETE, or GAP\nwith a witness state")]
w, h, gap = 1.75, 1.55, 0.2
for i, (t, b) in enumerate(row1):
    x = 0.2 + i * (w + gap)
    box(ax, x, 5.55, w, h, t, b, fill=FILL_GREY)
    if i:
        arrow(ax, x - gap, 6.3, x, 6.3)
ax.text(0.2, 5.05, "B. Per rung: tabulate or learn, then search, replay and accept", fontsize=11, weight="bold", color=INK)
box(ax, 0.2, 3.2, 2.7, 1.35, "Exact table", "cosets $\\leq 6\\times10^{7}$:\nGPU Dijkstra from the goal,\nmacro-priced distances", fill=FILL_AQUA, edge=AQUA)
box(ax, 0.2, 1.45, 2.7, 1.35, "DAVI value network", "larger rungs: walks from goal,\nBellman targets, autopilot\n(walk length, stop, repairs)", fill=FILL_BLUE, edge=BLUE)
box(ax, 3.6, 2.2, 2.6, 1.6, "Beam search", "rung by rung on the GPU,\nwidth 4,096, retried up to\n131,072", fill=FILL_GREY)
box(ax, 6.9, 2.2, 2.4, 1.6, "Replay + accept", "100 states scrambled\n2,000-5,000 moves;\nevery solution replayed", fill=FILL_GREY)
arrow(ax, 2.9, 3.9, 3.6, 3.2)
arrow(ax, 2.9, 2.1, 3.6, 2.8)
arrow(ax, 6.2, 3.0, 6.9, 3.0)
box(ax, 9.9, 2.2, 1.9, 1.6, "Solver", "verified\nsolutions", fill="#ffffff")
arrow(ax, 9.3, 3.0, 9.9, 3.0)
ax.text(0.2, 0.85, "C. Accepted solvers become teachers for one network", fontsize=11, weight="bold", color=INK)
box(ax, 0.2, 0.0, 11.6, 0.65, "teachers pass 50 deep scrambles  $\\rightarrow$  distil whole-puzzle values  $\\rightarrow$  token network (V + Q head)  $\\rightarrow$  unseen puzzles",
    fill=FILL_ORANGE, edge=ORANGE, tsize=8.6)
save(fig, "fig01_pipeline")

# 2. Maltese ladder: bits and cost per rung ------------------------------------------------------------------------
rungs = ["corners", "gear parity", "gear rotation", "gear colour", "ring"]
bits = [21.8, 23.0, 23.0, 51.5, 75.5]
cosets = ["3,674,160", "8,388,608", "8,388,608", "$3.2\\times10^{15}$", "$5.4\\times10^{22}$"]
cost = [10.5, 27.2, 48.8, 88.4, 247.4]
kind = ["table", "table", "table", "network", "network"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.55})
ys = range(len(rungs))[::-1]
for y, b, k, c in zip(ys, bits, kind, cosets):
    a1.barh(y, b, color=AQUA if k == "table" else BLUE, height=0.62, edgecolor="black", linewidth=0.6)
    a1.text(b + 1.2, y, f"{b} bits  ({c})", va="center", fontsize=8.8, color=INK)
a1.set_yticks(list(ys), rungs)
a1.set_xlim(0, 125)
a1.set_xlabel("size of the rung (bits = log2 of the number of cosets)")
a1.set_title("Size of each rung (sum 194.8 bits = $4.5\\times10^{58}$)", fontsize=10, loc="left")
for y, c, k in zip(ys, cost, kind):
    a2.barh(y, c, color=AQUA if k == "table" else BLUE, height=0.62, edgecolor="black", linewidth=0.6)
    a2.text(c + 4, y, f"{c} qt", va="center", fontsize=8.8, color=INK)
a2.set_yticks(list(ys), rungs)
a2.set_xlim(0, 310)
a2.set_xlabel("mean quarter turns per solve")
a2.set_title("Cost of each rung (406.1 qt in all)", fontsize=10, loc="left")
for a in (a1, a2):
    a.grid(axis="x", color=GRID, lw=0.8)
    a.set_axisbelow(True)
fig.text(0.01, -0.06, "light grey: exact table      dark grey: learned value network (DAVI)", fontsize=8.8, color=INK2)
save(fig, "fig02_maltese_ladder")

# 3. Subgroup ladder / cosets (group theory picture) ---------------------------------------------------------------
fig, ax = canvas(12, 4.2)
levels = [("G0 = G", "every reachable state", 6.2), ("G1", "corners solved", 5.2), ("G2", "+ gear parity", 4.2),
          ("G3", "+ gear rotation", 3.3), ("G4", "+ gear colour", 2.5), ("{e}", "solved", 1.5)]
cx = 7.3
for i, (name, desc, wdt) in enumerate(levels):
    y = 3.55 - i * 0.62
    ax.add_patch(FancyBboxPatch((cx - wdt / 2, y), wdt, 0.46, boxstyle="square,pad=0.0",
                                fc=[FILL_GREY, FILL_AQUA, FILL_AQUA, FILL_AQUA, FILL_BLUE, "#ffffff"][i],
                                ec="#000000", lw=0.9))
    ax.text(cx, y + 0.23, f"{name}:  {desc}", ha="center", va="center", fontsize=9.2, color=INK)
ax.text(0.1, 3.95, "Rung i takes a state from G(i) into G(i+1).", fontsize=9.5, color=INK)
ax.text(0.1, 3.62, "It only has to know which coset of G(i+1)", fontsize=9.5, color=INK)
ax.text(0.1, 3.32, "the state is in: [G(i) : G(i+1)] situations.", fontsize=9.5, color=INK)
ax.text(0.1, 2.75, "Its moves (macros) must lie in G(i),", fontsize=9.5, color=INK)
ax.text(0.1, 2.45, "so earlier rungs stay solved.", fontsize=9.5, color=INK)
ax.text(0.1, 1.8, "Lagrange:  |G| = product of the indices,", fontsize=9.5, color=INK)
ax.text(0.1, 1.5, "so the rung sizes (in bits) add up", fontsize=9.5, color=INK)
ax.text(0.1, 1.2, "to the size of the whole puzzle.", fontsize=9.5, color=INK)
idx = ["3,674,160", "8,388,608", "8,388,608", "$3.2\\times10^{15}$", "$5.4\\times10^{22}$"]
for i, v in enumerate(idx):
    y = 3.55 - i * 0.62
    ax.text(10.65, y - 0.08, f"index {v}", ha="left", va="center", fontsize=8.6, color=INK2)
    arrow(ax, 10.5, y + 0.02, 10.5, y - 0.16, color="#9c9c9c")
save(fig, "fig03_subgroup_ladder")

# 4. DAVI training loop for one rung -------------------------------------------------------------------------------
fig, ax = canvas(11, 4.6)
box(ax, 0.2, 2.6, 2.6, 1.35, "1. Random walks", "start at the goal coset;\napply 0..K of the rung's\nmacros (K = 3.5 x mixing)", fill=FILL_GREY)
box(ax, 3.3, 2.6, 2.9, 1.35, "2. Bellman target", "$y(s)=\\min_a\\,[c(a)+V^-(s\\cdot a)]$\n$y(\\mathrm{goal})=0$,\ncapped by the walk cost", fill=FILL_BLUE, edge=BLUE)
box(ax, 6.7, 2.6, 2.0, 1.35, "3. Fit V", "mean squared error,\nAdam, residual MLP", fill=FILL_GREY)
box(ax, 9.0, 2.6, 1.85, 1.35, "4. Refresh", "copy $V$ into $V^-$\nwhen the loss is\nbelow a threshold", fill=FILL_GREY)
arrow(ax, 2.8, 3.27, 3.3, 3.27)
arrow(ax, 6.2, 3.27, 6.7, 3.27)
arrow(ax, 8.7, 3.27, 9.0, 3.27)
ax.add_patch(FancyArrowPatch((9.9, 2.6), (1.5, 2.6), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>",
                             mutation_scale=13, color="#000000", lw=1.0))
ax.text(5.6, 1.35, "repeat; every 5 minutes the autopilot beam-searches 32 held-out states (deep scrambles with",
        ha="center", fontsize=9, color=INK2)
ax.text(5.6, 1.05, "earlier rungs solved) and stops at a plateau, or repairs: longer walks $\\rightarrow$ more macros $\\rightarrow$ wider network",
        ha="center", fontsize=9, color=INK2)
ax.text(5.6, 0.45, "$c(a)$ = the macro's length in primitive moves, so $V$ is measured in the puzzle's own moves",
        ha="center", fontsize=9.5, color=INK, weight="bold")
save(fig, "fig04_davi_loop")

# 5. Teacher $\\rightarrow$ student distillation -------------------------------------------------------------------------------
fig, ax = canvas(11, 4.4)
box(ax, 0.2, 2.6, 3.4, 1.4, "Ladder teacher", "rung $k$: table or network, $h_k(s)$\nlater rungs $j>k$: mean cost on\nmixed states, $m_j$", fill=FILL_AQUA, edge=AQUA)
box(ax, 4.2, 2.6, 2.8, 1.4, "Target", "$V_T(s)=h_k(s)+\\sum_{j>k} m_j$\n(Maltese $m_j$:\n10.6 / 27.0 / 45.6 / 54.0 / 101.6)", fill="#ffffff")
box(ax, 7.6, 2.6, 3.2, 1.4, "Student network", "one network on the whole state;\nplain regression on $V_T$\n(no bootstrapping from itself)", fill=FILL_BLUE, edge=BLUE)
arrow(ax, 3.6, 3.3, 4.2, 3.3)
arrow(ax, 7.0, 3.3, 7.6, 3.3)
box(ax, 0.2, 1.0, 10.6, 1.3, "Which states are labelled",
    "walk states stratified by phase (earlier rungs solved, rung k at a controlled depth, later rungs mixed)\n"
    "+ the teacher's best child + 4 random children of each      (later: + states from the student's own searches,\n"
    "labelled by the teacher: the replay-buffer fix)", fill=FILL_GREY, bsize=8.6)
save(fig, "fig05_distillation")

# 6. Token network architecture ------------------------------------------------------------------------------------
fig, ax = canvas(12, 6.2)
box(ax, 0.2, 4.4, 2.6, 1.5, "Group 1: piece tokens", "one per piece slot\n(73 Maltese, 104 Tangram,\n20 on the 3x3x3); 17 numbers", fill=FILL_BLUE, edge=BLUE, bsize=8)
box(ax, 0.2, 2.6, 2.6, 1.5, "Group 2: generator tokens", "one per turning axis\n(U, L, F on the Maltese);\n5 numbers each", fill=FILL_ORANGE, edge=ORANGE, bsize=8)
box(ax, 0.2, 0.8, 2.6, 1.5, "Pair relations", "17 fixed + 1 dynamic (H)\nnever tokens: added to\nthe attention scores", fill=FILL_GREY, bsize=8)
box(ax, 3.4, 3.0, 1.6, 1.5, "Linear", "each token $\\rightarrow$\n192 numbers", fill=FILL_GREY, bsize=8)
box(ax, 5.5, 2.3, 2.7, 2.9, "Encoder x 4 blocks", "pre-norm RMSNorm\n8 attention heads:\nsoftmax$(QK^T/\\sqrt{d}+B)$\none shared attention,\na feed-forward per group\n\nd = 192, 2.75 M params", fill=FILL_GREY, bsize=8.3)
arrow(ax, 2.8, 5.15, 3.4, 4.0)
arrow(ax, 2.8, 3.35, 3.4, 3.6)
arrow(ax, 5.0, 3.75, 5.5, 3.75)
arrow(ax, 2.8, 1.55, 6.85, 2.3, ls="--")
box(ax, 8.8, 4.25, 3.0, 1.65, "Value head", "attention pooling $\\rightarrow$ MLP $\\rightarrow$ r(s)\n$V(s)=H(s)+r(s)$\nH = fixed rung potential", fill=FILL_BLUE, edge=BLUE, bsize=8.3)
box(ax, 8.8, 0.35, 3.0, 2.4, "Q head (action decoder)", "group 3: one action token per\nallowed macro of the phase;\n2 cross-attention layers read\nthe encoder; one pass scores\nevery child:\n$Q=c(a)+H(s\\cdot a)+r(s)+A(s,a)$", fill=FILL_ORANGE, edge=ORANGE, bsize=8.1)
arrow(ax, 8.2, 4.4, 8.8, 5.0)
arrow(ax, 8.2, 3.0, 8.8, 2.2)
ax.text(10.3, 3.45, "search: Q shortlists $\\kappa\\times W$\nchildren, V re-scores them", ha="center", fontsize=8.4, color=INK2)
save(fig, "fig06_token_net")

# 7. Ladder vs one network: lengths --------------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw={"wspace": 1.05})
t_lbl = ["all-table ladder", "learned ladder", "one network (RL, rung mask)", "one network, plain DAVI"]
t_val = [138.3, 90.0, 80.2, 79.6]
t_col = ["#ffffff", AQUA, BLUE, BLUE]
for i, (l, v, c) in enumerate(zip(t_lbl, t_val, t_col)):
    a1.barh(i, v, color=c, height=0.6, edgecolor="black", linewidth=0.6, hatch="///" if c == "#ffffff" else None)
    a1.text(v + 2, i, f"{v}", va="center", fontsize=9)
a1.set_yticks(range(4), t_lbl)
a1.invert_yaxis()
a1.set_xlim(0, 175)
a1.set_xlabel("mean steps per solve, 100 acceptance states")
a1.set_title("Tangram Cube Extreme", fontsize=10.5, loc="left")
m_lbl = ["learned ladder (3 tables + 2 nets)", "designed ladder (autopilot)", "one 42.5 M MLP (distilled)",
         "ladder, beam 1,024", "2.75 M token net, beam 1,024"]
m_val = [406.1, 431.7, 413.2, 498.3, 451.8]
m_col = [AQUA, AQUA, BLUE, AQUA, BLUE]
for i, (l, v, c) in enumerate(zip(m_lbl, m_val, m_col)):
    a2.barh(i, v, color=c, height=0.6, edgecolor="black", linewidth=0.6)
    a2.text(v + 8, i, f"{v}", va="center", fontsize=9)
a2.set_yticks(range(5), m_lbl)
a2.invert_yaxis()
a2.set_xlim(0, 600)
a2.set_xlabel("mean quarter turns per solve")
a2.set_title("Maltese Gear Cube", fontsize=10.5, loc="left")
a2.axhline(2.5, color="black", lw=0.8, ls=":")
for a in (a1, a2):
    a.grid(axis="x", color=GRID, lw=0.8)
    a.set_axisbelow(True)
fig.text(0.01, -0.04, "light grey: ladder solvers (tables + rung networks)     dark grey: one network for the whole puzzle",
         fontsize=8.8, color=INK2)
save(fig, "fig07_ladder_vs_network")

# 8. Shaping vs plain DAVI on the Tangram --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 3.6))
mins = [10, 21, 31, 41, 51, 61, 71, 81, 92]
shaped = [122.3, 92.2, 81.9, 79.6, 80.3, 77.8, 78.4, 79.7, 79.4]
pm = [31, 41, 61, 71, 81, 91]
plain = [100.0, 91.7, 82.1, 80.4, 79.4, 78.2]
ax.plot(mins, shaped, color="black", lw=1.4, marker="o", ms=5)
ax.plot(pm, plain, color="#808080", lw=1.4, ls="--", marker="s", ms=5)
ax.axhline(91.2, color="black", lw=0.7, ls=":")
ax.text(92, 92.6, "ladder on these states, 91.2", ha="right", fontsize=8.5, color=INK2)
ax.text(10.8, 123, "with rung potential: 16/16 solved at every test", fontsize=9.5, color="black", va="center")
ax.text(32, 103, "plain DAVI: 0 solved before minute 31,\n2/16 at 31, 9/16 at 41, 16/16 from 61", fontsize=9.5, color="#555555")
ax.set_xlabel("training minutes")
ax.set_ylabel("mean steps of solved states")
ax.set_ylim(70, 128)
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
save(fig, "fig08_shaping")

# 9. Single whole-puzzle DAVI network on the Maltese: value drift --------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 3.4))
upd = [36, 52, 68]
deep = [396, 366, 239]
ring = [161, 128, 100]
ax.plot(upd, deep, color="black", lw=1.4, marker="o", ms=5)
ax.plot(upd, ring, color="#808080", lw=1.4, ls="--", marker="s", ms=5)
ax.axhline(427, color="black", lw=0.7, ls=":")
ax.axhline(247, color="#808080", lw=0.7, ls=":")
ax.text(34, 436, "what the ladder really spends: 427", va="bottom", fontsize=8.5, color=INK2)
ax.text(34, 256, "what the ring really costs: 247", va="bottom", fontsize=8.5, color=INK2)
ax.text(69, 239, "deep test states", va="center", fontsize=9.5, color="black")
ax.text(68.5, 100, "a fully mixed ring", va="center", fontsize=9.5, color="#555555")
ax.set_xlim(33, 80)
ax.set_ylim(0, 470)
ax.set_xticks(upd, ["update 36\n(9 refreshes)", "update 52\n(13)", "update 68\n(29)"])
ax.set_ylabel("predicted cost-to-go (qt)")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
save(fig, "fig09_value_drift")

# 10. Q vs V search: length against time ---------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"wspace": 0.3})
pts = [("teacher, W 4,096", 14.6, 400.9, AQUA), ("teacher, W 1,024", 6.4, 498.3, AQUA),
       ("V on every child", 163.2, 451.8, BLUE), ("Q, $\\kappa=1$ (13/16)", 20.5, 1820, ORANGE),
       ("Q, $\\kappa=2$ (15/16)", 23.3, 1460, ORANGE), ("Q, $\\kappa=4$ (15/16)", 29.4, 1014, ORANGE)]
MK = {AQUA: "s", BLUE: "o", ORANGE: "^"}
for l, t, v, c in pts:
    a1.scatter(t, v, s=45, color=c, marker=MK[c], edgecolor="black", linewidth=0.7, zorder=3)
    if t > 100:
        a1.text(t, v + 70, l + " (16/16)", fontsize=8.2, va="bottom", ha="center", color=INK)
    else:
        a1.text(t * 1.12, v + (35 if "1,024" in l else -35), l, fontsize=8.2, va="center", ha="left", color=INK)
a1.set_xscale("log")
a1.set_xlim(4, 400)
a1.set_ylim(0, 2000)
a1.set_xlabel("seconds per state (log scale)")
a1.set_ylabel("mean quarter turns")
a1.set_title("Maltese, 2.75 M specialist, 16 states", fontsize=10, loc="left")
pts2 = [("$\\kappa=2$", 6.2, 155.8, ORANGE), ("$\\kappa=4$", None, 123.4, ORANGE), ("$\\kappa=8$", 10.5, 101.3, ORANGE),
        ("$\\kappa=16$", 17.7, 102.6, ORANGE)]
for l, t, v, c in pts2:
    if t is None:
        continue
    a2.scatter(t, v, s=45, color=c, marker="^", edgecolor="black", linewidth=0.7, zorder=3)
    a2.text(t, v + 4, l, fontsize=8.4, color=INK, ha="center")
a2.axhline(75.6, color="black", lw=0.8, ls=":")
a2.text(19.5, 77.5, "teacher 75.6", ha="right", fontsize=8.4, color=INK2)
a2.set_xlim(4, 20)
a2.set_ylim(60, 170)
a2.set_xlabel("seconds per state")
a2.set_title("David's Gear, 16.8 M multi-puzzle net, 64 states", fontsize=10, loc="left")
for a in (a1, a2):
    a.grid(color=GRID, lw=0.8)
    a.set_axisbelow(True)
fig.text(0.01, -0.05, "squares: ladder teacher   circle: V values every child   triangles: Q head shortlists $\\kappa\\times W$ children, V cuts to $W$",
         fontsize=8.8, color=INK2)
save(fig, "fig10_q_vs_v")

# 11. Pilot 1: extra length over each teacher ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 3.6))
names = ["2x2x2", "Skewb", "8-puzzle", "Pyraminx", "Tangram Extreme", "Helicopter", "3x3x3", "David's Gear (13/16)"]
exc = [0, 0, 0, 1.3, 4.5, 5.2, 12.5, 49.9]
for i, (n, e) in enumerate(zip(names, exc)):
    ax.barh(i, max(e, 0.25), color="#7f7f7f" if e < 20 else "#262626", height=0.6, edgecolor="black", linewidth=0.6)
    ax.text(max(e, 0.25) + 0.8, i, f"+{e}%", va="center", fontsize=9)
ax.set_yticks(range(len(names)), names)
ax.invert_yaxis()
ax.set_xlim(0, 58)
ax.set_xlabel("extra solution length over the puzzle's own teacher (16 states, states both solved)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
save(fig, "fig11_pilot1")

# 12. Zero-shot on the held-out original Tangram -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 3.4))
beams = ["beam 1,024", "beam 64", "beam 8"]
series = [("multi-puzzle pilot 1", [9, 25, 307], "#404040"), ("no values (constant)", [4, 64, 976], "#bfbfbf"),
          ("Tangram Extreme only", [9, 213, 3640], "#ffffff")]
import numpy as np
x = np.arange(3)
for k, (n, v, c) in enumerate(series):
    ax.bar(x + (k - 1) * 0.26, v, width=0.24, color=c, label=n, edgecolor="black", linewidth=0.6, hatch="///" if c == "#ffffff" else None)
    for xi, vi in zip(x, v):
        ax.text(xi + (k - 1) * 0.26, vi * 1.12, f"+{vi}%", ha="center", fontsize=7.8, color=INK)
ax.set_yscale("log")
ax.set_ylim(2, 20000)
ax.set_xticks(x, beams)
ax.set_ylabel("extra length over the teacher (log)")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
save(fig, "fig12_zero_shot")
print("done")
