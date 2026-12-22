"""Static high-DPI attention heatmaps and Markdown quantitative summary for the Maltese Gear Cube transformer."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless high-DPI rendering

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec

from visualization.extract import (
    GROUP_ORDER,
    PIECE_GROUP_ORDER,
    STAGE_DESCRIPTIONS,
    MalteseContext,
    TokenMetadata,
    compute_attention_rollout,
    format_action_word,
    group_attention_matrix,
    reorder_last,
    reorder_square,
)

SHORT_STAGE_NAMES: tuple[str, ...] = (
    "R0: corners\n(6 moves)",
    "R1: gear_parity\n(696 macros)",
    "R2: gear_rot\n(669 macros)",
    "R3: gear_col\n(376 macros)",
    "R4: ring\n(72 macros)",
)

SINGLE_LINE_STAGES: tuple[str, ...] = (
    "R0: corners",
    "R1: gear_parity",
    "R2: gear_rot",
    "R3: gear_col",
    "R4: ring",
)

GROUP_COLORS: dict[str, str] = {
    "Corners": "#e63946",
    "Centres": "#f4a261",
    "Edges": "#e9c46a",
    "GearCol": "#2a9d8f",
    "GearRot": "#264653",
    "Gen": "#8338ec",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
    })


def _draw_group_guides(
    ax: plt.Axes,
    meta: TokenMetadata,
    both_axes: bool = True,
    piece_only: bool = False,
    line_color: str = "white",
    line_alpha: float = 0.75,
    lw: float = 0.9,
) -> None:
    """Draw crisp divider lines and centered group tick labels on token-indexed axes."""
    boundaries = meta.piece_boundaries if piece_only else meta.group_boundaries
    slices = meta.piece_group_slices if piece_only else meta.group_slices
    groups = PIECE_GROUP_ORDER if piece_only else GROUP_ORDER

    centers = [(slices[g].start + slices[g].stop - 1) / 2.0 for g in groups]
    tick_labels = [f"{g}\n({slices[g].stop - slices[g].start})" for g in groups]

    for b in boundaries:
        ax.axvline(b - 0.5, color=line_color, alpha=line_alpha, linewidth=lw)
        if both_axes:
            ax.axhline(b - 0.5, color=line_color, alpha=line_alpha, linewidth=lw)

    ax.set_xticks(centers)
    ax.set_xticklabels(tick_labels, rotation=35, ha="right", fontsize=7.5)
    if both_axes:
        ax.set_yticks(centers)
        ax.set_yticklabels([f"{g} ({slices[g].stop - slices[g].start})" for g in groups], fontsize=7.5)


def _annotate_small_matrix(ax: plt.Axes, mat: np.ndarray, fmt: str = ".2f", threshold: float | None = None) -> None:
    """Annotate numeric values inside small (e.g. 6x6 or 5x6) heatmap cells."""
    vmax = float(np.nanmax(np.abs(mat))) if mat.size else 1.0
    thr = threshold if threshold is not None else 0.55 * vmax
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = float(mat[i, j])
            color = "white" if abs(v) > thr else "black"
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=7, color=color, fontweight="medium")


def _entropy(probs: np.ndarray) -> np.ndarray:
    """Shannon entropy (in nats) along the last axis."""
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def _save_fig(fig: plt.Figure, path: Path, dpi: int = 200) -> None:
    import time
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.savefig(tmp, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.25 * (attempt + 1))


# ---------------------------------------------------------------------------
# Suite A: 16/16 V-only Encoder Attention (pieces_vonly_192x4_382min_w1024.pt)
# ---------------------------------------------------------------------------

def plot_01_encoder_stage_overview(
    enc_by_stage: dict[int, dict[str, Any]], meta: TokenMetadata, out_dir: Path
) -> Path:
    """5-panel 76x76 mean encoder self-attention across all 5 solver stages."""
    _apply_style()
    mats = []
    for k in range(5):
        # Average over batch, layers, and heads -> (76, 76), reordered cleanly
        m = enc_by_stage[k]["enc_attn"].mean(dim=(0, 1, 2)).numpy()
        mats.append(reorder_square(m, meta.order))

    vmax = float(np.percentile(np.stack(mats), 99.3))
    fig, axes = plt.subplots(1, 5, figsize=(23, 5.5), constrained_layout=True)
    for k, ax in enumerate(axes):
        im = ax.imshow(mats[k], cmap="magma", vmin=0.0, vmax=vmax, interpolation="nearest", aspect="equal")
        _draw_group_guides(ax, meta, both_axes=True, line_color="#90e0ef", line_alpha=0.65, lw=0.8)
        ax.set_title(SHORT_STAGE_NAMES[k], fontweight="bold", pad=8)
        ax.set_xlabel("Key Token (attended to)")
        if k == 0:
            ax.set_ylabel("Query Token (attending from)")
        else:
            ax.set_yticklabels([])
    cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cbar.set_label("Mean Attention Weight (layers 0–3, heads 0–7)")
    fig.suptitle(
        "Maltese 16/16 Piece-Token Transformer — Encoder Self-Attention (76 × 76) Across All 5 Solver Stages",
        fontsize=13, fontweight="bold", y=1.08,
    )
    path = out_dir / "01_encoder_stage_overview_76x76.png"
    _save_fig(fig, path)
    return path


def plot_02_encoder_layers_by_stage_6x6(
    enc_by_stage: dict[int, dict[str, Any]], meta: TokenMetadata, out_dir: Path
) -> Path:
    """4 layers × 5 stages grid of 6×6 piece-group-to-piece-group attention mass."""
    _apply_style()
    grid = np.zeros((4, 5, len(GROUP_ORDER), len(GROUP_ORDER)), dtype=np.float64)
    for k in range(5):
        # Average over batch & heads -> (4, 76, 76)
        per_layer = enc_by_stage[k]["enc_attn"].mean(dim=(0, 2)).numpy()
        for layer in range(4):
            ordered = reorder_square(per_layer[layer], meta.order)
            grid[layer, k] = group_attention_matrix(ordered, meta)

    vmax = max(0.55, float(grid.max()))
    fig, axes = plt.subplots(4, 5, figsize=(19, 13.5), constrained_layout=True)
    for layer in range(4):
        for k in range(5):
            ax = axes[layer, k]
            mat = grid[layer, k]
            im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=vmax, interpolation="nearest")
            _annotate_small_matrix(ax, mat, fmt=".2f", threshold=0.52 * vmax)
            ax.set_xticks(range(len(GROUP_ORDER)))
            ax.set_yticks(range(len(GROUP_ORDER)))
            if layer == 0:
                ax.set_title(SHORT_STAGE_NAMES[k], fontweight="bold")
            if layer == 3:
                ax.set_xticklabels(GROUP_ORDER, rotation=35, ha="right")
                ax.set_xlabel("Key Group")
            else:
                ax.set_xticklabels([])
            if k == 0:
                ax.set_yticklabels(GROUP_ORDER)
                ax.set_ylabel(f"Layer {layer}\nQuery Group", fontweight="bold")
            else:
                ax.set_yticklabels([])
    cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cbar.set_label("Total Attention Mass Sent to Key Group (row sum = 1.00)")
    fig.suptitle(
        "Encoder Self-Attention by Piece Group (6 × 6) Across Layers 0–3 and Solver Stages 0–4",
        fontsize=13, fontweight="bold",
    )
    path = out_dir / "02_encoder_layers_by_stage_6x6.png"
    _save_fig(fig, path)
    return path


def plot_03_encoder_stage_diffs(
    enc_by_stage: dict[int, dict[str, Any]], meta: TokenMetadata, out_dir: Path
) -> Path:
    """Diverging difference heatmaps between consecutive solver stages (76×76 + 6×6)."""
    _apply_style()
    stage_mats = [
        reorder_square(enc_by_stage[k]["enc_attn"].mean(dim=(0, 1, 2)).numpy(), meta.order)
        for k in range(5)
    ]
    pairs = [
        (1, 0, "R1 (gear_parity) − R0 (corners)\n[Corners Solved]"),
        (2, 1, "R2 (gear_rot) − R1 (gear_parity)\n[Gear Parity Solved]"),
        (3, 2, "R3 (gear_col) − R2 (gear_rot)\n[Gear Rotations Solved]"),
        (4, 3, "R4 (ring) − R3 (gear_col)\n[All Gears Solved]"),
    ]
    diffs_76 = [stage_mats[b] - stage_mats[a] for b, a, _ in pairs]
    diffs_6 = [group_attention_matrix(stage_mats[b], meta) - group_attention_matrix(stage_mats[a], meta)
               for b, a, _ in pairs]

    lim76 = max(1e-4, float(np.percentile(np.abs(np.stack(diffs_76)), 99.5)))
    lim6 = max(0.02, float(np.max(np.abs(np.stack(diffs_6)))))

    fig, axes = plt.subplots(2, 4, figsize=(21, 9.8), constrained_layout=True)
    for col, (_, _, title) in enumerate(pairs):
        ax_top = axes[0, col]
        im_top = ax_top.imshow(
            diffs_76[col],
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-lim76, vcenter=0.0, vmax=lim76),
            interpolation="nearest",
        )
        _draw_group_guides(ax_top, meta, both_axes=True, line_color="black", line_alpha=0.45, lw=0.7)
        ax_top.set_title(title, fontweight="bold")
        if col == 0:
            ax_top.set_ylabel("76 × 76 Token Diff\nQuery Token", fontweight="bold")
        else:
            ax_top.set_yticklabels([])

        ax_bot = axes[1, col]
        im_bot = ax_bot.imshow(
            diffs_6[col],
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-lim6, vcenter=0.0, vmax=lim6),
            interpolation="nearest",
        )
        _annotate_small_matrix(ax_bot, diffs_6[col], fmt="+.2f", threshold=0.55 * lim6)
        ax_bot.set_xticks(range(len(GROUP_ORDER)))
        ax_bot.set_xticklabels(GROUP_ORDER, rotation=35, ha="right")
        ax_bot.set_yticks(range(len(GROUP_ORDER)))
        ax_bot.set_xlabel("Key Group")
        if col == 0:
            ax_bot.set_yticklabels(GROUP_ORDER)
            ax_bot.set_ylabel("6 × 6 Group Mass Diff\nQuery Group", fontweight="bold")
        else:
            ax_bot.set_yticklabels([])

    cb1 = fig.colorbar(im_top, ax=axes[0, :], fraction=0.015, pad=0.01)
    cb1.set_label("Δ Attention Weight (Red = gained, Blue = dropped)")
    cb2 = fig.colorbar(im_bot, ax=axes[1, :], fraction=0.015, pad=0.01)
    cb2.set_label("Δ Group Attention Mass")
    fig.suptitle(
        "How Encoder Self-Attention Reorganizes as Each Rung Is Solved (Stage Transitions)",
        fontsize=13, fontweight="bold",
    )
    path = out_dir / "03_encoder_stage_diffs_76x76.png"
    _save_fig(fig, path)
    return path


def plot_04_encoder_heads_rung1_vs_rung2(
    enc_by_stage: dict[int, dict[str, Any]], meta: TokenMetadata, out_dir: Path
) -> Path:
    """Head specialization in Rung 1 (gear_parity) vs Rung 2 (gear_rot):
    Top/mid: 4 layers × 8 heads (6×6 group mass) for Rung 1 and Rung 2 diff,
    Bottom: all 8 heads of Layer 3 at full 76×76 resolution for Rung 1 and Rung 2.
    """
    _apply_style()
    # (4, 8, 76, 76) mean over batch
    r1 = enc_by_stage[1]["enc_attn"].mean(dim=0).numpy()
    r2 = enc_by_stage[2]["enc_attn"].mean(dim=0).numpy()

    fig = plt.figure(figsize=(22, 16), constrained_layout=True)
    gs = GridSpec(6, 8, figure=fig, height_ratios=[1, 1, 1, 1, 1.35, 1.35])

    # Rows 0..3: 4 layers x 8 heads group-to-group attention for Rung 1 (gear_parity)
    g1 = np.zeros((4, 8, len(GROUP_ORDER), len(GROUP_ORDER)))
    g2 = np.zeros((4, 8, len(GROUP_ORDER), len(GROUP_ORDER)))
    for layer in range(4):
        for h in range(8):
            g1[layer, h] = group_attention_matrix(reorder_square(r1[layer, h], meta.order), meta)
            g2[layer, h] = group_attention_matrix(reorder_square(r2[layer, h], meta.order), meta)

    vmax_g = max(0.7, float(max(g1.max(), g2.max())))
    im_g = None
    for layer in range(4):
        for h in range(8):
            ax = fig.add_subplot(gs[layer, h])
            # Show average of R1 & R2 with entropy + delta note
            avg = 0.5 * (g1[layer, h] + g2[layer, h])
            delta_mag = float(np.abs(g2[layer, h] - g1[layer, h]).max())
            im_g = ax.imshow(avg, cmap="YlGnBu", vmin=0.0, vmax=vmax_g, interpolation="nearest")
            ax.set_xticks(range(len(GROUP_ORDER)))
            ax.set_yticks(range(len(GROUP_ORDER)))
            ax.set_title(f"L{layer} H{h} (max|Δ|={delta_mag:.2f})", fontsize=8, fontweight="bold")
            if layer == 3:
                ax.set_xticklabels(GROUP_ORDER, rotation=45, ha="right", fontsize=6.5)
            else:
                ax.set_xticklabels([])
            if h == 0:
                ax.set_yticklabels(GROUP_ORDER, fontsize=6.5)
                ax.set_ylabel(f"Layer {layer}", fontweight="bold")
            else:
                ax.set_yticklabels([])

    # Row 4: Full 76x76 Layer 3 heads for Rung 1 (gear_parity)
    # Row 5: Full 76x76 Layer 3 heads for Rung 2 (gear_rot)
    l3_r1 = [reorder_square(r1[3, h], meta.order) for h in range(8)]
    l3_r2 = [reorder_square(r2[3, h], meta.order) for h in range(8)]
    vmax_76 = float(np.percentile(np.stack(l3_r1 + l3_r2), 99.0))
    im_76 = None
    for row_idx, (label, mats) in enumerate([("R1 gear_parity\nLayer 3 (76×76)", l3_r1),
                                             ("R2 gear_rot\nLayer 3 (76×76)", l3_r2)]):
        for h in range(8):
            ax = fig.add_subplot(gs[4 + row_idx, h])
            im_76 = ax.imshow(mats[h], cmap="magma", vmin=0.0, vmax=vmax_76, interpolation="nearest")
            for b in meta.group_boundaries:
                ax.axvline(b - 0.5, color="#90e0ef", alpha=0.55, lw=0.6)
                ax.axhline(b - 0.5, color="#90e0ef", alpha=0.55, lw=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(f"Head {h} (R1)", fontsize=8.5, fontweight="bold")
            else:
                ax.set_title(f"Head {h} (R2)", fontsize=8.5, fontweight="bold")
            if h == 0:
                ax.set_ylabel(label, fontweight="bold", fontsize=8.5)

    fig.colorbar(im_g, ax=[fig.axes[i] for i in range(32)], fraction=0.012, pad=0.01, label="6×6 Group Mass (R1/R2 mean)")
    fig.colorbar(im_76, ax=[fig.axes[i] for i in range(32, 48)], fraction=0.012, pad=0.01, label="Layer 3 Full 76×76 Weight")
    fig.suptitle(
        "Encoder Head Specialization Across All 32 Heads (4L × 8H) — Rung 1 (gear_parity) & Rung 2 (gear_rot)",
        fontsize=13.5, fontweight="bold",
    )
    path = out_dir / "04_encoder_heads_rung1_vs_rung2.png"
    _save_fig(fig, path)
    return path


def plot_05_encoder_rollout_by_stage(
    enc_by_stage: dict[int, dict[str, Any]], meta: TokenMetadata, out_dir: Path
) -> Path:
    """Multi-hop attention rollout across all 4 encoder layers for each solver stage."""
    _apply_style()
    roll_76 = []
    roll_6 = []
    for k in range(5):
        r = compute_attention_rollout(enc_by_stage[k]["enc_attn"], residual_weight=0.5).mean(dim=0).numpy()
        ord_r = reorder_square(r, meta.order)
        roll_76.append(ord_r)
        roll_6.append(group_attention_matrix(ord_r, meta))

    # Zero out diagonal slightly for color scale clarity while keeping real values in matrix
    off_vals = np.stack([m - np.diag(np.diag(m)) for m in roll_76])
    vmax_76 = float(np.percentile(off_vals, 99.5))
    vmax_6 = max(0.5, float(np.stack(roll_6).max()))

    fig, axes = plt.subplots(2, 5, figsize=(23, 8.8), constrained_layout=True)
    for k in range(5):
        ax0 = axes[0, k]
        im0 = ax0.imshow(roll_76[k], cmap="viridis", vmin=0.0, vmax=vmax_76, interpolation="nearest")
        _draw_group_guides(ax0, meta, both_axes=True, line_color="white", line_alpha=0.7, lw=0.8)
        ax0.set_title(SHORT_STAGE_NAMES[k], fontweight="bold")
        if k == 0:
            ax0.set_ylabel("4-Layer Rollout (76×76)\nQuery Token", fontweight="bold")
        else:
            ax0.set_yticklabels([])

        ax1 = axes[1, k]
        im1 = ax1.imshow(roll_6[k], cmap="YlGnBu", vmin=0.0, vmax=vmax_6, interpolation="nearest")
        _annotate_small_matrix(ax1, roll_6[k], fmt=".2f", threshold=0.55 * vmax_6)
        ax1.set_xticks(range(len(GROUP_ORDER)))
        ax1.set_xticklabels(GROUP_ORDER, rotation=35, ha="right")
        ax1.set_yticks(range(len(GROUP_ORDER)))
        ax1.set_xlabel("Source Group")
        if k == 0:
            ax1.set_yticklabels(GROUP_ORDER)
            ax1.set_ylabel("Rollout Group Flow (6×6)\nTarget Group", fontweight="bold")
        else:
            ax1.set_yticklabels([])

    fig.colorbar(im0, ax=axes[0, :], fraction=0.014, pad=0.01, label="Rollout Weight (clipped at 99.5% off-diag)")
    fig.colorbar(im1, ax=axes[1, :], fraction=0.014, pad=0.01, label="Cumulative Group Flow")
    fig.suptitle(
        "Multi-Hop Encoder Attention Rollout (Layers 0→3, residual=0.5) Across Solver Stages",
        fontsize=13, fontweight="bold",
    )
    path = out_dir / "05_encoder_rollout_by_stage.png"
    _save_fig(fig, path)
    return path


def plot_06_value_pooling_by_stage(
    enc_by_stage: dict[int, dict[str, Any]],
    goal_enc: dict[str, Any],
    meta: TokenMetadata,
    out_dir: Path,
) -> Path:
    """Value-head attention pooling softmax(pool(hp)) across all 73 pieces and 5 stages + goal."""
    _apply_style()
    rows_pool = []
    rows_unsolved = []
    row_names = list(SINGLE_LINE_STAGES) + ["Solved Goal"]
    for k in range(5):
        p = reorder_last(enc_by_stage[k]["pool_w"].mean(dim=0).numpy(), meta.piece_order)
        u = 1.0 - reorder_last(enc_by_stage[k]["correct"].mean(dim=0).numpy(), meta.piece_order)
        rows_pool.append(p)
        rows_unsolved.append(u)
    rows_pool.append(reorder_last(goal_enc["pool_w"].mean(dim=0).numpy(), meta.piece_order))
    rows_unsolved.append(np.zeros(73, dtype=np.float32))

    mat_pool = np.stack(rows_pool, axis=0)          # (6, 73)
    mat_unsolved = np.stack(rows_unsolved, axis=0)  # (6, 73)

    # Group shares (6 rows x 5 piece groups)
    group_shares = np.zeros((6, len(PIECE_GROUP_ORDER)), dtype=np.float64)
    for gi, g in enumerate(PIECE_GROUP_ORDER):
        sl = meta.piece_group_slices[g]
        group_shares[:, gi] = mat_pool[:, sl].sum(axis=1)

    fig = plt.figure(figsize=(20, 10.5), constrained_layout=True)
    gs = GridSpec(3, 2, figure=fig, width_ratios=[2.3, 1.0], height_ratios=[1.2, 1.0, 1.1])

    # Top-left: 6 x 73 pooling weight heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(mat_pool, cmap="inferno", aspect="auto", interpolation="nearest")
    _draw_group_guides(ax1, meta, both_axes=False, piece_only=True, line_color="#00f5d4", line_alpha=0.85, lw=1.1)
    ax1.set_yticks(range(len(row_names)))
    ax1.set_yticklabels(row_names, fontweight="bold")
    ax1.set_title("Value-Head Attention Pooling Weights — softmax(net.pool(hp)) over All 73 Piece Tokens", fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.02, pad=0.01, label="Mean Pool Weight")

    # Mid-left: 6 x 73 fraction unsolved per piece (for visual correspondence!)
    ax2 = fig.add_subplot(gs[1, 0])
    im2 = ax2.imshow(mat_unsolved, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
    _draw_group_guides(ax2, meta, both_axes=False, piece_only=True, line_color="#d62828", line_alpha=0.75, lw=1.1)
    ax2.set_yticks(range(len(row_names)))
    ax2.set_yticklabels(row_names, fontweight="bold")
    ax2.set_title("Fraction of Sampled States Where Each Piece Is Unsolved (State Ground Truth by Stage)", fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.02, pad=0.01, label="P(piece unsolved)")

    # Bottom-left: Single concrete state per stage — solved vs unsolved piece pooling contrast
    ax3 = fig.add_subplot(gs[2, 0])
    single_unsolved_mean = []
    single_solved_mean = []
    for k in range(5):
        pw = enc_by_stage[k]["pool_w"].numpy()       # (B, 73)
        corr = enc_by_stage[k]["correct"].numpy()    # (B, 73)
        unsolved_mask = corr < 0.5
        solved_mask = corr >= 0.5
        single_unsolved_mean.append(float(pw[unsolved_mask].mean()) if unsolved_mask.any() else 0.0)
        single_solved_mean.append(float(pw[solved_mask].mean()) if solved_mask.any() else 0.0)
    x_pos = np.arange(5)
    w_bar = 0.35
    ax3.bar(x_pos - w_bar / 2, single_unsolved_mean, width=w_bar, label="Unsolved piece tokens", color="#e63946")
    ax3.bar(x_pos + w_bar / 2, single_solved_mean, width=w_bar, label="Solved piece tokens", color="#457b9d")
    ax3.axhline(1.0 / 73.0, color="gray", linestyle="--", lw=1.0, label="Uniform (1/73 = 0.0137)")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(SINGLE_LINE_STAGES, fontweight="bold")
    ax3.set_ylabel("Mean Pool Weight per Token")
    ax3.set_title("Per-Token Value Pooling Weight: Unsolved vs. Already-Solved Pieces", fontweight="bold")
    ax3.legend(loc="upper left", frameon=True)
    ax3.grid(axis="y", alpha=0.3)

    # Right column (spans all 3 rows): Stacked bar + exact table heatmap of group pooling shares
    ax4 = fig.add_subplot(gs[:2, 1])
    im4 = ax4.imshow(group_shares * 100.0, cmap="YlOrRd", vmin=0.0, vmax=100.0, aspect="auto")
    _annotate_small_matrix(ax4, group_shares * 100.0, fmt=".1f", threshold=52.0)
    ax4.set_xticks(range(len(PIECE_GROUP_ORDER)))
    ax4.set_xticklabels(PIECE_GROUP_ORDER, rotation=30, ha="right", fontweight="bold")
    ax4.set_yticks(range(len(row_names)))
    ax4.set_yticklabels(row_names, fontweight="bold")
    ax4.set_title("Value Pool Share (%) by Piece Group", fontweight="bold")
    fig.colorbar(im4, ax=ax4, fraction=0.04, pad=0.02, label="% of Total Value Readout")

    ax5 = fig.add_subplot(gs[2, 1])
    bottom = np.zeros(len(row_names))
    y_pos = np.arange(len(row_names))
    for gi, g in enumerate(PIECE_GROUP_ORDER):
        vals = group_shares[:, gi] * 100.0
        ax5.barh(y_pos, vals, left=bottom, label=g, color=GROUP_COLORS[g])
        bottom += vals
    ax5.set_yticks(y_pos)
    ax5.set_yticklabels(row_names, fontsize=8)
    ax5.invert_yaxis()
    ax5.set_xlabel("% of Value Pooling Weight")
    ax5.set_xlim(0, 100)
    ax5.set_title("Readout Composition Shift", fontweight="bold")
    ax5.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8, ncol=3, frameon=True)

    fig.suptitle(
        "Value-Head Attention Pooling: Which Pieces the 16/16 Solver Reads Out at Each Stage",
        fontsize=13.5, fontweight="bold",
    )
    path = out_dir / "06_value_pooling_by_stage.png"
    _save_fig(fig, path)
    return path


def plot_07_bias_vs_content_decomposition(
    enc_by_stage: dict[int, dict[str, Any]], meta: TokenMetadata, out_dir: Path
) -> Path:
    """Decompose encoder pre-softmax logits: Static Structural/3D Bias vs Dynamic Home-Match Bias vs Learned QK^T."""
    _apply_style()
    # Use Rung 1 (gear_parity) and Rung 2 (gear_rot) as representative stages
    r1 = enc_by_stage[1]
    static_b = reorder_square(r1["enc_static_bias"].mean(dim=0).numpy(), meta.order)       # (76, 76)
    match_r1 = reorder_square(r1["enc_match_bias"].mean(dim=(0, 1)).numpy(), meta.order)   # (76, 76)
    qk_r1_l0 = reorder_square(r1["enc_qk"][:, 0].mean(dim=(0, 1)).numpy(), meta.order)     # (76, 76)
    qk_r1_l3 = reorder_square(r1["enc_qk"][:, 3].mean(dim=(0, 1)).numpy(), meta.order)     # (76, 76)

    panels = [
        (static_b, "Static Topology & 3D Geometry Bias\n(rel_bias / pg / gp / gg, mean over 8H)"),
        (match_r1, "Dynamic Home-Match Bias (R1)\n(match_bias · H(s), mean over 8H)"),
        (qk_r1_l0, "Learned Content QKᵀ/√d — Layer 0 (R1)\n(mean over 8H)"),
        (qk_r1_l3, "Learned Content QKᵀ/√d — Layer 3 (R1)\n(mean over 8H)"),
    ]

    # Per-head RMS energy across layers 0..3 for Rung 1
    static_rms = r1["enc_static_bias"].pow(2).mean(dim=(-2, -1)).sqrt().numpy()      # (8,)
    match_rms = r1["enc_match_bias"].pow(2).mean(dim=(0, -2, -1)).sqrt().numpy()     # (8,)
    qk_rms = r1["enc_qk"].pow(2).mean(dim=(0, -2, -1)).sqrt().numpy()                # (4, 8)

    fig = plt.figure(figsize=(21, 9.2), constrained_layout=True)
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.35, 1.0])

    for idx, (mat, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        lim = max(0.1, float(np.percentile(np.abs(mat), 99.0)))
        im = ax.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), interpolation="nearest")
        _draw_group_guides(ax, meta, both_axes=True, line_color="black", line_alpha=0.45, lw=0.7)
        ax.set_title(title, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Query Token")
        else:
            ax.set_yticklabels([])
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)

    # Bottom-left (cols 0..1): Per-head RMS logit magnitude comparison
    ax_bar = fig.add_subplot(gs[1, :2])
    heads = np.arange(8)
    w = 0.16
    ax_bar.bar(heads - 2 * w, static_rms, width=w, label="Static Rel/Geo Bias", color="#264653")
    ax_bar.bar(heads - 1 * w, match_rms, width=w, label="Dynamic Home-Match Bias", color="#2a9d8f")
    ax_bar.bar(heads + 0 * w, qk_rms[0], width=w, label="QKᵀ Layer 0", color="#e9c46a")
    ax_bar.bar(heads + 1 * w, qk_rms[1], width=w, label="QKᵀ Layer 1", color="#f4a261")
    ax_bar.bar(heads + 2 * w, qk_rms[3], width=w, label="QKᵀ Layer 3", color="#e63946")
    ax_bar.set_xticks(heads)
    ax_bar.set_xticklabels([f"Head {h}" for h in heads], fontweight="bold")
    ax_bar.set_ylabel("RMS Pre-Softmax Logit Magnitude")
    ax_bar.set_title("Per-Head Logit Energy: Static Structural Bias vs. Dynamic Match Bias vs. Content QKᵀ (Rung 1)", fontweight="bold")
    ax_bar.legend(ncol=3, fontsize=8)
    ax_bar.grid(axis="y", alpha=0.3)

    # Bottom-right (cols 2..3): Layer x Head attention entropy across stages 0..4
    ax_ent = fig.add_subplot(gs[1, 2:])
    ent_stage_layer = np.zeros((5, 4), dtype=np.float64)
    for k in range(5):
        ent = _entropy(enc_by_stage[k]["enc_attn"].numpy())  # (B, 4, 8, 76)
        ent_stage_layer[k] = ent.mean(axis=(0, 2, 3))
    im_e = ax_ent.imshow(ent_stage_layer, cmap="cividis", aspect="auto")
    _annotate_small_matrix(ax_ent, ent_stage_layer, fmt=".2f", threshold=0.5 * (ent_stage_layer.min() + ent_stage_layer.max()))
    ax_ent.set_xticks(range(4))
    ax_ent.set_xticklabels([f"Layer {l}" for l in range(4)], fontweight="bold")
    ax_ent.set_yticks(range(5))
    ax_ent.set_yticklabels(SINGLE_LINE_STAGES, fontweight="bold")
    ax_ent.set_title(f"Mean Encoder Attention Entropy (nats; uniform 76 tokens = {np.log(76):.2f})", fontweight="bold")
    fig.colorbar(im_e, ax=ax_ent, fraction=0.04, pad=0.02, label="Entropy (nats)")

    fig.suptitle(
        "Encoder Attention Decomposition: Puzzle Geometry/Home Bias vs. Learned Content QKᵀ",
        fontsize=13.5, fontweight="bold",
    )
    path = out_dir / "07_bias_vs_content_decomposition.png"
    _save_fig(fig, path)
    return path


# ---------------------------------------------------------------------------
# Suite B: Macro-Input Cross-Attention Decoder (qhead_self_192x4_120min.pt)
# ---------------------------------------------------------------------------

def _macro_group_mass(dec_attn_ordered: np.ndarray, meta: TokenMetadata) -> np.ndarray:
    """Aggregate ordered (..., 76) macro-to-token attention into (..., 6) token-group sums."""
    lead = dec_attn_ordered.shape[:-1]
    out = np.zeros(lead + (len(GROUP_ORDER),), dtype=np.float64)
    for gi, g in enumerate(GROUP_ORDER):
        sl = meta.group_slices[g]
        out[..., gi] = dec_attn_ordered[..., sl].sum(axis=-1)
    return out


def plot_08_decoder_macro_group_attention_by_stage(
    dec_by_stage: dict[int, dict[str, Any]], meta: TokenMetadata, out_dir: Path, tag: str = ""
) -> Path:
    """5 rungs × 2 decoder layers × 4 heads summary of macro-to-piece-group cross-attention."""
    _apply_style()
    # Shape: (2 layers, 5 rungs, 6 groups)
    layer_stage_group = np.zeros((2, 5, len(GROUP_ORDER)), dtype=np.float64)
    # Shape: (2 layers, 4 heads, 5 rungs, 6 groups)
    head_stage_group = np.zeros((2, 4, 5, len(GROUP_ORDER)), dtype=np.float64)

    for k in range(5):
        # dec_attn: (B, 2, 4, A_k, 76) -> mean over batch and all A_k macros -> (2, 4, 76)
        mean_lh = reorder_last(dec_by_stage[k]["dec_attn"].mean(dim=(0, 3)).numpy(), meta.order)
        gm = _macro_group_mass(mean_lh, meta)  # (2, 4, 6)
        head_stage_group[:, :, k, :] = gm
        layer_stage_group[:, k, :] = gm.mean(axis=1)

    fig = plt.figure(figsize=(21, 10.5), constrained_layout=True)
    gs = GridSpec(2, 5, figure=fig, width_ratios=[1.35, 1, 1, 1, 1])

    for layer in range(2):
        # Col 0: Head-averaged (5 rungs x 6 token groups)
        ax0 = fig.add_subplot(gs[layer, 0])
        mat = layer_stage_group[layer] * 100.0
        im0 = ax0.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=max(60.0, float(mat.max())), aspect="auto")
        _annotate_small_matrix(ax0, mat, fmt=".1f", threshold=35.0)
        ax0.set_xticks(range(len(GROUP_ORDER)))
        ax0.set_xticklabels(GROUP_ORDER, rotation=35, ha="right", fontweight="bold")
        ax0.set_yticks(range(5))
        ax0.set_yticklabels(SINGLE_LINE_STAGES, fontweight="bold")
        ax0.set_title(f"Decoder Layer {layer} — All-Head Mean (%)", fontweight="bold")
        if layer == 1:
            ax0.set_xlabel("Attended Key Group (76 Encoder Tokens)")

        # Cols 1..4: Each of the 4 heads individually
        for h in range(4):
            ax = fig.add_subplot(gs[layer, h + 1])
            hmat = head_stage_group[layer, h] * 100.0
            im = ax.imshow(hmat, cmap="YlGnBu", vmin=0.0, vmax=max(70.0, float(head_stage_group.max() * 100.0)), aspect="auto")
            _annotate_small_matrix(ax, hmat, fmt=".1f", threshold=42.0)
            ax.set_xticks(range(len(GROUP_ORDER)))
            ax.set_xticklabels(GROUP_ORDER, rotation=35, ha="right")
            ax.set_yticks(range(5))
            ax.set_yticklabels([])
            ax.set_title(f"Dec L{layer} Head {h} (%)", fontweight="bold")
            if layer == 1:
                ax.set_xlabel("Key Group")

    fig.colorbar(im, ax=fig.axes, fraction=0.013, pad=0.01, label="% of Macro Cross-Attention Mass (row sum = 100%)")
    suffix = f" ({tag})" if tag else ""
    fig.suptitle(
        f"Macro-Input Action Decoder Cross-Attention by Rung Stage & Token Group{suffix}",
        fontsize=13.5, fontweight="bold",
    )
    fname = f"08_decoder_macro_group_attention_by_stage{'_' + tag if tag else ''}.png"
    path = out_dir / fname
    _save_fig(fig, path)
    return path


def _select_top_bottom_macros(
    dec_out: dict[str, Any], state_idx: int = 0, top_k: int = 12, bot_k: int = 8
) -> tuple[np.ndarray, int]:
    """Return macro indices ordered [best top_k ... , worst bot_k ...] and split position."""
    q = dec_out["q_values"][state_idx].numpy()
    order = np.argsort(q)
    n_act = len(order)
    if bot_k <= 0:
        take = min(top_k, n_act)
        return order[:take], take
    if n_act <= top_k + bot_k:
        return order, n_act
    chosen = np.concatenate([order[:top_k], order[-bot_k:]])
    return chosen, top_k


def _plot_macro_detail_panel(
    ax_attn: plt.Axes,
    ax_eff: plt.Axes,
    ctx: MalteseContext,
    dec_out: dict[str, Any],
    k: int,
    meta: TokenMetadata,
    state_idx: int = 0,
    top_k: int = 12,
    bot_k: int = 8,
) -> tuple[Any, Any]:
    """Plot a paired (Cross-Attention | Physical Macro Effect) heatmap for one state in rung k."""
    chosen, split = _select_top_bottom_macros(dec_out, state_idx=state_idx, top_k=top_k, bot_k=bot_k)
    # Mean cross-attention over 2 layers & 4 heads for state_idx -> (A_k, 76)
    attn_all = dec_out["dec_attn"][state_idx].mean(dim=(0, 1)).numpy()
    attn_sub = reorder_last(attn_all[chosen], meta.order)

    # Effect relations for state_idx: (A_k, 73, 5) -> [moved, lands, leaves, stays, dh]
    eff_all = dec_out["effect_relations"][state_idx].numpy()
    eff_sub = np.take(eff_all[chosen], meta.piece_order, axis=1)  # (M, 73, 5)
    # Build discrete categorical map for the companion track:
    # 0 = untouched, 1 = moved (wrong->wrong), 2 = stays home, 3 = lands home (solves!), -1 = leaves home (breaks!)
    eff_code = np.zeros((len(chosen), 73), dtype=np.float32)
    moved = eff_sub[..., 0] > 0.5
    lands = eff_sub[..., 1] > 0.5
    leaves = eff_sub[..., 2] > 0.5
    stays = eff_sub[..., 3] > 0.5
    eff_code[moved] = 0.45
    eff_code[stays] = 0.2
    eff_code[lands] = 1.0
    eff_code[leaves] = -1.0

    # Format row labels: rank + word + cost + predicted Q
    q_vals = dec_out["q_values"][state_idx].numpy()
    costs = dec_out["costs"].numpy()
    gids = dec_out["global_action_ids"]
    n_act = len(q_vals)
    row_labels = []
    for idx_in_sub, a in enumerate(chosen):
        w_str = format_action_word(ctx, int(gids[a]))
        if len(w_str) > 22:
            w_str = w_str[:19] + "..."
        rank_tag = f"#{idx_in_sub + 1}" if idx_in_sub < split else f"#{n_act - (len(chosen) - 1 - idx_in_sub)}"
        row_labels.append(f"{rank_tag} {w_str} (c={int(costs[a])}, Q={q_vals[a]:.1f})")

    vmax = float(np.percentile(attn_sub, 99.0))
    im_a = ax_attn.imshow(attn_sub, cmap="magma", vmin=0.0, vmax=vmax, aspect="auto", interpolation="nearest")
    _draw_group_guides(ax_attn, meta, both_axes=False, piece_only=False, line_color="#90e0ef", line_alpha=0.8, lw=0.9)
    ax_attn.set_yticks(range(len(row_labels)))
    ax_attn.set_yticklabels(row_labels, fontsize=7, family="monospace")
    if split < len(chosen):
        ax_attn.axhline(split - 0.5, color="#00f5d4", linestyle="--", lw=1.5)
        ax_eff.axhline(split - 0.5, color="black", linestyle="--", lw=1.5)

    im_e = ax_eff.imshow(
        eff_code,
        cmap="RdYlGn",
        vmin=-1.0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )
    _draw_group_guides(ax_eff, meta, both_axes=False, piece_only=True, line_color="black", line_alpha=0.5, lw=0.8)
    ax_eff.set_yticks(range(len(row_labels)))
    ax_eff.set_yticklabels([])

    return im_a, im_e


def plot_09_decoder_rung1_vs_rung2_macros(
    ctx: MalteseContext,
    dec_by_stage: dict[int, dict[str, Any]],
    meta: TokenMetadata,
    out_dir: Path,
    tag: str = "",
) -> Path:
    """Deep-dive: Rung 1 (gear_parity, 696 macros) vs Rung 2 (gear_rot, 669 macros) top-12 best & bottom-8 worst macros."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(23, 13.5), constrained_layout=True, gridspec_kw={"width_ratios": [1.05, 1.0]})

    for row, k in enumerate([1, 2]):
        im_a, im_e = _plot_macro_detail_panel(
            axes[row, 0], axes[row, 1], ctx, dec_by_stage[k], k, meta, state_idx=0, top_k=12, bot_k=8
        )
        axes[row, 0].set_title(
            f"{STAGE_DESCRIPTIONS[k]} — Decoder Cross-Attention (Top-12 Best vs. Bottom-8 Worst Macros)",
            fontweight="bold",
        )
        axes[row, 1].set_title(
            f"{STAGE_DESCRIPTIONS[k]} — Exact Physical Macro Effect on Pieces (Green=Lands Home, Red=Leaves Home, Yellow=Moved)",
            fontweight="bold",
        )
        axes[row, 0].set_xlabel("Attended Key Token (73 Pieces + 3 Generators)")
        axes[row, 1].set_xlabel("Piece Token (73 Pieces)")
        fig.colorbar(im_a, ax=axes[row, 0], fraction=0.02, pad=0.01, label="Cross-Attn Weight")
        cb_e = fig.colorbar(im_e, ax=axes[row, 1], fraction=0.02, pad=0.01, ticks=[-1.0, 0.0, 0.45, 1.0])
        cb_e.ax.set_yticklabels(["Leaves\nhome", "Unmoved", "Moved", "Lands\nhome"], fontsize=7)

    suffix = f" ({tag})" if tag else ""
    fig.suptitle(
        f"Rung 1 (gear_parity) vs. Rung 2 (gear_rot) Input Macros: Cross-Attention vs. Physical Piece Effects{suffix}",
        fontsize=13.5, fontweight="bold",
    )
    fname = f"09_decoder_rung1_vs_rung2_macros_76{'_' + tag if tag else ''}.png"
    path = out_dir / fname
    _save_fig(fig, path)
    return path


def plot_10_decoder_rungs_0_3_4_macros(
    ctx: MalteseContext,
    dec_by_stage: dict[int, dict[str, Any]],
    meta: TokenMetadata,
    out_dir: Path,
    tag: str = "",
) -> Path:
    """Detailed macro-to-piece cross-attention for Rung 0 (corners, all 6 moves), Rung 3 (gear_col), and Rung 4 (ring)."""
    _apply_style()
    fig, axes = plt.subplots(
        3, 2, figsize=(23, 15.5), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.05, 1.0], "height_ratios": [0.55, 1.0, 1.0]},
    )
    specs = [(0, 6, 0), (3, 10, 6), (4, 10, 6)]
    for row, (k, tk, bk) in enumerate(specs):
        im_a, im_e = _plot_macro_detail_panel(
            axes[row, 0], axes[row, 1], ctx, dec_by_stage[k], k, meta, state_idx=0, top_k=tk, bot_k=bk
        )
        axes[row, 0].set_title(f"{STAGE_DESCRIPTIONS[k]} — Decoder Cross-Attention", fontweight="bold")
        axes[row, 1].set_title(f"{STAGE_DESCRIPTIONS[k]} — Physical Macro Effect on Pieces", fontweight="bold")
        if row == 2:
            axes[row, 0].set_xlabel("Attended Key Token (73 Pieces + 3 Generators)")
            axes[row, 1].set_xlabel("Piece Token (73 Pieces)")
        fig.colorbar(im_a, ax=axes[row, 0], fraction=0.02, pad=0.01, label="Cross-Attn")
        cb_e = fig.colorbar(im_e, ax=axes[row, 1], fraction=0.02, pad=0.01, ticks=[-1.0, 0.0, 0.45, 1.0])
        cb_e.ax.set_yticklabels(["Leaves", "Unmoved", "Moved", "Lands"], fontsize=7)

    suffix = f" ({tag})" if tag else ""
    fig.suptitle(
        f"Rung 0 (corners), Rung 3 (gear_col), and Rung 4 (ring) Input Macros: Cross-Attention vs. Piece Effects{suffix}",
        fontsize=13.5, fontweight="bold",
    )
    fname = f"10_decoder_rungs_0_3_4_macros_76{'_' + tag if tag else ''}.png"
    path = out_dir / fname
    _save_fig(fig, path)
    return path


def plot_11_decoder_heads_and_bias_rung1_rung2(
    dec_by_stage: dict[int, dict[str, Any]], meta: TokenMetadata, out_dir: Path, tag: str = ""
) -> Path:
    """Decoder head specialization + bias vs QK^T decomposition + moved-vs-unmoved attention focus in R1 & R2."""
    _apply_style()
    fig = plt.figure(figsize=(21, 10.2), constrained_layout=True)
    gs = GridSpec(2, 4, figure=fig)

    # Top row: Mean cross-attention profile across the 76 tokens for each of the 8 decoder heads (2L x 4H),
    # comparing Rung 1 (col 0..1) and Rung 2 (col 2..3)
    for idx, k in enumerate([1, 2]):
        ax = fig.add_subplot(gs[0, idx * 2 : (idx + 1) * 2])
        # (B, 2, 4, A_k, 76) -> mean over B and A_k -> (8, 76)
        prof = reorder_last(dec_by_stage[k]["dec_attn"].mean(dim=(0, 3)).reshape(8, 76).numpy(), meta.order)
        im = ax.imshow(prof, cmap="magma", aspect="auto", interpolation="nearest")
        _draw_group_guides(ax, meta, both_axes=False, piece_only=False, line_color="#90e0ef", line_alpha=0.8, lw=0.9)
        ax.set_yticks(range(8))
        ax.set_yticklabels([f"Dec L{l} H{h}" for l in range(2) for h in range(4)], fontweight="bold")
        ax.set_title(f"{STAGE_DESCRIPTIONS[k]} — Per-Head Macro Attention Profile Across 76 Tokens", fontweight="bold")
        ax.set_xlabel("Encoder Key Token (73 Pieces + 3 Generators)")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="Mean Attn Weight")

    # Bottom-left (cols 0..1): Per-head logit RMS energy: Effect/Gen Bias vs Content QK^T across R1 & R2
    ax_rms = fig.add_subplot(gs[1, :2])
    r1 = dec_by_stage[1]
    r2 = dec_by_stage[2]
    bias_rms_r1 = r1["dec_bias"].pow(2).mean(dim=(0, 2, 3)).sqrt().numpy()      # (4,)
    qk_l0_r1 = r1["dec_qk"][:, 0].pow(2).mean(dim=(0, 2, 3)).sqrt().numpy()     # (4,)
    qk_l1_r1 = r1["dec_qk"][:, 1].pow(2).mean(dim=(0, 2, 3)).sqrt().numpy()     # (4,)
    bias_rms_r2 = r2["dec_bias"].pow(2).mean(dim=(0, 2, 3)).sqrt().numpy()      # (4,)
    qk_l0_r2 = r2["dec_qk"][:, 0].pow(2).mean(dim=(0, 2, 3)).sqrt().numpy()     # (4,)
    qk_l1_r2 = r2["dec_qk"][:, 1].pow(2).mean(dim=(0, 2, 3)).sqrt().numpy()     # (4,)

    x = np.arange(4)
    w = 0.13
    ax_rms.bar(x - 2.5 * w, bias_rms_r1, width=w, label="R1 Effect+Gen Bias", color="#264653")
    ax_rms.bar(x - 1.5 * w, qk_l0_r1, width=w, label="R1 QKᵀ Dec L0", color="#2a9d8f")
    ax_rms.bar(x - 0.5 * w, qk_l1_r1, width=w, label="R1 QKᵀ Dec L1", color="#8ab17d")
    ax_rms.bar(x + 0.5 * w, bias_rms_r2, width=w, label="R2 Effect+Gen Bias", color="#e76f51")
    ax_rms.bar(x + 1.5 * w, qk_l0_r2, width=w, label="R2 QKᵀ Dec L0", color="#f4a261")
    ax_rms.bar(x + 2.5 * w, qk_l1_r2, width=w, label="R2 QKᵀ Dec L1", color="#e9c46a")
    ax_rms.set_xticks(x)
    ax_rms.set_xticklabels([f"Dec Head {h}" for h in range(4)], fontweight="bold")
    ax_rms.set_ylabel("RMS Pre-Softmax Logit Magnitude")
    ax_rms.set_title("Decoder Logit Decomposition: Local Effect/Word Bias vs. Content QKᵀ (R1 & R2)", fontweight="bold")
    ax_rms.legend(ncol=2, fontsize=8)
    ax_rms.grid(axis="y", alpha=0.3)

    # Bottom-right (cols 2..3): Share of decoder attention placed on pieces MOVED by the macro vs UNMOVED vs GENERATORS
    ax_focus = fig.add_subplot(gs[1, 2:])
    moved_share = np.zeros(5)
    lands_share = np.zeros(5)
    unmoved_share = np.zeros(5)
    gen_share = np.zeros(5)
    for k in range(5):
        # dec_attn: (B, 2, 4, A_k, 76) -> mean over layers & heads -> (B, A_k, 76)
        da = dec_by_stage[k]["dec_attn"].mean(dim=(1, 2)).numpy()
        eff = dec_by_stage[k]["effect_relations"].numpy()  # (B, A_k, 73, 5)
        is_moved = eff[..., 0] > 0.5
        is_lands = eff[..., 1] > 0.5
        da_p = da[..., :73]
        da_g = da[..., 73:]
        lands_share[k] = float((da_p * is_lands).sum(axis=-1).mean()) * 100.0
        moved_share[k] = float((da_p * (is_moved & ~is_lands)).sum(axis=-1).mean()) * 100.0
        unmoved_share[k] = float((da_p * (~is_moved)).sum(axis=-1).mean()) * 100.0
        gen_share[k] = float(da_g.sum(axis=-1).mean()) * 100.0

    xs = np.arange(5)
    ax_focus.bar(xs, lands_share, label="Moved & Lands Home", color="#2a9d8f")
    ax_focus.bar(xs, moved_share, bottom=lands_share, label="Moved (other)", color="#e9c46a")
    ax_focus.bar(xs, unmoved_share, bottom=lands_share + moved_share, label="Unmoved Pieces (context)", color="#457b9d")
    ax_focus.bar(xs, gen_share, bottom=lands_share + moved_share + unmoved_share, label="Generator Tokens (U/L/F)", color="#8338ec")
    for i in range(5):
        ax_focus.text(i, lands_share[i] + moved_share[i] / 2, f"{lands_share[i] + moved_share[i]:.0f}%", ha="center", va="center", fontsize=8, fontweight="bold")
        ax_focus.text(i, lands_share[i] + moved_share[i] + unmoved_share[i] / 2, f"{unmoved_share[i]:.0f}%", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        if gen_share[i] >= 10.0:
            ax_focus.text(i, lands_share[i] + moved_share[i] + unmoved_share[i] + gen_share[i] / 2, f"{gen_share[i]:.0f}%", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax_focus.set_xticks(xs)
    ax_focus.set_xticklabels(SINGLE_LINE_STAGES, fontweight="bold")
    ax_focus.set_ylabel("% of Macro Cross-Attention")
    ax_focus.set_ylim(0, 100)
    ax_focus.set_title("Does Each Macro Attend to Pieces It Moves or Unmoved Context Pieces?", fontweight="bold")
    ax_focus.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8, ncol=2, frameon=True)

    suffix = f" ({tag})" if tag else ""
    fig.suptitle(
        f"Action-Decoder Head Profiles, Bias vs. QKᵀ Energy, and Moved-Piece Focus{suffix}",
        fontsize=13.5, fontweight="bold",
    )
    fname = f"11_decoder_heads_and_bias_rung1_rung2{'_' + tag if tag else ''}.png"
    path = out_dir / fname
    _save_fig(fig, path)
    return path


def plot_12_effect_head_piece_attribution(
    ctx: MalteseContext,
    dec_by_stage: dict[int, dict[str, Any]],
    meta: TokenMetadata,
    out_dir: Path,
    tag: str = "",
) -> Path:
    """Linear effect-head per-piece attribution ||(U h_p) * mu(a, p)||_2 for Rung 1 & Rung 2 + 5-rung summary."""
    _apply_style()
    fig = plt.figure(figsize=(22, 10.5), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.35, 1.0])

    # Top-left & Top-right: Top-12 best macros in R1 and R2 showing normalized per-piece effect norm
    for idx, k in enumerate([1, 2]):
        ax = fig.add_subplot(gs[0, idx])
        chosen, _ = _select_top_bottom_macros(dec_by_stage[k], state_idx=0, top_k=12, bot_k=0)
        epn = dec_by_stage[k]["effect_piece_norm"][0].numpy()[chosen]  # (12, 73)
        epn_ord = reorder_last(epn, meta.piece_order)
        epn_norm = epn_ord / np.clip(epn_ord.sum(axis=-1, keepdims=True), 1e-12, None)
        im = ax.imshow(epn_norm, cmap="viridis", aspect="auto", interpolation="nearest")
        _draw_group_guides(ax, meta, both_axes=False, piece_only=True, line_color="white", line_alpha=0.8, lw=0.9)
        gids = dec_by_stage[k]["global_action_ids"]
        costs = dec_by_stage[k]["costs"].numpy()
        labels = []
        for rank, a in enumerate(chosen):
            w_str = format_action_word(ctx, int(gids[a]))
            if len(w_str) > 20:
                w_str = w_str[:17] + "..."
            labels.append(f"#{rank + 1} {w_str} (c={int(costs[a])})")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7.5, family="monospace")
        ax.set_title(f"{STAGE_DESCRIPTIONS[k]} — Effect-Head Piece Attribution ||(U h_p)·μ(a,p)|| (Top-12 Macros)", fontweight="bold")
        ax.set_xlabel("Piece Token (73 Pieces)")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="Normalized L2 Share")

    # Bottom-left: Mean effect-head share by piece group across all 5 rungs
    ax_bl = fig.add_subplot(gs[1, 0])
    eff_group = np.zeros((5, len(PIECE_GROUP_ORDER)), dtype=np.float64)
    for k in range(5):
        epn = reorder_last(dec_by_stage[k]["effect_piece_norm"].numpy(), meta.piece_order)  # (B, A_k, 73)
        epn = epn / np.clip(epn.sum(axis=-1, keepdims=True), 1e-12, None)
        mean_p = epn.mean(axis=(0, 1))
        for gi, g in enumerate(PIECE_GROUP_ORDER):
            eff_group[k, gi] = mean_p[meta.piece_group_slices[g]].sum() * 100.0
    im_bl = ax_bl.imshow(eff_group, cmap="YlGn", vmin=0.0, vmax=100.0, aspect="auto")
    _annotate_small_matrix(ax_bl, eff_group, fmt=".1f", threshold=52.0)
    ax_bl.set_xticks(range(len(PIECE_GROUP_ORDER)))
    ax_bl.set_xticklabels(PIECE_GROUP_ORDER, fontweight="bold")
    ax_bl.set_yticks(range(5))
    ax_bl.set_yticklabels(SINGLE_LINE_STAGES, fontweight="bold")
    ax_bl.set_title("Linear Effect Projection e(s,a): Attribution Share (%) by Piece Group", fontweight="bold")
    fig.colorbar(im_bl, ax=ax_bl, fraction=0.03, pad=0.01, label="% of Effect Norm")

    # Bottom-right: Compare moved-piece share of the rung's macros vs effect-head share vs decoder attention share
    ax_br = fig.add_subplot(gs[1, 1])
    moved_group = np.zeros((5, len(PIECE_GROUP_ORDER)), dtype=np.float64)
    for k in range(5):
        m = reorder_last(ctx.env.pieces.moved[k].float().numpy(), meta.piece_order)  # (A_k, 73)
        m = m / np.clip(m.sum(axis=-1, keepdims=True), 1e-12, None)
        mean_m = m.mean(axis=0)
        for gi, g in enumerate(PIECE_GROUP_ORDER):
            moved_group[k, gi] = mean_m[meta.piece_group_slices[g]].sum() * 100.0
    im_br = ax_br.imshow(moved_group, cmap="Oranges", vmin=0.0, vmax=100.0, aspect="auto")
    _annotate_small_matrix(ax_br, moved_group, fmt=".1f", threshold=52.0)
    ax_br.set_xticks(range(len(PIECE_GROUP_ORDER)))
    ax_br.set_xticklabels(PIECE_GROUP_ORDER, fontweight="bold")
    ax_br.set_yticks(range(5))
    ax_br.set_yticklabels(SINGLE_LINE_STAGES, fontweight="bold")
    ax_br.set_title("Baseline: Fraction (%) of Physically Moved Pieces per Group by Rung Macros", fontweight="bold")
    fig.colorbar(im_br, ax=ax_br, fraction=0.03, pad=0.01, label="% of Moved Piece Slots")

    suffix = f" ({tag})" if tag else ""
    fig.suptitle(
        f"Linear Effect Head e(s,a) = Σ (U h_p)·μ(a,p) Attribution vs. Physical Macro Support{suffix}",
        fontsize=13.5, fontweight="bold",
    )
    fname = f"12_effect_head_piece_attribution{'_' + tag if tag else ''}.png"
    path = out_dir / fname
    _save_fig(fig, path)
    return path


# ---------------------------------------------------------------------------
# Quantitative Markdown Summary Report
# ---------------------------------------------------------------------------

def write_summary_report(
    enc_by_stage: dict[int, dict[str, Any]],
    goal_enc: dict[str, Any],
    dec_by_stage: dict[int, dict[str, Any]],
    meta: TokenMetadata,
    verification: dict[str, Any],
    generated_files: list[Path],
    out_dir: Path,
) -> Path:
    """Write ``visualization/output/summary.md`` with exact quantitative attention tables."""
    lines: list[str] = [
        "# Maltese Gear Cube Transformer — Attention Visualization Summary",
        "",
        "## Checkpoints & Verification",
        "",
        f"- **16/16 V-only Encoder:** `{verification['vonly_ckpt']}` ({verification['vonly_params']:,} params, step {verification['vonly_steps']})",
        f"- **Macro-Input Decoder:** `{verification['qhead_ckpt']}` ({verification['qhead_params']:,} params, step {verification['qhead_steps']})",
        f"- **Frozen Encoder Weight Identity:** {verification['shared_encoder']['checked_tensors']} encoder tensors checked, max abs diff = `{verification['shared_encoder']['max_abs_diff']:.1e}`",
        f"- **Execution Environment:** CPU-only (`CUDA_VISIBLE_DEVICES='-1'`, `torch.cuda.is_available() == False`, **0 bytes VRAM**)",
        f"- **Numerical Fidelity:** `trace_encode` & `trace_advantage` verified against `TokenNet.encode` / `TokenNet.advantage` across all 5 solver stages.",
        "",
        "---",
        "",
        "## 1. Value-Head Attention Pooling Share (%) by Piece Group & Solver Stage",
        "",
        "Shows what percentage of the value readout `softmax(net.pool(hp))` comes from each piece type as the solver progresses from Rung 0 (`corners`) to Rung 4 (`ring`):",
        "",
        "| Solver Stage | Corners (7) | Centres (6) | Edges (12) | GearCol (24) | GearRot (24) | Unsolved Token Mean | Solved Token Mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for k in range(5):
        pw = reorder_last(enc_by_stage[k]["pool_w"].mean(dim=0).numpy(), meta.piece_order)
        raw_pw = enc_by_stage[k]["pool_w"].numpy()
        corr = enc_by_stage[k]["correct"].numpy()
        u_mean = float(raw_pw[corr < 0.5].mean()) if (corr < 0.5).any() else 0.0
        s_mean = float(raw_pw[corr >= 0.5].mean()) if (corr >= 0.5).any() else 0.0
        shares = [pw[meta.piece_group_slices[g]].sum() * 100.0 for g in PIECE_GROUP_ORDER]
        lines.append(
            f"| {SINGLE_LINE_STAGES[k]} | {shares[0]:.1f}% | {shares[1]:.1f}% | {shares[2]:.1f}% | "
            f"{shares[3]:.1f}% | {shares[4]:.1f}% | {u_mean:.4f} | {s_mean:.4f} |"
        )
    pw_g = reorder_last(goal_enc["pool_w"].mean(dim=0).numpy(), meta.piece_order)
    shares_g = [pw_g[meta.piece_group_slices[g]].sum() * 100.0 for g in PIECE_GROUP_ORDER]
    lines.append(
        f"| Solved Goal | {shares_g[0]:.1f}% | {shares_g[1]:.1f}% | {shares_g[2]:.1f}% | "
        f"{shares_g[3]:.1f}% | {shares_g[4]:.1f}% | — | {float(pw_g.mean()):.4f} |"
    )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Encoder Self-Attention Mass Received (%) by Key Group (Mean Over All Queries, 4L × 8H)",
        "",
        "| Solver Stage | Corners | Centres | Edges | GearCol | GearRot | Gen (U/L/F) | Mean Entropy (nats) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k in range(5):
        attn = reorder_square(enc_by_stage[k]["enc_attn"].mean(dim=(0, 1, 2)).numpy(), meta.order)
        col_share = [attn[:, meta.group_slices[g]].sum(axis=1).mean() * 100.0 for g in GROUP_ORDER]
        ent = float(_entropy(enc_by_stage[k]["enc_attn"].numpy()).mean())
        lines.append(
            f"| {SINGLE_LINE_STAGES[k]} | {col_share[0]:.1f}% | {col_share[1]:.1f}% | {col_share[2]:.1f}% | "
            f"{col_share[3]:.1f}% | {col_share[4]:.1f}% | {col_share[5]:.1f}% | {ent:.2f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Macro-Input Action Decoder Cross-Attention Share (%) by Rung Stage (2L × 4H Mean)",
        "",
        "| Solver Stage (Macros) | Corners | Centres | Edges | GearCol | GearRot | Gen (U/L/F) | Moved Pieces % | Unmoved Context % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k in range(5):
        da_mean = reorder_last(dec_by_stage[k]["dec_attn"].mean(dim=(0, 1, 2, 3)).numpy(), meta.order)
        g_share = _macro_group_mass(da_mean, meta) * 100.0
        da_raw = dec_by_stage[k]["dec_attn"].mean(dim=(1, 2)).numpy()
        is_moved = dec_by_stage[k]["effect_relations"].numpy()[..., 0] > 0.5
        moved_pct = float((da_raw[..., :73] * is_moved).sum(axis=-1).mean()) * 100.0
        unmoved_pct = float((da_raw[..., :73] * (~is_moved)).sum(axis=-1).mean()) * 100.0
        lines.append(
            f"| {STAGE_DESCRIPTIONS[k]} | {g_share[0]:.1f}% | {g_share[1]:.1f}% | {g_share[2]:.1f}% | "
            f"{g_share[3]:.1f}% | {g_share[4]:.1f}% | {g_share[5]:.1f}% | {moved_pct:.1f}% | {unmoved_pct:.1f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Generated Visualizations",
        "",
    ])
    for p in generated_files:
        lines.append(f"- [{p.name}](./{p.name})")

    report_path = out_dir / "summary.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
