"""CLI entrypoint: extract Maltese Gear Cube transformer attention on CPU (0 VRAM)
and generate all static heatmaps, quantitative summary report, and interactive Plotly HTML viewer.

Usage:
    python visualization/run_all.py
    python visualization/run_all.py --n-states 32 --dec-states 8 --compare-qhead
"""
from __future__ import annotations

import os

# Enforce 0-VRAM CPU-only execution before any module imports torch ("-1" works on both Windows & Linux).
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

assert not torch.cuda.is_available(), "CUDA must be hidden to avoid touching VRAM!"

from visualization.extract import (  # noqa: E402
    QHEAD_LADDER_CHECKPOINT,
    QHEAD_SELF_CHECKPOINT,
    VONLY_CHECKPOINT,
    load_maltese_cpu,
    load_token_net_cpu,
    sample_stage_states,
    trace_advantage,
    trace_encode,
    verify_shared_encoder_weights,
)
from visualization.heatmaps import (  # noqa: E402
    plot_01_encoder_stage_overview,
    plot_02_encoder_layers_by_stage_6x6,
    plot_03_encoder_stage_diffs,
    plot_04_encoder_heads_rung1_vs_rung2,
    plot_05_encoder_rollout_by_stage,
    plot_06_value_pooling_by_stage,
    plot_07_bias_vs_content_decomposition,
    plot_08_decoder_macro_group_attention_by_stage,
    plot_09_decoder_rung1_vs_rung2_macros,
    plot_10_decoder_rungs_0_3_4_macros,
    plot_11_decoder_heads_and_bias_rung1_rung2,
    plot_12_effect_head_piece_attribution,
    write_summary_report,
)
from visualization.interactive import build_interactive_html  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-states", type=int, default=32, help="States sampled per solver stage for encoder analysis")
    ap.add_argument("--dec-states", type=int, default=8, help="States per stage for macro action-decoder cross-attention")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for stage state sampling")
    ap.add_argument("--threads", type=int, default=4, help="Max PyTorch CPU threads (kept modest during GPU training)")
    ap.add_argument("--qhead-ckpt", type=Path, default=QHEAD_SELF_CHECKPOINT, help="Primary macro-decoder checkpoint")
    ap.add_argument("--compare-qhead", action="store_true", help="Also generate decoder plots for qhead_ladder_once")
    ap.add_argument("--out", type=Path, default=ROOT / "visualization" / "output", help="Output directory")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading Maltese Gear Cube on CPU (CUDA available={torch.cuda.is_available()}, threads={args.threads})...")
    ctx = load_maltese_cpu(verify_reference=True, max_threads=args.threads)
    print(
        f"      Verified bit-exact PieceSpec & TokenSpec hashes ({ctx.pieces.n_tokens} piece tokens + "
        f"{ctx.pieces.gen.shape[0]} generators = {len(ctx.meta.labels)} tokens) in {time.time() - t0:.2f}s"
    )

    print("[2/6] Loading checkpoints strictly on CPU & verifying shared frozen encoder...")
    vonly_net, vonly_saved = load_token_net_cpu(VONLY_CHECKPOINT)
    qhead_net, qhead_saved = load_token_net_cpu(args.qhead_ckpt)
    shared_check = verify_shared_encoder_weights(vonly_net, qhead_net)
    print(
        f"      V-only 16/16: {sum(p.numel() for p in vonly_net.parameters()):,} params (step {vonly_saved.get('steps')})\n"
        f"      Macro decoder: {sum(p.numel() for p in qhead_net.parameters()):,} params (step {qhead_saved.get('steps')})\n"
        f"      Shared frozen encoder verified: {shared_check['checked_tensors']} tensors, "
        f"max diff = {shared_check['max_abs_diff']:.1e}"
    )

    print(f"[3/6] Sampling {args.n_states} realistic states per solver stage (rungs 0..4)...")
    stage_states = sample_stage_states(ctx, n_per_stage=args.n_states, seed=args.seed)
    goal_state = ctx.tp.tq.goal_batch(1)

    print("[4/6] Tracing exact encoder self-attention & value-head pooling (verifying against TokenNet.encode)...")
    t_enc = time.time()
    enc_by_stage = {k: trace_encode(vonly_net, ctx.tp, stage_states[k], verify=True) for k in range(5)}
    goal_enc = trace_encode(vonly_net, ctx.tp, goal_state, verify=True)
    print(f"      Encoder tracing + fidelity checks passed across all 5 stages + goal in {time.time() - t_enc:.2f}s")

    print(f"[5/6] Tracing macro-input cross-attention decoder ({args.dec_states} states/stage, verifying against TokenNet.advantage)...")
    t_dec = time.time()
    dec_by_stage = {}
    for k in range(5):
        sub_states = stage_states[k][: args.dec_states]
        dec_by_stage[k] = trace_advantage(qhead_net, ctx, sub_states, k, verify=True)
    print(f"      Decoder tracing + fidelity checks passed across all 5 macro sets in {time.time() - t_dec:.2f}s")

    print(f"[6/6] Rendering 12 high-DPI heatmaps, interactive Plotly HTML, and summary report to {out_dir}...")
    generated: list[Path] = [
        plot_01_encoder_stage_overview(enc_by_stage, ctx.meta, out_dir),
        plot_02_encoder_layers_by_stage_6x6(enc_by_stage, ctx.meta, out_dir),
        plot_03_encoder_stage_diffs(enc_by_stage, ctx.meta, out_dir),
        plot_04_encoder_heads_rung1_vs_rung2(enc_by_stage, ctx.meta, out_dir),
        plot_05_encoder_rollout_by_stage(enc_by_stage, ctx.meta, out_dir),
        plot_06_value_pooling_by_stage(enc_by_stage, goal_enc, ctx.meta, out_dir),
        plot_07_bias_vs_content_decomposition(enc_by_stage, ctx.meta, out_dir),
        plot_08_decoder_macro_group_attention_by_stage(dec_by_stage, ctx.meta, out_dir),
        plot_09_decoder_rung1_vs_rung2_macros(ctx, dec_by_stage, ctx.meta, out_dir),
        plot_10_decoder_rungs_0_3_4_macros(ctx, dec_by_stage, ctx.meta, out_dir),
        plot_11_decoder_heads_and_bias_rung1_rung2(dec_by_stage, ctx.meta, out_dir),
        plot_12_effect_head_piece_attribution(ctx, dec_by_stage, ctx.meta, out_dir),
    ]

    if args.compare_qhead and QHEAD_LADDER_CHECKPOINT.exists():
        print("      Also generating comparison decoder plots for qhead_ladder_once_192x4_90min.pt...")
        qlad_net, _ = load_token_net_cpu(QHEAD_LADDER_CHECKPOINT)
        verify_shared_encoder_weights(vonly_net, qlad_net)
        dec_lad = {k: trace_advantage(qlad_net, ctx, stage_states[k][: args.dec_states], k, verify=True) for k in range(5)}
        generated.extend([
            plot_08_decoder_macro_group_attention_by_stage(dec_lad, ctx.meta, out_dir, tag="ladder_once"),
            plot_09_decoder_rung1_vs_rung2_macros(ctx, dec_lad, ctx.meta, out_dir, tag="ladder_once"),
            plot_11_decoder_heads_and_bias_rung1_rung2(dec_lad, ctx.meta, out_dir, tag="ladder_once"),
        ])

    html_path = build_interactive_html(ctx, enc_by_stage, goal_enc, dec_by_stage, ctx.meta, out_dir)
    generated.append(html_path)

    verification = {
        "vonly_ckpt": str(VONLY_CHECKPOINT.relative_to(ROOT)),
        "vonly_params": sum(p.numel() for p in vonly_net.parameters()),
        "vonly_steps": vonly_saved.get("steps"),
        "qhead_ckpt": str(Path(args.qhead_ckpt).resolve().relative_to(ROOT)),
        "qhead_params": sum(p.numel() for p in qhead_net.parameters()),
        "qhead_steps": qhead_saved.get("steps"),
        "shared_encoder": shared_check,
    }
    summary_path = write_summary_report(enc_by_stage, goal_enc, dec_by_stage, ctx.meta, verification, generated, out_dir)
    generated.append(summary_path)

    print(f"\nDone in {time.time() - t0:.2f}s! Wrote {len(generated)} files into {out_dir}:")
    for p in generated:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
