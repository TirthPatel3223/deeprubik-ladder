# Maltese Gear Cube Transformer — Attention Visualizations

Standalone, **CPU-only (0 VRAM)** attention analysis and heatmap suite for the Maltese Gear Cube piece-token transformer (`deeprubik/tokens/net.py`, `deeprubik/tokens/pieces.py`).

No files outside `visualization/` are modified.

## Safety Guarantees (Safe While GPU Training Runs)
- Sets `CUDA_VISIBLE_DEVICES="-1"` before importing PyTorch (hides all GPUs on both Windows and Linux) and asserts `not torch.cuda.is_available()`.
- Caps PyTorch CPU threads (`--threads 4` by default) so concurrent GPU training data-loading isn't starved.
- Loads the Maltese ladder purely from lightweight cached rung JSON word lists (`data/ladders/learned_r7/rung0{0..4}_*.json`) without loading coset `.npz` tables or rung MLP checkpoints, while verifying bit-exact SHA-1 hashes against `tests/data/maltese_token_reference.json`.

## Models Visualized
1. **16/16 V-only Maltese Solver (`data/universal/probe/maltese/pieces_vonly_192x4_382min_w1024.pt`)**:
   - 2.75M params, `d=192`, 4 layers, 8 heads, 73 piece tokens + 3 primitive generator tokens (`U, L, F`), `dec_layers=0`.
   - Visualizes self-attention (`76 × 76`), piece-group flow (`6 × 6`), stage transitions (`R0 corners` → `R4 ring`), head specialization, multi-hop rollout, value-head attention pooling (`softmax(pool(hp))`), and structural/home-match bias vs. learned $QK^T$ decomposition.
2. **Macro-Input Action Decoder (`data/universal/probe/maltese/qhead_self_192x4_120min.pt`)**:
   - 3.31M params, wraps the **exact same frozen 16/16 encoder** + 2-layer, 4-head cross-attention action decoder (`dec_layers=2`) taking each rung's allowed macros (`6`, `696`, `669`, `376`, `72` actions) as query tokens attending over all 76 encoder tokens.
   - Visualizes macro-to-piece cross-attention across all 5 rungs with deep-dives on **Rung 1 (`gear_parity`, 696 macros)** and **Rung 2 (`gear_rot`, 669 macros)**, paired with exact physical piece effects (`moved / lands home / leaves home`), decoder bias vs. content $QK^T$, and linear effect-head attribution.

## Usage

```bash
python visualization/run_all.py
```

Optional flags:
- `--n-states 32` — states sampled per solver stage for encoder statistics
- `--dec-states 8` — states per stage for decoder cross-attention statistics
- `--threads 4` — max CPU threads
- `--compare-qhead` — also generate comparison decoder plots for `qhead_ladder_once_192x4_90min.pt`
- `--out visualization/output` — output directory

## Generated Outputs (`visualization/output/`)
- `01_encoder_stage_overview_76x76.png` — 5-stage full `76 × 76` encoder self-attention overview
- `02_encoder_layers_by_stage_6x6.png` — 4 layers × 5 stages group-to-group attention mass
- `03_encoder_stage_diffs_76x76.png` — Consecutive stage transition diffs (`R1−R0`, `R2−R1`, `R3−R2`, `R4−R3`)
- `04_encoder_heads_rung1_vs_rung2.png` — All 32 encoder heads (4L × 8H) & Layer 3 full maps on Rung 1 vs. Rung 2
- `05_encoder_rollout_by_stage.png` — 4-layer multi-hop attention rollout across stages
- `06_value_pooling_by_stage.png` — Value-head readout pooling over all 73 pieces + solved vs. unsolved contrast
- `07_bias_vs_content_decomposition.png` — Static topology/3D bias vs. dynamic home-match bias vs. learned $QK^T$
- `08_decoder_macro_group_attention_by_stage.png` — 5 rungs × 2 decoder layers × 4 heads macro cross-attention shares
- `09_decoder_rung1_vs_rung2_macros_76.png` — Deep-dive Rung 1 vs. Rung 2 top/bottom macros vs. physical piece effects
- `10_decoder_rungs_0_3_4_macros_76.png` — Top/bottom macros vs. physical piece effects for Rungs 0, 3, and 4
- `11_decoder_heads_and_bias_rung1_rung2.png` — Decoder per-head profiles, effect-bias vs. $QK^T$ energy, moved vs. unmoved focus
- `12_effect_head_piece_attribution.png` — Linear effect-head `||(U h_p)·μ(a,p)||` piece attribution vs. physical macro support
- `interactive_attention.html` — Self-contained offline Plotly interactive explorer (hover for exact piece names & macro move words)
- `summary.md` — Quantitative attention breakdown tables across all stages
