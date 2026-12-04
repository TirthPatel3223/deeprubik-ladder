# Maltese Gear Cube Transformer — Attention Visualization Summary

## Checkpoints & Verification

- **16/16 V-only Encoder:** `data\universal\probe\maltese\pieces_vonly_192x4_382min_w1024.pt` (2,745,555 params, step 115000)
- **Macro-Input Decoder:** `data\universal\probe\maltese\qhead_self_192x4_120min.pt` (3,307,459 params, step 67500)
- **Frozen Encoder Weight Identity:** 75 encoder tensors checked, max abs diff = `0.0e+00`
- **Execution Environment:** CPU-only (`CUDA_VISIBLE_DEVICES='-1'`, `torch.cuda.is_available() == False`, **0 bytes VRAM**)
- **Numerical Fidelity:** `trace_encode` & `trace_advantage` verified against `TokenNet.encode` / `TokenNet.advantage` across all 5 solver stages.

---

## 1. Value-Head Attention Pooling Share (%) by Piece Group & Solver Stage

Shows what percentage of the value readout `softmax(net.pool(hp))` comes from each piece type as the solver progresses from Rung 0 (`corners`) to Rung 4 (`ring`):

| Solver Stage | Corners (7) | Centres (6) | Edges (12) | GearCol (24) | GearRot (24) | Unsolved Token Mean | Solved Token Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0: corners | 60.8% | 1.3% | 2.5% | 4.4% | 31.1% | 0.0145 | 0.0092 |
| R1: gear_parity | 0.6% | 0.6% | 1.3% | 2.3% | 95.2% | 0.0141 | 0.0124 |
| R2: gear_rot | 0.2% | 0.2% | 0.4% | 0.8% | 98.3% | 0.0139 | 0.0132 |
| R3: gear_col | 0.7% | 0.3% | 0.5% | 82.2% | 16.3% | 0.0191 | 0.0088 |
| R4: ring | 1.2% | 30.7% | 62.7% | 2.5% | 2.8% | 0.0516 | 0.0022 |
| Solved Goal | 15.4% | 24.9% | 40.4% | 11.8% | 7.5% | — | 0.0137 |

---

## 2. Encoder Self-Attention Mass Received (%) by Key Group (Mean Over All Queries, 4L × 8H)

| Solver Stage | Corners | Centres | Edges | GearCol | GearRot | Gen (U/L/F) | Mean Entropy (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0: corners | 16.6% | 4.7% | 10.7% | 25.7% | 27.4% | 14.9% | 2.68 |
| R1: gear_parity | 5.4% | 3.9% | 9.4% | 23.0% | 42.0% | 16.3% | 2.63 |
| R2: gear_rot | 5.1% | 4.0% | 9.9% | 26.4% | 41.6% | 12.9% | 2.76 |
| R3: gear_col | 5.8% | 5.3% | 12.5% | 49.4% | 20.0% | 7.1% | 2.89 |
| R4: ring | 3.8% | 18.8% | 44.5% | 12.4% | 14.8% | 5.7% | 2.60 |

---

## 3. Macro-Input Action Decoder Cross-Attention Share (%) by Rung Stage (2L × 4H Mean)

| Solver Stage (Macros) | Corners | Centres | Edges | GearCol | GearRot | Gen (U/L/F) | Moved Pieces % | Unmoved Context % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rung 0: corners (6 moves) | 42.2% | 2.3% | 4.5% | 12.0% | 18.6% | 20.3% | 61.9% | 17.8% |
| Rung 1: gear_parity (696 macros) | 1.3% | 2.0% | 3.7% | 9.2% | 31.2% | 52.7% | 34.4% | 12.9% |
| Rung 2: gear_rot (669 macros) | 0.9% | 1.8% | 3.5% | 7.2% | 74.0% | 12.6% | 65.8% | 21.7% |
| Rung 3: gear_col (376 macros) | 1.1% | 2.4% | 4.2% | 56.5% | 15.0% | 20.8% | 53.0% | 26.2% |
| Rung 4: ring (72 macros) | 3.1% | 22.4% | 38.5% | 9.8% | 10.5% | 15.7% | 44.7% | 39.6% |

---

## 4. Generated Visualizations

- [01_encoder_stage_overview_76x76.png](./01_encoder_stage_overview_76x76.png)
- [02_encoder_layers_by_stage_6x6.png](./02_encoder_layers_by_stage_6x6.png)
- [03_encoder_stage_diffs_76x76.png](./03_encoder_stage_diffs_76x76.png)
- [04_encoder_heads_rung1_vs_rung2.png](./04_encoder_heads_rung1_vs_rung2.png)
- [05_encoder_rollout_by_stage.png](./05_encoder_rollout_by_stage.png)
- [06_value_pooling_by_stage.png](./06_value_pooling_by_stage.png)
- [07_bias_vs_content_decomposition.png](./07_bias_vs_content_decomposition.png)
- [08_decoder_macro_group_attention_by_stage.png](./08_decoder_macro_group_attention_by_stage.png)
- [09_decoder_rung1_vs_rung2_macros_76.png](./09_decoder_rung1_vs_rung2_macros_76.png)
- [10_decoder_rungs_0_3_4_macros_76.png](./10_decoder_rungs_0_3_4_macros_76.png)
- [11_decoder_heads_and_bias_rung1_rung2.png](./11_decoder_heads_and_bias_rung1_rung2.png)
- [12_effect_head_piece_attribution.png](./12_effect_head_piece_attribution.png)
- [interactive_attention.html](./interactive_attention.html)
