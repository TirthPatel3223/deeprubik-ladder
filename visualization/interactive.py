"""Interactive self-contained Plotly HTML dashboard for exploring Maltese Gear Cube attention maps."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from plotly.offline import get_plotlyjs

from visualization.extract import (
    GROUP_ORDER,
    PIECE_GROUP_ORDER,
    STAGE_DESCRIPTIONS,
    MalteseContext,
    TokenMetadata,
    compute_attention_rollout,
    format_action_word,
    reorder_last,
    reorder_square,
)
from visualization.heatmaps import SINGLE_LINE_STAGES, _select_top_bottom_macros


def _round_list(arr: np.ndarray, decimals: int = 4) -> list:
    return np.round(arr.astype(np.float64), decimals).tolist()


def _effect_tag(eff_vec: np.ndarray) -> str:
    """Turn a 5-element effect_relations vector [moved, lands, leaves, stays, dh] into a readable string."""
    if eff_vec[0] < 0.5:
        return "Unmoved"
    parts = ["Moved"]
    if eff_vec[1] > 0.5:
        parts.append("LANDS HOME")
    elif eff_vec[2] > 0.5:
        parts.append("LEAVES HOME")
    elif eff_vec[3] > 0.5:
        parts.append("Stays home")
    dh = float(eff_vec[4]) * 4.0
    if abs(dh) > 1e-3:
        parts.append(f"Δhome={dh:+.0f}")
    return " | ".join(parts)


def build_interactive_html(
    ctx: MalteseContext,
    enc_by_stage: dict[int, dict[str, Any]],
    goal_enc: dict[str, Any],
    dec_by_stage: dict[int, dict[str, Any]],
    meta: TokenMetadata,
    out_dir: Path,
) -> Path:
    """Build ``visualization/output/interactive_attention.html`` with 3 interactive Plotly tabs."""
    # --- Tab 1 Data: Encoder 76x76 matrices across stages, diffs, layers, and heads ---
    enc_stages = {}
    stage_mean_76 = []
    for k in range(5):
        # enc_attn: (B, 4, 8, 76, 76) -> mean over batch: (4, 8, 76, 76)
        a_lh = enc_by_stage[k]["enc_attn"].mean(dim=0).numpy()
        mean_all = reorder_square(a_lh.mean(axis=(0, 1)), meta.order)
        stage_mean_76.append(mean_all)
        rollout = reorder_square(
            compute_attention_rollout(enc_by_stage[k]["enc_attn"]).mean(dim=0).numpy(), meta.order
        )
        views: dict[str, Any] = {
            "All Layers & Heads (Mean)": _round_list(mean_all),
            "4-Layer Attention Rollout": _round_list(rollout),
        }
        for l in range(4):
            views[f"Layer {l} (8-Head Mean)"] = _round_list(reorder_square(a_lh[l].mean(axis=0), meta.order))
        # Include all 32 individual heads for every stage so users can inspect any L x H interactively
        for l in range(4):
            for h in range(8):
                views[f"Layer {l} · Head {h}"] = _round_list(reorder_square(a_lh[l, h], meta.order))
        enc_stages[STAGE_DESCRIPTIONS[k]] = {"is_diff": False, "views": views}

    # Solved Goal baseline
    a_goal = goal_enc["enc_attn"].mean(dim=0).numpy()
    goal_views = {
        "All Layers & Heads (Mean)": _round_list(reorder_square(a_goal.mean(axis=(0, 1)), meta.order)),
        "4-Layer Attention Rollout": _round_list(
            reorder_square(compute_attention_rollout(goal_enc["enc_attn"]).mean(dim=0).numpy(), meta.order)
        ),
    }
    for l in range(4):
        goal_views[f"Layer {l} (8-Head Mean)"] = _round_list(reorder_square(a_goal[l].mean(axis=0), meta.order))
    enc_stages["Solved Goal (Baseline)"] = {"is_diff": False, "views": goal_views}

    # Consecutive stage difference matrices
    diff_pairs = [
        (1, 0, "Diff: R1 (gear_parity) − R0 (corners)"),
        (2, 1, "Diff: R2 (gear_rot) − R1 (gear_parity)"),
        (3, 2, "Diff: R3 (gear_col) − R2 (gear_rot)"),
        (4, 3, "Diff: R4 (ring) − R3 (gear_col)"),
    ]
    for b_idx, a_idx, label in diff_pairs:
        diff_views = {"All Layers & Heads (Mean)": _round_list(stage_mean_76[b_idx] - stage_mean_76[a_idx])}
        b_lh = enc_by_stage[b_idx]["enc_attn"].mean(dim=0).numpy()
        a_lh = enc_by_stage[a_idx]["enc_attn"].mean(dim=0).numpy()
        for l in range(4):
            diff_views[f"Layer {l} (8-Head Mean)"] = _round_list(
                reorder_square(b_lh[l].mean(axis=0) - a_lh[l].mean(axis=0), meta.order)
            )
        enc_stages[label] = {"is_diff": True, "views": diff_views}

    # --- Tab 2 Data: Value-Head Pooling (6 rows x 73 piece tokens) ---
    pool_rows = []
    unsolved_rows = []
    pool_stage_names = list(SINGLE_LINE_STAGES) + ["Solved Goal"]
    for k in range(5):
        pool_rows.append(_round_list(reorder_last(enc_by_stage[k]["pool_w"].mean(dim=0).numpy(), meta.piece_order), 5))
        unsolved_rows.append(
            _round_list(1.0 - reorder_last(enc_by_stage[k]["correct"].mean(dim=0).numpy(), meta.piece_order), 3)
        )
    pool_rows.append(_round_list(reorder_last(goal_enc["pool_w"].mean(dim=0).numpy(), meta.piece_order), 5))
    unsolved_rows.append([0.0] * 73)

    pool_group_shares = {}
    for g in PIECE_GROUP_ORDER:
        sl = meta.piece_group_slices[g]
        pool_group_shares[g] = [round(sum(row[sl]) * 100.0, 2) for row in pool_rows]

    # --- Tab 3 Data: Macro-to-Piece Cross-Attention for all 5 Rungs ---
    dec_data = {}
    for k in range(5):
        d = dec_by_stage[k]
        top_k = 6 if k == 0 else 15
        bot_k = 0 if k == 0 else 10
        chosen, split = _select_top_bottom_macros(d, state_idx=0, top_k=top_k, bot_k=bot_k)

        # (2, 4, A_k, 76) for state 0
        da = d["dec_attn"][0].numpy()[:, :, chosen, :]
        eff_sub = np.take(d["effect_relations"][0].numpy()[chosen], meta.piece_order, axis=1)  # (M, 73, 5)
        q_vals = d["q_values"][0].numpy()
        adv_vals = d["adv"][0].numpy()
        costs = d["costs"].numpy()
        gids = d["global_action_ids"]
        n_act = len(q_vals)

        row_labels = []
        row_meta = []
        eff_hover = []
        for idx_sub, a in enumerate(chosen):
            word = format_action_word(ctx, int(gids[a]))
            rank_num = idx_sub + 1 if idx_sub < split else n_act - (len(chosen) - 1 - idx_sub)
            tier = "Best" if idx_sub < split else "Worst"
            short_w = word if len(word) <= 24 else word[:21] + "..."
            row_labels.append(f"#{rank_num} ({tier}) {short_w}")
            row_meta.append({
                "rank": int(rank_num),
                "tier": tier,
                "word": word,
                "cost": int(costs[a]),
                "Q": round(float(q_vals[a]), 2),
                "A": round(float(adv_vals[a]), 2),
            })
            row_eff = [_effect_tag(eff_sub[idx_sub, j]) for j in range(73)] + ["Generator", "Generator", "Generator"]
            eff_hover.append(row_eff)

        dec_views = {
            "All Decoder Layers & Heads (Mean)": _round_list(reorder_last(da.mean(axis=(0, 1)), meta.order)),
            "Decoder Layer 0 (4-Head Mean)": _round_list(reorder_last(da[0].mean(axis=0), meta.order)),
            "Decoder Layer 1 (4-Head Mean)": _round_list(reorder_last(da[1].mean(axis=0), meta.order)),
        }
        for l in range(2):
            for h in range(4):
                dec_views[f"Dec Layer {l} · Head {h}"] = _round_list(reorder_last(da[l, h], meta.order))

        dec_data[STAGE_DESCRIPTIONS[k]] = {
            "row_labels": row_labels,
            "row_meta": row_meta,
            "eff_hover": eff_hover,
            "split": int(split),
            "views": dec_views,
        }

    payload = {
        "labels_76": meta.labels,
        "groups_76": meta.groups,
        "labels_73": meta.labels[:73],
        "groups_73": meta.groups[:73],
        "boundaries_76": meta.group_boundaries,
        "boundaries_73": meta.piece_boundaries,
        "group_order": list(GROUP_ORDER),
        "piece_group_order": list(PIECE_GROUP_ORDER),
        "enc_stages": enc_stages,
        "pool": {
            "stages": pool_stage_names,
            "weights": pool_rows,
            "unsolved": unsolved_rows,
            "group_shares": pool_group_shares,
        },
        "dec_stages": dec_data,
    }

    payload_json = json.dumps(payload, separators=(",", ":"))
    plotly_js = get_plotlyjs()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Maltese Gear Cube Transformer — Interactive Attention Explorer</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
  }}
  header {{
    padding: 16px 24px;
    border-bottom: 1px solid var(--border);
    background: #0b1120;
  }}
  header h1 {{
    margin: 0 0 4px 0;
    font-size: 20px;
    font-weight: 600;
  }}
  header p {{
    margin: 0;
    font-size: 13px;
    color: var(--muted);
  }}
  .tabs {{
    display: flex;
    gap: 8px;
    padding: 12px 24px 0 24px;
    border-bottom: 1px solid var(--border);
    background: #0b1120;
  }}
  .tab-btn {{
    padding: 10px 18px;
    border: 1px solid transparent;
    border-bottom: none;
    border-radius: 6px 6px 0 0;
    background: transparent;
    color: var(--muted);
    cursor: pointer;
    font-size: 14px;
    font-weight: 500;
  }}
  .tab-btn.active {{
    background: var(--panel);
    color: var(--accent);
    border-color: var(--border);
  }}
  .tab-pane {{
    display: none;
    padding: 18px 24px 32px 24px;
  }}
  .tab-pane.active {{
    display: block;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    align-items: center;
    padding: 12px 16px;
    margin-bottom: 16px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
  }}
  .controls label {{
    font-size: 13px;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .controls select {{
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
  }}
  .plot-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    margin-bottom: 16px;
  }}
  .note {{
    font-size: 12.5px;
    color: var(--muted);
    margin: 0 0 10px 0;
  }}
</style>
<script>{plotly_js}</script>
</head>
<body>
<header>
  <h1>Maltese Gear Cube Piece-Token Transformer — Interactive Attention Explorer</h1>
  <p>Frozen 16/16 V-only Encoder (73 piece tokens + 3 generators, 4L × 8H) &amp; Macro-Input Cross-Attention Decoder (qhead_self, 15/16 solved, 2L × 4H) · Extracted strictly on CPU (0 VRAM)</p>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="showTab('enc', this)">1. Encoder Self-Attention (76 × 76)</button>
  <button class="tab-btn" onclick="showTab('pool', this)">2. Value-Head Pooling (73 Pieces)</button>
  <button class="tab-btn" onclick="showTab('dec', this)">3. Macro Cross-Attention Decoder (Rungs 0–4)</button>
</div>

<div id="tab-enc" class="tab-pane active">
  <div class="controls">
    <label>Solver Stage / Diff:
      <select id="enc-stage"></select>
    </label>
    <label>Layer / Head View:
      <select id="enc-view"></select>
    </label>
  </div>
  <div class="plot-card">
    <p class="note">Token blocks separated by cyan dividers: <b>Corners (7)</b> | <b>Centres (6)</b> | <b>Edges (12)</b> | <b>GearCol (24)</b> | <b>GearRot (24)</b> | <b>Gen U/L/F (3)</b>. GearCol and GearRot share identical physical gear ordering so glued gear pairs appear along the off-diagonal.</p>
    <div id="plot-enc" style="width:100%;height:760px;"></div>
  </div>
</div>

<div id="tab-pool" class="tab-pane">
  <div class="plot-card">
    <p class="note">Value-head readout weights <code>softmax(net.pool(hp))</code> across all 73 piece tokens (hover any cell to see the exact piece name, pooling weight, and unsolved probability at that solver stage).</p>
    <div id="plot-pool" style="width:100%;height:420px;"></div>
  </div>
  <div class="plot-card">
    <div id="plot-pool-bars" style="width:100%;height:380px;"></div>
  </div>
</div>

<div id="tab-dec" class="tab-pane">
  <div class="controls">
    <label>Solver Stage (Allowed Input Macros):
      <select id="dec-stage"></select>
    </label>
    <label>Decoder Layer / Head:
      <select id="dec-view"></select>
    </label>
  </div>
  <div class="plot-card">
    <p class="note">Macro-to-piece cross-attention from <code>qhead_self_192x4_120min.pt</code> on a representative state in each rung. Top rows are the lowest-Q (best) macros; rows below the dashed cyan line are the highest-Q (worst) macros. Hover any cell to see the exact macro move sequence, cost, Q/A values, and physical effect on that piece.</p>
    <div id="plot-dec" style="width:100%;height:780px;"></div>
  </div>
</div>

<script>
const DATA = {payload_json};

function showTab(id, btn) {{
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
  if (id === 'enc') Plotly.Plots.resize('plot-enc');
  if (id === 'pool') {{ Plotly.Plots.resize('plot-pool'); Plotly.Plots.resize('plot-pool-bars'); }}
  if (id === 'dec') Plotly.Plots.resize('plot-dec');
}}

function boundaryShapes(boundaries, nX, nY, bothAxes) {{
  const shapes = [];
  boundaries.forEach(b => {{
    shapes.push({{
      type: 'line', x0: b - 0.5, x1: b - 0.5, y0: -0.5, y1: nY - 0.5,
      line: {{ color: 'rgba(56,189,248,0.65)', width: 1.2 }}
    }});
    if (bothAxes) {{
      shapes.push({{
        type: 'line', x0: -0.5, x1: nX - 0.5, y0: b - 0.5, y1: b - 0.5,
        line: {{ color: 'rgba(56,189,248,0.65)', width: 1.2 }}
      }});
    }}
  }});
  return shapes;
}}

// --- Tab 1: Encoder ---
const encStageSel = document.getElementById('enc-stage');
const encViewSel = document.getElementById('enc-view');
Object.keys(DATA.enc_stages).forEach(s => {{
  const o = document.createElement('option');
  o.value = s; o.textContent = s;
  encStageSel.appendChild(o);
}});
// Default to Rung 1 (gear_parity)
encStageSel.selectedIndex = 1;

function populateEncViews() {{
  const prev = encViewSel.value;
  const views = Object.keys(DATA.enc_stages[encStageSel.value].views);
  encViewSel.innerHTML = '';
  views.forEach(v => {{
    const o = document.createElement('option');
    o.value = v; o.textContent = v;
    encViewSel.appendChild(o);
  }});
  if (views.includes(prev)) encViewSel.value = prev;
}}

function renderEnc() {{
  const stageName = encStageSel.value;
  const viewName = encViewSel.value;
  const stageObj = DATA.enc_stages[stageName];
  const z = stageObj.views[viewName];
  const isDiff = stageObj.is_diff;

  const hover = z.map((row, i) => row.map((val, j) =>
    `Query: <b>${{DATA.labels_76[i]}}</b> (${{DATA.groups_76[i]}})<br>` +
    `Key: <b>${{DATA.labels_76[j]}}</b> (${{DATA.groups_76[j]}})<br>` +
    `${{isDiff ? 'Δ Attention' : 'Attention'}}: <b>${{val.toFixed(4)}}</b>`
  ));

  const trace = {{
    z: z,
    x: DATA.labels_76,
    y: DATA.labels_76,
    text: hover,
    hoverinfo: 'text',
    type: 'heatmap',
    colorscale: isDiff ? 'RdBu' : 'Magma',
    reversescale: isDiff,
    zmid: isDiff ? 0 : undefined,
    zmin: isDiff ? undefined : 0,
    colorbar: {{ title: isDiff ? 'Δ Attn' : 'Attn' }}
  }};

  const layout = {{
    title: `${{stageName}} — ${{viewName}}`,
    paper_bgcolor: '#1e293b',
    plot_bgcolor: '#0f172a',
    font: {{ color: '#e2e8f0', size: 11 }},
    margin: {{ l: 90, r: 40, t: 50, b: 95 }},
    xaxis: {{ title: 'Key Token', tickangle: -60, tickfont: {{ size: 9 }} }},
    yaxis: {{ title: 'Query Token', autorange: 'reversed', tickfont: {{ size: 9 }} }},
    shapes: boundaryShapes(DATA.boundaries_76, 76, 76, true)
  }};
  Plotly.newPlot('plot-enc', [trace], layout, {{ responsive: true }});
}}

encStageSel.addEventListener('change', () => {{ populateEncViews(); renderEnc(); }});
encViewSel.addEventListener('change', renderEnc);
populateEncViews();
renderEnc();

// --- Tab 2: Value Pooling ---
function renderPool() {{
  const z = DATA.pool.weights;
  const u = DATA.pool.unsolved;
  const hover = z.map((row, i) => row.map((val, j) =>
    `Stage: <b>${{DATA.pool.stages[i]}}</b><br>` +
    `Piece: <b>${{DATA.labels_73[j]}}</b> (${{DATA.groups_73[j]}})<br>` +
    `Pool Weight: <b>${{(val * 100).toFixed(2)}}%</b> (${{val.toFixed(5)}})<br>` +
    `P(Unsolved): <b>${{(u[i][j] * 100).toFixed(1)}}%</b>`
  ));
  Plotly.newPlot('plot-pool', [{{
    z: z,
    x: DATA.labels_73,
    y: DATA.pool.stages,
    text: hover,
    hoverinfo: 'text',
    type: 'heatmap',
    colorscale: 'Inferno',
    colorbar: {{ title: 'Pool Weight' }}
  }}], {{
    title: 'Value-Head Attention Pooling Weights Over All 73 Piece Tokens',
    paper_bgcolor: '#1e293b',
    plot_bgcolor: '#0f172a',
    font: {{ color: '#e2e8f0', size: 11 }},
    margin: {{ l: 120, r: 40, t: 45, b: 90 }},
    xaxis: {{ title: 'Piece Token (73 Pieces)', tickangle: -60, tickfont: {{ size: 9 }} }},
    yaxis: {{ autorange: 'reversed' }},
    shapes: boundaryShapes(DATA.boundaries_73, 73, DATA.pool.stages.length, false)
  }}, {{ responsive: true }});

  const colors = {{ Corners: '#e63946', Centres: '#f4a261', Edges: '#e9c46a', GearCol: '#2a9d8f', GearRot: '#38bdf8' }};
  const barTraces = DATA.piece_group_order.map(g => ({{
    name: g,
    x: DATA.pool.stages,
    y: DATA.pool.group_shares[g],
    type: 'bar',
    marker: {{ color: colors[g] }},
    hovertemplate: `<b>${{g}}</b><br>Stage: %{{x}}<br>Share: %{{y:.1f}}%<extra></extra>`
  }}));
  Plotly.newPlot('plot-pool-bars', barTraces, {{
    title: 'Value-Head Pooling Composition (%) by Piece Group Across Solver Stages',
    barmode: 'stack',
    paper_bgcolor: '#1e293b',
    plot_bgcolor: '#0f172a',
    font: {{ color: '#e2e8f0', size: 11 }},
    yaxis: {{ title: '% of Total Pooling Weight', range: [0, 100] }},
    margin: {{ l: 60, r: 30, t: 45, b: 50 }}
  }}, {{ responsive: true }});
}}
renderPool();

// --- Tab 3: Macro Cross-Attention Decoder ---
const decStageSel = document.getElementById('dec-stage');
const decViewSel = document.getElementById('dec-view');
Object.keys(DATA.dec_stages).forEach(s => {{
  const o = document.createElement('option');
  o.value = s; o.textContent = s;
  decStageSel.appendChild(o);
}});
// Default to Rung 1 (gear_parity)
decStageSel.selectedIndex = 1;

function populateDecViews() {{
  const prev = decViewSel.value;
  const views = Object.keys(DATA.dec_stages[decStageSel.value].views);
  decViewSel.innerHTML = '';
  views.forEach(v => {{
    const o = document.createElement('option');
    o.value = v; o.textContent = v;
    decViewSel.appendChild(o);
  }});
  if (views.includes(prev)) decViewSel.value = prev;
}}

function renderDec() {{
  const stageName = decStageSel.value;
  const viewName = decViewSel.value;
  const dObj = DATA.dec_stages[stageName];
  const z = dObj.views[viewName];

  const hover = z.map((row, i) => {{
    const m = dObj.row_meta[i];
    return row.map((val, j) =>
      `Macro #${{m.rank}} (${{m.tier}}): <b>${{m.word}}</b><br>` +
      `Cost: ${{m.cost}} qt · Q=${{m.Q}} · Adv=${{m.A}}<br>` +
      `Key Token: <b>${{DATA.labels_76[j]}}</b> (${{DATA.groups_76[j]}})<br>` +
      `Physical Effect: <b>${{dObj.eff_hover[i][j]}}</b><br>` +
      `Cross-Attention: <b>${{val.toFixed(4)}}</b>`
    );
  }});

  const shapes = boundaryShapes(DATA.boundaries_76, 76, dObj.row_labels.length, false);
  if (dObj.split < dObj.row_labels.length) {{
    shapes.push({{
      type: 'line', x0: -0.5, x1: 75.5, y0: dObj.split - 0.5, y1: dObj.split - 0.5,
      line: {{ color: '#00f5d4', width: 2.0, dash: 'dash' }}
    }});
  }}

  Plotly.newPlot('plot-dec', [{{
    z: z,
    x: DATA.labels_76,
    y: dObj.row_labels,
    text: hover,
    hoverinfo: 'text',
    type: 'heatmap',
    colorscale: 'Magma',
    zmin: 0,
    colorbar: {{ title: 'Cross-Attn' }}
  }}], {{
    title: `${{stageName}} — ${{viewName}}`,
    paper_bgcolor: '#1e293b',
    plot_bgcolor: '#0f172a',
    font: {{ color: '#e2e8f0', size: 11 }},
    margin: {{ l: 245, r: 40, t: 50, b: 95 }},
    xaxis: {{ title: 'Encoder Key Token (73 Pieces + 3 Generators)', tickangle: -60, tickfont: {{ size: 9 }} }},
    yaxis: {{ autorange: 'reversed', tickfont: {{ size: 10, family: 'monospace' }} }},
    shapes: shapes
  }}, {{ responsive: true }});
}}

decStageSel.addEventListener('change', () => {{ populateDecViews(); renderDec(); }});
decViewSel.addEventListener('change', renderDec);
populateDecViews();
renderDec();
</script>
</body>
</html>
"""
    out_path = out_dir / "interactive_attention.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
