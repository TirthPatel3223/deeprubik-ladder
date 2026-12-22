"""CPU-only loading, stage sampling, piece labeling, and exact attention extraction
for the Maltese Gear Cube piece-token transformer.

STRICT SAFETY GUARANTEES:
- Forces ``CUDA_VISIBLE_DEVICES=""`` before importing ``torch`` and asserts
  ``not torch.cuda.is_available()`` so 0 bytes of VRAM are ever touched.
- Caps PyTorch CPU threads so concurrent GPU training jobs are not starved.
- Builds the Maltese ``WholePuzzle`` / ``PairedEnv`` directly from cached rung
  action JSONs (skipping 280 MB coset tables and 240 MB rung MLP checkpoints).
- Never modifies any file outside ``visualization/``.
"""
from __future__ import annotations

import os

# Hide all CUDA devices BEFORE torch is imported anywhere in this process.
# Note: on Windows, setting "" unsets the env var; "-1" hides all GPUs on both Windows & Linux.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

assert not torch.cuda.is_available(), (
    "CUDA must remain hidden (CUDA_VISIBLE_DEVICES='') to protect ongoing VRAM training!"
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deeprubik.algebra.words import WordAlgebra  # noqa: E402
from deeprubik.ladder.ladder import Ladder, Rung  # noqa: E402
from deeprubik.algebra.perm_model import build_point_model  # noqa: E402
from deeprubik.tokens.pieces import PieceSpec, build_piece_spec  # noqa: E402
from deeprubik.ladder.quotient import ActionSet, Quotient  # noqa: E402
from deeprubik.algebra.structure import analyse  # noqa: E402
from deeprubik.tokens.env import PairedEnv  # noqa: E402
from deeprubik.tokens.net import TokenNet, TokenNetConfig  # noqa: E402
from deeprubik.tokens.spec import build_token_spec  # noqa: E402
from deeprubik.tokens.structure import generator_families  # noqa: E402
from deeprubik.tokens.tasks import TaskConfig  # noqa: E402
from deeprubik.base.checkpoint import load_checkpoint  # noqa: E402
from deeprubik.base.levers import known_fields  # noqa: E402
from deeprubik.whole.puzzle import WholePuzzle  # noqa: E402
from deeprubik.whole.shaping import Baseline  # noqa: E402
from deeprubik.whole.value import WholeValue  # noqa: E402
from deeprubik.whole.walks import PhaseSampler  # noqa: E402
from deeprubik.puzzles.maltese_gear import geometry as maltese_geo  # noqa: E402
from deeprubik.puzzles.registry import get_puzzle  # noqa: E402

VONLY_CHECKPOINT = ROOT / "data" / "universal" / "probe" / "maltese" / "pieces_vonly_192x4_382min_w1024.pt"
QHEAD_SELF_CHECKPOINT = ROOT / "data" / "universal" / "probe" / "maltese" / "qhead_self_192x4_120min.pt"
QHEAD_LADDER_CHECKPOINT = ROOT / "data" / "universal" / "probe" / "maltese" / "qhead_ladder_once_192x4_90min.pt"
TEACHER_CONFIG_PT = ROOT / "data" / "whole" / "maltese" / "distil_2000x4.best.pt"
TEACHER_TRAIN_JSON = ROOT / "data" / "whole" / "maltese" / "distil_2000x4.train.json"
MALTESE_REF_JSON = ROOT / "tests" / "data" / "maltese_token_reference.json"

STAGE_DESCRIPTIONS: tuple[str, ...] = (
    "Rung 0: corners (6 moves)",
    "Rung 1: gear_parity (696 macros)",
    "Rung 2: gear_rot (669 macros)",
    "Rung 3: gear_col (376 macros)",
    "Rung 4: ring (72 macros)",
)

GROUP_ORDER: tuple[str, ...] = ("Corners", "Centres", "Edges", "GearCol", "GearRot", "Gen")
PIECE_GROUP_ORDER: tuple[str, ...] = ("Corners", "Centres", "Edges", "GearCol", "GearRot")


def configure_cpu_threads(max_threads: int = 4) -> None:
    """Keep CPU thread usage modest so concurrent GPU training data-loading isn't impacted."""
    n = max(1, min(int(max_threads), os.cpu_count() or 4))
    torch.set_num_threads(n)


@dataclass
class TokenMetadata:
    """Human-readable physical labels and clean group ordering for the 76 Maltese tokens."""
    raw_labels: list[str]         # (76,) label in native model token order
    raw_groups: list[str]         # (76,) group name in native model token order
    order: np.ndarray             # (76,) permutation mapping display index -> native token index
    piece_order: np.ndarray       # (73,) permutation for the 73 piece tokens only
    labels: list[str]             # (76,) labels in display order
    groups: list[str]             # (76,) group names in display order
    group_slices: dict[str, slice]  # display slices for each of the 6 groups
    group_boundaries: list[int]   # divider indices between groups in display order
    piece_group_slices: dict[str, slice]
    piece_boundaries: list[int]


@dataclass
class MalteseContext:
    """CPU-only Maltese Gear Cube environment matching training bit-for-bit."""
    puzzle: Any
    model: Any
    structure: Any
    ladder: Ladder
    wp: WholePuzzle
    spec: Any
    pieces: PieceSpec
    env: PairedEnv
    cfg: TaskConfig
    baseline: Baseline
    sampler: PhaseSampler
    notation: Any
    meta: TokenMetadata


def _digest(a) -> str:
    arr = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha1(str(arr.dtype).encode() + str(arr.shape).encode() + arr.tobytes()).hexdigest()[:16]


def _load_lightweight_maltese_ladder(entry, model, structure) -> Ladder:
    """Build the Maltese 'learned' ladder purely from cached rung0{0..4}_*.json word files.

    Avoids loading ~280 MB of coset .npz tables and ~240 MB of rung MLP .pt checkpoints
    (and guarantees RungValue.from_checkpoint is never even imported).
    """
    specs = entry.ladders()["learned"]
    cache_dir = entry.cache_dir("learned", 7)
    ladder = Ladder(model, structure, specs, mitm_radius=7, log=lambda _m: None)
    ladder.rungs = []
    ladder.legacy = []
    for i, spec in enumerate(specs):
        words_file = cache_dir / f"rung{i:02d}_{spec.name}.json"
        if not words_file.exists():
            raise FileNotFoundError(f"Missing cached rung words file: {words_file}")
        saved = json.loads(words_file.read_text())
        feats = [structure.feature(*fs) for fs in spec.features]
        actions = ActionSet.from_words(model, [tuple(w) for w in saved["words"]])
        actions.inverse = np.array(saved["inverse"], dtype=np.int64)
        quotient = Quotient(feats, actions, name=spec.name)
        ladder.rungs.append(Rung(spec=spec, features=feats, actions=actions, quotient=quotient))
    return ladder


def _corner_name(d: np.ndarray) -> str:
    y = "U" if d[1] > 0 else "D"
    z = "F" if d[2] > 0 else "B"
    x = "R" if d[0] > 0 else "L"
    return f"{y}{z}{x}"


def build_token_metadata(model, structure, pieces: PieceSpec) -> TokenMetadata:
    """Map all 73 piece tokens + 3 generator tokens to physical 3D names and clean display order."""
    sl = maltese_geo.slots()
    cells = maltese_geo.model_cells()
    sigma = maltese_geo.embedding()
    features = [structure.feature(o, "full") for o in range(len(structure.orbits))]

    raw_labels: list[str] = []
    raw_groups: list[str] = []
    sort_keys: list[tuple] = []

    face_rank = {f: idx for idx, f in enumerate(maltese_geo.FACES)}
    group_rank = {g: idx for idx, g in enumerate(GROUP_ORDER)}

    tok_idx = 0
    for f in features:
        for b in range(f.n_slots):
            pt = int(f.orbit.ref_pos[b])
            cell = cells[int(sigma[pt])]
            kind = cell[0]
            if kind == "corner":
                c_slot = int(cell[1])
                cname = _corner_name(sl.corner_dir[c_slot])
                label = f"C:{cname}"
                grp = "Corners"
                skey = (group_rank[grp], cname, tok_idx)
            elif kind == "radial":
                r_slot = int(cell[1])
                rkind = sl.radial_kind[r_slot]
                rname = sl.radial_name[r_slot]
                if rkind == "centre":
                    label = f"Cnt:{rname}"
                    grp = "Centres"
                    skey = (group_rank[grp], face_rank.get(rname, 99), rname, tok_idx)
                else:
                    label = f"Edg:{rname}"
                    grp = "Edges"
                    skey = (group_rank[grp], rname, tok_idx)
            elif kind == "gear":
                g_slot = int(cell[1])
                gname = sl.gear_name[g_slot]
                label = f"GC:{gname}"
                grp = "GearCol"
                # Sort by exact physical gear slot id so GearCol and GearRot align 1-to-1!
                skey = (group_rank[grp], g_slot, tok_idx)
            elif kind == "rot":
                g_slot = int(cell[1])
                gname = sl.gear_name[g_slot]
                label = f"GR:{gname}"
                grp = "GearRot"
                skey = (group_rank[grp], g_slot, tok_idx)
            else:
                label = f"P:{tok_idx}"
                grp = "Corners"
                skey = (99, tok_idx)
            raw_labels.append(label)
            raw_groups.append(grp)
            sort_keys.append(skey)
            tok_idx += 1

    # Group 2: generator tokens in the exact order produced by deeprubik.tokens.features.generator_families
    _family, _amount, _orders, canon = generator_families(model.gens)
    for fi, first_move in enumerate(canon.tolist()):
        gname = model.move_names[int(first_move)] if model.move_names else str(fi)
        label = f"Gen:{gname}"
        grp = "Gen"
        raw_labels.append(label)
        raw_groups.append(grp)
        sort_keys.append((group_rank[grp], fi, tok_idx))
        tok_idx += 1

    order = np.array(sorted(range(len(raw_labels)), key=lambda i: sort_keys[i]), dtype=np.int64)
    piece_order = np.array([i for i in order if i < pieces.n_tokens], dtype=np.int64)
    labels = [raw_labels[i] for i in order]
    groups = [raw_groups[i] for i in order]

    group_slices: dict[str, slice] = {}
    group_boundaries: list[int] = []
    pos = 0
    for g in GROUP_ORDER:
        cnt = sum(1 for x in groups if x == g)
        group_slices[g] = slice(pos, pos + cnt)
        pos += cnt
        if pos < len(groups):
            group_boundaries.append(pos)

    piece_group_slices = {g: group_slices[g] for g in PIECE_GROUP_ORDER}
    piece_boundaries = [b for b in group_boundaries if b < pieces.n_tokens]

    return TokenMetadata(
        raw_labels=raw_labels,
        raw_groups=raw_groups,
        order=order,
        piece_order=piece_order,
        labels=labels,
        groups=groups,
        group_slices=group_slices,
        group_boundaries=group_boundaries,
        piece_group_slices=piece_group_slices,
        piece_boundaries=piece_boundaries,
    )


def load_maltese_cpu(verify_reference: bool = True, max_threads: int = 4) -> MalteseContext:
    """Build the Maltese PairedEnv, PieceSpec, Baseline and PhaseSampler strictly on CPU."""
    configure_cpu_threads(max_threads)
    entry = get_puzzle("maltese")
    puzzle = entry.build()
    model = build_point_model(puzzle)
    structure = analyse(model)
    ladder = _load_lightweight_maltese_ladder(entry, model, structure)
    wp = WholePuzzle(ladder, mask="rung")
    placement = entry.placement()
    spec = build_token_spec(wp, placement, name=entry.name)
    pieces = build_piece_spec(wp, placement)

    if verify_reference and MALTESE_REF_JSON.exists():
        ref = json.loads(MALTESE_REF_JSON.read_text())
        for field_name, expected_hash in ref["pieces"].items():
            actual = _digest(getattr(pieces, field_name))
            if actual != expected_hash:
                raise AssertionError(
                    f"PieceSpec.{field_name} hash mismatch ({actual} != {expected_hash}); "
                    "lightweight ladder does not match training representation!"
                )
        for field_name, expected_hash in ref["spec"].items():
            actual = _digest(getattr(spec, field_name))
            if actual != expected_hash:
                raise AssertionError(f"TokenSpec.{field_name} hash mismatch ({actual} != {expected_hash})")

    env = PairedEnv(wp, spec, device="cpu", pieces=pieces)

    # The walks and the teacher's mean costs, so the potential and the PhaseSampler match training exactly.
    cfg = known_fields(TaskConfig, WholeValue.modern_settings(load_checkpoint(TEACHER_CONFIG_PT)))
    if TEACHER_TRAIN_JSON.exists():
        rec = json.loads(TEACHER_TRAIN_JSON.read_text())
        cfg.rung_costs = tuple(round(float(m), 3) for m in rec["teacher"]["mixed"])
    baseline = Baseline(cfg, env)
    sampler = PhaseSampler(env, cfg)
    notation = entry.notation(WordAlgebra(model))
    meta = build_token_metadata(model, structure, pieces)

    return MalteseContext(
        puzzle=puzzle,
        model=model,
        structure=structure,
        ladder=ladder,
        wp=wp,
        spec=spec,
        pieces=pieces,
        env=env,
        cfg=cfg,
        baseline=baseline,
        sampler=sampler,
        notation=notation,
        meta=meta,
    )


def load_token_net_cpu(checkpoint: Path) -> tuple[TokenNet, dict]:
    """Load a TokenNet checkpoint strictly on CPU in eval mode."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = TokenNet(TokenNetConfig(**saved["config"])).to("cpu")
    net.load_state_dict(saved["net"])
    net.eval()
    return net, saved


def verify_shared_encoder_weights(vonly_net: TokenNet, qhead_net: TokenNet) -> dict[str, float]:
    """Verify that the frozen 16/16 encoder weights in qhead_net match vonly_net bit-for-bit."""
    v_sd = vonly_net.state_dict()
    q_sd = qhead_net.state_dict()
    checked = 0
    max_diff = 0.0
    for key, v_tensor in v_sd.items():
        if key.startswith(("u.", "mu.", "a_")):
            continue
        if key not in q_sd:
            raise AssertionError(f"Missing encoder key {key} in qhead checkpoint")
        diff = float((v_tensor - q_sd[key]).abs().max())
        max_diff = max(max_diff, diff)
        checked += 1
    if max_diff > 0.0:
        raise AssertionError(f"Encoder weights differ between V-only and Q-head checkpoints (max diff {max_diff})")
    return {"checked_tensors": checked, "max_abs_diff": max_diff}


@torch.no_grad()
def sample_stage_states(ctx: MalteseContext, n_per_stage: int = 32, seed: int = 0) -> dict[int, torch.Tensor]:
    """Sample ``n_per_stage`` realistic states strictly in each solver phase k in 0..4."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = ctx.env
    cfg = ctx.cfg
    sampler = ctx.sampler
    out: dict[int, torch.Tensor] = {}

    for k in range(env.K):
        collected: list[torch.Tensor] = []
        need = n_per_stage
        attempts = 0
        while need > 0:
            attempts += 1
            if attempts > 30:
                raise RuntimeError(f"Could not sample {n_per_stage} states in phase {k}")
            m = max(need * 3, 64)
            x = env.goal_batch(m)
            if k + 1 < env.K:
                x = sampler.walk(x, k + 1, torch.full((m,), cfg.mix_walks[k + 1], dtype=torch.long))
            # Avoid 0-step walks on rung k so rung k is genuinely unsolved (phase == k).
            low = 1
            high = max(2, cfg.depths[k] + 1)
            x = sampler.walk(x, k, torch.randint(low, high, (m,), dtype=torch.long))
            ph = env.phase(x)
            good = x[ph == k]
            if good.shape[0] > 0:
                take = good[:need]
                collected.append(take)
                need -= take.shape[0]
        states = torch.cat(collected, dim=0)
        assert (env.phase(states) == k).all(), f"Sampled state not in phase {k}"
        out[k] = states
    return out


def format_action_word(ctx: MalteseContext, global_action_id: int) -> str:
    """Format a global action word in standard Maltese move notation."""
    word = ctx.wp.actions.words[global_action_id]
    return ctx.notation.format(word)


@torch.no_grad()
def trace_encode(net: TokenNet, env: PairedEnv, states: torch.Tensor, verify: bool = True) -> dict[str, torch.Tensor]:
    """Exact CPU forward pass of ``TokenNet.encode`` capturing all self-attention weights and biases.

    Returns tensors in native token order (73 piece tokens + 3 generator tokens = 76).
    """
    view = env.pieces if net.cfg.pieces else env.stickers
    vis = env.piece_classes(states) if net.cfg.pieces else env.visible(states)

    dyn, match = view.token_inputs(vis)
    if net.cfg.home and not net.cfg.pieces:
        dyn = torch.cat([dyn, view.home_inputs(vis)], -1)
    b, n_pos = vis.shape[0], vis.shape[1]
    x = net.inp(torch.cat([view.tok.expand(b, -1, -1), dyn], -1))
    ss = net.rel_bias(view.rel).permute(2, 0, 1)  # (H, D, D)
    if net.cfg.generators:
        x = torch.cat([x, net.inp_gen(view.gen).to(x.dtype).expand(b, -1, -1)], 1)
        top = torch.cat([ss, net.pg_bias(view.pg).permute(2, 0, 1)], 2)
        bottom = torch.cat(
            [net.gp_bias(view.pg.transpose(0, 1)).permute(2, 0, 1), net.gg_bias(view.gg).permute(2, 0, 1)],
            2,
        )
        static = torch.cat([top, bottom], 1)  # (H, N, N)
        m = F.pad(match.to(static.dtype), (0, x.shape[1] - n_pos, 0, x.shape[1] - n_pos))
    else:
        static, m = ss, match

    match_bias = (net.match_bias[None, :, None, None] * m[:, None]).to(x.dtype)  # (B, H, N, N)
    bias = (static[None] + match_bias).to(x.dtype).contiguous()

    enc_attn: list[torch.Tensor] = []
    enc_qk: list[torch.Tensor] = []
    for blk in net.blocks:
        bsz, seq_len, dim = x.shape
        q, k_t, v_t = (
            blk.qkv(blk.n1(x))
            .view(bsz, seq_len, 3, blk.heads, dim // blk.heads)
            .permute(2, 0, 3, 1, 4)
        )
        qk = torch.matmul(q, k_t.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        attn = torch.softmax((qk + bias).float(), dim=-1).to(q.dtype)
        enc_qk.append(qk.float())
        enc_attn.append(attn.float())
        a = torch.matmul(attn, v_t)
        x = x + blk.o(a.transpose(1, 2).reshape(bsz, seq_len, dim))
        if blk.ff_gen is None or n_pos == seq_len:
            x = x + blk.ff2(F.gelu(blk.ff1(blk.n2(x))))
        else:
            xs, xg = x[:, :n_pos], x[:, n_pos:]
            x = torch.cat([xs + blk.ff2(F.gelu(blk.ff1(blk.n2(xs)))), xg + blk.ff_gen(xg)], 1)

    h = net.norm(x)
    hp = h[:, :n_pos]
    pool_w = torch.softmax(net.pool(hp).squeeze(-1).float(), dim=1)  # (B, 73)
    pooled = (pool_w[..., None].to(h.dtype) * hp).sum(1)
    r = net.v2(F.gelu(net.v1(pooled))).squeeze(-1).float() * view.scale

    attn_stack = torch.stack(enc_attn, dim=1)  # (B, L, H, N, N)
    qk_stack = torch.stack(enc_qk, dim=1)      # (B, L, H, N, N)

    if verify:
        ref_h, ref_pooled, ref_r = net.encode(view, vis)
        err_r = float((r - ref_r).abs().max())
        err_h = float((h - ref_h).abs().max())
        err_sum = float((attn_stack.sum(dim=-1) - 1.0).abs().max())
        err_pool = float((pool_w.sum(dim=-1) - 1.0).abs().max())
        assert err_r < 1e-4, f"trace_encode r mismatch: {err_r}"
        assert err_h < 1e-4, f"trace_encode h mismatch: {err_h}"
        assert err_sum < 1e-5, f"encoder attention does not sum to 1: {err_sum}"
        assert err_pool < 1e-5, f"pool weights do not sum to 1: {err_pool}"

    correct = (vis.long() == view.goal).float()  # (B, 73)

    return {
        "h": h,
        "pooled": pooled,
        "r": r,
        "enc_attn": attn_stack,            # (B, 4, 8, 76, 76)
        "enc_qk": qk_stack,                # (B, 4, 8, 76, 76)
        "enc_static_bias": static.float(), # (8, 76, 76)
        "enc_match_bias": match_bias.float(),  # (B, 8, 76, 76)
        "pool_w": pool_w,                  # (B, 73)
        "correct": correct,                # (B, 73)
    }


@torch.no_grad()
def trace_advantage(
    net: TokenNet,
    ctx: MalteseContext,
    states: torch.Tensor,
    k: int,
    enc_out: dict[str, torch.Tensor] | None = None,
    verify: bool = True,
) -> dict[str, torch.Tensor]:
    """Exact CPU forward pass of ``TokenNet.advantage`` capturing macro-to-piece cross-attention."""
    assert net.cfg.dec_layers > 0, "trace_advantage requires a checkpoint with dec_layers > 0"
    env = ctx.env
    view = env.pieces if net.cfg.pieces else env.stickers
    vis = env.piece_classes(states) if net.cfg.pieces else env.visible(states)

    if enc_out is None:
        enc_out = trace_encode(net, env, states, verify=verify)
    h, pooled, r = enc_out["h"], enc_out["pooled"], enc_out["r"]

    kids = env.children(states, k)
    x_child, h_child = env.child_features(states, kids, k, ctx.baseline, home=net.cfg.home)

    n_pos = view.D
    g = net.u(h[:, :n_pos])  # (B, 73, E)
    mu = net.mu(view.phi[k].to(g.dtype)) * view.moved[k][..., None].to(g.dtype)  # (A_k, 73, E)
    e = torch.einsum("bpe,ape->bae", g, mu)  # (B, A_k, E)
    # Per-piece L2 attribution norm of the linear effect projection: ||(U h_p) * mu(a, p)||_2
    # Computed via squared norms to avoid materializing (B, A_k, 73, E) for large batches:
    effect_piece_norm = torch.sqrt(torch.einsum("bpe,ape->bap", g.float().pow(2), mu.float().pow(2)).clamp_min(0.0))

    b, a = e.shape[0], e.shape[1]
    static_act = view.act[k][None].expand(b, -1, -1).to(e.dtype)
    z = net.act_in(torch.cat([e, x_child.to(e.dtype), static_act], -1)) + net.act_pool(pooled)[:, None, :]

    eff = view.effect_relations(vis, k, dtype=z.dtype)  # (B, A_k, 73, 5)
    eff_bias = net.eff_bias(eff).permute(0, 3, 1, 2)    # (B, H_dec, A_k, 73)
    if net.cfg.generators:
        ag_bias = net.ag_bias(view.ag[k]).permute(2, 0, 1).to(eff_bias.dtype)[None].expand(b, -1, -1, -1)
        bias = torch.cat([eff_bias, ag_bias], dim=3)    # (B, H_dec, A_k, 76)
    else:
        ag_bias = None
        bias = eff_bias

    mem = h[:, :bias.shape[-1]]
    dec_attn: list[torch.Tensor] = []
    dec_qk: list[torch.Tensor] = []
    for blk in net.dec:
        bsz, n_act, d_a = z.shape
        n_mem = mem.shape[1]
        nh = blk.heads
        q = blk.q(blk.n1(z)).view(bsz, n_act, nh, d_a // nh).transpose(1, 2)
        k_t, v_t = blk.kv(mem).view(bsz, n_mem, 2, nh, d_a // nh).permute(2, 0, 3, 1, 4)
        qk = torch.matmul(q, k_t.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        attn = torch.softmax((qk + bias).float(), dim=-1).to(q.dtype)
        dec_qk.append(qk.float())
        dec_attn.append(attn.float())
        att = torch.matmul(attn, v_t)
        z = z + blk.o(att.transpose(1, 2).reshape(bsz, n_act, d_a))
        z = z + blk.ff(z)

    hid = F.gelu(net.a_hid(net.dec_norm(z)))
    adv = net.a_out(hid).squeeze(-1).float() * view.scale

    cost = env.phase_costs[k][None, :]
    q_vals = torch.maximum(cost + h_child + r[:, None] + adv, cost)
    goal = env.is_goal(kids.reshape(-1, kids.shape[-1])).reshape(kids.shape[0], kids.shape[1])
    q_vals = torch.where(goal, cost.expand_as(q_vals), q_vals)

    dec_attn_stack = torch.stack(dec_attn, dim=1)  # (B, L_dec, H_dec, A_k, 76)
    dec_qk_stack = torch.stack(dec_qk, dim=1)      # (B, L_dec, H_dec, A_k, 76)

    if verify:
        ref_adv = net.advantage(view, k, h, pooled, x_child, vis)
        err_adv = float((adv - ref_adv).abs().max())
        err_sum = float((dec_attn_stack.sum(dim=-1) - 1.0).abs().max())
        assert err_adv < 1e-4, f"trace_advantage mismatch in phase {k}: {err_adv}"
        assert err_sum < 1e-5, f"decoder attention does not sum to 1 in phase {k}: {err_sum}"

    return {
        "adv": adv,                           # (B, A_k)
        "q_values": q_vals,                   # (B, A_k)
        "costs": env.phase_costs[k].float(),         # (A_k,)
        "dec_attn": dec_attn_stack,           # (B, 2, 4, A_k, 76)
        "dec_qk": dec_qk_stack,               # (B, 2, 4, A_k, 76)
        "dec_bias": bias.float(),             # (B, 4, A_k, 76)
        "dec_eff_bias": eff_bias.float(),     # (B, 4, A_k, 73)
        "dec_ag_bias": ag_bias.float() if ag_bias is not None else None,
        "effect_relations": eff.float(),      # (B, A_k, 73, 5) [moved, lands, leaves, stays, dh]
        "effect_piece_norm": effect_piece_norm,  # (B, A_k, 73)
        "global_action_ids": env.phase_actions[k].cpu().numpy(),  # (A_k,)
    }


def compute_attention_rollout(enc_attn: torch.Tensor, residual_weight: float = 0.5) -> torch.Tensor:
    """Attention rollout across encoder layers: enc_attn (B, L, H, N, N) -> (B, N, N)."""
    # Average over heads per layer, blend with identity for residual stream, multiply across layers.
    a_mean = enc_attn.mean(dim=2)  # (B, L, N, N)
    n = a_mean.shape[-1]
    eye = torch.eye(n, dtype=a_mean.dtype, device=a_mean.device)[None, :, :]
    rollout = eye.expand(a_mean.shape[0], -1, -1).clone()
    for layer in range(a_mean.shape[1]):
        step = residual_weight * eye + (1.0 - residual_weight) * a_mean[:, layer]
        step = step / step.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        rollout = torch.matmul(step, rollout)
    return rollout


def group_attention_matrix(attn_ordered: np.ndarray, meta: TokenMetadata) -> np.ndarray:
    """Aggregate an ordered (..., 76, 76) attention matrix into (..., 6, 6) group-to-group mass.

    Entry [..., gi, gj] is the mean attention mass sent FROM query tokens in group gi
    TO ALL key tokens in group gj (so each row sums to 1.0).
    """
    lead = attn_ordered.shape[:-2]
    out = np.zeros(lead + (len(GROUP_ORDER), len(GROUP_ORDER)), dtype=np.float64)
    for gi, gq in enumerate(GROUP_ORDER):
        sq = meta.group_slices[gq]
        for gj, gk in enumerate(GROUP_ORDER):
            sk = meta.group_slices[gk]
            # Sum over key tokens in group gk (total mass received by gk), average over query tokens in gq.
            out[..., gi, gj] = attn_ordered[..., sq, sk].sum(axis=-1).mean(axis=-1)
    return out


def reorder_square(mat: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Permute the last two axes of ``mat`` according to ``order``."""
    return np.take(np.take(mat, order, axis=-2), order, axis=-1)


def reorder_last(mat: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Permute the last axis of ``mat`` according to ``order``."""
    return np.take(mat, order, axis=-1)
