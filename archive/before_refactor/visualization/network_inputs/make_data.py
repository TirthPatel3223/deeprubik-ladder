"""Extract the real inputs, internals and outputs of the Maltese V network and its Q network for a demo set of states,
plus what Level 1, 2 and 3 would add. Writes one JSON file for the visualization site.

    python extract.py <out.json>
"""
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from core.acceptance import AcceptanceConfig, deep_scrambles
from core.ladder import Ladder
from core.perm_model import build_point_model
from core.pieces import PIECE_DYNAMIC_FEATURES, PIECE_TOKEN_FEATURES, F_PTOK, build_piece_spec, _point_dest
from core.structure import analyse
from core.token_net import TokenNet, TokenNetConfig, TokenValue
from core.tokens import (ACT_FEATURES, ACT_GEN_FEATURES, CHILD_FEATURES, DIST_CAP, EFFECT_FEATURES, GEN_FEATURES,
                         GEN_GEN_FEATURES, POS_GEN_FEATURES, RELATION_FEATURES, TorchPair, build_token_spec,
                         generator_families, geometry_for)
from core.whole import PhaseSampler, TorchBaseline, WholePuzzle, WholeValue
from puzzles.registry import get_puzzle

OUT = Path(sys.argv[1])
torch.manual_seed(0)
rng = np.random.default_rng(20261215)
t0 = time.time()


def r2(a, nd=3):
    """Round floats for JSON; inf/nan -> None."""
    a = np.asarray(a, dtype=float)
    out = np.round(a, nd)
    lst = out.tolist()

    def fix(v):
        if isinstance(v, list):
            return [fix(x) for x in v]
        return None if (v is None or not math.isfinite(v)) else (int(v) if float(v).is_integer() else v)
    return fix(lst)


# -- the puzzle, its ladder, tokens -------------------------------------------------------------------------------
entry = get_puzzle("maltese")
puzzle = entry.build()
model = build_point_model(puzzle)
ladder = Ladder(model, analyse(model), entry.ladders()["learned"], mitm_radius=7, log=lambda m: None)
ladder.build(cache_dir=entry.cache_dir("learned", 7))
wp = WholePuzzle(ladder, mask="rung")
frames, empty, axes = geometry_for(entry.name)
spec = build_token_spec(wp, frames, empty, name=entry.name, axes=axes)
pspec = build_piece_spec(wp, frames, axes)
tp = TorchPair(wp, spec, "cpu", pieces=pspec)
view = tp.pview
S, D, T, K = tp.n_slots, tp.D, tp.T, tp.K
names = model.move_names
phase_names = [p.name for p in wp.phases]
print("built", round(time.time() - t0, 1), "s", flush=True)

# baseline H, as the student was trained with it
cfg = WholeValue.read_config("data/whole/maltese/distil_2000x4.best.pt")
baseline = TorchBaseline(cfg.baseline, cfg.rung_costs, tp.tw, cfg.mixed_unsolved)

# networks
def load_net(tag):
    s = torch.load(f"data/universal/probe/maltese/{tag}.pt", map_location="cpu", weights_only=False)
    net = TokenNet(TokenNetConfig(**s["config"]))
    net.load_state_dict(s["net"])
    net.eval()
    return net, s

vnet, vsaved = load_net("pieces_vonly_192x4_382min_w1024")
qnet, qsaved = load_net("qhead_self_192x4_120min")
vval = TokenValue(vnet, tp, baseline, amp=False)
qval = TokenValue(qnet, tp, baseline, amp=False)
n_params = lambda n: int(sum(p.numel() for p in n.parameters()))

# teacher (the ladder's own value), if it loads
teacher = None
try:
    from core.ladder_teacher import LadderTeacher
    rec = json.loads(Path("data/whole/maltese/distil_2000x4.train.json").read_text())
    from core.whole import TorchWhole
    tdev = "cuda" if torch.cuda.is_available() else "cpu"
    tw_t = TorchWhole(wp, tdev)
    t_sampler = PhaseSampler(tw_t, cfg, lambda m: None)
    lt = LadderTeacher(ladder, tw_t, t_sampler, log=lambda m: None)
    lt.set_mixed(rec["teacher"]["mixed"])
    teacher = lambda st: lt.value(st[:, :S].to(tdev)).float().cpu()
    print("teacher ok", flush=True)
except Exception as e:  # noqa: BLE001
    print("teacher not available:", repr(e), flush=True)


def word_str(w):
    out, i = [], 0
    w = list(w)
    while i < len(w):
        j = i
        while j < len(w) and w[j] == w[i]:
            j += 1
        n = j - i
        out.append(names[w[i]] + (str(n) if n > 1 else ""))
        i = j
    return " ".join(out)


# -- tokens: who is who -----------------------------------------------------------------------------------------
features = [ladder.structure.feature(o, "full") for o in range(len(ladder.structure.orbits))]
kind_names = ["corner", "ring piece", "gear colour", "gear rotation"]
f6 = np.asarray(frames, dtype=float)[model.coord]
tokens = []
for o, f in enumerate(features):
    for b in range(f.n_slots):
        pts = f.orbit.pieces[b]
        tokens.append(dict(orbit=o, kind=kind_names[o], slot=int(b), xyz=r2(f6[pts, :3].mean(0), 3),
                           classes=int(pspec.radix[len(tokens)]), goal=int(pspec.goal[len(tokens)])))
glued = pspec.rel[..., 1] > 0
for i, t in enumerate(tokens):
    t["glued"] = [int(j) for j in np.flatnonzero(glued[i])]
    t["lookalikes"] = int(round(pspec.tok[i, 3] * np.bincount(pspec.orbit)[pspec.orbit[i]]))

family, amount, order, canon = generator_families(model.gens)
gen_names = [names[c] for c in canon]

# -- static inputs ---------------------------------------------------------------------------------------------
static = dict(
    tok=r2(pspec.tok, 3),
    rel=[r2(pspec.rel[..., f], 2) for f in range(pspec.rel.shape[-1])],
    gen=r2(pspec.gen, 3), pg=r2(pspec.pg, 3), gg=r2(pspec.gg, 3),
)

# the learned static attention bias of the V network (8 heads, 76 x 76) and its colour-match weight
with torch.no_grad():
    ss = vnet.rel_bias(view.rel).permute(2, 0, 1)
    top = torch.cat([ss, vnet.pg_bias(view.pg).permute(2, 0, 1)], 2)
    bottom = torch.cat([vnet.gp_bias(view.pg.transpose(0, 1)).permute(2, 0, 1), vnet.gg_bias(view.gg).permute(2, 0, 1)], 2)
    sbias = torch.cat([top, bottom], 1)                       # (8, 76, 76)
static["bias"] = [r2(sbias[h].numpy(), 2) for h in range(sbias.shape[0])]
static["match_bias"] = r2(vnet.match_bias.detach().numpy(), 3)
P = lambda t: t.detach().numpy()
static["w"] = dict(
    inp_w=r2(P(vnet.inp.weight), 4), inp_b=r2(P(vnet.inp.bias), 4),
    inp_gen_w=r2(P(vnet.inp_gen.weight), 4), inp_gen_b=r2(P(vnet.inp_gen.bias), 4),
    rel_w=r2(P(vnet.rel_bias.weight), 3), rel_b=r2(P(vnet.rel_bias.bias), 3),
    pg_w=r2(P(vnet.pg_bias.weight), 3), gp_w=r2(P(vnet.gp_bias.weight), 3), gg_w=r2(P(vnet.gg_bias.weight), 3),
    eff_w=r2(P(qnet.eff_bias.weight), 3), ag_w=r2(P(qnet.ag_bias.weight), 3))

# -- demo states -------------------------------------------------------------------------------------------------
goal = tp.tq.goal_batch(1)
def step(st, a):
    return tp.tq.step(st, torch.tensor([a]))

demo = []
demo.append(("solved", "Solved", "The goal state. Every token is correct.", goal.clone(), ""))
u_id = 0
demo.append(("one-turn", "After one turn: U", "One quarter turn of the U face from solved.", step(goal, u_id), "U"))
d, moves = list(deep_scrambles(AcceptanceConfig(n_states=1, seed=1), puzzle.num_moves))[0]
vis0 = puzzle.apply_word(puzzle.goal, moves)
st = tp.pair_from_visible(vis0)[None]
demo.append(("deep", "Deep scramble", f"Test state 1 of the 16 deep scrambles (seed 1): {len(moves)} random quarter turns.",
             st, word_str(moves[:12]) + " …"))
mixw = list(cfg.mix_walks)
for k in range(1, K):
    for attempt in range(20):
        st = goal.clone()
        for j in range(K - 1, k - 1, -1):
            ids = tp.ids[j].numpy()
            for _ in range(int(mixw[j])):
                st = step(st, int(rng.choice(ids)))
        if int(tp.phase(st)[0]) == k:
            break
    lbl = {1: "Rung 2 to do: gear parity", 2: "Rung 3 to do: gear rotation", 3: "Rung 4 to do: gear colour",
           4: "Rung 5 to do: ring"}[k]
    demo.append((f"rung{k + 1}", lbl,
                 f"Rungs 1 to {k} solved, the rest scrambled by random walks with the later rungs' own actions "
                 f"({', '.join(str(mixw[j]) + ' ' + phase_names[j] for j in range(K - 1, k - 1, -1))}).", st, ""))
print("states", [int(tp.phase(s)[0]) for *_x, s, _w in demo], flush=True)

# -- Level 1: distances under each rung's own actions ------------------------------------------------------------
pdest = _point_dest(model)                                         # (6, n)
n_pts = model.n
words = wp.actions.words
costs = wp.actions.costs.astype(float)
adest = np.empty((len(words), n_pts), dtype=np.int64)
for a, w in enumerate(words):
    dcur = np.arange(n_pts)
    for m in w:
        dcur = pdest[m][dcur]
    adest[a] = dcur

slot_of_point = np.full(n_pts, -1)
base = np.concatenate([[0], np.cumsum([f.n_slots for f in features])])[:-1]
for o, f in enumerate(features):
    slot_of_point[f.orbit.points] = base[o] + f.orbit.slot_of[f.orbit.points]
ref = np.concatenate([f.orbit.ref_pos for f in features])
sdest_all = slot_of_point[adest[:, ref]]                          # (A, T)
assert np.array_equal(sdest_all, pspec.dest), "slot destinations disagree with the piece spec"


def graph_dist(dest_rows, weights, n):
    rows, cols, vals = [], [], []
    for drow, wgt in zip(dest_rows, weights):
        mv = drow != np.arange(n)
        rows.append(np.flatnonzero(mv)); cols.append(drow[mv]); vals.append(np.full(mv.sum(), wgt))
    rows, cols, vals = map(np.concatenate, (rows, cols, vals))
    # keep the cheapest of parallel edges
    key = rows * n + cols
    order_ = np.lexsort((vals, key))
    key, rows, cols, vals = key[order_], rows[order_], cols[order_], vals[order_]
    first = np.r_[True, key[1:] != key[:-1]]
    g = csr_matrix((vals[first], (rows[first], cols[first])), shape=(n, n))
    return dijkstra(g, directed=True)


def home_table(dist_pt):
    """pieces.py's home distance, with a given point distance: (T, C) best distance to a solved-looking slot."""
    c_max = pspec.home.shape[1]
    home = np.full((T, c_max), np.inf)
    for o, f in enumerate(features):
        orb = f.orbit
        k_ = orb.k
        solved = [tuple(orb.pattern[q, orb.pieces[q, 0]].tolist()) for q in range(orb.n_pieces)]
        for b in range(orb.n_pieces):
            for cls in range(int(f.radix[b])):
                xs = np.flatnonzero(f.table[b] == cls)
                if xs.size == 0:
                    continue
                labels = orb.arrangement[b, int(xs[0])]
                best = np.inf
                for q in range(orb.n_pieces):
                    rq = int(orb.pieces[q, 0])
                    for tt in range(k_):
                        z = int(labels[tt])
                        if orb.arrangement[q, z, 0] < 0 or tuple(orb.pattern[q, z].tolist()) != solved[q]:
                            continue
                        best = min(best, dist_pt[orb.pieces[b, tt], rq])
                home[base[o] + b, cls] = best
    return home


ids_k = [tp.ids[k].numpy() for k in range(K)]
dist_prim_pts = graph_dist(pdest, np.ones(6), n_pts)
home_prim = home_table(dist_prim_pts)
check = np.where(np.isinf(home_prim), DIST_CAP, home_prim).astype(int)
mism = int((np.minimum(check, DIST_CAP) != np.minimum(pspec.home, DIST_CAP))[pspec.home < DIST_CAP].sum())
print("primitive home table mismatches vs pieces.py:", mism, flush=True)
sdist_prim = graph_dist(pspec.dest[:6], np.ones(6), T)

level1 = dict(phase=[])
home_rung = []
for k in range(K):
    ids = ids_k[k]
    dist_k = graph_dist(adest[ids], costs[ids], n_pts)
    hk = home_table(dist_k)
    home_rung.append(hk)
    sd = graph_dist(pspec.dest[ids], costs[ids], T)
    mv = pspec.moved[ids]                                            # (A_k, T)
    share = mv.mean(0)
    cmin = np.where(mv, costs[ids][:, None], np.inf).min(0)
    level1["phase"].append(dict(name=phase_names[k], mean_cost=round(float(costs[ids].mean()), 3),
                                sdist=r2(sd, 1), mobility=r2(share, 3), min_cost=r2(cmin, 0)))
level1["sdist_prim"] = r2(sdist_prim, 0)
print("level 1 done", round(time.time() - t0, 1), "s", flush=True)

# -- Level 2: what each action is, as the summary tokens would read it ---------------------------------------
orbit = pspec.orbit
lut_dest = pspec.lut_dest
ident = np.arange(pspec.home.shape[1])
desc = []
for a in range(len(words)):
    dst = pspec.dest[a]
    mv = pspec.moved[a]
    per_orbit = [int(mv[orbit == o].sum()) for o in range(4)]
    seen = np.zeros(T, dtype=bool)
    cyc = {2: 0, 3: 0, 4: 0}
    twists = 0
    for b in range(T):
        if seen[b] or not mv[b]:
            continue
        if dst[b] == b:
            twists += 1
            seen[b] = True
            continue
        n_, x = 0, b
        while not seen[x]:
            seen[x] = True
            x = dst[x]
            n_ += 1
        cyc[min(n_, 4)] += 1
    desc.append([int(costs[a]), len(words[a]), *per_orbit, cyc[2], cyc[3], cyc[4], twists])
level2 = dict(columns=["cost", "length", "moved corners", "moved ring", "moved gear colours", "moved gear rotations",
                       "2-cycles", "3-cycles", "longer cycles", "turned in place"],
              phase_actions=[ids.tolist() for ids in ids_k],
              words=[word_str(w) for w in words], desc=desc, act=r2(pspec.act, 3))

# -- per state: inputs, internals, outputs ------------------------------------------------------------------------
def encode_internals(net, states, attn_layers):
    vis = tp.piece_state(states)
    dyn, match = view.token_inputs(vis)
    b = vis.shape[0]
    x_in = torch.cat([view.tok.expand(b, -1, -1), dyn], -1)          # (B, 73, 17) the 17 numbers per token
    x = net.inp(x_in)
    x = torch.cat([x, net.inp_gen(view.gen).expand(b, -1, -1)], 1)
    m = F.pad(match.float(), (0, 3, 0, 3))
    ss_ = net.rel_bias(view.rel).permute(2, 0, 1)
    top_ = torch.cat([ss_, net.pg_bias(view.pg).permute(2, 0, 1)], 2)
    bot_ = torch.cat([net.gp_bias(view.pg.transpose(0, 1)).permute(2, 0, 1), net.gg_bias(view.gg).permute(2, 0, 1)], 2)
    bias = torch.cat([top_, bot_], 1)[None] + net.match_bias[None, :, None, None] * m[:, None]
    x0 = x.clone()
    att_out = []
    norms = [x.norm(dim=-1)]
    for li, blk in enumerate(net.blocks):
        if li in attn_layers:
            bb, p, dd = x.shape
            q, kk, _v = blk.qkv(blk.n1(x)).view(bb, p, 3, blk.heads, dd // blk.heads).permute(2, 0, 3, 1, 4)
            att = torch.softmax(q @ kk.transpose(-1, -2) / math.sqrt(dd // blk.heads) + bias, -1)
            att_out.append(att.mean(1)[0])
        x = blk(x, bias, T)
        norms.append(x.norm(dim=-1))
    h = net.norm(x)
    hp = h[:, :T]
    w = torch.softmax(net.pool(hp).squeeze(-1).float(), dim=1)
    pooled = (w[..., None] * hp).sum(1)
    r = net.v2(F.gelu(net.v1(pooled))).squeeze(-1) * view.scale
    return dict(x_in=x_in, dyn=dyn, match=match, x0=x0, h=h, w=w, pooled=pooled, r=r, att=att_out,
                norms=torch.stack(norms, 0)[:, 0])


states_out = []
with torch.no_grad():
    for key, label, note, st, wtxt in demo:
        ph = int(tp.phase(st)[0])
        u = tp.unsolved(st)
        H = float(baseline(u, tp.phase(st))[0])
        full_attn = key in ("deep", "rung5")
        it = encode_internals(vnet, st, attn_layers=range(4) if full_attn else [3])
        V_net = float(vval.value(st)[0])
        r_val = float(it["r"][0])
        assert abs((max(H + r_val, 0) if ph < K else 0) - V_net) < 1e-3, (H, r_val, V_net)
        vt = float(teacher(st)[0]) if teacher is not None else None
        row = st[0].numpy()
        match = it["match"][0].numpy()
        rec_ = dict(key=key, label=label, note=note, word=wtxt, phase=ph,
                    phase_name=phase_names[ph] if ph < K else "solved",
                    row=dict(S=row[:S].tolist(), D=row[S:S + D].tolist(), T=row[S + D:].tolist()),
                    unsolved=u[0].tolist(), dyn=r2(it["dyn"][0].numpy(), 3),
                    match=[[int(b), [int(q) for q in np.flatnonzero(match[b])]] for b in range(T)],
                    H=round(H, 3), r=round(r_val, 3), V=round(V_net, 3), VT=None if vt is None else round(vt, 3),
                    H_parts=dict(weight=round(float(baseline.w_ext[ph]), 3), current=int(u[0, ph]) if ph < K else 0,
                                 tail=round(float(baseline.tail_ext[ph]), 3)),
                    pool=r2(it["w"][0].numpy(), 4), pooled=r2(it["pooled"][0].numpy(), 3),
                    norms=r2(it["norms"].numpy(), 2),
                    att_last=r2(it["att"][-1].numpy(), 3))
        if full_attn:
            rec_["att_layers"] = [r2(a.numpy(), 3) for a in it["att"]]
            rec_["x0"] = r2(it["x0"][0].numpy(), 2)
            rec_["h"] = r2(it["h"][0].numpy(), 2)
        # Level 1 for this state: home distances under single turns and under the current rung's actions
        if ph < K:
            cls = row[S + D:].astype(int)
            hp = pspec.home[np.arange(T), cls].astype(float)
            hp[hp >= DIST_CAP] = np.inf
            hr = home_rung[ph][np.arange(T), cls]
            rec_["level1"] = dict(home_prim=r2(hp, 0), home_rung=r2(hr, 1),
                                  home_rung_actions=r2(hr / float(costs[ids_k[ph]].mean()), 2))
        # The Q network on this state's phase
        if ph < K:
            k = ph
            kids = tp.step_all_phase(st, k)                               # (1, A_k, row)
            q, r_q = qval.q_values(st, k, kids)
            x_ch, h_ch = tp.child_features(st, kids, k, baseline)
            itq = encode_internals(qnet, st, attn_layers=[])
            hq = itq["h"]
            g = qnet.u(hq[:, :T])
            mu = qnet.mu(view.phi[k].float()) * view.moved[k][..., None].float()
            e = torch.einsum("bpe,ape->bae", g, mu)
            stat = view.act[k][None].float()
            z0 = qnet.act_in(torch.cat([e, x_ch.float(), stat], -1)) + qnet.act_pool(itq["pooled"])[:, None, :]
            A = qnet.advantage(view, k, hq, itq["pooled"], x_ch, tp.piece_state(st))
            kids_flat = kids.reshape(-1, kids.shape[-1])
            v_child = vval.value(kids_flat)
            vt_child = teacher(kids_flat) if teacher is not None else None
            costs_k = tp.costs[k].float()
            gid = ids_k[k]
            order_q = torch.argsort(q[0]).numpy()
            order_v = torch.argsort(costs_k + v_child).numpy()
            pick = list(dict.fromkeys(list(order_q[:12]) + list(order_v[:12])))
            eff = view.effect_relations(tp.piece_state(st), k)[0]          # (A_k, T, 5)
            detail = []
            for j in pick:
                mvj = np.flatnonzero(view.moved[k][j].numpy())
                detail.append(dict(
                    j=int(j), e=r2(e[0, j].numpy(), 3), z0=r2(z0[0, j].numpy(), 3),
                    tokens=[[int(b), int(pspec.dest[gid[j], b]), r2(eff[j, b].numpy(), 2)] for b in mvj],
                    phi=[[int(b), r2(view.phi[k][j, b].float().numpy(), 2)] for b in mvj[:24]],
                    ag=r2(view.ag[k][j].numpy(), 3)))
            soft = {}
            for tau in (0.5, 2.0, 8.0):
                qq = q[0].double()
                soft[str(tau)] = round(float(-tau * torch.logsumexp(-qq / tau, 0)), 3)
            rec_["q"] = dict(
                k=k, n=int(len(gid)), r=round(float(r_q[0]), 3),
                actions=dict(
                    gid=gid.tolist(), cost=r2(costs_k.numpy(), 0), x=r2(x_ch[0].numpy(), 3), h_child=r2(h_ch[0].numpy(), 2),
                    A=r2(A[0].numpy(), 3), Q=r2(q[0].numpy(), 2), v_child=r2(v_child.numpy(), 2),
                    vt_child=None if vt_child is None else r2(vt_child.numpy(), 2)),
                detail=detail, order_q=[int(i) for i in order_q[:40]], order_v=[int(i) for i in order_v[:40]],
                softmin=soft, min_q=round(float(q[0].min()), 3),
                min_v=round(float((costs_k + v_child).min()), 3))
        states_out.append(rec_)
        print("state", key, "phase", ph, "H", round(H, 2), "r", round(r_val, 2), "V", round(V_net, 2), "VT", vt,
              round(time.time() - t0, 1), "s", flush=True)

meta = dict(
    puzzle="Maltese Gear Cube", moves=list(names), gen_names=gen_names,
    S=S, D=D, T=T, G=len(gen_names), K=K, scale=round(tp.scale, 4),
    phases=[dict(name=phase_names[k], actions=int(len(ids_k[k])), slots=list(tp.ranges[k]),
                 rung_cost=round(float(cfg.rung_costs[k]), 3), mixed_unsolved=round(float(cfg.mixed_unsolved[k]), 4),
                 weight=round(float(baseline.w_ext[k]), 3), tail=round(float(baseline.tail_ext[k]), 3),
                 mean_cost=round(float(costs[ids_k[k]].mean()), 3)) for k in range(K)],
    feat=dict(tok=list(PIECE_TOKEN_FEATURES), dyn=list(PIECE_DYNAMIC_FEATURES), rel=list(RELATION_FEATURES),
              gen=list(GEN_FEATURES), pg=list(POS_GEN_FEATURES), gg=list(GEN_GEN_FEATURES), act=list(ACT_FEATURES),
              ag=list(ACT_GEN_FEATURES), eff=list(EFFECT_FEATURES), child=list(CHILD_FEATURES),
              phi=[f"slot: {n}" for n in PIECE_TOKEN_FEATURES] + [f"destination: {n}" for n in PIECE_TOKEN_FEATURES]
              + [f"slot to destination: {n}" for n in RELATION_FEATURES]
              + ["destination is a solved-look home", "cost / mean cost", "primitive", "moved"]),
    vnet=dict(tag="pieces_vonly_192x4_382min_w1024", config=vsaved["config"], steps=vsaved.get("steps"),
              params=n_params(vnet)),
    qnet=dict(tag="qhead_self_192x4_120min", config=qsaved["config"], steps=qsaved.get("steps"), params=n_params(qnet)),
    visible=dict(orbit=spec.orbit.tolist(), counter=spec.counter.astype(int).tolist(), goal=spec.goal.tolist()),
    teacher=teacher is not None,
)
data = dict(meta=meta, tokens=tokens, static=static, states=states_out, level1=level1, level2=level2)
OUT.write_text(json.dumps(data, separators=(",", ":")))
print("wrote", OUT, round(OUT.stat().st_size / 1e6, 2), "MB in", round(time.time() - t0, 1), "s")
