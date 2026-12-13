"""One network over position tokens for many puzzles (docs/universal_network.md, section 3.3).

The network knows nothing about a particular puzzle: everything puzzle-specific comes in through a
``core.tokens.TorchPair``. Its inputs are three groups of tokens, each of any size:

1. **Positions** (D per puzzle): one token per coordinate. The goal is folded in: a token reads whether its content
   is correct, and the colour-match relation M(s) (content of p belongs at q) enters the attention bias.
2. **Generators** (G per puzzle, ``generators``): one token per turning region (Tangram 5, Maltese 3), with its
   order and what it turns; its relations to positions (inside its region, angle to its axis, distance off it) and
   to the other generators (angle between axes, whether they commute) enter the attention bias.
3. **Actions** (A_k per phase, ``dec_layers`` > 0): one token per allowed action, from its word over the generators,
   its static effect and its exact effect on this state (core.tokens.TorchPair.effect_relations).

* **Encoder.** A pre-norm transformer over [positions ; generators]: one shared attention, and a separate input layer
  and feed-forward per group (the multiway layout of BEiT-3). Its bias, per head, is a learned projection of the
  relations of each pair of groups, plus a learned weight times M(s).
* **Value.** V(s) = H(s) + r(s): H is the ladder potential (``core.whole.TorchBaseline``), and r comes from an
  attention-pooled summary of the position tokens.
* **Effect head.** For every action a of the state's phase:
  - e(s,a) = sum over the coordinates p it moves of (U h_p) * mu(a,p), where mu(a,p) = W phi(a,p) is a learned
    projection of the static descriptor of p and of where a sends it, computed as one channel-batched product;
  - with ``dec_layers`` = 0, e, the exact child features (Delta H, Delta correct, phase change, goal, cost) and the
    pooled state give the advantage A(s,a) through a small MLP (the network of docs/universal_network.md §6);
  - with ``dec_layers`` > 0 they start the action tokens instead, which then read the encoder's tokens through
    ``dec_layers`` cross-attention blocks. The bias of action a on position p is a learned projection of a's exact
    effect on p's content, and on generator g of a's use of g. Nothing reads the actions back, so one encoder pass
    serves every child.

  Then Q(s,a) = c(a) + H(child) + r(s) + A(s,a), the estimated cost of a and then solving.

Outputs are in units of the puzzle's mean action cost (``TorchPair.scale``), as in core/nnet.py, so a puzzle's
metric does not change the scale the weights work at.
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from core.tokens import (F_ACT, F_AG, F_DYN, F_EFF, F_GEN, F_GG, F_HOME, F_PG, F_PHI, F_REL, F_TOK, F_X, F_X_HOME,
                         TorchPair)


@dataclass
class TokenNetConfig:
    d: int = 192
    layers: int = 4
    heads: int = 8
    ff_mult: int = 4
    d_effect: int = 32
    hidden: int = 128
    home: bool = False        # also read the home distances (core/tokens.py): per token, and their change per child
    generators: bool = False  # group 2: generator tokens in the encoder
    dec_layers: int = 0       # group 3: cross-attention blocks of the action tokens (0 = the MLP advantage head)
    d_dec: int = 96           # width of the action tokens
    dec_heads: int = 4
    pieces: bool = False      # group 1 as piece tokens (core/pieces.py) instead of sticker tokens


# cuDNN's attention first: with an additive bias it is 2-3x faster than the memory-efficient kernel on this laptop's
# RTX 5070 Ti, and agrees with it to bf16 rounding (measured 2026-11-29). It cannot give the bias a gradient, so in
# training, where the bias is learned, the next backend runs.
_BACKENDS = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    with sdpa_kernel(_BACKENDS, set_priority=True):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))


class RMSNorm(nn.Module):
    """RMS normalisation in the input's dtype through PyTorch's fused kernel, with the float32 weight cast to it
    (``nn.RMSNorm`` falls back to a slow path when autocast gives it bf16 inputs and float32 weights). The fused
    kernel is 7.5x faster than the float32 arithmetic this used before, and differs from it by one bf16 rounding
    (measured 2026-11-29: 0.36 against 2.71 ms for 1,024 x 120 x 192)."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class FeedForward(nn.Module):
    def __init__(self, d: int, ff_mult: int) -> None:
        super().__init__()
        self.n2 = RMSNorm(d)
        self.ff1 = nn.Linear(d, ff_mult * d)
        self.ff2 = nn.Linear(ff_mult * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff2(F.gelu(self.ff1(self.n2(x))))


class Block(nn.Module):
    """Pre-norm self-attention with an additive bias, then a feed-forward layer. With ``groups`` = 2 the tokens after
    ``split`` (the generators) get a feed-forward of their own."""

    def __init__(self, d: int, heads: int, ff_mult: int, groups: int = 1) -> None:
        super().__init__()
        self.heads = heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        # the position group's feed-forward keeps the names of the single-group network, so its checkpoints load
        self.n2 = RMSNorm(d)
        self.ff1 = nn.Linear(d, ff_mult * d)
        self.ff2 = nn.Linear(ff_mult * d, d)
        self.ff_gen = FeedForward(d, ff_mult) if groups > 1 else None

    def forward(self, x: torch.Tensor, bias: torch.Tensor, split: int | None = None) -> torch.Tensor:
        b, p, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, p, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = attention(q, k, v, bias)
        x = x + self.o(a.transpose(1, 2).reshape(b, p, d))
        if self.ff_gen is None or split is None or split == p:
            return x + self.ff2(F.gelu(self.ff1(self.n2(x))))
        xs, xg = x[:, :split], x[:, split:]
        return torch.cat([xs + self.ff2(F.gelu(self.ff1(self.n2(xs)))), xg + self.ff_gen(xg)], 1)


class CrossBlock(nn.Module):
    """Action tokens (B, A, d_a) read the encoder's tokens (B, N, d) through biased attention, then a feed-forward."""

    def __init__(self, d_a: int, d_kv: int, heads: int, ff_mult: int) -> None:
        super().__init__()
        self.heads = heads
        self.n1 = RMSNorm(d_a)
        self.q = nn.Linear(d_a, d_a)
        self.kv = nn.Linear(d_kv, 2 * d_a)
        self.o = nn.Linear(d_a, d_a)
        self.ff = FeedForward(d_a, ff_mult)

    def forward(self, x: torch.Tensor, mem: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, a, d = x.shape
        n = mem.shape[1]
        h = self.heads
        q = self.q(self.n1(x)).view(b, a, h, d // h).transpose(1, 2)
        k, v = self.kv(mem).view(b, n, 2, h, d // h).permute(2, 0, 3, 1, 4)
        att = attention(q, k, v, bias)
        x = x + self.o(att.transpose(1, 2).reshape(b, a, d))
        return x + self.ff(x)


class TokenNet(nn.Module):
    def __init__(self, cfg: TokenNetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or TokenNetConfig()
        d = cfg.d
        # attention's fast kernels need a head width that is a multiple of 8; otherwise PyTorch silently falls back to
        # its float32 path (width 96 over 8 heads took 44 ms a step, over 4 heads 21 ms; measured 2026-11-29)
        for name, width, heads in (("d", d, cfg.heads), ("d_dec", cfg.d_dec, cfg.dec_heads)):
            if width % heads or (width // heads) % 8:
                raise ValueError(f"{name} = {width} over {heads} heads gives a head width of {width / heads:g}; it must be "
                                 f"a whole multiple of 8")
        from core.pieces import F_PDYN, F_PPHI, F_PTOK

        self.inp = nn.Linear(F_PTOK + F_PDYN if cfg.pieces else F_TOK + F_DYN + (F_HOME if cfg.home else 0), d)
        self.rel_bias = nn.Linear(F_REL, cfg.heads)
        self.match_bias = nn.Parameter(torch.zeros(cfg.heads))
        if cfg.generators:
            self.inp_gen = nn.Linear(F_GEN, d)
            self.pg_bias = nn.Linear(F_PG, cfg.heads)      # position reads generator
            self.gp_bias = nn.Linear(F_PG, cfg.heads)      # generator reads position
            self.gg_bias = nn.Linear(F_GG, cfg.heads)
        groups = 2 if cfg.generators else 1
        # without a decoder nothing reads the generator tokens after the last attention, so it has no generator FF
        self.blocks = nn.ModuleList([Block(d, cfg.heads, cfg.ff_mult,
                                           1 if i == cfg.layers - 1 and cfg.dec_layers == 0 else groups)
                                     for i in range(cfg.layers)])
        self.norm = RMSNorm(d)
        self.pool = nn.Linear(d, 1)
        self.v1 = nn.Linear(d, d)
        self.v2 = nn.Linear(d, 1)
        self.u = nn.Linear(d, cfg.d_effect, bias=False)
        self.mu = nn.Linear(F_PPHI if cfg.pieces else F_PHI, cfg.d_effect)
        f_x = F_X + (F_X_HOME if cfg.home else 0)
        if cfg.dec_layers > 0:
            da = cfg.d_dec
            self.act_in = nn.Linear(cfg.d_effect + f_x + F_ACT, da)
            self.act_pool = nn.Linear(d, da, bias=False)
            self.eff_bias = nn.Linear(F_EFF, cfg.dec_heads)
            if cfg.generators:
                self.ag_bias = nn.Linear(F_AG, cfg.dec_heads)
            self.dec = nn.ModuleList([CrossBlock(da, d, cfg.dec_heads, cfg.ff_mult) for _ in range(cfg.dec_layers)])
            self.dec_norm = RMSNorm(da)
            self.a_hid = nn.Linear(da, cfg.hidden)
        else:
            self.a_e = nn.Linear(cfg.d_effect, cfg.hidden)
            self.a_x = nn.Linear(f_x, cfg.hidden, bias=False)
            self.a_p = nn.Linear(d, cfg.hidden, bias=False)
        self.a_out = nn.Linear(cfg.hidden, 1)
        for last in (self.v2, self.a_out):              # start from H: r = 0 and A = 0
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def config(self) -> dict:
        return asdict(self.cfg)

    def encode(self, tp: TorchPair, vis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Visible states (B, D) uint8 -> encoder tokens h (B, D [+ G], d), the positions' first, pooled summary
        (B, d), and r (B,) in the puzzle's cost units."""
        dyn, match = tp.token_inputs(vis)
        if self.cfg.home and not self.cfg.pieces:     # piece tokens carry their home distances already
            dyn = torch.cat([dyn, tp.home_inputs(vis)], -1)
        b, n_pos = vis.shape[0], vis.shape[1]
        x = self.inp(torch.cat([tp.tok.expand(b, -1, -1), dyn], -1))
        ss = self.rel_bias(tp.rel).permute(2, 0, 1)                                  # (H, D, D)
        if self.cfg.generators:
            x = torch.cat([x, self.inp_gen(tp.gen).to(x.dtype).expand(b, -1, -1)], 1)
            top = torch.cat([ss, self.pg_bias(tp.pg).permute(2, 0, 1)], 2)           # (H, D, D + G)
            bottom = torch.cat([self.gp_bias(tp.pg.transpose(0, 1)).permute(2, 0, 1),
                                self.gg_bias(tp.gg).permute(2, 0, 1)], 2)            # (H, G, D + G)
            static = torch.cat([top, bottom], 1)
            m = F.pad(match.to(static.dtype), (0, x.shape[1] - n_pos, 0, x.shape[1] - n_pos))
        else:
            static, m = ss, match
        bias = static[None] + self.match_bias[None, :, None, None] * m[:, None]
        # once, not in every block: (B, heads, N, N) is the largest tensor here. Contiguous: the static part is a
        # permuted view, and the broadcast add follows its strides; attention with a mask whose last dimension is
        # not contiguous takes a slow path (the whole encoder ran 1.8x slower, measured 2026-11-29)
        bias = bias.to(x.dtype).contiguous()
        for blk in self.blocks:
            x = blk(x, bias, n_pos)
        h = self.norm(x)
        hp = h[:, :n_pos]
        w = torch.softmax(self.pool(hp).squeeze(-1).float(), dim=1)
        pooled = (w[..., None].to(h.dtype) * hp).sum(1)
        r = self.v2(F.gelu(self.v1(pooled))).squeeze(-1).float() * tp.scale
        return h, pooled, r

    def advantage(self, tp: TorchPair, k: int, h: torch.Tensor, pooled: torch.Tensor,
                  x: torch.Tensor, vis: torch.Tensor | None = None) -> torch.Tensor:
        """A(s,a) (B, A_k) for states in phase k, from ``encode``'s outputs and the exact child features x. The
        action decoder also needs the visible parents ``vis`` (B, D)."""
        n_pos = tp.D
        g = self.u(h[:, :n_pos])                                                  # (B, D, E)
        mu = self.mu(tp.phi[k].to(g.dtype)) * tp.moved[k][..., None].to(g.dtype)   # (A_k, D, E)
        e = torch.einsum("bpe,ape->bae", g, mu)                                   # (B, A_k, E)
        if self.cfg.dec_layers == 0:
            hid = F.gelu(self.a_e(e) + self.a_x(x.to(e.dtype)) + self.a_p(pooled)[:, None, :])
            return self.a_out(hid).squeeze(-1).float() * tp.scale
        b, a = e.shape[0], e.shape[1]
        static = tp.act[k][None].expand(b, -1, -1).to(e.dtype)
        z = self.act_in(torch.cat([e, x.to(e.dtype), static], -1)) + self.act_pool(pooled)[:, None, :]
        eff = tp.effect_relations(vis, k, dtype=z.dtype)                         # (B, A_k, D, F_EFF)
        bias = self.eff_bias(eff).permute(0, 3, 1, 2)                             # (B, H, A_k, D)
        del eff
        if self.cfg.generators:
            ag = self.ag_bias(tp.ag[k]).permute(2, 0, 1).to(bias.dtype)          # (H, A_k, G)
            bias = torch.cat([bias, ag[None].expand(b, -1, -1, -1)], 3)
        mem = h[:, :bias.shape[-1]]
        for blk in self.dec:
            z = blk(z, mem, bias)
        hid = F.gelu(self.a_hid(self.dec_norm(z)))
        return self.a_out(hid).squeeze(-1).float() * tp.scale


class TokenValue:
    """A ``TokenNet`` on one puzzle: its value V = H + r and its Q values, for training and for search."""

    def __init__(self, net: TokenNet, tp: TorchPair, baseline, amp: bool = True) -> None:
        self.net, self.tp, self.baseline = net, tp, baseline
        self.amp = amp and tp.device.type == "cuda"

    def _autocast(self):
        # A disabled CUDA autocast still queries the device, which fails on a machine without one.
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.amp else contextlib.nullcontext()

    def inputs(self, states: torch.Tensor):
        """What the network reads of paired states: the sticker view (``TorchPair``) and the visible states, or the
        piece view and the piece classes."""
        if self.net.cfg.pieces:
            return self.tp.pview, self.tp.piece_state(states)
        return self.tp, self.tp.visible(states)

    def potential(self, states: torch.Tensor) -> torch.Tensor:
        u = self.tp.unsolved(states)
        return self.baseline(u, self.tp.phase(unsolved=u))

    @torch.no_grad()
    def value(self, states: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        """V = H + r of paired states, at least 0 and exactly 0 at the goal."""
        was = self.net.training
        self.net.eval()
        out = []
        for s in range(0, states.shape[0], chunk):
            part = states[s:s + chunk]
            with self._autocast():
                _, _, r = self.net.encode(*self.inputs(part))
            v = (self.potential(part) + r).clamp_(min=0)
            out.append(torch.where(self.tp.tq.is_goal(part), torch.zeros_like(v), v))
        self.net.train(was)
        return torch.cat(out) if out else torch.empty(0, device=states.device)

    def q_values(self, parents: torch.Tensor, k: int, kids: torch.Tensor | None = None,
                 grad: bool = False, encoded: tuple | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Q(s,a) (n, A_k) and r(s) (n,) for parents in phase k; ``kids`` = ``step_all_phase(parents, k)``.
        A child at the goal gets exactly c(a). ``encoded`` = (view, vis, h, pooled, r) of the parents, when the
        caller has already run the encoder on them (training V and Q from one pass)."""
        tp = self.tp
        if kids is None:
            kids = tp.step_all_phase(parents, k)
        x, h_child = tp.child_features(parents, kids, k, self.baseline, home=self.net.cfg.home)
        view, vis = self.inputs(parents) if encoded is None else encoded[:2]
        with torch.set_grad_enabled(grad), self._autocast():
            h, pooled, r = self.net.encode(view, vis) if encoded is None else encoded[2:]
            a = self.net.advantage(view, k, h, pooled, x, vis)
        cost = tp.costs[k][None, :]
        q = cost + h_child + r[:, None] + a
        q = torch.maximum(q, cost)                       # a child's cost-to-go is never negative
        goal = tp.tq.is_goal(kids.reshape(-1, kids.shape[-1])).reshape(kids.shape[0], kids.shape[1])
        return torch.where(goal, cost.expand_as(q), q), r

    @torch.no_grad()
    def child_score(self, parents: torch.Tensor, k: int, kids: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """For ``core.whole.phased_beam_search``: the estimated cost-to-go of every child, Q(s,a) - c(a), from one
        forward pass of the parents. ``kids`` is (n * A_k, S + D), as the search makes them. Parents go through
        in chunks: a 4,096-state beam at once ran a 12 GB card out of memory with a 4.9 M-parameter network.
        The action decoder holds a (chunk, heads, A_k, D + G) bias, so its chunk shrinks with A_k."""
        was = self.net.training
        self.net.eval()
        n = parents.shape[0]
        if n == 0:
            return torch.empty(0, device=parents.device)
        if self.net.cfg.dec_layers > 0:
            chunk = max(32, min(chunk, (1 << 17) // max(kids.shape[0] // n, 1)))
        kids3 = kids.reshape(n, -1, kids.shape[-1])
        q = torch.cat([self.q_values(parents[i:i + chunk], k, kids3[i:i + chunk])[0] for i in range(0, n, chunk)])
        self.net.train(was)
        return (q - self.tp.costs[k][None, :]).reshape(-1)
