"""One network over position tokens for many puzzles (docs/universal_network.md, section 3.3).

The network knows nothing about a particular puzzle: everything puzzle-specific comes in through a ``TokenView`` (the
stickers of ``deeprubik.tokens.env`` or the pieces of ``deeprubik.tokens.pieces``). Its inputs are three groups of tokens, each of
any size:

1. **Positions** (D per puzzle): one token per coordinate. The goal is folded in: a token reads whether its content
   is correct, and the colour-match relation M(s) (content of p belongs at q) enters the attention bias.
2. **Generators** (G per puzzle, ``generators``): one token per turning region (Tangram 5, Maltese 3), with its
   order and what it turns; its relations to positions (inside its region, angle to its axis, distance off it) and
   to the other generators (angle between axes, whether they commute) enter the attention bias.
3. **Actions** (A_k per phase, ``dec_layers`` > 0): one token per allowed action, from its word over the generators,
   its static effect and its exact effect on this state (``effect_relations``).

* **Encoder.** A pre-norm transformer over [positions ; generators]: one shared attention, and a separate input layer
  and feed-forward per group (the multiway layout of BEiT-3). Its bias, per head, is a learned projection of the
  relations of each pair of groups, plus a learned weight times M(s).
* **Value.** V(s) = H(s) + r(s): H is the ladder potential (``deeprubik.whole.shaping.Baseline``), and r comes from an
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

Outputs are in units of the puzzle's mean action cost (``TokenView.scale``), as everywhere in the package, so a puzzle's
metric does not change the scale the weights work at.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from deeprubik.base.levers import lever
from deeprubik.factories import nnet_factory
from deeprubik.tokens.pieces import F_PDYN, F_PPHI, F_PTOK
from deeprubik.tokens.spec import F_DYN, F_EFF, F_HOME, F_PHI, F_REL, F_TOK, F_X, F_X_HOME
from deeprubik.tokens.structure import F_ACT, F_AG, F_GEN, F_GG, F_PG


class TokenView(Protocol):
    """What the network reads about one puzzle: its position tokens (D of them), generators (G) and the actions of phase k."""
    D: int
    scale: float                          # mean cost of an action: the unit of the outputs
    tok: torch.Tensor                     # (D, .) what is fixed about each token
    rel: torch.Tensor                     # (D, D, F_REL) relations of pairs
    gen: torch.Tensor                     # (G, F_GEN) generators, their relations to tokens and to each other
    pg: torch.Tensor
    gg: torch.Tensor
    phi: Sequence[torch.Tensor]           # per phase: (A_k, D, .) what each action does to each token
    moved: Sequence[torch.Tensor]         # (A_k, D) bool
    ag: Sequence[torch.Tensor]            # (A_k, G, F_AG) each action's word over the generators
    act: Sequence[torch.Tensor]           # (A_k, F_ACT)

    def token_inputs(self, shown: torch.Tensor, home: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Of states (B, D): what each token shows (B, D, .), with ``home`` also how far it is from home, and which tokens'
        content belongs where (B, D, D)."""

    def effect_relations(self, shown: torch.Tensor, k: int, dtype: torch.dtype) -> torch.Tensor:
        """(B, A_k, D, F_EFF): what each action of phase k does to each token of these states."""


@dataclass
class TokenNetConfig:
    """How large the token network is, and which groups of tokens it reads."""
    d: int = lever(192, "D", "width of a token")
    layers: int = lever(4, "L", "attention blocks of the encoder")
    heads: int = lever(8, "H", "attention heads; the width of one must be a multiple of 8")
    ff_mult: int = lever(4, "ff", "width of the feed-forward layers, in token widths")
    d_effect: int = lever(32, "de", "width of the learned description of what an action does to a token")
    hidden: int = lever(128, "hid", "width of the last layer of the advantage head")
    home: bool = lever(False, "home", "stickers also show how far they are from home, and children how that changed")
    generators: bool = lever(False, "gen", "a token per turning region, with its axis and what it turns")
    dec_layers: int = lever(0, "DL", "cross-attention blocks of the action tokens; 0 is a small MLP per action")
    d_dec: int = lever(96, "dd", "width of an action token")
    dec_heads: int = lever(4, "dh", "attention heads of the action tokens")
    pieces: bool = lever(False, "pc", "a token per piece slot instead of per sticker, so the network need not find out which "
                                      "stickers make a piece")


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


@nnet_factory.register("tokens", TokenNetConfig, "a transformer over the tokens of any puzzle, with a V and a Q output")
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

    def encode(self, view: TokenView, shown: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """States as the view shows them, (B, D) uint8 -> encoder tokens h (B, D [+ G], d), the positions' first, pooled summary
        (B, d), and r (B,) in the puzzle's cost units."""
        dyn, match = view.token_inputs(shown, home=self.cfg.home)
        b, n_pos = shown.shape[0], shown.shape[1]
        x = self.inp(torch.cat([view.tok.expand(b, -1, -1), dyn], -1))
        ss = self.rel_bias(view.rel).permute(2, 0, 1)                                  # (H, D, D)
        if self.cfg.generators:
            x = torch.cat([x, self.inp_gen(view.gen).to(x.dtype).expand(b, -1, -1)], 1)
            top = torch.cat([ss, self.pg_bias(view.pg).permute(2, 0, 1)], 2)           # (H, D, D + G)
            bottom = torch.cat([self.gp_bias(view.pg.transpose(0, 1)).permute(2, 0, 1),
                                self.gg_bias(view.gg).permute(2, 0, 1)], 2)            # (H, G, D + G)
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
        r = self.v2(F.gelu(self.v1(pooled))).squeeze(-1).float() * view.scale
        return h, pooled, r

    def advantage(self, view: TokenView, k: int, h: torch.Tensor, pooled: torch.Tensor,
                  x: torch.Tensor, shown: torch.Tensor | None = None) -> torch.Tensor:
        """A(s,a) (B, A_k) for states in phase k, from ``encode``'s outputs and the exact child features x. The
        action decoder also needs the parents as they are ``shown`` (B, D)."""
        n_pos = view.D
        g = self.u(h[:, :n_pos])                                                  # (B, D, E)
        mu = self.mu(view.phi[k].to(g.dtype)) * view.moved[k][..., None].to(g.dtype)   # (A_k, D, E)
        e = torch.einsum("bpe,ape->bae", g, mu)                                   # (B, A_k, E)
        if self.cfg.dec_layers == 0:
            hid = F.gelu(self.a_e(e) + self.a_x(x.to(e.dtype)) + self.a_p(pooled)[:, None, :])
            return self.a_out(hid).squeeze(-1).float() * view.scale
        b = e.shape[0]
        static = view.act[k][None].expand(b, -1, -1).to(e.dtype)
        z = self.act_in(torch.cat([e, x.to(e.dtype), static], -1)) + self.act_pool(pooled)[:, None, :]
        eff = view.effect_relations(shown, k, dtype=z.dtype)                         # (B, A_k, D, F_EFF)
        bias = self.eff_bias(eff).permute(0, 3, 1, 2)                             # (B, H, A_k, D)
        del eff
        if self.cfg.generators:
            ag = self.ag_bias(view.ag[k]).permute(2, 0, 1).to(bias.dtype)          # (H, A_k, G)
            bias = torch.cat([bias, ag[None].expand(b, -1, -1, -1)], 3)
        mem = h[:, :bias.shape[-1]]
        for blk in self.dec:
            z = blk(z, mem, bias)
        hid = F.gelu(self.a_hid(self.dec_norm(z)))
        return self.a_out(hid).squeeze(-1).float() * view.scale
