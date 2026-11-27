"""One network over position tokens for many puzzles (docs/universal_network.md, section 3.3).

The network knows nothing about a particular puzzle: everything puzzle-specific comes in through a
``core.tokens.TorchPair``.

* **Trunk.** A pre-norm transformer over the D tokens of a state. Its attention bias, per head, is a learned
  projection of the static pair relations plus a learned weight times the colour-match relation M(s).
* **Value.** V(s) = H(s) + r(s): H is the ladder potential (``core.whole.TorchBaseline``), and r comes from an
  attention-pooled summary of the tokens.
* **Effect head.** For every action a of the state's phase:
  - e(s,a) = sum over the coordinates p it moves of (U h_p) * mu(a,p), where mu(a,p) = W phi(a,p) is a learned
    projection of the static descriptor of p and of where a sends it;
  - computed for all actions at once, as one channel-batched product against the per-puzzle tensor;
  - e, the exact child features (Delta H, Delta correct, phase change, goal, cost) and the pooled state give
    the advantage A(s,a) through a small MLP.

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

from core.tokens import F_DYN, F_PHI, F_REL, F_TOK, F_X, TorchPair


@dataclass
class TokenNetConfig:
    d: int = 192
    layers: int = 4
    heads: int = 8
    ff_mult: int = 4
    d_effect: int = 32
    hidden: int = 128


class RMSNorm(nn.Module):
    """RMS normalisation computed in float32 and returned in the input's dtype (``nn.RMSNorm`` falls back to a slow
    path when autocast gives it bf16 inputs and float32 weights)."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


class Block(nn.Module):
    """Pre-norm self-attention with an additive bias, then a feed-forward layer."""

    def __init__(self, d: int, heads: int, ff_mult: int) -> None:
        super().__init__()
        self.heads = heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = RMSNorm(d)
        self.ff1 = nn.Linear(d, ff_mult * d)
        self.ff2 = nn.Linear(ff_mult * d, d)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, p, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, p, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.o(a.transpose(1, 2).reshape(b, p, d))
        return x + self.ff2(F.gelu(self.ff1(self.n2(x))))


class TokenNet(nn.Module):
    def __init__(self, cfg: TokenNetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or TokenNetConfig()
        d = cfg.d
        self.inp = nn.Linear(F_TOK + F_DYN, d)
        self.rel_bias = nn.Linear(F_REL, cfg.heads)
        self.match_bias = nn.Parameter(torch.zeros(cfg.heads))
        self.blocks = nn.ModuleList([Block(d, cfg.heads, cfg.ff_mult) for _ in range(cfg.layers)])
        self.norm = RMSNorm(d)
        self.pool = nn.Linear(d, 1)
        self.v1 = nn.Linear(d, d)
        self.v2 = nn.Linear(d, 1)
        self.u = nn.Linear(d, cfg.d_effect, bias=False)
        self.mu = nn.Linear(F_PHI, cfg.d_effect)
        self.a_e = nn.Linear(cfg.d_effect, cfg.hidden)
        self.a_x = nn.Linear(F_X, cfg.hidden, bias=False)
        self.a_p = nn.Linear(d, cfg.hidden, bias=False)
        self.a_out = nn.Linear(cfg.hidden, 1)
        for last in (self.v2, self.a_out):              # start from H: r = 0 and A = 0
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def config(self) -> dict:
        return asdict(self.cfg)

    def encode(self, tp: TorchPair, vis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Visible states (B, D) uint8 -> token embeddings h (B, D, d), pooled summary (B, d), and r (B,) in the
        puzzle's cost units."""
        dyn, match = tp.token_inputs(vis)
        b = vis.shape[0]
        x = self.inp(torch.cat([tp.tok.expand(b, -1, -1), dyn], -1))
        bias = self.rel_bias(tp.rel).permute(2, 0, 1)[None] + self.match_bias[None, :, None, None] * match[:, None]
        bias = bias.to(x.dtype)       # once, not in every block: (B, heads, D, D) is the largest tensor here
        for blk in self.blocks:
            x = blk(x, bias)
        h = self.norm(x)
        w = torch.softmax(self.pool(h).squeeze(-1).float(), dim=1)
        pooled = (w[..., None].to(h.dtype) * h).sum(1)
        r = self.v2(F.gelu(self.v1(pooled))).squeeze(-1).float() * tp.scale
        return h, pooled, r

    def advantage(self, tp: TorchPair, k: int, h: torch.Tensor, pooled: torch.Tensor,
                  x: torch.Tensor) -> torch.Tensor:
        """A(s,a) (B, A_k) for states in phase k, from ``encode``'s outputs and the exact child features x."""
        g = self.u(h)                                                             # (B, D, E)
        mu = self.mu(tp.phi[k].to(g.dtype)) * tp.moved[k][..., None].to(g.dtype)   # (A_k, D, E)
        e = torch.einsum("bpe,ape->bae", g, mu)                                   # (B, A_k, E)
        hid = F.gelu(self.a_e(e) + self.a_x(x.to(e.dtype)) + self.a_p(pooled)[:, None, :])
        return self.a_out(hid).squeeze(-1).float() * tp.scale


class TokenValue:
    """A ``TokenNet`` on one puzzle: its value V = H + r and its Q values, for training and for search."""

    def __init__(self, net: TokenNet, tp: TorchPair, baseline, amp: bool = True) -> None:
        self.net, self.tp, self.baseline = net, tp, baseline
        self.amp = amp and tp.device.type == "cuda"

    def _autocast(self):
        # A disabled CUDA autocast still queries the device, which fails on a machine without one.
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.amp else contextlib.nullcontext()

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
                _, _, r = self.net.encode(self.tp, self.tp.visible(part))
            v = (self.potential(part) + r).clamp_(min=0)
            out.append(torch.where(self.tp.tq.is_goal(part), torch.zeros_like(v), v))
        self.net.train(was)
        return torch.cat(out) if out else torch.empty(0, device=states.device)

    def q_values(self, parents: torch.Tensor, k: int, kids: torch.Tensor | None = None,
                 grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Q(s,a) (n, A_k) and r(s) (n,) for parents in phase k; ``kids`` = ``step_all_phase(parents, k)``.
        A child at the goal gets exactly c(a)."""
        tp = self.tp
        if kids is None:
            kids = tp.step_all_phase(parents, k)
        x, h_child = tp.child_features(parents, kids, k, self.baseline)
        with torch.set_grad_enabled(grad), self._autocast():
            h, pooled, r = self.net.encode(tp, tp.visible(parents))
            a = self.net.advantage(tp, k, h, pooled, x)
        cost = tp.costs[k][None, :]
        q = cost + h_child + r[:, None] + a
        q = torch.maximum(q, cost)                       # a child's cost-to-go is never negative
        goal = tp.tq.is_goal(kids.reshape(-1, kids.shape[-1])).reshape(kids.shape[0], kids.shape[1])
        return torch.where(goal, cost.expand_as(q), q), r

    @torch.no_grad()
    def child_score(self, parents: torch.Tensor, k: int, kids: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """For ``core.whole.phased_beam_search``: the estimated cost-to-go of every child, Q(s,a) - c(a), from one
        forward pass of the parents. ``kids`` is (n * A_k, S + D), as the search makes them. Parents go through
        in chunks: a 4,096-state beam at once ran a 12 GB card out of memory with a 4.9 M-parameter network."""
        was = self.net.training
        self.net.eval()
        n = parents.shape[0]
        if n == 0:
            return torch.empty(0, device=parents.device)
        kids3 = kids.reshape(n, -1, kids.shape[-1])
        q = torch.cat([self.q_values(parents[i:i + chunk], k, kids3[i:i + chunk])[0] for i in range(0, n, chunk)])
        self.net.train(was)
        return (q - self.tp.costs[k][None, :]).reshape(-1)
