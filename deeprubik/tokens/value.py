"""What a token network says about one puzzle: the values V and Q its training targets and its searches use."""
from __future__ import annotations

import contextlib
from typing import NamedTuple

import torch

from deeprubik.tokens.env import PairedEnv
from deeprubik.tokens.net import TokenNet, TokenView
from deeprubik.whole.shaping import Baseline


class Encoded(NamedTuple):
    """The encoder's outputs for some states, to compute both V and Q from one pass."""
    view: TokenView
    shown: torch.Tensor
    tokens: torch.Tensor
    pooled: torch.Tensor
    r: torch.Tensor


class TokenValue:
    """A ``TokenNet`` on one puzzle: V = H + r and Q(s,a) = c(a) + H(child) + r(s) + A(s,a). It is a guide of the phased search
    (``deeprubik.whole.search``): ``env``, ``value`` and ``child_score``."""

    def __init__(self, net: TokenNet, env: PairedEnv, baseline: Baseline, amp: bool = True) -> None:
        if net.cfg.pieces and env.pieces is None:
            raise ValueError("a network of piece tokens needs an environment with piece classes")
        self.net, self.env, self.baseline = net, env, baseline
        self.amp = amp and env.device.type == "cuda"

    def autocast(self) -> contextlib.AbstractContextManager:
        # a disabled CUDA autocast still queries the device, which fails on a machine without one
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.amp else contextlib.nullcontext()

    def inputs(self, states: torch.Tensor) -> tuple[TokenView, torch.Tensor]:
        """The view the network reads, and these paired states as it shows them."""
        env = self.env
        if self.net.cfg.pieces:
            assert env.pieces is not None
            return env.pieces, env.piece_classes(states)
        return env.stickers, env.visible(states)

    def encode(self, states: torch.Tensor) -> Encoded:
        """One pass of the encoder, in the caller's gradient and autocast mode."""
        view, shown = self.inputs(states)
        return Encoded(view, shown, *self.net.encode(view, shown))

    def potential(self, states: torch.Tensor) -> torch.Tensor:
        unsolved = self.env.unsolved(states)
        return self.baseline(unsolved, self.env.phase(unsolved=unsolved))

    @torch.no_grad()
    def value(self, states: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        """V = H + r of paired states, at least 0 and exactly 0 at the goal."""
        if not states.shape[0]:
            return torch.empty(0, device=states.device)
        was = self.net.training
        self.net.eval()
        out = []
        for part in states.split(chunk):
            with self.autocast():
                r = self.encode(part).r
            v = (self.potential(part) + r).clamp_(min=0)
            out.append(torch.where(self.env.is_goal(part), torch.zeros_like(v), v))
        self.net.train(was)
        return torch.cat(out)

    def q_values(self, parents: torch.Tensor, k: int, kids: torch.Tensor | None = None, grad: bool = False,
                 encoded: Encoded | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Q(s,a) (n, A_k) and r(s) (n,) for parents in phase k; ``kids`` = ``children(parents, k)``. A child at the goal gets
        exactly c(a). ``encoded`` are the parents, when the caller has already run the encoder on them."""
        env = self.env
        if kids is None:
            kids = env.children(parents, k)
        x, h_child = env.child_features(parents, kids, k, self.baseline, home=self.net.cfg.home)
        with torch.set_grad_enabled(grad), self.autocast():
            e = self.encode(parents) if encoded is None else encoded
            advantage = self.net.advantage(e.view, k, e.tokens, e.pooled, x, e.shown)
        cost = env.phase_costs[k][None, :]
        q = cost + h_child + e.r[:, None] + advantage
        q = torch.maximum(q, cost)                       # a child's cost-to-go is never negative
        goal = env.is_goal(kids.reshape(-1, kids.shape[-1])).reshape(kids.shape[0], kids.shape[1])
        return torch.where(goal, cost.expand_as(q), q), e.r

    @torch.no_grad()
    def child_score(self, parents: torch.Tensor, k: int, kids: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """The estimated cost-to-go of every child, Q(s,a) - c(a), from one pass of the parents. ``kids`` is (n * A_k, W), as the
        search makes them. Parents go through in chunks: a 4,096-state beam at once ran a 12 GB card out of memory with a 4.9
        M-parameter network. The action decoder holds a (chunk, heads, A_k, D + G) bias, so its chunk shrinks with A_k."""
        n = parents.shape[0]
        if n == 0:
            return torch.empty(0, device=parents.device)
        was = self.net.training
        self.net.eval()
        if self.net.cfg.dec_layers > 0:
            chunk = max(32, min(chunk, (1 << 17) // max(kids.shape[0] // n, 1)))
        each = kids.reshape(n, -1, kids.shape[-1])
        q = torch.cat([self.q_values(parents[i:i + chunk], k, each[i:i + chunk])[0] for i in range(0, n, chunk)])
        self.net.train(was)
        return (q - self.env.phase_costs[k][None, :]).reshape(-1)
