"""Fully connected residual network: DeepCubeA's cost-to-go network.

The architecture follows DeepXube's ``resnet_fc`` heuristic (Forest Agostinelli, MIT licence,
https://github.com/forestagostinelli/deepxube): one-hot input, a linear layer, residual blocks of two linear layers, and
a linear output. Differences, all for speed on a single GPU:

* the input is an (N, S) integer tensor that stays on the GPU. The one-hot first layer is an embedding sum, which gives
  the same result as a linear layer on the one-hot vector without building it. With a set encoding (look-alike pieces
  described by the poses they occupy) the same sum does not depend on the order of the pieces;
* the output is multiplied by a fixed ``scale``, so the network learns values of order one whatever the actions cost.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from deeprubik.base.env import Encoding
from deeprubik.base.levers import lever
from deeprubik.factories import nnet_factory


@dataclass
class ResnetConfig:
    """The size of a residual network: what it can represent, against the time of every search step."""
    res_dim: int = lever(1000, "H", "width of every layer")
    num_blocks: int = lever(4, "B", "residual blocks of two layers each")
    batch_norm: bool = lever(True, "bn", "batch normalisation after every linear layer")


class ResBlock(nn.Module):
    def __init__(self, dim: int, batch_norm: bool) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim) if batch_norm else nn.Identity()
        self.bn2 = nn.BatchNorm1d(dim) if batch_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.bn1(self.fc1(x)))
        y = self.bn2(self.fc2(y))
        return torch.relu(x + y)


@nnet_factory.register("resnet_fc", ResnetConfig, "fully connected residual network on one-hot or set features")
class ResnetFC(nn.Module):
    """``out_dim`` is 1 for a value network and 1 + A for a Q-and-V network (column 0 is V)."""

    def __init__(self, cfg: ResnetConfig, encoding: Encoding, out_dim: int = 1, scale: float = 1.0) -> None:
        super().__init__()
        self.cfg, self.encoding, self.out_dim, self.scale = cfg, encoding, out_dim, scale
        dim, bn = cfg.res_dim, cfg.batch_norm
        # parameter names are part of the checkpoint format
        self.embed = nn.EmbeddingBag(encoding.n_vectors, dim, mode="sum")
        self.bias = nn.Parameter(torch.zeros(dim))
        self.bn0 = nn.BatchNorm1d(dim) if bn else nn.Identity()
        self.blocks = nn.ModuleList([ResBlock(dim, bn) for _ in range(cfg.num_blocks)])
        self.out = nn.Linear(dim, out_dim)
        step = encoding.n_classes if encoding.one_hot else 0
        self.register_buffer("offsets", torch.arange(encoding.n_slots) * step, persistent=False)
        nn.init.normal_(self.embed.weight, std=(1.0 / encoding.n_slots) ** 0.5)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """states (N, S) integers -> (N, out_dim)."""
        x = self.embed(states.long() + self.offsets) + self.bias
        x = torch.relu(self.bn0(x))
        for block in self.blocks:
            x = block(x)
        return self.out(x).float() * self.scale


class FusedResnet(nn.Module):
    """Inference copy of a ``ResnetFC`` in eval mode: every batch norm folded into the layer before it, weights in
    ``dtype``. It computes the same function as the network under 16-bit autocast (the same rounding of the linear
    layers) with fewer passes over the activations. It is frozen: rebuild it after the network changes."""

    def __init__(self, net: ResnetFC, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()

        def affine(bn: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
            if isinstance(bn, nn.BatchNorm1d):
                a = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                return a, bn.bias - a * bn.running_mean
            return torch.ones_like(net.bias), torch.zeros_like(net.bias)

        a0, b0 = affine(net.bn0)
        self.register_buffer("table", (net.embed.weight * a0[None, :]).to(dtype))
        self.register_buffer("bias", (net.bias * a0 + b0).to(dtype))
        self.n_blocks = len(net.blocks)
        for i, block in enumerate(net.blocks):
            a1, b1 = affine(block.bn1)
            a2, b2 = affine(block.bn2)
            for name, t in (("w1", block.fc1.weight * a1[:, None]), ("c1", block.fc1.bias * a1 + b1),
                            ("w2", block.fc2.weight * a2[:, None]), ("c2", block.fc2.bias * a2 + b2)):
                self.register_buffer(f"{name}_{i}", t.to(dtype))
        self.register_buffer("w_out", net.out.weight.to(dtype))
        self.register_buffer("b_out", net.out.bias.to(dtype))
        self.register_buffer("offsets", net.offsets.clone(), persistent=False)
        self.scale = net.scale

    def _first(self, states: torch.Tensor) -> torch.Tensor:
        """The sum of the slots' vectors."""
        return nn.functional.embedding_bag(states.long() + self.offsets, self.table, mode="sum")

    def _hidden(self, states: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self._first(states) + self.bias)
        for i in range(self.n_blocks):
            y = torch.relu(nn.functional.linear(x, getattr(self, f"w1_{i}"), getattr(self, f"c1_{i}")))
            x = torch.relu(x + nn.functional.linear(y, getattr(self, f"w2_{i}"), getattr(self, f"c2_{i}")))
        return x

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(self._hidden(states), self.w_out, self.b_out).float() * self.scale


@torch.no_grad()
def fuse(net: nn.Module) -> nn.Module | None:
    """A ``FusedResnet`` of ``net`` if it is a ``ResnetFC`` on a GPU, else None (use the network itself)."""
    if not isinstance(net, ResnetFC) or not net.bias.is_cuda:
        return None
    was_training = net.training
    net.eval()
    fused = FusedResnet(net)
    net.train(was_training)
    return fused.eval()


@torch.no_grad()
def evaluate(net: nn.Module, states: torch.Tensor, chunk: int = 1 << 17, amp: bool = True) -> torch.Tensor:
    """Network output for many states, in chunks, in eval mode: (N, out_dim) float32."""
    was_training = net.training
    net.eval()
    out = []
    for s in range(0, states.shape[0], chunk):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and states.is_cuda):
            out.append(net(states[s:s + chunk]).float())
    net.train(was_training)
    return torch.cat(out) if out else torch.empty((0, 1), device=states.device)
