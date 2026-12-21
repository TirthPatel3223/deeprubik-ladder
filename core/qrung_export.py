"""Export a rung's Q-and-V network (core/qrung.py) for the browser: ONNX (float32 and 8-bit), and an ONNX Runtime
stand-in for ``QRung.qv`` so the Python search can be timed exactly as a browser would run it (CPU, few threads).

The exported graph takes int32 feature classes (N, S) (int32, not int64: JavaScript has no cheap int64 arrays) and returns (N, 1 + A): column 0 is V, columns 1.. are Q.
Batch norms are folded into the linear layers; the one-hot first layer is a Gather from a (S * C, D) table and a
sum over slots. The post-processing (V = 0 at the goal, Q >= the action's cost, h = Q - c) is the caller's, as in
``QRung.qv``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from core.nnet import ResnetFC


class ExportQV(nn.Module):
    """A ``ResnetFC`` in eval mode with every batch norm folded in, float32, ONNX friendly."""

    def __init__(self, net: ResnetFC, n_slots: int | None = None) -> None:
        """``n_slots`` given: a pose-set network (core/masked_davi.py PoseSetNet / core/qmasked.py MaskedQNet), whose
        input is one pose index per piece with no per-slot offsets."""
        super().__init__()
        net = net.eval().float().cpu()

        def affine(bn: nn.Module, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
            if isinstance(bn, nn.BatchNorm1d):
                a = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                return a, bn.bias - a * bn.running_mean
            return torch.ones(dim), torch.zeros(dim)

        with torch.no_grad():
            dim = net.bias.shape[0]
            a0, b0 = affine(net.bn0, dim)
            self.table = nn.Parameter((net.embed.weight * a0[None, :]).clone(), requires_grad=False)
            self.bias0 = nn.Parameter((net.bias * a0 + b0).clone(), requires_grad=False)
            self.fc = nn.ModuleList()
            for blk in net.blocks:
                a1, b1 = affine(blk.bn1, dim)
                a2, b2 = affine(blk.bn2, dim)
                l1, l2 = nn.Linear(dim, dim), nn.Linear(dim, dim)
                l1.weight.copy_(blk.fc1.weight * a1[:, None]); l1.bias.copy_(blk.fc1.bias * a1 + b1)
                l2.weight.copy_(blk.fc2.weight * a2[:, None]); l2.bias.copy_(blk.fc2.bias * a2 + b2)
                self.fc.append(l1); self.fc.append(l2)
            self.out = nn.Linear(dim, net.out.out_features)
            self.out.weight.copy_(net.out.weight * net.scale)
            self.out.bias.copy_(net.out.bias * net.scale)
        if n_slots is None:
            self.register_buffer("offsets", (torch.arange(net.n_slots) * net.n_classes).long())
        else:
            self.register_buffer("offsets", torch.zeros(n_slots, dtype=torch.long))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        x = nn.functional.embedding(states.long() + self.offsets, self.table).sum(1) + self.bias0
        x = torch.relu(x)
        for i in range(0, len(self.fc), 2):
            y = torch.relu(self.fc[i](x))
            x = torch.relu(x + self.fc[i + 1](y))
        return self.out(x)


def export_onnx(net: ResnetFC, path: str | Path, quantize: bool = True, pose_set: tuple[int, int] | None = None) -> dict:
    """Write <path> (float32) and, with ``quantize``, <stem>.int8.onnx (dynamic 8-bit weights). Returns their sizes
    and the largest difference from the PyTorch network on random states. ``pose_set`` = (pieces, poses) for a
    pose-set network (the Curvy shape rung)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = ExportQV(net, None if pose_set is None else pose_set[0]).eval()
    s, c = (net.n_slots, net.n_classes) if pose_set is None else pose_set
    example = torch.randint(0, c, (8, s), dtype=torch.int32)
    torch.onnx.export(m, (example,), str(path), input_names=["states"], output_names=["qv"],
                      dynamic_axes={"states": {0: "n"}, "qv": {0: "n"}}, opset_version=17, dynamo=False)
    out = {"onnx": str(path), "bytes": path.stat().st_size}
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q8 = path.with_name(path.stem + ".int8.onnx")
        quantize_dynamic(str(path), str(q8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
        out["onnx_int8"] = str(q8)
        out["bytes_int8"] = q8.stat().st_size
    # check against the network
    x = torch.randint(0, c, (512, s), dtype=torch.int32)
    with torch.no_grad():
        ref = net.eval().float().cpu()(x.long()).numpy()
    import onnxruntime as ort
    for key in ("onnx", "onnx_int8"):
        if key in out:
            sess = ort.InferenceSession(out[key], providers=["CPUExecutionProvider"])
            got = sess.run(None, {"states": x.numpy()})[0]
            out[f"max_err_{key}"] = float(np.abs(got - ref).max())
            out[f"mean_err_{key}"] = float(np.abs(got - ref).mean())
    return out


# rows per ONNX Runtime call: the input layer gathers one vector per slot before summing, so one call holds
# rows * slots * 512 floats (and the runtime keeps memory for its largest call). 2,048 rows of 24 slots: ~100 MB;
# unchunked, a rerank-64 search sent ~65k rows at once and the process passed 8 GB.
NET_CHUNK = 2048


def run_chunked(sess, x: np.ndarray, chunk: int = NET_CHUNK) -> np.ndarray:
    if x.shape[0] <= chunk:
        return sess.run(None, {"states": x})[0]
    return np.concatenate([sess.run(None, {"states": x[s:s + chunk]})[0] for s in range(0, x.shape[0], chunk)])


class OrtQV:
    """``QRung.qv`` computed by ONNX Runtime on the CPU (what a browser's WebAssembly back end does)."""

    def __init__(self, onnx_path: str | Path, tq, threads: int = 4) -> None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.tq = tq
        self.calls = 0
        self.rows = 0
        self.seconds = 0.0

    @torch.no_grad()
    def __call__(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        import time
        t0 = time.time()
        x = states.to("cpu").to(torch.int32).numpy()
        out = torch.from_numpy(run_chunked(self.sess, x))
        self.seconds += time.time() - t0
        self.calls += 1
        self.rows += x.shape[0]
        out = out.to(self.tq.device)
        v = out[:, 0].clamp(min=0)
        v = torch.where(self.tq.is_goal(states), torch.zeros_like(v), v)
        qv = torch.maximum(out[:, 1:], self.tq.costs[None, :])
        return v, qv


class OrtMaskedQV:
    """``MaskedQRung.qv`` by ONNX Runtime on the CPU: (V, Q with blocked tokens at +inf)."""

    def __init__(self, onnx_path: str | Path, env, threads: int = 4) -> None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.env = env
        self.seconds, self.rows = 0.0, 0

    @torch.no_grad()
    def __call__(self, states: torch.Tensor, moves: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        import time
        t0 = time.time()
        out = torch.from_numpy(run_chunked(self.sess, states.to("cpu").to(torch.int32).numpy()))
        self.seconds += time.time() - t0
        self.rows += states.shape[0]
        out = out.to(states.device)
        v = out[:, 0].clamp(min=0)
        v = torch.where(self.env.is_goal(states), torch.zeros_like(v), v)
        moves = self.env.resolve(states) if moves is None else moves
        q = out[:, 1:].clamp(min=1.0)
        return v, torch.where(moves >= 0, q, torch.full_like(q, float("inf")))
