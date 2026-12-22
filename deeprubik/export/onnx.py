"""A trained network as an ONNX file, in 32-bit floats and with 8-bit weights, for ONNX Runtime in a browser.

The graph takes ``states``, int32 (N, S) (int32 because JavaScript has no cheap 64-bit integer arrays), and returns
``qv``, float32 (N, 1 + A) for a Q-and-V network: column 0 is V(s), column 1 + a is Q(s, a). It is the raw output:
that a goal is worth 0 and that Q is never below the action's cost is up to the caller, as in ``RungQV.qv``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deeprubik.nnets.resnet_fc import FusedResnet, ResnetFC

OPSET = 17


class OnnxResnet(FusedResnet):
    """A ``ResnetFC`` in 32-bit floats with every batch norm folded in, made of operations every ONNX back end has: the
    first layer is a gather from its table and a sum over the slots, and the output's scale is folded into its layer."""

    def __init__(self, net: ResnetFC) -> None:
        super().__init__(net, torch.float32)
        self.w_out, self.b_out = self.w_out * net.scale, self.b_out * net.scale       # new tensors: the old are the network's
        self.scale = 1.0

    def _first(self, states: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(states.long() + self.offsets, self.table).sum(1)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(self._hidden(states), self.w_out, self.b_out)


@dataclass
class OnnxFile:
    """An exported file and its largest and mean difference from the PyTorch network on random states."""
    path: str
    bytes: int
    max_error: float
    mean_error: float


def int8_path(path: str | Path) -> Path:
    """Where the 8-bit version of an ONNX file is kept: beside it."""
    path = Path(path)
    return path.with_name(path.stem + ".int8.onnx")


@torch.no_grad()
def export_onnx(net: ResnetFC, path: str | Path, quantize: bool = True, check_rows: int = 512) -> dict[str, dict]:
    """Write ``path`` and, with ``quantize``, its 8-bit version, and compare both with the network. ``net`` is moved to
    the CPU. Returns an ``OnnxFile`` as a dictionary for ``fp32`` and ``int8``."""
    import onnxruntime as ort

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    net = net.eval().float().cpu()
    slots, classes = net.encoding.n_slots, net.encoding.n_classes
    example = torch.randint(0, classes, (8, slots), dtype=torch.int32)
    torch.onnx.export(OnnxResnet(net).eval(), (example,), str(path), input_names=["states"], output_names=["qv"],
                      dynamic_axes={"states": {0: "n"}, "qv": {0: "n"}}, opset_version=OPSET, dynamo=False)
    files = {"fp32": path}
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        files["int8"] = int8_path(path)
        quantize_dynamic(str(path), str(files["int8"]), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    states = torch.randint(0, classes, (check_rows, slots), dtype=torch.int32)
    want = net(states).numpy()
    report = {}
    for name, file in files.items():
        got = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"]).run(None, {"states": states.numpy()})[0]
        error = np.abs(got - want)
        report[name] = asdict(OnnxFile(str(file), file.stat().st_size, float(error.max()), float(error.mean())))
    return report
