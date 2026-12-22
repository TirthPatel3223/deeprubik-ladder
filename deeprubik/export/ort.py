"""A network evaluated as a browser evaluates it: ONNX Runtime on a few processor threads.

    trained = RungQV.from_checkpoint(env, "ring.pt")
    trained.backend = OrtNetwork("onnx/ring.int8.onnx", threads=4)

From then on every search with ``trained`` reads the exported file, so a rung or a whole ladder can be timed, and its
solutions measured, as the browser would find them.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

# Rows per call: the first layer gathers one vector per slot before it adds them up, and the runtime keeps the memory of
# its largest call. 2,048 rows of 24 slots need about 100 MB; a whole search step at once passed 8 GB.
CHUNK = 2048


class OrtNetwork:
    """States (N, S) -> the exported network's outputs (N, 1 + A), on the states' device."""

    def __init__(self, path: str | Path, threads: int = 4) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.calls, self.rows, self.seconds = 0, 0, 0.0

    @torch.no_grad()
    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        t0 = time.time()
        rows = states.to("cpu", torch.int32).numpy()
        parts = [self.session.run(None, {"states": rows[i:i + CHUNK]})[0] for i in range(0, max(1, len(rows)), CHUNK)]
        self.seconds += time.time() - t0
        self.calls += 1
        self.rows += len(rows)
        return torch.from_numpy(np.concatenate(parts)).to(states.device)
