"""Process memory for evaluation summaries: resident RAM now, peak RAM of the whole process, peak GPU memory."""
from __future__ import annotations

import sys

import psutil
import torch


def ram_mb() -> float:
    """Resident RAM of this process now, MB."""
    return psutil.Process().memory_info().rss / 2**20


def peak_ram_mb() -> float:
    """Peak resident RAM of this process since it started, MB (Windows: peak working set)."""
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):
        return mi.peak_wset / 2**20
    import resource
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / (2**20 if sys.platform == "darwin" else 2**10)


def cuda_in_use() -> bool:
    return torch.cuda.is_available() and torch.cuda.device_count() > 0


def reset_gpu_peak() -> None:
    if cuda_in_use():
        torch.cuda.reset_peak_memory_stats()


def memory_summary(loaded_mb: float) -> dict:
    """Fields for a run summary. ``loaded_mb``: RAM after the solver was loaded, before the first solve."""
    out = {"ram_loaded_mb": round(loaded_mb, 1), "ram_peak_mb": round(peak_ram_mb(), 1)}
    if cuda_in_use():
        out["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        out["gpu_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    return out
