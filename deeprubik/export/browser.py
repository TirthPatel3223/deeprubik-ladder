"""What the browser solver (``tools/browser_solver``) needs to solve one rung, or one bandaged shape stage.

For a network ``<stem>.pt``, in one folder:

- ``<stem>.onnx`` and ``<stem>.int8.onnx``: the network (``deeprubik.export.onnx``);
- ``<stem>.rung.json``: the rung's tables and its search settings. Action a takes a state to
  ``child[s] = lut[a][s][parent[src[a][s]]]``;
- ``<stem>.test_starts.json``: held-out start states for ``test_qsearch.mjs``;
- ``export.json``: sizes, and the largest difference between ONNX Runtime and PyTorch, for every network exported there.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from deeprubik.export.onnx import export_onnx
from deeprubik.heuristics.qv import RungQV
from deeprubik.ladder.quotient import Quotient

REPORT = "export.json"


def rung_metadata(name: str, q: Quotient, trained: RungQV) -> dict[str, Any]:
    search = trained.search.cfg
    return {"rung": name, "n_slots": q.n_slots, "n_classes": q.n_classes, "n_actions": q.n_actions, "goal": q.goal.tolist(),
            "costs": q.costs.tolist(), "inverse": q.actions.inverse.tolist(),
            "words": [[int(m) for m in w] for w in q.actions.words], "src": q.src.tolist(), "lut": q.lut_bytes.tolist(),
            "outputs": "column 0 = V, column 1 + a = Q(s, a)",
            "search": {"width": search.width, "rerank": search.rerank, "weight": search.weight}}


def export_network(trained: RungQV, folder: str | Path, stem: str) -> dict[str, dict]:
    """The network's ONNX files, noted in the folder's ``export.json``."""
    folder = Path(folder)
    report = export_onnx(trained.net, folder / f"{stem}.onnx")
    path = folder / REPORT
    every = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**every, stem: report}, indent=1), encoding="utf-8")
    return report


def export_rung(name: str, q: Quotient, trained: RungQV, folder: str | Path, stem: str,
                starts: np.ndarray | Sequence[Sequence[int]] | None = None) -> dict[str, dict]:
    """Every file of one rung (module docstring). ``starts`` are held-out states of the rung."""
    folder = Path(folder)
    report = export_network(trained, folder, stem)
    (folder / f"{stem}.rung.json").write_text(json.dumps(rung_metadata(name, q, trained)), encoding="utf-8")
    if starts is not None:
        (folder / f"{stem}.test_starts.json").write_text(json.dumps(np.asarray(starts).tolist()), encoding="utf-8")
    return report
