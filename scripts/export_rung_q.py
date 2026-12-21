"""Export trained rung Q-and-V networks (core/qrung.py) for the browser.

    python scripts/export_rung_q.py --puzzle tangram_extreme --q large=data/qrung/tangram_extreme/large.pt \\
        --q small=data/qrung/tangram_extreme/small.pt

For each rung writes, in <checkpoint dir>/onnx/:
- <stem>.onnx and <stem>.int8.onnx: input ``states`` int32 (N, S) feature classes, output ``qv`` float32 (N, 1 + A):
  column 0 is V (cost to go), column 1 + a is Q(s, a) (cost of macro a plus the cost to go after it);
- <stem>.rung.json: what a search needs besides the network: slot count, classes, the goal, each macro's cost,
  inverse and primitive word, and the macro move tables (``src``: for macro a, child[s] = lut[a][s][parent[src[a][s]]]).
And a summary (sizes, largest difference between ONNX Runtime and PyTorch) on stdout and in onnx/export.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.qrung import QRung  # noqa: E402
from core.qrung_export import export_onnx  # noqa: E402
from scripts.train_rung_q import load_ladder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", default="tangram_extreme")
    ap.add_argument("--ladder", default="learned")
    ap.add_argument("--radius", type=int, default=7)
    ap.add_argument("--q", action="append", required=True, help="rung=QRung checkpoint")
    args = ap.parse_args()
    _entry, _puzzle, ladder = load_ladder(args.puzzle, args.ladder, args.radius)
    names = [r.spec.name for r in ladder.rungs]
    report = {}
    for item in args.q:
        name, path = item.split("=", 1)
        rung = ladder.rungs[names.index(name)]
        q = rung.quotient
        rq = QRung.from_checkpoint(q, path, device="cpu")
        p = Path(path)
        d = p.parent / "onnx"
        res = export_onnx(rq.net, d / f"{p.stem}.onnx")
        meta = {"rung": name, "n_slots": q.n_slots, "n_classes": q.n_classes, "n_actions": q.n_actions,
                "goal": q.goal.tolist(), "costs": q.costs.tolist(), "inverse": q.actions.inverse.tolist(),
                "words": [list(map(int, w)) for w in q.actions.words], "src": q.src.tolist(),
                "lut": q._lut_u8.tolist(), "outputs": "column 0 = V, column 1 + a = Q(s, a)",
                "search": {"width": rq.width, "rerank": rq.rerank, "weight": 0.3}}
        (d / f"{p.stem}.rung.json").write_text(json.dumps(meta))
        res["rung_json_bytes"] = (d / f"{p.stem}.rung.json").stat().st_size
        tests = sorted(p.parent.glob(f"starts_{name}_test*.pt"))
        if tests:                   # held-out start states for tools/browser_solver/test_qsearch.mjs
            import torch
            x = torch.load(tests[0], weights_only=False)
            (d / f"{p.stem}.test_starts.json").write_text(json.dumps(x.tolist()))
        report[name] = res
        print(name, json.dumps(res, indent=1), flush=True)
    out = Path(args.q[0].split("=", 1)[1]).parent / "onnx" / "export.json"
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
