"""Check the rung-network sizing rule: train one learned rung at two sizes for equal time and compare.

    python scripts/size_probe.py --puzzle pg_3x3x3 --sizes 256x2,1000x4 --minutes 30

The rule (core/autotrain.py, ``size_classes``) gives a rung of up to ~1e10 cosets a 256 x 2 network, where every rung
network before was 1000 x 4. Here the first learned rung of a built corpus ladder (scripts/auto.py --stop-after build)
is trained by the autopilot at each size for ``--minutes`` with no repairs, into its own folder
(data/universal/size_probe/<puzzle>/<size>), so the ladder's own files are untouched. Compared: the last test's share
solved and mean cost, and the updates made (the smaller network makes more in the same time). Written to
data/universal/size_probe/<puzzle>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.autotrain import AutoTrainConfig, autotrain_rung  # noqa: E402
from core.geometry import compile_geometry, load_geometry  # noqa: E402
from core.ladder import Ladder, specs_from_json  # noqa: E402
from core.perm_model import build_point_model  # noqa: E402
from core.structure import analyse  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzle", default="pg_3x3x3")
    ap.add_argument("--sizes", default="256x2,1000x4")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--root", default="data/corpus")
    args = ap.parse_args()
    root = Path(args.root)
    compiled = compile_geometry(load_geometry(root / "pg" / f"{args.puzzle}.json"))
    model = build_point_model(compiled.puzzle)
    run = root / "ladders" / args.puzzle
    saved = json.loads((run / "ladder.json").read_text())
    specs = specs_from_json(saved["specs"])
    ladder = Ladder(model, analyse(model), specs, mitm_radius=int(saved.get("radius", 7))).build(cache_dir=run / "rungs")
    index = next(i for i, s in enumerate(specs) if s.mode == "learned")
    out = Path("data/universal/size_probe") / args.puzzle
    summary = {"puzzle": args.puzzle, "rung": specs[index].name, "minutes": args.minutes, "sizes": {}}
    for size in args.sizes.split(","):
        width, blocks = (int(x) for x in size.split("x"))
        cfg = AutoTrainConfig(sizing=False, res_dim=width, num_blocks=blocks, max_minutes=args.minutes,
                              max_walk_repairs=0, max_action_repairs=0, max_width_repairs=0)
        ladder.rungs[index].heuristic = None
        _ladder, record = autotrain_rung(ladder, index, out / size, cfg)
        last = record["tests"][-1] if record["tests"] else {}
        summary["sizes"][size] = {"updates": last.get("update"), "solved": last.get("solved"),
                                  "mean_cost": last.get("mean_cost"), "best": record.get("best"),
                                  "tests": [(t["minutes"], t["solved"], t["mean_cost"]) for t in record["tests"]]}
        print(f"{size}: {summary['sizes'][size]}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"written {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
