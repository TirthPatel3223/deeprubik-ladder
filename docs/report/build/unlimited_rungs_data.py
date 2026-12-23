"""Rows and totals for unlimited_rungs.js: python unlimited_rungs_data.py <nolimit.json> <exact_*.json ...> <out.json>

nolimit.json has the rungs of every puzzle as ``plan_rungs`` makes them without its size limits, exact_*.json the number of
distinct-looking states of the pieces of rungs 0 .. i, for every i. The size of a rung is the quotient of two neighbours."""
import json
import math
import sys
from collections import Counter

NAME = {"spin": ("turning piece", "turning pieces"), "face": ("face piece", "face pieces"),
        "block": ("side block", "side blocks"),
        "edge+": ("edge", "edges"), "wing": ("wing", "wings"), "corner": ("fixed corner", "fixed corners"),
        "centre": ("centre", "centres"), "gear": ("gear", "gears"), "corner+": ("corner", "corners")}
STANDARD = {"pg_2x2x2": "2×2×2", "pg_3x3x3": "3×3×3", "pg_4x4x4": "4×4×4", "pg_5x5x5": "5×5×5", "pg_6x6x6": "6×6×6"}
MINX = ("megaminx", "kilominx", "gigaminx", "teraminx", "petaminx", "sunminx")
TRAINED = 92.332 * math.log10(2)          # the largest rung of a solver that passed its acceptance test (Megaminx)
SINGLE = 64 * math.log10(2)
EDGES = [23.6 * math.log10(2), SINGLE, TRAINED, 50, 100]


def section(o: dict) -> str:
    i = o["id"]
    if i in STANDARD:
        return "Standard cubes"
    if i.endswith(MINX) or i == "megaminx-faces":
        return "Dodecahedral puzzles"
    if o["app"] == "cuboids":
        return "Cuboids"
    if "gear" in i or i == "maltese":
        return "Gear puzzles"
    if "mixup" in i and "skewb" not in i or i == "square-1":
        return "Mixup cubes and Square-1"
    return "Skewbs, copters and other puzzles"


def pieces(groups: list) -> str:
    count = Counter((g[1], g[5]) for g in groups if g[4] > 1e-9)
    text = []
    for (n, family), q in sorted(count.items(), key=lambda z: (-z[0][0], z[0][1])):
        what = NAME[family][n > 1]
        text.append(f"{n} {what}" if q == 1 else f"{q} × {n} {what}")
    return ", ".join(text)


def main(plan: str, *exact: str) -> None:
    *exact, out = exact
    counts: dict[str, list] = {}
    for f in exact:
        counts.update(json.load(open(f, encoding="utf-8")))
    rows = []
    for o in json.load(open(plan, encoding="utf-8")):
        before, rungs = 1, []
        for r, states in zip(o["rungs"], counts[o["id"]], strict=True):
            states = int(states)
            assert states % before == 0
            size, before = states // before, states
            if size == 1 and rungs:                              # nothing is left to do: the rung before solves these too
                rungs[-1]["groups"] += r["groups"]
                continue
            rungs.append({"groups": list(r["groups"]), "size": size})
        assert o["exact"] is None or abs(math.log10(before) - o["exact"]) < 1e-6
        title = STANDARD.get(o["id"]) or o["title"].replace(" (cuboid catalog)", "")
        rows.append({"id": o["id"], "title": title, "section": section(o), "now": o["now"], "all": math.log10(before),
                     "certified": o["exact"] is not None,
                     "rungs": [{"pieces": pieces(r["groups"]), "groups": sum(g[4] > 1e-9 for g in r["groups"]),
                                "size": math.log10(r["size"])} for r in rungs]})
    sizes = [r["size"] for o in rows for r in o["rungs"]]
    top = [max(r["size"] for r in o["rungs"]) for o in rows]
    stats = {"puzzles": len(rows), "now": sum(o["now"] for o in rows), "then": len(sizes),
             "fewer": sum(len(o["rungs"]) < o["now"] for o in rows), "same": sum(len(o["rungs"]) == o["now"] for o in rows),
             "more": [o["id"] for o in rows if len(o["rungs"]) > o["now"]],
             "per": sorted(Counter(len(o["rungs"]) for o in rows).items()), "trained": TRAINED, "single": SINGLE,
             "bands": [[lo, hi, sum(lo < s <= hi for s in sizes), sum(lo < s <= hi for s in top)]
                       for lo, hi in zip([-1, *EDGES], [*EDGES, 1e9], strict=True)]}
    json.dump({"rows": rows, "stats": stats}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print({k: v for k, v in stats.items()})
    print(Counter(o["section"] for o in rows))


main(*sys.argv[1:])
