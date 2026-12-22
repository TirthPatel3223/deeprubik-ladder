"""Home-group orders and orbit signatures of the measured cuboids.

usage: python analyse.py OUT_DIR  (run from the Cube_Solving_Pipeline root so `core` imports)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from deeprubik.algebra.groupoid import _Chain  # noqa: E402


def orbits(perms, n):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for p in perms:
        for i, j in enumerate(p):
            a, b = find(i), find(int(j))
            if a != b:
                parent[a] = b
    sizes = {}
    for i in range(n):
        r = find(i)
        sizes[r] = sizes.get(r, 0) + 1
    return sorted(sizes.values(), reverse=True)


def main(out):
    rows = []
    for f in sorted(Path(out).glob("*.json")):
        if f.name.startswith("_"):
            continue
        r = json.loads(f.read_text())
        n = r["stickers"]
        perms = [np.asarray(p, dtype=np.int32) for p in r.pop("loopPerms")]
        ident = np.arange(n, dtype=np.int32)
        perms = [p for p in perms if not np.array_equal(p, ident)]
        # dedupe
        seen, uniq = set(), []
        for p in perms:
            k = p.tobytes()
            if k not in seen:
                seen.add(k)
                uniq.append(p)
        rot = [np.asarray(p, dtype=np.int32) for p in r.pop("rotPerms", [])]
        if uniq:
            chain = _Chain(uniq, n)
            order = chain.order
            inside = int(chain.sift(np.stack(rot)).sum()) if rot else 0
        else:
            order, inside = 1, 0
        r["rotSymmetries"] = len(rot) + 1          # rotations mapping the home slots onto themselves
        r["rotReachable"] = inside + 1             # of those, reachable by moves (identity included)
        r["lockedOrder"] = order // (inside + 1)
        r["lockedLog10"] = round(math.log10(r["lockedOrder"]), 2) if r["lockedOrder"] > 1 else 0.0
        used_all = (not r["capped"]) and r["nonTree"] <= len(r["loopCosts"]) + r["badLoops"]
        r["homeOrder"] = order
        r["log10"] = round(math.log10(order), 2) if order > 1 else 0.0
        r["orderExact"] = used_all
        r["orbits"] = orbits(uniq, n)
        r["fixedStickers"] = sum(1 for s in r["orbits"] if s == 1)
        r["nLoopGens"] = len(uniq)
        rows.append(r)
    Path(out, "_analysis.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['id']:22s} {r['family']:10s} {r['rule']:8s} pcs {r['pieces']:4d} stk {r['stickers']:4d} "
              f"mv {r['nMoves']:3d} home {len(r['legalHome']):3d}/{len(r['keepHome']):3d} "
              f"shapes {r['shapes']:6d}{'+' if r['capped'] else ' '} cuboid {r['cuboidShapes']:5d} "
              f"log10|H| {r['log10']:6.2f}{'' if r['orderExact'] else '>='} rot {r['rotReachable']}/{r['rotSymmetries']} "
              f"locked {r['lockedLog10']:6.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
