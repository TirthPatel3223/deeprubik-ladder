"""Domain files for the cuboids and the mixup puzzles (see ``base.py``): ``get_domain(id)``, ``domain_ids()``."""
from __future__ import annotations

import json
from functools import lru_cache

from deeprubik.puzzles.domains.base import DATA, Domain, IllegalMove

__all__ = ["Domain", "IllegalMove", "domain_ids", "get_domain"]


def domain_ids() -> list[str]:
    return sorted(p.stem for p in DATA.glob("*.json"))


@lru_cache(maxsize=8)
def get_domain(name: str) -> Domain:
    from deeprubik.puzzles.domains.cuboids import Brick, Domino, Extended, Tower
    from deeprubik.puzzles.domains.mixup import Mixup
    from deeprubik.puzzles.domains.skewb_mixup import SkewbMixup

    path = DATA / f"{name}.json"
    if not path.is_file():
        raise KeyError(f"unknown domain {name!r}; known: {', '.join(domain_ids())}")
    spec = json.loads(path.read_text(encoding="utf-8"))
    rules = {"domino": Domino, "extended": Extended, "tower": Tower, "brick": Brick, "mixup": Mixup, "skewb_mixup": SkewbMixup}
    return rules[spec["rule"]](spec)
