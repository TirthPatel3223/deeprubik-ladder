"""The Mixup cubes: the 13 WitEden / Oskar Mixups and the 5 MF8 Son-Mums.

Outer layers turn 90 degrees, middle slices 45 (30 on the 30-degree Mixup), so centres and edges trade places and
pieces end up lying across other layers' cuts.

The rule: **a layer turns if no piece crosses its cuts.** That is the basic check of ``base.py`` and nothing else is
needed. The 3D model also tests whether the turned layer would run into the rest; it never does, because pieces inside
the slab and pieces outside it are separated by the cut planes (0 collisions in 1.3 million engine answers).
"""
from __future__ import annotations

from deeprubik.puzzles.domains.base import Domain


class Mixup(Domain):
    pass
