"""The states a rung's network is trained for and tested on: what the earlier rungs really leave behind."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from deeprubik.base.trainer import Log, print_log
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.quotient import Quotient
from deeprubik.utils.fingerprint import digest, feature_key


def rung_states(ladder: Ladder, index: int, path: str | Path, n_test: int = 32, n_final: int = 64, seed: int = 1,
                min_depth: int = 2000, max_depth: int = 5000, log: Log = print_log,
                quotient: Quotient | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(test states, other states for a final test) of rung ``index``: deep scrambles with the earlier rungs solved by the
    ladder. They are kept in ``path`` and sampled again when the earlier rungs or these numbers change. ``quotient`` gives them
    with other features, such as those of a landing goal."""
    rung, path = ladder.rungs[index], Path(path)
    counters = [s.counter for s in ladder.specs[:index + 1] if s.counter]      # the earlier rungs' tests change with them
    key = digest("states", rung.info["fingerprint"]["pool"], [feature_key(f) for f in rung.spec.features],
                 n_test, n_final, seed, min_depth, max_depth, *(["counters", counters] if counters else []),
                 *(["features", [feature_key(f) for f in ladder.rungs[index + 1].spec.features]] if quotient is not None else []))
    if path.exists():
        with np.load(path) as kept:
            if "fingerprint" in kept.files and str(kept["fingerprint"]) == key:
                return kept["test"], kept["final"]
    began = time.time()
    log(f"rung {index} [{rung.spec.name}]: sampling {n_test} + {n_final} test states (scrambles of {min_depth}..{max_depth} "
        f"moves, earlier rungs solved)")
    test, final = (ladder.sample_rung_states(index, n, seed=s, min_depth=min_depth, max_depth=max_depth, quotient=quotient)
                   for n, s in ((n_test, seed), (n_final, seed + 1000)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, test=test, final=final, fingerprint=np.array(key))
    log(f"  done in {time.time() - began:.0f} s")
    return test, final
