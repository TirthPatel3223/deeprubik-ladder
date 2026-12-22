"""What a rung is, before anything is built: its features, its mode and how its actions are chosen."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

from deeprubik.utils.fingerprint import feature_key

FeatureSpec = tuple            # (orbit, kind) or (orbit, kind, mask)


@dataclass
class RungSpec:
    name: str
    features: list[FeatureSpec]
    mode: str = "table"                  # "table" (exact) or "learned" (value network)
    max_actions: int = 128               # cheapest distinct moves to start from
    max_cost: int | None = None          # ignore candidates costlier than this
    min_mixing: int | None = None        # learned rung: the loosest support cap whose walks still mix in at least this many
                                         # random actions (7 is the quickest rung that has trained; rung 1 of the Skewby
                                         # mixed in 2 and no network followed it); the cap is chosen when the actions are selected
    max_support: int | None = None       # ignore macros that disturb more of the rung's slots than this at the goal:
                                         # macros that move nearly every slot mix the walks in 2-3 actions and leave a
                                         # value network nothing to follow (``min_mixing`` makes the designer pick it)
    schreier_cost: int = 40              # budget for cheap Schreier generators passed on
    check_sample: int = 60               # cheapest unused moves tested first, with the witnesses
    check_witnesses: int = 60            # the longest candidates: the random Schreier generators
    check_candidates: int = 1500         # if any of those is missing, how many unused moves to consider adding
    max_bridges: int = 256               # ... and how many of them to keep when they leave the cheap moves' subgroup
    max_states: int = 60_000_000         # table mode: give up beyond this many cosets
    pool_cap: int = 200_000              # candidates read: the shortest this many, plus the longest (the witnesses)
    # A subgroup rung (deeprubik/ladder/subgroup_chain.py): ``classes`` is the coset class of every point and the features are
    # (orbit, "coset"); ``action_words`` are the rung's actions as given (no harvesting).
    classes: list[int] | None = None
    action_words: list[list[int]] | None = None
    bits: float | None = None            # log2 of the rung's coset count, when the design knows it exactly
    # Learned rung: a counter slot appended to its features (deeprubik/ladder/label.py), the label of a coset that a later
    # rung's actions cannot change and this rung's can, so that this rung ends with the label at 0 and the later rung needs no
    # bridge. Not part of the later rungs' fingerprints: their actions and networks do not depend on it.
    counter: dict | None = None
    # Learned rung: words that keep the earlier rungs solved and carry a state its actions cannot reach into the set they can
    # (deeprubik/ladder/reach.py). They are applied before the rung's search, not added to its actions: a value network does
    # not learn which coset a state is in (a twist sum mod 3 is a parity), and an action of 262 moves distorts its one-step
    # targets.
    bridge_words: list[list[int]] | None = None
    # A later rung may need a dear word for a parity that no rung from this one on changes. It is tested, and put right by a
    # cheap word, before this rung: [{"rung": its index, "actions": which of its actions do without the dear word, "words": ...}].
    # Only a short cut: the later rung keeps its own word, so nothing that is proven or trained depends on it.
    settles: list[dict] | None = None


def specs_to_json(specs: Sequence[RungSpec]) -> list[dict]:
    """A ladder specification as JSON-ready data (``specs_from_json`` reads it back)."""
    def feature_json(fs: FeatureSpec) -> list:
        key = feature_key(fs)
        return [key[0], key[1]] + ([list(key[2])] if len(key) > 2 else [])

    return [{**asdict(spec), "features": [feature_json(fs) for fs in spec.features]} for spec in specs]


def specs_from_json(data: Sequence[dict]) -> list[RungSpec]:
    """Inverse of ``specs_to_json``."""
    return [RungSpec(**{**d, "features": [feature_key(fs) for fs in d["features"]]}) for d in data]
