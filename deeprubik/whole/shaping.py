"""Reward shaping: a potential H that knows roughly how much is left, so the network only learns the rest.

The value is V(s) = H(s) + r(s): H is a fixed count of unsolved pieces weighted by rung and r is the network's output. In terms
of rewards this is potential-based shaping with the potential -H (Ng, Harada & Russell 1999): the cost-to-go the training
converges to is unchanged, and it starts from H instead of from zero (Wiewiora 2003).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from deeprubik.base.levers import lever
from deeprubik.whole.env import PhasedDynamics

BASELINES = ("none", "pieces", "gated", "smooth")


@dataclass
class ShapingConfig:
    """What the network does not have to learn."""
    baseline: str = lever("none", "H", "the potential the network's output is added to: nothing (plain value iteration), "
                          "every unsolved slot, the current rung's slots, or those scaled so that rungs join up",
                          choices={"unshaped": "none", "pieces": "pieces", "gated": "gated", "smooth": "smooth"})
    rung_costs: tuple[float, ...] = ()       # mean cost of each rung, which the potential needs
    mixed_unsolved: tuple[float, ...] = ()   # fraction of each rung's slots unsolved once it is mixed (measured, for smooth)


class Baseline:
    """H(s), the potential's negative: an estimate of the remaining cost from counts of unsolved slots.

    ``none``    H = 0 (plain DAVI).
    ``pieces``  every unsolved slot of rung j costs c_j / n_j, with c_j the rung's mean cost and n_j its slots.
    ``gated``   only the current rung's unsolved slots count (at c_k / n_k each), plus the mean cost of every
                later rung. Later rungs are reshuffled by every early move (measured on the Maltese ladder:
                5 slots per corner move), so counting them early adds noise, not information. This is the
                reward-machine construction (Toro Icarte et al. 2022) with a within-rung progress term.
    ``smooth``  ``gated`` with each slot at c_k / (n_k f_k), f_k the fraction of rung k's slots unsolved when the
                rung is mixed (measured). A mixed rung then counts c_k on average, so finishing rung k lands, on
                average, where phase k+1 starts. Under ``gated`` a mixed rung counts only f_k c_k, and the potential
                jumps by (1 - f_k) c_k at each phase boundary (14 to 25 quarter turns on the Maltese cube), a step
                the network has to learn to cancel.
    H is 0 at the goal under each kind, as a potential must be."""

    def __init__(self, cfg: ShapingConfig, env: PhasedDynamics) -> None:
        self.kind = kind = cfg.baseline
        if kind not in BASELINES:
            raise ValueError(f"baseline must be one of {BASELINES}")
        if kind == "none":
            return
        dev = env.device

        def per_rung(values: Sequence[float], what: str) -> torch.Tensor:
            if len(values) != env.K:
                raise ValueError(f"the {kind} baseline needs {what} of every rung ({env.K}), got {len(values)}")
            return torch.tensor([float(x) for x in values], dtype=torch.float32, device=dev)

        costs = per_rung(cfg.rung_costs, "the mean cost")
        slots = torch.tensor([stop - start for start, stop in env.ranges], dtype=torch.float32, device=dev)
        self.per_slot = costs / slots
        if kind == "smooth":
            self.per_slot = self.per_slot / per_rung(cfg.mixed_unsolved, "the unsolved fraction when mixed")
        later = torch.flip(torch.cumsum(torch.flip(costs, [0]), 0), [0]) - costs     # cost of the rungs after k
        zero = torch.zeros(1, device=dev)
        self._per_slot_ext = torch.cat([self.per_slot, zero])                         # phase K (the goal) has no rung
        self._later_ext = torch.cat([later, zero])

    def __call__(self, unsolved: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """H of states with these ``PhasedDynamics.unsolved`` counts and phases."""
        if self.kind == "none":
            return torch.zeros(unsolved.shape[0], device=unsolved.device)
        counts = unsolved.float()
        if self.kind == "pieces":
            return (counts * self.per_slot).sum(1)
        counts = torch.cat([counts, torch.zeros((counts.shape[0], 1), device=counts.device)], 1)
        current = counts.gather(1, phase[:, None]).reshape(-1)
        return self._per_slot_ext[phase] * current + self._later_ext[phase]
