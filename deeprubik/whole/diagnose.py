"""How well a whole-puzzle network chooses moves, against its teacher, without a search."""
from __future__ import annotations

import numpy as np
import torch

from deeprubik.whole.ladder_teacher import LadderTeacher
from deeprubik.whole.value import WholeValue
from deeprubik.whole.walks import PhaseSampler


class HeldOut:
    """Fixed states of each phase, their children, and the teacher's cost + value of every child."""

    @torch.no_grad()
    def __init__(self, teacher: LadderTeacher, sampler: PhaseSampler, per_phase: int = 512, seed: int = 7) -> None:
        self.teacher, self.env = teacher, teacher.env
        torch.manual_seed(seed)
        np.random.seed(seed)
        states = sampler.sample(per_phase * self.env.K * 4)
        phase = self.env.phase(states)
        self.parts = {}
        for k in range(self.env.K):
            parents = states[phase == k][:per_phase]
            if parents.shape[0]:
                self.parts[k] = parents, *teacher.child_values(parents, k)

    @torch.no_grad()
    def measure(self, value: WholeValue) -> dict[str, dict[str, float]]:
        """Per phase: ``regret``, how much worse the network's choice is than the teacher's best, in the teacher's values;
        ``agree``, how often they are the same; ``centred``, the error among siblings about its mean over them; ``signed``, the
        mean error on the states themselves; and ``move_cost``, the mean action cost to read them against."""
        out = {}
        for k, (parents, children, wanted) in self.parts.items():
            costs = self.env.phase_costs[k]
            q = costs[None, :] + value.value(children.reshape(-1, children.shape[-1])).reshape(wanted.shape)
            chosen, error = q.argmin(1), q - wanted
            regret = wanted.gather(1, chosen[:, None]).squeeze(1) - wanted.min(1).values
            out[self.env.wp.phases[k].name] = {
                "regret": float(regret.mean()), "agree": float((chosen == wanted.argmin(1)).float().mean()),
                "centred": float((error - error.mean(1, keepdim=True)).pow(2).mean().sqrt()),
                "signed": float((value.value(parents) - self.teacher.value(parents)).mean()), "move_cost": float(costs.mean())}
        return out


def describe(measured: dict[str, dict[str, float]]) -> str:
    return "; ".join(f"{name} regret {m['regret']:.2f} (move {m['move_cost']:.1f}), agree {m['agree']:.0%}, centred "
                     f"{m['centred']:.2f}, signed {m['signed']:+.2f}" for name, m in measured.items())
