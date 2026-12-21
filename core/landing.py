"""Landing-aware rung values: a rung's cost-to-go that counts where it hands over to the next rung (2026-12-15).

A plain rung value (core/davi.py) is the cost of solving this rung's pieces only. The ladder then solves the next rung
from wherever this rung happened to end, so two ways of finishing this rung count the same even when one of them
leaves the next rung almost solved (on the Maltese Gear Cube, a 10-move scramble comes back as ~400 moves this way).

A landing value is the cost to finish this rung AND then the next one:

    V(s) = min over paths p from s to a state l with this rung solved of  cost(p) + V_next(l)

where V_next is the next rung's trained value (frozen). The state is this rung's feature vector followed by the next
rung's, the actions are this rung's own, and a state counts as this rung's goal when its own part is solved; the goal
is then worth V_next of the rest instead of 0. This is backward induction over the ladder: the last rung is trained
first, and each rung above it is labelled with the one below.

Training data: the next rung is scrambled first with its own actions (which keep this rung solved), then this rung
with its own; walking back is a path to a landing whose value is known, so walk cost + V_next(start) bounds the target
from above (core/davi.py ``ub_walk``). A share of the starts keeps the next rung solved, so the network sees landings
that finish both rungs at once, the case a short scramble needs.
"""
from __future__ import annotations

import torch

from core.davi import DaviConfig, RungValue
from core.quotient import Quotient, TorchQuotient


class LandingQuotient(TorchQuotient):
    """A joint (this rung + next rung) quotient whose goal is "this rung's first ``n_own`` slots solved"."""

    def __init__(self, quotient: Quotient, n_own: int, device: str = "cuda") -> None:
        super().__init__(quotient, device)
        self.n_own = n_own
        self.own_goal = self.goal[:n_own]

    def is_goal(self, states):
        return (states[..., :self.n_own] == self.own_goal).all(dim=-1)


def joint_quotients(own_features, own_actions, next_features, next_actions) -> tuple[Quotient, Quotient]:
    """The joint state under this rung's actions, and under the next rung's (to scramble the next rung)."""
    feats = list(own_features) + list(next_features)
    return Quotient(feats, own_actions, name="landing"), Quotient(feats, next_actions, name="landing-next")


class LandingValue(RungValue):
    """A rung value whose goal is worth the next rung's value of where it ends."""

    def __init__(self, joint: Quotient, joint_next: Quotient, n_own: int, next_value: RungValue,
                 cfg: DaviConfig | None = None, device: str | None = None, next_walk: int | None = None,
                 next_solved_share: float = 0.25) -> None:
        super().__init__(joint, cfg, device)
        self.tq = LandingQuotient(joint, n_own, str(self.device))
        self.next_tq = TorchQuotient(joint_next, str(self.device))
        self.n_own = n_own
        self.next_value = next_value
        next_value.net.eval()
        self.next_walk = next_value.cfg.walk_max if next_walk is None else next_walk
        self.next_solved_share = next_solved_share
        self.goal_value = self._landing_value
        self.scale = float(joint.costs.mean())

    @torch.no_grad()
    def _landing_value(self, states: torch.Tensor) -> torch.Tensor:
        """V_next of the next rung's part of states whose own part is solved."""
        return self.next_value.value(states[:, self.n_own:]).reshape(-1).float()

    @torch.no_grad()
    def _walk_starts(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """This rung solved, the next rung scrambled by a walk of its own actions (none for ``next_solved_share`` of
        them, else 1..next_walk); and the value of each start, V_next of that scramble."""
        tq = self.next_tq
        states = tq.goal_batch(n)
        length = torch.randint(1, self.next_walk + 1, (n,), device=self.device)
        length = torch.where(torch.rand(n, device=self.device) < self.next_solved_share, torch.zeros_like(length), length)
        last = torch.full((n,), -1, dtype=torch.long, device=self.device)
        for t in range(self.next_walk):
            a = torch.randint(0, tq.n_actions, (n,), device=self.device)
            undo = (last >= 0) & (a == tq.inverse[last.clamp(min=0)])
            a = torch.where(undo, (a + 1) % tq.n_actions, a)
            active = t < length
            states = torch.where(active[:, None], tq.step(states, a), states)
            last = torch.where(active, a, last)
        return states, self._landing_value(states)
