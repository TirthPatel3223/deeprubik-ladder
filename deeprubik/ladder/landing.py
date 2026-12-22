"""Landing-aware goals: a rung's cost-to-go that counts where it hands over to the next rung (2026-12-15).

A plain rung's value is the cost of solving this rung's pieces only. The ladder then solves the next rung from wherever
this one happened to end, so two ways of finishing this rung count the same even when one of them leaves the next rung
almost solved (on the Maltese Gear Cube a 10-move scramble comes back as ~400 moves this way).

With a landing goal a value is the cost to finish this rung AND then the next one::

    V(s) = min over paths p from s to a state l with this rung solved of  cost(p) + V_next(l)

where V_next is the next rung's trained value (frozen). The state is this rung's feature vector followed by the next
rung's, the actions are this rung's own, and a state is a goal when its own part is solved; the goal is then worth V_next
of the rest instead of 0. This is backward induction over the ladder: the last rung is trained first.

Everything specific to it is in ``LandingEnv``: what a goal is worth, and that walks start with the next rung scrambled by
its own actions (which keep this rung solved). Walking back is a path to a landing whose value is known, so a walk still
bounds its state's target from above. All the updaters and searches work on it unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from deeprubik.base.env import ValueFn
from deeprubik.base.levers import lever
from deeprubik.factories import goal_factory
from deeprubik.ladder.quotient import Quotient
from deeprubik.ladder.rung_env import RungEnv
from deeprubik.updaters.walks import random_walk


@dataclass
class PlainConfig:
    """A plain rung goal has no levers."""


@dataclass
class LandingConfig:
    """Where the walks of a landing-aware rung start: how scrambled the next rung is."""
    next_walk: int | None = lever(None, "nw", "longest scramble of the next rung, in its own actions; by default as long "
                                              "as the walks it was trained with")
    next_solved_share: float = lever(0.25, "nss", "share of the starts with the next rung solved, so the network sees "
                                                  "landings that finish both rungs at once (what a short scramble needs)")


@goal_factory.register("plain", PlainConfig, "a rung is worth 0 when its own pieces are solved")
def plain_env(cfg: PlainConfig, rung: Any, following: Any = None, device: str | None = None) -> RungEnv:
    return RungEnv(rung.quotient, device)


@goal_factory.register("landing", LandingConfig, "a solved rung is worth what the next rung then costs")
class LandingEnv(RungEnv):
    """``rung`` is the rung to train, ``following`` the next one, with its trained network (or ``next_value``)."""

    def __init__(self, cfg: LandingConfig, rung: Any, following: Any, device: str | None = None,
                 next_value: ValueFn | None = None) -> None:
        if following is None:
            raise ValueError(f"{rung.spec.name} is the last rung: it has no next rung to count the cost of")
        features = list(rung.features) + list(following.features)
        super().__init__(Quotient(features, rung.actions, name="landing"), device)
        self.goal_name = goal_factory.format("landing", cfg)
        self.next_env = RungEnv(Quotient(features, following.actions, name="landing-next"), self.device)
        self.n_own = sum(f.n_slots for f in rung.features)
        self.own_goal = self.goal[:self.n_own]
        if next_value is None:
            if following.heuristic is None:
                raise ValueError(f"the next rung ({following.spec.name}) has no trained network to value a landing with")
            next_value = following.heuristic.frozen()
        self._next_value = next_value
        self.next_solved_share = cfg.next_solved_share
        self.next_walk = cfg.next_walk if cfg.next_walk is not None else following.heuristic.walk_max

    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        return (states[..., :self.n_own] == self.own_goal).all(dim=-1)

    @torch.no_grad()
    def goal_value(self, states: torch.Tensor) -> torch.Tensor:
        """V_next of the next rung's part of states whose own part is solved."""
        return self._next_value(states[:, self.n_own:]).reshape(-1).float()

    @torch.no_grad()
    def starts(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """This rung solved and the next scrambled by 1 .. ``next_walk`` of its own actions (none for
        ``next_solved_share`` of them), and V_next of that scramble."""
        lengths = torch.randint(1, self.next_walk + 1, (n,), device=self.device)
        solved = torch.rand(n, device=self.device) < self.next_solved_share
        lengths = torch.where(solved, torch.zeros_like(lengths), lengths)
        states, _cost = random_walk(self.next_env, self.goal_batch(n), lengths, steps=self.next_walk)
        return states, self.goal_value(states)
