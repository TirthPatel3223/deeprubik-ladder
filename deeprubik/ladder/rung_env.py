"""One rung of a ladder as an ``Env``: the quotient's dynamics on a torch device."""
from __future__ import annotations

import numpy as np
import torch

from deeprubik.base.env import Encoding, Env, Expansion, default_device
from deeprubik.ladder.quotient import Quotient


class RungEnv(Env):
    """States are (N, S) uint8 feature vectors, actions the rung's macros. Every action is always possible."""
    goal_name = "plain"

    def __init__(self, quotient: Quotient, device: str | torch.device | None = None) -> None:
        self.q = quotient
        self.device = torch.device(device if device is not None else default_device())
        a, s, c = quotient.n_actions, quotient.n_slots, quotient.n_classes
        self.n_actions, self.n_slots, self.n_classes = a, s, c
        self.encoding = Encoding(s, c)
        self.src = torch.as_tensor(quotient.src, dtype=torch.long, device=self.device)                    # (A, S)
        self.lut = torch.as_tensor(quotient.lut_bytes.reshape(-1), dtype=torch.uint8, device=self.device)   # (A * S * C,)
        self.base = (torch.arange(a, device=self.device)[:, None] * (s * c)
                     + torch.arange(s, device=self.device)[None, :] * c)                                  # (A, S)
        self.goal = torch.as_tensor(quotient.goal, dtype=torch.uint8, device=self.device)
        self.costs = torch.as_tensor(quotient.costs, dtype=torch.float32, device=self.device)
        self.inverse = torch.as_tensor(quotient.actions.inverse, dtype=torch.long, device=self.device)
        gen = torch.Generator().manual_seed(20260713)
        self.hash_vec = torch.randint(1, 2**62, (s,), dtype=torch.int64, generator=gen).to(self.device)

    # -- dynamics ----------------------------------------------------------------------------------------------------
    def step_all(self, states: torch.Tensor) -> torch.Tensor:
        """(N, S) -> (N, A, S): every state under every action."""
        return self.lut[states[:, self.src].long() + self.base[None]]

    def step(self, states: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        return self.lut[states.gather(1, self.src[moves]).long() + self.base[moves]]

    def step_one(self, states: torch.Tensor, action: int) -> torch.Tensor:
        """One action applied to every state."""
        return self.lut[states[:, self.src[action]].long() + self.base[action]]

    def expand(self, states: torch.Tensor) -> Expansion:
        n = states.shape[0]
        return Expansion(self.step_all(states).reshape(n * self.n_actions, -1), n, self.costs)

    def random_moves(self, states: torch.Tensor, last: torch.Tensor,
                     gen: torch.Generator | None = None) -> torch.Tensor:
        a = torch.randint(0, self.n_actions, (states.shape[0],), device=self.device, generator=gen)
        undo = (last >= 0) & (a == self.inverse[last.clamp(min=0)])
        return torch.where(undo, (a + 1) % self.n_actions, a)

    @property
    def reversible(self) -> bool:
        inverse, costs = self.q.actions.inverse, self.q.costs
        return bool((inverse >= 0).all() and (costs[inverse] == costs).all())

    # -- goal and hash -----------------------------------------------------------------------------------------------
    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        return (states == self.goal).all(dim=-1)

    def goal_batch(self, n: int) -> torch.Tensor:
        return self.goal.expand(n, self.n_slots).clone()

    def hash(self, states: torch.Tensor) -> torch.Tensor:
        return (states.long() * self.hash_vec).sum(dim=-1)

    # -- integer keys (exact tables) ---------------------------------------------------------------------------------
    def pack(self, states: torch.Tensor) -> torch.Tensor:
        """63-bit integer key of each state (requires ``q.packable``)."""
        q = self.q
        if q.pack_mode == "sparse":
            rows, cols = torch.nonzero(states != q._bulk, as_tuple=True)          # row-major: slots in order
            assert rows.numel() == states.shape[0] * q._k, "a state off the rung's bulk class count"
            codes = cols * q.n_classes + states[rows, cols].long()
            powers = torch.as_tensor(q._pow.astype(np.int64), device=states.device)
            return (codes.view(-1, q._k) * powers).sum(dim=-1)
        return (states.long() * self._multipliers()).sum(dim=-1)

    def unpack(self, keys: torch.Tensor) -> torch.Tensor:
        q = self.q
        rest = keys.clone()
        if q.pack_mode == "sparse":
            out = torch.full((keys.shape[0], self.n_slots), q._bulk, dtype=torch.uint8, device=keys.device)
            rows = torch.arange(keys.shape[0], device=keys.device)
            for _ in range(q._k):
                d = rest % q._b
                rest = rest // q._b
                out[rows, d // q.n_classes] = (d % q.n_classes).to(torch.uint8)
            return out
        out = torch.empty((keys.shape[0], self.n_slots), dtype=torch.uint8, device=keys.device)
        for s, radix in enumerate(q.radix.tolist()):
            out[:, s] = (rest % radix).to(torch.uint8)
            rest = rest // radix
        return out

    def _multipliers(self) -> torch.Tensor:
        if not hasattr(self, "_mult"):
            assert self.q.packable, "feature vectors of this rung do not fit in 63 bits"
            self._mult = torch.as_tensor(self.q._mult.astype(np.int64), device=self.device)
        return self._mult
