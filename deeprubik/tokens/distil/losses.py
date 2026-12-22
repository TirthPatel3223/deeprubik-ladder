"""What a student is fitted to: its teacher's values of states and of their children."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from deeprubik.base.updater import Loss
from deeprubik.tokens.distil.config import FitConfig
from deeprubik.tokens.distil.pools import Pool, to_device
from deeprubik.tokens.qlearning import rank_loss
from deeprubik.tokens.tasks import DistilTask
from deeprubik.tokens.value import Encoded, TokenValue

Q_CHILDREN = 1 << 17                 # most Q outputs (parents times actions) of one phase in a micro-batch


class DistilLoss:
    """The loss of one puzzle's micro-batch, in that puzzle's own cost units.

    V: a Huber loss on r = V - H, over half pool states and half children of pool states (the teacher's best child, or a random
    possible one), so that the network learns the differences between siblings, which is what a search ranks.
    Q: with ``q_weight``, the head's outputs for the pool states' actions, from the encoder pass V already made.

    Which rows are drawn, which of their children are random and what phase each parent is in are decided on the host, so nothing
    here makes the CPU wait for the GPU (166 waits a step before, with the GPU about 60% busy)."""

    def __init__(self, task: DistilTask, value: TokenValue, cfg: FitConfig) -> None:
        self.task, self.env, self.value, self.cfg = task, task.env, value, cfg
        self.mean_cost = [float(costs.float().mean()) for costs in self.env.phase_costs]

    def __call__(self, pool: Pool, n: int, rung_weights: np.ndarray | None = None) -> Loss:
        env, value, scale = self.env, self.value, self.env.scale
        rows = pool.draw(n, rung_weights)
        on_device = to_device(rows, env.device)
        half = n // 2
        parents = pool.states[on_device[:half]]
        kids, kids_v = self._children(pool, rows[half:], on_device[half:])
        states, target = torch.cat([parents, kids]), torch.cat([pool.v[on_device[:half]], kids_v])
        with value.autocast():
            encoded = value.encode(states)
        target = torch.where(env.is_goal(states), torch.zeros_like(target), target)
        v = F.smooth_l1_loss(encoded.r.float() / scale, (target - value.potential(states)) / scale)
        if self.cfg.q_weight <= 0:
            return Loss(v, {"v": v})
        q = self.q_loss(pool, rows[:half], parents, encoded)
        return Loss(v + self.cfg.q_weight * q, {"v": v, "q": q}, v)

    def _children(self, pool: Pool, rows: np.ndarray, on_device: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One child of each of these pool states, and the teacher's value of it."""
        env, device = self.env, self.env.device
        parents, actions, v = pool.states[on_device], pool.best[on_device].clone(), pool.best_v[on_device].clone()
        random = np.flatnonzero(np.random.random_sample(rows.size) >= self.cfg.best_child)
        phase = pool.row_phase[rows]
        for k in np.unique(phase[random]).tolist():
            some = to_device(random[phase[random] == k], device)
            legal = env.legal(parents[some], k)
            if legal is None:
                pick = torch.randint(0, env.phase_actions[k].shape[0], (some.numel(),), device=device)
            else:
                pick = torch.multinomial(legal.float(), 1).reshape(-1)
            actions[some] = env.phase_actions[k][pick]
        kids, entry = env.enter(env.step(parents, actions), to_device(phase, device))
        v = v - entry                                            # a label counts the words of the phase a child enters
        if random.size:
            some = to_device(random, device)
            with torch.no_grad():
                v.index_copy_(0, some, self.task.teacher(kids[some]).to(v.dtype))
        return kids, v

    def q_loss(self, pool: Pool, rows: np.ndarray, parents: torch.Tensor, encoded: Encoded) -> torch.Tensor:
        """Q's loss on ``parents`` (the pool rows ``rows``, the first of the encoded states), over their possible actions: Huber
        on the centred Q (siblings against each other) and on the absolute Q, and the listwise ranking loss."""
        assert pool.q is not None, "the pool was labelled without the values of every action"
        cfg, scale, device = self.cfg, self.env.scale, self.env.device
        total: torch.Tensor | float = 0.0
        used = 0
        for (k, start, stop), q_all in zip(pool.slices, pool.q):
            here = np.flatnonzero((rows >= start) & (rows < stop))
            if here.size == 0:
                continue
            here = here[:max(1, Q_CHILDREN // q_all.shape[1])]                   # the rows are shuffled: a random part
            target = q_all[to_device(rows[here] - start, device)].float()
            at = to_device(here, device)
            part = Encoded(encoded.view, encoded.shown[at], encoded.tokens[at], encoded.pooled[at], encoded.r[at])
            q, _ = self.value.q_values(parents[at], k, grad=True, encoded=part)
            legal = torch.isfinite(target)
            count, per_row = legal.sum(), legal.sum(1, keepdim=True).clamp(min=1)
            zero = torch.zeros_like(q)
            q0, t0 = torch.where(legal, q, zero), torch.where(legal, target, zero)
            dq = torch.where(legal, q0 - q0.sum(1, keepdim=True) / per_row, zero)
            dt = torch.where(legal, t0 - t0.sum(1, keepdim=True) / per_row, zero)
            centred = F.smooth_l1_loss(dq / scale, dt / scale, reduction="sum") / count
            absolute = F.smooth_l1_loss(q0 / scale, t0 / scale, reduction="sum") / count
            far = torch.full_like(q, 1e4)                                        # no weight in either softmax
            rank = rank_loss(torch.where(legal, q, far), torch.where(legal, target, far), cfg.rank_tau * self.mean_cost[k])
            total = total + here.size * (centred + cfg.q_absolute * absolute + cfg.rank_weight * rank)
            used += here.size
        return torch.as_tensor(total / max(1, used), device=device)
