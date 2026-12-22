"""A round's labelled states of one puzzle, and the replay buffer of the student's own search states."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from deeprubik.tokens.distil.states import label
from deeprubik.tokens.tasks import DistilTask


def to_device(indices: np.ndarray, device: torch.device) -> torch.Tensor:
    """Host indices on the device without making the CPU wait for the GPU: copied from pinned memory, asynchronously. A copy from
    ordinary memory first waits for everything queued on the GPU."""
    t = torch.from_numpy(np.ascontiguousarray(indices, dtype=np.int64))
    return t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t.to(device)


@dataclass
class Pool:
    """Labelled states, grouped by phase. The states of the student's own searches come after the others."""
    states: torch.Tensor                             # (n, W)
    v: torch.Tensor                                  # (n,) the teacher's value
    best: torch.Tensor                               # (n,) the action the teacher rates cheapest ...
    best_v: torch.Tensor                             # (n,) ... and its value of that child
    slices: list[tuple[int, int, int]]               # (phase, first row, end row)
    q: list[torch.Tensor] | None = None              # per slice, the teacher's value of every action (rows, A_k)
    own_from: int | None = None                      # first row of the student's own states
    own_share: float = 0.0                           # share of a batch's pool states drawn from them

    def __post_init__(self) -> None:
        self.row_phase = np.zeros(len(self), dtype=np.int16)              # on the host: no GPU read to find it
        for k, start, stop in self.slices:
            self.row_phase[start:stop] = k

    def __len__(self) -> int:
        return self.states.shape[0]

    def draw(self, n: int, rung_weights: np.ndarray | None = None) -> np.ndarray:
        """``n`` row indices, shuffled: the first half of a batch are pool states, the second half parents of children.

        They are drawn on the host, so that what each row is is known without reading the GPU, which made the CPU wait dozens of
        times a step. Rows are uniform, or so many from each phase as ``rung_weights`` say; ``own_share`` of them are uniform
        over the student's own states."""
        if self.own_from is None:
            return self._draw(len(self), n, rung_weights)
        own = int(round(n * self.own_share))
        rows = np.concatenate([self._draw(self.own_from, n - own, rung_weights),
                               np.random.randint(self.own_from, len(self), own)])
        return rows[np.random.permutation(rows.size)]

    def _draw(self, stop: int, n: int, rung_weights: np.ndarray | None) -> np.ndarray:
        """``n`` of the rows before ``stop``."""
        if rung_weights is None:
            return np.random.randint(0, stop, n)
        some = [(k, a, b) for k, a, b in self.slices if b > a and b <= stop and k < len(rung_weights) and rung_weights[k] > 0]
        if not some:
            return np.random.randint(0, stop, n)
        share = np.asarray([rung_weights[k] for k, _, _ in some], dtype=float)
        counts = np.random.multinomial(n, share / share.sum())
        rows = np.concatenate([np.random.randint(a, b, int(c)) for (_, a, b), c in zip(some, counts) if c])
        return rows[np.random.permutation(rows.size)]


def labelled(task: DistilTask, states: torch.Tensor, keep_q: bool = False) -> Pool:
    """States with the teacher's labels. Goal states are left out: they have no actions, and V is 0 there by construction.
    ``keep_q`` also keeps the value of every action, in half precision (0.06 moves at values below 128)."""
    env = task.env
    parts: list[tuple[torch.Tensor, ...]] = []
    slices, q_all, start = [], [], 0
    for k, (x, v, q) in label(env, task.teacher, states, children=1 << 20).items():
        action = q.argmin(1)
        best_v = q.gather(1, action[:, None]).squeeze(1) - env.phase_costs[k][action].float()
        parts.append((x, v, env.phase_actions[k][action], best_v))
        slices.append((k, start, start + x.shape[0]))
        start += x.shape[0]
        if keep_q:
            q_all.append(q.half())
    return Pool(*(torch.cat(columns) for columns in zip(*parts)), slices, q_all if keep_q else None)


def make_pool(task: DistilTask, n: int, teacher_states: torch.Tensor | None, own: torch.Tensor | None = None,
              own_share: float = 0.0, keep_q: bool = False) -> Pool:
    """``n`` walk states and the teacher's search states, labelled, and after them the student's ``own`` states."""
    states = task.sampler.sample(n)
    if teacher_states is not None and teacher_states.numel():
        states = torch.cat([states, teacher_states.to(states.device)])
    pool = labelled(task, states, keep_q)
    if own is None or not own.numel() or own_share <= 0:
        return pool
    mine, at = labelled(task, own.to(states.device), keep_q), len(pool)
    return Pool(torch.cat([pool.states, mine.states]), torch.cat([pool.v, mine.v]), torch.cat([pool.best, mine.best]),
                torch.cat([pool.best_v, mine.best_v]), pool.slices + [(k, at + a, at + b) for k, a, b in mine.slices],
                None if pool.q is None or mine.q is None else pool.q + mine.q, at, own_share)


class ReplayBuffer:
    """The last ``size`` states of the student's own searches, on the CPU."""

    def __init__(self, size: int, states: torch.Tensor | None = None) -> None:
        self.size = size
        self.states = torch.empty(0, dtype=torch.uint8) if states is None else states.cpu()

    def __len__(self) -> int:
        return self.states.shape[0]

    def add(self, new: torch.Tensor) -> None:
        new = new.cpu()
        self.states = (torch.cat([self.states, new]) if self.states.numel() else new)[-self.size:].clone()

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """``n`` of them without repeats, or all if there are fewer."""
        return self.states[torch.randperm(len(self))[:n]].to(device)
