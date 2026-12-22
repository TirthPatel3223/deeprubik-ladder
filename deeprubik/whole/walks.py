"""Training states of a whole-puzzle network: stratified walks.

Pick a phase k, mix every later rung with a long walk of rung k+1's actions, then take a uniform 0 .. D_k of rung k's
actions. Each state then has the earlier rungs solved, rung k at a controlled depth and the later rungs mixed, which is how the
search meets states near the end of rung k.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from deeprubik.base.levers import lever
from deeprubik.updaters.walks import mixing_length
from deeprubik.whole.env import PhasedDynamics


@dataclass
class PhaseWalkConfig:
    """How long the stratified walks are, and how the states are shared among the phases. The three tuples are measured
    (``PhaseSampler.prepare``) when they are left empty."""
    walk_factor: float = lever(3.5, "wf", "walks are this many times the measured mixing length of a rung's actions")
    walk_min: int = lever(10, "wmin", "shortest longest-walk of a phase")
    walk_cap: int = lever(400, "wmax", "longest walk of a phase")
    excursion_share: float = lever(0.25, "ex", "share of the states that also take a few actions their phase allows, with a "
                                               "mask looser than rung, so the network sees what the search can step into")
    excursion_max: int = lever(3, "exn", "most of those extra actions")
    depths: tuple[int, ...] = ()             # per phase: longest walk with the phase's own actions
    mix_walks: tuple[int, ...] = ()          # per phase: a walk that mixes it and every later rung
    phase_weights: tuple[float, ...] = ()    # share of the training states per phase (default: in proportion to depths)


class PhaseSampler:
    """Stratified walks on any ``PhasedDynamics``: slots 0 .. n_slots of a state are the whole
    feature vector, and a state may carry more columns after them (``deeprubik.tokens.env.PairedEnv`` appends the visible
    state). The measured walk lengths are written into ``cfg``."""

    def __init__(self, env: PhasedDynamics, cfg: PhaseWalkConfig, log: Callable[[str], None] | None = None) -> None:
        self.env, self.cfg, self.device = env, cfg, env.device
        self.log = log or (lambda _msg: None)

    def prepare(self) -> PhaseSampler:
        """Measure what ``cfg`` leaves open: the walk lengths, and the phases' shares."""
        cfg = self.cfg
        if not cfg.depths or not cfg.mix_walks:
            self.measure_walks()
        if not cfg.phase_weights:
            depths = np.asarray(cfg.depths, dtype=float)
            cfg.phase_weights = tuple((depths / depths.sum()).tolist())
        return self

    def _pick(self, states: torch.Tensor, k: int, last: torch.Tensor) -> torch.Tensor:
        """A random action of rung k for each state (a position in ``walk_actions[k]``), never the undo of ``last``. Where
        moves can be blocked, uniformly among the possible ones (the undo only if nothing else is possible)."""
        env = self.env
        n = states.shape[0]
        n_act = env.walk_actions[k].shape[0]
        legal = env.legal_walk(states, k)
        if legal is None:
            pos = torch.randint(0, n_act, (n,), device=self.device)
            undo = (last >= 0) & (pos == env.walk_inverse[k][last.clamp(min=0)])
            return torch.where(undo, (pos + 1) % n_act, pos)
        weights = legal.float()
        inverse = env.walk_inverse[k][last.clamp(min=0)]
        rows = torch.nonzero((last >= 0) & (inverse >= 0)).reshape(-1)
        no_undo = weights.clone()
        no_undo[rows, inverse[rows]] = 0.0
        weights = torch.where(no_undo.sum(1, keepdim=True) > 0, no_undo, weights)
        return torch.multinomial(weights, 1).reshape(-1)

    @torch.no_grad()
    def walk(self, states: torch.Tensor, k: int, lengths: torch.Tensor | int) -> torch.Tensor:
        """Random walks with rung k's own actions, ``lengths[i]`` actions for state i, never undoing the last one."""
        env = self.env
        n = states.shape[0]
        if isinstance(lengths, int):
            lengths = torch.full((n,), lengths, device=self.device)
        last = torch.full((n,), -1, dtype=torch.long, device=self.device)
        for t in range(int(lengths.max()) if n else 0):
            pos = self._pick(states, k, last)
            active = t < lengths
            states = torch.where(active[:, None], env.step(states, env.walk_actions[k][pos]), states)
            last = torch.where(active, pos, last)
        return states

    @torch.no_grad()
    def excursions(self, states: torch.Tensor) -> torch.Tensor:
        """``excursion_share`` of the states take 1 .. ``excursion_max`` random actions their phase allows."""
        cfg, env = self.cfg, self.env
        if cfg.excursion_share <= 0 or env.wp.mask == "rung":
            return states
        n = states.shape[0]
        chosen = torch.rand(n, device=self.device) < cfg.excursion_share
        left = torch.where(chosen, torch.randint(1, cfg.excursion_max + 1, (n,), device=self.device),
                           torch.zeros(n, dtype=torch.long, device=self.device))
        for _ in range(cfg.excursion_max):
            phase = env.phase(states)
            for k, actions in enumerate(env.phase_actions):
                rows = torch.nonzero((phase == k) & (left > 0)).reshape(-1)
                if rows.shape[0]:
                    states[rows] = env.step(states[rows],
                                            actions[torch.randint(0, actions.shape[0], (rows.shape[0],), device=self.device)])
            left = left - 1
        return states

    @torch.no_grad()
    def match_curve(self, k: int, lo: int, hi: int, n_walks: int = 4096, max_len: int = 600) -> np.ndarray:
        """Fraction of slots lo:hi at their goal value after 1 .. max_len random actions of rung k from the goal."""
        env = self.env
        states = env.goal_batch(n_walks)
        goal = states[0, lo:hi].clone()
        last = torch.full((n_walks,), -1, dtype=torch.long, device=self.device)
        out = np.empty(max_len)
        for t in range(max_len):
            last = self._pick(states, k, last)
            states = env.step(states, env.walk_actions[k][last])
            out[t] = float((states[:, lo:hi] == goal).float().mean())
        return out

    def measure_walks(self) -> None:
        """Walk lengths from mixing measurements, as the autopilot chooses them: D_k = ``walk_factor`` x the mixing length of
        phase k's actions on rung k's own slots, and the mixing walk the same factor x their mixing length on the slots of rung
        k and every later rung."""
        cfg = self.cfg
        depths, mixes = [], []
        for k, p in enumerate(self.env.wp.phases):
            own = mixing_length(self.match_curve(k, p.start, p.stop))
            later = mixing_length(self.match_curve(k, p.start, self.env.n_slots))
            for lengths, mixing in ((depths, own), (mixes, later)):
                lengths.append(int(min(cfg.walk_cap, max(cfg.walk_min, round(cfg.walk_factor * mixing)))))
            self.log(f"  phase {k} [{p.name}]: {len(p.actions)} actions, mixes its own slots in {own} and the "
                     f"later ones in {later}; walks up to {depths[-1]}, mixing walk {mixes[-1]}")
        cfg.depths, cfg.mix_walks = tuple(depths), tuple(mixes)

    def mixed_unsolved(self, k: int, tail: int = 100) -> float:
        """Fraction of rung k's slots not at their goal value once rung k's own walks have mixed it."""
        p = self.env.wp.phases[k]
        return float(1.0 - self.match_curve(k, p.start, p.stop)[-tail:].mean())

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        """``n`` training states by stratified walks (module docstring), shuffled."""
        cfg = self.cfg
        weights = np.asarray(cfg.phase_weights)
        parts = []
        for k, m in enumerate(np.random.multinomial(n, weights / weights.sum()).tolist()):
            if m == 0:
                continue
            x = self.env.goal_batch(m)
            if k + 1 < self.env.K:
                x = self.walk(x, k + 1, cfg.mix_walks[k + 1])
            parts.append(self.walk(x, k, torch.randint(0, cfg.depths[k] + 1, (m,), device=self.device)))
        states = self.excursions(torch.cat(parts))
        return states[torch.randperm(states.shape[0], device=self.device)]
