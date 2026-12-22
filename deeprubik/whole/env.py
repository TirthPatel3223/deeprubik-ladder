"""The whole puzzle on a torch device: which phase a state is in, and what it may do there."""
from __future__ import annotations

from abc import abstractmethod
from typing import NamedTuple

import numpy as np
import torch

from deeprubik.base.env import Env, Expansion
from deeprubik.ladder.rung_env import RungEnv
from deeprubik.sim.legality import TorchLegality
from deeprubik.whole.puzzle import WholePuzzle


class Entered(NamedTuple):
    """States after the words that the phases they enter start with (``WholePuzzle.entry_word``)."""
    states: torch.Tensor
    cost: torch.Tensor                           # (N,) of those words; infinite for a state no word helps
    word: torch.Tensor                           # (N,) index in ``words``
    words: list[tuple[int, ...]]                 # the first one is (), no word


class PhasedDynamics(Env):
    """What every whole-puzzle environment offers besides an ``Env``: phases, and work done phase by phase.

    ``phase_actions[k]`` are the actions a state in phase k may take and ``phase_costs[k]`` what they cost there (with the
    off-rung penalty); ``walk_actions[k]`` are rung k's own actions, which training walks use. All states of a phase have the
    same actions, so the phased search and its targets make them with ``children`` and ``legal``. ``expand`` gives the same
    graph as any other ``Env``, a state's children being those its phase allows, so the package's other searches and targets
    also run on the whole puzzle. Slots 0 .. ``n_slots`` of a state are its whole feature vector."""
    can_block = True
    wp: WholePuzzle
    K: int                                       # number of phases
    n_slots: int
    ranges: list[tuple[int, int]]                # slots of each rung
    phase_actions: list[torch.Tensor]
    phase_costs: list[torch.Tensor]
    walk_actions: list[torch.Tensor]
    walk_inverse: list[torch.Tensor]
    inverse: torch.Tensor

    @abstractmethod
    def unsolved(self, states: torch.Tensor) -> torch.Tensor:
        """(N, K) number of each rung's slots that are off their goal value."""

    @abstractmethod
    def children(self, states: torch.Tensor, k: int) -> torch.Tensor:
        """(n, W) -> (n, A_k, W): every state under every action of phase k."""

    @abstractmethod
    def legal(self, states: torch.Tensor, k: int) -> torch.Tensor | None:
        """(n, A_k) bool: which of phase k's actions are possible in each state; None when all of them always are."""

    @abstractmethod
    def legal_walk(self, states: torch.Tensor, k: int) -> torch.Tensor | None:
        """(n, W_k) bool: the same for rung k's own actions."""

    def phase(self, states: torch.Tensor | None = None, unsolved: torch.Tensor | None = None) -> torch.Tensor:
        """(N,) first rung that is not solved; K for the goal."""
        if unsolved is None:
            assert states is not None, "give the states or their unsolved counts"
            unsolved = self.unsolved(states)
        wrong = unsolved > 0
        first = torch.argmax(wrong.to(torch.int32), dim=1)
        return torch.where(wrong.any(1), first, torch.full_like(first, self.K))

    # -- entering a phase --------------------------------------------------------------------------------------------
    def entering(self, states: torch.Tensor, came_from: int | torch.Tensor) -> Entered | None:
        """``states``, one action after states of phase ``came_from`` (-1: the start of a search), after the words their new
        phases start with. None when no state needs one. Under a mask looser than ``rung`` an action can also undo such a word
        within a phase, and then every state of it is tested."""
        entries = self.wp.entries
        if not entries or states.shape[0] == 0:
            return None
        phase = self.phase(states)
        tested = torch.zeros(self.K + 1, dtype=torch.bool, device=self.device)
        tested[list(entries)] = True
        rows = tested[phase]
        if self.wp.mask == "rung":
            rows &= phase > came_from
        rows = torch.nonzero(rows).reshape(-1)
        words, index = [()], {(): 0}
        cost = torch.zeros(states.shape[0], device=self.device)
        word = torch.zeros(states.shape[0], dtype=torch.long, device=self.device)
        while rows.numel():
            now = phase[rows]
            vecs = states[rows, :self.n_slots].cpu().numpy()
            plans = [self.wp.entry_word(k, vec) for k, vec in zip(now.tolist(), vecs)]
            lost = np.array([plan is None for plan in plans])
            if lost.any():
                cost[rows[torch.as_tensor(lost, device=self.device)]] = float("inf")
            groups: dict[tuple[int, ...], list[int]] = {}
            for i, plan in enumerate(plans):
                if plan:
                    groups.setdefault(plan, []).append(i)
            if not groups:
                break
            changed = []
            states = states.clone()
            for plan, members in groups.items():
                some = rows[torch.as_tensor(members, device=self.device)]
                for a in plan:
                    states[some] = self.step(states[some], torch.full_like(some, a))
                    cost[some] += self.costs[a]
                for before in torch.unique(word[some]).tolist():      # more than one phase can be entered at once
                    joined = words[before] + plan
                    if joined not in index:
                        index[joined] = len(words)
                        words.append(joined)
                    word[some[word[some] == before]] = index[joined]
                changed.append(some)
            rows = torch.cat(changed)                            # a word can finish its phase by chance, and enter the next
            after = self.phase(states[rows])
            on = tested[after] & (after > phase[rows])
            phase[rows] = after
            rows = rows[on]
        return None if len(words) == 1 and not bool(torch.isinf(cost).any()) else Entered(states, cost, word, words)

    def enter(self, states: torch.Tensor, came_from: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | float]:
        """``entering`` for whoever only values the states: them, and the cost to add to their values."""
        entered = self.entering(states, came_from)
        return (states, 0.0) if entered is None else (entered.states, entered.cost)

    # -- as any other environment ------------------------------------------------------------------------------------
    def moves(self, states: torch.Tensor) -> torch.Tensor:
        """(N, A) each action itself where the state's phase allows it, -1 elsewhere."""
        phase = self.phase(states)
        every = torch.arange(self.n_actions, device=self.device)[None, :]
        return torch.where(self._allowed(states, [phase == k for k in range(self.K)]), every, -1)

    def _allowed(self, states: torch.Tensor, takes: list[torch.Tensor]) -> torch.Tensor:
        """(N, A) bool: the possible actions of every phase k whose actions a state takes (``takes[k]``, (N,) bool)."""
        out = torch.zeros((states.shape[0], self.n_actions), dtype=torch.bool, device=self.device)
        for k, actions in enumerate(self.phase_actions):
            rows = torch.nonzero(takes[k]).reshape(-1)
            if rows.numel():
                legal = self.legal(states[rows], k)
                out[rows[:, None], actions[None, :]] = True if legal is None else legal
        return out

    def expand(self, states: torch.Tensor) -> Expansion:
        if self.wp.entries:
            raise NotImplementedError("this puzzle's phases start with words (WholePuzzle.entries): search it with beam_phased")
        if any(p.penalty is not None for p in self.wp.phases):
            raise NotImplementedError("an off-rung penalty makes an action's cost depend on the phase: use children()")
        rows, actions = torch.nonzero(self.moves(states) >= 0, as_tuple=True)
        return Expansion(self.step(states[rows], actions), states.shape[0], self.costs, rows, actions)

    def random_moves(self, states: torch.Tensor, last: torch.Tensor,
                     gen: torch.Generator | None = None) -> torch.Tensor:
        """Uniform among the actions the state's phase allows, undoing the last one only when nothing else is possible. The
        goal has no phase: a walk leaves it by any action."""
        phase = self.phase(states)
        allowed = self._allowed(states, [(phase == k) | (phase == self.K) for k in range(self.K)])
        undo = torch.zeros_like(allowed)
        inverse = torch.where(last >= 0, self.inverse[last.clamp(min=0)], last)
        rows = torch.nonzero(inverse >= 0).reshape(-1)
        undo[rows, inverse[rows]] = True
        choice = allowed & ~undo
        choice = torch.where(choice.any(dim=1, keepdim=True), choice, allowed)
        some = choice.any(dim=1)
        pick = torch.multinomial(choice.float() + (~some)[:, None].float(), 1, generator=gen).squeeze(1)
        return torch.where(some, pick, torch.full_like(last, -1))

    @property
    def reversible(self) -> bool:
        """Undoing a walk is not always allowed: an action can solve a later rung by accident and change the phase, and the
        phase allows other actions."""
        return False


class PhasedEnv(PhasedDynamics, RungEnv):
    """``WholePuzzle.quotient`` on a torch device: states are whole feature vectors."""

    def __init__(self, wp: WholePuzzle, device: str | torch.device | None = None) -> None:
        super().__init__(wp.quotient, device)
        self.wp, self.K = wp, wp.n_phases

        def ids(values) -> torch.Tensor:
            return torch.as_tensor(values, dtype=torch.long, device=self.device)

        self.ranges = [(p.start, p.stop) for p in wp.phases]
        self.phase_actions = [ids(p.actions) for p in wp.phases]
        self.walk_actions = [ids(p.walk) for p in wp.phases]
        self.walk_inverse = [ids(p.walk_inverse) for p in wp.phases]
        self.phase_costs = [self.costs[i] if p.penalty is None else
                            self.costs[i] + torch.as_tensor(p.penalty, device=self.device)
                            for i, p in zip(self.phase_actions, wp.phases)]
        self._src = [self.src[i] for i in self.phase_actions]
        self._base = [self.base[i] for i in self.phase_actions]
        self.legality = None if wp.legality is None else TorchLegality(wp.legality, self.device)

    # -- phases ------------------------------------------------------------------------------------------------------
    def unsolved(self, states: torch.Tensor) -> torch.Tensor:
        wrong = states != self.goal
        return torch.stack([wrong[:, a:b].sum(1) for a, b in self.ranges], 1)

    def children(self, states: torch.Tensor, k: int) -> torch.Tensor:
        return self.lut[states[:, self._src[k]].long() + self._base[k][None]]

    def legal(self, states: torch.Tensor, k: int) -> torch.Tensor | None:
        return None if self.legality is None else self.legality.legal(states, self.phase_actions[k])

    def legal_walk(self, states: torch.Tensor, k: int) -> torch.Tensor | None:
        return None if self.legality is None else self.legality.legal(states, self.walk_actions[k])
