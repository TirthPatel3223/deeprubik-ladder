"""What a search or a trainer needs to know about a puzzle: a batched, implicit graph.

An ``Env`` is one graph to solve: a rung of a ladder, the shape rung of a bandaged puzzle, a phase of the whole puzzle.
States are the rows of an integer tensor and every method takes a whole batch, so the same search, the same Bellman
backup and the same random walks serve all of them (``deeprubik.pathfinding``, ``deeprubik.updaters``).

Two kinds differ only in ``expand``. In a rung every action is always possible, so each state has the same children
columns. In a bandaged puzzle some moves are blocked in some states; a blocked move is not a child at all, it is
neither a self-loop nor penalised. ``Expansion`` hides the difference.

Names: an **action** is a column 0 .. A-1 (what a Q network has an output for); a **move** is what ``step`` applies and
what a solution is made of. They are the same number in a rung. In a bandaged puzzle the action is the grip and turn a
player names, and the move is the turn it makes in that shape.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import torch

ValueFn = Callable[[torch.Tensor], torch.Tensor]                                # states (N, S) -> cost-to-go (N,)
QVFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]              # states (N, S) -> V (N,), Q (N, A)

INF = float("inf")


@dataclass(frozen=True)
class Encoding:
    """How a state is given to a network: the sum of one learned vector per slot.

    ``one_hot`` tells the slots apart (slot s holding class c has its own vector). Otherwise a state is a set: slot
    order does not matter, as for look-alike pieces described by the poses they occupy."""
    n_slots: int
    n_classes: int
    one_hot: bool = True

    @property
    def n_vectors(self) -> int:
        return self.n_slots * self.n_classes if self.one_hot else self.n_classes


@dataclass
class Expansion:
    """The children of ``n`` states, flattened to ``M`` rows. With ``rows`` None every state has all ``A`` children and
    child m belongs to parent m // A; otherwise ``rows`` and ``actions`` say which children exist."""
    states: torch.Tensor                 # (M, S)
    n: int
    costs: torch.Tensor                  # (A,) cost of each action
    rows: torch.Tensor | None = None     # (M,) parent of each child
    actions: torch.Tensor | None = None  # (M,) action of each child
    moves: torch.Tensor | None = None    # (M,) move of each child, when it is not the action

    @property
    def n_actions(self) -> int:
        return self.costs.shape[0]

    def parents(self) -> torch.Tensor:
        if self.rows is not None:
            return self.rows
        return torch.arange(self.n, device=self.states.device).repeat_interleave(self.n_actions)

    def action_ids(self) -> torch.Tensor:
        if self.actions is not None:
            return self.actions
        return torch.arange(self.n_actions, device=self.states.device).repeat(self.n)

    def move_ids(self) -> torch.Tensor:
        return self.moves if self.moves is not None else self.action_ids()

    def child_costs(self) -> torch.Tensor:
        """(M,) cost of the action that made each child."""
        return self.costs.repeat(self.n) if self.actions is None else self.costs[self.actions]

    def table(self, values: torch.Tensor, blocked: float = INF) -> torch.Tensor:
        """Per-child values as (n, A), ``blocked`` where there is no such child."""
        if self.rows is None:
            return values.reshape(self.n, self.n_actions)
        out = torch.full((self.n, self.n_actions), blocked, dtype=values.dtype, device=values.device)
        out[self.rows, self.actions] = values
        return out

    def backup(self, values: torch.Tensor) -> torch.Tensor:
        """(n,) the Bellman backup: min over the children of cost + value (infinite for a state with none)."""
        if self.rows is None:
            return (self.costs[None, :] + values.reshape(self.n, self.n_actions)).min(dim=1).values
        out = torch.full((self.n,), INF, device=values.device)
        return out.scatter_reduce_(0, self.rows, self.costs[self.actions] + values, reduce="amin")


class Env(ABC):
    """One graph to solve (module docstring). ``goal_value`` is None, or gives the cost still to pay at a goal state
    when the goal is a set of states that are not worth the same (``deeprubik.ladder.landing``)."""
    device: torch.device
    encoding: Encoding
    n_actions: int
    costs: torch.Tensor                  # (A,) float
    goal_value: ValueFn | None = None
    can_block: bool = False              # some actions are impossible in some states
    goal_name: str = "plain"             # the goal's lever string, kept in its networks' files
    expand_chunk: int = 1 << 15          # states whose children a search makes at once

    # -- the graph ---------------------------------------------------------------------------------------------------
    @abstractmethod
    def goal_batch(self, n: int) -> torch.Tensor:
        """n copies of the solved state."""

    @abstractmethod
    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        """(N,) bool."""

    @abstractmethod
    def hash(self, states: torch.Tensor) -> torch.Tensor:
        """(N,) 64-bit hash, equal for equal states. Collisions are possible but rare: callers that need certainty
        replay the solution on the puzzle's own simulator."""

    @abstractmethod
    def step(self, states: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        """states[i] after moves[i]. Where ``can_block``, a negative move leaves the state as it is."""

    @abstractmethod
    def expand(self, states: torch.Tensor) -> Expansion:
        """Every child of every state."""

    def moves(self, states: torch.Tensor) -> torch.Tensor | None:
        """(N, A) the move each action makes, negative where it is blocked; None when every action is its own move and
        never blocked."""
        return None

    def starts(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Where random walks start, and what each start is worth: the goal, worth 0."""
        return self.goal_batch(n), torch.zeros(n, device=self.device)

    @abstractmethod
    def random_moves(self, states: torch.Tensor, last: torch.Tensor,
                     gen: torch.Generator | None = None) -> torch.Tensor:
        """A random move for each state that does not undo ``last`` (-1: no last move), -1 where none is possible."""

    @property
    @abstractmethod
    def reversible(self) -> bool:
        """Every move can be undone at the same cost, so the cost of a walk also bounds the way back."""

    # -- shared ------------------------------------------------------------------------------------------------------
    @property
    def scale(self) -> float:
        """The mean action cost: the unit network outputs and losses are measured in."""
        return float(self.costs.mean())

    @property
    def uniform_cost(self) -> bool:
        return bool((self.costs == self.costs[0]).all())

    def goal_mask(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(is it a goal, what a goal is worth): 0, or ``goal_value`` of the goal states."""
        at = self.is_goal(states)
        worth = torch.zeros(states.shape[0], device=states.device)
        if self.goal_value is not None and bool(at.any()):
            worth[at] = self.goal_value(states[at]).reshape(-1).float()
        return at, worth

    def with_goal(self, states: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """``values`` with every goal state's replaced by what the goal is worth."""
        at, worth = self.goal_mask(states)
        return torch.where(at, worth, values)

    def move_costs(self, moves: torch.Tensor) -> torch.Tensor:
        """Cost of each move (the action's, unless the environment names moves differently)."""
        return self.costs[moves]

    def follow(self, start: torch.Tensor, moves: list[int]) -> torch.Tensor:
        """The states along a path: (len(moves) + 1, S), the start first."""
        path = [start.reshape(1, -1)]
        for m in torch.as_tensor(moves, dtype=torch.long, device=self.device).reshape(-1, 1):
            path.append(self.step(path[-1], m))
        return torch.cat(path)


def default_device() -> str:
    """The GPU when there is one, otherwise the CPU (slow, but a trained ladder still loads and solves)."""
    return "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
