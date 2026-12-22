"""Small token tasks and networks for tests."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch

from deeprubik.base.env import ValueFn
from deeprubik.ladder.ladder import Ladder
from deeprubik.puzzles.registry import get_puzzle
from deeprubik.puzzles.toy.two_face_corners import LADDER
from deeprubik.tokens.env import PairedEnv
from deeprubik.tokens.net import TokenNet, TokenNetConfig
from deeprubik.tokens.tasks import Task, TaskConfig, paired_env
from deeprubik.whole.sources import PuzzleSource
from tests.test_whole import exact_values

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NET_VARIANTS = [dict(), dict(generators=True), dict(generators=True, dec_layers=2), dict(dec_layers=1)]


def source(built: tuple, name: str = "toy", specs=LADDER, rung_costs=()) -> PuzzleSource:
    """A registered puzzle from its test fixture, with a ladder of its own."""
    puzzle, model, structure = built
    ladder = Ladder(model, structure, specs, mitm_radius=4, log=lambda _m: None).build()
    return PuzzleSource(name, "test", puzzle, ladder, get_puzzle("maltese" if name == "maltese" else "toy").placement(),
                        rung_costs=rung_costs)


def plain_task(where: PuzzleSource, pieces: bool = False) -> Task:
    """A task without a potential, so that a network's outputs are all its own."""
    return Task(where, paired_env(where, DEVICE, pieces), TaskConfig(baseline="none"))


def small_net(seed: int = 0, random_heads: bool = False, **settings) -> TokenNet:
    """``random_heads``: a fresh network's V and Q outputs are zero, which hides everything before them."""
    torch.manual_seed(seed)
    size = dict(d=32, layers=2, heads=4, d_effect=8, hidden=16, d_dec=16, dec_heads=2)
    net = TokenNet(TokenNetConfig(**{**size, **settings})).to(DEVICE)
    if random_heads:
        for last in (net.v2, net.a_out):
            torch.nn.init.normal_(last.weight, std=0.5)
    return net


def without_gradient(net: TokenNet) -> list[str]:
    """Parameters that no gradient has reached, except the biases that only add one constant to a softmax's scores: their
    gradient is zero up to rounding."""
    constant = {"rel_bias.bias", "pool.bias"} | (set() if net.cfg.generators else {"eff_bias.bias"})
    return [name for name, p in net.named_parameters()
            if name not in constant and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]


def exact_value(env: PairedEnv) -> ValueFn:
    """The exact cost-to-go under the mask, from value iteration over every state of the toy."""
    _, keys, cost = exact_values(env.wp)
    pack = env.wp.quotient.pack

    def value(states: torch.Tensor) -> torch.Tensor:
        at = np.searchsorted(keys, pack(env.features(states).cpu().numpy()))
        return torch.as_tensor(cost[at], dtype=torch.float32, device=states.device)

    return value


def random_state(puzzle, rng: np.random.Generator, moves: int = 200) -> np.ndarray:
    return puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, moves).tolist())


def built_here(make: Callable, *needs) -> object:
    """``make()``, or a skip if one of the files it needs is not on this machine."""
    missing = [str(path) for path in needs if not path.exists()]
    if missing:
        pytest.skip(f"not built here: {', '.join(missing)}")
    return make()
