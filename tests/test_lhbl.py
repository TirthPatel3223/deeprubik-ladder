"""Search-based targets (deeprubik/pathfinding/limited_horizon.py), checked on a rung whose true distances are known."""
from __future__ import annotations

import heapq

import numpy as np
import pytest
import torch

from deeprubik.heuristics import RungValue, load_heuristic
from deeprubik.ladder.coset_table import build_table
from deeprubik.ladder.quotient import ActionSet, Quotient
from deeprubik.ladder.rung_env import RungEnv
from deeprubik.pathfinding.limited_horizon import limited_horizon_search
from tests.small_nets import make_value

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def rung(toy):
    _, model, st = toy
    q = Quotient([st.feature(0, "full")], ActionSet.primitives(model))
    return q, RungEnv(q, DEVICE), build_table(q)


def distances(rung, states: torch.Tensor) -> torch.Tensor:
    q, _, table = rung
    pos, found = table.lookup(q.pack(states.cpu().numpy()))
    assert found.all()
    return torch.as_tensor(table.dist[pos], dtype=torch.float32, device=states.device)


def noisy_heuristic(rung, scale: float, noise: float):
    """scale * the true distance, plus a jitter that depends only on the state (so f never ties)."""
    _, tq, _ = rung

    def h(states: torch.Tensor) -> torch.Tensor:
        jitter = (tq.hash(states) % 1_000_003).float() / 1_000_003 * noise
        v = scale * distances(rung, states) + jitter
        return torch.where(tq.is_goal(states), torch.zeros_like(v), v)

    return h


def random_states(rung, n: int, seed: int) -> torch.Tensor:
    q, tq, table = rung
    rows = np.random.default_rng(seed).integers(0, len(table), n)
    return torch.as_tensor(q.unpack(table.keys[rows]), device=tq.device)


def reference_search(rung, h_fn, start: np.ndarray, expansions: int, weight: float):
    """The same search one node at a time: a heap and a closed set, then the backup over the search graph."""
    q, tq, _ = rung
    key, cache = (lambda s: s.tobytes()), {}

    def h(s: np.ndarray) -> float:
        if key(s) not in cache:
            cache[key(s)] = float(h_fn(torch.as_tensor(s[None], device=tq.device))[0])
        return cache[key(s)]

    goal = lambda s: bool(q.is_goal(s[None])[0])  # noqa: E731
    node_of, nodes, gs, heap, order = {}, [], [], [], 0
    state, g = start, 0.0
    for t in range(expansions):
        if t:
            while heap and key(heap[0][2]) in node_of:
                heapq.heappop(heap)
            if not heap:
                break
            _, _, state, g = heapq.heappop(heap)
            if goal(state):                              # the goal's turn: the search is over
                break
        node_of[key(state)] = len(nodes)
        nodes.append(state)
        gs.append(g)
        if goal(state):
            break
        for a, kid in enumerate(q.step_all(state[None])[0]):
            if key(kid) not in node_of:
                cost = g + float(q.costs[a])
                f = float(np.float32(weight) * np.float32(cost) + np.float32(h(kid)))
                heapq.heappush(heap, (f, order, kid, cost))
                order += 1

    kids = [q.step_all(s[None])[0] for s in nodes]
    one = [0.0 if goal(s) else min(q.costs[a] + (0.0 if goal(c) else h(c)) for a, c in enumerate(kids[i]))
           for i, s in enumerate(nodes)]
    value = [0.0 if goal(s) else np.inf for s in nodes]
    for _ in range(len(nodes) + 1):
        for i, s in enumerate(nodes):
            if not goal(s):
                value[i] = min(q.costs[a] + (0.0 if goal(c) else value[node_of[key(c)]] if key(c) in node_of else h(c))
                               for a, c in enumerate(kids[i]))
    return np.stack(nodes), np.array(gs), np.array(one), np.array(value)


@pytest.mark.parametrize("weight", [0.0, 0.3, 1.0])
def test_matches_a_search_done_one_node_at_a_time(rung, weight) -> None:
    _, tq, _ = rung
    h = noisy_heuristic(rung, scale=0.6, noise=4.0)
    walk = tq.goal_batch(2)                                        # the goal itself, and a neighbour of it
    walk[1] = tq.step_one(walk[1:], 0)[0]
    starts = torch.cat([walk, random_states(rung, 6, seed=3)])
    nodes = limited_horizon_search(tq, h, starts, expansions=40, weight=weight)
    for i in range(starts.shape[0]):
        states, g, one, value = reference_search(rung, h, starts[i].cpu().numpy(), 40, weight)
        n = len(states)
        assert int(nodes.valid[i].sum()) == n
        assert np.array_equal(nodes.states[i, :n].cpu().numpy(), states)
        assert np.allclose(nodes.one_step[i, :n].cpu().numpy(), one, atol=1e-4)
        assert np.allclose(nodes.backed_up[i, :n].cpu().numpy(), value, atol=1e-4)
        if weight > 0:        # with weight 0 two copies of one state have the same f, and either path may be taken
            assert np.allclose(nodes.g[i, :n].cpu().numpy(), g)


def test_a_state_is_expanded_once(rung) -> None:
    _, tq, _ = rung
    nodes = limited_horizon_search(tq, noisy_heuristic(rung, 0.5, 2.0), random_states(rung, 20, seed=4), expansions=60)
    for i in range(20):
        states = nodes.states[i][nodes.valid[i]]
        assert torch.unique(states, dim=0).shape[0] == states.shape[0]


def test_the_exact_value_is_a_fixed_point(rung) -> None:
    _, tq, _ = rung
    nodes = limited_horizon_search(tq, lambda s: distances(rung, s), random_states(rung, 200, seed=0), expansions=30)
    d = distances(rung, nodes.states[nodes.valid])
    assert torch.allclose(nodes.one_step[nodes.valid], d)
    assert torch.allclose(nodes.backed_up[nodes.valid], d)


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_the_backup_raises_low_values_further_than_one_step(rung, weight) -> None:
    """With half the true distance (never above it, and consistent) the backed-up target lies between the one-step
    target and the truth. It would equal the one-step target if expanded children still counted with their own h."""
    _, tq, _ = rung

    def half(states: torch.Tensor) -> torch.Tensor:
        return 0.5 * distances(rung, states)

    nodes = limited_horizon_search(tq, half, random_states(rung, 300, seed=1), expansions=50, weight=weight)
    keep = nodes.valid
    d = distances(rung, nodes.states[keep])
    one, deep = nodes.one_step[keep], nodes.backed_up[keep]
    assert bool((deep >= one - 1e-4).all()) and bool((deep <= d + 1e-4).all())
    assert float((deep > one + 0.5).float().mean()) > 0.2
    assert float((d - deep).mean()) < 0.9 * float((d - one).mean())


def test_a_search_ends_at_the_goal(toy) -> None:
    _, model, st = toy
    q = Quotient([st.feature(0, "full")], ActionSet.from_words(model, [(0,), model.invert_word((0,))]))
    tq = RungEnv(q, DEVICE)                                   # one face only: four states
    starts = tq.goal_batch(2)
    starts[1] = tq.step_one(tq.step_one(starts[1:], 0), 0)[0]       # two quarter turns from the goal
    nodes = limited_horizon_search(tq, lambda s: torch.zeros(s.shape[0], device=s.device), starts, expansions=10,
                                   weight=1.0)
    assert nodes.valid[0].sum() == 1 and nodes.backed_up[0, 0] == 0  # a start on the goal: nothing to search
    assert nodes.valid[1].sum() == 3                                 # itself and its two neighbours, then the goal
    assert torch.equal(nodes.backed_up[1, :3], torch.tensor([2.0, 1.0, 1.0], device=nodes.backed_up.device))
    assert not bool(tq.is_goal(nodes.states[1][nodes.valid[1]]).any())


SMALL = dict(res_dim=64, num_blocks=1, batch_size=512, states_per_update=4000, itrs_per_update=10, walk_max=20, force_sync=1,
             test_states=20, search_expansions=20)


@pytest.mark.parametrize("mode", ["lhbl", "search_one_step"])
def test_training_on_search_targets(rung, mode, tmp_path) -> None:
    q, env, _ = rung
    value = make_value(q, DEVICE, **{**SMALL, "target_mode": mode})
    assert value.env.reversible
    value.train(3, log=lambda _m: None)
    assert all("search_lift" in row for row in value.history)
    value.save(tmp_path / "rung.pt")
    assert RungValue.from_checkpoint(env, tmp_path / "rung.pt").up_cfg.target_mode == mode


def test_search_examples_come_from_searches_and_walks(rung) -> None:
    q, _, _ = rung
    value = make_value(q, DEVICE, **{**SMALL, "target_mode": "lhbl", "search_share": 0.5, "states_per_update": 2000})
    data = value.updater.new_data(0, 0.0)
    states, y = data.batches.main
    assert states.shape[0] == y.shape[0] == 2000                    # 1000 from searches, 1000 walk states
    d = distances(rung, states)
    assert bool((y[d == 0] == 0).all()) and bool((y[d > 0] > 0).all())
    assert set(data.stats) == {"search_lift", "search_raised"}


def test_a_checkpoint_from_before_the_refactor_loads(rung, tmp_path) -> None:
    """Those files have no kind, and only the settings that existed when they were written."""
    q, env, _ = rung
    value = make_value(q, DEVICE, **SMALL)
    value.train(1, log=lambda _m: None, checkpoint=tmp_path / "old.pt")
    data = torch.load(tmp_path / "old.pt", weights_only=False)
    data = {k: v for k, v in data.items() if k not in ("kind", "goal", "search", "scale", "trained_seconds", "path")}
    data["cfg"] = {k: v for k, v in data["cfg"].items() if not k.startswith(("search_", "target_mode", "lr_schedule"))}
    torch.save(data, tmp_path / "old.pt")
    again = load_heuristic(env, tmp_path / "old.pt")
    assert isinstance(again, RungValue) and again.up_cfg.target_mode == "one_step" and again.update == 1
    states = random_states(rung, 100, seed=9)
    assert torch.equal(again.value(states), value.value(states))
