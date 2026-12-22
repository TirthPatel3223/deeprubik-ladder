"""Goal values (deeprubik/ladder/landing.py): a rung whose goal is a set of states, each with a cost still to pay."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deeprubik.ladder.coset_table import build_table
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.quotient import ActionSet, Quotient
from deeprubik.ladder.rung_env import RungEnv
from deeprubik.ladder.specs import RungSpec
from deeprubik.pathfinding.beam import beam_search
from deeprubik.pathfinding.limited_horizon import limited_horizon_search
from deeprubik.updaters.backup import one_step_targets
from deeprubik.updaters.walks import random_walk
from tests.small_nets import make_value

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
C = 7.0                                            # a goal value


@pytest.fixture(scope="module")
def exact(toy):
    _, model, st = toy
    q = Quotient([st.feature(0, "full")], ActionSet.primitives(model))
    table = build_table(q)
    tq = RungEnv(q, DEVICE)

    def dist(states):
        pos, found = table.lookup(q.pack(states.cpu().numpy()))
        assert found.all()
        return torch.as_tensor(table.dist[pos], dtype=torch.float32, device=states.device)
    return q, tq, table, dist


def const(states):
    return torch.full((states.shape[0],), C, device=states.device)


class ConstantGoal(RungEnv):
    """A rung whose goal is worth C."""
    def goal_value(self, states):
        return torch.full((states.shape[0],), C, device=states.device)


def test_one_step_targets_with_a_goal_value_are_shifted(exact) -> None:
    """With h = distance + C and the goal worth C, the one-step targets are distance + C, and C at the goal."""
    q, _env, table, dist = exact
    value = make_value(ConstantGoal(q, DEVICE), res_dim=32, num_blocks=1)
    states, _ = value.updater.walks.ends(1000, longest=12)
    y = one_step_targets(value.env, states, lambda s: dist(s) + C)
    assert torch.allclose(y, dist(states) + C)
    assert value.value(value.env.goal_batch(3)).tolist() == [C] * 3


def test_limited_horizon_search_with_a_goal_value(exact) -> None:
    q, _env, _table, dist = exact
    env = ConstantGoal(q, DEVICE)
    starts, _ = random_walk(env, env.goal_batch(64), torch.full((64,), 9, device=env.device))
    nodes = limited_horizon_search(env, lambda s: dist(s) + C, starts, 12, 0.3)
    ok = nodes.valid
    want = dist(nodes.states[ok]) + C
    assert torch.allclose(nodes.backed_up[ok], want) and torch.allclose(nodes.one_step[ok], want)


def test_beam_search_counts_the_goal_value_and_picks_the_cheapest_landing(exact) -> None:
    """Goal = the first half of the slots solved; each landing costs the number of wrong slots in the rest. The total
    returned is the path's cost plus that, never more than reaching the full goal, and it is what the path really ends
    with."""
    q, _env, table, dist = exact
    half = q.n_slots // 2

    class HalfGoal(RungEnv):
        def is_goal(self, states):
            return (states[..., :half] == self.goal[:half]).all(dim=-1)

        def goal_value(self, states):
            return (states[:, half:] != self.goal[half:]).sum(dim=1).float()

    lq = HalfGoal(q, DEVICE)
    landing = lq.goal_value

    def h(states):                                  # no guidance: a wide beam then finds the cheapest total
        return torch.zeros(states.shape[0], device=states.device)

    rng = np.random.default_rng(1)
    rows = rng.integers(0, len(table), 30)
    for row in rows:
        start = torch.as_tensor(q.unpack(table.keys[row:row + 1])[0], device=DEVICE)
        if bool(lq.is_goal(start[None])[0]):
            continue
        found = beam_search(lq, h, start, width=4096, max_steps=60, weight=1.0)
        assert found is not None
        acts, total = found.moves, found.cost
        end = q.apply_word(start.cpu().numpy(), acts)
        end_t = torch.as_tensor(end[None], device=DEVICE)
        assert bool(lq.is_goal(end_t)[0])
        assert total == pytest.approx(float(q.costs[acts].sum()) + float(landing(end_t)[0]))
        assert total <= table.dist[row] + 1e-6        # the full goal is one of the landings, worth 0


LANDING_SPECS = [RungSpec("place", [(0, "multiset")], mode="learned", max_actions=16),
                 RungSpec("twist", [(0, "full")], mode="learned", max_actions=64)]
SMALL = dict(res_dim=128, num_blocks=1, batch_size=512, states_per_update=6000, itrs_per_update=30, force_sync=1, test_states=50)


def test_a_landing_rung_trains_and_solves_in_its_ladder(toy, tmp_path) -> None:
    """The last rung is trained first, then the one before it with a landing goal; a ladder built again from the cache loads
    both, and solves. The landing network's file is not taken for a plain one, or for another next rung."""
    puzzle, model, st = toy

    def build():
        return Ladder(model, st, LANDING_SPECS, mitm_radius=4, log=lambda _m: None).build(cache_dir=tmp_path)

    ladder = build()
    last = make_value(ladder.rung_env(1), walk_max=8, **SMALL)
    last.train(15, log=lambda _m: None)
    last.fingerprint = ladder.network_fingerprint(1)
    last.save(tmp_path / "rung01_twist.pt")
    ladder = build()
    assert ladder.rungs[1].heuristic is not None and ladder.rungs[0].heuristic is None

    goal = "landing.6nw"
    first = make_value(ladder.rung_env(0, goal), walk_max=20, target_mode="lhbl", search_expansions=5, **SMALL)
    states, bound = first.updater.walks.ends(2000)
    own = first.env.n_own
    assert first.env.next_walk == 6 and states.shape[1] > own
    starts, worth = first.env.starts(500)
    assert bool(first.env.is_goal(starts).all())                       # the next rung's moves keep this one solved
    assert torch.allclose(worth, first.env.goal_value(starts)) and 0.15 < float((worth == 0).float().mean()) < 0.6
    first.train(15, log=lambda _m: None)
    first.fingerprint = ladder.network_fingerprint(0, first.env.goal_name)
    assert first.fingerprint != ladder.network_fingerprint(0)
    first.save(tmp_path / "rung00_place.pt")

    ladder = build()
    assert ladder.ready() and ladder.rungs[0].heuristic.env.goal_name == goal
    assert not list(tmp_path.glob("*.stale-*"))
    rng = np.random.default_rng(0)
    for _ in range(5):
        state = puzzle.apply_word(puzzle.goal, rng.integers(0, 4, size=30).tolist())
        word, _ = ladder.solve(state, time_limit=60.0)
        assert np.array_equal(puzzle.apply_word(state, list(word)), puzzle.goal)


def test_a_landing_goal_needs_the_next_rungs_network(toy) -> None:
    _, model, st = toy
    ladder = Ladder(model, st, LANDING_SPECS, mitm_radius=4, log=lambda _m: None).build()
    with pytest.raises(ValueError, match="twist"):
        ladder.rung_env(0, "landing")
    with pytest.raises(ValueError, match="last rung"):
        ladder.rung_env(1, "landing")
