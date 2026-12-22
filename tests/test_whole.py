"""One network for the whole puzzle (deeprubik/whole), checked on the toy puzzle against brute force.

The toy's two rungs (place the corners, then twist them) give a whole state of 12 slots and 29,160 reachable
states, few enough to compute the exact cost-to-go under the per-rung mask for every one of them."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from deeprubik.base.checkpoint import load_checkpoint
from deeprubik.base.trainer import TrainerConfig
from deeprubik.factories import search_factory
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.reach import Bridger
from deeprubik.nnets.resnet_fc import ResnetConfig, evaluate
from deeprubik.pathfinding.beam import beam_search
from deeprubik.puzzles.registry import get_puzzle
from deeprubik.puzzles.toy.two_face_corners import LADDER, STATE_COUNT
from deeprubik.tokens.tasks import paired_env
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.ladder_teacher import LadderTeacher
from deeprubik.whole.puzzle import WholePuzzle
from deeprubik.whole.search import phased_beam_search
from deeprubik.whole.shaping import Baseline, ShapingConfig
from deeprubik.whole.solver import WholeSolver
from deeprubik.whole.sources import PuzzleSource
from deeprubik.whole.value import WholeConfig, WholeValue
from deeprubik.whole.walks import PhaseSampler
from tests.small_nets import make_whole

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WALKS = dict(depths=(10, 10), mix_walks=(20, 20))
TINY = dict(res_dim=64, num_blocks=1, **WALKS)


def _quiet(_msg: str) -> None:
    pass


@pytest.fixture(scope="module")
def toy_ladder(toy):
    puzzle, model, st = toy
    return puzzle, Ladder(model, st, LADDER, mitm_radius=4, log=_quiet).build()


@pytest.fixture(scope="module")
def whole(toy_ladder):
    puzzle, ladder = toy_ladder
    return puzzle, ladder, WholePuzzle(ladder)


def exact_values(wp: WholePuzzle):
    """Every reachable whole state, its packed key and its exact cost-to-go under the puzzle's mask (value
    iteration on the masked graph)."""
    q = wp.quotient
    states = q.goal[None].copy()
    seen = {int(q.pack(states)[0])}
    frontier = states
    while len(frontier):
        kids = q.step_all(frontier).reshape(-1, q.n_slots)
        keys = q.pack(kids)
        _, first = np.unique(keys, return_index=True)
        fresh = [i for i in first if int(keys[i]) not in seen]
        seen.update(int(keys[i]) for i in fresh)
        frontier = kids[fresh]
        states = np.concatenate([states, frontier])
    keys = q.pack(states)
    order = np.argsort(keys)
    states, keys = states[order], keys[order]
    phase = wp.phase_of(states)
    J = np.full(len(states), np.inf)
    J[phase == wp.n_phases] = 0.0
    for _ in range(200):
        new = J.copy()
        for k, p in enumerate(wp.phases):
            rows = np.nonzero(phase == k)[0]
            kids = np.stack([q.step(states[rows], int(a)) for a in p.actions], 1)          # (n, A_k, S)
            idx = np.searchsorted(keys, q.pack(kids.reshape(-1, q.n_slots))).reshape(len(rows), -1)
            new[rows] = (q.costs[p.actions][None, :] + J[idx]).min(1)
        if np.array_equal(new, J):
            break
        J = new
    assert np.isfinite(J).all(), "every state must be solvable under the mask"
    return states, keys, J


@pytest.fixture(scope="module")
def exact(whole):
    return exact_values(whole[2])


class _ExactNet(torch.nn.Module):
    """A 'network' whose output r makes H + r the exact cost-to-go."""

    def __init__(self, value, keys: np.ndarray, J: np.ndarray) -> None:
        super().__init__()
        self.value, self.keys, self.J = value, keys, J

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        q = self.value.env.wp.quotient
        pos = np.searchsorted(self.keys, q.pack(states.cpu().numpy()))
        j = torch.as_tensor(self.J[pos], dtype=torch.float32, device=states.device)
        env = self.value.env
        u = env.unsolved(states)
        return (j - self.value.values.baseline(u, env.phase(unsolved=u)))[:, None]


def test_whole_puzzle_collects_every_rung_and_matches_the_simulator(whole, toy) -> None:
    puzzle, ladder, wp = whole
    _, model, st = toy
    assert [p.name for p in wp.phases] == [r.spec.name for r in ladder.rungs]
    assert wp.quotient.n_slots == sum(r.quotient.n_slots for r in ladder.rungs)
    assert len(wp.actions) <= sum(len(r.actions) for r in ladder.rungs)
    # every action, applied to the whole feature vector, agrees with the action applied to the labels
    rng = np.random.default_rng(0)
    for _ in range(20):
        lab = st.decode(puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, 40).tolist()))
        vec = wp.project(lab)
        for a in rng.integers(0, len(wp.actions), 10):
            assert np.array_equal(wp.quotient.step(vec[None], int(a))[0], wp.project(lab[wp.actions.tables[a]]))
    # the second phase's actions keep the first rung solved
    p0, p1 = wp.phases
    goal = wp.quotient.goal
    for a in p1.actions:
        assert np.array_equal(wp.quotient.step(goal[None], int(a))[0][p0.start:p0.stop], goal[p0.start:p0.stop])


def test_exact_masked_values_cover_the_whole_puzzle(exact) -> None:
    states, _, J = exact
    assert len(states) == STATE_COUNT
    assert J.max() > 10 and (J == 0).sum() == 1


def test_bellman_targets_with_the_exact_value_are_exact(whole, exact) -> None:
    _, _, wp = whole
    states, keys, J = exact
    for kind in ("none", "gated", "smooth"):
        value, updater = make_whole(wp, DEVICE, baseline=kind, rung_costs=(4.0, 12.0), **TINY)
        rows = np.random.default_rng(1).integers(0, len(states), 3000)
        t = updater.bellman_targets(torch.as_tensor(states[rows], device=value.device), net=_ExactNet(value, keys, J))
        assert np.allclose(t.cpu().numpy(), J[rows]), kind


def test_double_backup_with_the_exact_value_is_exact(whole, exact) -> None:
    _, _, wp = whole
    states, keys, J = exact
    value, updater = make_whole(wp, DEVICE, baseline="gated", rung_costs=(4.0, 12.0), double=True, **TINY)
    value.state.net = value.state.target = _ExactNet(value, keys, J)        # online chooses, target values: both exact
    value.state.target_is_zero = False
    rows = np.random.default_rng(5).integers(0, len(states), 3000)
    t = updater.training_targets(torch.as_tensor(states[rows], device=value.device))
    assert np.allclose(t.cpu().numpy(), J[rows])


@pytest.mark.parametrize("cross_weight", [1.0, 0.5])
def test_twin_targets_with_the_exact_value_are_exact(whole, exact, cross_weight) -> None:
    _, _, wp = whole
    states, keys, J = exact
    value, updater = make_whole(wp, DEVICE, baseline="gated", rung_costs=(4.0, 12.0), twin=True, cross_weight=cross_weight,
                                **TINY)
    value.state.target.a = _ExactNet(value, keys, J)           # each half chosen by one, valued by the other
    value.state.target.b = _ExactNet(value, keys, J)
    value.state.target_is_zero = False
    rows = np.random.default_rng(6).integers(0, len(states), 3001)
    t = updater.training_targets(torch.as_tensor(states[rows], device=value.device))
    assert np.allclose(t.cpu().numpy(), J[rows])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused inference copy is built on the GPU only")
@pytest.mark.parametrize("twin", [False, True])
def test_fused_inference_copy_matches_the_network_and_follows_it(whole, twin) -> None:
    _, _, wp = whole
    value, _updater = make_whole(wp, "cuda", res_dim=128, num_blocks=2, baseline="gated", rung_costs=(4.0, 12.0), **WALKS,
                                 batch_size=512, states_per_update=4096, itrs_per_update=20, force_sync=1, twin=twin,
                                 twin_search="mean")
    copy_of = value.values.inference_copy
    value.train(3, log=_quiet)                        # weights and batch-norm statistics away from their start
    states = value.sampler.sample(5000)
    for net in (value.net, value.state.target):
        ref = evaluate(net, states, amp=True).reshape(-1)
        fast = copy_of(net)
        assert fast is not None and fast is not net
        out = evaluate(fast, states, amp=True).reshape(-1)
        assert float((out - ref).abs().max()) <= 0.02 * (float(ref.abs().max()) + value.env.scale)
    online, target = copy_of(value.net), copy_of(value.state.target)
    assert copy_of(value.net) is online           # cached while the networks are unchanged
    value.train(1, log=_quiet)                        # one more update, and a refresh (force_sync=1)
    assert copy_of(value.net) is not online and copy_of(value.state.target) is not target


def test_looser_masks_allow_more_and_never_cost_more(toy_ladder, exact) -> None:
    _, ladder = toy_ladder
    states, keys, J_rung = exact
    by_mask = {"rung": J_rung}
    for mask in ("progress", "none"):
        wp = WholePuzzle(ladder, mask=mask)
        goal = wp.quotient.goal
        for k, p in enumerate(wp.phases):
            assert set(p.walk.tolist()) <= set(p.actions.tolist())         # the rung's own actions stay allowed
            if mask == "progress":                                         # and nothing allowed undoes a finished rung
                for a in p.actions:
                    moved = wp.quotient.step(goal[None], int(a))[0]
                    for done in wp.phases[:k]:
                        assert np.array_equal(moved[done.start:done.stop], goal[done.start:done.stop])
            else:
                assert len(p.actions) == len(wp.actions)
        s2, k2, J = exact_values(wp)
        assert np.array_equal(k2, keys)
        by_mask[mask] = J
        # exact values are a fixed point of the training targets under this mask too
        value, updater = make_whole(wp, DEVICE, **TINY)
        rows = np.random.default_rng(4).integers(0, len(s2), 2000)
        t = updater.bellman_targets(torch.as_tensor(s2[rows], device=value.device), net=_ExactNet(value, k2, J))
        assert np.allclose(t.cpu().numpy(), J[rows]), mask
    assert (by_mask["progress"] <= by_mask["rung"]).all() and (by_mask["none"] <= by_mask["progress"]).all()
    assert by_mask["none"].mean() < by_mask["rung"].mean()


def test_excursions_only_with_a_looser_mask(toy_ladder) -> None:
    _, ladder = toy_ladder
    some = dict(excursion_share=1.0, excursion_max=2, **TINY)
    tight, _ = make_whole(WholePuzzle(ladder, mask="rung"), DEVICE, **some)
    loose, _ = make_whole(WholePuzzle(ladder, mask="none"), DEVICE, **some)
    x = tight.sampler.walk(tight.env.goal_batch(500), 1, 1)              # one action from the goal: phase 1
    assert torch.equal(tight.sampler.excursions(x.clone()), x)
    assert not torch.equal(loose.sampler.excursions(x.clone()), x)


def test_baseline_is_zero_at_the_goal_and_gated_counts_only_the_current_rung(whole) -> None:
    _, _, wp = whole
    value, _updater = make_whole(wp, DEVICE, **TINY)
    env = value.env
    goal = env.goal_batch(1)
    for kind in ("pieces", "gated", "smooth"):
        base = Baseline(ShapingConfig(kind, (4.0, 12.0), mixed_unsolved=(0.8, 0.6)), env)
        u = env.unsolved(goal)
        assert float(base(u, env.phase(unsolved=u))[0]) == 0.0
    gated = Baseline(ShapingConfig("gated", (4.0, 12.0)), env)
    states = value.sampler.sample(2000)
    u = env.unsolved(states)
    ph = env.phase(unsolved=u)
    h = gated(u, ph)
    p0, p1 = wp.phases
    expect = torch.where(ph == 0, 4.0 / p0.n_slots * u[:, 0] + 12.0,
                         torch.where(ph == 1, 12.0 / p1.n_slots * u[:, 1], torch.zeros_like(h)))
    assert torch.allclose(h, expect)


def test_smooth_baseline_is_continuous_on_average_at_the_rung_boundary(whole) -> None:
    _, _, wp = whole
    costs = (4.0, 12.0)
    value, _updater = make_whole(wp, DEVICE, baseline="smooth", rung_costs=costs, **TINY)
    f = value.up_cfg.mixed_unsolved
    assert len(f) == 2 and all(0.0 < x <= 1.0 for x in f)
    env = value.env
    n = 20000
    # rung 0 just finished, rung 1 mixed: the states phase 0 ends in
    start = value.sampler.walk(env.goal_batch(n), 1, 40)
    u = env.unsolved(start)
    ph = env.phase(unsolved=u)
    assert bool((ph == 1).float().mean() > 0.95)
    rows = ph == 1
    smooth = float(value.values.baseline(u, ph)[rows].mean())
    gated = float(Baseline(ShapingConfig("gated", costs), env)(u, ph)[rows].mean())
    # the limit of phase 0's potential as rung 0 is finished is the tail: rung 1's mean cost
    assert abs(smooth - costs[1]) < 0.1 * costs[1]
    assert abs(gated - f[1] * costs[1]) < 0.1 * costs[1]


def test_phased_search_with_the_exact_value_is_optimal(whole, exact) -> None:
    """With the exact cost-to-go, the beam ranked by f (ahead=0) and the default beam (an eighth reserved for
    the most advanced phase) find optimal paths; strict phase order (ahead=1, the ladder solver's order)
    always solves but is not optimal (measured: 8 of 30 states). Every path respects the rung mask."""
    _, _, wp = whole
    states, keys, J = exact
    value, _updater = make_whole(wp, DEVICE, **TINY)
    net = _ExactNet(value, keys, J)

    def exact_value(x: torch.Tensor) -> torch.Tensor:
        return value.values(x, net)

    q = wp.quotient
    optimal = {0.0: 0, 0.125: 0, 1.0: 0}
    rows = np.random.default_rng(2).integers(0, len(states), 30)
    for i, row in enumerate(rows):
        for variant in optimal:
            # every other search builds its next beam from many small chunks (the pool path of a very wide beam)
            found = phased_beam_search(value.env, exact_value, torch.as_tensor(states[row]), width=64, weight=1.0,
                                       expand_children=(1 << 21) if i % 2 else 25, ahead=variant)
            assert found is not None
            acts, cost = found.moves, found.cost
            assert q.is_goal(q.apply_word(states[row], acts)[None])[0]
            assert cost >= J[row] - 1e-6
            optimal[variant] += bool(cost <= J[row] + 1e-6)
            # the path respects the mask: each action belongs to the phase of the state it was taken in
            cur = states[row]
            for a in acts:
                k = int(wp.phase_of(cur)[0])
                assert a in set(wp.phases[k].actions.tolist())
                cur = q.step(cur[None], a)[0]
    assert optimal[0.0] == len(rows) and optimal[0.125] == len(rows)
    assert optimal[1.0] < len(rows)


def test_off_rung_penalty_costs_and_a_large_one_is_the_rung_mask(whole, exact) -> None:
    """With every action allowed, an action outside the phase's rung costs ``penalty`` more. A penalty larger than
    any path makes the rung mask's cost-to-go exact again, so the search with it finds the rung mask's optimum,
    by the rungs' own actions."""
    _, ladder, wp = whole
    states, keys, J = exact
    pen = WholePuzzle(ladder, mask="none", penalty=1000.0)
    value, _updater = make_whole(pen, DEVICE, **TINY)
    base = value.env.costs.float()
    for k, p in enumerate(pen.phases):
        own = np.isin(p.actions, wp.phases[k].actions)
        assert len(p.actions) == len(pen.actions)                       # every action allowed
        want = base[torch.as_tensor(p.actions, device=base.device)] + 1000.0 * torch.as_tensor(~own, device=base.device)
        torch.testing.assert_close(value.env.phase_costs[k].float(), want)
    net = _ExactNet(value, keys, J)
    q = wp.quotient
    for row in np.random.default_rng(9).integers(0, len(states), 15):
        found = phased_beam_search(value.env, lambda x: value.values(x, net), torch.as_tensor(states[row]),
                                   width=64, weight=1.0)
        assert found is not None
        acts, cost = found.moves, found.cost
        assert q.is_goal(q.apply_word(states[row], acts)[None])[0]
        assert cost == pytest.approx(J[row])
        cur = states[row]
        for a in acts:
            assert a in set(wp.phases[int(wp.phase_of(cur)[0])].actions.tolist())
            cur = q.step(cur[None], a)[0]


def test_search_with_a_children_budget_respects_it_and_still_solves(whole, exact) -> None:
    _, _, wp = whole
    states, keys, J = exact
    value, _updater = make_whole(wp, DEVICE, **TINY)
    net = _ExactNet(value, keys, J)
    n_kids = [len(p.actions) for p in wp.phases]
    width, budget = 64, min(n_kids) + 0.5 * (max(n_kids) - min(n_kids))     # cuts the beam in the bigger phase
    q = wp.quotient
    for row in np.random.default_rng(7).integers(0, len(states), 20):
        stats: dict = {}
        found = phased_beam_search(value.env, lambda x: value.values(x, net), torch.as_tensor(states[row]),
                                   width=width, weight=1.0, budget=budget, stats=stats)
        assert found is not None
        acts, cost = found.moves, found.cost
        assert q.is_goal(q.apply_word(states[row], acts)[None])[0] and cost >= J[row] - 1e-6
        assert all(made <= width * budget for _s, _lo, _hi, made, _t in stats["per_step"])


def test_search_with_rung_keys_still_solves_within_the_mask(whole, exact) -> None:
    """Duplicates by the phase's own slots merge states that differ only in later rungs: the search still solves,
    by actions of each state's own phase. It may lose optimality (later rungs' costs differ), never validity."""
    _, _, wp = whole
    states, keys, J = exact
    value, _updater = make_whole(wp, DEVICE, **TINY)
    net = _ExactNet(value, keys, J)
    q = wp.quotient
    excess = []
    for row in np.random.default_rng(5).integers(0, len(states), 30):
        found = phased_beam_search(value.env, lambda x: value.values(x, net), torch.as_tensor(states[row]),
                                   width=64, weight=1.0, rung_keys=True)
        assert found is not None
        acts, cost = found.moves, found.cost
        assert q.is_goal(q.apply_word(states[row], acts)[None])[0] and cost >= J[row] - 1e-6
        excess.append((cost, J[row]))
        cur = states[row]
        for a in acts:
            assert a in set(wp.phases[int(wp.phase_of(cur)[0])].actions.tolist())
            cur = q.step(cur[None], a)[0]
    cost, opt = np.asarray(excess).T
    print(f"rung keys: mean cost {cost.mean():.2f} against the optimum {opt.mean():.2f}")
    assert cost.mean() <= 1.5 * opt.mean()


@pytest.mark.parametrize("kind,twin,tau", [("none", False, 0.0), ("gated", False, 0.0), ("gated", True, 0.0),
                                          ("smooth", True, 0.05)])
def test_trained_network_solves_scrambles_of_the_real_puzzle(whole, exact, kind, twin, tau) -> None:
    puzzle, ladder, wp = whole
    states, keys, J = exact
    value, _updater = make_whole(wp, DEVICE, res_dim=256, num_blocks=2, batch_size=1024, states_per_update=20_000,
                                 itrs_per_update=40, force_sync=1, baseline=kind, rung_costs=(4.0, 12.0), twin=twin,
                                 target_tau=tau)
    value.train(60, log=_quiet)
    solver = WholeSolver(PuzzleSource("toy", "test", puzzle, ladder), value)
    rng = np.random.default_rng(3)
    excess = []
    for _ in range(20):
        state = puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, 300).tolist())
        word, per_phase = solver.solve(state, beam=256)
        assert np.array_equal(puzzle.apply_word(state, list(word)), puzzle.goal)
        vec = wp.project(ladder.structure.decode(state))
        j = J[np.searchsorted(keys, wp.quotient.pack(vec[None]))[0]]
        excess.append(sum(per_phase) - j)
    assert min(excess) >= 0
    assert np.mean(excess) < 1.0


def test_a_network_learns_the_whole_puzzle_from_its_ladder(toy_ladder) -> None:
    """The labels of a teacher (the ladder's tables) instead of the network's own: it solves, and its file says so."""
    puzzle, ladder = toy_ladder
    value, _updater = _taught(ladder)
    value.train(25, log=_quiet)
    solver = WholeSolver(PuzzleSource("toy", "test", puzzle, ladder), value)
    rng = np.random.default_rng(6)
    for _ in range(10):
        state = puzzle.apply_word(puzzle.goal, rng.integers(0, puzzle.num_moves, 300).tolist())
        word, _per_phase = solver.solve(state, beam=256)
        assert np.array_equal(puzzle.apply_word(state, list(word)), puzzle.goal)


def _taught(ladder: Ladder):
    env = PhasedEnv(WholePuzzle(ladder), DEVICE)
    up = WholeConfig(states_per_update=20_000, labels="teacher", kids=2, baseline="smooth")
    teacher = LadderTeacher(ladder, env, PhaseSampler(env, up).prepare(), n_mixed=4096)
    up.rung_costs = tuple(teacher.mixed)
    value = WholeValue(env, ResnetConfig(res_dim=256, num_blocks=2), up,
                       TrainerConfig(batch_size=1024, itrs_per_update=40, test_every=0), teacher=teacher)
    return value, teacher


def test_a_checkpoint_keeps_the_network_its_settings_and_its_search(whole, tmp_path) -> None:
    _, _, wp = whole
    value, _updater = make_whole(wp, DEVICE, baseline="gated", rung_costs=(4.0, 12.0), batch_size=64, states_per_update=500,
                                 itrs_per_update=3, twin=True, **TINY)
    value.search = search_factory.build("beam_phased.128B_0.5W_rk")
    value.train(2, checkpoint=tmp_path / "whole.pt", log=_quiet)
    back = WholeValue.from_checkpoint(PhasedEnv(wp, DEVICE), tmp_path / "whole.pt")
    x = value.sampler.sample(300)
    torch.testing.assert_close(back.value(x), value.value(x))
    assert (back.up_cfg, back.tr_cfg, back.search.cfg) == (value.up_cfg, value.tr_cfg, value.search.cfg)
    WholeValue.from_checkpoint(PhasedEnv(WholePuzzle(whole[1], mask="none"), DEVICE), tmp_path / "whole.pt")     # may go on
    data = {**load_checkpoint(tmp_path / "whole.pt"), "fingerprint": "another ladder's"}
    with pytest.raises(ValueError, match="other actions or phases"):
        WholeValue.from_data(PhasedEnv(wp, DEVICE), data)


@pytest.mark.parametrize("mask", ["rung", "progress"])
def test_the_whole_puzzle_is_an_environment_like_any_other(toy_ladder, mask) -> None:
    """``expand`` and ``random_moves`` give exactly what the phases allow, so any search or target can run on it."""
    _, ladder = toy_ladder
    value, _updater = make_whole(WholePuzzle(ladder, mask=mask), DEVICE, **TINY)
    env = value.env
    states = value.sampler.sample(200)
    states = states[~env.is_goal(states)]
    made = env.expand(states)
    phase = env.phase(states)
    for row in range(0, states.shape[0], 17):
        mine = made.parents() == row
        k = int(phase[row])
        want = env.children(states[row][None], k)[0]
        assert torch.equal(made.actions[mine], env.phase_actions[k]) and torch.equal(made.states[mine], want)
    moves = env.random_moves(states, torch.full((states.shape[0],), -1, dtype=torch.long, device=env.device))
    for k, allowed in enumerate(env.phase_actions):
        assert torch.isin(moves[phase == k], allowed).all()
    found = beam_search(env, value.value, states[0], width=64, max_steps=60, weight=0.3)
    if found is not None:
        x = states[0][None]
        for a in found.moves:
            x = env.step(x, torch.tensor([a], device=env.device))
        assert bool(env.is_goal(x)[0])


# -- rungs that start with a word -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bridged(toy):
    """The toy's second rung with actions that leave its first corner's twist alone, and a bridge word that turns it."""
    puzzle, model, st = toy
    plain = Ladder(model, st, LADDER, mitm_radius=4, log=_quiet).build().rungs[1]
    changed = plain.quotient.step_all(plain.quotient.goal[None])[0][:, 0] != plain.quotient.goal[0]
    words = [tuple(int(m) for m in w) for w in plain.actions.words]
    spec = replace(LADDER[1], action_words=[list(w) for w, c in zip(words, changed) if not c])
    ladder = Ladder(model, st, [LADDER[0], spec], mitm_radius=4, log=_quiet).build()
    # a rung with a table has no bridger of its own: it is here for the exact values
    ladder.rungs[1].bridger = Bridger(model, ladder.rungs[1].quotient, ladder.alg, [words[int(np.argmax(changed))]])
    return PuzzleSource("bridged toy", "test", puzzle, ladder)


def test_entry_words_are_no_choice_of_the_search(bridged) -> None:
    wp = bridged.wp
    assert list(wp.entries) == [1]
    word = {a for e in wp.entries[1] for a in e.actions}
    assert not any(word & set(p.actions.tolist()) for p in wp.phases)
    for mask in ("progress", "none"):
        loose = WholePuzzle(bridged.ladder, mask=mask)
        assert not any(set(loose.entries[1][0].actions) & set(p.actions.tolist()) for p in loose.phases)


@pytest.mark.parametrize("mask", ["rung", "progress"])
def test_a_search_plays_the_words_its_phases_start_with(bridged, mask) -> None:
    """Every state is solved, though the second rung's own actions reach only a third of those it can be handed."""
    source = PuzzleSource("bridged toy", "test", bridged.puzzle, bridged.ladder, mask=mask)
    env = PhasedEnv(source.wp, DEVICE)
    teacher = LadderTeacher(source.ladder, env, PhaseSampler(env, WholeConfig(**WALKS), _quiet), n_mixed=200, log=_quiet)
    rng = np.random.default_rng(5)
    entry = set(source.wp.entries[1][0].actions)
    bridges = 0
    for i in range(24):
        state = source.puzzle.goal
        while source.wp.phase_of(source.wp.project(source.ladder.structure.decode(state)))[0] != i % 2:
            state = source.puzzle.apply_word(source.puzzle.goal, rng.integers(0, 4, 60).tolist()) if i % 2 == 0 else \
                _twisted(source, rng)
        vec = source.wp.project(source.ladder.structure.decode(state))
        start = torch.as_tensor(vec, dtype=torch.uint8, device=env.device)
        found = phased_beam_search(env, teacher.value, start, width=256, max_steps=60)
        assert found is not None and source.check(state, found.moves) > 0          # replayed on the simulator
        assert sum(float(source.wp.actions.costs[a]) for a in found.moves) == pytest.approx(found.cost)
        bridges += bool(entry & set(found.moves))
    assert bridges >= 4


def _twisted(source: PuzzleSource, rng: np.random.Generator) -> np.ndarray:
    """A random state whose corners are home, twisted by the words of an unrestricted ladder."""
    puzzle = source.puzzle
    state = puzzle.apply_word(puzzle.goal, rng.integers(0, 4, 60).tolist())
    lab = source.ladder.structure.decode(state)
    _, words, _ = source.ladder.descend(lab, upto=1)
    for w in words:
        state = puzzle.apply_word(state, list(w))
    return state


def test_a_teacher_counts_the_entry_words(bridged) -> None:
    """A child that enters a phase on the wrong side is valued after its bridge, whose cost is added."""
    env = PhasedEnv(bridged.wp, DEVICE)
    teacher = LadderTeacher(bridged.ladder, env, PhaseSampler(env, WholeConfig(**WALKS), _quiet), n_mixed=200, log=_quiet)
    rng = np.random.default_rng(6)
    states = []
    while len(states) < 1500:
        vec = bridged.wp.project(bridged.ladder.structure.decode(
            bridged.puzzle.apply_word(bridged.puzzle.goal, rng.integers(0, 4, 41).tolist())))
        if bridged.wp.phase_of(vec)[0] == 0:
            states.append(vec)
    parents = torch.as_tensor(np.array(states), dtype=torch.uint8, device=env.device)
    raw = env.children(parents, 0).reshape(-1, env.n_slots)
    entered = env.entering(raw, 0)
    assert entered is not None and bool((entered.word > 0).any()) and bool(torch.isfinite(entered.cost).all())
    teacher.misses = 0
    kids, q = teacher.child_values(parents, 0)
    assert teacher.misses == 0                                   # every state it values is one the rung's table knows
    assert torch.equal(kids.reshape(-1, env.n_slots), entered.states)
    want = env.phase_costs[0].repeat(len(parents)) + entered.cost + teacher.value(entered.states)
    assert torch.allclose(q.reshape(-1), want)
    assert env.entering(entered.states, 0) is None               # and none needs a second word


@pytest.mark.parametrize("pieces", [False, True])
def test_a_token_environment_enters_phases_alike(bridged, pieces) -> None:
    """Its states also hold the stickers and the pieces, which have to move with the word."""
    source = PuzzleSource("bridged toy", "test", bridged.puzzle, bridged.ladder, get_puzzle("toy").placement())
    plain, paired = PhasedEnv(source.wp, DEVICE), paired_env(source, DEVICE, pieces)
    rng, visible = np.random.default_rng(8), []
    while len(visible) < 30:
        visible.append(_twisted(source, rng))
    states = torch.stack([paired.from_visible(v) for v in visible])
    vecs = torch.as_tensor(np.array([source.wp.project(source.ladder.structure.decode(v)) for v in visible]),
                           dtype=torch.uint8, device=plain.device)
    a, b = plain.entering(vecs, 0), paired.entering(states, 0)
    assert a is not None and b is not None and torch.equal(a.cost, b.cost)
    assert torch.equal(paired.features(b.states), a.states)
    for i, v in enumerate(visible):                              # the stickers are where the simulator puts them
        after = source.puzzle.apply_word(v, [m for x in b.words[int(b.word[i])] for m in source.wp.actions.words[x]])
        assert torch.equal(b.states[i], paired.from_visible(after))

