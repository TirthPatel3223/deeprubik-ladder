"""Every training puzzle of the multi-puzzle test is seen as the network that solved the Maltese saw it.

Built through the one builder (``deeprubik.tokens.tasks.distil_task``, via the catalog of lessons): piece tokens, a 3D frame on
every token, an axis on every rigid generator (and none on David's Gear's G or a tile's slide), the same feature widths
everywhere, piece classes stepped exactly, one network reading them all, and the Maltese inputs bit for bit as committed in
8dc6e37 (tests/data/maltese_token_reference.json, tests/maltese_reference.py)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from deeprubik.tokens.distil.catalog import LESSONS
from deeprubik.tokens.distil.config import STUDENT
from deeprubik.tokens.net import TokenNet
from deeprubik.tokens.value import TokenValue
from deeprubik.utils.paths import DATA
from tests.maltese_reference import (
    CHECKPOINT,
    PIECE_FIELDS,
    REFERENCE,
    SPEC_FIELDS,
    digest,
    fixed_states,
    network_values,
)
from tests.small_tokens import DEVICE

NEEDS = {"tiles_8": None, "pg_2x2x2": "corpus/ladders/pg_2x2x2", "pg_skewb": "corpus/ladders/pg_skewb",
         "davids_gear": "auto/davids_gear_cube/auto_r7", "tangram_extreme": "ladders/tangram_extreme/learned_r7",
         "maltese": "whole/maltese/distil_2000x4.best.pt"}


@pytest.fixture(scope="module")
def tasks():
    """Those whose teachers are on this machine."""
    return {name: LESSONS[name].task(DEVICE) for name, needs in NEEDS.items() if needs is None or (DATA / needs).exists()}


def test_piece_tokens_and_geometry_everywhere(tasks) -> None:
    widths = set()
    for name, task in tasks.items():
        assert task.env.pieces is not None, name                      # piece tokens, never sticker tokens
        spec = task.env.pieces.spec
        assert np.all(spec.tok[:, 4] == 1), name                      # every token has a frame
        widths.add((spec.tok.shape[1], spec.rel.shape[-1], spec.gen.shape[1], spec.pg.shape[-1], spec.gg.shape[-1],
                    spec.phi.shape[-1], spec.ag.shape[-1], spec.act.shape[-1]))
    assert len(widths) == 1                                            # one feature layout for every puzzle


def test_axis_flags(tasks) -> None:
    for name, task in tasks.items():
        gen = task.env.pieces.spec.gen
        has = gen[:, 4]
        if name.startswith("tiles"):
            assert np.all(has == 0), name                              # slides are not rotations
        elif name == "davids_gear":
            order = np.round(np.exp(gen[:, 0] * np.log(12.0))).astype(int)
            assert sorted(order.tolist()) == [4, 4, 4, 12]
            assert np.array_equal(has == 0, order == 12)              # only G has no axis
        else:
            assert np.all(has == 1), name


def test_piece_classes_follow_the_simulator(tasks) -> None:
    """Stepped piece classes (and whole slots) equal those decoded from the stepped visible state."""
    rng = np.random.default_rng(0)
    for name, task in tasks.items():
        env = task.env
        for state in task.source.scrambles(5, 2):
            start = env.from_visible(state)[None]
            k = int(env.phase(start)[0])
            if k >= env.K:
                continue
            legal = env.legal(start, k)
            possible = np.arange(env.phase_actions[k].shape[0]) if legal is None else np.flatnonzero(legal[0].cpu().numpy())
            for at in rng.choice(possible, size=min(4, len(possible)), replace=False):
                a = env.phase_actions[k][int(at)]
                word = list(env.wp.actions.words[int(a)])
                want = env.from_visible(task.source.puzzle.apply_word(state, word))
                assert torch.equal(env.step(start, a[None])[0], want), name


def test_one_network_reads_every_puzzle(tasks) -> None:
    net = TokenNet(STUDENT).to(DEVICE)
    total: torch.Tensor | float = 0.0
    for name, task in tasks.items():
        value = TokenValue(net, task.env, task.baseline)
        with value.autocast():
            r = value.encode(task.sampler.sample(64)).r
        assert torch.isfinite(r).all(), name
        total = total + r.float().pow(2).mean()
    total.backward()
    q_only = ("u.", "mu.", "a_", "act_", "eff_bias", "ag_bias", "dec", "a_hid")
    missing = [name for name, p in net.named_parameters() if p.grad is None and not name.startswith(q_only)]
    assert not missing, missing[:5]


def test_maltese_inputs_unchanged(tasks) -> None:
    """The builder gives the Maltese exactly the inputs its 382-minute network was trained on."""
    if "maltese" not in tasks:
        pytest.skip("the Maltese teacher's files are not on this machine")
    ref = json.loads(REFERENCE.read_text())
    env = tasks["maltese"].env
    assert {f: digest(getattr(env.spec, f)) for f in SPEC_FIELDS} == ref["spec"]
    assert {f: digest(getattr(env.pieces.spec, f)) for f in PIECE_FIELDS} == ref["pieces"]
    states = fixed_states(env)
    assert digest(states.cpu().numpy()) == ref["states"]
    if DEVICE == "cuda" and ref["r"] is not None and CHECKPOINT.exists():
        assert np.max(np.abs(network_values(env, states) - np.asarray(ref["r"]))) < 1e-3
