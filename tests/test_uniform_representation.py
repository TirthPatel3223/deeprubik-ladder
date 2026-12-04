"""Every training puzzle of the multi-puzzle test is seen as the network that solved the Maltese saw it.

Built through the one builder (core.token_multi.build_distil_task, via scripts/distil_multi.py's task table): piece
tokens, a 3D frame on every token, an axis on every rigid generator (and none on David's Gear's G or a tile's slide),
the same feature widths everywhere, piece classes stepped exactly, one network reading them all, and the Maltese inputs
bit for bit as committed in 8dc6e37 (tests/data/maltese_token_reference.json, tests/maltese_reference.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = ["pg_2x2x2", "pg_skewb", "tiles_8", "davids_gear", "tangram_extreme", "maltese"]
NEEDS = {"pg_2x2x2": "data/corpus/ladders/pg_2x2x2", "pg_skewb": "data/corpus/ladders/pg_skewb",
         "davids_gear": "data/auto/davids_gear_cube/auto_r7", "tangram_extreme": "data/ladders/tangram_extreme/learned_r7",
         "maltese": "data/whole/maltese/distil_2000x4.best.pt"}


@pytest.fixture(scope="module")
def tasks():
    import os

    from distil_multi import TASKS

    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        out = {}
        for name in NAMES:
            if name in NEEDS and not (ROOT / NEEDS[name]).exists():
                continue
            out[name] = TASKS[name][1](DEV, lambda _m: None)
        return out
    finally:
        os.chdir(cwd)


def test_piece_tokens_and_geometry_everywhere(tasks) -> None:
    assert {"pg_2x2x2", "tiles_8"} <= set(tasks)
    widths = set()
    for name, t in tasks.items():
        ps = t.tp.pieces_spec
        assert t.tp.pview is not None, name                           # piece tokens, never sticker tokens
        assert np.all(ps.tok[:, 4] == 1), name                        # every token has a frame
        widths.add((ps.tok.shape[1], ps.rel.shape[-1], ps.gen.shape[1], ps.pg.shape[-1], ps.gg.shape[-1],
                    ps.phi.shape[-1], ps.ag.shape[-1], ps.act.shape[-1]))
    assert len(widths) == 1                                            # one feature layout for every puzzle


def test_axis_flags(tasks) -> None:
    for name, t in tasks.items():
        has = t.tp.pieces_spec.gen[:, 4]
        if name.startswith("tiles"):
            assert np.all(has == 0), name                              # slides are not rotations
        elif name == "davids_gear":
            order = np.round(np.exp(t.tp.pieces_spec.gen[:, 0] * np.log(12.0))).astype(int)
            assert sorted(order.tolist()) == [4, 4, 4, 12]
            assert np.array_equal(has == 0, order == 12)              # only G has no axis
        else:
            assert np.all(has == 1), name


def test_piece_classes_follow_the_simulator(tasks) -> None:
    """Stepped piece classes (and whole slots) equal those decoded from the stepped visible state."""
    rng = np.random.default_rng(0)
    for name, t in tasks.items():
        tp = t.tp
        puzzle = tp.wp.ladder.model.puzzle
        for vis in t.cases(5, 2):
            start = tp.pair_from_visible(vis)
            k = int(tp.phase(start[None])[0])
            if k >= tp.K:
                continue
            legal = tp.legal_all_phase(start[None], k)
            pos = np.flatnonzero(legal[0].cpu().numpy()) if legal is not None else np.arange(tp.ids[k].shape[0])
            for p in rng.choice(pos, size=min(4, len(pos)), replace=False):
                a = int(tp.ids[k][int(p)])
                got = tp.tq.step(start[None], torch.as_tensor([a], device=start.device))[0]
                want = tp.pair_from_visible(puzzle.apply_word(vis, list(tp.wp.actions.words[a])))
                assert torch.equal(got, want), name


def test_one_network_reads_every_puzzle(tasks) -> None:
    from core.token_multi import STUDENT_CONFIG
    from core.token_net import TokenNet, TokenNetConfig, TokenValue

    net = TokenNet(TokenNetConfig(**STUDENT_CONFIG)).to(DEV)
    total = 0.0
    for name, t in tasks.items():
        tv = TokenValue(net, t.tp, t.baseline)
        x = t.sampler.sample(64)
        with tv._autocast():
            _, _, r = net.encode(*tv.inputs(x))
        assert torch.isfinite(r).all(), name
        total = total + r.float().pow(2).mean()
    total.backward()
    q_only = ("u.", "mu.", "a_", "act_", "eff_bias", "ag_bias", "dec", "a_hid")
    missing = [n for n, p in net.named_parameters() if p.grad is None and not n.startswith(q_only)]
    assert not missing, missing[:5]


def test_maltese_inputs_unchanged(tasks) -> None:
    """The builder gives the Maltese exactly the inputs its 382-minute network was trained on."""
    if "maltese" not in tasks:
        pytest.skip("the Maltese teacher's files are not on this machine")
    from maltese_reference import PIECE_FIELDS, REFERENCE, SPEC_FIELDS, digest, fixed_states, network_values

    ref = json.loads(REFERENCE.read_text())
    tp = tasks["maltese"].tp
    assert {f: digest(getattr(tp.spec, f)) for f in SPEC_FIELDS} == ref["spec"]
    assert {f: digest(getattr(tp.pieces_spec, f)) for f in PIECE_FIELDS} == ref["pieces"]
    states = fixed_states(tp)
    assert digest(states.cpu().numpy()) == ref["states"]
    if DEV == "cuda" and ref["r"] is not None:
        r = network_values(tp, states)
        assert np.max(np.abs(r - np.asarray(ref["r"]))) < 1e-3
