"""Training a learned rung with no person in the loop: its settings, when to stop, and repairs.

A person used to decide three things for every learned rung: how long its training walks are, how long to train, and what
to change when the network failed. The autopilot decides them from measurements.

Walk length
    DAVI trains on random walks from the goal, so walks must reach states as far out as those the solver
    hands the rung, or the values flatten there. Before training, walks with the rung's actions are run until
    the fraction of slots at their goal value is within 2% of its value on well mixed states; the walk length
    is 3.5 times that. On the four rungs trained by hand this gives 28, 38, 38 and 21, against the chosen 30,
    30, 40 and 20.
When to stop
    Every few minutes the network is tested on a fixed set of states as the solver hands them to the rung
    (deep scrambles with the earlier rungs solved, ``Ladder.sample_rung_states``), with the solver's first
    beam search: 15 s per state for up to 72 moves, and in proportion to the moves above that, since a beam
    step scores every move (``deeprubik.heuristics.testing.time_per_state``). Phase A: train until it solves every test state.
    Phase B: keep training while the mean solution cost still drops by more than 1% over three tests. A time
    cap per rung bounds both. At the end the network of the best test that solved every state is kept, which
    need not be the last (later networks can score worse, or fail some states). A test of a weak network
    stops once a state has failed and half the round's training time has gone into testing, or at once if
    nothing has been solved by then (on the Maltese colour rung the first test of the whole set took 16
    minutes against 5 of training), so testing never dominates; the final test stops after 8 failed states.
    A network that solves every state is always tested on all of them.
Reach
    Before training, the test states (what the earlier rungs really leave) are checked against the group the rung's
    actions generate (deeprubik/ladder/reach.py). A state the actions cannot reach can never be solved, however long the network
    trains: Skewby Copter Plus rung 6 stood at 37.5% because its actions keep the corner twist sum at 0 and two
    scrambles in three leave another. The rung then gets bridge words (short scrambles plus the earlier rungs'
    solutions of them, ``Ladder.bridge_candidates``) that the solver applies before the rung's search; the tests are
    run on the bridged states, and the network, trained on the rung's own actions, is not retrained for them.
    (As actions the bridge was tried first: the value network cannot learn which coset a state is in.)
Repairs
    If the share of solved test states stops rising in phase A, the autopilot changes, in order: the walk
    length (x1.5, twice); the action set (twice the cheapest moves and twice the moves that leave the cheap
    moves' subgroup; the network keeps its weights, since its input does not depend on the actions); the
    network width (a new network). These are the remedies that fixed the rungs trained by hand. Splitting a
    rung into exact tables changes the ladder and is left to the ladder's designer.

Everything is recorded in ``rungNN_<name>.train.json`` beside the checkpoint, so a stopped run resumes and a
finished rung is not trained again.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deeprubik.algebra.perm_model import perm_group_order
from deeprubik.algebra.structure import restricted_perms
from deeprubik.base.checkpoint import retire
from deeprubik.base.levers import lever
from deeprubik.base.trainer import Log, TrainerConfig, print_log
from deeprubik.heuristics import RungValue
from deeprubik.heuristics.testing import calibration, plateaued, solve_states, solved_all, stalled, time_per_state, values_settled
from deeprubik.ladder.design import estimated_bits, orbit_links
from deeprubik.ladder.label import plan_counter
from deeprubik.ladder.ladder import Ladder, Rung, rung_stem
from deeprubik.ladder.reach import Bridger, close_gap
from deeprubik.ladder.rung_env import RungEnv
from deeprubik.ladder.rung_states import rung_states
from deeprubik.ladder.saved import RUNGS_FOLDER
from deeprubik.ladder.specs import RungSpec
from deeprubik.nnets.resnet_fc import ResnetConfig
from deeprubik.updaters.value import DaviConfig
from deeprubik.updaters.walks import match_curve, mixing_length, walk_for


@dataclass
class AutoTrainConfig:
    """The autopilot's rules: how a rung is tested, when its training stops, and what is changed when it is stuck."""
    # test states, as the solver hands them to the rung
    test_states: int = lever(32, "ts", "test states: deep scrambles with the earlier rungs solved")
    final_states: int = lever(64, "fst", "other such states for the final test")
    min_depth: int = lever(2000, "dmin", "shortest scramble behind a test state, in moves")
    max_depth: int = lever(5000, "dmax", "longest scramble behind a test state, in moves")
    seed: int = lever(1, "seed", "seed of the test states")
    # tests
    round_minutes: float = lever(5.0, "rm", "training minutes between two tests")
    eval_beam: int = lever(4096, "eB", "beam width of the tests")
    eval_weight: float = lever(0.3, "eW", "their weight on the cost so far")
    eval_time: float = lever(15.0, "es", "seconds per test state on a rung of up to em moves, in proportion for more")
    eval_time_moves: int = lever(72, "em", "... that number of moves")
    eval_give_up: int = lever(8, "gu", "a test stops early when none of its first states is solved")
    eval_budget: float = lever(0.5, "eshare", "... or, once a state has failed, after this share of the round's training time")
    final_max_failures: int = lever(8, "ff", "the final test stops once this many states have failed")
    # when to stop
    target: float = lever(1.0, "target", "share of test states solved that ends phase A")
    max_minutes: float = lever(120.0, "min", "training minutes per rung at most")
    plateau_tests: int = lever(3, "pt", "phase B: tests without a gain before stopping")
    plateau_gain: float = lever(0.01, "pg", "... a gain is a mean cost lower by this share")
    # ... and the values must have stopped rising too. Calibration = the network's mean value on the test states / the
    # mean cost of the solutions found from them. Converged rungs reach 0.8-0.98; the 5x5x5's 2^119 edge rung stayed at
    # 0.28 (values compressed: a beam of 4,096 still solved, a student distilled from it could not rank).
    calib_gain: float = lever(0.02, "cg", "... and phase B goes on while values / costs still rises by more than this")
    calib_warn: float = lever(0.5, "cwarn", "a rung that ends below this values / costs is reported as compressed")
    keep_within: float = lever(0.02, "keep", "the network kept is the latest within this share of the best mean cost")
    # walk length
    walk_factor: float = lever(3.5, "wf", "longest walk = this times the number of actions in which walks mix")
    walk_min: int = lever(10, "wlo", "... but at least this long")
    walk_cap: int = lever(400, "whi", "... and at most")
    # before training: can the rung's actions reach the test states? (deeprubik/ladder/reach.py)
    reach_check: bool = lever(True, "reach", "check that the rung's actions reach the test states, and add bridge words "
                                             "where they do not")
    reach_candidates: int = lever(40, "rc", "bridge words drawn per round")
    reach_max_bridges: int = lever(4, "rb", "bridge words kept at most")
    reach_counter: bool = lever(True, "counter", "let an earlier rung keep the hidden label in step instead, where one can")
    # repairs, tried in this order
    stall_tests: int = lever(3, "st", "phase A: tests without progress before a repair")
    min_updates_per_repair: int = lever(30, "ur", "... and at least this many updates since the last one")
    max_walk_repairs: int = lever(2, "xw", "repairs that lengthen the walks")
    walk_growth: float = lever(1.5, "wg", "... by this factor")
    max_action_repairs: int = lever(1, "xa", "repairs that add actions")
    action_growth: int = lever(2, "ag", "... by this factor")
    max_width_repairs: int = lever(2, "xn", "repairs that start a larger network")
    wider_res_dim: int = lever(2000, "wide", "... the width after the largest size class")
    # Network size by the rung's size (docs/universal_network.md, multi-puzzle test): (log2 cosets up to, width,
    # residual blocks). A new rung starts at its class; a width repair steps up one class, then to wider_res_dim.
    sizing: bool = lever(True, "size", "choose the network's size from the rung's; otherwise the network config's")
    size_classes: tuple = ((33.3, 256, 2), (83.1, 512, 3), (float("inf"), 1000, 4))
    # what is trained; its walk length and (with ``size``) its network size are chosen here
    net: ResnetConfig = field(default_factory=ResnetConfig)
    up: DaviConfig = field(default_factory=lambda: DaviConfig(states_per_update=200_000))
    tr: TrainerConfig = field(default_factory=lambda: TrainerConfig(force_sync=4))


TARGET_FIELDS = ("target_mode", "search_expansions", "search_weight", "search_share")      # kept for a whole run


# -- the autopilot ---------------------------------------------------------------------------------------------------

def rung_bits(ladder: Ladder, rung: Rung) -> float | None:
    """log2 of the rung's coset count, estimated as the designer estimates it (deeprubik.ladder.design.estimated_bits): the
    order of the group its actions generate on its pieces over the goal's arrangements. The group order is measured
    here when the rung was loaded from its cache without it (Schreier-Sims, seconds to a minute)."""
    if getattr(rung.spec, "bits", None) is not None:
        return float(rung.spec.bits)                 # exact, from the design (a subgroup rung)
    actions = rung.actions
    feats = [f for f in rung.features if not getattr(f, "is_counter", False)]        # a counter slot adds no pieces
    if actions.group_order is None:
        actions.group_order = perm_group_order(restricted_perms(ladder.model, feats, actions.tables))
    return estimated_bits(feats, actions, orbit_links(ladder.model, ladder.structure))


def size_class(bits: float | None, cfg: AutoTrainConfig) -> tuple[int, int]:
    """(width, residual blocks) for a rung of 2^bits cosets; the largest class when the size is unknown."""
    if not cfg.sizing:
        return cfg.net.res_dim, cfg.net.num_blocks
    for top, width, blocks in cfg.size_classes:
        if bits is not None and bits <= top:
            return int(width), int(blocks)
    _top, width, blocks = cfg.size_classes[-1]
    return int(width), int(blocks)


def next_size(width: int, blocks: int, cfg: AutoTrainConfig) -> tuple[int, int]:
    """The width repair's next size: the next larger class, then ``wider_res_dim`` at the largest class's depth."""
    sizes = [(int(w), int(b)) for _t, w, b in cfg.size_classes] if cfg.sizing else []
    for w, b in sizes:
        if w * w * b > width * width * blocks:
            return w, b
    return cfg.wider_res_dim, max(blocks, cfg.net.num_blocks)


def _warm_start(old: RungValue, env: RungEnv) -> RungValue:
    """A value network for a new action set that starts from ``old``'s weights (its input, the rung's feature vector, does
    not depend on the actions). The output scale is kept, so the values keep their meaning."""
    new = RungValue(env, old.net_cfg, old.up_cfg, old.tr_cfg)
    a, b = new.state, old.state
    a.net.load_state_dict(b.net.state_dict())
    a.target.load_state_dict(b.target.state_dict())
    new.set_scale(b.net.scale)
    a.target_is_zero = b.target_is_zero
    a.itr, a.update, a.target_updates, a.history = b.itr, b.update, b.target_updates, list(b.history)
    return new


def _silent(_message: str) -> None:
    pass


class Autopilot:
    """The training of one learned rung (see the module docstring). ``ladder`` is rebuilt when a repair or a bridge changes the
    rung's specification: read it again after ``run``."""

    def __init__(self, ladder: Ladder, index: int, cache_dir: str | Path, cfg: AutoTrainConfig | None = None,
                 set_spec: Callable[[int, RungSpec], Ladder] | None = None, extra_states: np.ndarray | None = None,
                 device: str | None = None, log: Log | None = None) -> None:
        self.ladder, self.index, self.cache = ladder, index, Path(cache_dir)
        self.cfg, self.set_spec, self.device, self.log = cfg or AutoTrainConfig(), set_spec, device, log or print_log
        self.extra_states = extra_states if extra_states is not None and len(extra_states) else None
        self.again = extra_states is not None                        # train it even if it had finished
        if self.rung.spec.mode != "learned":
            raise ValueError(f"rung {self.rung.spec.name} is not a learned rung")
        if self.rung.heuristic is not None and not isinstance(self.rung.heuristic, RungValue):
            raise ValueError(f"rung {self.rung.spec.name} has a {self.rung.heuristic.kind} network: the autopilot trains value "
                             "networks (python -m deeprubik train rung goes on with any)")
        self.cache.mkdir(parents=True, exist_ok=True)
        stem = rung_stem(index, self.rung.spec)
        self.record_file, self.net_file, self.best_file, self.states_file = (
            self.cache / f"{stem}{ending}" for ending in (".train.json", ".pt", ".best.pt", ".states.npz"))
        self.record: dict[str, Any] = {}
        self.value: RungValue
        self.test: np.ndarray
        self.final: np.ndarray

    @property
    def rung(self) -> Rung:
        return self.ladder.rungs[self.index]

    @property
    def fingerprint(self) -> str:
        return self.rung.info["fingerprint"]["actions"]

    @property
    def time_cap(self) -> float:
        """Seconds per test state."""
        return time_per_state(self.rung.quotient.n_actions, self.cfg.eval_time, self.cfg.eval_time_moves)

    @property
    def title(self) -> str:
        return f"rung {self.index} [{self.rung.spec.name}]"

    def run(self, budget_minutes: float | None = None) -> dict:
        """Train for ``budget_minutes`` more (by default what is left of the config's time). Returns the record; one with status
        ``needs_counter`` asks for an earlier rung to be changed first."""
        saved = self._saved_record()
        if saved and saved["status"] == "done" and not self.again and self.rung.heuristic is not None:
            self.log(f"{self.title}: already trained ({saved['minutes']:.0f} min, final test "
                     f"{100 * saved['final']['solved']:.0f}% solved)")
            return saved
        cfg = self.cfg
        self.test, self.final = rung_states(self.ladder, self.index, self.states_file, cfg.test_states, cfg.final_states,
                                            cfg.seed, cfg.min_depth, cfg.max_depth, self.log)
        if self.extra_states is not None:
            self.test = np.concatenate([self.test, self.extra_states])
            self.log(f"  {len(self.extra_states)} states the solver failed on are added to the test states")
        bridge, plan = self._check_reach()
        if plan is not None:
            return {"status": "needs_counter", "counter": plan, "rung": self.rung.spec.name}
        self._start(saved)
        self.record["bridge"] = bridge
        self._train(60 * (budget_minutes if budget_minutes is not None else max(0.0, cfg.max_minutes - self.record["minutes"])))
        self._finish()
        return self.record

    # -- before training ---------------------------------------------------------------------------------------------
    def _saved_record(self) -> dict | None:
        if not self.record_file.exists():
            return None
        record = json.loads(self.record_file.read_text())
        if record.get("fingerprint") == self.fingerprint:
            return record
        self.log(f"  {self.record_file.name} is for other actions: set aside as "
                 f"{retire(self.record_file, record.get('fingerprint')).name}")
        return None

    def _rebuild(self, spec: RungSpec) -> None:
        """The ladder with this rung changed."""
        if self.set_spec is not None:
            self.ladder = self.set_spec(self.index, spec)
        else:
            self.ladder.specs[self.index] = spec
            self.ladder.build(cache_dir=self.cache)

    def _check_reach(self) -> tuple[dict | None, dict | None]:
        """Can the rung's actions reach the test states? The states the earlier rungs leave are what the rung is tested on, after
        its bridge words (``deeprubik.ladder.reach``) have carried the ones its actions cannot reach into the set they can. The
        network is trained on its own actions only. Returns what the bridges do, and the plan for a counter slot in an earlier
        rung (``deeprubik.ladder.label``) where one makes the bridge unnecessary."""
        cfg, log, rung = self.cfg, self.log, self.rung
        if rung.spec.action_words is not None:                    # its designer has proven what it reaches, and with which words
            return (None if rung.bridger is None else self._bridge_tests(rung.bridger)), None
        if not cfg.reach_check:
            return None, None
        have = list(rung.spec.bridge_words or [])
        n_states = len(self.test) + len(self.final)
        words, report = close_gap(self.ladder, self.index, np.concatenate([self.test, self.final]), existing=have,
                                  candidates=cfg.reach_candidates, max_bridges=max(cfg.reach_max_bridges - len(have), 0),
                                  seed=cfg.seed, log=log)
        if words:
            lengths = ", ".join(str(self.ladder.model.word_cost(w)) for w in words)
            log(f"  reach: adding {len(words)} bridge words ({lengths} moves), applied before the rung's search")
            self._rebuild(replace(rung.spec, bridge_words=have + [list(w) for w in words]))    # the fingerprint stays the same
        info = None
        if self.rung.bridger is not None:
            info = self._bridge_tests(self.rung.bridger)
            if info["states_bridged"] and cfg.reach_counter and not any(s.counter for s in self.ladder.specs[:self.index]):
                plan = plan_counter(self.ladder, self.index, log=log)
                if plan is not None:
                    log(f"  reach: the bridge is a coset label that rung {plan['rung']} can steer: a counter slot goes into "
                        f"rung {plan['rung']}, which is trained again; this rung's bridge stays as a safety net")
                    return info, plan
        if report.unreachable.any():
            log(f"  reach: WARNING {int(report.unreachable.sum())} of {n_states} test states are outside what this rung can "
                "reach, bridge words or not; training cannot solve them")
        return info, None

    def _bridge_tests(self, bridger: Bridger) -> dict:
        """The test states after their bridge words, as the solver goes on from them."""
        self.test, c_test, ok_test = bridger.bridge(self.test)
        self.final, c_final, ok_final = bridger.bridge(self.final)
        costs = np.concatenate([c_test, c_final])
        info = {"words": [list(w) for w in bridger.words[:len(bridger.words) // 2]],
                "states_bridged": int((costs > 0).sum()), "states": len(costs),
                "mean_cost_of_bridged": float(costs[costs > 0].mean()) if (costs > 0).any() else 0.0,
                "mean_cost_all": float(costs.mean()), "unbridgeable": int((~np.concatenate([ok_test, ok_final])).sum())}
        self.log(f"  reach: {info['states_bridged']} of {len(costs)} test states are bridged first "
                 f"({info['mean_cost_of_bridged']:.0f} moves each, {info['mean_cost_all']:.0f} on average over all)")
        return info

    def _start(self, saved: dict | None) -> None:
        """The network to train and its record: a new one with a measured walk length and size, or the one that is there."""
        cfg, log = self.cfg, self.log
        self.record = saved or self._new_record()
        record, value = self.record, self.rung.heuristic
        if value is None:
            size = dict(res_dim=record["res_dim"], num_blocks=record.get("num_blocks", cfg.net.num_blocks))
            value = self._network(replace(cfg.net, **size), replace(cfg.up), replace(cfg.tr))
        assert isinstance(value, RungValue)
        self.value, up = value, value.up_cfg
        up.walk_max = record["walk_max"]
        for name, setting in record.get("targets", {}).items():           # a run keeps the targets it started with
            setattr(up, name, setting)
        if "targets" in record and up.target_mode != cfg.up.target_mode:
            log(f"  this run started with target_mode {up.target_mode} and keeps it")
        if up.target_mode != "one_step":
            log(f"  targets: {up.target_mode}, {up.search_expansions} nodes per search, "
                f"weight {up.search_weight:g} on the cost so far, share {up.search_share:g}")
        value.fingerprint = self.fingerprint
        if self.again:
            record["phase"] = "A"
            record.pop("best", None)                # a larger test set: earlier best scores are not comparable
        record["status"] = "running"

    def _new_record(self) -> dict:
        cfg, log, q, value = self.cfg, self.log, self.rung.quotient, self.rung.heuristic
        curve = match_curve(RungEnv(q, self.device))
        mix = mixing_length(curve)
        walk = walk_for(mix, cfg.walk_factor, cfg.walk_min, cfg.walk_cap)
        log(f"{self.title}: {q.n_slots} slots x {q.n_classes} classes, {q.n_actions} actions; "
            f"walks mix in {mix} actions (slots at goal: {float(curve[-len(curve) // 10:].mean()):.3f} mixed, "
            f"{float((self.test == q.goal).mean()):.3f} on solver states) "
            f"-> walks of up to {walk} actions; tests allow {self.time_cap:.0f} s per state")
        bits = None
        if value is not None:
            width, blocks = value.net_cfg.res_dim, value.net_cfg.num_blocks
            log(f"  continuing from the existing network ({value.update} updates)")
        else:
            bits = rung_bits(self.ladder, self.rung) if cfg.sizing else None
            width, blocks = size_class(bits, cfg)
            if cfg.sizing:
                log(f"  network: {width} x {blocks} for ~2^{bits if bits is None else round(bits, 1)} cosets "
                    f"(size classes {cfg.size_classes})")
        return {"fingerprint": self.fingerprint, "rung": self.rung.spec.name, "status": "running", "phase": "A",
                "mixing_length": mix, "walk_max": walk, "res_dim": width, "num_blocks": blocks, "bits": bits,
                "actions": q.n_actions, "targets": {k: getattr(cfg.up, k) for k in TARGET_FIELDS},
                "repairs": [], "tests": [], "minutes": 0.0, "config": asdict(cfg)}

    def _network(self, net: ResnetConfig, up: DaviConfig, tr: TrainerConfig) -> RungValue:
        return RungValue(RungEnv(self.rung.quotient, self.device), net, up, tr)

    # -- training ----------------------------------------------------------------------------------------------------
    def _train(self, budget: float) -> None:
        """Rounds of training and testing until phase B ends, every repair has failed, or ``budget`` seconds are over."""
        cfg, record, log = self.cfg, self.record, self.log
        began, minutes_before = time.time(), record["minutes"]
        # progress is judged on the tests since the last repair (or since this call, for a repair round)
        last = record["repairs"][-1] if record["repairs"] else None
        self.repair_mark = len(record["tests"]) if self.again else (last["test_index"] if last else 0)
        self.repair_update = self.value.update if self.again or last is None else last["restart_update"]
        while True:
            left = budget - (time.time() - began)
            if left <= 0:
                record["status"] = "done" if record["phase"] == "B" else "stopped"
                log(f"  time cap reached in phase {record['phase']}")
                return
            seconds = min(60 * cfg.round_minutes, max(1.0, left))
            self.value.train(minutes=seconds / 60, checkpoint=self.net_file, log=_silent)
            test = solve_states(self.value, self.test, cfg.eval_beam, cfg.eval_weight, self.time_cap,
                                cfg.eval_give_up, budget=cfg.eval_budget * seconds)
            record["minutes"] = minutes_before + (time.time() - began) / 60
            self._note(test)
            if solved_all(test, cfg.target):
                self._keep_if_best(test)
            if record["phase"] == "A":
                if solved_all(test, cfg.target):
                    record["phase"] = "B"
                    log("  phase B: every test state solved; training on while solutions get shorter")
                elif self._stuck() and not self._repair():
                    record["status"] = "failed"
                    log("  every repair has been tried and the rung still does not solve its test states")
                    return
            elif (plateaued(record["tests"], cfg.plateau_tests, cfg.plateau_gain, cfg.target)
                  and values_settled(record["tests"], cfg.plateau_tests, cfg.calib_gain, cfg.target)):
                record["status"] = "done"
                log(f"  done: mean cost has not dropped by {100 * cfg.plateau_gain:g}% and values/cost has not risen by "
                    f"{cfg.calib_gain:g} in {cfg.plateau_tests} tests")
                return
            self._save_record()

    def _note(self, test: dict) -> None:
        """The test in the record and in the log."""
        record, value = self.record, self.value
        row = value.history[-1] if value.history else {}
        loss, cal = row.get("loss"), calibration(test)
        record["tests"].append({"update": value.update, "minutes": round(record["minutes"], 2), "walk_max": value.walk_max,
                                "loss": loss, "target_mean": row.get("target_mean"), **test})
        cost = "-" if test["mean_cost"] is None else f"{test['mean_cost']:.1f}"
        self.log(f"  update {value.update:4d} ({record['minutes']:5.1f} min): solved {100 * test['solved']:5.1f}% of "
                 f"{test['tested']} test states, mean cost {cost}, {test['seconds_per_state']:.1f} s each; "
                 f"loss {loss if loss is None else round(loss, 4)}, walks {value.walk_max}"
                 + ("" if cal is None else f"; values/cost {cal:.2f}"))

    def _keep_if_best(self, test: dict) -> None:
        """The network to keep is the latest within ``keep_within`` of the best mean cost seen, so a later network whose values
        have propagated further wins over an earlier one that only matches it within the test's noise."""
        record, cost = self.record, test["mean_cost"]
        record["best_cost_seen"] = min(record.get("best_cost_seen", math.inf), cost)
        if cost <= record["best_cost_seen"] * (1 + self.cfg.keep_within):
            self.value.save(self.best_file)
            record["best"] = {"update": self.value.update, "mean_cost": cost, "test_index": len(record["tests"]) - 1}

    # -- repairs -----------------------------------------------------------------------------------------------------
    def _stuck(self) -> bool:
        return (stalled(self.record["tests"][self.repair_mark:], self.cfg.stall_tests)
                and self.value.update - self.repair_update >= self.cfg.min_updates_per_repair)

    def _repair(self) -> bool:
        """Change the next thing on the list. False when the list is through."""
        cfg, repairs = self.cfg, self.record["repairs"]
        done = Counter(r["kind"] for r in repairs)
        if done["walk"] < cfg.max_walk_repairs:
            repair = self._longer_walks()
        elif done["actions"] < cfg.max_action_repairs and self.rung.spec.action_words is None:
            repair = self._more_actions()
        elif done["width"] < cfg.max_width_repairs:
            repair = self._larger_network()
        else:
            return False
        self.repair_mark, self.repair_update = len(self.record["tests"]), self.value.update
        repairs.append({**repair, "test_index": self.repair_mark, "restart_update": self.repair_update})
        return True

    def _longer_walks(self) -> dict:
        cfg, value = self.cfg, self.value
        before = value.walk_max
        walk = int(min(cfg.walk_cap, math.ceil(before * cfg.walk_growth)))
        self.log(f"  repair: no progress in {cfg.stall_tests} tests; walks {before} -> {walk}")
        value.up_cfg.walk_max = self.record["walk_max"] = walk
        return {"kind": "walk", "update": value.update, "from": before, "to": walk}

    def _more_actions(self) -> dict:
        """More of the cheapest moves and of those that leave their subgroup. The network keeps its weights."""
        spec, growth = self.rung.spec, self.cfg.action_growth
        spec = replace(spec, max_actions=spec.max_actions * growth, max_bridges=spec.max_bridges * growth)
        self.log(f"  repair: no progress; actions: up to {spec.max_actions} cheapest and {spec.max_bridges} subgroup-leaving "
                 "moves (network kept)")
        self.value.save(self.net_file)
        self._rebuild(spec)
        q = self.rung.quotient
        self.value = _warm_start(self.value, RungEnv(q, self.device))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.record["fingerprint"] = self.value.fingerprint = self.fingerprint
        self.record["actions"] = q.n_actions
        self.record.pop("best", None)                     # saved for the old action set
        return {"kind": "actions", "update": self.value.update, "actions": q.n_actions, "max_actions": spec.max_actions,
                "max_bridges": spec.max_bridges}

    def _larger_network(self) -> dict:
        old = self.value
        width, blocks = next_size(old.net_cfg.res_dim, old.net_cfg.num_blocks, self.cfg)
        self.log(f"  repair: no progress; a new, larger network ({width} x {blocks})")
        self.record["res_dim"], self.record["num_blocks"] = width, blocks
        self.value = self._network(replace(old.net_cfg, res_dim=width, num_blocks=blocks), old.up_cfg, old.tr_cfg)
        self.value.fingerprint = self.fingerprint
        self.record.pop("best", None)                     # saved for the narrower network
        return {"kind": "width", "update": old.update, "res_dim": width, "num_blocks": blocks}

    # -- after training ----------------------------------------------------------------------------------------------
    def _finish(self) -> None:
        """Go back to the best network, give it to the rung, and test it on the other states."""
        cfg, record, value, log = self.cfg, self.record, self.value, self.log
        best = record.get("best")
        if best and self.best_file.exists() and value.update != best["update"]:      # a later test was worse
            last = record["tests"][-1]
            how = (f"scored {last['mean_cost']:.1f}" if solved_all(last, cfg.target)
                   else f"solved {100 * last['solved']:.1f}% of {last['tested']} test states")
            log(f"  keeping the network of update {best['update']} (mean cost {best['mean_cost']:.1f}); "
                f"the last test (update {last['update']}) {how}")
            value.load(self.best_file)
            value.fingerprint = self.fingerprint
        value.save(self.net_file)
        self.rung.heuristic = value
        log(f"  final test on {len(self.final)} other states:")
        final = record["final"] = solve_states(value, self.final, cfg.eval_beam, cfg.eval_weight, self.time_cap,
                                               give_up=len(self.final), max_failures=cfg.final_max_failures)
        log(f"  solved {100 * final['solved']:.1f}%, mean cost "
            f"{'-' if final['mean_cost'] is None else round(final['mean_cost'], 1)}, {final['seconds_per_state']:.1f} s each")
        record["updates"] = value.update
        kept = record["tests"][best["test_index"]] if best else None
        cal = record["calibration"] = calibration(kept if kept else final)
        if cal is not None:
            log(f"  values/cost of the kept network {cal:.2f}"
                + (f": below {cfg.calib_warn:g}, its values are compressed (a student distilled from them may not rank "
                   "sibling moves)" if cal < cfg.calib_warn else ""))
        self._save_record()

    def _save_record(self) -> None:
        self.record_file.write_text(json.dumps(self.record, indent=1))


def autotrain_rung(ladder: Ladder, index: int, cache_dir: str | Path, cfg: AutoTrainConfig | None = None,
                   set_spec: Callable[[int, RungSpec], Ladder] | None = None, extra_states: np.ndarray | None = None,
                   budget_minutes: float | None = None, device: str | None = None,
                   log: Log | None = None) -> tuple[Ladder, dict]:
    """Train learned rung ``index`` as described in the module docstring.

    ``set_spec(index, spec)`` must store a changed rung specification (a repair of the action set) and return
    the ladder rebuilt with it; without it the ladder's own specs are changed and it is rebuilt in place.
    ``extra_states`` are added to the test states (states the full solver failed on), and train the rung
    again even if it had finished. Returns the (possibly rebuilt) ladder and the training record."""
    pilot = Autopilot(ladder, index, cache_dir, cfg, set_spec, extra_states, device, log)
    record = pilot.run(budget_minutes)
    return pilot.ladder, record


def rung_calibrations(run_dir: str | Path) -> list[tuple[str, float | None, str]]:
    """(rung file stem, values/cost of the network it kept, status) of every rung the autopilot trained in a run folder: are they
    fit to teach a student? A wide beam still solves with compressed values, but a student distilled from them cannot rank
    sibling moves: the 5x5x5's first edge rung (2^118.9) solved every state at beam 4,096 with calibration 0.28, and its
    student never left that rung. Converged rungs reach 0.8-0.98."""
    out = []
    for path in sorted((Path(run_dir) / RUNGS_FOLDER).glob("rung*.train.json")):
        record = json.loads(path.read_text())
        kept = record["tests"][record["best"]["test_index"]] if record.get("best") else record.get("final")
        value = record.get("calibration", calibration(kept) if kept else None)
        out.append((path.name.removesuffix(".train.json"), value, record.get("status", "?")))
    return out
