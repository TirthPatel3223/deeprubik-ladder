"""Training the network of one rung by hand, beside the ladder's own.

    run = RungRun(ladder, index, "data/rungs/maltese/ring_lhbl.pt", NetworkPlan(up="lhbl_18cur"))
    run.train()                        # in rounds; stop it any time, the same call goes on
    run.install()                      # give it to the ladder if it beats the ladder's network

The autopilot (``deeprubik.ladder.autotrain``) trains a ladder's rungs with no one watching and chooses the walks and the
network's size itself. This is for everything else: trying a lever on one rung, going on with a network that stopped too early, a
landing-aware value network, or a Q-and-V network distilled from the ladder's value network for fast solving. The ladder's
network is never touched before ``install``, which compares the two on states neither was chosen by.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deeprubik.base.checkpoint import retire, save_checkpoint
from deeprubik.base.levers import format_levers, lever
from deeprubik.base.trainer import Log, print_log
from deeprubik.heuristics import Heuristic, RungQV, RungValue, load_heuristic
from deeprubik.heuristics.plan import Defaults, NetworkPlan, planned_network
from deeprubik.heuristics.rounds import RoundConfig, SearchRounds, SearchTestConfig
from deeprubik.heuristics.testing import beats, calibration, solve_states, time_per_state
from deeprubik.ladder.autotrain import AutoTrainConfig, rung_bits, size_class
from deeprubik.ladder.ladder import Ladder, rung_stem
from deeprubik.ladder.rung_states import rung_states
from deeprubik.updaters.qv import QVConfig
from deeprubik.updaters.walks import match_curve, mixing_length, walk_for

TEACHER_SEARCH = (4096, 0.3)                 # beam width and weight a Q network's teacher is measured with


@dataclass
class RungStatesConfig:
    """The states a rung's network is judged on, and those its own searches start from in training."""
    final_states: int = lever(64, "fst", "other states, on which install compares it with the ladder's network")
    min_depth: int = lever(2000, "dmin", "shortest scramble behind such a state, in moves")
    max_depth: int = lever(5000, "dmax", "longest scramble behind such a state, in moves")
    train_starts: int = lever(96, "starts", "states the searches of a Q-and-V network start from while it trains; 0: walks only")
    train_seed: int = lever(100, "tseed", "seed of those")


class RungRun:
    """One training run: rung ``index`` of a built ladder, kept in ``checkpoint`` and the files beside it."""

    def __init__(self, ladder: Ladder, index: int, checkpoint: str | Path, plan: NetworkPlan | None = None,
                 rounds: RoundConfig | None = None, tests: SearchTestConfig | None = None,
                 states: RungStatesConfig | None = None, goal: str = "plain", teacher: str | Path | None = None,
                 device: str | None = None, log: Log | None = None) -> None:
        self.ladder, self.index, self.checkpoint = ladder, index, Path(checkpoint)
        self.plan, self.goal = plan or NetworkPlan(), goal
        self.rounds, self.tests = rounds or RoundConfig(test_states=32), tests or SearchTestConfig()
        self.states_cfg, self.log = states or RungStatesConfig(), log or print_log
        self.rung = ladder.rungs[index]
        if self.rung.spec.mode != "learned":
            raise ValueError(f"rung {self.rung.spec.name} is an exact table: there is nothing to train")
        self.env = ladder.rung_env(index, goal, device)
        self.goal = self.env.goal_name
        if self.goal != "plain" and self.rung.bridger is not None:
            raise ValueError(f"rung {self.rung.spec.name} has bridge words, which a landing goal does not know about")
        self.fingerprint = ladder.network_fingerprint(index, self.goal)
        self.teacher = self._load_teacher(teacher) if self.plan.kind == "qv" else None
        self.test_states, self.final_states = self._states("test", self.rounds.test_states, self.states_cfg.final_states,
                                                           self.rounds.test_seed)
        self.network = planned_network(self.env, self.plan, self.checkpoint, self._defaults(), self.fingerprint, self.log)

    # -- before training ---------------------------------------------------------------------------------------------
    def _load_teacher(self, path: str | Path | None) -> RungValue | None:
        """The value network that labels a Q-and-V network's states: the ladder's own unless a file is given."""
        found = load_heuristic(self.env, path) if path is not None else self.rung.heuristic
        if found is None or not isinstance(found, RungValue):
            return None                                        # self labels need none; the updater says so if it does
        if found.env.goal_name != self.goal:
            raise ValueError(f"the teacher was trained for the goal {found.env.goal_name}, not {self.goal}")
        return found

    def _states(self, purpose: str, n: int, n_final: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Solver-met states, after the rung's bridge words, kept beside the checkpoint for the next run."""
        cfg = self.states_cfg
        path = self.checkpoint.parent / f"{rung_stem(self.index, self.rung.spec)}.{purpose}_{n}_{n_final}_{seed}.npz"
        quotient = None if self.goal == "plain" else self.env.q
        pair = rung_states(self.ladder, self.index, path, n, n_final, seed, cfg.min_depth, cfg.max_depth, self.log, quotient)
        if self.rung.bridger is None:
            return pair
        return self.rung.bridger.bridge(pair[0])[0], self.rung.bridger.bridge(pair[1])[0]

    def _defaults(self) -> Defaults:
        """What the autopilot would choose for this rung; for a Q-and-V network, walks as long as its teacher's."""
        auto = AutoTrainConfig()
        if self.plan.kind == "qv":
            walk = self.teacher.walk_max if self.teacher is not None else QVConfig().walk_max
            return Defaults(replace(RungQV.default_net), QVConfig(walk_max=walk), replace(RungQV.default_trainer))
        if self.checkpoint.exists() or self.plan.init is not None:         # not used: the network brings its own
            return Defaults(replace(auto.net), replace(auto.up), replace(auto.tr))
        mix = mixing_length(match_curve(self.ladder.rung_env(self.index, "plain", str(self.env.device))))
        width, blocks = size_class(rung_bits(self.ladder, self.rung), auto)
        return Defaults(replace(auto.net, res_dim=width, num_blocks=blocks),
                        replace(auto.up, walk_max=walk_for(mix, auto.walk_factor, auto.walk_min, auto.walk_cap)),
                        replace(auto.tr))

    # -- training ----------------------------------------------------------------------------------------------------
    def train(self) -> dict:
        """Rounds of training and testing. Returns the run's record (``"paused": True`` in it when it was paused)."""
        net, q = self.network, self.env.q
        size = sum(p.numel() for p in net.net.parameters()) / 1e6
        self.log(f"rung {self.index} [{self.rung.spec.name}], goal {self.goal}: {q.n_slots} slots x {q.n_classes} classes, "
                 f"{q.n_actions} actions")
        self.log(f"network {self.plan.kind} {format_levers(net.net_cfg) or 'default'} ({size:.2f} M parameters); updater "
                 f"{format_levers(net.up_cfg) or 'default'}; trainer {format_levers(net.tr_cfg) or 'default'}")
        if isinstance(net, RungQV):
            net.teacher = None if self.teacher is None else self.teacher.frozen()
            if self.states_cfg.train_starts > 0:
                found = self._states("starts", self.states_cfg.train_starts, 0, self.states_cfg.train_seed)[0]
                net.starts = torch.as_tensor(found, dtype=self.env.goal_batch(1).dtype, device=self.env.device)
        about: dict[str, Any] = {"rung": self.rung.spec.name, "index": self.index, "goal": self.goal, "kind": net.kind,
                                 "fingerprint": self.fingerprint, "init": None if self.plan.init is None else str(self.plan.init)}
        loop = SearchRounds(net, self.test_states, self.checkpoint, self.rounds, self.tests, about, self.log)
        if self.teacher is not None:
            loop.reference("teacher", self.teacher, *TEACHER_SEARCH)
        elif self.rung.heuristic is not None and self.rung.heuristic.env.goal_name == self.goal:
            loop.reference("ladder's network", self.rung.heuristic, self.tests.width, self.tests.weight)
        return loop.run()

    # -- after training ----------------------------------------------------------------------------------------------
    def best(self) -> Heuristic:
        """The network of the run's best test (the last one if no test was complete)."""
        path = self.checkpoint.with_name(self.checkpoint.stem + ".best.pt")
        return load_heuristic(self.env, path if path.exists() else self.checkpoint)

    def install(self, force: bool = False) -> bool:
        """Give the run's best network to the ladder if it is better than the ladder's own on the final states, both searched
        with the tests' beam: more solved, or as many at a lower cost, or as many within 2% of the cost with values that reach
        further (values / costs higher by 0.05; only from one-step targets, since search targets raise values by themselves).
        The old network is set aside, not deleted. The ladder is another solver afterwards, so its acceptance test has to be
        run again."""
        cache = self.ladder.cache_dir
        if cache is None:
            raise ValueError("this ladder was built without a cache: there is nowhere to install a network")
        new, old = self.best(), self.rung.heuristic
        after = self._final(new, "the new network")
        before = None
        if old is not None:
            comparable = old.env.goal_name == self.goal and type(old) is type(new)
            if not comparable and not force:
                self.log(f"the ladder's network is a {old.kind} with the goal {old.env.goal_name}: their costs do not compare on "
                         "this rung alone. Compare whole solutions, then install with force")
                return False
            if comparable:
                before = self._final(old, "the ladder's network")
        if not force and not beats(after, before, by_values=getattr(new.up_cfg, "target_mode", "") == "one_step"):
            self.log("not better: the ladder keeps its network")
            return False
        stem = rung_stem(self.index, self.rung.spec)
        path, record_file = cache / f"{stem}.pt", cache / f"{stem}.train.json"
        if path.exists():
            self.log(f"the old network is kept as {retire(path, 'replaced').name}")
        new.fingerprint = self.fingerprint
        new.save(path)
        self.rung.heuristic = new
        if record_file.exists():                                # the autopilot's record of this rung
            record = json.loads(record_file.read_text())
            record["replaced_by"] = {"run": str(self.checkpoint), "update": new.update, "final": after, "before": before}
            record_file.write_text(json.dumps(record, indent=1))
        self.log(f"installed as {path}; run the ladder's acceptance test again")
        return True

    def _final(self, network: Heuristic, name: str) -> dict:
        cap = self.rounds.test_seconds or time_per_state(network.env.n_actions)
        out = solve_states(network, self.final_states, self.tests.width, self.tests.weight, cap, give_up=len(self.final_states))
        out["calibration"] = calibration(out)
        cost = "-" if out["mean_cost"] is None else f"{out['mean_cost']:.1f}"
        self.log(f"{name} on {out['n']} final states at beam {self.tests.width}: solved {out['solved']:.0%}, mean cost {cost}"
                 + ("" if out["calibration"] is None else f", values/cost {out['calibration']:.2f}"))
        return out


def copy_network(source: Ladder, index: int, target: Ladder, to: int, log: Log = print_log) -> Path:
    """Give rung ``to`` of ``target`` the network of rung ``index`` of another ladder, with its training record. Allowed only
    when the two rungs are the same graph: the same slots, and the same actions with the same effect and cost."""
    a, b = source.rungs[index], target.rungs[to]
    if a.heuristic is None:
        raise ValueError(f"rung {a.spec.name} has no trained network")
    if a.heuristic.env.goal_name != "plain":
        raise ValueError("a landing-aware network also depends on the rung after it")
    p, q = a.quotient, b.quotient
    if p.n_classes != q.n_classes or not all(np.array_equal(getattr(p, part), getattr(q, part))
                                             for part in ("goal", "src", "lut", "costs")):
        raise ValueError(f"rungs {a.spec.name} and {b.spec.name} are not the same graph: a network does not carry over")
    if target.cache_dir is None:
        raise ValueError("the target ladder has no cache folder")
    stamp, stem = target.network_fingerprint(to), rung_stem(to, b.spec)
    path = target.cache_dir / f"{stem}.pt"
    for old in (path, path.with_name(f"{stem}.train.json")):
        if old.exists():
            log(f"{old.name} is set aside as {retire(old, 'replaced').name}")
    save_checkpoint(path, {**a.heuristic.checkpoint(), "fingerprint": stamp})
    b.heuristic = load_heuristic(target.rung_env(to), path)
    record_file = source.cache_dir / f"{rung_stem(index, a.spec)}.train.json" if source.cache_dir is not None else None
    if record_file is not None and record_file.exists():             # so that the autopilot does not train it again
        record = json.loads(record_file.read_text())
        record.update(fingerprint=stamp, rung=b.spec.name, copied_from=str(record_file))
        path.with_name(f"{stem}.train.json").write_text(json.dumps(record, indent=1))
    log(f"rung {a.spec.name}'s network is now also {path}")
    return path
