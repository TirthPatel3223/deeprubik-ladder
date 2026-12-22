"""What network to train on an environment, and making it: new, going on with a run, or from another network's weights."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from deeprubik.base.checkpoint import load_checkpoint, retire
from deeprubik.base.env import Env
from deeprubik.base.levers import LeverError, parse_levers
from deeprubik.base.trainer import Log, TrainerConfig, print_log
from deeprubik.heuristics import Heuristic, RungQV, RungValue, load_heuristic
from deeprubik.nnets.resnet_fc import ResnetConfig
from deeprubik.updaters.walks import WalkConfig

KINDS: dict[str, type[Heuristic]] = {"v": RungValue, "qv": RungQV}


@dataclass(frozen=True)
class NetworkPlan:
    """The kind of network, its levers, and where its weights come from."""
    kind: str = "v"                      # v: a value network; qv: Q and V in one network
    net: str = ""                        # lever strings, over the defaults of a new network or over what a network
    up: str = ""                         # that is gone on with was trained with
    tr: str = ""
    init: str | Path | None = None       # start from this network's weights
    fresh: bool = False                  # start again even if the run has a checkpoint (which is set aside)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"no network kind {self.kind!r}; there are {', '.join(KINDS)}")


@dataclass
class Defaults:
    """A new network's settings where the plan says nothing."""
    net: ResnetConfig
    up: WalkConfig
    tr: TrainerConfig


def run_files(checkpoint: str | Path) -> list[Path]:
    """Every file a training run keeps (``deeprubik.heuristics.rounds``)."""
    checkpoint = Path(checkpoint)
    return [checkpoint, *(checkpoint.with_name(checkpoint.stem + ending) for ending in (".best.pt", ".train.json"))]


def planned_network(env: Env, plan: NetworkPlan, checkpoint: str | Path, defaults: Defaults, fingerprint: str | None = None,
                    log: Log = print_log, kind: type[Heuristic] | None = None) -> Heuristic:
    """The network ``plan`` describes, ready to train. The run in ``checkpoint`` is gone on with if there is one; otherwise the
    network starts from ``plan.init`` or from nothing. ``fingerprint`` says what it is trained for: a network of anything else is
    refused. ``kind`` is for a class that is not among ``KINDS``."""
    checkpoint = Path(checkpoint)
    if plan.fresh:
        for path in run_files(checkpoint):
            if path.exists():
                log(f"{path.name} is set aside as {retire(path, 'earlier-run').name}")
    source = checkpoint if checkpoint.exists() else plan.init
    named, kind = kind is None, kind or KINDS[plan.kind]
    if source is None:
        made = kind(env, parse_levers(ResnetConfig, plan.net, defaults.net), _turned(kind, plan.up, defaults.up),
                    parse_levers(TrainerConfig, plan.tr, defaults.tr))
        made.fingerprint = fingerprint
        return made
    data = load_checkpoint(source)
    made = load_heuristic(env, data) if named else kind.from_data(env, data, str(source))
    if not isinstance(made, kind):
        raise ValueError(f"{source} holds a {made.kind} network, not the {plan.kind} network asked for")
    if fingerprint is not None and made.fingerprint not in (None, fingerprint):
        raise ValueError(f"{source} was trained for something else (other actions, or another goal)")
    if parse_levers(ResnetConfig, plan.net, made.net_cfg) != made.net_cfg:
        raise LeverError(f"{source} is a network of another size: its size cannot be changed, only a new one can have {plan.net}")
    turned = _turned(kind, plan.up, made.up_cfg)
    for name in kind.fixed_settings:
        if getattr(turned, name) != getattr(made.up_cfg, name):
            raise LeverError(f"{source} was trained with {name} {getattr(made.up_cfg, name)}, which cannot be changed")
    # in place: the network's parts hold these configs already
    _assign(made.up_cfg, turned)
    _assign(made.tr_cfg, parse_levers(TrainerConfig, plan.tr, made.tr_cfg))
    made.fingerprint = fingerprint
    if source != checkpoint:
        made.state.trained_seconds = 0.0                       # a run of its own, on the same optimiser
    log(f"{'going on with' if source == checkpoint else 'starting from'} {source} (update {made.update}, "
        f"{made.state.trained_seconds / 60:.0f} min of this run)")
    return made


def _turned(kind: type[Heuristic], levers: str, base: WalkConfig) -> WalkConfig:
    if not isinstance(base, kind.updater_config):
        raise TypeError(f"a {kind.__name__} is trained with a {kind.updater_config.__name__}, not a {type(base).__name__}")
    return parse_levers(kind.updater_config, levers, replace(base))


def _assign(config: Any, values: Any) -> None:
    for name, value in vars(values).items():
        setattr(config, name, value)
