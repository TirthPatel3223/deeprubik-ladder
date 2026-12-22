"""Small networks for tests, from one flat set of settings."""
from __future__ import annotations

from deeprubik.base.env import Env
from deeprubik.base.levers import known_fields
from deeprubik.base.trainer import TrainerConfig
from deeprubik.heuristics import RungQV, RungValue
from deeprubik.ladder.quotient import Quotient
from deeprubik.ladder.rung_env import RungEnv
from deeprubik.nnets.resnet_fc import ResnetConfig
from deeprubik.updaters.qv import QVConfig
from deeprubik.updaters.value import DaviConfig
from deeprubik.whole.env import PhasedEnv
from deeprubik.whole.puzzle import WholePuzzle
from deeprubik.whole.value import WholeConfig, WholeUpdater, WholeValue


def _split(up: type, settings: dict) -> tuple:
    configs = [known_fields(c, settings) for c in (ResnetConfig, up, TrainerConfig)]
    unknown = {k for k in settings if not any(hasattr(c, k) for c in configs)}
    assert not unknown, f"no such settings: {unknown}"
    return tuple(configs)


def as_env(where: Env | Quotient, device: str | None = None) -> Env:
    return RungEnv(where, device) if isinstance(where, Quotient) else where


def make_value(where: Env | Quotient, device: str | None = None, **settings) -> RungValue:
    """A value network with its updater ready to be called."""
    value = RungValue(as_env(where, device), *_split(DaviConfig, settings))
    value.updater = value._make_updater()
    return value


def make_qv(where: Env | Quotient, device: str | None = None, teacher=None, starts=None, **settings) -> RungQV:
    qv = RungQV(as_env(where, device), *_split(QVConfig, settings), teacher=teacher, starts=starts)
    if teacher is not None or settings.get("labels") == "self":
        qv.updater = qv._make_updater()
    return qv


def make_whole(wp: WholePuzzle, device: str | None = None, **settings) -> tuple[WholeValue, WholeUpdater]:
    """A whole-puzzle network and its updater. ``test_every`` is 0 unless it is given: these tests test by themselves."""
    value = WholeValue(PhasedEnv(wp, device), *_split(WholeConfig, {"test_every": 0, **settings}), log=lambda _msg: None)
    value.updater = value._make_updater()
    return value, value.updater
