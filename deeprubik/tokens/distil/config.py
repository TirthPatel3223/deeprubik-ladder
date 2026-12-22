"""Every lever of a distillation run, in the five groups the run is made of."""
from __future__ import annotations

from dataclasses import dataclass, field

from deeprubik.base.levers import lever
from deeprubik.tokens.net import TokenNetConfig

STUDENT = TokenNetConfig(d=192, layers=4, heads=8, generators=True, pieces=True)
"""The network that solved the Maltese (data/universal/probe/maltese/pieces_vonly_192x4_382min_w1024.json). A larger student may
change d, layers and heads only."""


@dataclass
class FitConfig:
    """How the student is fitted to its teachers."""
    minutes: float = lever(120.0, "min", "minutes of training; with the stop rule plateau only a safety limit")
    lr: float = lever(5e-4, "lr", "learning rate after the warm-up")
    lr_min: float = lever(0.05, "lrmin", "share of it left at the end of the half cosine (stop rule clock)")
    warmup: int = lever(300, "warm", "steps over which the learning rate rises")
    batch_size: int = lever(2048, "bs", "states per optimiser step, made of micro-batches of one puzzle each")
    micro_tokens: int = lever(200_000, "mt", "most states times piece tokens in a micro-batch, for the GPU's memory: 200k suits "
                                             "a 12 GB card at 2.75 M parameters, 80k at 16.8 M")
    q_weight: float = lever(0.0, "qw", "weight of the Q head's loss; 0 trains V only")
    q_absolute: float = lever(0.5, "qa", "within it, the weight of Q's level against the order of siblings: the fast search "
                                         "compares children of different parents")
    rank_weight: float = lever(0.2, "rw", "within it, the weight of the listwise ranking loss")
    rank_tau: float = lever(0.15, "rt", "that loss's temperature, in the phase's mean action costs")
    best_child: float = lever(0.25, "best", "share of the children V is fitted to that are the teacher's choice; the rest are "
                                            "random")
    mix: str = lever("draw", "mix", "how a step is shared: each micro-batch's puzzle drawn by weight (a puzzle of few tokens "
                     "then fills a whole step), or every step holding each puzzle's share of the states",
                     choices={"mixDraw": "draw", "mixQuota": "quota"})
    min_micro: int = lever(128, "mm", "quota: a puzzle whose share is smaller joins a step with this many states, by chance")
    new_lr: float = lever(1.0, "nlr", "learning rate of tensors the --init network did not have, against the others'")
    weight_decay: float = lever(0.01, "wd", "decoupled weight decay (AdamW)")
    grad_clip: float = lever(1.0, "clip", "largest gradient norm of a step")
    compile: bool = lever(False, "compile", "torch.compile the encoder (Linux only)")
    seed: int = lever(0, "seed", "seed of the network's first weights and of the draws")


@dataclass
class StatesConfig:
    """Which states the student learns from."""
    source: str = lever("teacher", "from", "besides the walks: the teacher's search states, collected once; also those of the "
                        "student's own searches every round; or also what those searches choose from, kept in a replay buffer",
                        choices={"teacherOnly": "teacher", "studentToo": "both", "frontier": "frontier"})
    pool: int = lever(200_000, "st", "walk states labelled per puzzle and round")
    round_minutes: float = lever(10.0, "rmin", "minutes of training per round of labelled states")
    scrambles: int = lever(4, "ts", "scrambles the teacher searches")
    keep: float = lever(0.02, "tk", "share of the states it values that are kept")
    cap: int = lever(200_000, "tcap", "most of those per puzzle")
    keep_teacher: bool = lever(False, "tsame", "a resumed run keeps the teacher states it has, even if they were collected "
                                               "unevenly")
    share: float = lever(0.2, "own", "share of the pool states drawn from the student's searches")
    head: str = lever("v", "head", "the student's search: V values every child, or the Q head shortlists and V cuts",
                      choices={"byV": "v", "byQ": "q"})
    width: int = lever(64, "B", "its beam")
    rerank: int = lever(2, "R", "by Q: children kept by Q, in beam widths, before V cuts them")
    seconds: float = lever(15.0, "sec", "most seconds of it per puzzle and round")
    own_scrambles: int = lever(2, "os", "studentToo: most scrambles per puzzle and round")
    own_cap: int = lever(20_000, "ocap", "studentToo: most states per puzzle and round")
    start_minutes: float = lever(0.0, "start", "frontier: minutes of training before the searches start (an untrained network "
                                               "searches nothing useful)")
    search_seconds: float = lever(8.0, "one", "frontier: most seconds of one search, so that a lost one stops")
    per_step: int = lever(64, "ps", "frontier: states recorded per search step, of each kind (kept, unselected, shortlisted)")
    buffer: int = lever(500_000, "buf", "frontier: states kept per puzzle over the rounds, oldest dropped first")
    buffer_draw: int = lever(100_000, "bd", "frontier: of those, labelled again each round")
    buffer_min: int = lever(50_000, "bm", "frontier: states needed before they are trained on")


@dataclass
class SteerConfig:
    """Which puzzles, and which of their rungs, get the training."""
    by: str = lever("screen", "by", "puzzles by what the screens show is left to learn; puzzles and rungs by their regret on "
                    "held-out states (no search needed); or fixed shares, by the log of each rung's size",
                    choices={"bySearch": "screen", "byRegret": "regret", "bySize": "bits"})
    floor: float = lever(0.03, "floor", "bySearch: least weight of a puzzle, so that none is forgotten")
    cap: float = lever(0.5, "cap", "largest share of one puzzle")
    uniform: float = lever(0.3, "uni", "byRegret: share of the training spread evenly over puzzles, and by depth over rungs")
    noise: float = lever(0.1, "noise", "byRegret: excess regret up to this counts as none")
    window: int = lever(3, "win", "byRegret: diagnostics averaged")


@dataclass
class StopConfig:
    """When the run ends."""
    rule: str = lever("clock", "rule", "at the time limit; or when learning stops paying, whatever the puzzles",
                      choices={"clock": "clock", "plateau": "plateau"})
    min_minutes: float = lever(60.0, "from", "plateau: no stop before this many minutes")
    patience: int = lever(2, "pat", "plateau: diagnostics in a row without a gain")
    gain: float = lever(0.05, "gain", "plateau: least relative drop of the best waste that counts as one")
    lr_drops: int = lever(2, "drops", "plateau: times the learning rate drops before a plateau ends the run")
    lr_drop: float = lever(0.3, "drop", "plateau: factor of each drop")
    gate_states: int = lever(4, "gs", "plateau: states per puzzle in the screen that decides")
    gate_excess: float = lever(0.05, "gx", "plateau: the run ends when every puzzle solves all of them at most this much longer "
                                           "than its teacher")


@dataclass
class CheckConfig:
    """How the student is measured. The time this takes is not training time."""
    diag_minutes: float = lever(30.0, "diag", "minutes between two diagnostics on held-out states")
    diag_states: int = lever(300, "ds", "held-out states per phase")
    screen_minutes: float = lever(120.0, "screen", "minutes between two screens, which solve scrambles")
    states: int = lever(16, "n", "scrambles per puzzle in a full screen")
    slow_states: int = lever(4, "slow", "of the slow puzzles, in the screens between full ones")
    width: int = lever(1024, "B", "beam of the student and the teacher")
    time_factor: float = lever(3.0, "tf", "time limit per scramble, in the puzzle's usual ones")
    head: str = lever("v", "head", "V values every child, or the Q head shortlists and V cuts", choices={"byV": "v", "byQ": "q"})
    rerank: int = lever(2, "R", "by Q: children kept by Q, in beam widths, before V cuts them")


@dataclass
class DistilConfig:
    """All of it. The lists name puzzles, so they are not levers."""
    fit: FitConfig = field(default_factory=FitConfig)
    states: StatesConfig = field(default_factory=StatesConfig)
    steer: SteerConfig = field(default_factory=SteerConfig)
    stop: StopConfig = field(default_factory=StopConfig)
    check: CheckConfig = field(default_factory=CheckConfig)
    slow_puzzles: tuple[str, ...] = ("maltese",)                    # searched for 90 to 160 s a state
    own_puzzles: tuple[str, ...] = ()                               # frontier: the puzzles the student searches (default all)
    own_seconds: dict[str, float] = field(default_factory=dict)     # frontier: puzzle -> its own ``states.seconds``

    def __post_init__(self) -> None:
        if not 0.0 <= self.states.share < 1.0:
            raise ValueError("the share of the student's own states must be at least 0 and below 1")
        if self.fit.q_weight <= 0:
            if self.states.head == "q" and self.states.source != "teacher":
                raise ValueError("the student searches with the Q head: train it with a q_weight above 0")
            if self.check.head == "q":
                raise ValueError("the screens search with the Q head: train it with a q_weight above 0")
