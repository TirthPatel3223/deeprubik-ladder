"""Opening a trained token network as a solver of one puzzle, whichever program trained it."""
from __future__ import annotations

from pathlib import Path

from deeprubik.base.checkpoint import load_checkpoint
from deeprubik.base.trainer import Log
from deeprubik.tokens.distil.catalog import LESSONS
from deeprubik.tokens.heuristic import TokenQ, load_network, net_config
from deeprubik.tokens.rounds import token_solver
from deeprubik.tokens.solver import TokenSolver
from deeprubik.tokens.tasks import learning_task
from deeprubik.tokens.value import TokenValue
from deeprubik.whole.search import PhasedBeamConfig, PhasedBeamSearch
from deeprubik.whole.sources import open_source


def open_token_solver(name: str, checkpoint: str | Path, puzzle: str | None = None, search: PhasedBeamConfig | None = None,
                      device: str | None = None, log: Log = lambda _m: None) -> TokenSolver:
    """``name`` is what ``open_source`` reads. A network that learned by itself brings its own potential with it; one that was
    distilled is used on the puzzles of the catalogue, with the potential of the lesson."""
    data = load_checkpoint(checkpoint)
    if data.get("kind", "").startswith("token_q") or "cfg" in data:
        source = open_source(name, puzzle)
        task = learning_task(source, device, None, net_config(data).pieces, log)
        learner = TokenQ.from_checkpoint([task], checkpoint)
        return token_solver(learner, task, PhasedBeamSearch(search or PhasedBeamConfig()))
    if name not in LESSONS:
        raise KeyError(f"{checkpoint} was distilled: it is used on the puzzles of the catalogue ({', '.join(LESSONS)}), "
                       f"not {name!r}")
    lesson = LESSONS[name].task(device, log)
    value = TokenValue(load_network(checkpoint, lesson.env.device), lesson.env, lesson.baseline)
    return TokenSolver(lesson.source, value, PhasedBeamSearch(search or lesson.beam(4096)), max_steps=lesson.max_steps)
