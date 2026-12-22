"""One command from a puzzle to a certified solver: analyse, design the ladder, build it, train it, accept it.

Stages, each resumable because its results are files in the output directory:

1. analyse  the labelled model and its structure (orbits, pieces, candidate features);
2. ladder   the rung specification: one of the puzzle's registered ladders, or one designed automatically
            (deeprubik/ladder/design.py). It is written to ``ladder.json``, which later stages and re-runs read;
3. build    macros and exact tables (deeprubik/ladder/ladder.py), cached in ``rungs/``;
4. train    every learned rung in order, by the autopilot (deeprubik/ladder/autotrain.py);
5. accept   the acceptance test (deeprubik/ladder/acceptance.py), report in ``acceptance.json``;
6. repair   if the test fails in learned rungs, those rungs are trained again with the failing states
            added to their tests, and the test is run again (at most ``repair_rounds`` times). A failure in
            an exact table is a gap in the ladder itself and is reported, not repaired here.

``report.md`` summarises the run, ``run.json`` records it, and ``auto.log`` has everything that was printed.

A puzzle whose moves can be blocked (bandaged or jumbling, ``deeprubik/sim/partial.py``) first goes through a front
end (``deeprubik/algebra/groupoid.py``, cached in ``front/`` beside the run directory, shared by all runs of the puzzle):
its shape graph, and the home-shape puzzle whose moves are
loops. Stages 1-4 and 6 then run on that home-shape puzzle exactly as on any other, and stage 5 tests the
full puzzle: each test state is brought to the home shape by the shape graph, solved by the ladder, and its
physical solution is replayed with every move's legality checked.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from deeprubik.algebra.groupoid import prepare
from deeprubik.algebra.notation import PartialNotation
from deeprubik.algebra.perm_model import build_point_model
from deeprubik.algebra.structure import analyse
from deeprubik.base.checkpoint import retire
from deeprubik.base.levers import lever
from deeprubik.base.search import RungFailure
from deeprubik.ladder.acceptance import AcceptanceConfig, deep_scrambles, format_summary, run_acceptance
from deeprubik.ladder.autotrain import AutoTrainConfig, autotrain_rung
from deeprubik.ladder.design import propose_ladder
from deeprubik.ladder.ladder import Ladder
from deeprubik.ladder.saved import DESIGN_FILE, RUNGS_FOLDER, LadderDesign
from deeprubik.ladder.shared import SharedConfig, best_shared
from deeprubik.ladder.specs import RungSpec
from deeprubik.ladder.subgroup_chain import design_exact_chain
from deeprubik.utils.fingerprint import puzzle_fingerprint
from deeprubik.utils.log import tee
from deeprubik.utils.paths import DATA


@dataclass
class AutoConfig:
    """The whole run: which ladder is designed, by which rules (``deeprubik.ladder.design``), and what happens when it fails."""
    ladder: str = "auto"                  # "auto" (designed here), "subgroup" (rule 6), "shared" (like every other
                                          # puzzle's, deeprubik/ladder/shared.py) or a registered ladder's name
    radius: int = lever(7, "r", "radius of the ball of short words the build makes the rungs' macros from; larger finds cheaper "
                                "macros and takes far longer")
    propose_radius: int = lever(6, "pr", "the same for the ladder's design")
    table_budget: int = lever(10_000_000, "tb", "largest rung, in cosets, that gets an exact table instead of a network")
    max_single_move_bits: float | None = lever(None, "sb", "rule 5: largest learned rung solved with single moves, in log2 "
                                                           "cosets; by default no cap (64 for a subgroup ladder)")
    max_macro_rung_bits: float | None = lever(None, "mb", "rule 5: largest learned rung solved with macros, in log2 cosets")
    max_rung_mixing: int | None = lever(None, "mixhi", "rule 5: most random actions a learned rung's walks may need to mix")
    subgroup_basis: str = lever("moves", "basis", "rule 6: what generates the subgroups, the puzzle's moves or its single layers",
                                choices={"moves": "moves", "slices": "slices"})
    subgroup_objective: str = lever("tables", "goal", "rule 6: what the chain has fewest of: learned rungs, rungs, or moves",
                                    choices={"fewlearned": "tables", "fewrungs": "rungs", "cheap": "cost"})
    subgroup_known: bool = lever(False, "known", "rule 6: choose the chain among the steps already measured (python -m deeprubik "
                                                 "check steps), for lattices where the search over all of them takes too long")
    min_rung_mixing: int | None = lever(None, "mixlo", "rule 7: a learned rung's macros are the cheapest whose walks still "
                                                       "mix in at least this many actions, so they do not get lost; 7 or more")
    repair_rounds: int = lever(2, "rep", "times the rungs that failed the acceptance test are trained again")
    repair_minutes: float = lever(60.0, "repmin", "training per failing rung each time")
    stop_after: str | None = lever(None, "stop", "end after building the macros, phases and exact tables, or go through to "
                                                "the test", choices={"whole": None, "build": "build"})
    train: AutoTrainConfig = field(default_factory=AutoTrainConfig)
    accept: AcceptanceConfig = field(default_factory=AcceptanceConfig)


def default_out_dir(entry, cfg: AutoConfig) -> Path:
    return DATA / "auto" / entry.name / f"{cfg.ladder}_r{cfg.radius}"


def _locality(specs: list[RungSpec], cfg: AutoConfig, log) -> list[RungSpec]:
    """Rule 7: a learned rung whose actions are chosen by the designer picks the loosest macros whose walks still
    mix in ``cfg.min_rung_mixing`` actions (deeprubik.ladder.ladder.Ladder._support_cap)."""
    if cfg.min_rung_mixing is None:
        return specs
    out = [replace(s, min_mixing=cfg.min_rung_mixing)
           if (s.mode == "learned" and s.action_words is None and s.classes is None and s.min_mixing is None
               and s.max_support is None) else s for s in specs]
    log(f"ladder: rule 7, a learned rung's macros are the cheapest whose walks mix in at least {cfg.min_rung_mixing} actions")
    return out


def _source(cfg: AutoConfig) -> str:
    """Who designs the ladder, as ``ladder.json`` records it."""
    return cfg.ladder if cfg.ladder in ("auto", "subgroup", "shared") else f"registered:{cfg.ladder}"


def sticker_normals(entry, model) -> np.ndarray | None:
    """Which way every point's place faces, if the puzzle has a model in space."""
    frames = entry.placement().frames
    return None if frames is None or len(frames) != model.puzzle.dim else np.asarray(frames)[model.coord][:, 3:]


def shared_config(cfg: AutoConfig) -> SharedConfig:
    """Rule 5's caps for a shared ladder: its own unless they are given."""
    own = SharedConfig()
    return replace(own, first_bits=own.first_bits if cfg.max_single_move_bits is None else float(cfg.max_single_move_bits),
                   macro_bits=own.macro_bits if cfg.max_macro_rung_bits is None else float(cfg.max_macro_rung_bits))


def design_ladder(entry, model, structure, out: Path, cfg: AutoConfig, log) -> list[RungSpec]:
    """The rung specification, from ladder.json if a previous run wrote one for this puzzle and source."""
    path = out / DESIGN_FILE
    source = _source(cfg)
    fp = puzzle_fingerprint(model.puzzle)
    if path.exists():
        saved = LadderDesign.read(path)
        if (saved.puzzle_fingerprint, saved.source, saved.radius) == (fp, source, cfg.radius):
            log(f"ladder: {len(saved.specs)} rungs from {path}")
            return _locality(saved.specs, cfg, log)
        log(f"ladder: {path} is for another puzzle or design: set aside as {retire(path, None).name}")
    if cfg.ladder == "auto":
        log(f"ladder: designing it from the move tables (meet in the middle to radius {cfg.propose_radius})")
        cap = math.inf if cfg.max_single_move_bits is None else float(cfg.max_single_move_bits)
        mcap = math.inf if cfg.max_macro_rung_bits is None else float(cfg.max_macro_rung_bits)
        if not math.isinf(cap):
            log(f"ladder: rule 5, a learned rung on single moves has at most 2^{cap:g} cosets")
        if not math.isinf(mcap):
            log(f"ladder: rule 5, a learned rung on macros has at most 2^{mcap:g} cosets")
        if cfg.max_rung_mixing is not None:
            log(f"ladder: rule 5, a learned rung's walks mix in at most {cfg.max_rung_mixing} actions")
        specs, _ = propose_ladder(model, structure, radius=cfg.propose_radius, table_budget=cfg.table_budget, log=log,
                                  max_single_move_bits=cap, max_macro_bits=mcap, max_mixing=cfg.max_rung_mixing)
    elif cfg.ladder == "subgroup":
        log("ladder: rule 6, a chain of move-restricted subgroups with exact coset goals (deeprubik/ladder/subgroup_chain.py)")
        cap = 64.0 if cfg.max_single_move_bits is None else float(cfg.max_single_move_bits)
        specs, _, _ = design_exact_chain(model, structure, out, basis=cfg.subgroup_basis,
                                         objective=cfg.subgroup_objective, max_learned_bits=cap,
                                         table_budget=cfg.table_budget, log=log, known_steps_only=cfg.subgroup_known)
    elif cfg.ladder == "shared":
        log("ladder: the rungs every puzzle shares, by families of pieces (deeprubik/ladder/shared.py)")
        specs = best_shared(model, structure, sticker_normals(entry, model), shared_config(cfg), log).specs
    else:
        ladders = entry.ladders()
        if cfg.ladder not in ladders:
            raise KeyError(f"{entry.title} has no ladder {cfg.ladder!r}; it has {sorted(ladders)} (or use 'auto')")
        specs = list(ladders[cfg.ladder])
    specs = _locality(specs, cfg, log)
    LadderDesign(specs, cfg.radius, source, entry.name, fp).write(path)
    for i, s in enumerate(specs):
        log(f"  rung {i}: {s.name:20s} {s.mode:8s} features {s.features}")
    return specs


def failing_states(ladder: Ladder, puzzle, accept_cfg: AcceptanceConfig, report: dict, index: int,
                   front=None) -> np.ndarray:
    """Rung ``index``'s feature vectors of the acceptance states that failed in that rung. ``puzzle`` is the
    puzzle the acceptance test ran on; for a bandaged one, ``front`` takes each state to the home shape
    first, as the solver does."""
    name = ladder.rungs[index].spec.name
    scrambles = deep_scrambles(accept_cfg, puzzle)
    out = []
    for f in report["summary"]["failures"]:
        if f["rung"] != name:
            continue
        state = puzzle.apply_word(puzzle.goal, scrambles[f["index"]][1])
        if front is not None:
            try:
                _, state = front.to_home(state)
            except RungFailure:
                continue
        try:
            lab, _, _ = ladder.descend(ladder.structure.decode(state), upto=index)
        except RungFailure:
            continue
        out.append(ladder.rungs[index].quotient.project(lab))
    q = ladder.rungs[index].quotient
    return np.stack(out) if out else np.empty((0, q.n_slots), dtype=np.uint8)


def run_auto(entry, out_dir: str | Path | None = None, cfg: AutoConfig | None = None,
             log: Callable[[str], None] | None = None) -> dict:
    """Run every stage for the puzzle of ``entry`` (a ``puzzles.registry.PuzzleEntry``). Returns the summary
    also written to run.json; its ``verdict`` is the acceptance verdict, or FAIL if a stage could not finish."""
    cfg = cfg or AutoConfig()
    out = Path(out_dir) if out_dir is not None else default_out_dir(entry, cfg)
    out.mkdir(parents=True, exist_ok=True)
    log = tee(out / "auto.log", log)
    t_start = time.time()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    # a resumed run keeps its first start and adds its earlier minutes (as of their last saved stage)
    try:
        earlier = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    except json.JSONDecodeError:                    # cut short while being written
        earlier = {}
    if (earlier.get("puzzle"), earlier.get("ladder_source")) != (entry.name, cfg.ladder):
        earlier = {}
    minutes_before = float(earlier.get("minutes", 0.0))
    invocations = earlier.get("invocations", 1) + 1 if earlier else 1
    summary: dict = {"puzzle": entry.name, "title": entry.title, "ladder_source": cfg.ladder, "config": asdict(cfg),
                     "started": earlier.get("started", now), "invocations": invocations,
                     "this_invocation_started": now, "stages": {}}

    def save_summary() -> None:
        summary["minutes_this_invocation"] = round((time.time() - t_start) / 60, 1)
        summary["minutes"] = round(minutes_before + (time.time() - t_start) / 60, 1)
        (out / "run.json").write_text(json.dumps(summary, indent=1, default=str))

    log(f"=== {entry.title}: automatic run in {out}")
    entry.write_source(out)
    # a bandaged puzzle is reduced to its home-shape puzzle first; ``puzzle`` is what the ladder works on.
    # The front end does not depend on the ladder or radius, so every run of the puzzle shares one cache.
    full, puzzle, front = prepare(entry, cache_dir=out.parent / "front", log=log)
    if front is not None:
        summary["stages"]["front"] = front.report
    model = build_point_model(puzzle)
    structure = analyse(model)
    log(f"analyse: {puzzle.num_moves} moves ({' '.join(puzzle.move_names)}), state length {puzzle.dim}")
    log(structure.describe())
    summary["stages"]["analyse"] = {"points": model.n, "orbits": len(structure.orbits)}

    specs = design_ladder(entry, model, structure, out, cfg, log)
    summary["stages"]["ladder"] = {"rungs": [s.name for s in specs], "modes": [s.mode for s in specs]}
    save_summary()

    rungs_dir = out / RUNGS_FOLDER

    def make() -> Ladder:
        return Ladder(model, structure, specs, mitm_radius=cfg.radius, log=log).build(cache_dir=rungs_dir)

    def set_spec(i: int, spec: RungSpec) -> Ladder:
        specs[i] = spec
        LadderDesign(specs, cfg.radius, _source(cfg), entry.name, puzzle_fingerprint(puzzle)).write(out / DESIGN_FILE)
        return make()

    t0 = time.time()
    try:
        ladder = make()
    except (RuntimeError, AssertionError) as err:
        log(f"build failed: {err}")
        summary["stages"]["build"] = {"error": str(err)}
        summary["verdict"] = "FAIL"
        save_summary()
        return summary
    summary["stages"]["build"] = {"seconds": round(time.time() - t0, 1),
                                  "rungs": [{"name": r.spec.name, "mode": r.spec.mode, "actions": len(r.actions),
                                             "cost_min": int(r.actions.costs.min()), "cost_max": int(r.actions.costs.max()),
                                             "cosets": r.info.get("cosets")} for r in ladder.rungs]}
    save_summary()
    if cfg.stop_after == "build":
        summary["verdict"] = "BUILT"
        log("stopping after the build (stop_after='build'): the macros, phases and exact tables are in place")
        save_summary()
        return summary

    training: dict = {}
    i = 0
    while i < len(ladder.rungs):
        if ladder.rungs[i].spec.mode == "learned":
            ladder, record = autotrain_rung(ladder, i, rungs_dir, cfg.train, set_spec=set_spec, log=log)
            if record.get("status") == "needs_counter":
                # rung i's bridge is a coset label that an earlier rung can keep in step (deeprubik/ladder/label.py): that
                # rung gets a counter slot, trains again, and the run goes on from it (the rungs between it and i keep
                # their networks)
                j = record["counter"]["rung"]
                log(f"=== rung {j} [{ladder.rungs[j].spec.name}] gets a counter slot ({record['counter']['label']['name']}, "
                    f"{record['counter']['label']['n']} classes); the run goes back to it")
                ladder = set_spec(j, replace(ladder.specs[j], counter=record["counter"]["label"]))
                training.pop(ladder.rungs[j].spec.name, None)
                i = j
                continue
            training[ladder.rungs[i].spec.name] = record
            summary["stages"]["train"] = {k: _train_brief(v) for k, v in training.items()}
            save_summary()
        i += 1
    if not ladder.ready():
        summary["verdict"] = "FAIL"
        log("the ladder is not complete after training")
        save_summary()
        return summary

    notation = entry.notation(ladder.alg) if front is None else PartialNotation(full)
    solver = ladder if front is None else front.solver(ladder)
    report = run_acceptance(solver, full, cfg.accept, report_path=out / "acceptance.json", notation=notation, log=log)
    rounds = []
    for round_ in range(cfg.repair_rounds):
        if report["verdict"] in ("PASS", "PASS_SLOW"):
            break
        names = [r.spec.name for r in ladder.rungs]
        failing = {}
        for f in report["summary"]["failures"]:
            if f["rung"] in names and ladder.rungs[names.index(f["rung"])].spec.mode == "learned":
                failing[f["rung"]] = failing.get(f["rung"], 0) + 1
        if not failing:
            log("acceptance failed outside the learned rungs (a state outside an exact table, or a solution that "
                "does not replay): that is a gap in the ladder, not something more training can fix")
            break
        log(f"repair round {round_ + 1}: retraining {failing} with the states they failed on")
        for name in sorted(failing, key=lambda n: -failing[n]):
            i = names.index(name)
            extra = failing_states(ladder, full, cfg.accept, report, i, front=front)
            ladder, record = autotrain_rung(ladder, i, rungs_dir, cfg.train, set_spec=set_spec, extra_states=extra,
                                            budget_minutes=cfg.repair_minutes, log=log)
            training[name] = record
        ladder = make()
        solver = ladder if front is None else front.solver(ladder)
        report = run_acceptance(solver, full, cfg.accept, report_path=out / "acceptance.json", notation=notation, log=log)
        rounds.append({"retrained": failing, "verdict": report["verdict"]})

    summary["stages"]["train"] = {k: _train_brief(v) for k, v in training.items()}
    summary["stages"]["accept"] = report["summary"]
    summary["stages"]["repair"] = rounds
    summary["verdict"] = report["verdict"]
    save_summary()
    (out / "report.md").write_text(_report_md(entry, structure, ladder, training, report, summary, front),
                                   encoding="utf-8")
    log(f"=== verdict {summary['verdict']} after {summary['minutes']} min; report in {out / 'report.md'}")
    return summary


def _train_brief(record: dict) -> dict:
    fin = record.get("final") or {}
    return {"status": record.get("status"), "minutes": round(record.get("minutes", 0), 1), "updates": record.get("updates"),
            "walk_max": record.get("walk_max"), "actions": record.get("actions"),
            "repairs": [r["kind"] for r in record.get("repairs", [])],
            "final_solved": fin.get("solved"), "final_mean_cost": fin.get("mean_cost")}


def _report_md(entry, structure, ladder: Ladder, training: dict, report: dict, summary: dict, front=None) -> str:
    runs = summary.get("invocations", 1)
    lines = [f"# Automatic run: {entry.title}", "",
             f"Verdict **{summary['verdict']}** after {summary['minutes']} minutes"
             f"{f' over {runs} runs of the command' if runs > 1 else ''} (ladder: {summary['ladder_source']}).", ""]
    if front is not None:
        r = front.report
        lines += ["## Shape graph and loops", "",
                  f"Moves can be blocked, so the puzzle was reduced first (deeprubik/algebra/groupoid.py): {r['shapes']:,} "
                  f"shapes reachable, {r['edges']:,} legal moves among them ({r['legal_moves_min']}..{r['legal_moves_max']} per "
                  f"shape), and every move's inverse legal after it. The ladder below solves the home-shape puzzle: "
                  f"{r['home_moves']} moves, {r['plain_moves']} single moves and {r['loop_moves']} loops of "
                  f"{r['loop_cost_min']}..{r['loop_cost_max']} moves. All {r['loops_sifted']:,} loops were sifted: they "
                  f"generate a group of order {r['group_order']:,} ({r['generators']} of them suffice; the single moves "
                  f"alone generate {r['plain_group_order']:,}).", "",
                  "Shortest loops:", ""]
        notation = PartialNotation(front.partial)
        for name, word, cost in sorted(zip(front.home.move_names, front.words, front.home.cost), key=lambda t: t[2]):
            if len(word) > 1:
                lines.append(f"- {name} ({cost} moves): {notation.format(word)}")
                if sum(1 for line in lines if line.startswith("- ")) >= 8:
                    break
        lines.append("")
    lines += ["## Structure", "", "```", structure.describe(), "```", "",
             "## Ladder", "", "| # | Rung | Features | Heuristic | Actions | Costs |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(ladder.rungs):
        heur = f"table, {len(r.table):,} cosets" if r.table is not None else "value network"
        lines.append(f"| {i} | {r.spec.name} | {', '.join(f.name for f in r.features)} | {heur} | {len(r.actions)} | "
                     f"{int(r.actions.costs.min())}..{int(r.actions.costs.max())} |")
    if training:
        lines += ["", "## Training", "",
                  "| Rung | Status | Minutes | Updates | Walks | Repairs | Final test solved | Mean cost |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, rec in training.items():
            b = _train_brief(rec)
            cost = "-" if b["final_mean_cost"] is None else f"{b['final_mean_cost']:.1f}"
            solved = "-" if b["final_solved"] is None else f"{100 * b['final_solved']:.0f}%"
            lines.append(f"| {name} | {b['status']} | {b['minutes']} | {b['updates']} | {b['walk_max']} | "
                         f"{', '.join(b['repairs']) or 'none'} | {solved} | {cost} |")
    lines += ["", "## Acceptance test", "", "```", format_summary(report), "```", ""]
    return "\n".join(lines)
