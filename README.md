# DeepRubik Ladder

A solver for twisty and permutation puzzles that works from the move tables alone. It splits the puzzle into a ladder of
subgroups and solves one rung at a time: small rungs with exact cost tables, large rungs with a network trained by deep
approximate value iteration (the DeepCubeA / DeepXube method) on that rung's coset graph. Every solution is replayed on the
reference simulator, the verified move tables, before it is reported.

It has solved Meffert's Maltese Gear Cube (about 4.5×10^58 visible states), the DaYan Tangram Cube Extreme (4.75×10^28), David's
Gear Cube, the Megaminx, the jumbling Curvy Copter Plus and others. How it works and what was measured is in `docs/`.

## Setup

```bash
pip install -e ".[test]"        # numpy, sympy, psutil, pytest
pip install torch               # the CUDA build for your driver; Colab has it already
pip install -e ".[browser]"     # only to export networks for the browser solver: onnx, onnxruntime
pytest                          # uses the GPU if there is one
```

## Using it

Everything is one program. Alone it lists its commands, and `-h` after a command explains it with examples.

```bash
python -m deeprubik                                     # the commands
python -m deeprubik info puzzles                        # the puzzles it knows
python -m deeprubik solve maltese --scramble "U L F' U2 L'3 F"
```

**A new puzzle needs no code.** Give its move tables or its 3D model as a file; every other decision is made by measurement:

```bash
python -m deeprubik auto my_puzzle.npz                  # gather tables, see deeprubik/io/tables.py
python -m deeprubik auto my_puzzle.json                 # or a 3D model, see deeprubik/io/geometry.py
python -m deeprubik auto tangram_extreme                # or a puzzle it knows
```

`auto` analyses the moves, designs the ladder, builds the macros and exact tables, trains each network until it solves the states
the solver hands it, and runs the acceptance test: 100 states scrambled with 2,000 to 5,000 random moves. Every stage resumes, and
everything is kept in a run folder under `data/auto/`. How each decision is made is in `docs/autonomy.md`.

| To | Command |
|---|---|
| see a puzzle's structure and the ladder that would be designed | `analyse` |
| go from a puzzle to a tested solver | `auto` |
| build a hand-written ladder; prove that a ladder covers every state | `build`, `certify` |
| solve; measure many solves; compare two measurements | `solve`, `evaluate`, `compare` |
| run the acceptance test | `accept` |
| train one rung with other settings, then use the result | `train rung`, `install rung`, `compare networks` |
| train the shape stage of a bandaged puzzle | `train shape`, `install shape` |
| train one network for a whole puzzle, or for many puzzles | `train whole`, `train tokens`, `train distil` |
| check exports, move rules, teachers | `check ...` |
| bring in many puzzles at once | `import`, `corpus ...` |
| export networks for the browser solver | `export ...` |

A puzzle's ladder is named `maltese` (its usual one), `maltese:table` (another), or by its run folder.

## Levers

Every setting is a lever with a short name. Levers are written as one string, and what is not mentioned keeps its default:

```bash
python -m deeprubik train rung maltese ring --net 512H_2B --up lhbl_40se --rounds 60min_32n
#                                           network: 512 wide, 2 blocks
#                                           targets: from limited-horizon searches of 40 states
#                                           rounds:  60 minutes, 32 test states
python -m deeprubik info levers                         # the groups of levers
python -m deeprubik info levers updater.davi            # one group: what each lever changes, and its default
```

`docs/levers.md` lists all of them. The ones that decide most:

| Lever | Where | What it changes |
|---|---|---|
| `one`, `lhbl`, `search1` | `--up` of `train rung`, `train shape`, `auto` | where V's targets come from: one action, a limited-horizon search (LHBL), or one action on the states a search visits |
| `ps`, `pw`, `pshare` | same | labels from solved searches' own paths |
| `teacher`, `self`, `sn`, `ss` | `--up` with `--kind qv` | Q-learning: who labels the states, and how many come from Q's own searches |
| `--goal landing` | `train rung` | landing-aware targets: a rung's value also counts what the next rung then costs |
| `unshaped`, `gated`, `smooth` | `--up` of `train whole`, `--task` of `train tokens` | the potential a whole-puzzle network is added to (reward shaping) |
| `double`, `twin`, `teacher` | `--up` of `train whole` | against underestimated values; or learning from the ladder's own answers |
| `frontier`, `studentToo` | `--states` of `train distil` | which search states a student learns from |
| `B`, `W`, `R` | `--search` | beam width, weight on the cost so far, Q's shortlist: solution length against time |

Runs that train go in rounds: train, test, keep the best network. Stop one at any time (Ctrl+C, or a file `<run>.pause`), and the
same command goes on where it was. A network trained by hand never replaces a ladder's own by itself; `install` does that, if the
new one is better on other states.

## The code

```
deeprubik/
  base/         what everything stands on: Env, levers and factories, the trainer, checkpoints
  factories/    the registries: networks, updaters, searches, goals
  sim/          simulators: moves as gather tables, blocked moves
  algebra/      the group behind the moves: pieces, orbits, notation, bandaged puzzles made ordinary
  io/           puzzles from files: tables, 3D models, engine exports
  nnets/ updaters/ pathfinding/ heuristics/    networks, training targets, searches, and the three together
  ladder/       designing, building, training, testing and certifying a ladder
  whole/        one network for a whole puzzle
  tokens/       one network for many puzzles
  puzzles/      the puzzles themselves
  solvers/      complete solvers, their evaluation, and imports of many puzzles
  export/       ONNX files for the browser
  cli/          the commands
tests/          unit, brute-force and end-to-end tests
tools/          exporters of puzzle models, the browser solver, Colab
docs/           design, measurements, and the list of levers
archive/        earlier attempts and one-off experiments; nothing here uses them
```

A module may import only from layers above it in this list's order of construction; `tests/test_layers.py` checks that.
`docs/architecture.md` explains how the parts fit together, how to add a network, a training rule, a search or a puzzle, and which
new command replaces which old script.

## Documents

| Document | About |
|---|---|
| `docs/levers.md` | every setting (written by the program itself) |
| `docs/architecture.md` | how the code is organised, and how to extend it |
| `docs/hierarchical_solver.md` | the ladder method on the Maltese Gear Cube, with measurements |
| `docs/tangram.md` | the Tangram Cube Extreme, compiled from its 3D model |
| `docs/autonomy.md`, `docs/certificate.md` | the one-command pipeline; the proof that a ladder covers every state |
| `docs/bandaged.md`, `docs/cuboids.md`, `docs/domains.md` | puzzles whose moves can be blocked |
| `docs/series.md` | one ladder for the cubes of every order, and one for the megaminx family |
| `docs/shared_ladders.md`, `docs/shared_ladders_catalogue.md` | the same rungs on every puzzle, and which rungs puzzles share |
| `docs/lhbl.md` | targets from limited-horizon searches |
| `docs/one_network.md`, `docs/universal_network.md`, `docs/search_distribution.md` | one network for a puzzle, and for many |
| `docs/cayley_graphs_twisty_puzzles_and_hierarchical_rl_solvers.md` | the design note the project started from |

Their measurements name the scripts they were made with; those are in `archive/before_refactor/scripts/`.

## Credits

The training method follows DeepCubeA and [DeepXube](https://github.com/forestagostinelli/deepxube) (MIT), and so does the way this
package is organised: components in registries, chosen and configured by short argument strings.
