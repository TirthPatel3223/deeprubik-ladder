# DeepRubik Ladder

A solver for twisty and permutation puzzles that works from the move tables alone. It
splits the puzzle into a ladder of subgroups and solves one rung at a time: small rungs
with exact cost tables, large rungs with a value network trained by deep approximate value
iteration (the DeepCubeA / DeepXube method) on that rung's coset graph.

The first puzzle is Meffert's Maltese Gear Cube (about 4.5×10^58 visible states). The
approach is the one outlined in `docs/cayley_graphs_twisty_puzzles_and_hierarchical_rl_solvers.md`.
What was built, what was measured, and where the build departs from that outline are in
`docs/hierarchical_solver.md`.

The second is the DaYan Tangram Cube Extreme (4.75×10^28 states), whose move tables are not written
by hand: they are compiled from the puzzle's 3D model (`core/geometry.py`, `docs/tangram.md`). The
same route works for any puzzle whose moves are always legal.

Bandaged and jumbling puzzles, where a move is legal only in some states but can always be undone, are
reduced first to a shape graph and an ordinary puzzle whose moves are loops. The pipeline finds the loops
itself and proves that they generate everything (`core/partial.py`, `core/groupoid.py`, `docs/bandaged.md`).
The first real one is Meffert's Curvy Copter, compiled from its 3D model. The pipeline's count of its
cube-shape positions matches the published figure exactly, though it is never given that figure. Its
sibling, the Curvy Copter Plus, has too many shapes for an exact table (`docs/bandaged.md`, section 5). The
8-puzzle and a bandaged 2x2x2 check the method by brute force.

Every solution is replayed on the reference simulator (the verified move tables) before it
is reported.

## Setup

```bash
pip install -e ".[test]"        # numpy, sympy, pytest
pip install torch               # the CUDA build for your driver; Colab has it already
pytest                          # about a minute; uses the GPU if there is one
```

## One command

Give the puzzle as data; every other decision is made by measurement:

```bash
python scripts/auto.py --tables my_puzzle.npz          # gather tables, see core/puzzle_io.py
python scripts/auto.py --geometry my_puzzle.json       # or a 3D model, see core/geometry.py
python scripts/auto.py --puzzle tangram_extreme        # or a registered puzzle
python scripts/auto.py --puzzle maltese --ladder learned   # a registered hand-written ladder instead of a designed one
```

It analyses the move tables, designs the ladder, builds the macros and exact tables, trains each value
network until it solves the states the solver hands it, and runs the acceptance test: 100 states scrambled
with 2000 to 5000 random moves, 60 s each, and 300 s with a stronger search for at most 10 of them (both
scaled up for puzzles larger than the Tangram Cube Extreme: `core.acceptance.time_scale`). Every
stage resumes, and everything is written under `data/auto/`. How each decision is made, and what the runs
measured, is in `docs/autonomy.md`. `python scripts/accept.py --puzzle maltese` runs the acceptance test alone.

From the move tables alone it passes on all three puzzles here: the Tangram Cube Extreme at 97.5 steps per
solve (68 minutes from start to verdict), the Maltese Gear Cube at 431.7 quarter turns (about 5 hours), and
the original Tangram Cube, given as an `.npz` file, at 19.7 moves (12 seconds). The hand-made ladders are
shorter, at 90.0, 406.1 and 18.0; `docs/autonomy.md` shows where the difference comes from. Given a
hand-made ladder (`--ladder learned`), the networks it trains match the hand-trained ones: 405.6 quarter
turns against 406.1 on the Maltese cube.

## Solving the Maltese Gear Cube

```bash
# 1. Build the table rungs (corners, gear parity, gear rotation). About 3 minutes on a GPU.
python scripts/build_ladder.py --ladder learned --radius 7

# 2. Train the two value networks. Each run resumes from its checkpoint.
python scripts/train_rung.py --rung gear_col --minutes 45 --states 200000
python scripts/train_rung.py --rung ring --minutes 30

# 3. Solve.
python scripts/solve.py --scramble "U L F' U2 L'3 F"
python scripts/solve.py --random 50 --beam 4096
```

Everything a build produces is cached under `data/ladders/` (not versioned), so each step
resumes where it stopped. Moves are `U L F` and their inverses `U' L' F'`; the corner
opposite those three faces is held fixed, so the other three faces are not needed.

## Solving the Tangram Cube Extreme

```bash
# 1. The exact rung (turning corners and middle layer), and the macros of the two learned rungs.
python scripts/build_ladder.py --puzzle tangram_extreme --ladder learned --radius 7 --test 0

# 2. Train the two value networks.
python scripts/train_rung.py --puzzle tangram_extreme --rung large --minutes 45 --states 200000 --walk 40
python scripts/train_rung.py --puzzle tangram_extreme --rung small --minutes 15 --states 200000 --walk 20

# 3. Solve, in the simulator's notation (U, U2, U3, U2', U' are 60°-step turns of the top corner layer).
python scripts/solve.py --puzzle tangram_extreme --scramble "U2' F R U3 D' L"
python scripts/solve.py --puzzle tangram_extreme --random 50 --replay-json runs/tangram_solutions.json
```

The learned ladder solves random scrambles in about 91 steps (85 turns), 4.5 s each on an RTX 5070 Ti;
a worked solution is in `solutions/tangram_extreme_solution.md`. `--ladder table` instead builds an
all-table ladder that needs no training (about 4 minutes; about 138 steps). Every `--puzzle` defaults to `maltese`, so the commands above it are unchanged.

## One network for many puzzles (in progress)

The aim is one network, trained on many puzzles, that solves them all and adapts quickly to new ones. The
research, the design and the measured gates are in `docs/universal_network.md`.
- A puzzle becomes tokens, one per position, colour or counter, with labels removed (`core/tokens.py`).
- Moves and macros become their effect.
- One transformer values every action of a phase in one pass (`core/token_net.py`).

```bash
python scripts/probe_qhead.py --puzzle toy --ladder table --teacher exact --minutes 3      # distil exact values (Gate 0)
python scripts/train_tokens.py --puzzle tangram_extreme --minutes 180                      # Q-learning on one puzzle
cd tools/pg_export && npm install && node export.mjs --named --grid --out ../../data/corpus/pg && cd ../..
python scripts/build_corpus.py && python scripts/prepare_corpus.py                         # corpus and its ladders
python scripts/train_multi.py --registered toy:table --corpus pg_2x2x2,pg_skewb --minutes 60   # many puzzles
```

The corpus comes from cubing.js PuzzleGeometry: the 72 named puzzles plus generated "solid + cuts" ones. Each is
compiled and checked by `core/geometry.py`, with one reference piece held fixed so the goal is unique.

## How it works

1. **Labelled model** (`core/perm_model.py`). The move tables become permutations of 216
   labelled points, so identical-looking pieces can be told apart internally.
2. **Structure discovery** (`core/structure.py`). Orbits, pieces, orientation sub-blocks and
   the candidate rung features are computed from the permutations. For the Maltese cube it
   finds 7 corners × 3, 18 ring pieces × 4, and 24 gears with a colour and a rotation.
3. **Rung order** (`core/discover.py`). The note's ordering rules, measured: generator
   periods, the shortest macros each choice leaves behind, and bits resolved per macro length.
4. **Macro harvesting** (`core/harvest.py`). The moves of a rung must keep earlier rungs
   solved. They are found exhaustively by meet in the middle and as Schreier generators of
   the previous rung's table, then checked to generate the whole stabiliser.
5. **Rungs** (`core/quotient.py`, `core/coset_table.py`, `core/davi.py`). Each rung is a
   small puzzle on its own feature vector. It gets an exact Dijkstra table if its coset
   space fits in memory, otherwise a residual value network trained by value iteration.
6. **Search and solve** (`core/search.py`, `core/ladder.py`). Table rungs are a table walk;
   learned rungs use batched beam search on the GPU. The rung solutions are concatenated,
   adjacent turns are merged, and the result is replayed on the simulator.

## Layout

| Path | Contents |
|---|---|
| `core/gather_engine.py`, `core/torch_engine.py` | Reference simulator: a move is `next[i] = (state[idx[m,i]] + add[m,i]) mod modulus[i]` |
| `core/perm_model.py`, `core/structure.py`, `core/discover.py` | Labelled model, structure discovery, rung ordering |
| `core/harvest.py`, `core/quotient.py`, `core/coset_table.py`, `core/ladder.py` | Macros, quotient puzzles, exact tables, the ladder |
| `core/nnet.py`, `core/davi.py`, `core/search.py` | Value network, coset value iteration, beam search |
| `core/geometry.py` | Compiles a 3D model (stickers as frames in space, moves as rotations of regions) into a `GatherPuzzle`, or into a `PartialPuzzle` when the model's moves can be blocked |
| `core/partial.py`, `core/groupoid.py` | Puzzles whose moves can be blocked: legality, the shape graph, the loops at home and the proof that they generate the vertex group, the home-shape puzzle, and the solver for the full puzzle |
| `core/puzzle_io.py` | Puzzles read from files (gather tables), inverses computed and checked |
| `core/partial_io.py` | Reads and verifies a simulator's own shape-graph export (`puzzle-partial/1`) |
| `core/auto.py`, `core/autotrain.py`, `core/acceptance.py` | The one-command driver, the training autopilot, the acceptance test |
| `core/fingerprint.py` | Fingerprints that keep cache files from being reused for other inputs |
| `core/notation.py` | Per-puzzle notation and length metrics |
| `puzzles/registry.py` | Every puzzle the scripts know (`--puzzle`): tables, ladders, notation, cache paths |
| `puzzles/maltese_gear/` | Verified move tables and the ladders for the Maltese Gear Cube |
| `puzzles/tangram/` | The Tangram Cube Extreme and original: exported 3D geometry, and their ladders |
| `puzzles/curvy/` | The Curvy Copter and Curvy Copter Plus, jumbling puzzles compiled from their simulator's shape-graph export |
| `puzzles/toy/` | A 29,160-state puzzle used to check everything against brute force, the 8-puzzle and a bandaged 2x2x2 (puzzles whose moves can be blocked) |
| `scripts/` | `auto.py` (everything), `accept.py`, `build_ladder.py`, `train_rung.py`, `solve.py`, `analyse_puzzle.py`, `group_order.py`, `benchmark_deep_scrambles.py` |
| `tests/` | Unit and end-to-end tests |
| `docs/` | The design note and the implementation notes |
| `archive/` | The earlier attempts (single-network beam search), kept for reference |

## Adding a puzzle

The quickest way needs no code: write the move tables to a file and run `scripts/auto.py --tables FILE`
(or `--geometry FILE` for a 3D model). The format is in `core/puzzle_io.py`: `idx` (one gather table per
move) and `goal` are required; `add`, `modulus`, `move_names` and `inverse` are optional, and inverse moves
that are missing are added. A puzzle whose moves can be blocked adds `empty` and `blockers` (and must give
`inverse`), or comes as a 3D model that says `"blocking": "allowed"`; see `docs/bandaged.md`. To register a
puzzle permanently, with its own notation or hand-written ladders:

1. **The move tables**, one of two ways:
   - *From a 3D model* (preferred). Export the model's stickers (centre, normal, colour), pieces
     (vertices) and moves (rotation matrix, the region `n·x > d` it turns) as `puzzle-geometry/1`
     JSON, with a few walks played on the model's own engine. `core/geometry.py` compiles it: it closes
     the sticker frames under the moves, turns each move into a permutation, proves that no move ever
     cuts a piece, and replays the walks. The Tangram exporter (`tools/export/geometry.gen.ts` in the
     Cube_Modeling project) is the example.
   - *By hand*, as a `GatherPuzzle` (index and addend tables plus the solved state), like the Maltese
     Gear Cube.
2. Add an entry to `puzzles/registry.py`: the builder, the ladders, and the notation and metrics.
3. Measure the structure and a proposed rung order:

   ```bash
   python scripts/analyse_puzzle.py --puzzle <name>
   ```

4. Turn the proposal into a list of `RungSpec` (see `puzzles/tangram/ladder.py`) and run the three
   steps above with `--puzzle <name>`. Rungs whose coset space fits in memory get exact tables; the
   large ones get value networks.

## Conventions

- Runs on Windows and Linux (Colab). No hardcoded paths.
- Long jobs cache and resume.
- DeepXube (MIT) is credited where its design is followed: `core/nnet.py`, `core/davi.py`.
