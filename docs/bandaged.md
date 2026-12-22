# Bandaged and jumbling puzzles

> Scripts named here (`scripts/...`) are the ones the measurements were made with. They are in `archive/before_refactor/`;
> `docs/architecture.md` lists the command that replaces each.

Puzzles where a move is legal only in some states: bandaged cubes, sliding puzzles, and jumbling
puzzles such as Meffert's Curvy Copter Plus. The pipeline handles the class where the move just made can
always be undone. It needs no information beyond the puzzle itself: the loops, macros, ladder and networks
are all found by the pipeline.

**Legend.** `[measured]` marks a number computed in this project; the test that reproduces it is named.

---

## 1. Why the ladder cannot take such a puzzle as it is

The subgroup ladder rests on one rule: a move is a fixed permutation that can be applied to any state.
- Structure discovery, the rung features, macro harvesting (meet in the middle, Schreier generators), the
  coset tables, DAVI and beam search all use it.
- A rung runs on its feature vector alone.
- Macros are checked once, from the goal, and then applied anywhere as one table.

When a move can be blocked, none of that holds. Two states with the same rung features can allow different
moves, so a rung's coset graph is not even defined.

So the puzzle is reduced to an ordinary one first, and the ladder solves that.

## 2. The reduction

**Shapes.**
- A *shape* is which positions are occupied, colours ignored.
- Each position belongs to one placement of one kind of piece, so the shape says where every piece is.
- Whether a move is legal therefore depends only on the shape, and a move changes the shape the same way
  whatever the colours.
- The states form a groupoid over a *shape graph*: shapes as vertices, legal moves as edges.
- The user's property (the inverse of a move just made is legal) makes this graph undirected. Every compile
  checks it on every edge.

**Loops form a group.**
- A word that starts and ends at the home shape is legal from *every* state of that shape, since each step's
  legality depends only on the shape at that step.
- So these *loops* are total permutations of the home-shape states, and they form a permutation group, the
  vertex group.
- The home-shape states reachable from the goal are its orbit of the goal.

**Generators, with a proof.**
- Take the breadth-first spanning tree of the shape graph. Every edge u -m-> v outside the tree gives the loop
  `path(u) · m · path(v)⁻¹`.
- These loops generate the vertex group: Schreier's lemma for groupoids. The pipeline already uses the same
  lemma on coset graphs (`deeprubik/ladder/harvest.py`, Schreier generators).
- `deeprubik/algebra/groupoid.py` computes every such loop, cheapest first, and sifts each one through a stabiliser chain
  (a sympy base and strong generating set, as numpy arrays) of the loops kept so far. A loop that is not yet
  an element is kept and the chain rebuilt.
- Once all are sifted, the kept loops provably generate the whole group, and its order is exact.

**The home-shape puzzle.**
- An ordinary `GatherPuzzle` on the home positions.
- Its moves are:
  - the plain moves (single moves that keep the home shape);
  - the loops that generate the group;
  - the cheapest further loops, up to 48 moves in all;
  - every move's inverse.
- Each move costs its physical word, in moves. Without costs, a 14-move loop would count as much as one move,
  and the ladder would trade 3 moves for 14.
- The existing pipeline then runs on it unchanged: design, macros, tables, networks, search.
- Group rewrites (`WordAlgebra`) are safe inside it, because every one of its moves is total on home-shape
  states.

**Solving** (`BandagedSolver`):
1. The shape walk: the tree path from the state's shape back home, read off the shape graph.
2. The ladder on the home puzzle.
3. Expansion of its moves into physical words.
4. Only *physically safe* shortening:
   - a move followed by its inverse is cancelled;
   - a run of turns of one part is dropped if it returns to where it started, or replaced by one legal turn
     of that part that ends in the same state.
5. The final word is replayed with every move's legality checked.

Commuting two moves is never done on physical words: on a bandaged puzzle the moved one can be blocked there.

**Acceptance.**
- The deep scrambles of a bandaged puzzle are walks that, at each step, propose one of all M moves at random
  and stay put when it is blocked (DeepXube's sliding-puzzle convention).
- Since every inverse is legal, that walk is symmetric, so deep scrambles approach the uniform distribution
  over reachable states, as the acceptance test assumes.
- A walk over the legal moves only would weight each state by how many moves it allows. `[measured:
  tests/test_partial.py::test_legal_walk_is_uniform_over_shapes]` on the 8-puzzle, the gap ends in every cell
  with frequency about 1/9 under the first walk, and in the 2:3:4 corner:edge:centre ratio under the second.
- A walk makes `depth` × M / L proposals, with L the mean number of legal moves per shape
  (`groupoid.proposals_per_move`). Once mixed, it then makes about `depth` moves, as an ordinary scramble does.
  - Counting the moves made instead would end the walk on a biased state again.
  - Counting raw proposals made the walks far too short on the Curvy Copter, where only 1 proposal in 9.5 is
    legal. Walks of 4,000 proposals ended at depth 9.1 on average and never beyond 17. Uniform over the shapes,
    the mean is 12.1 and 13% lie at depth 20 or more.
  - Scaled, the acceptance test's 100 draws end at depth 11.6 on average and up to 26. `[measured; checked in
    tests/test_groupoid.py::test_curvy_copter_reduction_reaches_the_published_count]`
- A blocked move in a solution is reported as `illegal_move`, a bug like `replay_mismatch`.

## 3. Giving the pipeline such a puzzle

`python -m deeprubik auto` with a file or a name, exactly as for any puzzle:

- **Tables** (`deeprubik/io/tables.py`). A gather-table file with `empty` (the colour of an unoccupied position),
  `blockers` (per move, the positions that must be empty for it) and `inverse` (required: blockers do not
  determine an inverse's blockers). Optional: `tokens`, `cost`, `axis`.
  - Two moves may share a table if their blockers differ. Sliding a tile from cell 4 to 5 or from 5 to 4
    swaps the same two cells.
- **A 3D model with flat cuts** (`deeprubik/io/geometry.py`, `compile_bandaged_geometry`). A `puzzle-geometry/1` model
  that says `"blocking": "allowed"`, with turns that generate a finite group.
  - A breadth-first search over the occupied *placements* (a kind of piece at a set of world vertices) finds
    every shape. A move is legal when no occupied placement crosses its cut.
  - Positions are (placement, sticker frame). A fused block's sticker and a loose cubie's can sit at the same
    frame, so a frame alone would not tell them apart.
  - The tables are checked against a whole-piece engine that has its own legality test.
  - Without the opt-in, the model is refused as before, so a cut error in an always-legal model still fails.
- **A simulator's own engine** (format `puzzle-partial/1`, `deeprubik/io/partial.py`).
  - When legality is too specific to recompute in Python (swept collisions, stops that depend on the state),
    the simulator exports its shape graph and the pipeline verifies it.
  - This is how the Curvy Copter and the Curvy Copter Plus come in (section 5).

## 4. Measured on the test puzzles

| Puzzle | Shapes | Vertex group | Reachable states | Home moves | Acceptance |
|---|---|---|---|---|---|
| 8-puzzle (`deeprubik/puzzles/toy/sliding.py`) | 9 | 20,160 = 8!/2 | 181,440 (brute force) | 8 loops of 4-8 moves, no plain move | PASS, 100/100, 26.5 moves mean (13-43), every move checked |
| Bandaged 2x2x2, UFR+UBR fused (`deeprubik/puzzles/toy/bandaged_cube.py`) | 9 | 3,240 | 29,160 = 9 x 3,240 (brute force) | 14 loops of 3-5 moves | solver checked on 30 deep states |

`[measured: tests/test_groupoid.py; the 8-puzzle acceptance with scripts/auto.py --tables]`.

- On the 8-puzzle the sifting adds four loops, and the order grows 3 → 60 → 2,520 → 20,160.
- The shortest loops it finds, with no outside information, are the gap's trips around a 2x2 block, such as
  `5D 4R 7U 8L`.
- The optimal 8-puzzle solution averages about 22 moves. Going shape first, with one exact table over the
  loops, gives 26.5.

## 5. The Curvy Copter and the Curvy Copter Plus

Compiled from the simulator in `combinatorics-puzzle-simulator`, whose own engine decides legality:
- surface samples, and straddling pieces riding along by majority;
- swept collision tests;
- turns to the next stop.

**How the shape graph is exported.** The exporter (`tools/export/partial/` in that repository) memoises the
engine's own move resolution per placement and per pair of pieces.
- `[measured]` It matched the unmodified engine on 10,000 random states of each variant, with 0 mismatches in
  360,000 resolved moves each, and runs about 100 times faster (0.06 ms against 6.3 ms per move on the plain
  Copter).
- No flipped edge or twisted corner was judged differently from its untwisted twin on those states. But a
  twist can decide a move: on the Plus some cut crossings and collisions differ between the twists of one
  placement (see the batched legality oracle below, which works on poses). The plain Copter has no such fact,
  so its shape graph, keyed by placements, is exact.

The pipeline verifies the export (`deeprubik/io/partial.py`) and then does everything else: loops, generators,
proof, the home puzzle. It uses no algorithm from the simulator; the simulator's scramble macros, for
instance, are not read.

**Curvy Copter (plain)** `[measured: tests/test_groupoid.py::test_curvy_copter_reduction_reaches_the_published_count,
49 s the first time; tests/test_curvy.py]`:

| | Measured | Published (Jaap, Galla) |
|---|---|---|
| Shapes reachable, fixed frame | 253,745 (depth 28) | 654,117 (for the Helicopter Cube) |
| Shapes up to rotation; and reflection | 10,997; 5,547 | 28,055; 14,098 |
| Legal moves | 2,251,080; 3 to 36 per shape, 8.87 mean; every move's inverse legal and itself a token's turn | |
| Loops sifted | 1,743,592 | |
| Generators kept | 12 half turns + 3 loops of 5 moves | |
| Vertex group (labelled) | 56,024,105,772,127,003,079,121,410,457,600,000 | |
| **Cube-shape positions (coloured)** | **586,323,739,637,911,270,195,200,000** | **586,323,739,637,911,270,195,200,000** |
| Half-turn group (no jumbling) | 3,033,257,372,496,691,200,000 | 1,516,628,686,248,345,600,000 |

- **The coloured count matches the published figure digit for digit.** That checks the whole chain: engine,
  exporter, loader, shape graph, loops, sifting.
  - It is |G| / |K|, where K is the subgroup that only swaps same-coloured X-pieces.
  - K = 4!⁶ / 2: with corners and edges held, the X-pieces can only be permuted evenly.
  - Exactly, |G| = 8!·3⁷·2¹¹·24!/2 and the half-turn group is 8!·3⁷·6!⁴·2⁷.
  - The hidden X-piece parity halves the labelled order but, since identical pieces absorb it, leaves the
    coloured count unchanged.
- **The shortest jumbling loops** the pipeline finds by itself have the form `UF+ BL+ UL BL- UF-`. That is the
  shape of the simulator's hand-written combo `UL- FR- UF FR+ UL+`, which the pipeline never saw.
- **Fewer shapes than published**, about 2.55 times fewer in each count.
  - Galla's figures are the Helicopter Cube's. Jaap carries them over to the Curvy Copter, saying the two block
    the same moves.
  - The engine's own rules are not the cause. A search that blocks a turn exactly when some piece crosses its
    cut finds the identical graph: the same 253,745 shapes and the same 2,251,080 edges, depth by depth.
    `[measured: Cube_Modeling tools/export/partial/diagnose.gen.ts]`
  - So in this model a turn is legal exactly when its cut is clear. The difference comes from the cone-shaped
    cuts themselves, against the Helicopter Cube's planes.
  - The cube-shape count is unaffected: the jumbles that remain still reach every cube-shape position.
- **The half-turn group is twice Jaap's figure**: 8!·3⁷·6!⁴·2⁷ against 8!·3⁷·6!⁴·2⁶.
  - A half turn swaps two corners, makes one swap in each of two X-piece orbits and flips its own edge.
  - So the corner parity equals the number of edge flips, and each X-piece orbit's parity equals the flips of
    the edges whose half turns move it. That is 5 independent conditions on the 17 parities (12 flips, 4
    orbits, the corners).
  - The published formula divides by 2 for an even permutation of all the X-pieces, and by 2⁴ for the four
    orbit conditions. Every half turn moves X-pieces in exactly two orbits, so the four orbit conditions
    already make the total even. One factor of 2 is counted twice.
  - Measured kind by kind (`tests/test_curvy.py::test_plain_half_turn_group_structure`):
    - corners 8!·3⁷;
    - X-pieces 6!⁴/2;
    - both together 8!·3⁷·6!⁴/2;
    - 2⁸ edge flips with both held.
- **A note on the simulator.** Its documentation (`docs/curvy-copter.md:105`) and the docstring at
  `src/curvy/state.ts:305` say a stop's cut must be crossed just before *and* just after. The code
  (`state.ts:348`) accepts before *or* after. The export follows the code.

**Curvy Copter Plus: the shape graph does not fit.** `[measured: deeprubik/puzzles/curvy/curvy-copter-plus.summary.json]`
- 68 pieces and 96 stickers; 500 placements (36 edge, 80 corner, 144 petal, 240 triangle) and 696 positions.
  Every placement had been reached by depth 5.
- The search stopped at its 21 GB memory budget:

| Depth | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|
| New shapes | 34,380 | 134,948 | 530,976 | 2,067,148 | 7,666,632 | 26,967,480 |
| Times the depth before | 4.2 | 3.9 | 3.9 | 3.9 | 3.7 | 3.5 |

- That is 37.4 million shapes through depth 10. The plain Curvy Copter's layers had nearly stopped growing by
  depth 7.
- Extrapolating the slowly falling ratio puts the total between about 10¹⁰ and 10¹² shapes. That is an
  estimate, not a measurement.
- An exact table cannot hold that. The shape keys alone take 384 bytes a shape, and the exporter needs about
  0.7 GB per million shapes.
- On what was reached, the user's property holds:
  - 88.8 million edges, with no blocked reverse;
  - 6.0 million second arrivals at a known shape re-resolved (a 10% sample), with no mismatch.
- `get_puzzle("curvy_copter_plus").build()` raises `ExportMissing` with the reason the search stopped. The Plus
  tests that need a complete export are skipped.

**The batched legality oracle** (`deeprubik/puzzles/curvy/oracle.py`) `[measured: tests/test_curvy_oracle.py]`
- **Why.** The Plus has too many shapes for a table. A learned shape rung trained by DAVI must resolve all 36
  tokens of every training state, and the memoised resolver takes 0.12 ms a token.
- **Poses, not placements.** A piece's orientation in its slot can decide whether a turn is blocked (the user,
  2026-12-04). So the facts are per *pose*: a kind at an exact orientation, a flipped edge or a twisted corner
  being a pose of its own. The Plus has 696 poses for 500 placements, the plain Copter 264 for 164.
  - On the Plus, 48 placements cross a cut, at some candidate stop, in some twists and not in others, and 96
    placement pairs collide in only one of a corner's three twists. The plain Copter has none.
  - A state is therefore a pose per piece, and the shape rung's goal is the cube shape whatever the twists.
    The shape counts of section 5 are placement counts; through depth 7 the twist never changed them.
- **What the engine exports** (Cube_Modeling `tools/export/partial/facts.gen.ts`, format `curvy-facts/2`).
  The answers to the resolver's questions, each about one pose or one pair of poses:
  - per pose and axis: does it turn with the cut, straddle it, straddle it deeply;
  - its stop candidates, and three unlock probes per candidate stop (crossing the other cut at the stop, just
    past it, just short of it);
  - per deep straddler and other piece, at every stop: the swept collision. On the Plus there are 5.06 million
    such questions and 1,695,168 collide; split over 12 processes they take about 8 minutes;
  - the pose each turn takes each pose to.
- **How the oracle composes them.** As `resolveTurn` does, in torch, for a batch of states:
  - one matrix product of the occupied poses with the candidate and probe tables finds the nearest unlocking
    stop of every axis and direction;
  - one product with the colliding pairs of every stop, read at the chosen stop, does the sweep test.
- **Checked.**
  - Plain Curvy Copter: every shape and every edge of its complete shape graph (253,745 shapes, 2,251,080
    edges), each piece given a random twist: 0 mismatches.
  - Plus: 20,000 random-walk states, all 36 tokens each, against the memoised resolver: 720,000
    resolutions, 0 mismatches; 40,000 next states identical, pose by pose. The resolver itself matched the
    unmodified engine on 300 of them (10,800 tokens).
  - Plus: a breadth-first search over states with the oracle alone reaches, depth by depth, exactly the
    engine's new shapes through depth 7 (530,976 at depth 7). Counting twists, the states grow about 6 times
    a depth: 22.2 million new states at depth 7.
  - Plus: on 3,000 states, every legal move can be undone by a token.
- **Speed** (RTX 5070 Ti laptop GPU, batches of 16,384): 772,000 Plus states a second with all 36 tokens,
  28 million tokens a second. That is about 3,400 times the memoised resolver and 145,000 times the engine
  (5.2 ms a token).
- **Coverage.** The poses come from play (a depth-5 search and 2,000 random walks, then every twist of every
  placement reached); on the Plus all 500 placements had appeared by depth 4. 14,688 entries of the turn table
  lead to poses never seen, and the oracle raises if a move would go to one. None was met.

**The Plus's home-shape puzzle without a shape graph** (`deeprubik/puzzles/curvy/plus_home.py`)
`[measured: tests/test_curvy_oracle.py::test_home_puzzle_moves_are_legal_loops_from_cube_shapes]`
- The loops come from a *ball* of shapes: a breadth-first search to depth d with the oracle, one state per
  shape (the one its tree path reaches). Every edge of the ball outside the tree gives the loop
  `path(u) · m · path(v)⁻¹`, played from home with every move checked. The way back can meet other twists
  than the shape's own state, since a twist can decide a move.
- A loop moves the 96 sticker positions of the cube shape the same way from every cube-shape state, because
  which pieces a turn takes depends only on their placements. Only its legality can depend on the twists.
  So every home-puzzle move is replayed from 4,096 cube-shape states, spread by 40 rounds of random home
  moves, and dropped if anything blocks it. None was blocked.
- Depth 4 (10,121 shapes, 19,436 loops) and depth 6 (179,449 shapes, 374,988 loops) give the same 16
  generators, the same order, and the same 48 home moves:
  - the 12 half turns;
  - 24 jumbling loops of 5 moves, of the form `UF+ BL+ UL BL- UF-` (the simulator's combo, found again);
  - 12 loops of 7 moves.
- The group's order is 34,760,066,884,850,153,336,362,699,255,734,575,022,903,065,051,136,000,000,000. That is
  exactly the plain Curvy Copter's vertex group times 24!: the triangles move freely on their own. That this is
  the whole vertex group is tested, not proven: going from depth 4 to depth 6 added nothing.
- It is registered as `curvy_copter_plus_home`. With 48 moves, `auto` needs `--design
  4r_4pr`: a ball of radius 4 holds 1.33 million elements, and radius 6 ran out of 31 GB of RAM.

**The simulator's own scrambles as test states** (`deeprubik/puzzles/curvy/scrambles.py`)
`[measured: tests/test_curvy_oracle.py::test_the_simulators_scrambles_replay_exactly]`
- The Plus cannot be scrambled by random turns alone. The simulator scrambles it the user's way: 20 half turns,
  6 combos and 6 triangle splits in random orientations, two shape shifts, then 15 free jumbling moves
  (`src/curvy/scramble.ts`, `PLUS_SCRAMBLE`).
- Cube_Modeling `tools/export/partial/scrambles.gen.ts` writes such scrambles, with each move as applied and the
  final orientation of every piece. They are test inputs only. The solver never reads the algorithms.
- 200 scrambles of 253-270 moves (52,983 in all) replay exactly with the oracle:
  - every move is what the oracle resolves its token to, the same exact turn;
  - every scramble ends on the simulator's own poses, piece by piece;
  - none ends at the cube shape.

**Training.** The plain Curvy Copter is one command: `python -m deeprubik auto curvy_copter`. It has
not been run yet. Its home puzzle has 72 positions and 48 moves: 12 half turns and 36 loops of 5-7 moves.

The Plus is three pieces:
1. the shape rung, `train shape curvy_copter_plus`;
2. the home ladder, `auto curvy_copter_plus_home --design 4r_4pr`;
3. the solver that joins them, `deeprubik/solvers/home_shape.py`.

`evaluate curvy_copter_plus` tests the whole solver on the simulator's scrambles. It replays every solution
with the oracle and requires one colour per face at the end.

**The Plus's home ladder** (2026-12-04) `[measured: data/auto/curvy_copter_plus_home/auto_r4_cap64/report.md]`
- The designer's first ladder had one learned rung for the petals and triangles together, about 2¹⁰²
  cosets on 473 macros. In 37 minutes (14 updates, half of them sharing the GPU) it solved none of its test
  states.
- With macro rungs capped at 2⁶⁴ (`--max-macro-rung-bits 64`), the designer splits it, and every rung trains:

| # | Rung | Kind | Actions (cost) | Trained | Final test |
|---|---|---|---|---|---|
| 0 | edge flips | table, 4,096 cosets | 12 half turns | | |
| 1 | triangles | learned, ~2⁵¹·⁵ | 473 macros (4-8) | 85 min, mixes in 19 actions | 64/64, 50.0 moves, 2.3 s |
| 2 | petals | learned, ~2⁵⁰·⁵ | 128 macros (12-20) | 40 min, mixes in 114 actions | 64/64, 202.0 moves, 1.2 s |
| 3 | corner places | table, 40,320 cosets | 630 macros | | |
| 4 | corner twists | table, 2,187 cosets | 632 macros | | |

- Acceptance on the home puzzle: **PASS**, 50/50 states of 2,000-5,000 random home moves, 3.5 s each. Mean
  physical cost per rung: 6.2, 49.8, 198.7, 35.4 and 45.8 moves, about 336 in all before shortening.
- The petal rung costs the most: its pure petal macros are 3-cycles of 12-20 moves.

**The Plus's shape rung** (`scripts/train_curvy_shape.py`, masked DAVI, 1000×4 PoseSetNet, RTX 5070 Ti)
`[measured: data/partial/curvy_copter_plus/shape_davi.log.txt]`
- Run 1, walks of up to 60 legal moves from home: 315 updates in 77 minutes. Greedy descent solves 85% of
  fresh walk states. A beam of width 2,000 takes 167 of the 200 test scrambles to the cube shape.
- The shape rung's goal is every cube-shape state, but run 1's walks all began at the one solved state. A
  scrambled cube-shape state has other twists, and twists can unblock moves: walks from such states see 15.6
  legal moves at first, against about 11 from home.
- Run 2 resumes it with walks of up to 80 moves. They start from 200,000 random cube-shape states, each made
  by 30 random home-puzzle moves (`plus_home.cube_shape_pool`), so nothing comes from outside. 469 updates in
  100 minutes.
  - On 50 separate simulator scrambles (seed 9000, never the test set), a beam of 2,000 reached the cube shape
    from 45 at the start of run 2 and from 49 from update 520 on.
  - On deep random scrambles (40,000 proposals), it reached the cube shape from 0-2 of 4, in about 60 moves.
    Those states lie well beyond the walks' depth.

**The whole solver on the simulator's scrambles** (2026-12-04)
`[measured: scripts/test_curvy_plus.py --n 200 --widen 2; data/partial/curvy_copter_plus/test_full_u784.json;
tests/test_curvy_plus_solver.py]`
- **200 of 200 solved.** Every solution was replayed with the oracle, every move a token's turn, and ended
  with one colour per face.
- Length: 279.3 moves on average (sd 25.7, 220-345). That is 15.0 for the shape walk (9-20), then the home
  ladder: edges 5.8, triangles 50.2, petals 138.3, corner places 34.8, corner twists 44.6. Shortening removes
  only 1.1 moves.
- Time: 1.7 s a state on average, 50.6 s at most.
- The shape beam of width 2,000 sufficed for 188 states; 11 needed 10,000 and one 50,000.
- With run 1's network, 19 of the first 20 were solved, and 167 of the 200 reached the cube shape at width
  2,000.

## 6. Limits

- **The shape graph must fit in memory.** It is enumerated exactly, and the Curvy Copter Plus does not fit
  (section 5). Three ways around that were measured. The third is built and solves the Plus (section 5):
  1. **A coarser exact key**: a function of the shape that decides the legal moves and changes consistently
     with them. None is in sight.
     - On the plain Curvy Copter there is none. Its coarsest such partition, refined over the whole graph,
       keeps all 253,745 shapes apart: for any two shapes, some word is legal from one and blocked from the
       other.
     - The edges alone are far from enough. Of their 1,973 joint placements, all but 4 come with several sets
       of legal moves, up to 1,393 for one placement. Besides the cube shape, 2,504 shapes have every edge
       home. What tells such shapes apart is the corners and X-pieces left between slots or not flush.
       `[measured: tests/test_groupoid.py::test_plain_curvy_copter_has_no_coarser_exact_key]`
     - On the Plus, Galla's "Liberty unbandaging", where only the edges block, does not hold in the model.
       `[measured: Cube_Modeling tools/export/partial/edgekey.gen.ts]`
       - Over the 2,777,573 shapes within depth 8, the edges take 1,945 joint placements.
       - 1,901 of those come with several sets of legal moves. In those shapes, corners, petals and triangles
         sit in different places, for example a corner in a triangle slot.
       - 68,929 of the shapes have every edge home.
       - Adding, per turn, the pieces that straddle its cut still leaves 42,120 conflicts among 1.76 million
         keys. Adding the pieces that touch the cut, or those that turn with it, removes the conflicts only
         by telling every shape apart.
  2. **A shape walk searched at solve time, untrained.** Keep an exact ball of shapes near home. From the
     state's shape, run a beam search with the engine as the legality oracle until it enters the ball, then
     follow the tree path. The beam's score is puzzle-free: the number of stickers off the home positions.
     - On the plain Curvy Copter it works. From 60 shapes at depth 20 or more, a beam of 100 reached home from
       all of them, in 1.06 times the shortest walk. A beam of 1000 found the shortest.
       `[measured: tests/test_groupoid.py::test_a_beam_search_finds_the_curvy_copter_shape_walk]`
     - On the Plus it fails. 30 scrambles of 40,000 proposals each made about 3,500 moves. All ended beyond
       depth 8, with 30 to 57 of the 96 stickers off home. From none of them did a beam of 100 or of 1000 reach
       the depth-8 ball within 300 steps; each scramble took 4.5 s and 40 s respectively.
       `[measured: Cube_Modeling tools/export/partial/beam.gen.ts]`
  3. **A learned shape rung**:
     - A value network over poses, trained by DAVI, guides a beam search all the way to the cube shape. No
       ball is needed at solve time.
     - The loops come from the edges inside a ball of shapes and are sifted as before. Whether they generate
       the whole vertex group is then tested, not proven. A deep scramble's loop falls outside a proper
       subgroup with probability at least 1/2, so n such loops all inside leave a chance of at most 2⁻ⁿ.
     - DAVI takes the minimum over legal children only, and the search uses the same mask (the user's
       decision, 2026-12-03). The networks are MLP teachers over the flat shape; the token network distils
       from them.
     - It needs a fast legality oracle, because DAVI expands every state by every token. That oracle is
       built and checked (section 5, the batched legality oracle). `train shape` trains
       the shape rung with `deeprubik/sim/blocked_env.py`.
- **Shape first is not optimal.** An optimal solution can interleave jumbling and permuting. Choosing among
  several shortest shape walks, or a single network over the full state, would shorten solutions.
- **The meet-in-the-middle radius counts home moves, not move costs.** Otherwise the ball would fill with
  single moves before a product of two loops entered. Costs still rank the words, and weigh tables, DAVI and
  search.
- **Only reversible puzzles.** The class here is the user's: the inverse of every legal move is legal.
