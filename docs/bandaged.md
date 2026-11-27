# Bandaged and jumbling puzzles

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
  lemma on coset graphs (`core/harvest.py`, Schreier generators).
- `core/groupoid.py` computes every such loop, cheapest first, and sifts each one through a stabiliser chain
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

`python scripts/auto.py --tables FILE`, `--geometry FILE` or `--puzzle NAME`, exactly as for any puzzle:

- **Tables** (`core/puzzle_io.py`). A gather-table file with `empty` (the colour of an unoccupied position),
  `blockers` (per move, the positions that must be empty for it) and `inverse` (required: blockers do not
  determine an inverse's blockers). Optional: `tokens`, `cost`, `axis`.
  - Two moves may share a table if their blockers differ. Sliding a tile from cell 4 to 5 or from 5 to 4
    swaps the same two cells.
- **A 3D model with flat cuts** (`core/geometry.py`, `compile_bandaged_geometry`). A `puzzle-geometry/1` model
  that says `"blocking": "allowed"`, with turns that generate a finite group.
  - A breadth-first search over the occupied *placements* (a kind of piece at a set of world vertices) finds
    every shape. A move is legal when no occupied placement crosses its cut.
  - Positions are (placement, sticker frame). A fused block's sticker and a loose cubie's can sit at the same
    frame, so a frame alone would not tell them apart.
  - The tables are checked against a whole-piece engine that has its own legality test.
  - Without the opt-in, the model is refused as before, so a cut error in an always-legal model still fails.
- **A simulator's own engine** (format `puzzle-partial/1`, `core/partial_io.py`).
  - When legality is too specific to recompute in Python (swept collisions, stops that depend on the state),
    the simulator exports its shape graph and the pipeline verifies it.
  - This is how the Curvy Copter and the Curvy Copter Plus come in (section 5).

## 4. Measured on the test puzzles

| Puzzle | Shapes | Vertex group | Reachable states | Home moves | Acceptance |
|---|---|---|---|---|---|
| 8-puzzle (`puzzles/toy/sliding.py`) | 9 | 20,160 = 8!/2 | 181,440 (brute force) | 8 loops of 4-8 moves, no plain move | PASS, 100/100, 26.5 moves mean (13-43), every move checked |
| Bandaged 2x2x2, UFR+UBR fused (`puzzles/toy/bandaged_cube.py`) | 9 | 3,240 | 29,160 = 9 x 3,240 (brute force) | 14 loops of 3-5 moves | solver checked on 30 deep states |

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
- No flipped edge or twisted corner was judged differently from its untwisted twin. Legality depends only on
  the shape, as the reduction needs.

The pipeline verifies the export (`core/partial_io.py`) and then does everything else: loops, generators,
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

**Curvy Copter Plus: the shape graph does not fit.** `[measured: puzzles/curvy/curvy-copter-plus.summary.json]`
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

**Training.** The plain Curvy Copter is one command: `python scripts/auto.py --puzzle curvy_copter`. It has
not been run yet.
- The home puzzle the ladder would design for has 72 positions and 48 moves: 12 half turns and 36 loops of
  5-7 moves.
- The Plus first needs a shape walk that works without the whole table (section 6).

## 6. Limits

- **The shape graph must fit in memory.** It is enumerated exactly, and the Curvy Copter Plus does not fit
  (section 5). Three ways around that were measured. Only the third remains, and it is not built:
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
  3. **A learned shape rung**, the route that remains:
     - A value network over shapes, trained by DAVI with a blocked move as a self-loop, guides the same beam
       search into the exact ball.
     - The loops come from the edges inside the ball and are sifted as before. Whether they generate the
       whole vertex group is then tested, not proven. A deep scramble's loop falls outside a proper subgroup
       with probability at least 1/2, so n such loops all inside leave a chance of at most 2⁻ⁿ.
     - It first needs a fast legality oracle, because DAVI expands every state by every move. The memoised
       resolver, at 0.12 ms per token on the Plus, would take days for one training run.
     - So the resolver's per-placement and per-pair facts would be ported to batched tensor code, and checked
       against the engine as the resolver itself was.
- **Shape first is not optimal.** An optimal solution can interleave jumbling and permuting. Choosing among
  several shortest shape walks, or a single network over the full state, would shorten solutions.
- **The meet-in-the-middle radius counts home moves, not move costs.** Otherwise the ball would fill with
  single moves before a product of two loops entered. Costs still rank the words, and weigh tables, DAVI and
  search.
- **Only reversible puzzles.** The class here is the user's: the inverse of every legal move is legal.
