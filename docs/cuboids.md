# Cuboids for the universal network: what there is, what each teaches, and a train/test split (2026-12-04)

Cube_Modeling now has 68 cuboid models (`src/cuboids/catalog.ts`, gallery `?puzzle=cuboids&cuboid=<id>`) plus the
stand-alone CrazyBad 4×4×5 (`src/crazybad/`, the same puzzle as the catalog's `4x4x5-crazybad`). This note
records what they are, as measured with their own engine, and proposes which go into the universal network's
training set and which are kept out as tests. Nothing has been trained, exported or committed.

## 1. How it was measured

`tools/cuboid_measure/measure.test.ts` runs every catalog model through `CuboidState` (read-only; Cube_Modeling is
not changed). `tools/cuboid_measure/analyse.py` computes group orders with `deeprubik.algebra.groupoid`. Results:
`data/cuboids/measure_2026-12-04.json`. The whole run takes about two minutes.

- **Shapes.** Under all four of the engine's rules, a move's legality depends only on which boxes are occupied,
  never on which piece is in a box or how it is turned. That is simpler than the Curvy Copter Plus, where
  orientation can bandage. So a breadth-first search over sets of boxes gives the exact shape graph. It stops at
  20,000 shapes ("20,000+").
- **Home group.** These are the loops at the home shape: home, along the BFS tree to s, one move to t, and back
  along the tree. 800 loops are kept, the 400 cheapest plus 400 sampled. Their sticker permutations generate a
  subgroup, so the order is exact when the shape graph is complete, and a lower bound (≥) otherwise.
  - For the five complete graphs, rerunning with every loop gave the same orders as the sample.
- **Goal lock.** The 24 whole-puzzle rotations are tested for membership in the group. "Locked" divides by those
  that are reachable, per `goal_lock.py`'s rule.
- **Checks against published counts.**
  - The 3×3×2 locks to 406,425,600, Jaap Scherphuis's figure for the Rubik's Domino.
  - The 2×2×3 locks to 241,920 = 8!·3!.
  - The engine's own test suite already asserts 68 models with no overlaps and invertible scrambles.

## 2. The four mechanisms, and what each would teach the network

The catalog's 8 families are display groupings. What matters for learning is the engine's rule.

| Rule | Legality | Shape changes? | Models |
|---|---|---|---|
| `domino` | A face turns 90° only if it is square; otherwise 180° only | Never | 20 (2×2×3/5/7, 3×3×2/4/6/8, 4×4×2/3/5, 5×5×4, and the nine plain floppies) |
| `tower` | The N×N×N core always turns; a cap layer turns only when all N² cap slots are full and nothing overhangs | Yes, except the 3D Cross | 31 (2×2×4/6, 3×3×5/7/9, 4×4×6, every center-shifted iCube, WitEden 3×3×10–17, Calvin's cap mods, 2×4×6) |
| `extended` | No piece may straddle the cut (layers of unequal thickness) | Yes | 11 (3×5×7 Extended, cubic 3×3×5/7/9, 3×3×9 II, both Camouflages, Roadblock V1/V2) |
| `brick` | Same-parity axes turn 90°; the turning layer must hold its axle cells and stay connected | Yes | 6 (2×3×4, 2×3×5, 3×4×5, 4×5×6, 5×5×3, Super Floppy) |

What the network would meet that it has not met in the current 13 training puzzles:

1. **A box whose face shape sets the turn order.** Mixed orders on one puzzle are not new: the Tangram Extreme has
   6, 6, 2, 2, 2 and David's Gear 4, 4, 4, 12. What is new is a box-shaped puzzle where a face turns 90° if it is
   square and 180° if it is not, with several parallel cuts on each axis. So the order follows from geometry the
   network can see.
2. **Long stacks of parallel cuts.** The 3×3×8 has 7 cuts on one axis and the WitEden 3×3×17 has 16. The 5×5×5
   has 2 per face. This tests the commute and overlap relations between generators at scale, and the elongated
   geometry tests the distance relations (|c_p − c_q|).
3. **Flips.** Floppies are one layer thick, so every move is a 180° flip. A piece's orientation is just which side
   faces up, and every generator is order 2. The nearest relatives in training are the Helicopter and Little Chop,
   whose turns are order 2, but they are not flat.
4. **Look-alike pieces.** The 2×2 centre blocks on 4×4 faces, and the X- and T-centres on 5×5 faces (5×5×4), are
   pieces with several valid homes. This is the 5×5×5's hidden-factor problem (`docs/universal_network.md` §8.1)
   again.
5. **Goal locking.** Every domino with an even side has a cut through the centre, so it can turn its whole self:
   - 2×2×3/5/7, 3×3×2/4/6/8, 4×4×3, 4×4×5, 5×5×4, 1×4×4 and 1×6×6 reach 4 of their 8 symmetries;
   - the 4×4×2 reaches all 8, and so do the 2×2×4, 2×2×6, 4×4×6 and 4×4×2 Camouflage.
   These need the lock rule. The all-odd puzzles, the 3D Cross and the WitEden towers reach none.
6. **Shape-shifting and bandaging.** Legal moves change from state to state, and the set of occupied positions
   changes. Several shape-shifters can be solved in another orientation, with the caps assembled on another face:
   - the 2×2×4/6, 4×4×6 and 4×4×2 Camouflage have 3 solved shapes;
   - the 2×2×N-shifted, 2×4×6 and CrazyBad have 6.
   That is the multi-goal case (`multi-goal-reorientation`), and its canonicalisation is not built.

## 3. Measured inventory

### 3.1 The 21 that never change shape (all moves always legal, so they are ordinary permutation puzzles)

The 20 `domino` models plus Calvin's 3D Cross (`3x3x5-cross`, `tower` rule). With caps on all six faces, every
turn keeps the shape. Its 26 core pieces carry no stickers. Its cuts are ±1 and ±3 on every axis, exactly the
5×5×5's.

| Cuboid | Pieces | Slices (order 4 / order 2) | Whole turns reachable | log10 states (goal locked) |
|---|---|---|---|---|
| 1x1x2 | 2 | 2 quarter | 4 | 0.60 |
| 2x2x1 | 4 | 4 half-only | 4 | 0.78 |
| 1x1x3 | 3 | 2 quarter | 1 | 1.20 |
| 1x2x3 | 6 | 4 half-only | 2 | 1.68 |
| 1x3x3 | 9 | 4 half-only | 1 | 2.28 |
| 1x4x4 | 16 | 8 half-only | 4 | 4.62 |
| 1x5x5 | 25 | 8 half-only | 1 | 6.72 |
| 1x6x6 | 36 | 12 half-only | 4 | 10.62 |
| 1x7x7 | 49 | 12 half-only | 1 | 13.32 |
| 2x2x3 | 12 | 2 quarter + 4 half-only | 4 | 5.38 |
| 2x2x5 | 20 | 4 quarter + 4 half-only | 4 | 9.99 |
| 2x2x7 | 28 | 6 quarter + 4 half-only | 4 | 14.59 |
| 3x3x2 | 18 | 2 quarter + 4 half-only | 4 | 8.61 |
| 3x3x4 | 36 | 4 quarter + 4 half-only | 4 | 17.52 |
| 3x3x6 | 54 | 6 quarter + 4 half-only | 4 | 26.43 |
| 3x3x8 | 72 | 8 quarter + 4 half-only | 4 | 35.34 |
| 4x4x2 | 32 | 2 quarter + 8 half-only | 8 | 16.92 |
| 4x4x3 | 48 | 2 quarter + 8 half-only | 4 | 21.06 |
| 4x4x5 | 76 | 4 quarter + 8 half-only | 4 | 34.27 |
| 5x5x4 | 98 | 4 quarter + 8 half-only | 4 | 43.65 |
| 3x3x5-cross | 80 | 12 quarter | 1 | 47.59 |

For comparison, in the current training set the 3×3×3 is 19.64 and the 5×5×5 is 74.4.

### 3.2 The 47 that shape-shift

There are two groups:
- **Complete shape graphs (5):** their home-group orders are exact. The rerun used every loop.
- **Above 20,000 shapes (42):** their orders are lower bounds, and "solved shapes" counts only those found within
  the cap.

| Cuboid | Rule | Pieces | Moves legal at home / keep the shape | Shapes | Solved shapes | log10 home group (locked) |
|---|---|---|---|---|---|---|
| 1x3x3-super | brick | 9 | 12/12 / 4 | 495 (all) | 1 | 2.58 |
| 2x2x4 | tower | 16 | 24/24 / 16 | 2,187 (all) | 3 | 8.31 |
| 2x2x6 | tower | 24 | 30/30 / 22 | 2,187 (all) | 3 | 12.91 |
| 2x3x4 | brick | 24 | 12/12 / 8 | 4,900 (all) | 1 | 7.68 |
| 2x2x3-shifted | tower | 12 | 18/18 / 6 | 5,670 (all) | 6 | 4.97 |
| 2x2x5-shifted | tower | 20 | 24/24 / 12 | 20,000+ | 6 | 8.14 ≥ |
| 2x2x6-shifted | tower | 24 | 27/27 / 15 | 20,000+ | 6 | 9.52 ≥ |
| 2x2x7-shifted | tower | 28 | 30/30 / 18 | 20,000+ | 6 | 12.75 ≥ |
| 3x3x2-camouflage | extended | 18 | 18/18 / 6 | 20,000+ | 1 | 6.17 ≥ |
| 2x3x5 | brick | 30 | 12/12 / 8 | 20,000+ | 2 | 9.36 ≥ |
| 3x3x5-l-cube | tower | 44 | 24/24 / 6 | 20,000+ | 1 | 11.59 ≥ |
| 3x3x4-icube | tower | 35 | 21/21 / 9 | 20,000+ | 1 | 14.44 ≥ |
| 2x4x6 | tower | 48 | 36/36 / 12 | 20,000+ | 6 | 15.05 ≥ |
| 3x4x5 | brick | 60 | 18/18 / 10 | 20,000+ | 2 | 16.44 ≥ |
| 3x3x5-shifted | tower | 44 | 24/24 / 12 | 20,000+ | 1 | 16.90 ≥ |
| 3x3x5-trio | tower | 53 | 27/27 / 9 | 20,000+ | 1 | 17.06 ≥ |
| 4x4x2-camouflage | extended | 32 | 30/30 / 14 | 20,000+ | 3 | 17.22 ≥ |
| 3x3x5-roadblock-v1 | extended | 38 | 21/24 / 9 | 20,000+ | 2 | 18.08 ≥ |
| 3x3x6-shifted | tower | 53 | 27/27 / 15 | 20,000+ | 1 | 18.87 ≥ |
| 3x3x5 | tower | 44 | 24/24 / 16 | 20,000+ | 1 | 20.10 ≥ |
| 3x3x5-cubic | extended | 42 | 24/24 / 16 | 20,000+ | 1 | 20.10 ≥ |
| 3x3x7-roadblock-v1 | extended | 50 | 24/30 / 12 | 20,000+ | 2 | 23.77 ≥ |
| 3x3x5-t-cube | tower | 53 | 27/27 / 11 | 20,000+ | 1 | 24.73 ≥ |
| 3x3x5-roadblock-v2 | extended | 46 | 24/24 / 12 | 20,000+ | 2 | 25.97 ≥ |
| 3x5x7-extended | extended | 90 | 36/36 / 12 | 20,000+ | 1 | 28.71 ≥ |
| 3x3x7 | tower | 62 | 30/30 / 22 | 20,000+ | 1 | 29.01 ≥ |
| 3x3x7-cubic | extended | 58 | 30/30 / 22 | 20,000+ | 1 | 29.01 ≥ |
| 4x5x6 | brick | 120 | 22/22 / 14 | 20,000+ | 1 | 31.66 ≥ |
| 5x5x3 | brick | 75 | 30/30 / 14 | 20,000+ | 1 | 34.82 ≥ |
| 3x3x5-crossoid | tower | 62 | 30/30 / 22 | 20,000+ | 1 | 35.55 ≥ |
| 3x3x10-i | tower | 83 | 39/39 / 27 | 20,000+ | 1 | 36.09 ≥ |
| 3x3x10-ii | tower | 75 | 33/33 / 21 | 20,000+ | 1 | 36.87 ≥ |
| 3x3x11-ii | tower | 84 | 36/36 / 28 | 20,000+ | 1 | 37.02 ≥ |
| 3x3x9 | tower | 80 | 36/36 / 28 | 20,000+ | 1 | 37.92 ≥ |
| 3x3x9-cubic | extended | 74 | 36/36 / 28 | 20,000+ | 1 | 38.22 ≥ |
| 3x3x9-ii | extended | 78 | 36/48 / 12 | 20,000+ | 2 | 38.53 ≥ |
| 3x3x7-roadblock-v2 | extended | 66 | 30/30 / 18 | 20,000+ | 2 | 38.95 ≥ |
| 3x3x5-temple | tower | 71 | 33/33 / 21 | 20,000+ | 1 | 39.53 ≥ |
| 4x4x5-crazybad | tower | 72 | 36/36 / 12 | 20,000+ | 6 | 42.67 ≥ |
| 3x3x11-i | tower | 92 | 42/42 / 34 | 20,000+ | 1 | 47.13 ≥ |
| 4x4x6 | tower | 88 | 42/42 / 26 | 20,000+ | 3 | 48.36 ≥ |
| 3x3x13-ii | tower | 102 | 42/42 / 34 | 20,000+ | 1 | 50.01 ≥ |
| 3x3x15-ii | tower | 120 | 48/48 / 40 | 20,000+ | 1 | 54.84 ≥ |
| 3x3x13-i | tower | 110 | 48/48 / 40 | 20,000+ | 1 | 56.04 ≥ |
| 3x3x15-i | tower | 128 | 54/54 / 46 | 20,000+ | 1 | 64.95 ≥ |
| 3x3x17-ii | tower | 138 | 54/54 / 46 | 20,000+ | 1 | 67.83 ≥ |
| 3x3x17-i | tower | 146 | 60/60 / 52 | 20,000+ | 1 | 73.86 ≥ |

Only the two Roadblock V1s and the 3×3×9 II already have moves blocked at the solved state.

## 4. Relations that would leak between train and test

These must go on the same side of the split, or be read as "same puzzle" tests, never as novel ones.

- **Same pieces, different bandaging (equal locked orders and equal orbits):**
  - 3×3×5 and 3×3×5 cubic;
  - 3×3×7 and 3×3×7 cubic;
  - by construction, also 3×3×9 and 3×3×9 cubic (lower bounds 37.92 and 38.22).
- **Near twins:**
  - 2×2×4's home group (8!²/8) and the 3×3×2's (8!²/4) have the same orbit sizes. Before locking, their orders
    were equal.
  - 3×3×4 and the 4×4×2 Camouflage were also equal before locking.
- **The same shape graph:** 2×2×4 and 2×2×6 (2,187 shapes, identical depth profile).
- **The same generator geometry as a training puzzle:**
  - The 3D Cross has exactly the 5×5×5's cut set.
  - Its visible pieces sit where the 5×5×5's centres sit, but now with orientation. That is the part whose ladder
    the 5×5×5 could not chain.
- **The same core as a training puzzle:** every 3×3×N and every Calvin cap mod contains a 3×3×3 core, the same
  puzzle as the trained 3×3×3. The 4×4×N cores are 4×4×4s, which are not in training.

## 5. What limits the split

- **Tests are zero-shot** (the user's decision, 2026-11-27): inference only, no per-puzzle training.
  - Today that holds only for §3.1: the legal moves never change, so the network, the ladder designer's phases and
    the search work as they do for the cubes.
  - A shape-shifter can't be a test yet. The Curvy Plus route trains a shape rung per puzzle, which is training.
    The other route is the tiles route: the network on full states under a legality mask. It has never been tried
    on a puzzle whose positions move.
- **Training puzzles need teachers.** Each must pass the 50-state test, with scrambles of 2,000–5,000 moves.
  Teacher cost grows with size:
  - The 5×5×4 has the 5×5×5's look-alike centres.
  - The 4×4×N have 2×2 centre blocks and wings.
  - The WitEden towers reach 10^74.
- **Tests need a ladder too.** An unseen puzzle still takes its phases and macros from the ladder designer, and the
  random-weights control needs the same ladder. The designer builds tables while it designs. It has failed on large
  puzzles before: the 5×5×5 had no exact chain, and the Megaminx ran out of RAM. The 6×6×6 probe was not run for
  this reason.
  - So the large probes (5×5×4, 4×4×5 and the 3D Cross, 10^34 to 10^48) are conditional on a dry design run
    succeeding.
- **Tests need a yardstick.**
  - Score at narrow beams (1/8/64) against a random-weights control (the Tangram lesson: at beam 1,024 random
    weights solve the original Tangram).
  - Solution length needs a reference: a teacher or specialist where one is cheap. Otherwise report the solve rate
    and the control.
  - The tiny puzzles (≤ 192 states, and the Super Floppy's 384-element home group) are solved by any search, so they
    can't be tests.
- **Interpolation is the main generalisation test, extrapolation the secondary one.** The 24-puzzle zero-shot failed
  because the values compressed beyond the trained range. A size between two trained sizes asks something different
  from a size beyond them.

## 6. Proposed split

### Stage 1: shape-preserving cuboids (fits the current pipeline once an exporter exists)

**Train (6):**

| Cuboid | Why |
|---|---|
| 2×2×3 | Smallest tower; mixed orders; whole turns, so the goal lock is needed |
| 2×2×7 | The other end of the 2×2×N range (6 parallel quarter-turn cuts) |
| 3×3×2 | The Domino: the flat end of 3×3×N; its near-twin 2×2×4 then stays on the training side |
| 3×3×4 | 3×3×N, short |
| 3×3×8 | 3×3×N, long (7 Y cuts). If its teacher fails the 50-state test, swap it with 3×3×6 and make 3×3×8 the extrapolation probe |
| 4×4×2 | The 4×4 cross-section with 2×2 centre blocks; reaches all 8 symmetries. The riskiest teacher of the six: if it fails the 50-state test, drop it, and the 4×4×3 test with it |

**Test (zero-shot), by what each one asks:**

| Test | Cuboid(s) | Question |
|---|---|---|
| Interpolation in a family | 2×2×5, 3×3×6 | Sizes between two trained sizes of the same cross-section |
| Combination | 4×4×3 | A trained cross-section (4×4) at an untrained height (3) with 4×3 half-turn sides |
| **Held-out family (the "different" puzzle)** | 1×5×5, 1×6×6, 1×7×7 floppies | One layer thick, every move a 180° flip, no quarter turns at all. Nothing like it is trained. 1×5×5 (5.3 million states) can be searched exhaustively, which gives exact optimal lengths as the yardstick. 1×6×6 (10^10.6) and 1×7×7 (10^13.3) are too big to fall to a random search |
| Same mechanism, new pieces | 3D Cross (3x3x5-cross) | The 5×5×5's cut set with a different, non-convex piece set. Expect it to be hard. Conditional on a dry design run |
| Extrapolation (secondary) | 4×4×5 | Taller than the trained 4×4×2 (4×4×3 is tested). Conditional on a dry design run |
| Novel cross-section | 5×5×4 | No 5×5 cuboid is trained, and its centres have the 5×5×5's look-alike problem. Conditional on a dry design run |

**Excluded:** 1×1×2, 1×1×3, 2×2×1, 1×2×3 and 1×3×3 (16 to 192 states). Use them only to smoke-test the exporter.

### Stage 2: shape-shifting cuboids (after the route decision below)

- **First training candidates: the complete shape graphs.**
  - 2×2×4 and 2×2×6 go together: they are twins.
  - The Super Floppy is a small mask exercise.
  - The 2×2×4 and 2×2×6 have 3 solved shapes each, so they need the multi-goal canonicalisation first. The Super
    Floppy and the 2×3×4 have one.
- **The "different" bandaged test: 2×3×4 (brick rule).**
  - It has no two axes alike, with axle-support and connectivity rules that no tower has.
  - Its whole shape graph is known (4,900 shapes), so a failure can be traced.
  - Train only `tower`-rule puzzles, so the `brick` rule stays unseen.
- **Same-side pairs:** each 3×3×N with its cubic version.
- **Stretch probe only: the 3×5×7 Extended.** Straddle bandaging with 3×3×3 corner blocks; expect zero.
- **Later, by size:**
  - the iCubes and CrazyBad (6 solved shapes);
  - Calvin's cap mods;
  - the Roadblocks (V1 has moves blocked at solved);
  - the WitEden 3×3×10–17.

## 7. Prerequisites (not built)

1. **A cuboid exporter from the TypeScript engine.** cubing.js cannot export cuboids.
   - For §3.1: positions are sticker slots with a 3D frame (centroid, face normal) for piece tokens, plus one
     permutation per move. The measurement already produces the move permutations.
   - It needs a replay check against `CuboidState`.
2. **The goal-lock rule applied** to the puzzles in §3.1 with whole turns reachable: 4 or 8, as tabled.
3. **Teachers** from the ladder designer for the 6 training puzzles, each passing the 50-state test.
4. **Reference lengths for tests**, where cheap: specialists for 2×2×5, 3×3×6 and the floppies. Otherwise solve
   rate plus the random-weights control.
5. **Stage 2 only:**
   - the route decision;
   - a box-level legality export (simpler than the Curvy pose facts, because orientation never bandages here);
   - canonicalisation for puzzles with several solved shapes.
