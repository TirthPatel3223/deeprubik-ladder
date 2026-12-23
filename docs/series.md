# One ladder for every order

    python -m deeprubik series cube --design                          # design the types' rungs (data/series/cube.json)
    python -m deeprubik series minx-9                                 # the ladder of one order, here the petaminx
    python -m deeprubik series cube-5 --certify                       # count what its rungs reach (small orders)
    python -m deeprubik auto cube-5 --ladder series                   # train it
    python -m deeprubik series cube-9 --networks data/auto/cube-5/series_r7     # the same networks for another order

A larger cube or minx has more wings and centres, but no new sorts of them. Here they are split by sort. Each sort has its own rungs,
designed once, and every order uses them again: **6 different rungs solve every cube, and 6 solve every minx**, one for each sort. A set of
alike pieces is always solved in one rung, whatever its size: it is not split by colour. No network has been trained on them yet.

## The types

A sticker is named by its depth from the two nearest sides of its face. Layer 1 is the outer one, the middle layer of an odd order has
no number of its own.

| Type | Where | How many sets at order n (k = n/2 rounded down) |
|---|---|---|
| wing | layer a of an edge | k - 1 |
| centre-x | on the diagonal: depths (a, a) | k - 1 |
| centre-t | on the middle line: depths (a, middle) | k - 1 at odd orders |
| centre-oblique | off both: depths (a, b) | (k - 1)(k - 2): two mirror images for every pair of layers |
| edge, corner | the 3x3x3's, or the megaminx's | 1 each; edges at odd orders only |

A set has 24 pieces on a cube and 60 on a minx. The sets of one type move in exactly the same way when the depths are read as roles
(outer layer, layer a, layer b). The two mirror images of an oblique set are one type as well: they are each other with a and b
swapped.

## The rungs

In the order they are solved. "At most" because parities and twist sums are not taken off. The moves are the designer's estimates.

"Mixing" is the number of random actions after which a walk from solved is mixed.

| Cube | Size, at most | Actions | Moves in one | Mixing | Moves |
|---|---|---|---|---|---|
| centre-x | 10^15.5 | 24 | 1 | 19 | 15 |
| centre-t | 10^15.5 | 216 | 5.8 | 19 | 50 |
| centre-oblique | 10^15.5 | 144 | 8.7 | 17 | 81 |
| edges | 10^12.3 | 12 | 1 | 24 | 15 |
| corners | 10^8.4 | 96 | 8 | 8 | 47 |
| wings | 10^23.8 | 288 | 8 | 19 | 113 |

| Minx | Size, at most | Actions | Moves in one | Mixing | Moves |
|---|---|---|---|---|---|
| centre-t | 10^57.0 | 432 | 2.5 | 47 | 70 |
| centre-x | 10^57.0 | 480 | 4.8 | 44 | 131 |
| centre-oblique | 10^57.0 | 240 | 8 | 76 | 286 |
| edges | 10^41.5 | 264 | 1.9 | 38 | 42 |
| corners | 10^27.9 | 240 | 8 | 28 | 122 |
| wings | 10^81.9 | 480 | 8 | 77 | 318 |

**The same all round.** With a word, a rung has all its rotations (24 on a cube, 60 on a minx) and their inverses. So no side of the
puzzle is easier than another, and a state may be turned round for a network without changing its distance. A set that is split by
colour cannot have this: its rungs treat the colours differently.

**One rung for each layer.** The wings of layer 2 and those of layer 3 are two sets and two rungs, with the same network. Together
they would be a larger rung at every order, and no network would serve them all.

**The fallback.** `series cube --design --split` designs the sets split by colour under the limits of shared_ladders.md, 7 rungs for the
cube and 20 for the minx, kept beside the others as the ladder `series_split`. It is for a rung that does not train.

On a minx the middle line goes before the diagonal. No layer lies on that line, and words that move its centres and keep the diagonal
take 36 moves; the other way round they take 8.

## Why it holds at every order

1. A rung's words turn the outer layer and the layers a and b only. A piece moves only with the layers it lies in. So all that such
   words can do to a puzzle of any order is seen on a small *part*: one set of each sort that these layers disturb.
2. On its part every rung is proven complete by `prove`, which looks only at the words: they leave the earlier
   pieces looking solved, and they generate every even arrangement of the open ones. Odd ones occur on the cube's wings only; the
   4x4x4's parity word puts them right. On even orders the corners can be odd too, which one turn of a face mends.
3. `unlike` checks for a given order that each of its sets moves like one of the part's. It found no exception at cubes 2 to 13 and minxes
   2 to 11. From order 10 on nothing new can appear: there are then two layers besides 1, a and b, and every way in which depths can be
   equal or different has occurred.

Also checked:

- `cube-4` to `cube-6` and `minx-2`, `3`, `4`, `5`, `7`, `9` are the installed puzzles, move for move.
- Every rung has the same transition table, bit for bit, at cubes 3 to 10 and minxes 3 to 7 and 9.
- One scramble of 60 n turns was solved at each of cubes 2 to 13 and minxes 2 to 7 and 9 with these rungs' words and commutators of them, by a
  search without networks (`tests/series_reference.py`). Its solutions are long: 10262 moves on the petaminx.
- `certify` (the project's certificate, another argument and another algorithm for the group) finds cube-4, cube-5, cube-6, minx-2 and minx-3
  COMPLETE. Larger minxes were not tried: with the split rungs minx-4 did not end in a quarter of an hour.

## What it costs

"Its own" is the ladder that shared_ladders.md designs for that one puzzle. The moves are estimates.

| | Rungs: its own | split | here | Moves: its own | split | here |
|---|---|---|---|---|---|---|
| 4x4x4 | 4 | 4 | 3 | 168 | 185 | 175 |
| 5x5x5 | 6 | 6 | 5 | 273 | 252 | 240 |
| 6x6x6 | 9 | 9 | 7 | 548 | 522 | 464 |
| 7x7x7 | | 12 | 10 | | 641 | 579 |
| megaminx | 5 | 5 | 2 | 203 | 233 | 165 |
| master kilominx | 10 | 10 | 3 | 531 | 828 | 571 |
| gigaminx | 17 | 17 | 5 | 953 | 1065 | 684 |
| teraminx | 34 | 35 | 10 | 2334 | 2626 | 1775 |
| petaminx | 57 | 59 | 17 | 4325 | 4918 | 3438 |

Even orders have no fixed centres. They are solved to a chosen frame, as if they had them, so their count of states is 24 (cube) or 60
(minx) times the puzzle's own, and the solver may choose the frame.

## Not known

Whether the networks train well. The cube's rungs are of sizes that have trained before. The minx's are not: 10^28 to 10^82. They are also
slow: on centre-t, with 432 actions and the largest network, one update of 200,000 states took about a minute and a half on the
laptop's RTX 5070 Ti.
