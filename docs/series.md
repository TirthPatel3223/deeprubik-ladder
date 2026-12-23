# One ladder for every order

    python -m deeprubik series cube --design                          # design the types' rungs (data/series/cube.json)
    python -m deeprubik series minx-9                                 # the ladder of one order, here the petaminx
    python -m deeprubik series cube-5 --certify                       # count what its rungs reach (small orders)
    python -m deeprubik auto cube-5 --ladder series                   # train it
    python -m deeprubik series cube-9 --networks data/auto/cube-5/series_r7     # the same networks for another order

A larger cube or minx has more wings and centres, but no new sorts of them. Here they are split by sort. Each sort has its own rungs,
designed once, and every order uses them again: **7 different rungs solve every cube, 20 solve every minx** (kilominx 2, megaminx 3,
master kilominx 4, gigaminx 5, teraminx 7, petaminx 9). No network has been trained on them yet.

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

| Cube | Size, at most | Moves |
|---|---|---|
| centre-x | 10^15.5 | 15 |
| centre-t | 10^15.5 | 52 |
| centre-oblique | 10^15.5 | 96 |
| edges | 10^12.3 | 15 |
| corners | 10^8.4 | 40 |
| wing, 2 rungs | 10^11.7, 10^12.1 | 55, 76 |

| Minx | Size, at most | Moves |
|---|---|---|
| centre-t, 4 rungs | 10^13.3, 10^12.4, 10^16.5, 10^14.8 | 19, 20, 38, 59 |
| centre-x, 3 rungs | 10^19.6, 10^17.4, 10^19.9 | 50, 85, 120 |
| centre-oblique, 3 rungs | 10^19.6, 10^17.4, 10^19.9 | 93, 87, 186 |
| edges, 3 rungs | 10^13.8, 10^14.0, 10^13.7 | 15, 33, 53 |
| corners, 2 rungs | 10^13.5, 10^14.4 | 64, 68 |
| wing, 5 rungs | 10^15.7, 10^16.7, 10^15.6, 10^16.8, 10^17.1 | 75, 81, 74, 85, 125 |

A set of 60 is 10^57 (centres) or 10^81.6 (wings) in one piece, so on the minx a set is still split by colour, under the same limits as
in shared_ladders.md, and in the same way at every order.

On a minx the middle line goes before the diagonal. No layer lies on that line, and words that move its centres and keep the diagonal
take 36 moves; the other way round they take 8.

## Why it holds at every order

1. A rung's words turn the outer layer and the layers a and b only. A piece moves only with the layers it lies in. So all that such
   words can do to a puzzle of any order is seen on a small *part*: one set of each sort that these layers disturb.
2. On its part every rung is proven complete twice, by the designer and by `prove`, which looks only at the words: they leave the earlier
   pieces looking solved, and they generate every even arrangement of the open ones. Odd ones occur on the cube's wings only; the
   4x4x4's parity word puts them right. On even orders the corners can be odd too, which one turn of a face mends.
3. `unlike` checks for a given order that each of its sets moves like one of the part's. It found no exception at cubes 2 to 13 and minxes
   2 to 11. From order 10 on nothing new can appear: there are then two layers besides 1, a and b, and every way in which depths can be
   equal or different has occurred.

Also checked:

- `cube-4` to `cube-6` and `minx-2`, `3`, `4`, `5`, `7`, `9` are the installed puzzles, move for move.
- Every rung has the same transition table, bit for bit, at cubes 3 to 10 and minxes 3 to 7 and 9.
- One scramble of 60 n turns was solved at each of cubes 2 to 13 and minxes 2 to 10 with these rungs' words and commutators of them, by a
  search without networks (`tests/series_reference.py`). Its solutions are long: 8076 moves on the petaminx.
- `certify` (the project's certificate, another argument and another algorithm for the group) finds cube-4, cube-5, cube-6, minx-2 and minx-3
  COMPLETE. minx-4 was stopped after a quarter of an hour, and
  the larger ones were not tried.

## What it costs

| | Rungs now | Rungs here | different | Estimated moves now | here |
|---|---|---|---|---|---|
| 4x4x4 | 4 | 4 | 4 | 168 | 185 |
| 5x5x5 | 6 | 6 | 6 | 273 | 252 |
| 6x6x6 | 9 | 9 | 5 | 548 | 522 |
| megaminx | 5 | 5 | 5 | 203 | 233 |
| master kilominx | 10 | 10 | 10 | 531 | 828 |
| gigaminx | 17 | 17 | 17 | 953 | 1065 |
| teraminx | 34 | 35 | 20 | 2334 | 2626 |
| petaminx | 57 | 59 | 20 | 4325 | 4918 |

The present ladders of these puzzles pick other words for every set, so none of their rungs is the same twice. A rung that has to
be the same everywhere cannot use what is still free at one place in one ladder, which makes the minxes longer: 12 to 15%, and 56% on
the master kilominx. That one has no middle line and no edges, but its words keep them all the same.

Even orders have no fixed centres. They are solved to a chosen frame, as if they had them, so their count of states is 24 (cube) or 60
(minx) times the puzzle's own, and the solver may choose the frame.

## Not known

Whether the networks train well. Sizes and mixing are in the range that has trained before, but for two minx rungs: centre-t-2 mixes in
117 random actions and centre-t-3 in 73.
