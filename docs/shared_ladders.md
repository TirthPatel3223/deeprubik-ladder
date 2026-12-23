# Shared ladders

One kind of ladder for every puzzle of Cube_Modeling: the same families of piece, in the same order, solved by the same rungs. Its
purpose is to train teachers whose tasks are alike, for one network that generalises over puzzles.

    python -m deeprubik collect                                   # every puzzle in one form (data/collection)
    python -m deeprubik shared                                    # design the ladders (data/auto/<puzzle>/shared_r7)
    python -m deeprubik shared --report docs/shared_ladders_catalogue.md
    python -m deeprubik shared --certify                          # prove them a second time (certificate.json beside each)
    python -m deeprubik auto <puzzle> --ladder shared             # build and train one

The ladders themselves are listed in [shared_ladders_catalogue.md](shared_ladders_catalogue.md), which the program writes. Nothing
here has been trained: lengths are estimates, completeness is proven for the states of the solved shape (sections 4 and 5).

Every puzzle of Cube_Modeling has one; the LanLan Sunflower Cube came last, when its loops were found (section 1).
`megaminx` in the collection is the Megaminx with the wide turns its app no longer has;
`megaminx-faces` is the puzzle as it is now.

## Why the old designs could not be shared

`propose_ladder` looks for the best ladder of one puzzle. Two puzzles with the same pieces then come out with different rungs: another
order, other pieces together, a kind split in another way. Every such difference is a new task for a network. The shared designer
turns this round: the rungs are given, and only their macros are searched for.

## 1. One form for every puzzle

`deeprubik/puzzles/collection.py` brings each puzzle to the states of its solved shape, a permutation group on sticker positions with
the centre and normal of every sticker. For a puzzle that changes shape the moves are *loops*, words that leave the solved shape and
come back. They come from the complete shape graph, from a ball of shapes around home, or, where shapes are too many, from a
search on the 3D engine itself (`tools/export/engine/loops.gen.ts` in Cube_Modeling, on its branch `engine-adapters-minx`, which is not
merged). For the last two it is evidence and not proof that the loops generate everything the puzzle can do (section 4).

**The ladder of a puzzle that changes shape solves the states of its solved shape.** Its loops are the jumbling algorithms: a ladder uses
them as moves, and does not need a walk to meet them by chance. The way back to the solved shape is not in the ladder, and what was
learned on the Skewby Copter Plus holds there: long random walks do not meet the shapes that jumbling scrambles make, so a shape
network must be trained and tested on such scrambles too. 97 of the 155 puzzles change shape. A scramble of
one of them needs its shape restored first, by the complete shape graph or by a shape network as on the Curvy Copter Plus and the
Skewby Copter Plus. No such network has been trained for the others.

The Sunflower and the Andromeda Cube were the first two puzzles with a search of their own (`tools/shape_loops`). The random search on the engine is slow, and the exporter's adapter drops turns that are possible, because it
tells a stop by its place in the list, which changes with the shape. With the engine's geometry looked up in tables, every shape
within a few turns can be listed, and every loop they give is replayed on the engine:

| | Shapes, up to rotation | Loops | Reachable states | Moves of the ladder | Time |
|---|---|---|---|---|---|
| Sunflower | 1.6 million, five turns | 1032 of 7 to 10 turns; none before | 10^39.79 | 203 | 1.5 min |
| Andromeda | 1.3 million, four turns, and all loops of 9 | 4500, nearly all of 7 to 9; 288 of 8 to 52 before | 10^90.71; 10^90.11 before | 516; 1680 before | 4 min |

All their loops are moves (`budget` in `loops.json`), not the first 48 as elsewhere. With 48 the Sunflower's ladder is 543 moves long.
**The first Andromeda ladder was proven complete, but for a fourth of the puzzle**: its loops missed two parities. The loops of 7 to 9
turns give all eight classes of states that are known now without the help of the old ones.

**Nine more puzzles were looked at again**, those whose group still grew late in their list of loops (section 4). `tools/shape_loops/run.py
<puzzle>` finds their loops in at most a few minutes, in one of two ways: from the tables of the export alone (`search.py`: when a turn is
legal is read off the exported shapes), or from the engine's geometry (`ball.ts`), which does not depend on what the exporter's adapter
does. About 2500 loops are kept as moves, the shortest and those that move the fewest stickers, all replayed on the engine.

| | All loops of up to | Reachable states before | now | Last grew at | Ladder before | now |
|---|---|---|---|---|---|---|
| dayan-shuangfeiyan | 9 turns, most of 10 | 10^15.25 | **10^51.28** | 8 | 180 | 261 |
| mf8-quantum-cube-v1 | 19 turns, most of 20 | 10^35.53 | **10^94.03** | 20 | 1271 | 2472 |
| mf8-quantum-cube-v2 | 17 turns, most of 18 | 10^47.86 | **10^94.33** | 16 | 951 | 1053 |
| mf8-quantum-cube-v3 | 19 turns, most of 20 | 10^41.42 | **10^102.00** | 20 | 1463 | 5477 |
| cuboid-3x3x5-trio | 12 turns | 10^23.33 | **10^23.63** | 11 | 337 | 158 |
| 4x4x3-mixup-plus | 12 turns | 10^63.71 | the same | 10 | 478 | 326 |
| mf8-sun-cube-bandaged | 16 turns | 10^100.91 | the same | 14 | 769 | 629 |
| mfjs-meilong-skewb-mixup-3 | 16 turns | 10^78.96 | the same | 14 | 392 | 377 |
| cuboid-3x5x7-extended | 12 turns | 10^30.87 | the same | 10 | 114 | 111 |

Five of the nine ladders had been proven complete for a part of the puzzle only, for three reasons:

- **An axis was lost.** The app's engine turns the clockwise stops of the ShuangFeiYan's four corner axes anticlockwise, so that no turn
  of theirs undid another, and the adapter, which keeps only turns that can be undone, left all four axes out.
- **Shapes were told apart that are one.** The exporter tells a hidden piece by a direction in it. A hidden piece of the Quantum Cubes
  that stands in its place another way round made another shape of the puzzle, so that not even a half turn of a face was a loop on v1
  and v2. (The states of the Quantum Cubes are counted with the hidden pieces, before and now. By their visible stickers alone, v1
  to v3 have groups of 10^76.8, 10^77.1 and 10^84.8.)
- **The search stopped too early.** One parity of the Trio takes a loop of 11 turns.

**More loops make a ladder shorter when they reach the same states**: by 32% on the 4x4x3 Mixup Plus, 18% on the Sun Cube, and 3 to 4%
on the Meilong Skewb Mixup 3 and the 3x5x7. The ladders that got longer solve more: that of the ShuangFeiYan 10^36 times as many states,
those of the Quantum Cubes 10^46 to 10^61 times. Quantum Cube v1 is long because of its wings (1980 of the 2472 moves): of 66,000 loops
of up to 20 turns, none moves a kind of wing alone or with only one other kind, so its actions there are 62 to 120 turns long. On
v3 the last rung, its centres, takes 3332 of the 5477 moves, 225 turns an action. These two need better macros before a network is
worth training.

If the moves can turn the whole puzzle, one piece is held still (`whole_turns.py`), so that there is one goal.

## 2. Families of piece

A *kind* is a set of pieces that can take each other's places. Its family says how the pieces look and move, not which puzzle they
are on (`deeprubik/ladder/families.py`):

| Family | Faces | The piece can turn in its place | Pieces look alike | Example |
|---|---|---|---|---|
| spin | any | yes, and it never leaves it | | gears on their axes |
| face | 1 | no | no | face centres that travel on a mixup |
| block | 4 or more | no | no | side blocks of a flat cuboid or a Quantum cube |
| edge+ | 2 | yes | no | 3x3x3 edges |
| wing | 2 | no | no | 4x4x4 edges |
| corner | 3 | no | no | corners of a 3x3x2 |
| centre | 1 | no | yes | 4x4x4 centres, Curvy Copter and Skewby petals |
| gear | 1 | yes | no | |
| corner+ | 3 or more | yes | no | 3x3x3 corners |

The rungs follow the table from top to bottom. Every order of the families was priced on the collection from the real cost of macros
that keep the earlier families solved; this one was the cheapest that holds for all puzzles at once. (Blocks became a family of
their own later, tried on eight puzzles.) The kinds that are dear to move alone go first within a family, while there is still
freedom.

Rules for the rungs:

- a family starts a rung of its own; small kinds of one family share a rung while it stays under 2^64 states on the puzzle's own
  moves (rule 5) or 2^80 on macros;
- a kind of more than 2^66.5 states is split by colour, **in the same way wherever it comes**: 24 wings are the same two rungs of
  about 2^39 and 2^40 on every puzzle. This costs about 6 to 8% in moves and one rung per set of wings;
- neighbouring rungs that fit one exact table (2^23.6) together are one rung. Nothing is trained for it, so nothing is lost that
  puzzles could share, and the ladder is shorter;
- kinds that are tied together (each gear of the Maltese sits on its centre) cannot be split and stay one rung, whatever its size;
- a rung that no macros can complete joins the one before it, if the two fit under 2^80 together (2^64 for the first two);
- a ladder of more than 300 moves may put its corners or its centres first, if that saves a quarter of the moves.

## 3. Macros

A rung needs macros that leave the earlier rungs looking solved. They are looked for in this order (`deeprubik/ladder/macros.py`):

1. words of the ball, and commutators of words that have one or two places in common, which are 3-cycles;
2. **the same macro elsewhere** (`Pool.spread`). A macro `m` after a set-up `g` is `g m g^-1`. The cheapest `g` for every place is found
   by a shortest-path search over where the macro's few places go. Trying the words of the ball as set-ups instead covers only the
   neighbourhood on a large puzzle: on the Sunminx the macros at hand generated 2^95 of the 2^271 arrangements of a set of
   centres, and all of them after the search, for 32 to 64 moves each;
3. Schreier's generators, by Minkwitz's method, as the last resort: long words, but certain to be enough.

**Spread and mixing.** The cheapest macros are often all close to each other, and random walks then need very long to mix the rest. That
matters because the training states are such walks. What has been trained so far (42 finished rungs) says how much:

| Rungs | Mixed in | |
|---|---|---|
| macros, trained | 5 to 30, and 52, 94 and 114 | the last two with 49 and 128 macros |
| macros, not learned | 151 | the 5x5x5 edges and wings together, 2^119 states, 301 macros |
| macros, got lost | 2 | the Skewby, 198 macros that disturb many places each |
| 4 to 24 single moves, trained | 10 to 204 | the subgroup rungs of the Megaminx |

So slow mixing alone does not stop a rung of a few single moves. The target of 40 is for rungs of macros, where the one failure had
size and mixing against it at once and cannot tell the two apart; it is a precaution, not a limit that was measured. To meet it,
part of a rung's macros is chosen for the places that the others disturb least, and if the walks still need more than 40 actions,
macros are added that do most to the slowest mode of the walk (an eigenvector of one sticker's walk over the places). It also made most solutions shorter, by 13% on the 6x6x6.

**Parities are put right early.** On many cubes the last pieces can be left with a parity that only a long word changes: 105 moves
on the 30 degree mixup, over 1000 on the Elite Skewb, for about half of all states. But the parity is fixed as soon as no later macro
changes it. The designer goes back to that rung and looks for a word there, where few pieces are home yet (29 moves on the
mixup). The rung's `settles` in the ladder file says which later rung it is for; the solver tests the state exactly before the rung
and plays the word if it is needed (`Ladder.descend`). No network sees any of this, and the late rung keeps its own word, so what is
proven does not rest on it.

## 4. What is proven

For a kind of n pieces, the *core* is every even permutation without a net turn. On nearly every puzzle the group is the cores of all
kinds together with a few parities and turn sums that the kinds share. The collection is checked against this by comparing group
orders. A rung is complete when its macros generate the core of the open pieces and the shared parities are generated too, are
invisible, or are carried by a *bridge word* that is played before the rung.

On the puzzles that do not follow this (gears, some skewb mixups, the Maltese) the proof is direct: the macros generate every
element that keeps the earlier pieces in place, up to exchanges of pieces that look alike.

Those exchanges need care. An earlier rung is done when its pieces *look* right, so two that look alike may have changed places
unseen. On a puzzle that ties its kinds together this can leave a later kind odd: two wings of the 5x5x5 gear cube, exchanged, leave
its corners in a position that no macro of the corner rung can solve. The proof counts these exchanges
(`deeprubik/algebra/exchanges.py`), and that is why wings and corners are one rung there.

The certificate (`python -m deeprubik shared --certify`, `deeprubik/ladder/certify.py`) is a second proof by another argument: the number of
states every rung reaches, multiplied over the rungs, must be exactly the number of states of the puzzle. It found the error with
the exchanges in the first version of the proof above. One step is not its own: it takes the exchanges of look-alikes from the same
code as the designer (`exchanges.py`, `kinds.py`). So it tests every one of them, that nobody can see it and that the puzzle's group
contains it, with another algorithm for the group (sympy's). Then a mistake in the shared code can make it fail to prove a ladder, but
not prove a wrong one. `certificate.json` beside a design carries the hash of the
`ladder.json` it is for, and the catalogue counts it only while that is the same.

It has not been finished on time-machine, gigaminx, teraminx and mf8-sunminx (10 to 35 minutes were not enough), and was not tried on
petaminx. Those five rest on the first proof alone. Their groups are cores and classes, where the proof counts unseen exchanges
with the parities; the error was in the direct proof for the other puzzles.

**Both proofs are about the group that was found.** On a puzzle without shapes, or with a complete shape graph, that is the puzzle's
own. On the others more loops might add to it:

- where the group is all the cores and their classes ("cores" in the catalogue), a missing loop can only add a parity or a turn sum,
  or bring pieces to places that no loop found so far brings them to. The second can be very much: the first groups of the Quantum
  Cubes v1 to v3 were "cores" too, of kinds that were only parts of the real ones, and lacked a factor of 10^46 to 10^61. So "cores"
  is no sign that the loops are enough;
- on four, dayan-shuangfeiyan, mf8-deceth-cube and the Meilong Skewb Mixup 2 and 3 ("found"), not even that is known;
- this has happened: the first loops of the Andromeda Cube, of five of the nine puzzles in section 1, and of mf8-quantum-cube-v4 missed
  states. Quantum Cube v4 has not been done again: 10^57.6 states in the collection, and at least 10^101.7 with all loops of 14 turns;
- mf8-quantum-cube-v1 and v3 still gained a parity with loops of 20 turns, so there may be another one. All loops of 21 turns that
  move few kinds of piece, or have a new parity, gave v1 nothing more;
- other puzzles have what went wrong on those: hidden pieces told by a direction (mf8-deceth-cube, lanlan-butterflower-cube,
  lanlan-master-clover-cube), or an adapter that leaves out turns it cannot undo by name (dayan-biyiniao, lanlan-flower-copter,
  lanlan-butterflower-cube, lanlan-master-clover-cube, mf8-son-mum, pitcher-insanity-cube). They have not been looked at, and should be before
  anything is trained on them.

**The first proof has been wrong a second time**, and again the certificate found it. It rests on the kinds of piece, which were told apart
with random elements of the group. On Quantum Cube v3 a very few of the 2649 moves tell two sets of centres apart, the random elements
missed them, and the ladder left one of the sets unsolved. The random elements are now made from all moves, and the 155 ladders
were checked again: no other had this. A ladder without a certificate should not be trained on.

`shared.json` beside each design holds the proof of every rung, and `design.log` the search.

## 5. Playing the ladders

**Bridge words and early parities** are played by an exact test on the state that enters a rung, never by a network. The ladder solver
does it, the autopilot tests a rung on states after it, and so does the search over the whole puzzle with one network
(`WholePuzzle.entry_word`, `PhasedDynamics.entering`): a child that enters a phase is replaced by the state after the phase's word,
and the word's moves are added to its cost, in the search and in the teacher's labels alike. 35 ladders have such words. Of random
states that enter those rungs 39% need one in the median rung (6% to 82%), and without it a network would be asked to solve
states that its actions cannot.

**One network for all.** `python -m deeprubik train tokens 4x4-mixup,maltese:shared,...` takes any puzzle of the collection whose shared ladder
is trained. Every sticker has a place and a direction there, and every move that is one rigid turn has its axis; a loop of many turns has
none. curvy_copter_home, curvy_copter_plus_home and skewby_copter_plus_home have no places yet, because their models export
orientations only, and are refused.

## 6. What it costs

**Length.** Shared rungs are not the shortest. Against the solvers that are trained already (their measured means, the estimate of the
shared ladder, both in the puzzle's own count):

| Puzzle | Trained | Shared, estimated |
|---|---|---|
| Megaminx | 106 (subgroup rungs, some above 2^64); 124 with all under 2^64 | 205 |
| Tangram Extreme | 97.5 | 171 |
| Maltese (quarter turns) | 406 | 538 |
| David's Gear | 63 | 80 |
| 5x5x5 | 237 | 273 |
| 3x3x3 | 59 | 55 |
| Skewby Copter Plus | 636 | 731 |

An estimate adds the rungs up and knows no cancellation, so part of this is not real: the seven rungs of the trained Skewby ladder
add up to 1289 moves, and its solutions take 636. On the Megaminx and the Tangram the difference is in the design: subgroup rungs
move whole faces cheaply, and one rung for four kinds of piece on the Tangram costs less than two. They are kept as they are, since a
rung that no other puzzle has is what these ladders are there to avoid. For the shortest solver of one puzzle its own ladder
is better.

**Training.** The rungs trained so far took 41 minutes in the median and 49 on average (laptop GPU). At that rate the 460 learned
rungs are 310 to 380 hours; 125 of the 460 are of petaminx, teraminx, gigaminx and mf8-sunminx alone. So a pilot first: five types,

| Type | Puzzles of the pilot that have it |
|---|---|
| 12 edges that turn, 2^41 | pg_3x3x3, pg_5x5x5, 3x3-mixup, 3x3-mixup-plus (after a bridge word on the last two) |
| 24 wings, 2^39 and 2^40 | pg_4x4x4, pg_5x5x5, 4x4-mixup |
| 24 centres of 6 colours, 2^52 | pg_4x4x4, pg_5x5x5, 4x4-mixup, 3x3-mixup-plus, lanlan-master-clover-cube, mfjs-meilong-skewb-mixup-1 |
| 8 corners that turn, 2^28 | pg_3x3x3, pg_5x5x5 |

are all there is to learn on those eight puzzles: 21 rungs, about 15 hours. mf8-grilles-2 and limcube-skewby-copter-extreme have only rungs
of these types too and can be kept back to test on.

## 7. What is not known

- **Lengths are estimates**, but for tables of up to about 350,000 states, whose average is looked up. They count the macros
  needed to tell the states apart and to put the wrong pieces right, times their mean cost. A trained network prefers cheap
  macros, and may do better; a poorly trained one will do worse.
- **What "shared" is worth.** The catalogue counts a rung as shared when the pieces and the number of arrangements are the same. The
  macros, the geometry and what is solved before still differ, and many of the puzzles are near relatives. Its table of stricter
  counts says how much is left: 274 of the 460 learned rungs with the same families solved before, 205 of them on another app's
  puzzle.
- **Nothing was trained.** Mixing and size are mostly inside the range that has trained before, which is no guarantee. Outside
  it: the Sunminx (a rung that mixes in 233 actions), Petaminx (107), Teraminx (96), mf8-sun-cube (89), Bagua (61) and Gigaminx (58) in mixing, and the
  tied rungs of geared-mixup (2^103 states) and the Maltese (2^99.5) in size.
- A macro counts as one action for the network but costs up to 100 moves on the puzzles with long loops. Those ladders stay long.
