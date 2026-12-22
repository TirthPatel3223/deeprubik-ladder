# Shared ladders

One kind of ladder for every puzzle of Cube_Modeling: the same families of piece, in the same order, solved by the same rungs. Its
purpose is to train teachers whose tasks are alike, for one network that generalises over puzzles.

    python -m deeprubik collect                                   # every puzzle in one form (data/collection)
    python -m deeprubik shared                                    # design the ladders (data/auto/<puzzle>/shared_r7)
    python -m deeprubik shared --report docs/shared_ladders_catalogue.md
    python -m deeprubik auto <puzzle> --ladder shared             # build and train one

The ladders themselves are listed in [shared_ladders_catalogue.md](shared_ladders_catalogue.md), which the program writes. Nothing
here has been trained: lengths are estimates, completeness is proven.

## Why the old designs could not be shared

`propose_ladder` looks for the best ladder of one puzzle. Two puzzles with the same pieces then come out with different rungs: another
order, other pieces together, a kind split in another way. Every such difference is a new task for a network. The shared designer
turns this round: the rungs are given, and only their macros are searched for.

## 1. One form for every puzzle

`deeprubik/puzzles/collection.py` brings each puzzle to the states of its solved shape, a permutation group on sticker positions with
the centre and normal of every sticker. For a puzzle that changes shape the moves are *loops*, words that leave the solved shape and
come back. They come from the complete shape graph, from a ball of shapes around home, or, where shapes are too many, from a
search on the 3D engine itself (`tools/export/engine/loops.gen.ts` in Cube_Modeling). For the last two it is evidence and not proof
that the loops generate everything the puzzle can do; the file's `report` says how strong it is.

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
matters because the training states are such walks: a 5x5x5 rung that mixed in 151 actions was never learned, the rungs that trained
mixed in 7 to 24, and one in 114. So part of a rung's macros is chosen for the places that the others disturb least, and if the
walks still need more than 40 actions, macros are added that do most to the slowest mode of the walk (an eigenvector of one
sticker's walk over the places). It also made most solutions shorter, by 13% on the 6x6x6.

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

The certificate (`python -m deeprubik certify <puzzle folder>`, `deeprubik/ladder/certify.py`) is a second proof that shares little with the first: the
number of states every rung reaches, multiplied over the rungs, must be exactly the number of states of the puzzle. It is what found
the error with the exchanges in the first version of the proof above.

On 2026-12-22 it agreed on every ladder it finished, 149 of 154. It did not finish, in 10 to 35 minutes, on time-machine, gigaminx,
teraminx and mf8-sunminx, and was not tried on petaminx. Those five rest on the first proof alone. Their groups are cores and
classes, where the proof counts unseen exchanges with the parities; the error was in the direct proof for the other puzzles.

`shared.json` beside each design holds the proof of every rung, and `design.log` the search.

## 5. What is not known

- **Lengths are estimates**, but for tables of up to about 350,000 states, whose average is looked up. They count the macros
  needed to tell the states apart and to put the wrong pieces right, times their mean cost. A trained network prefers cheap
  macros, and may do better; a poorly trained one will do worse.
- **Nothing was trained.** Mixing and size are mostly inside the range that has trained before, which is no guarantee. Outside
  it: the Sunminx (a rung that mixes in 233 actions), Petaminx (107), Teraminx (96), mf8-sun-cube (89), Bagua (61) and Gigaminx (58) in mixing, and the
  tied rungs of geared-mixup (2^103 states) and the Maltese (2^99.5) in size.
- A macro counts as one action for the network but costs up to 100 moves on the puzzles with long loops. Those ladders stay long.
