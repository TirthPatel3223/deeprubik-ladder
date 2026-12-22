# Coverage certificate and legal-state check

> Scripts named here (`scripts/...`) are the ones the measurements were made with. They are in `archive/before_refactor/`;
> `docs/architecture.md` lists the command that replaces each.

`deeprubik/ladder/certify.py`, the commands `certify` and `solve --state`. Added 2026-12-16.

## The question

Does the ladder (its rungs, their actions and bridge words) cover every legal state of the puzzle? The acceptance
test solves 100 random states, so a gap holding less than ~3% of the states can pass it unseen. The certificate
answers the question exactly, from the move tables, in under a minute on the Maltese and the Skewby.

## What is proven

Rung i is **handed** the states X_i in which rungs 0 .. i-1 are at their goal; it **reaches** the states O_i its
actions generate from its goal. Every action is checked to keep the earlier rungs at their goal, so O_i ⊆ X_i, and

    prod |O_i|  <=  prod |X_i|  =  |G| / |C|  <=  |G| / |K|

where G is the puzzle's labelled group, C the colour-preserving labellings (look-alike pieces exchanged) and K a
subgroup of C found by search. All four quantities are exact integers (Schreier-Sims, plus an orbit-stabiliser chain
for |O_i| that counts look-alike exchanges exactly). **If the two ends are equal, every rung reaches every state it can
be handed**, and |G| / |K| is the number of visible states. A separate slot-by-slot check proves that "every feature at
its goal" means "solved".

If the ends differ, the certificate measures each X_i (|S_i| / |S_(i+1)|, S_i the states with rungs 0 .. i-1 solved) and
searches for a **witness**: a state the earlier rungs can leave that rung i's actions cannot reach. A witness proves a
gap on its own.

Bridge words count when the Bridger is guaranteed to find one for every state (its words of ≤ 3 bridges meet every
coset of the actions' group, or every orbit when that group is normal: a twist sum, a parity).

**Not proven:** that a learned rung's network and search *find* the path that exists, or in time. That is what the
acceptance test measures. Coverage gaps (more training cannot help) and search failures (more training can) are now
separate questions.

## Results

| Ladder | Rungs | Visible states | Verdict | Time |
|---|---|---|---|---|
| Maltese `auto_r7` | 4 (1 table, 3 learned) | 10^58.654 | COMPLETE | 30 s |
| Skewby Copter Plus home `auto_r4_cap64_local` | 7 learned | 10^94.261 | COMPLETE | 25 s |
| Skewby Copter Plus home `auto_r4_cap64` (no counter) | 7 learned | 10^94.261 | GAP: rung 6, 3 cosets, 66.67% unreachable, witness | 118 s |

The `auto_r4_cap64` gap is the corner twist sum found the hard way on 2026-12-15 (rung 6 stuck at a third of its
states). In `auto_r4_cap64_local` the counter on rung 1 moved exactly that factor 3 (log10 3 = 0.477) from rung 6 to
rung 1 (rung 1: 15.511 → 15.989; rung 6: 8.422 → 7.945), where the actions reach it.

    python -m deeprubik certify data/auto/maltese/auto_r7
    python -m deeprubik certify data/auto/skewby_copter_plus_home/auto_r4_cap64_local

The report goes to `certificate.json` next to the ladder file. A bandaged puzzle's certificate covers its home-shape
ladder; its shape stage reaches every shape by construction (breadth-first search, deeprubik/algebra/groupoid.py).

## Parity

In this pipeline a "parity error" is a rung whose actions reach only some cosets of what it is handed, like
3x3x3 moves after a 4x4x4 reduction. The certificate reports it as GAP with the number of cosets (2 for a parity,
3 for a twist sum mod 3) and a witness state. It is fixed by bridge words (deeprubik/ladder/reach.py), a counter label on an
earlier rung (deeprubik/ladder/label.py), or a rung that solves the parity itself (subgroup-chain rungs). Running the certificate
after `python -m deeprubik auto --design build` finds such a gap before any training time is spent.

## Legal input states

`StateCheck` (deeprubik/ladder/certify.py) decides whether a visible state is reachable from the solved one: a backtracking sift
through a stabiliser chain of G, pruned by points the rest of the element cannot move and by colour counts per orbit.
`python -m deeprubik solve --state` runs it before solving. Measured: random scrambles of the Maltese and the Skewby are
confirmed in milliseconds; a single twisted Maltese corner is refuted at once; single Skewby corner twists are legal
(that puzzle allows any twist sum); every "legal" answer comes with a labelling that is checked to show the state.
**Limitation:** a state that is illegal only by a parity among look-alike pieces (e.g. two Skewby centres of different
colours exchanged) can need an exhaustive search; within the budget it is reported as undecided, never guessed.
