# Python domain files for the cuboids and mixup puzzles (2026-12-21)

`deeprubik/puzzles/domains/` holds 89 puzzles as DeepCubeA-style environments: the 68 cuboids, the 13 WitEden / Oskar Mixups, the
5 MF8 Son-Mums and the 3 MFJS Skewb Mixups. There is no shape graph. A move is legal when the puzzle's rule says so,
and the rule is a check on the state. The Geared Mixup and Carl's two Bubbloids never block a move, so they stay on the
existing `--engine` import, which is complete for them.

```python
from deeprubik.puzzles.domains import get_domain
env = get_domain("cuboid-4x4x5-crazybad")
states, depth = env.generate_states(10_000, (0, 100))   # random legal scrambles
ok = env.legal(states)                                  # (B, moves)
kids, cost, ok = env.expand(states)                     # a blocked child costs infinity
env.is_solved(states); env.state_to_nnet_input(states)  # colours per position, to be one-hot encoded
```

## The rules

| Rule | Puzzles | A layer turns if |
|---|---|---|
| `Domino` | 20 cuboids | always (90 degrees on square faces, otherwise 180) |
| `Extended` | 11 cuboids | no piece crosses its cut |
| `Tower` | 31 cuboids | it is a core layer; or it is a cap layer that is complete with nothing sticking out |
| `Brick` | 6 cuboids | the cells round its axle are filled, the layer hangs together, and so does the puzzle after the turn |
| `Mixup` | 18 mixups | no piece crosses its cuts |
| `SkewbMixup` | 3 | no piece crosses its cut and no other corner is skewed; a circle needs its corner skewed |

The pieces, stickers and cuts are data from the 3D models (`deeprubik/puzzles/domains/data/`), written by Cube_Modeling's
`tools/export/domain/domain.gen.ts` in a few seconds. A new cuboid or mixup needs an export, and new Python only if it
brings a new rule.

## Verified against the 3D models' engines

- 4.2 million verdicts on random walks over all 89 puzzles, 0 different; every sticker ends in the right place.
- Searching shapes with the domain finds the 2,187 shapes of the 2x2x4 and 2x2x6 that the shape graph lists.
- `python -m pytest tests/test_domains.py` (105 tests, half a minute).

The domains are as right as the 3D models: a rule the model has wrong is wrong here too.

## Speed (NumPy, one process, batches of 10,000)

| Puzzle | Legality, states/s | Children/s | 10,000 scrambles of 0-100 moves |
|---|---|---|---|
| 3x3 Mixup | 8.9 M | 27 M | 0.15 s |
| CrazyBad 4x4x5 | 3.2 M | 10 M | 0.42 s |
| 3x3x9 | 1.5 M | 5.7 M | 0.65 s |
| 3x3x17 I | 0.5 M | 3.0 M | 1.5 s |
| 5x5x3 (slowest rule) | 0.3 M | 6.7 M | 6.3 s |

Each fact a rule needs concerns one piece in one pose, so it is worked out once and stored as a bit; a check is a table
lookup and an OR over the pieces. `Brick` needs a flood fill, done on 64 states per operation and remembered per shape.

## Plan: from domain to solver

1. **Done.** The domains, and `davi_env.py`, which lets `deeprubik/sim/blocked_env.py` train on any of them (smoke-tested only).
2. **Home puzzle without a shape graph.** Generalise `deeprubik/puzzles/skewby/home.py` to take any domain: a small ball of
   shapes round the solved one gives the loops, the loops give an ordinary permutation puzzle, and the command `auto`
   designs its ladder as it does today. Check the group orders against `docs/cuboids.md` section 3.2.
3. **Shape rung.** Masked DAVI with `goal="shape"`. First runs, short: 3x3x5 (tower), CrazyBad 4x4x5 (six solved
   orientations), 3x3 Mixup. Go on to the rest only if these reach the solved shape reliably.
4. **Join and test.** Shape rung, then ladder, then a replay of the whole solution on the domain with every move checked.
5. **The other puzzles**, by rule: towers, extended, bricks, then mixups. The 20 dominoes and the 3D Cross never change
   shape and can skip steps 2 and 3.

Open question for step 2: puzzles that can be solved in several orientations (`goal_states` has more than one row)
need one orientation chosen first; that canonicalisation is not built.
