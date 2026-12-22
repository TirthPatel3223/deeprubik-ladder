# Search-based training targets for the rung teachers (LHBL)

> Scripts named here (`scripts/...`) are the ones the measurements were made with. They are in `archive/before_refactor/`;
> `docs/architecture.md` lists the command that replaces each.

Built 2026-12-07. `deeprubik/pathfinding/limited_horizon.py`, the levers `one`, `lhbl` and `search1` of `updater.davi`.

## What it does

A rung network is trained by value iteration. Until now (`target_mode="one_step"`, still the default) a state's
target is the best of one action: `min over a of cost(a) + h(s . a)`.

With `target_mode="lhbl"` (limited-horizon Bellman-based learning, [Hadar, Agostinelli and Shperberg,
arXiv 2511.10264](https://arxiv.org/abs/2511.10264); also in DeepXube):

1. From each walk state, a best-first search expands up to `search_expansions` nodes (20), ordered by
   `search_weight * g + h` (0.3; 0 is greedy best-first, 1 is A*), and stops when the goal is next.
2. Every expanded node is a training state. Its target is the cheapest `cost to a frontier node + h(that node)`
   through the search graph, 0 at the goal. An expanded node no longer counts with its own `h`.
3. `search_share` (0.2) of an update's states come from searches; the rest are walk states with one-step targets.

`target_mode="search_one_step"` uses the same states with one-step targets (the paper's ablation, LHBLS).

The searches run together on the GPU, one expansion per search and step. A training state costs about the same
number of network evaluations as before, because every expanded node is one. In the same time the searched modes
did 8-22% fewer updates.

DeepCubeA itself uses one-step targets and searches only when solving; the search in training is the later
LHBL / DeepXube addition.

## How to use it

    # compare the modes on one rung, beside the ladder's own network
    python -m deeprubik train rung data/auto/davids_gear_cube/auto_r7 2 --up one --tag one --rounds 30min
    python -m deeprubik train rung data/auto/davids_gear_cube/auto_r7 2 --up lhbl --tag lhbl --rounds 30min

    # use the result, if it is better on other states
    python -m deeprubik install rung data/auto/davids_gear_cube/auto_r7 2 data/rungs/davids_gear/auto_r7/lhbl.pt

    # a new ladder's rungs
    python -m deeprubik auto tangram_extreme --up lhbl

The search modes raise values even where solutions get no shorter, so judge them by solution cost, not by
values/cost, as `install rung` does.

A replaced rung changes the ladder's fingerprint, so the teacher's
50-state test must be run again before a student trains on it.

## Measured

All with the defaults above, small test runs, one seed each (`scripts/compare_targets.py`).

| Rung | Training per mode | Mode | Value - true distance (uniform / deepest quarter) | Search |
|---|---|---|---|---|
| Maltese `gear_rot`: 8.4 M cosets, 669 macros, mean distance 48.8; new 256x2 network, 50,000 states per update | 3 min | one_step | -8.89 / -14.33 | +229.9 moves over optimal |
| | | lhbl | +2.52 / +1.99 | +1.9 |
| | | search_one_step | +2.06 / +1.56 | +1.3 |
| Maltese `corners`: 3.7 M cosets, 6 moves, mean distance 10.7; new 256x2 network | 1.5 min | one_step | -0.15 / -0.70 | optimal |
| | | lhbl | +0.40 / -0.18 | optimal |
| | | search_one_step | +0.22 / -0.34 | optimal |

| 3x3x3 rung 0, continuing the teacher's network | 2 min | Values / solution cost | Mean solution cost (32 states, beam 1,024) |
|---|---|---|---|
| | one_step | 0.81 | 10.7 |
| | lhbl | 0.91 | 10.6 |
| | search_one_step | 0.88 | 10.7 |

- Where one-step training underestimates (the long rung with many actions), training on search states fixes it, and
  the search goes from useless to near optimal. One-step values there kept falling with training (-0.1, -7.1, -8.9 at
  1, 2 and 3 min). The likely reason is that a minimum over 669 noisy estimates runs low; that was not tested.
- The multi-step backup added nothing measurable over one-step targets on the same search states. The paper found
  the same on the Rubik's Cube. The gain here comes mostly from which states are trained on.
- Where one-step training already works (corners, 3x3x3 rung 0), solutions do not change. Values shift up a little.
- No real teacher has been retrained. These runs are minutes long, on small networks; `gear_rot` and `corners` are
  exact-table rungs in the real teacher. The learned rungs with many macros and low values/cost (David's Gear
  `orbit2_full`, 164 macros, 0.69; Maltese `gear_col`, 376, 0.61) are where the `gear_rot` result would matter, but
  it has not been shown there. The David's Gear and Tangram `large` paths were only checked to run end to end.

### Two things that went wrong first

- **Searches that did not stop at the goal** spent their remaining expansions around it. The training states ended
  4.2 moves from the goal on average (8.5 for ordinary walk states) and values ran 2.1 moves too high on `corners`.
- **Search states only** (`search_share=1`) still ran high after that was fixed: +2.26 on `corners` after one minute,
  against +1.45 at 0.5 and +0.19 at 0.1 (50 expansions). The likely reason is that a search picks the states the
  network values low, so those get corrected upward while states valued too high are rarely trained. Hence the walk
  states that stay in the mix.

On `gear_rot` a share of 1 and of 0.2 searched equally well (+2.17 moves over optimal at 3 min, 20 expansions).
Training only the start state of each search (all targets searched, states unchanged, 10 expansions, a fifth of the
states per update because each costs ten times as much) was weaker there: -2.06 / -4.49 and +24.7 moves. These two
comparisons used a one-off script and are not an option in the code.

## What this does not fix

Two gaps look like "underestimating" in the generalized network. This feature addresses the first.

1. **Teacher below the real cost.** On David's Gear the teacher values a scramble at about 46 and its own solutions
   are 77 moves on average. Those are upper bounds, so part of the difference is the search's detour. Better rung
   values raise `h_k` and, through it, the later rungs' means in `V_T = h_k + sum of the later means`
   (`deeprubik/whole/ladder_teacher.py`). The means themselves are added when the teacher labels states, not during rung
   training, and that is unchanged.
2. **Student below its teacher.** On the student's failed searches, its value at its most promising state is far
   below the teacher's value of that state (`data/universal/multi/pilot_384x6_*_rungs.json`):

   | Network, rung | Student | Teacher |
   |---|---|---|
   | pilot_384x6_steer, David's Gear `orbit2_full` | 5.5 | 22.1 |
   | pilot_384x6_logmix, Tangram Extreme `large` | 28.6 | 44.8 |
   | pilot_384x6_logmix, Tangram Extreme `small` | 9.0 | 18.6 |

   These are the states where the student's search rated lowest, so they overstate its typical error, but they are
   the states that lead its search astray. A better teacher does not close this.

   By default those states are not in the student's training pools (walks and the teacher's searches).
   `scripts/distil_multi.py --search-pool both` adds them: every round the **student** searches fresh scrambles and
   the teacher labels the states its search keeps (the script's docstring). Mean student value minus teacher value
   for the pilot_384x6_logmix network, two rounds of fresh scrambles:

   | States | David's Gear `orbit2_full` | Tangram Extreme `large` |
   |---|---|---|
   | Random walks | -0.3 | -1.1 |
   | Kept by its own search (beam 64) | -5.5 to -6.9 | -5.1 to -5.5 |

   A search keeps what it rates low, so part of the second row is selection. No network has been trained with the
   option beyond a short mechanics check with a tiny one, so its effect on solving is not known.
