# Training on the states the network's own search sees (2026-12-08)

> Scripts named here (`scripts/...`) are the ones the measurements were made with. They are in `archive/before_refactor/`;
> `docs/architecture.md` lists the command that replaces each.

The multi-puzzle student (pilot 2, 16.8 M) labels the teacher's positions well but gets lost in its own searches,
mostly on David's Gear. This note measures why, and sets out the next step. Everything below is on
`data/universal/multi/pilot_384x6_qcontrol.pt` (50,483 steps), searched as it is meant to be used: the **fast
search**, where the Q head shortlists 2 x 1,024 children and V cuts them to a beam of 1,024 (`phased_beam_search`,
`rerank` 2, rung keys). Scripts and results: `data/universal/multi/qcontrol_frontier_gap.{py,json}` and
`qcontrol_blame.{py,json}`.

## 1. What goes wrong

### Swapping one part of the search for the teacher

The 8 screen scrambles of David's Gear (seed 1); search cost per scramble.

| Search | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Mean |
|---|---|---|---|---|---|---|---|---|---|
| Teacher | 78 | 120 | 66 | 73 | 74 | 109 | 69 | 67 | 82.0 |
| Student: Q shortlist, V cuts (as tested) | 395 | 458 | 66 | 419 | 64 | 98 | 84 | 67 | 194 |
| Student Q shortlist, **teacher** V cuts | 196 | 172 | 65 | 110 | 64 | 75 | 74 | 67 | 104 |
| **Teacher** shortlist, student V cuts | 78 | 78 | 65 | 73 | 66 | 100 | 64 | 65 | **73.6** |
| **Teacher's level** per parent + student Q's sibling differences, student V cuts | 128 | 81 | 110 | 103 | 77 | 105 | 145 | 67 | 102 |
| Student V on every child, no Q (400 s) | 111 | fail | 104 | 101 | | | | | |
| Q shortlist x8 (rerank 8) | 96 | 581 | 65 | 213 | 98 | 91 | 87 | 67 | 162 |
| Q's best 2 children per parent | 136 | 155 | 141 | 125 | 179 | 115 | 173 | 137 | 145 |

- **Given good candidates, the student's V is as good as the teacher** (73.6 against 82.0).
- **Without a good shortlist it is not.** V on every child is +40-60% and fails scramble 1. It overrates some of the
  bad children of its own beam's states, and out of 164 x 1,024 children it finds them.
- **The lost searches come from the shortlist's level per parent.** The Q head scores a child as
  `c(a) + H(child) + r(parent) + A(parent, a)` (`deeprubik/tokens/net.py`). Every child carries its parent's residual
  r(parent) in full, and the beam keeps exactly the parents whose value is most underestimated. With the teacher's
  level per parent the lost searches go (458 -> 81, 419 -> 103).
- **The rest, about +25%, is the Q head's ranking among siblings.** It is a one-hidden-layer MLP (about 70k
  parameters) reading only the parent (`dec_layers` 0). Its held-out recall@8 on `orbit2_full` is 0.20, and its
  regret (3.8) is worse than always taking the cheapest macro (3.2).

On the 64 scrambles of the last A/B (`qsearch_ab.json`), the same network solved 59/64. 34 of 64 were unsolved or
more than twice the teacher's length; the mean was 175.5 against 75.6.

### Where the student's values are wrong

Student V minus teacher V_T on David's Gear's last rung (`orbit2_full`), on three sets of states from the same
searches:

| States | Teacher's search | Student's search |
|---|---|---|
| Random children of the kept states (no selection: the region the search is in) | +0.90 (sd 2.52) | **-2.46 (sd 4.13)** |
| Children the Q head shortlisted | +0.63 (sd 2.58) | -3.45 (sd 4.50) |
| Kept states | +2.73 (sd 2.50) | -4.28 (sd 4.62) |
| How much of a kept state's error its random children inherit (slope / correlation) | 0.20 / 0.36 | **0.60 / 0.86** |

- In the region its own search goes to, the student is too optimistic before any selection, and its errors are
  1.6 times as spread out as in the teacher's region. Those errors are smooth over the region (correlation 0.86),
  so training on the region can correct them; independent noise per state could not be corrected that way.
- Beam selection then adds about -2 more. "More Test-Time Compute Can Hurt" (2026) puts this bias at about
  sigma x sqrt(2 log n) for n candidates and scorer noise sigma, so it grows with the noise sigma. Lowering sigma
  on the search's own region is the lever.
- **The teacher's labels there are right.** From the student's 6 most underestimated kept states (student V 9-18),
  the teacher said 33-36, and its own search took 45-99 moves.
- Tangram Extreme is mild (-0.4 / -0.5 in the region; its fast search is within 3% of the teacher). On the 3x3x3,
  the long searches (84, 88, 103 against 46-50) are in the first rung, `orbit0_full`: region -1.15 (sd 1.43)
  against the teacher's +0.24, where the teacher's values in that region spread only 1.0.

## 2. Why the self-search A/B of 2026-12-07 did not show this

It was the right idea at a small fraction of the needed dose:

| | The A/B's treatment | Needed |
|---|---|---|
| David's Gear searches | 14 in 2 h (1-2 per round, 15 s, mostly unfinished) | 25-40 per round |
| Data kept | each round's states replaced the last round's | all rounds aggregated (DAgger) |
| States | the kept beam only | the kept beam, the shortlist and unselected children |
| Share of David's Gear's draws | 20% | about 50% |
| Measured | held-out regret, final searches | the gap in the search's own region, every round |

## 3. The next step: on-policy distillation from a replay buffer

This is DeepCubeA's and DeepXube's recipe applied to distillation. The fast search (Q shortlist, V cut, the search
we deploy) runs on fresh scrambles during training. The teacher labels the states it keeps and scores. Both heads
train on them, aggregated over rounds.

**Actor**, every round (10 training minutes), for the puzzles that lose length (David's Gear, Tangram Extreme,
3x3x3, Helicopter):
- the fast search at the test width (1,024, rerank 2) on fresh scrambles, until the puzzle's budget is spent:
  David's Gear 120 s, Tangram 45 s, 3x3x3 and Helicopter 30 s;
- each search capped at 8 s (about 50 steps on David's Gear), so one lost search cannot use the whole budget;
- at every step, 64 random kept states, 64 random shortlisted children and 64 random unselected children of kept
  states;
- the teacher's V_T for every recorded state, and Q_T for every action of the recorded parents (the teacher is
  tables and small networks: seconds per round).

**Replay buffer:** per puzzle, a first-in-first-out buffer of about 500,000 labelled states, roughly the last 4-5
rounds. It is kept on the CPU, with 200,000 sampled to the GPU each round, and its states are saved in
`<tag>.resume.pt` (relabelled on resume).

**Training:**
- For those puzzles, half the pool draws come from the buffer once it holds 50,000 states; the other half are
  walks and teacher-search states as now (they keep coverage, and keep values from drifting up, `docs/lhbl.md`).
- V: unchanged (Huber on r, half states and half children).
- Q head: unchanged targets (Q_T of every action), on the buffer's parents as well. Its absolute term goes from 0.5
  to 1.0, because the shortlist compares children across parents.

**Measured every round**, on that round's new searches before training on them: the share of searches stopped by
the cap; the last rung's region gap, spread and parent-to-child correlation (now -2.5, 4.1, 0.86 on David's Gear);
the Q head's regret on the new beam states.

**Run:** from a copy of `pilot_384x6_qcontrol.pt`, the control's command plus the new options. 3 h of training, the
searches counting as training time, pausable. Stop at 90 min if David's Gear's region gap has not moved toward 0.
Evaluate with `data/universal/queue_multi/qsearch_eval.py`: 64 David's Gear scrambles, 32 of the others, fast
search.

**Pass mark** (set before the run), against the control on the same scrambles:
- David's Gear: at least 62/64 solved, at most 8/64 unsolved or over twice the teacher's length (control 34/64),
  and a mean of at most 110 (control 175.5, teacher 75.6);
- Tangram, 3x3x3, Helicopter: no fewer solved, mean at most 3% above the control;
- mechanism: David's Gear's region gap in the last rung at -1.0 or above (now -2.5).

What to expect: the teacher's-level test is the ceiling for this step, about +25% over the teacher with no lost
searches. Fixing the values cannot fix the Q head's ranking among siblings.

**Step 2, only after step 1 passes:** the Q head's ranking among siblings. The action decoder is already built
(group 3, `dec_layers` 2, `d_dec` 96; 0.6x the Q head's throughput on the Tangram). It would train on the same
buffer, with the new decoder tensors initialised fresh on the step-1 network. Its ceiling is the teacher's
shortlist result, at the teacher's length.

Not chosen:
- Learning the Q head from its own bootstrapped targets: Gate B was unstable from scratch, and the teacher's labels
  are right where the student is wrong.
- A wider shortlist: rerank 8 was mixed (96 and 581).
- Restricting the shortlist per parent: 145 mean.
- A beam-level ranking loss (Wiseman and Rush 2016; Chrestien et al. 2023): kept for later, if a margin is left
  between the student's shortlist and the teacher's.

## 4. Built, and the overnight run (2026-12-08)

**Built:**
- `scripts/distil_multi.py --search-pool frontier`, with these options: `--student-start`, `--student-puzzles`,
  `--student-budget`, `--student-search-seconds`, `--student-per-step`, `--own-buffer`, `--own-pool`, `--own-min`.
  The buffer is saved in `<tag>.resume.pt`.
- `--q-abs-weight`, and `--screen-search q`: screens run the fast search.
- `core.distill.frontier_states` (now `deeprubik/tokens/distil/states.py`).
- Tests: 5 new in `tests/test_distil_multi.py` (17 pass).
- A smoke run, paused and resumed, keeps its buffer.
- A trial at full size peaked at 9.4 of 12.2 GB of GPU memory. One round's searches took 130 s and labelling the
  buffer took 90 s, so rounds are 15 min: about 24% of the clock.

**The run differs from §3's plan at the user's request.** It starts **from scratch**: V and the Q head are trained
together from random weights, rather than from a copy of the control network. It is `pilot_384x6_frontier`:
- `scripts/runs/frontier_overnight.cmd`, with output in `data/universal/queue_multi/20_pilot_384x6_frontier.out`;
- the pilot's 8 puzzles, 384x6, fixed shares by rung size (`--mix quota --steer bits`), `--q-weight 1`,
  `--q-abs-weight 1`;
- learning rate 2.5e-4 after 1,000 warm-up steps, then cosine decay to 5% over 480 training minutes;
- frontier searches from minute 60 for David's Gear (60 s), Tangram (30 s), 3x3x3 (15 s) and Helicopter (15 s), at
  most 8 s each, at width 1,024 with rerank 2;
- buffer 500,000 states per puzzle, 100,000 a round, half of those puzzles' draws.

Then, if training finishes, `qsearch_eval.py` searches the new network on the 64 / 32 scrambles. Its results go
into `data/universal/multi/frontier_eval.json`, which already holds the teacher's and the control's.
- Pause: `data/universal/multi/pilot_384x6_frontier.pause`.
- Resume: run the `.cmd` again.

**Step speed fix (2026-12-08 23:30, at the user's request; the run was paused at step 2,767 and resumed).** The GPU
was about 60% busy. With the Q head trained, one optimizer step made the CPU wait for the GPU 166 times
(`torch.cuda.set_sync_debug_mode`).
- The Q loss's per-phase row lookups and a cost mean read back each time: 59 waits.
- The V loss's per-phase random children and boolean-mask copies: 66.
- The ladder teacher's per-phase rows and its miss counter: 28.

Now:
- rows are drawn on the host (`rows_host`), with each row's phase kept on the host (`pool["row_phase"]`);
- indices go to the GPU from pinned memory without waiting (`to_dev`);
- a batch of up to 65,536 states is valued on every rung by the ladder teacher, which keeps each state's own rung
  (`LadderTeacher.SELECT_ALL`);
- the teachers count misses on the GPU.

Labels and losses are unchanged (tests: the two teacher paths agree, and the loss's targets are the teacher's). Only
the random streams differ. Result: 0.2 waits per step, and 591 -> 505 ms per step on a fixed benchmark (scratchpad
`step_profile.py`). In the run itself, steps 3,000 -> 3,500 (no pool labelling in between) took 3.7 min, 0.44 s a step, against 4.8 min per 500 steps (0.58 s) before the fix: 23% faster. The GPU is still about 75% busy on average (samples swing between 35% and 96%): the CPU now spends its time launching the step's many small
operations. Eight micro-batches a step, four of them tiny, and the Q head's loss add operations that the V-only runs
did not have. Closing that gap would take CUDA graphs or fewer, larger operations; not done.

The comparison with the control is not at equal training. The control continued from earlier networks for
50,483 steps; after the speed fix this run is expected to reach about 45,000-50,000 steps (before it, 35,000-40,000), because the searches and their labelling
take part of its clock. The rounds' own measures show the mechanism whatever the final numbers.

### Result (2026-12-09 07:40): FAIL on David's Gear length; the mechanism passed

The run ended normally: 45,841 steps in 480 training minutes, with no crash and no restart after the speed fix.
The control had 50,483 steps (the logmix lineage, from scratch, cosine over 900 min, so its learning rate had not
annealed at minute 448; this run's had). Fast search (Q head shortlists, width 1,024, rerank 2), same seed-1
scrambles as the control (`data/universal/multi/frontier_eval.json`):

| | teacher | control | frontier | mark |
|---|---|---|---|---|
| David's Gear solved | 64/64 | 59/64 | **63/64** | >= 62 (pass) |
| unsolved or over 2x the teacher | | 34/64 | **28/64** | <= 8 (FAIL) |
| mean length | 75.6 | 175.5 | **155.8** | <= 110 (FAIL) |
| median length | 70 | 130 | 128 | |
| s per state | 1.5 | 8.2 | 6.2 | |
| Tangram (32) | 87.5 | 89.8 | 88.3 (-1.6% paired) | pass |
| 3x3x3 (32) | 48.3 | 58.3 | 54.4 (-6.7% paired, 1.7 SE) | pass |
| Helicopter (32) | 48.0 | 52.4 | 51.7 (-1.3% paired) | pass |

All three other puzzles solved 32/32 in both. David's Gear, paired on the 59 both solved: -24.1 +- 16.3 moves
(-13.7%, 1.5 SE, not significant); still 2.0x the teacher. Lost searches fell from 5 to 1.

**Mechanism** (`frontier_gap_dg.json`, 8 seed-1 scrambles, same script as the control's
`qcontrol_frontier_gap_dg.json`), V minus the teacher in `orbit2_full`:

| | control | frontier |
|---|---|---|
| neighbourhood (random children of kept states) | -2.46 (sd 4.13) | **-0.03** (sd 3.07): mark >= -1.0, pass |
| shortlist V cuts | -3.45 | -0.76 |
| kept beam | -4.28 | -1.32 |
| parent -> child slope / corr | 0.60 / 0.86 | 0.53 / 0.71 |

So the replay buffer did what it was built for: the student's values in its own search region are now right on
average, and the beam's underestimate fell by two thirds. The rounds' own logs show the same, from -3.8 (free, first
round) to about -1 at the end. But the solutions did not get much shorter. What is left is not the region's mean:
the per-state spread (sd about 3) still lets the beam keep the states V underestimates most. The six worst kept
states have V 12-22 where the teacher says 32-39 (and the teacher's own search needs 46-68 from them). The oracle swap
on this network (below) says which half of the fast search now loses the length.

**Oracle swap on this network** (`frontier_blame.json`, same 8 scrambles and script as `qcontrol_blame.json`; mean
moves, all 8 solved in every row; the teacher's own search 82.0):

| | control | frontier |
|---|---|---|
| student Q shortlists, student V cuts (as deployed) | 206.4 | 151.4 |
| student Q shortlists, **teacher's** V cuts | 102.9 | 126.4 |
| **teacher** values every child to shortlist, student V cuts | 73.6 | **68.6** |

The student's V is now good enough: given the teacher's shortlist it finds shorter solutions than the teacher's own
search. With the student's Q shortlist even the teacher's V cannot recover (126 moves): the good children are not in
the shortlist. So the remaining length on David's Gear is the Q head's proposals, which is step 2 (§3): the Q head's
ranking among siblings. Per-parent quotas were already tried at search time on the control (`Qpp2Vs`, 145 moves) and
did not help, so this needs a better action ranker, not a different shortlist rule. Step 1 did not pass its length
mark, so step 2 is not started; it is the user's decision.

## 5. Step 2: the action decoder (2026-12-09, user-approved)

The oracle swap above puts what is left on the Q head's proposals, so the user approved step 2 on 2026-12-09.
`pilot_384x6_decoder` (`scripts/runs/decoder_step2.cmd`, output `data/universal/queue_multi/21_pilot_384x6_decoder.out`):
- from `pilot_384x6_frontier.pt`, with the action decoder (`--dec-layers 2 --d-dec 96 --dec-heads 4`, 18.3 M
  parameters) in place of the MLP advantage head. Every trained tensor loads; the 41 new ones start fresh, and
  A(s,a) starts at 0 (`init_from`: `a_out` is not carried over when the head changes form);
- the overnight run's replay buffers (500,000 / 475,710 / 500,000 / 417,576 states) and the teacher's search states
  carry over (`--init-buffer`), so the diagnostics compare with the overnight run's;
- 120 training minutes; learning rate 1e-4 for the trained tensors and 2.5x for the new ones (`--new-lr-mult`,
  `param_groups`), 500 warm-up steps, cosine to 5%; V and Q trained together as before (`--q-weight 1
  --q-abs-weight 1`);
- own searches from training minute 15 (the decoder starts at A = 0), same budgets and buffer settings as overnight;
- then `qsearch_eval.py` adds `decoder` to `frontier_eval.json`, and the oracle swap and gap measures run again
  (`decoder_blame.json`, `decoder_gap_dg.json`).

Trial (6 min, scratchpad): peak GPU memory 7.5 GB; about 0.67 s a step against 0.44 without the decoder (the
680-action `orbit0_full` phase of David's Gear is the decoder's worst case), so about 8,500 steps in 120 minutes.
New tests: `test_init_with_a_new_decoder`, `test_decoder_q_head_trains`.

**Pass mark** (set before the run), fast search at width 1,024 and rerank 2 on the same scrambles:
- David's Gear: at least 62/64 solved, at most 8/64 unsolved or over twice the teacher's length, mean at most 110
  (frontier 155.8, teacher 75.6), as for step 1;
- Tangram, 3x3x3, Helicopter: no fewer solved, mean at most 3% above the frontier network's (88.3 / 54.4 / 51.7);
- mechanism: on the 8 oracle-swap scrambles, the student's shortlist cut by the teacher's V at most 95 moves
  (frontier 126.4, teacher's own search 82.0, teacher's shortlist with student V 68.6);
- reported, not marked: David's Gear seconds per state (frontier 6.2, control 8.2, teacher 1.5).

Not an equal-training comparison: this network gets 120 more minutes than the frontier network. If it passes, a
120-minute continuation with the MLP head would separate the decoder from the extra training.

### Result (2026-12-09 11:40): FAIL; the decoder ranks no better than the MLP head

Training ended normally: 8,206 steps in 120 minutes (0.7 s a step). Fast search on the same scrambles
(`frontier_eval.json`, entry `decoder`):

| | teacher | frontier | decoder | mark |
|---|---|---|---|---|
| David's Gear solved | 64/64 | 63/64 | 61/64 | >= 62 (FAIL) |
| unsolved or over 2x the teacher | 0 | 28/64 | 26/64 | <= 8 (FAIL) |
| mean / median length | 75.6 / 70 | 155.8 / 128 | 151.1 / 115 | mean <= 110 (FAIL) |
| within 1.5x the teacher | | 21/64 | 29/64 | |
| s per state | 1.5 | 6.2 | 8.5 | |
| Tangram | 87.5 | 88.3 | 88.9 (+0.6% paired) | pass |
| 3x3x3 | 48.3 | 54.4 | 56.4 (+3.7% +- 5.1%) | FAIL by 0.7 pt, within noise |
| Helicopter | 48.0 | 51.7 | 50.2 (-2.9% paired) | pass |

David's Gear paired on the 61 both solved: -5.8 +- 13.8 moves (-3.7%, not significant). More solutions are near the
teacher's length (29 against 21 within 1.5x), but 3 searches were lost against 1, and every search is slower
(the decoder: 8.5 s a state against 6.2; 1.4-1.8x on every puzzle).

**Mechanism: FAIL.** Oracle swap on the same 8 scrambles (`decoder_blame.json`):

| | frontier | decoder |
|---|---|---|
| student Q shortlists, student V cuts | 151.4 (8/8) | 109.7 (7/8) |
| student Q shortlists, teacher's V cuts | 126.4 | **153.9** (mark <= 95) |
| teacher shortlists, student V cuts | 68.6 | 66.5 |

The decoder's shortlist is no better than the MLP head's. In every 20-minute diagnostic from minute 20 on, the
decoder's David's Gear regret matched the MLP head's final values (`orbit0_full` 0.99-1.07 against 1.06;
`orbit2_full` 3.28-3.52 against 3.28), and Tangram's likewise; so the head's form is not what limits the
ranking, and more training at this rate would not be expected to change it. The gap script's search region
(`decoder_gap_dg.json`) is dominated by its one lost search (200 steps, neighbourhood gap -8.85; the other seven
-2.5 to +0.4).

**Which part of the shortlist** (`*_blame.json`, mean moves on the 8 scrambles; QtlVs: the teacher's value of
each parent as its level, the student's Q for the differences between its children):

| | control | frontier | decoder |
|---|---|---|---|
| teacher shortlists, student V cuts | 73.6 | 68.6 | 66.5 |
| teacher's parent level + student's sibling differences, student V cuts | 102.0 | 102.1 | 123.9 |
| the same, teacher's V cuts | 98.8 | 122.9 | 98.0 |
| student Q shortlists, teacher's V cuts | 102.9 | 126.4 | 153.9 |

With the parent's level made exact, the student's ranking of a parent's children still costs about +35 moves
(+50%) on all three networks, with either head. So what is left is the ranking among siblings in David's Gear,
and neither on-policy data (frontier) nor the decoder moved it. V has the same weakness there: its one-step regret
in `orbit2_full` (3.4-3.6 moves) equals the Q heads'. V works only as the second cut, choosing among children
that are already good.

**A wider shortlist works now** (`frontier_blame.json`, `qcontrol_blame.json`; the same 8 scrambles; the teacher's
own search 82.0):

| | control | frontier |
|---|---|---|
| Q shortlists 2 x 1,024, V cuts (deployed) | 206.4 | 151.4 (5.5 s a search) |
| Q shortlists 8 x 1,024, V cuts | 162.2 (one search 581) | **86.9** (8/8, worst 120; 8.2 s) |
| V on every child | 105.3 (3/4) | 100.5 (8/8; 155 s) |

On the control network a wider shortlist did not help: its V was wrong in its own search region, so more
candidates gave V more chances to pick a wrong one. On the frontier network, whose region error the replay buffer
removed, the same widening brings David's Gear to near the teacher's length at 1.5x the time. So step 1 did fix
what it targeted; rerank 2 kept the fix from showing. Valuing every child is worse and 19x slower: the Q head's
shortlist also filters out V's worst mistakes. Next: the full 64 / 32 scramble evaluation at rerank 4 and 8 (not
yet run).

**Pass mark for the wider shortlist** (set before the run, user-approved 2026-12-09): the frontier network at rerank
4 and at rerank 8, on the 64 / 32 scrambles, against the step-1 marks: David's Gear at least 62/64 solved, at most
8/64 unsolved or over twice the teacher, mean at most 110; Tangram, 3x3x3, Helicopter no fewer solved and at most
3% longer than the same network at rerank 2 (88.3 / 54.4 / 51.7). Seconds per state reported (rerank 2: David's
Gear 6.2, Tangram 5.2, 3x3x3 2.5, Helicopter 4.0).

### Result of the wider shortlist (2026-12-09 13:00): 8x passes two of the three David's Gear marks

The frontier network (no new training), `frontier_eval.json` entries `frontier_k4` / `frontier_k8`,
`data/universal/queue_multi/22_frontier_rerank_eval.out`:

| David's Gear (64) | teacher | control | frontier, 2x | 4x | **8x** | mark |
|---|---|---|---|---|---|---|
| solved | 64 | 59 | 63 | 63 | **63** | >= 62 (pass) |
| unsolved or over 2x the teacher | 0 | 34 | 28 | 21 | **11** | <= 8 (FAIL) |
| mean / median | 75.6 / 70 | 175.5 / 130 | 155.8 / 128 | 123.4 / 107 | **101.3 / 93** | mean <= 110 (pass) |
| longest | 132 | 582 | 430 | 323 | 190 | |
| within 1.5x the teacher | 64 | 27 | 21 | 30 | 41 | |
| s per state | 1.5 | 8.2 | 6.2 | 7.7 | 10.5 | |

Paired against the same network at 2x: 4x -32.4 +- 9.0 moves (-21%), 8x -54.5 +- 9.7 (-35%, 5.6 SE). Of the 11
misses at 8x, one is the scramble no network has solved (case 36), and 7 of the other 10 are between 2.0x and 2.5x
the teacher (worst 2.67x).

| others (32 each), mean | teacher | frontier, 2x | 4x | 8x |
|---|---|---|---|---|
| Tangram | 87.5 (1.9 s) | 88.3 (5.2 s) | 87.3 (-1.1%, 7.6 s) | 87.7 (-0.7%, 11.5 s) |
| 3x3x3 | 48.3 (0.2 s) | 54.4 (2.5 s) | 51.0 (-6.2%, 3.0 s) | 52.3 (-3.9%, 4.0 s) |
| Helicopter | 48.0 (0.5 s) | 51.7 (4.0 s) | 50.4 (-2.5%, 5.6 s) | 49.7 (-3.9%, 7.3 s) |

All 32/32 solved, all shorter than at 2x (pass). The 3x3x3's long outliers are gone (longest 105 -> 60 / 64).

So the step-1 network, searched at 8x, is the first to come near the step-1 marks: David's Gear's mean is below 110
and 35% shorter than at 2x, at 1.7x the time. It still misses the strict mark (11 against 8), with most misses just
over 2x. The other puzzles gain little from the width and pay 1.2-2.2x the time, so the width is worth it for
David's Gear only.

**Rerank 16 on David's Gear** (user request 2026-12-09; pass mark set before the run, as above): 64 scrambles, at
least 62 solved, at most 8 unsolved or over 2x the teacher, mean at most 110; seconds per state reported (8x: 10.5).
`frontier_eval.json` entry `frontier_k16`, output `data/universal/queue_multi/23_frontier_k16_eval.out`.

Result (2026-12-09): **64/64 solved** (the first network search to solve scramble 36), mean 102.6, median 92,
longest 184, **9/64 over 2x the teacher** (mark <= 8: FAIL by one; all nine between 2.03x and 2.74x), 31 within
1.25x and 42 within 1.5x the teacher, 17.7 s a state (8x: 10.5). Against 8x on the 63 both solved: +0.8 +- 4.3 moves
(no difference). The width has stopped paying for length at 8x; 16x buys only the one lost search, at 1.7x the time.
What is left (1.4x the teacher on average) is the sibling ranking of section 6, not the width.

## 6. Why the ranking among siblings is bad (2026-12-09, user question)

Read-only measures (`data/universal/multi/`: `ranking_probe.py` -> `ranking_probe_frontier.json`, `ranking_trend.py`
-> `ranking_trend_dg.json`, `additivity.py` -> `additivity.json`, `cycle_structure.py` -> `cycle_structure.json`).
"Sibling rho": the Spearman correlation, within a parent, between a scorer's c(a) + value(child) and the teacher's
Q_T(s, a), averaged over 1,000 held-out parents (the teacher's search, seed 7).

**1. It is David's Gear's two big rungs, and the student is no better than a per-piece model there.** A ridge fit of
V_T as a sum of one term per (slot, piece class), on 80-210k training-distribution states per phase:

| phase (actions) | student V, sibling rho | per-piece model, rho / R^2 of sibling differences | move cost alone, R^2 |
|---|---|---|---|
| David's Gear `orbit0_full` (680; exact table teacher) | 0.37 | 0.35 / 0.15 | 0.21 |
| David's Gear `orbit2_full` (164; learned rung teacher) | 0.54 | 0.25 / 0.06 | 0.18 |
| 3x3x3 `orbit0_full` (12; table) | 0.07 | 0.05 / 0.00 | 0 |
| 2x2x2 (6), Skewb (8) | (V loss the highest of all puzzles) | 0.10 / 0.02, 0.02 / 0.00 | 0 |
| Tangram `large` (163) | 0.86 | 0.73 / 0.54 | 0.11 |
| Tangram `small` (192) | 0.85 | 0.79 / 0.64 | 0 |
| 3x3x3 `orbit1_multiset` (160) | 0.84 | 0.79 / 0.63 | 0 |
| Helicopter `orbit0_orbit3` (188) | 0.61 (0.82 on its training states) | 0.67 / 0.46 | 0.40 |

Where per-piece facts explain half or more of the differences between siblings, the student ranks well. In David's
Gear they explain 6-15%, no more than the move cost does, and the student's ranking sits at the per-piece level
(`orbit0_full` 0.37 against 0.35) or a little above it (`orbit2_full` 0.54 against 0.25). The 2x2x2, Skewb and the
3x3x3's first rung have the same kind of value function; their searches are short enough for the beam to cover it.

**2. More training does not move it.** Every saved network, same held-out states:

| network | David's Gear samples seen | `orbit0_full` rho | `orbit2_full` rho |
|---|---|---|---|
| logmix (16.8 M) | 10.1 M | 0.35 | 0.46 |
| qhead | 14.9 M | 0.37 | 0.52 |
| frontier | 18.1 M | 0.37 | 0.54 |
| qcontrol | 19.9 M | 0.37 | 0.54 |
| decoder | 21.3 M | 0.37 | 0.55 |
| pilot 1 (2.75 M parameters) | 86.4 M | 0.37 | 0.49 |

`orbit0_full` is flat at 0.37 from 10 M to 86 M samples, at two network sizes, against an exact table. (lr25, cont
and steer, the runs that solved 0/16 hard states, are worse still: `orbit2_full` 0.19-0.25.) The student also
underfits its own training states (`orbit2_full` 0.63-0.66 on the replay buffer and the teacher's search states;
`orbit0_full` 0.45), so this is not a gap between training and test states.

**3. What it is not.**
- Not the region's level: the replay buffer fixed that (section 4), and the level error is now about 2 moves.
- Not mainly the teacher's noise: `orbit2_full`'s teacher is a learned rung network, inconsistent by 1.7-2.6 moves
  (Bellman residual sd), but `orbit0_full`'s teacher is an exact table and is ranked no better. Tangram `small`'s
  teacher is as inconsistent (2.4) and is learned well.
- Not the head: the action decoder's extra inputs (moved, lands home, leaves home, change of home distance) are
  per-piece facts, the very ones that do not explain David's Gear's siblings; it matched the MLP head (section 5).
- Not a per-action bias (2-9% of the student's sibling error) or anything in the exact child features (about 0%).
- Not the permutation's cycle structure: cycle lengths, twists and parity explain 8-18% of the sibling differences
  in David's Gear and nothing in the 2x2x2 or Skewb, and add nothing to the per-piece model.

**So:** in David's Gear the differences between a parent's children are high-order: they depend on the joint
configuration of many pieces in a way no per-piece or simple global feature summarises (the corner rung is
effectively a 3.67 M-entry table). Networks trained by gradient descent learn the low-order part of a function
first and its high-order, sensitive part slowly or not at all (Rahaman et al. 2019; Hahn and Rofin 2024), and a
distilled student often fails to match its teacher even on its training data (Stanton et al. 2021). The student
learned the level of a region (which the beam's selection exploited until the replay buffer fixed it) but not the
fine differences. That is why the wider shortlist helps: more candidates and V's partial signal (rho 0.54) let
the beam find what the Q head's top 2 per parent miss.

**Does attention add anything? Yes** (`network_additivity.py` -> `network_additivity.json`, frontier network). The
per-piece model fitted to the network's own V gives its additive part; the rest is what attention (and the pooled
read-out) computes from several pieces together:

| phase | sibling rho: network / its additive part | its non-additive part vs the teacher's: corr | held-out level R^2: network / per-piece model |
|---|---|---|---|
| David's Gear `orbit0_full` | 0.37 / 0.35 | 0.25 | -0.57 / -1.38 |
| David's Gear `orbit2_full` | **0.54 / 0.24** | **0.71** | **0.36 / -12.7** |
| Tangram `large` | 0.86 / 0.73 | 0.82 | 0.78 / -0.28 |
| Tangram `small` | 0.85 / 0.77 | 0.62 | 0.78 / 0.67 |
| 3x3x3 `orbit1_multiset` | 0.84 / 0.76 | 0.62 | 0.71 / 0.52 |
| 3x3x3 `orbit1_full` (44 states) | 0.87 / 0.37 | 1.00 | 1.00 / 0.14 |
| Helicopter `orbit0_orbit3` | 0.61 / 0.66 | 0.44 | -0.13 / -0.87 |

The interactions are most of what makes the network generalise to the search's states (level R^2), and they point
the right way: in David's Gear's hardest rung they more than double the sibling rank correlation (0.24 -> 0.54, corr
0.71 with the teacher's interaction part). Section 6's point 1 is therefore exact for `orbit0_full` only; in
`orbit2_full` the network learns the interactions, but at about half their size (slope 0.49) and not well enough.
It fails where the needed interactions are the hardest (David's Gear `orbit0_full`, the 3x3x3's first rung).
A correlation on the trained network, not an ablation: training without attention would test it directly.

## Sources

- Agostinelli et al., DeepCubeA (Nature Machine Intelligence 2019): random walks from the goal and one-step
  targets. Its code's `--max_update_steps` also adds the states a greedy best-first search with the current
  network visits (README, mirrored at github.com/standardgalactic/DeepCubeA).
- Hadar, Agostinelli and Shperberg, Limited-horizon Bellman-based learning (arXiv 2511.10264): "the search process
  favors nodes with lower heuristic values", an overrepresentation of states with low heuristic estimates that can
  form depression regions; its search phase aligns training states with deployment.
- Agostinelli, The DeepXube software package (arXiv 2603.23873): trains on every node expanded (V) or edge traversed
  (Q) during search, with a replay buffer.
- Ross, Gordon and Bagnell, DAgger (AISTATS 2011): the learner's states, the expert's labels, data aggregated over
  rounds. Ross and Bagnell, AggreVaTe (arXiv 1406.5979): the expert's cost-to-go of every action on the learner's
  states.
- Bhardwaj, Choudhury and Scherer, SAIL (CoRL 2017): a search heuristic learned by imitating an oracle on the
  learner's own search.
- "More Test-Time Compute Can Hurt" (arXiv 2603.15377): beam-selection bias about sigma x sqrt(2 log n).
- Wiseman and Rush, Beam-search optimization (EMNLP 2016); Chrestien et al., ranking heuristics (NeurIPS 2023).
- Rahaman et al., On the Spectral Bias of Neural Networks (ICML 2019): low frequencies learned first; high ones
  need finely tuned parameters. https://proceedings.mlr.press/v97/rahaman19a.html
- Hahn and Rofin, Why are Sensitive Functions Hard for Transformers? (ACL 2024): functions that change when few
  inputs change sit at sharp minima; training is biased to low sensitivity. https://aclanthology.org/2024.acl-long.800
- Stanton et al., Does Knowledge Distillation Really Work? (NeurIPS 2021): students often fail to match their
  teachers even with the capacity, from optimisation difficulty. https://arxiv.org/abs/2106.05945
- Garrett, Kaelbling and Lozano-Perez, Learning to Rank for Synthesizing Planning Heuristics (IJCAI 2016), and
  Chrestien et al., Optimize Planning Heuristics to Rank, not to Estimate Cost-to-Goal (NeurIPS 2023): what search
  needs is the order of states, which regression does not optimise. https://arxiv.org/abs/1608.01302,
  https://arxiv.org/abs/2310.19463
- Agostinelli et al., A* Search Without Expansions / Q* search: one Q pass for all children, up to 1,872
  meta-actions on the cube. https://arxiv.org/abs/2102.04518
