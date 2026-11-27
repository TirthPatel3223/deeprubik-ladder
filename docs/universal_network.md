# One network for many puzzles

Branch `universal-network`. Today every puzzle gets its own networks: one per learned rung of its ladder
(`docs/hierarchical_solver.md`, `docs/autonomy.md`), or one for the whole puzzle (`core/whole.py`,
`docs/one_network.md`). This note is the research and the plan for one network that is trained on many puzzles,
solves all of them, and adapts quickly to puzzles it never saw.

**Legend.** `[measured]` = computed in this project; the command or file is named. `[src]` = from a source listed
at the end.

The user's proposal (2026-11-26): stickers as points on a sphere, so that every puzzle shares one coordinate
system; each move or macro given as the start-to-end vectors of the stickers it moves, with its rotation axis;
and the goal state as an input.

The user's decisions (2026-11-26):
- Success on an unseen puzzle is **fast adaptation first**: the pretrained network is fine-tuned on the new
  puzzle's own scrambles, judged by the minutes to an acceptance PASS against the from-scratch autopilot.
  Zero-shot is measured, not required.
- The training corpus comes from a **cubing.js PuzzleGeometry exporter** in Cube_Modeling.
- **Laptop first**; a rented GPU only if the measured scaling curve calls for it.

Earlier decisions that still hold:
- 100% solved and shorter than the ladder.
- No rung information as a network input (masks applied by the trainer and the search are fine).
- Mask first, then remove.
- Fix learned parts on the ML side before reaching for tables.

---

## 1. What this project has already measured

- One MLP for the whole Tangram Cube Extreme, with the rung mask and ladder shaping, passes acceptance 100/100
  at 80.2 steps, against 90.0 for the ladder. Shaping is a head start only: plain DAVI reached 79.6 steps by
  minute 91. `[measured: docs/one_network.md]`
- The same on the Maltese failed on **precision per rung**. One network covering five rungs was 4-7x less
  precise than the per-rung networks, and a minimum over 72-696 noisy children drifted low at every target
  refresh. `[measured: docs/one_network.md]`
- With no mask, the cost-to-go becomes the true primitive distance. The archived monolithic network
  (random-walk-length targets) flattened near 18 quarter turns. `[measured: archive/results/train_bellman.log]`
- 96% of a Maltese whole-network search is spent valuing children (36-53 M per solve). DAVI targets take 70 of
  the 75 s of an update. `[measured: docs/one_network.md]`
- A transformer is 50-100x slower per state than the MLP:

  | Tokens | 54 (3x3x3) | 120 (Tangram) | 216 (Maltese points) |
  |---|---|---|---|
  | states/s | 37.8k | 15.8k | 7.6k |

  This was a 4.7 M-parameter transformer (d 256, 6 layers, 8 heads, bf16, scaled dot-product attention with a
  float bias) on the laptop's RTX 5070 Ti. A per-state bias costs almost nothing. The MLP values about 0.8 M
  states/s. `[measured 2026-11-26]`
- Macros are not local. Maltese rung actions move 36 (ring) to 121 (gear rotation) of the 216 points on
  average, and primitives move 144. On the Tangram, small-piece macros move 14 of the 120 positions and
  large-piece macros 45. `[measured 2026-11-26]`
- From-scratch `scripts/auto.py` runs, all PASS: Tangram Extreme 68.0 min, David's Gear 73.6, Maltese 232.1,
  original Tangram 0.2. `[measured: data/auto/*/run.json]`

## 2. What the literature says

- **One network across different twisty puzzles: no published work found.**
- The closest is DeepCubeAF (Khandelwal, Sheth and Agostinelli, RLC 2025). One heuristic is trained across
  random 15-puzzle action-set variants. Given the action set as input it reaches R^2 0.98 on unseen variants,
  against 0.46 without it. Its search was still weaker than a specialist's (24-puzzle optimal 22% vs 97%). `[src]`
- **Transfer is strong within a family and weak across families.** Zero-shot on Ludii board-size variants
  reaches 100% (Konane 8->12), while transfer across games is mostly about 0%. Fine-tuning gives large gains.
  `[src: Soemers]`
- XLand: 30 minutes of fine-tuning took held-out tasks from 39% to 77% of optimal. `[src]`
- Multi-Game DT: training on 41 games, fine-tuned on held-out games. `[src]`
- GSP (ICML 2026): a relational GNN Q-network trained on Blocksworld with fewer than 30 blocks solves 488
  blocks, but only within one domain. `[src]`
- **How many tasks.** CoinRun overfits below about 4,000 levels, and Procgen needs about 10,000 to close the
  gap. In synthetic MDPs, the unseen-task gain is 18% / 38% / 84% at 100 / 1K / 10K tasks. `[src]`
- **Training at scale.**
  - Q* search (one pass values every child) took 3.7x longer with 1,884 macros, against 37x longer for A*.
    `[src]`
  - Takano's scaling law has exponents 0.178 (parameters) and 0.134 (data). `[src]`
  - CayleyPy (random-walk length regression, 4 M-parameter MLP, one model per cube size) gets the 3x3x3 97.3%
    optimal with a 2^24 beam, and the 4x4x4 in 46.51 moves against Santa 2023's 53.49. `[src]`
  - CayleyPy RL: a random-walk warm-up followed by bootstrapped DQN succeeds 80% of the time, against 20% for
    DQN alone. `[src]`
  - Limited-horizon Bellman backups reduce bias. `[src: Hadar, Agostinelli, Shperberg]`
- **Losses.**
  - Per-task normalisation is what makes multi-task value learning work. `[src: PopArt]`
  - HL-Gauss keeps improving with network size where MSE degrades, the gain coming from noisy bootstrapped
    targets. `[src]`
  - Ranking losses beat L2 for A* coverage. `[src]`
- **Architecture.**
  - Sets and graphs of any size: Perceiver IO, TokenGT. `[src]`
  - Action sets of any size: DRRN, and actions embedded by their effect (Zeng 2023). `[src]`
  - Equivariant networks lose about 2x less but cost about 10x the FLOPs; learned canonicalisation is a cheaper
    alternative. `[src: Brehmer; Kaba]`
  - Encoding a move by the permutation it causes, as an input: no prior work found.

## 3. The design

### 3.1 Tokens, colours and geometry (`core/tokens.py`)

**One token per coordinate of the `GatherPuzzle`.**
- From a 3D model these are the positions: 120 on the Tangram Extreme, 66 stickers and 54 holes.
- The Maltese has 144 coordinates: 120 colours and 24 gear counters. Points would be worse: the 216 points
  turn each counter into four markers, and attention costs 2.25x more.
- A move is a coordinate map, child[j] = (s[src[j]] + add[j]) mod q[j], and its effect is where each content
  goes and how its counter shifts: (dest, shift).

**Colours enter only through equality with the goal**, so recolouring a puzzle changes nothing.
- Per token: is it correct, is it empty, and how many positions share its goal colour.
- Pairwise, as an attention bias: M_pq(s) = [colour_s(p) = goal(q)], within one orbit. Identical-looking
  pieces then match several q, as they should.
- Counters get a cyclic code of (value - goal).
- Raw colour ids and orbit ids never enter.

**Static relations**, as attention biases:
- same orbit;
- same piece, from the pair-orbit test of `core/structure.py` (`discover.linked_orbits` is the wrong
  relation: it links the Tangram's orbits 0 and 6, which are different pieces);
- position-graph distance (fewest generator applications taking p to q);
- with geometry: Legendre polynomials of u_p.u_q (spherical harmonics already contracted pairwise), n_p.n_q
  and |c_p - c_q|.

The network is therefore invariant to rotating or mirroring the whole puzzle, to renumbering positions and
actions, and to recolouring. Per-token spherical harmonics of u would not be invariant.

**The sphere is kept as data.** `puzzles/davids_gear/tables.json` already has `centroid_3d` and `sphere_point`
per position. Normals are needed too: 12 Tangram position pairs share a centroid.

### 3.2 State and dynamics: `TorchPair`

A state is one uint8 row, [quotient S | visible D].
- The visible half is the canonical state: it is what is hashed, tested for the goal, and shown to the network.
- The quotient half is `whole.py`'s feature vector, stepped by its lookup table, so phases, masks and the
  potential H come from the unchanged `WholePuzzle`, `TorchWhole` and `TorchBaseline`.
- `Structure.decode` is used once per solve, only to start the quotient half. Its choice among identical
  pieces never reaches the network.

### 3.3 The network (`core/token_net.py`)

- **Trunk**: a pre-norm transformer with RMSNorm over the D tokens, using scaled dot-product attention with an
  additive float bias. There is no Triton on this Windows laptop, so no FlexAttention and no `torch.compile`.
  Above about 300 tokens the per-state bias gets big (22 GB at 600 tokens and batch 4,096); there, random
  orthonormal colour codes would replace it.
- **Value head**: V(s) = H(s) + r(s), with H the ladder potential and r pooled from the tokens.
- **Effect head**:
  - mu(a,p) = W phi(a,p), where phi is static per puzzle: the features of p and of dest(p), their relation,
    [goal(dest) = goal(p)] and the shift.
  - e(s,a) = sum_p (U h_p) * mu(a,p), computed as one channel-batched matrix product against the static
    tensor.
  - Exact per-child features are added: Delta H, Delta correct, the phase change and c(a). A small MLP then
    gives A(s,a).
  - Q(s,a) = c(a) + H(child) + r(s) + A(s,a), so A learns r(child) - r(s), a number on the scale of one
    action.
- **Masks**: phase masks (ladder) and legality masks (`core/partial.py`).

### 3.4 Search

**Only the network solves** (the user's direction, 2026-11-27). `core.token_q.TokenSolver` uses the token network
and the phased search, and nothing else.
- There is no table and no fall-back to the ladder's solver.
- From the ladder the network takes its macros (the actions) and its phases, applied as masks in training and in
  search. The masks are what made one network work on the Tangram (`docs/one_network.md`).
- Exact tables appear only while a ladder is designed. There the designer measures candidate rungs with them and
  harvests macros from them. They are never consulted when a puzzle is solved.

`whole.py`'s phased beam search, with every child still materialised.
- Stepping is cheap, and it keeps the goal test, duplicate detection and the cheaper-path rule exact.
- Only the valuing changes: each beam state gets one forward pass, whose Q scores rank all its children.
- The best kappa x width children are then valued by V (one pass each) and cut to width.
- kappa = 1 is pure Q*; kappa = A_k is today's search.

### 3.5 Training

1. **Distillation first** (the probe below).
2. **Then Q-learning.**
   - Targets are y(s,a) = c(a) + H(child) + r_target(child). This is V of one child, not a minimum over its Q
     outputs, which would bring back the Maltese drift.
   - V's target is the least y among the online network's top 4 children (`v_target = "min_top"`). The pure
     double estimator, y at the online greedy action alone, ran high on the toy (section 6).
   - The trained actions are the online top 4 plus 4 random allowed actions, so the head is accurate where the
     search looks.
3. **Bounds**: 0, and in a table rung's phase that rung's exact distance as a lower bound. The walk cost is not
   an upper bound under a mask.
4. **Losses**: MSE on r / scale at first (as in `whole.py`), then per-puzzle normalisation. HL-Gauss waits:
   256 bins are 0.49 steps wide on the Tangram but 2.15 quarter turns on the Maltese.
5. **Multi-puzzle**: one puzzle per micro-batch, several per optimizer step. Puzzles are sampled by
   temperature (n^0.3), then by learning progress, with a floor per puzzle. Whole families are held out.

## 4. Gates

- **Gate 0 (toy)**: distil exact Q* labels (`exact_values` of `tests/test_whole.py`) into the token network.
  Searches with its Q head must be optimal on average.
- **Gate A (Tangram probe, `scripts/probe_qhead.py`)**: distil the whole-puzzle MLP
  (`data/whole/tangram_extreme/learned_gated.best.pt`) into the token network, with no RL.
  - Measure on states the search visits: the centred RMS of Q_S - Q_T, the greedy regret and recall@8.
  - Search the 16 test states with the teacher (A), the student's V on every child (B), and the student's Q
    with kappa 1, 2, 4 (C).
  - Pass: C at kappa <= 2 solves 16/16, within 1.5 steps of B and 3 of A.
  - Reading a failure: B passes and C fails means the effect head is the bottleneck. Both failing means the
    trunk or the features are.
- **Gate B**: Q-learning on the Tangram alone gives PASS at about 80 steps within 60 s per state.
- **Gate C**: a corpus of at least 50 verified puzzles in at least 8 families (cubing.js exporter, compiled by
  `core/geometry.py`).
- **Gate D**: multi-puzzle pretraining on 16-64 puzzles. Every training puzzle passes a 16-state screen.
- **Gate E**: held-out puzzles reach PASS several times faster than from scratch, and the curve over
  N = 4 ... 256 decides the corpus size and the compute.

## 5. Problems ahead, ranked

1. **Precision per subproblem** (the Maltese lesson), made worse by more puzzles. Remedies: the advantage head,
   double estimators, bounds, capacity, per-puzzle fine-tuning, and the ladder as fallback.
2. **Long horizons.** The Maltese takes about 430 qt, and one edge flip costs 42 moves. Keep the phases until
   measured.
3. **Search and training time.** The transformer is 50-100x slower per state, so the Q head is needed.
   Training runs at about 15 M states an hour. DeepCubeA-scale data (10 B) is out of reach on the laptop.
4. **Scales and metrics** differ by puzzle (14 to 400+ moves). Normalise per puzzle.
5. **Representation gaps.**
   - Puzzles with no 3D model get structural features only.
   - Stickers that turn in place need an in-plane direction.
   - `core/geometry.py` compiles half-space moves only.
   - Puzzles with no fixed piece need canonicalisation.
6. **Bandaged puzzles** need a batched legality oracle. Route H (solve on the home puzzle after the shape front
   end) comes first.
7. **Corpus cost**: `auto.py` takes 12 s to 4 h per puzzle, and some puzzles exceed its limits.
8. **Interference** between families.
9. **Leakage of isomorphic puzzles** between train and test. Deduplicate by group order, orbits and
   `bfs_level_sizes`.
10. **Evaluation cost**: screen with 16 states, and run full acceptance on the anchor puzzles.
11. **Compute**: the laptop fits 10-50 M-parameter models.
12. **Outside information and licences**: puzzle definitions are input data; published solutions are never
    targets. cubing.js is MPL-2.0/GPL-3.0.

## 6. Status

- 2026-11-26: research, plan and decisions. The branch merges `bandaged-puzzles` and `reward-shaped-rl`.
- 2026-11-27, the code exists and is checked:
  - `core/tokens.py`, `core/token_net.py`, and Q-ranked search in `core/whole.py` (`child_score`, `rerank`).
  - `tests/test_tokens.py` checks: coordinate maps and effects against the toy, Maltese and Tangram simulators;
    each Maltese gear's colour glued to its counter; geometry features unchanged by rotations and reflections;
    the network unchanged by renumbering tokens or recolouring; and the search ranking by exact scores is
    optimal.
  - The stratified sampler is now `core.whole.PhaseSampler`, and `tests/test_whole.py` still passes.
- **Gate 0** `[measured: python scripts/probe_qhead.py --puzzle toy --ladder table --teacher exact --minutes 3
  --d 64 --layers 3 --heads 4 --d-effect 16 --hidden 64 ... --tag gate0; data/universal/probe/toy/gate0.json]`.
  - Setup: a 0.16 M-parameter student, distilled from the exact cost-to-go for 3 minutes, beam 256, on the 16
    test states (exact optimum 12.56).

    | Search | Mean cost |
    |---|---|
    | Teacher | 12.56 (optimal) |
    | Student Q, kappa 1 | 13.56 |
    | Student Q, kappa 2 | 12.94 |
    | Student Q, kappa 4 | 12.94 |

  - The student's V on every child gave 12.75 on 8 states, where the teacher gave 12.5.
  - Every search solved every state. With kappa 1 the Q head is one move off optimal on average, the limit of
    the `tests/test_whole.py` criterion. Re-valuing the 2 x width best children closes most of the gap.
- **Q-learning works end to end on the toy** (`core/token_q.py`, `scripts/train_tokens.py`).
  `[measured: python scripts/train_tokens.py --puzzle toy --ladder table --radius 4 --baseline none --minutes 4
  --beam 256 --d 64 --layers 3 ...]`
  - From scratch, every one of the 16 test states is solved after one minute, at cost about 14.7 against the
    optimum's 12.56.
  - **The targets are biased high.** The exact cost-to-go of the sampled training states averages 12.85; the
    trained network's V averages 15.16, which is +2.3 with RMS error 3.6.
  - The pure double estimator (r's target = y at the online network's greedy action) was worse: its greedy
    targets averaged 18-19. The default is now the least target among the online network's top 4 children.
    That is a minimum over 4 values, not over hundreds, which was the Maltese's downward drift.
  - This trade-off between upward and downward bias is the thing to watch in Gate B.
- **Gate A, partial** `[measured: python scripts/probe_qhead.py --puzzle tangram_extreme --teacher
  data/whole/tangram_extreme/learned_gated.best.pt --minutes 60 --d 192 --layers 4 ... --tag gateA;
  data/universal/probe/tangram_extreme/gateA.log]`.
  - The job was stopped for low system memory during its evaluation; the cause is the next item. The student,
    `gateA.pt`, had been saved, so `--load gateA.pt` re-runs the rest.
  - Setup: a 1.86 M-parameter student (d 192, 4 layers), distilled for 60 minutes (19,629 steps), with its loss
    still falling.
  - Diagnostics on held-out states the teacher's search visits (regret = steps lost per decision):

    | Phase | Actions | Q head | Student's V on every child |
    |---|---|---|---|
    | frame | 7 | regret 0.71 | regret 0.59 |
    | large | 163 | regret 2.7, recall@8 0.32 | regret 2.3, recall@8 0.45 |

  - Searches on the 16 test states, beam 4,096:

    | Search | Solved | Mean steps | Time per state |
    |---|---|---|---|
    | Teacher | 16/16 | 78.3 | 6.3 s |
    | Q head, kappa 1 | 16/16 | 93.4 | 10.2 s |
    | Q head, kappa 2 | 16/16 | 90.6 | 28.1 s |

    The kappa 4 and V-on-every-child searches did not run.
  - **Gate A fails on length.** Every state is solved, at the ladder's own length (90.0), but 12 steps behind the
    teacher; the pass criterion allowed 3.
  - **The one-pass Q head is not the main loss.** It ranks children almost as well as valuing every child with
    the same network (regret 2.7 against 2.3), with one forward pass per parent instead of 163.
  - **The student itself is imprecise where the actions are many.** It has 1.86 M parameters against the
    teacher's 8.6 M, and it was still learning.
  - Next: a larger student trained longer, before any RL.
- **Memory incident (2026-11-27).**
  - `scripts/prepare_corpus.py`, run with the GPU hidden, built exact tables in NumPy and reached 13 GB of RAM.
    With the probe running too, the machine came close to running out of memory, and Claude Code stopped both
    jobs.
  - On Windows their Python processes kept running and had to be stopped by hand.
  - Build corpus tables on the GPU, or lower `table_budget` for CPU runs.
  - Do not filter a training log through `grep` without `--line-buffered`: Gate A's log was empty until its
    pipe closed.
  - 13 of the 30 selected corpus puzzles have ladders. The script skips those when it is run again.
- **The corpus** `[measured: tools/pg_export/export.mjs --named --grid; python scripts/build_corpus.py --orders 80
  --max-stickers 400; data/corpus/manifest.json]`.
  - Exported: the 72 named PuzzleGeometry puzzles and 135 generated "solid + cut type + depth" descriptions.
  - 207 files; 161 compile and pass the checks of `core/geometry.py` (no move cuts a piece, orders, inverses);
    46 were skipped as larger than 400 stickers; none failed.
  - Deduplicating by invariants (positions, moves, orbit sizes, Cayley-ball sizes to depth 3, group order) leaves
    **92 unique puzzles in 20 families** (solid x cut types).
  - 42 of them have at most 100 positions and at least 10^4 states.
  - The group orders match the published counts exactly for the 2x2x2, 3x3x3, Skewb, Pyraminx (with tips) and
    Megaminx.
  - The exporter fixes one reference piece. Without that, a block move that turns the centres would make all 24
    reorientations of the goal into goals.
  - PuzzleGeometry turns each axis by the solid's own symmetry. Its Pyramorphix is therefore the half-turn-only
    version, 24 states, which is filtered out as too small.
- **Larger student, halfway** `[measured: probe_qhead.py ... --minutes 180 --d 256 --layers 6 --d-effect 48
  --hidden 192 --tag student_256x6_180min; its log at 92 min]`. It has 4.88 M parameters, 2.6x Gate A's student.
  Training losses at equal steps:

  | Step | r, Gate A / larger | centred Q, Gate A / larger |
  |---|---|---|
  | 6,000 | 0.116 / 0.122 | 0.0313 / 0.0312 |
  | 12,000 | 0.098 / 0.100 | 0.0312 / 0.0310 |
  | 18,000 | 0.083 / 0.091 | 0.0299 / 0.0297 |

  - The centred loss measures how the network ranks a state's actions against each other, which is what the
    search uses. It has hardly moved since step 4,000 in either run, and the larger network is no better at it.
  - r, V's error, still falls in both runs. The larger network is not ahead there either, and it is 1.7x
    slower per step.
  - So size alone probably does not close the ranking gap. Its search results will settle it.
  - **How close the teacher's best actions are** `[measured: the teacher on 400 sampled states per phase, CPU]`.
    Gaps are Q_T of the k-th best action minus Q_T of the best, in steps:

    | Phase | Action cost | 2nd best | 8th best | 2nd within 0.5 | Spread over all actions |
    |---|---|---|---|---|---|
    | frame (7) | 1 | 0.24 | - | 77% | 0.50 |
    | large (163) | 4-6 | 0.50 | 2.02 | 50% | 2.18 |
    | small (192) | 10 | 0.88 | 5.50 | 34% | 2.69 |

    The gap columns are medians; the spread is the mean over states of the per-state standard deviation.
  - Against those spreads, Gate A's student explains little.
    - Calling every action equal would give a centred RMS equal to the spread.
    - In the large phase the student's is 1.80 against 2.18, about a third of the variance.
    - In the frame phase it is 0.52 against 0.50, no better than calling every action equal.
    - The two measurements come from different states: the diagnostics' held-out search states and these
      sampled ones.
  - The gaps scale with the actions' cost, so the ranking loss's temperature is a fraction of the phase's mean
    action cost (`rank_tau`, default 0.15: 0.86 steps in the large phase).
  - **Why the ranking error stays flat**
    `[measured: gradient norm on the shared layers, all but the heads, per loss term; Gate A's student, 48 sampled
    states per phase, CPU]`:

    | Phase | r | centred Q | abs Q (x0.5) | rank loss (weight 1) |
    |---|---|---|---|---|
    | large | 0.57 | 0.026 | 0.28 | 3.08 |
    | small | 0.81 | 0.014 | 0.48 | 0.91 |

    - The centred loss is the only term that trains the differences between siblings, and it sends 20-60x less
      gradient into the shared layers than V's error. Those layers therefore learn what V needs, and the
      effect head ranks with features not trained for ranking.
    - The KL of Gate A's student is about 2 nats: its top choices barely overlap the teacher's.
    - Weight 0.2 gives the ranking loss about V's share in the large phase. That is the setting for the next
      probe.
- **Larger student, finished** `[measured: 34,973 steps in 180 min; evaluated with --load,
  student_256x6_180min.eval.log]`.
  - Around step 21,000 (minute 105) r fell sharply, 0.087 to 0.053, and the centred loss then fell too. At the
    end r is 0.031 against Gate A's 0.069, and centred 0.023 against 0.030.
  - The first evaluation ran out of GPU memory in two places, so the evaluation was re-run alone. Both fixes are
    in:
    - the diagnostics valued 2,000 x 192 children beside the training pools; the probe now frees the pools and
      chunks the children;
    - the Q-ranked search scored a 4,096-state beam in one pass; `TokenValue.child_score` now takes 1,024
      parents at a time, and the attention bias is cast once instead of in every block.
  - Diagnostics, on held-out search states (seed 7; a slightly different 2% sample than Gate A's):

    | Phase | Measure | Gate A, 1.86 M, 60 min | Larger, 4.88 M, 180 min |
    |---|---|---|---|
    | frame (7) | Q head regret / centred RMS | 0.71 / 0.52 | 0.61 / 0.51 |
    | frame (7) | V on children regret | 0.59 | 0.52 |
    | large (163) | Q head regret / recall@8 / centred RMS | 2.71 / 0.32 / 1.80 | 2.29 / 0.44 / 1.60 |
    | large (163) | V on children regret / recall@8 / centred RMS | 2.32 / 0.45 / 2.05 | 1.74 / 0.65 / 1.36 |

  - Everything improved, but V on every child improved far more than the Q head: centred RMS 2.05 -> 1.36
    against 1.80 -> 1.60. With the small student the two ranked about equally well. Now the Q head is the weaker
    one: regret 2.29 against 1.74.
  - This matches the gradient measurement above. A better trunk mainly gives a better V, and the effect head
    follows only slowly.
  - Searches on the 16 test states, beam 4,096, 60 s per state
    `[data/universal/probe/tangram_extreme/student_256x6_180min.json]`:

    | Search | Gate A student | Larger student | Time per state, larger |
    |---|---|---|---|
    | Teacher | 78.3 | 78.3 | 6.2 s |
    | Q head, kappa 1 | 93.4 | **86.8** | 15.5 s (max 18.4) |
    | Q head, kappa 2 | 90.6 | **84.4** | 44.2 s (max 49.2) |

  - Every state is solved, and both searches are now shorter than the ladder (90.0).
  - Against the teacher the gap halved, from 12.3 to 6.1 steps at kappa 2. That still fails Gate A's
    3 steps.
  - Kappa 2 comes close to the time limit. It re-values 8,192 children per step with a network 2.6x larger.
  - Size and training time help, slowly: 3x the time and 2.6x the parameters bought 6 steps. Next is the
    1-hour probe with the ranking loss and learning-rate decay, at Gate A's size. It shows whether training for
    ranking buys more than size does.
- **Q-learning target rules on the toy** `[measured: python scripts/toy_target_bias.py --minutes 4;
  data/universal/toy_target_bias.json]`. Each rule trains a 64 x 3 network from scratch for 4 minutes, seed 0.
  Bias is V minus the exact cost-to-go on fresh training states, whose mean is 12.8:

  | Rule (r's target) | Bias | RMS | Mean search cost, 16 states (optimum 12.56) |
  |---|---|---|---|
  | greedy: y of the online best action | +1.96 | 3.08 | 14.81 |
  | min_top: least y of the online top 4 (default) | +2.06 | 3.52 | 14.44 |
  | min_top + all_below 8 (all 4 actions of the toy's first phase) | +1.70 | 3.08 | 14.44 |
  | top8: least y of the online top 8 | +1.43 | 2.92 | 14.44 |

  - Every rule solves all 16 states. None removes the bias.
  - The bias shrinks as the minimum covers more actions. The likely cause is the online network's top choices
    often missing the best action, so the minimum over them is too high. That is the ranking weakness again,
    this time inside the targets. Better ranking should cut it.
  - One seed: differences under about 0.5 may be noise. Greedy and min_top did not differ here. (Section 6's
    earlier greedy targets of 18-19 came from a different run.)
  - **Gate B uses `--top 8 --all-below 8`**: the least of the online top 8, and every action where a phase has at
    most 8. On the Tangram that is the frame phase's 7, which then gets the exact one-step backup.
- **Ranking loss and learning-rate decay, at Gate A's size**
  `[measured: probe_qhead.py --minutes 60 --d 192 --layers 4 --rank-weight 0.2 --rank-tau 0.15 --lr-decay cosine
  --diag-every 5 --tag rank_decay_192x4_60min; data/universal/probe/tangram_extreme/rank_decay_192x4_60min.json]`.
  Same student, teacher, data and time as Gate A; only these two changed.

  | Search, 16 test states | Gate A: 1.86 M, 60 min | Larger: 4.88 M, 180 min | Rank + decay: 1.86 M, 60 min |
  |---|---|---|---|
  | Q head, kappa 1 | 93.4 (10.2 s) | 86.8 (15.5 s) | **85.8 (8.7 s)** |
  | Q head, kappa 2 | 90.6 (28.1 s) | 84.4 (44.2 s) | **85.2 (24.3 s)** |

  - The two changes match 2.6x the parameters plus 3x the training, and the search is twice as fast.
  - Diagnostics, large phase:
    - Q head: regret 2.28, recall@8 0.48, centred RMS 1.61. The larger student reached 2.29, 0.44 and 1.60.
    - V on children: regret 1.63, recall@8 0.67.
  - Frame phase: the Q head's regret fell from 0.71 to 0.38.
  - Losses at the end: r 0.026 and centred 0.022, against Gate A's 0.069 and 0.030.
  - The periodic diagnostics show the effect head improving through the run: recall@8 0.25 at step 1,700, 0.40
    at 11,900, 0.49 at 18,500.
  - Still 7 steps behind the teacher (78.3), so Gate A's 3-step criterion is not met. Gate B uses both changes.
- **Time limits now scale with the puzzle** (`core.acceptance.time_scale`). The limit is 60 s x (coordinates /
  120) x (digits of the state count / 28.68), at least 60 s.
  - The Tangram keeps 60 s, and the Maltese gets 176 s (144 coordinates, 10^70.0 states).
  - The state count is exact (Schreier-Sims on the labelled points) and cached by fingerprint in
    `data/cache/state_space.json`.
  - The scaling applies to the acceptance test and to every training script's test searches. An explicit limit is
    kept as given.
  - Two changes to try next, on the same 1-hour probe as Gate A; both are off by default:
    - **A listwise ranking loss** (`--rank-weight`, `core.token_q.rank_loss`). The centred loss weighs all 163
      actions alike, though a search needs only the best few in order. The ranking loss is a KL divergence
      between the teacher's and the student's softmax over -Q / tau, so the actions near the best carry the
      weight.
    - **A cosine learning-rate decay** (`--lr-decay cosine`). Training ran at a constant 3e-4, and a flat loss at
      a constant rate is usually that rate's noise floor.
  - `--diag-every` prints the Q head's regret and recall@8 on held-out states during training.
  - `scripts/train_tokens.py` takes the same options for Gate B, plus the target rule (`--v-target`, `--top`,
    `--explore`, `--all-below`).

## Sources

Puzzle solving:
- DeepCubeA: https://doi.org/10.1038/s42256-019-0070-z
- Q* search: https://arxiv.org/abs/2102.04518
- Limited-horizon Bellman learning: https://arxiv.org/abs/2511.10264
- DeepCubeAF: https://rlj.cs.umass.edu/2025/papers/Paper235.html
- Takano: https://arxiv.org/abs/2106.03157
- CayleyPy: https://arxiv.org/abs/2502.13266
- CayleyPy RL: https://arxiv.org/abs/2502.18663
- kSubS: https://arxiv.org/abs/2108.11204
- AdaSubS: https://arxiv.org/abs/2206.00702
- GSP: https://arxiv.org/abs/2605.25720
- GOOSE: https://arxiv.org/abs/2312.11143

Learning:
- Dueling networks: https://arxiv.org/abs/1511.06581
- Double DQN: https://arxiv.org/abs/1509.06461
- HL-Gauss: https://arxiv.org/abs/2403.03950
- PopArt: https://arxiv.org/abs/1809.04474
- Rank, not estimate: https://arxiv.org/abs/2310.19463
- Shaping (Ng et al.): https://mlanthology.org/icml/1999/ng1999icml-policy/
- Policy distillation: https://arxiv.org/abs/1511.06295
- Actor-Mimic: https://arxiv.org/abs/1511.06342

Architecture:
- Perceiver IO: https://arxiv.org/abs/2107.14795
- TokenGT: https://arxiv.org/abs/2207.02505
- DRRN: https://arxiv.org/abs/1511.04636
- Effect-based actions: https://arxiv.org/abs/2304.12289
- Equivariance at scale: https://arxiv.org/abs/2410.23179
- Learned canonicalisation: https://arxiv.org/abs/2211.06489

Transfer:
- Soemers: https://arxiv.org/abs/2102.12375
- Gato: https://arxiv.org/abs/2205.06175
- Multi-Game DT: https://arxiv.org/abs/2205.15241
- CoinRun: https://arxiv.org/abs/1812.02341
- Procgen: https://arxiv.org/abs/1912.01588
- XLand: https://arxiv.org/abs/2107.12808
- AdA: https://arxiv.org/abs/2301.07608
- AnyMDP: https://arxiv.org/abs/2502.02869
- mT5: https://arxiv.org/abs/2010.11934
- UniMax: https://arxiv.org/abs/2304.09151
- PLR: https://arxiv.org/abs/2010.03934

Puzzle sources:
- cubing.js PuzzleGeometry: https://github.com/cubing/cubing.js
- KPuzzle: https://standards.cubing.net/draft/3/kpuzzle/
- CayleyPy: https://github.com/cayleypy/cayleypy
