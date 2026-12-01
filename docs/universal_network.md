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

Changed by the user (2026-11-27): **solving an unseen puzzle with no extra training (inference only) is the primary
goal**; fine-tuning is secondary. Training puzzles may therefore be learned from their own specialist networks as
teachers (multi-teacher distillation, §6): a new puzzle needs no teacher, because it gets inference only.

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

**Home distances** are optional (`TokenNetConfig.home`, `--home`). They are the user's start -> goal vectors on the
state side.
- Each colour token gets the fewest moves that carry its content to a position of its orbit where that colour
  belongs. These are encoded like the distance relations: 1, 2 or 3 moves, exp(-d/2), and unreachable.
- Each child gets the change of their sum, as Delta correct is given.
- Both come from M and the position graph, so the invariances below still hold.
- On the Tangram's walk states, the summed distance tracks the teacher's value better than the count of wrong
  positions: correlation 0.73 against 0.56 in the large phase, and 0.75 against 0.63 in the small phase
  `[measured]`.
- Added because Gate B's Q-learning seemed to fail on precision (§6).
  - Distilled, they improve the ranking and the search: 81.1 steps against 85.2, with the teacher at 78.3.
  - They do not change V's fall per move.
  - That fall turned out to be a poor measure of precision. An independently trained MLP falls about as little along
    the teacher's picks (§6, "Correction").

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

### 3.3a Three groups of tokens (the user's design, 2026-11-29)

The user asked for three groups of inputs, each of any size: (1) the state and the goal on the sphere, (2) the axes of
the puzzle's primitive moves, (3) the effect of every action allowed in the phase, macros included. The user
accepted every proposed default:
- The goal is folded into the position tokens (correct, colour match M), not given as tokens of its own: twice the
  tokens is about 4x the attention, and colour ids mean nothing except as relations.
- One generator token per turning region: the Tangram's U, D, F, R, L (U and D share a line) and the Maltese's U, L,
  F. Found without geometry: moves that are powers of one permutation (`core.tokens.generator_families`).
- Geometry enters as pairwise invariants only, never as raw coordinates. A 3D model is required from now on.
- Solved goal only. An unseen puzzle takes its macros and masks from the ladder designer.
- Exact per-sticker effect features are allowed. Laptop scale (10-50 M parameters).
- Designs are compared by short distillation probes on the Tangram (Gate A's setup) before any RL.

**Group 2** (`TokenNetConfig.generators`, `--generators`). Per generator: log order, half turn, share of positions
moved, moves in the family, has geometry. Relations, as attention biases:
- to positions: moved by it, cycle length / order, and with geometry the cosine of the position's direction with
  the axis (signed and absolute), its distance off the axis line, and normal . axis;
- to generators: self, commute, axis cosine (signed and absolute), overlap of the regions.

Axes come from the 3D model's rotation by the right-hand rule (`rotation_axis`). The Maltese's come from
`puzzles/maltese_gear/geometry.py`; its frames use the face axis nearest each centroid as the normal, exact for face
stickers and 22.5 deg off for a gear's cap. Measured: the Tangram's U and D axes are opposite and commute, F, R, L
are 120 deg apart; the Maltese's three are orthogonal.

**The encoder** runs over [positions ; generators]: one shared attention, a feed-forward per group (BEiT-3's
multiway layout), and a bias projection per pair of groups. Pooling for V reads the positions only.

**Group 3** (`TokenNetConfig.dec_layers`, `--dec-layers`, `--d-dec`, `--dec-heads`). One token per allowed action of
the phase, started from e(s,a), the exact child features and its static facts (cost, primitive, share moved, word
length, generators used). It reads the encoder's tokens through cross-attention. The bias of action a on position p
is a learned projection of a's exact effect on p's content (`TorchPair.effect_relations`): moved, lands home,
leaves home, stays home, and the change of its home distance. The bias on generator g comes from a's word: uses g,
share of turns, net turn as an angle, mean place in the word. Nothing reads the actions back, so one encoder pass
serves every child. With `dec_layers` = 0 the MLP advantage head of §3.3 is used, so earlier checkpoints load.

`tests/test_tokens.py` checks: the generator families and their axes; the generator relations unchanged by
rotations; the effect relations against the stepped children; and, for each of the four variants, the network
unchanged by renumbering positions and generators or recolouring, and a gradient reaching every parameter.

**Speed** `[measured 2026-11-29: scratchpad bench.py, Q pass of 1,024 parents, d 192, 4 layers, home on]`. Two
findings speed up every variant:
- The encoder's bias was built from a permuted view, so attention got a mask whose last dimension was not
  contiguous and took a slow path. Making it contiguous cut the encoder from 113 to 50 ms.
- The RMS norm now uses PyTorch's fused kernel, 7.5x faster, at one bf16 rounding of difference. Attention tries
  cuDNN first: with a bias it is 2-3x faster here, and agrees to bf16 rounding in both directions. It cannot give
  the bias a gradient, so training uses the memory-efficient kernel.

| Parents valued per second | Tangram, 192 actions | Maltese, 696 actions |
|---|---|---|
| Network of §3.3, before the fixes | 8,500 | 5,400 |
| Network of §3.3 | 22,500 | 13,400 |
| + generators | 23,100 | 12,600 |
| + generators + decoder (2 layers, width 96) | 13,700 | 5,000 |

The generators cost almost nothing (+0.9 M parameters, mostly their feed-forwards). The decoder costs 0.6x
throughput on the Tangram and 0.37x on the Maltese's 696-action phase.

**Probes run on the Maltese first** (the user's direction, 2026-11-29: it is the bottleneck of every test). The
reference is the network of §3.3 distilled from the ladder for 180 min (1.86 M parameters, home distances, 77,219
steps, before the speed fixes; `data/universal/probe/maltese/step1_ladder_192x4_home_180min.log`). It solved 0 of
the 16 test states, where its teacher solved 16 at 400.9 quarter turns. In the 696-action gear_parity phase its Q
head's regret was 4.25 and its recall@8 0.23.
- Teacher: the ladder (`--teacher ladder`). The 42.5 M-parameter single network takes 147 s to label a 200,000-state
  pool, against 14 s.
- Three variants, 120 min each, otherwise identical (`scripts/runs/maltese_arch_probes.cmd`): generators + decoder,
  generators only, and the network of §3.3 with the speed fixes.

### 3.3b Piece tokens (2026-11-29)

**Why** `[measured 2026-11-29, scratchpad student_phases.py and parity_phase.py: the same 1,500 sampled states
per phase; regret in quarter turns per decision against the ladder teacher]`:

| Phase (actions) | "Pick the cheapest action" | 42.5 M single network (PASS) | Sticker-token network, 21k steps |
|---|---|---|---|
| corners (6) | 1.19 | 0.49 | 0.95 |
| gear_parity (696) | 4.36 | 4.32 | 4.07 |
| gear_rot (669) | 4.21 | 0.09 | 4.75 |
| gear_col (376) | 4.47 | 0.69 | 4.33 |
| ring (72) | 13.81 | 0.67 | 6.18 |

- The sticker network had not learned the values: V on every child ranked no better than its Q head, and in corners
  its V error (2.34) was close to the spread of the teacher's values (2.98). The single network reads the ladder's
  decoded pieces; the sticker tokens see colours only as matches with the goal and must find the pieces themselves.
- gear_parity is learned by no network. Its exact distance is nearly independent of how many gears have the wrong
  parity (R^2 of an additive model 0.01), like decoding a binary code. gear_rot is not additive either (R^2 -0.07),
  yet the single network learns it: unexplained.

**The representation** (`core/pieces.py`, `--pieces`). One token per slot of every kind of piece found by
`core/structure.py`; the Maltese has 73 (7 corners, 18 ring pieces, 24 gear colours, 24 gear rotations), against 144
sticker tokens. Its state is the `full` feature of every orbit, a third part of each paired state
[ladder features | stickers | piece classes], stepped exactly by every action. Per token: correct; the fewest moves
to a slot where the piece would look solved, orientation included; its turn relative to that slot; the share of
valid homes. Pairs: the 17 relations of the sticker tokens between slots, and H[b, q] = the piece in b would look
solved in q. Identical pieces simply have several valid homes (each Maltese gear colour has 4), so nothing depends
on which twin is where. The effect relations of the action decoder are taken at the piece level.

`tests/test_pieces.py`: piece classes stepped by every action equal those decoded from the stepped stickers, on the
toy and the Maltese; the Maltese's 73 tokens, its gears' 4 homes and its unique corners; the effect relations against
the children; a gradient to every parameter; and recolouring changes nothing.

**Result: the piece-token network solves the Maltese** `[measured 2026-11-30, data/universal/probe/maltese/
pieces_vonly_192x4_382min_w1024.json; scripts/runs/maltese_pieces_vonly_large.cmd paused at 382 min, step 115,000]`.
V only (`--no-q`), 2.75 M parameters (width 192, 4 layers, generator tokens), 2,048 states and children a step,
distilled from the ladder. Searched with V on every child, on the 16 deep scrambles (seed 1):

| Searcher | Beam width | Solved | Mean quarter turns | Seconds per state |
|---|---|---|---|---|
| Teacher (ladder) | 4,096 | 16/16 | 400.9 | 14.6 |
| Teacher (ladder) | 1,024 | 16/16 | 498.3 | 6.4 |
| **2.75 M piece-token network** | 1,024 | **16/16** | **451.8** | 163.2 |
| 0.33 M piece-token network (180 min) | 4,096 | 13/16 | 468.0 | 154.4 |

- At the same width the student is shorter than its teacher on 12 of 16 states. At width 4,096 and 176 s it
  timed out on its first state: valuing every child is the cost (about 25 times the teacher's time at width 1,024).
- Its regret per decision (V on children; 1,600 states a phase): corners 0.67, gear_parity 0.48, gear_rot 1.73,
  gear_col 1.08, ring 1.50. The old 3.2 M MLP after 60 min: 0.50, 3.11, 0.27, 0.96, 0.83.
- Loss scaled per phase (`--phase-scale`) did not help corners at 60 min (0.93 against 1.01; V error unchanged),
  and slowed the other phases.
- A gear_rot fit (scratchpad `gear_rot_fit.py`, 8 min a variant): a plain MLP on the piece tokens' inputs,
  flattened, reached RMS 1.74 against 2.91 on the old network's ladder inputs. The token network learns as much per
  position, but processes about 12,000 positions a second against 250,000+ for an MLP. Its limit is throughput,
  not its inputs.
- Stage 2, the Q head on the frozen network with its own V as the teacher (`scripts/runs/maltese_qhead_self.cmd`,
  `qhead_self_192x4_120min.json`; 0.60 M trained; pools of about 47,000 positions labelled at 155 a second, each
  seen about 30 times; stopped at 61 min when held-out regret stopped falling): gear_parity regret 4.07 and
  recall@8 0.18, gear_rot 4.20 and 0.23, gear_col 2.58 and 0.54, ring 3.93 and 0.73, corners 1.30. Searches at
  width 1,024 with Q choosing kappa x 1,024 children for V: kappa 1 solved 13/16 at 1,820 quarter turns (20.5 s
  per state), kappa 2 15/16 at 1,460 (23.3 s), kappa 4 15/16 at 1,014 (29.4 s; median 1.74 x V's length).
  Fast, but the Q head is far from V's ranking.
- The same Q head with the ladder as the teacher and every label used once (`--once`,
  `scripts/runs/maltese_qhead_ladder_once.cmd`, `qhead_ladder_once_192x4_90min.json`; about 9 M positions in 46 min,
  labelling 44% of the time): held-out regret against the ladder flat from 15 to 45 min (gear_parity 4.01, 4.04,
  4.08; gear_rot 4.12, 3.88, 3.95; ring 6.03, 5.04, 4.88; corners 1.16 to 1.18, as picking at random). So fresh data
  did not move the gear phases: not memorising, but what a head reading only the parent can represent. Searches got
  worse: kappa 1 3/16 at 2,953, kappa 2 13/16 at 2,385, kappa 4 13/16 at 1,219 (47 s per state). The head
  short-lists for V but learned the ladder's values, and the search ranks children across the whole beam, so Q must
  match V's scale between parents as well: a short-lister must learn the values of what makes the final choice.

**Pausing.** `scripts/probe_qhead.py` can be stopped at any time and continues when started again with the same
`--tag` (`--fresh` starts over). Training saves `<tag>.resume.pt` every round, with the network, optimiser, step,
training time used and search states. `<tag>.pause` saves at once and exits. The evaluation saves its diagnostics and
every finished test-state search to `<tag>.progress.json`. The teacher's searches are shared by runs with the same
settings (`teacher_<hash>.json`). Checked on the toy: paused in training, resumed at step 1,000 with 0.9 of 1.0 min
used; paused in the student's searches, resumed after the finished states.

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
- **Gate B, first run: the online top 8 plus 4 random actions backed up per state, 32,768 states per update**
  `[measured: train_tokens.py --puzzle tangram_extreme --ladder learned --baseline gated --minutes 180 --d 192
  --layers 4 --heads 8 --d-effect 32 --hidden 128 --top 8 --all-below 8 --rank-weight 0.2 --rank-tau 0.15
  --lr-decay cosine --rerank 1; data/universal/tokens/tangram_extreme/gateB.*]`.
  - It was paused at update 35 and resumed unchanged. Rerunning with the same `--out` resumes, and the record
    counts the checkpoint's own training time.
  - It was stopped at update 205, after 174.6 min.

  | Test (16 states) | Solved | Mean steps (frame, large, small) | s per state |
  |---|---|---|---|
  | 15 and 31 min | 0 of the first 4 | | |
  | 46 min (update 53) | 15 | 134.8 (7.3, 91.2, 44.7) | 16.4 |
  | 61 min | 14 | 184.3 (7.4, 140.6, 46.4) | 24.8 |
  | 76 min | 7 | 238.7 (9.3, 194.9, 47.1) | 46.0 |
  | 91 to 153 min (5 tests) | 0 of the first 4 | | |
  | 169 min (update 198) | 8 | 120.6 (6.6, 83.0, 41.2) | 35.3 |

  - The values swing instead of settling. The training targets' mean rose from 60 to 90 and came back to 60.
  - The signed V error against the teacher, on 6,000 fresh walk states, at updates 35, 53, 70, 86, 104 and 205:
    - frame +11.3, +4.7, +1.5, -3.6, -4.9, +9.5;
    - large -5.2, -9.7, -6.4, +0.4, +9.8, -4.2;
    - small -13.2, +2.3, +10.9, +20.4, +33.2, -6.6.
- **Gate B, second run: every action backed up** (`--all-below 200 --states 4096`, so r's target is DAVI's full
  one-step backup) `[measured: the same command with --all-below 200 --states 4096 --fresh;
  data/universal/tokens/tangram_extreme/gateB_full.*]`. It was stopped at update 60.

  | Test (16 states) | Solved | Mean steps (frame, large, small) | V error: frame, large, small |
  |---|---|---|---|
  | 16 min | 8 | 188.9 (7.6, 142.8, 46.2) | +14.8, -2.3, -7.7 |
  | 31 min (update 36) | **16** | 149.2 (7.2, 108.8, 45.0), 14.5 s per state | +9.5, -5.4, -1.4 |
  | 46 min | 1 | the rest timed out | +4.8, -9.2, +8.5 |

  - This is the first time a token network solved all 16 test states. The drift is the same as in the first run,
    only sooner.
  - A small phase rated too high and a large phase rated too low make finishing the large phase look like a loss,
    so the search stalls there.
  - The move ranking did not improve. It lost 3.6 to 3.8 steps per large-phase decision on the walk states; the
    distilled student loses 2.1.
- **Why Gate B fails, first diagnosis: the token network is not precise enough to learn from its own targets.**
  The correction below withdraws most of this.
  - How far V falls along the teacher's best move, on the same walk states:

    | Phase (move cost) | Teacher (MLP) | Distilled student (rank + decay) | Gate B, both runs |
    |---|---|---|---|
    | frame (1.0) | 0.68 | 0.27 | 0.09 to 0.19 |
    | large (5.2) | 4.92 | 3.71 | 0.93 to 2.25 |
    | small (10.0) | 9.93 | 5.55 | 3.4 to 4.8 |

  - Where V falls by less than the move's cost, the one-step target sits above V, so each target refresh lifts the
    values.
  - DAVI's target (every action) applied to each network, valuing children with the network itself. One refresh
    would move V by:
    - the MLP: +0.32, +0.24, +0.07 (frame, large, small);
    - the distilled student: +0.24, +0.07, **+2.03**.

    So even started at the teacher's values, the token network's small phase climbs.
  - The large phase is pushed the other way.
    - Gate B's siblings carry errors of 2.4 to 3.0 steps (centred RMS; the distilled student 1.6), against a
      5.2-step move.
    - The least of 163 noisy children is then too low. This is the single Maltese network's failure
      (`docs/one_network.md`).
  - It also trusts its own picks. Along its chosen large-phase move, its own V falls by 7.3 (the move costs 5.4),
    but the teacher's by 1.3.
  - It is not the target rule. At update 70 of the first run, the least target over the online top 8 and over
    every action agreed within 0.01 in every phase.
  - It is not capacity. Distilled, the same network solves 16 of 16 at 85.8 steps.
  - The MLP (8.6 M parameters, one-hot input, DAVI over every child of 200,000 states per update) fits each round
    of targets before the next. Its loss reached the refresh threshold in 145 of 150 updates, with only 1 refresh
    forced. In Gate B's first run, 37 of 66 refreshes were forced after 4 updates. The token network values
    about 100x fewer states per second.
  - Next: give the network its home distances (§3.1), and test them by distillation before any more RL.
- **Home distances, distilled** `[measured: probe_qhead.py --minutes 60 --d 192 --layers 4 --rank-weight 0.2
  --rank-tau 0.15 --lr-decay cosine --diag-every 5 --home --tag home_192x4_60min;
  data/universal/probe/tangram_extreme/home_192x4_60min.json]`. This is the rank + decay run with `--home` added.

  | 1.86 M, 60 min | Q head regret, held out: frame, large | Walk states: frame, large, small | Search, kappa 1 | Kappa 2 |
  |---|---|---|---|---|
  | Rank + decay | 0.40, 2.36 | 0.36, 2.11, 3.82 | 85.8 (8.7 s) | 85.2 (24.3 s) |
  | + home distances | 0.28, 1.79 | 0.28, 1.58, 3.19 | 83.2 (8.2 s) | **81.1** (22.1 s) |

  - Both solve all 16 states. At 2.8 steps behind the teacher's 78.3, the student now meets Gate A's criterion
    against A (3 steps) for the first time. The comparison with B (V on every child) was not run.
  - Training loss r at step 5,000: 0.039, against 0.099. After 15 minutes it ranked large-phase moves as well as
    rank + decay did after 44.
  - V's fall along the teacher's best move hardly changed: 0.34, 3.77 and 5.95 (frame, large, small). Nor did the
    push of its own targets: +0.20, +0.22 and +1.85.
- **Correction: the precision gap was mostly the teacher's own noise.** A second MLP was trained independently on
  the same rung-masked cost-to-go (`data/whole/tangram_extreme/learned_none.best.pt`, no potential, 78.2 steps).
  It and the students valued every child of the same 1,000 walk states per phase `[measured: scratchpad
  slope_random.py]`. A is the distillation teacher.

  | Phase | A and B pick the same move | V's fall along A's pick: A, B, home student | Correlation with A's centred child values: B, home student |
  |---|---|---|---|
  | frame | 45% | 0.68, 0.66, 0.34 | 0.65, 0.49 |
  | large | 39% | 4.92, 4.47, 3.77 | 0.88, 0.82 |
  | small | 30% | 9.93, 6.16, 5.95 | 0.72, 0.78 |

  - Each network's fall along its own pick includes the noise that made it pick that move. B's V falls by 9.35
    along B's own small-phase pick, and A's by only 6.84. Where A and B pick the same move, both fall by about
    10.5, and the home student's by 8.5.
  - So in the large and small phases the token network is nearly as close to A as another MLP is. Only the frame
    phase is clearly less precise.
  - The push of a network's own targets says how far it is from its own fixed point. The MLPs were trained to
    theirs (B: +0.00, -0.17, +0.65). The distilled students never were.
  - What still differs is the training:

    | Per target refresh | MLP | Gate B, second run |
    |---|---|---|
    | Fresh states labelled | about 200,000 | about 14,000 |
    | Gradient samples | about 850,000 | about 116,000 |
    | Refreshes made at the loss threshold | 145 of 150 updates | 0 of 17 (all forced after 4 updates) |

    The second run's loss stayed at 0.08 to 0.14, against the 0.05 threshold.
  - Open: is it the network or the training budget? Neither has been tested without the other. (Answered by the hold
    tests below: from a good start, neither breaks it.)
- **Hold tests: start from good values and see whether the training keeps them** `[measured: scratchpad
  hold_test.py; the 16 test states searched after the last refresh]`.

  | Start, budget | Refreshes | V error against A after the last: frame, large, small | Solved | Steps (at the start) |
  |---|---|---|---|---|
  | MLP A, its own (200,000 states; refresh at the threshold) | 10 | +2.4, +1.1, +0.5 | 16 | 80.1 (78.3) |
  | MLP A, Gate B's (4,096 states; refresh forced every 4 updates) | 20 | -2.0, -0.9, +0.9 (large down to -4.3 at refresh 9) | 16 | 83.4 (78.3) |
  | Home student, Gate B's second run | 10 | +5.2, +4.0, +1.7 (small up to +5.3 at refresh 6) | 16 | 85.2 (83.2, kappa 1) |

  - From a good start, neither the network nor the budget breaks the training. The token network holds about as
    well as the MLP does on the same budget.
  - The token network moved towards its own fixed point. The push of its own targets fell to +0.29, +0.11 and +0.61
    (from +0.20, +0.22 and +1.85). Its large-phase regret on the walk states rose from 1.58 to 1.95.
  - So Gate B fails while learning from scratch. There its large-phase regret stayed at 3.6 to 3.8, and the large
    phase's values sank.
- **Bug: the refresh threshold compared the total loss, ranking term included.** Measured on the hold test's last
  network with fresh targets `[measured: scratchpad loss_parts.py]`:

  | Phase | Q | r | 0.2 x rank |
  |---|---|---|---|
  | frame | 0.003 | 0.002 | 0.114 |
  | large | 0.016 | 0.015 | 0.151 |
  | small | 0.020 | 0.056 | 0.115 |

  - The ranking term alone is above the 0.05 threshold, so every refresh waited for the 4-update limit. Without it,
    most updates would have ended below the threshold, as the MLP's do.
  - In the second run that meant 17 refreshes in 60 updates instead of up to about 50.

- **Maltese, one network distilled from its ladder** `[measured: python scripts/distil_whole.py --puzzle maltese
  --res-dim 2000 --blocks 4 --minutes 240 --teacher-test (--rung-keys from 90 min on); scripts/accept_whole.py
  --budget 250 --rung-keys; scratchpad why_fail.py]`
  - Teacher V_T (`core/ladder_teacher.py`): the corners, gear_parity and gear_rot tables and the gear_col and ring
    rung networks, plus the later rungs' mixed means. Student: a 2000 x 4 `WholeValue`, 42.5 M parameters, fitted
    by regression (no bootstrapping) on walk states, the teacher's best child and 4 random children.
  - Searched with the old duplicate rule, V_T itself solved 6 of the 16 test states, and the student 7, 8 and 5
    after 30, 60 and 90 min, while its regret fell in every phase.
  - Every failure timed out with the whole beam in gear_col. Duplicates were detected on the whole state, so the
    beam filled with copies of one gear_col position that differed only in the ring's slots.
  - Fix: `phased_beam_search(rung_keys=True)`. Two states are the same when they agree on the slots of their
    phase and the earlier ones, and the copy with the least f is kept. The ladder's own rung search does the same.
    On the toy it is valid but not optimal (15.8 against 12.07).
  - The 60-min student with the fix: 16/16, 54 s per state. Each later test also solved 16/16: 397.7, 415.4,
    408.1, 400.1 and 388.3 quarter turns at 120 to 240 min, against the ladder's 410.9.
  - Final regret per phase: corners 0.54, gear_parity 4.28 (of a 9.7 move), gear_rot 0.10, gear_col 0.66,
    ring 0.79.

  | 100 deep scrambles | Solved | Quarter turns | Time per state |
  |---|---|---|---|
  | Ladder (`maltese_learned_r7`) | 100 | 406.1 | 12.2 s |
  | One network, no tables | **100 (PASS)** | 413.2 (+7.2, SE 6.6; shorter on 49) | 53.8 s (max 173.4) |

  - The extra length comes from a few outliers: 709 against 395, and 673 against 393 for the one state that took
    173 s. The median state is slightly shorter than the ladder's.
  - Per rung: 10.5 / 31.3 / 36.8 / 95.8 / 255.4, against the ladder's 10.5 / 27.2 / 48.8 / 88.4 / 247.4.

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
