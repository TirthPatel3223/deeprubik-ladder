# One network for many puzzles

> Scripts named here (`scripts/...`) are the ones the measurements were made with. They are in `archive/before_refactor/`;
> `docs/architecture.md` lists the command that replaces each.

Branch `universal-network`. Today every puzzle gets its own networks: one per learned rung of its ladder
(`docs/hierarchical_solver.md`, `docs/autonomy.md`), or one for the whole puzzle (`deeprubik/whole/value.py`,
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

### 3.1 Tokens, colours and geometry (`deeprubik/tokens/spec.py`)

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
- same piece, from the pair-orbit test of `deeprubik/algebra/structure.py` (`discover.linked_orbits` is the wrong
  relation: it links the Tangram's orbits 0 and 6, which are different pieces);
- position-graph distance (fewest generator applications taking p to q);
- with geometry: Legendre polynomials of u_p.u_q (spherical harmonics already contracted pairwise), n_p.n_q
  and |c_p - c_q|.

The network is therefore invariant to rotating or mirroring the whole puzzle, to renumbering positions and
actions, and to recolouring. Per-token spherical harmonics of u would not be invariant.

**The sphere is kept as data.** `deeprubik/puzzles/davids_gear/tables.json` already has `centroid_3d` and `sphere_point`
per position. Normals are needed too: 12 Tangram position pairs share a centroid.

### 3.2 State and dynamics: `TorchPair`

A state is one uint8 row, [quotient S | visible D].
- The visible half is the canonical state: it is what is hashed, tested for the goal, and shown to the network.
- The quotient half is `whole.py`'s feature vector, stepped by its lookup table, so phases, masks and the
  potential H come from the unchanged `WholePuzzle`, `TorchWhole` and `TorchBaseline`.
- `Structure.decode` is used once per solve, only to start the quotient half. Its choice among identical
  pieces never reaches the network.

### 3.3 The network (`deeprubik/tokens/net.py`)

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
- **Masks**: phase masks (ladder) and legality masks (`deeprubik/sim/partial.py`).

### 3.3a Three groups of tokens (the user's design, 2026-11-29)

The user asked for three groups of inputs, each of any size: (1) the state and the goal on the sphere, (2) the axes of
the puzzle's primitive moves, (3) the effect of every action allowed in the phase, macros included. The user
accepted every proposed default:
- The goal is folded into the position tokens (correct, colour match M), not given as tokens of its own: twice the
  tokens is about 4x the attention, and colour ids mean nothing except as relations.
- One generator token per turning region: the Tangram's U, D, F, R, L (U and D share a line) and the Maltese's U, L,
  F. Found without geometry: moves that are powers of one permutation (`deeprubik.tokens.structure.generator_families`).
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
`deeprubik/puzzles/maltese_gear/geometry.py`; its frames use the face axis nearest each centroid as the normal, exact for face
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

**The representation** (`deeprubik/tokens/pieces.py`, `--pieces`). One token per slot of every kind of piece found by
`deeprubik/algebra/structure.py`; the Maltese has 73 (7 corners, 18 ring pieces, 24 gear colours, 24 gear rotations), against 144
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

**Only the network solves** (the user's direction, 2026-11-27). `deeprubik.tokens.solver.TokenSolver` uses the token network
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
  `deeprubik/io/geometry.py`).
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
   - `deeprubik/io/geometry.py` compiles half-space moves only.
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
  - `deeprubik/tokens/spec.py`, `deeprubik/tokens/net.py`, and Q-ranked search in `deeprubik/whole/value.py` (`child_score`, `rerank`).
  - `tests/test_tokens.py` checks: coordinate maps and effects against the toy, Maltese and Tangram simulators;
    each Maltese gear's colour glued to its counter; geometry features unchanged by rotations and reflections;
    the network unchanged by renumbering tokens or recolouring; and the search ranking by exact scores is
    optimal.
  - The stratified sampler is now `deeprubik.whole.walks.PhaseSampler`, and `tests/test_whole.py` still passes.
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
- **Q-learning works end to end on the toy** (`deeprubik/tokens/qlearning.py`, `scripts/train_tokens.py`).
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
  - 207 files; 161 compile and pass the checks of `deeprubik/io/geometry.py` (no move cuts a piece, orders, inverses);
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
- **Time limits now scale with the puzzle** (`deeprubik.ladder.acceptance.time_scale`). The limit is 60 s x (coordinates /
  120) x (digits of the state count / 28.68), at least 60 s.
  - The Tangram keeps 60 s, and the Maltese gets 176 s (144 coordinates, 10^70.0 states).
  - The state count is exact (Schreier-Sims on the labelled points) and cached by fingerprint in
    `data/cache/state_space.json`.
  - The scaling applies to the acceptance test and to every training script's test searches. An explicit limit is
    kept as given.
  - Two changes to try next, on the same 1-hour probe as Gate A; both are off by default:
    - **A listwise ranking loss** (`--rank-weight`, `deeprubik.tokens.qlearning.rank_loss`). The centred loss weighs all 163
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
  - Teacher V_T (`deeprubik/whole/ladder_teacher.py`): the corners, gear_parity and gear_rot tables and the gear_col and ring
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

## 7. The multi-puzzle test (V only): set-up, 2026-11-30

Before the general network: can ONE V network, with the representation that solved the Maltese, learn several
different puzzles together? Q-learning is set aside. The plan, with every measurement behind it, is
`~/.claude/plans/pasted-content-id-ab37-we-are-reflective-acorn-of-bd3d5d33-d348-46bb-b457-b8ab43ed9c82.md`.

**The puzzles** (piece tokens; generators and their orders; teacher):

| Puzzle | Tokens | Generators | Teacher |
|---|---|---|---|
| Maltese Gear Cube | 73 | 3 (8) | hand-made ladder: 3 tables + 2 nets (kept) |
| David's Gear Cube | 46 | 4 (4, 4, 4, 12) | designer: 2 tables + 1 net |
| Tangram Cube Extreme | 104 | 5 (6, 6, 2, 2, 2) | hand-made ladder: frame table + 2 nets (kept) |
| 5x5x5 | 116 | 12 (4) | designer: 3 learned rungs (to train) |
| 3x3x3 | 20 | 6 (4) | designer: 2 learned rungs + 1 table (to train) |
| 2x2x2, Skewb | 7, 13 | 3 (4), 4 (3) | exact tables |
| Pyraminx | 14 | 8 (3) | designer: 3 tables (to build) |
| Helicopter | 32 | 12 (2) | designer: 2 tables + 1 learned rung (to train) |
| Little Chop | 23 | 6 (2) | designer: 1 learned rung (to train) |
| Pentultimate | 31 | 6 (5) | designer: 2 learned rungs (to train) |
| 8-puzzle, 15-puzzle | 9, 16 | 12, 24 swaps (2) | exact table; DAVI network (to train) |
| Tangram Cube (held out) | 32 | 5 (3, 3, 2, 2, 2) | tables; zero-shot peek only |

The Megaminx was dropped: the ladder designer's proposal alone passed 16 GB of RAM. The Pentultimate keeps the
dodecahedron and the order-5 turns.

**What was built and checked**
- **One goal per puzzle** (`deeprubik/io/goal_lock.py`, `scripts/unlock_corpus.py`). The cubing.js exporter locked a corner on
  every puzzle. Now a piece is locked only where the moves could otherwise turn the whole puzzle: a cut through the
  centre, or a larger group without the lock (the 4x4x4: 24x). The 3x3x3, 5x5x5, Pyraminx and Helicopter are unlocked
  (same group orders; the odd cubes keep their fixed centres). The exporter's versions stay as `<name>.locked.json`.
- **One representation** (`deeprubik.tokens.tasks.distil_task`). Every puzzle gets piece tokens, a 3D frame on every
  token, generator tokens, the goal only through equality, and no puzzle id. The "has axis" flag is now per generator:
  - David's Gear's U, F and L axes are found by a rigid fit (`deeprubik.io.geometry.rigid_axes`: -y, -z, +x, the Maltese
    convention); its G and the tiles' slides get none.
  - `tests/test_uniform_representation.py` checks all of it, and that the Maltese inputs and its 382-min network's
    values are unchanged bit for bit (`tests/maltese_reference.py`, reference from 8dc6e37).
- **Tiles** (`deeprubik/puzzles/tiles.py`, `deeprubik/sim/legality.py`). The board is modelled as swaps of neighbouring cells, a swap legal
  only when it moves the gap. Only the walks, the DAVI targets, the labels and the search apply the mask; the network
  is unchanged.
  - The swaps' position graph is the grid, so a tile's home distance is its Manhattan distance.
  - `tests/test_legality.py` (brute force on the 8-puzzle): 181,440 states, diameter 31, exact targets, optimal and
    legal searches.
- **Teacher sizes** (`deeprubik/ladder/autotrain.py`). A new rung network is sized by the rung's estimated cosets: 256x2 up to
  ~1e10, 512x3 up to ~1e25, 1000x4 above. A width repair steps up one class. Before, every rung network was 1000x4
  (7-9 M parameters). Already-trained teachers are kept.
- **Shared distillation code** (`deeprubik/tokens/distil/losses.py`), used by `scripts/probe_qhead.py` and the new trainer
  `scripts/distil_multi.py`.
  - Each step is the Maltese V-only recipe; an effective batch of 2,048 by gradient accumulation, one puzzle per
    micro-batch.
  - Puzzles are weighted by progress after each screen; pause, stop and resume work.
  - `tests/test_distil_multi.py`: the accumulated gradient equals one batch of 2,048 to 1e-4.
- Measured training speed on the laptop, by network size: `scripts/bench_token_net.py`.
- **GPU use (2026-11-30).** The rung trainer (`deeprubik/updaters/value.py`), the whole-puzzle trainer (`deeprubik/whole/value.py`) and the
  student (`scripts/distil_multi.py`) now use fused Adam/AdamW, and read the loss once per update instead of once per
  step. A per-step read made the CPU wait for the GPU 100 times per update.
  - Measured on the 3x3x3's rungs:
    - 256x2: 0.53 -> 0.35 s per 100 training steps; a whole update 0.69-0.77 -> 0.56 s;
    - 512x3: 0.76 -> 0.51 s per 100 steps;
    - 1000x4: 2.14 -> 1.86 s per 100 steps.
  - GPU use is now 88-100% except for the smallest network on a 12-action rung (61%), where each step is too small to
    fill the GPU.
  - An update's Bellman targets (every child valued) already ran at 96-100%. They are most of an update on rungs with
    many actions: 25 of 27 s at 1000x4 with 160 actions.

**The whole-puzzle search dropped states that had just finished a rung (found 2026-12-01, fixed).**
- The 5x5x5 specialist's 60-min screen solved 0 of 16 states and took 160 min. At the screen's beam of 1,024, the
  teacher's own search solved only 12 of 16.
- All failures circled in rung 1 (the edges) until the 716-step cap. Yet rung 1's network alone, at the same beam,
  solved all of those states: 32/32 test, 64/64 final, and the 4 failed screen states in 43-75 moves.
- **Cause.** V_T = h_k + the later rungs' mixed means. When a state crosses into rung 2, the mean m_2 = 97.3 is
  replaced by h_2 of the state actually reached, which runs from 84 to 111.
  - On the failed states every crossing state's V_T rose, by 2.6 to 9.6, above the nearly finished rung-1 states.
  - Ranked by f alone, the beam cut them every time.
  - The student learns V_T and inherited it: started at rung 2 or 3 it solved, started at rung 1 it never crossed.
- **Fix:** `phased_beam_search(phase_first=0.125)`, the default. An eighth of the beam is reserved for the best states
  of the most advanced phase in the pool; the rest is kept by f as before.

| Search | Toy ladder, exact value (30 states) | 5x5x5 teacher, beam 1,024 (16 states) | Tangram Extreme teacher |
|---|---|---|---|
| By f alone (before) | 30/30 optimal | 12/16 | 16/16, 87.94 steps |
| Strict phase order (the ladder's) | 8/30 optimal (4.8 moves longer on a mean of 12.3) | 16/16, 251.7 | 16/16, 87.94 |
| Reserve an eighth (now) | 30/30 optimal | 16/16, 251.4 | 16/16, 87.94 |

- Teacher screen caches from the old search are kept as `data/universal/multi/teacher_*_w1024.old_search.json`.
- Retraining rung 1 with a target copy every update did not help: mean target 11 -> 12.6 in 10 min, beam-1,024
  solutions 67.7 -> 75.7 moves. It was stopped, and the old network kept (`scripts/retrain_rung.py`, kept for later).

**Every teacher passes a test before a student learns from it** (`deeprubik/whole/teacher_check.py`).
- The test: 50 random states, each scrambled by 2,000 to 5,000 random moves (legal slides for tiles, seed 2026). The
  teacher's own search must solve all of them, and every solution is replayed on the simulator.
- How each teacher is tested:
  - ladders: `deeprubik/ladder/acceptance.py`, through `scripts/auto.py --accept-n 50` for new teachers and `scripts/accept.py --n 50`
    for existing ones;
  - tiles: `scripts/accept_tiles.py`.
- The verdict must be PASS or PASS_SLOW.
- A report counts only for the teacher it tested: its fingerprint (a ladder's rungs, tables and training updates, or a
  tile teacher's) must match the teacher as it is now.
- `scripts/distil_multi.py --require-teachers` refuses to train otherwise. `scripts/check_teachers.py` lists the
  status.
- Existing teachers are tested too: Maltese, David's Gear, Tangram Extreme, 2x2x2, Skewb, 8-puzzle, and the held-out
  original Tangram.

**Starting it** (started 2026-11-30, 21:05). The queue `scripts/runs/multi_queue` runs one GPU job at a time:
- the tests of the existing teachers (`00_test_*`);
- the new teachers (Pyraminx, 3x3x3, Helicopter, Little Chop, 15-puzzle, Pentultimate, 5x5x5; about 15-20 h), each
  with its 50-state test;
- the sizing-rule check;
- the anchor specialists (Tangram Extreme, 15-puzzle, 5x5x5);
- the pilot at 2.75 M and at 16.8 M.

Start it with
`Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File scripts\runs\multi_queue\runner.ps1" -WindowStyle Hidden`.
Stop it by creating `data\universal\queue_multi\STOP`. Progress is in `data\universal\queue_multi\runner.log`.

The full 13-puzzle run goes to Colab: `scripts/pack_for_colab.py`, then `tools/colab/multi_full_run.ipynb`.

**The 5x5x5's edge rung was too big to teach, and fixed stopping clocks were wrong (2026-12-01).**
- Cause, measured: the student's rung-1 regret was 1.5x the teacher's value gap between sibling moves. The
  teacher's 2^118.9 edge rung on single moves had compressed values. Its *calibration* (mean value on the test
  states / mean cost of the solutions found) was 0.28. A beam of 4,096 still solved with it, so neither its test nor
  its stop rule saw the problem.
- Calibration across every trained rung: 0.80-0.98 for the converged ones; 0.28 (5x5x5 edges, 2^118.9) and 0.19
  (Pentultimate corners, 2^84.3) for the two weak ones. Both had stopped rising, so more training was no cure.
- **Designer rule 5** (`deeprubik/ladder/design.py`, `scripts/auto.py --max-single-move-bits`, default off): a learned rung
  solved with single moves has at most 2^cap cosets; macro rungs are not capped. A dry run at 2^64 split the
  5x5x5's first rung into wing orbit 0 (2^51.5, single moves), then the rest of the edges on 6-move macros. The
  predicted length goes from 165 to about 186 moves. At 2^80 the first rung stays 2^79 on single moves, so that cap
  was not used.
- **Rung stop rule** (`deeprubik/ladder/autotrain.py`): phase B also waits until values/cost has not risen by 0.02 in 3 tests. The
  kept network is the latest within 2% of the best mean cost, not an earlier one with less propagated values. Each
  test logs values/cost. `scripts/check_rung_values.py` refuses a ladder with a learned rung below 0.5.
- **Specialist stop rule** (`scripts/distil_multi.py --stop plateau`): the run stops on diminishing returns, not a
  clock. Waste (regret / the phase's mean move cost, averaged) is measured each diagnostic. After 2 diagnostics
  without a 5% gain, a gate screen runs: stop if it is met, else drop the learning rate (x0.3, at most twice), then
  stop at the next plateau. `--minutes` is a safety cap only. Before this, the Maltese specialist needed 382 min,
  while Tangram Extreme and the 15-puzzle were done well inside 60.
- The old ladder is kept as `data/corpus/ladders/pg_5x5x5.v1_edges_2e119`, and the old specialist as `spec_5x5x5_192x4`.
  Queue jobs `14b` (teacher v2) and `14c` (value check, then specialist v2) run them; `14d` stops before the pilots.

**Pilot 1 (2.75 M, 8 puzzles), paused by the user at 169.3 training min, step 103,321 (2026-12-02).**
- 119-min screen (16 states): 2x2x2, Skewb, Pyraminx and 8-puzzle at their teachers' lengths; Helicopter +5%, 3x3x3
  +10%, Tangram Extreme +18% (104.1 vs 87.9), David's Gear 14/16 and 153.1 vs 77.3.
- 160-min gate (4 states) not met (3x3x3 +19%, Helicopter +8%, Tangram +18.5%, David's Gear 3/4): learning rate x0.3.
- The Tangram-only specialist at the same size reached 88.6 in 60 min; in the pilot the Tangram had about 20 min worth
  of samples. So the gap looks like its share of training, not the network's size.
- **Weighting fix** (`scripts/distil_multi.py`), from what the pilot's weights did:
  - The 4-state gate screen overwrote the 16-state weights: David's Gear fell from 59% to 22% of training on 3 of 4
    states. Gate screens no longer change the weights; a resumed run recomputes them from the last periodic screen.
  - The 3x3x3 at +10% got the same weight as a puzzle at its teacher's length (the floor, 0.1), while David's Gear took
    59%. Now `--floor 0.03` and `--weight-cap 0.5`. On the 119-min screen: 3x3x3 10.6% (was 5.4%), Tangram 19.1%
    (9.7%), Helicopter 5.7%, David's Gear 52.1% (58.5%), the four learned puzzles 3.1% each (5.3%).
  - The excess length compares only the states both solved (the old mean mixed 14 student states with 16 teacher
    states). Screens keep each state's result.
- **David's Gear diagnosis** (the paused network, step 103,321; the screen's 16 states, beam 1,024, 180 s, rung keys):
  - Student 15/16, 1,482 moves against the teacher's 1,165 on the 15 both solved (+27%; +19% without state 1,
    234 vs 116). The 119-min mean of 153.1 was a heavy tail plus the mixed-set comparison.
  - The search's structure is not the problem: student and teacher reach the last phase (orbit2_full, 164 actions) at
    the same step, 3-4, on every state. Every extra step is inside orbit2_full: typically 18 against 14, state 1 64
    against 26.
  - State 3 fails for want of values, not time: 78 steps in orbit2_full at 180 s, and with 540 s the search's whole
    200 steps, against the teacher's 14. orbit2_full also has the pilot's highest regret, 4.14.
  - The student's search takes about 2.1 s a step against the teacher's 0.08 (a 46-token transformer valuing 1,024 x
    164 children). That costs time but does not cause the failure.
  - So David's Gear needs better values in orbit2_full, i.e. training. Its large share of training is justified.
- **Resumed with the new weighting** (14:55; only job 15, outside the queue runner; the queue stays stopped). Plateau at
  211 min: gate not met (3x3x3 +14%, Helicopter +5.2%, David's Gear 4/4 +42%, Tangram +13%), learning rate x0.09.
  Plateau at 251 min: gate not met (David's Gear 3/4), so training ended: **step 138,807, 250.6 training min**.
  Samples per puzzle: David's Gear 86.4 M, Tangram 37.4 M, 3x3x3 31.4 M, the others 25-27 M.
- **Final screen** (16 states; excess on the states both solved):

  | Puzzle | Solved | Student | Teacher | Excess | 119 min |
  |---|---|---|---|---|---|
  | 2x2x2 | 16/16 | 10.94 | 10.94 | 0% | same |
  | Skewb | 16/16 | 8.38 | 8.38 | 0% | same |
  | Pyraminx | 16/16 | 14.38 | 14.19 | +1.3% | 14.25 |
  | 8-puzzle | 16/16 | 21.69 | 21.69 | 0% | same |
  | Helicopter | 16/16 | 50.69 | 48.19 | +5.2% | 50.81 |
  | 3x3x3 | 16/16 | 53.94 | 47.94 | +12.5% | 52.81 |
  | Tangram Extreme | 16/16 | 91.94 | 87.94 | +4.5% | 104.06 |
  | David's Gear | 13/16 | 114.8 | 77.3 | +49.9% | 14/16 |

  - The Tangram closed most of its gap (+18% to +4.5%) once its share of training doubled.
  - The 3x3x3 and Helicopter did not move in the last 130 min.
  - David's Gear is bimodal. 11 states are near the teacher (+13% on them). Five are lost in orbit2_full: three
    fail (states 3, 4, 5) and two are 268 vs 116 and 298 vs 59 moves.
  - Three times the samples of any other puzzle did not fix it, and its orbit2_full regret stayed at 4.0-4.2. At
    2.75 M, more training does not fix David's Gear's last phase.
- **Zero-shot on the held-out original Tangram** (2026-12-02; 32 piece tokens, phases frame 7 and pieces 783 actions;
  16 screen states, seed 1; no training on it). The networks supply every value; the puzzle's own ladder supplies only
  the phase split and the moves. Steps, mean over the states solved:

  | Beam | Teacher | Pilot 1 (8 puzzles) | Tangram Extreme specialist | Untrained (random weights) |
  |---|---|---|---|---|
  | 1,024 | 16/16, 16.7 | 16/16, 18.2 (+9%) | 16/16, 18.2 (+9%) | 16/16, 17.4 (+4%) |
  | 64 | 16/16, 17.1 | 16/16, 21.4 (+25%) | 16/16, 53.4 (+213%) | 16/16, 27.9 (+64%) |
  | 8 | 16/16, 17.3 | 16/16, 70.2 (+307%) | 16/16, 647.0 | 16/16, 185.6 (+976%) |
  | 1 (greedy) | 16/16, 19.3 | 15/16, 368.9 | 0/16 | 1/16, 556 |

  - At beam 1,024 the test means nothing: the puzzle is small enough that the search solves it even with random
    values. Narrow beams depend on the values.
  - There, the multi-puzzle network clearly beats random weights: +25% against +64% at beam 64, and 15/16 against
    1/16 greedy. So some of what it learned transfers.
  - The Tangram Extreme-only network is worse than random weights at every narrow beam. A single-puzzle network
    transfers negatively; the multi-puzzle one transfers positively, though far from the teacher.
  - Script: scratchpad zero_shot_tangram.py / zero_shot_w.py. 16 states and one seed, so these are indications.
  - Correction: the untrained network outputs one constant for every state, so its column is a search with no
    values at all, not a random heuristic.
- **Zero-shot on the held-out 24-puzzle** (5x5; 8 states, seed 1, 60 s each; no exact teacher at this size, so the
  Manhattan-distance heuristic is the reference). Slides, mean over the states solved:

  | Beam | Manhattan | Pilot 1 (trained on the 8-puzzle) | 15-puzzle specialist | Untrained |
  |---|---|---|---|---|
  | 1,024 | 8/8, 145.3 | 0/8 | 8/8, 127.0 | 0/8 |
  | 64 | 8/8, 260.3 | 0/8 | 8/8, 180.8 | 0/8 |
  | 8 | 8/8, 705.0 | 0/8 | 8/8, 562.3 | 0/8 |

  - The 15-puzzle specialist transfers from 4x4 to 5x5, beating Manhattan by 13-31%. The pilot, whose only tile
    puzzle is 3x3, solves nothing.
  - Its values still order states: rank correlation 0.96 with Manhattan on walks of depth 2-2,000 (the specialist
    0.99). But they are compressed, levelling off near 26 (the 8-puzzle's largest distance is 31), and wrong near the
    goal (depth 2: 5.2, depth 5: 4.9).
  - Scaling its values x2, x4 or x8 still solves 0/8 at beams 64 and 1,024. So the trouble is its ranking of
    neighbouring states and its values near the goal, not their scale.
- **The 6x6x6 was not tested.** The network needs the designer's phases and a built ladder. The 5x5x5's ladder
  already failed to train, and the pilot has seen no cube above 3x3x3, so 0 solved is expected. It is better tested
  after the full run, which includes the 5x5x5.

## 8. Rule 6: rungs that are subgroups (2026-12-02, design only, nothing trained)

**Why.** The designer's rungs (`deeprubik/ladder/design.py`) all say "solve these pieces". So every later rung must keep them
solved, which on a cube needs 3-cycle macros. The 5x5x5 v2 edge rung mixed in ~151 macro actions and no network learned
it; every rung that trained mixed in 7-24. The 6x6x6 would need more such rungs. Asked by the user: "find a solution
that works so that we can have 6 by 6 in the training as well".

**The idea** (`deeprubik/ladder/subgroup_chain.py`, `scripts/design_subgroup_chain.py`). A rung's goal is "the state can now be
finished with fewer kinds of move": a chain G = H_0 > H_1 > ... > 1 of subgroups generated by powers of the moves.
Rung i solves H_i -> H_{i+1} with H_i's own moves: single turns or half turns, so walks mix fast however many rungs
come before. Thistlethwaite's and Kociemba's 3x3x3 methods and the big-cube reductions are chains of this kind. Here
the chain is found from the move tables alone:
- *move classes*: one per generator with its powers. With `--basis slices` (the default), each axis's generators are
  re-chosen as the smallest-support elements of that axis's (commuting) group: its single layers. The cubing.js
  exports give each move as one side of a cut, i.e. a block of layers. On the wide-move basis the 6x6x6 lattice had a
  gap from 2^320 to 2^139, so no chain fit the cap; on single layers it is smooth.
- *cells*: classes of one kind (same points moved per orbit) on one axis (a connected component of "commute"), each
  restricted as a whole to all / half turns / none. A subgroup is one level per cell.
- *sizes, exact and visible*: Schreier-Sims (sympy's randomised version for the search, its deterministic one to
  recount the chosen chain). Identical-looking centres make the labelled order overcount: the visible count is
  |H| / |H n K0|, K0 the colour-preserving elements. It is computed from the stabiliser of the distinguishable points
  (pieces found across orbits: a wing's two stickers lie in two orbits), by the alternating-group product formula
  when it provably applies, else by sympy's subgroup search. Checked: 3x3x3 2^65.23, 4x4x4 7.40e45 (exact
  integer), 5x5x5 2^247.32, 6x6x6 2^386.00. A rung's size is visible(H_i) / visible(H_{i+1}), an exact number where
  rule 5's estimate was a lower bound (it missed the v2 edge rung by ~20 bits).
- *the chain*: a learned rung at most 2^64 (rule 5's cap), a table at most 10^7. Small lattices are measured whole
  and solved by dynamic programming (objectives: fewest learned rungs; fewest rungs; least predicted cost). Large ones
  use a lazy beam search: one-cell restrictions as deep as the cap allows; axis symmetry used only after sampled
  subgroups confirm it.

**Results** `[measured 2026-12-02, data/corpus/designs/*_chain.log and *_slices.log]`:

| puzzle | lattice | chain | predicted moves (counting bound) |
|---|---|---|---|
| 3x3x3 | 27, whole | Thistlethwaite rediscovered: tables of 2,048 / 1,082,565 / 29,400 / 663,552 | 33 |
| 4x4x4 (wide moves) | 19,683, whole | **8 tables, no learned rung** (or 3 learned rungs, 43 predicted) | 68 |
| 4x4x4 (slices) | 729, whole | 9 tables, no learned rung (or 3 learned rungs, 62 predicted) | 100 |
| 5x5x5 (wide moves) | 729, whole | 4 learned (2^51.2, 2^60.7, 2^61.0, 2^61.3) + table 9,216 | 90 |
| 5x5x5 (slices) | 729, whole | 4 learned (2^59.7, 2^63.1, 2^62.2, 2^62.4) | 124 |
| 6x6x6 (slices) | 19,683, lazy (361 measured, 16 min) | 6 learned (2^61.8, 61.8, 62.9, 57.5, 60.5, 63.0) + table 403,200 | 249 |

On the 5x5x5 the lazy search found the same shape as the full one (4 learned + 1 table). Predicted moves are the
counting bound (bits / log2 actions x mean action cost): real ladders have run 1.5-2x above it.

**Open before anything is built (step 3):**
- *Hidden factors.* Colouring each piece by the smaller group's orbits can miss a parity: on Thistlethwaite's third
  step it shows 4,900 colourings for 29,400 cosets (factor 6, the corner tetrad twist and parity). Table rungs can
  measure it exactly (table size against the exact index) and pass the missing elements on as Schreier-generator
  macros, as the ladder builder already does. For learned rungs, sympy's subgroup search was too slow (more than 10
  min on the first 5x5x5 rung). A learned rung can avoid the question if it sees the whole state and its goal is an
  exact membership test.
- *Identical centres in the goal test.* In most rungs the smaller group keeps fewer colour-preserving centre
  permutations than G does (5x5x5: 2^53.0 in G, 2^41.7 after rung 0). So "can H finish this visible state" is not one
  sift of the decoded labels: it must allow any relabelling of identical centres (a matching or backtracking sift).
- Mixing of the chosen rungs is expected to be fast (single moves) but is not yet measured.

### 8.1 Exact goals (2026-12-03): the 5x5x5 has no exact chain in either lattice

A rung trained on the coset colouring (each point coloured by its orbit under <H_{i+1}, K0>, K0 the swaps of
look-alike pieces) stops on every state that shows the goal colouring. That is the subgroup only when the step's
*hidden factor* (visible cosets / colourings that H_i reaches) is 1. `colouring_count` measures it by an
orbit-stabiliser chain; `StepChecker` and `exact_chain` keep only exact steps; `scripts/check_subgroup_steps.py`
sweeps a whole lattice on all cores. Checks: Thistlethwaite's phase 3 has factor 6 (the corner tetrads), the 2x2x2
rule-6 ladder solves 200/200, the 3x3x3 table rung lands in its subgroup 300/300.

The first 5x5x5 chain (4 learned + table) had factors 1, 2, 39,200 and 2e10 on its four learned rungs: its centres are
look-alike (four X- and four T-centres of each colour) and half-turn subgroups split them, and half-turn subgroups
also hide tetrad-like structure in the other pieces. Colouring look-alike centres by their real colour (a goal *set*)
does not cure it (factors 1, 2, 32, 2e7). Sweeps of every step (1,796 outer+wide, 1,717 single-layer, up to axis
symmetry): exact steps reach down from the top only to 2^196 (2^185 single-layer), and up from solved only to the
outer-turns group, 2^65. The reduction middle has no exact step in either lattice, so no 5x5x5 ladder of this kind
is correct. The way through is a goal test that is exact by construction: middle rungs that see the whole state and
test membership of the subgroup (allowing any swap of look-alike centres). Not built; awaiting the user.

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
