# Levers

Every setting of the pipeline that can be turned from the command line, and what it changes. This page is written by `python -m deeprubik info levers --markdown docs/levers.md` from the code, so change the code, not the page.

Levers are written as one string, joined by `_`, in any order: `512H_2B_nobn`. Names ignore case, whole numbers may end in K or M, and what is not mentioned keeps its default. The idea and the format are DeepXube's (https://github.com/forestagostinelli/deepxube, MIT licence).

| Group | Used by | What it sets |
| --- | --- | --- |
| [nnet.resnet_fc](#nnetresnet_fc) | --net of train rung, train shape and train whole | The size of a residual network: what it can represent, against the time of every search step. |
| [nnet.tokens](#nnettokens) | --net of train tokens and train distil | How large the token network is, and which groups of tokens it reads. |
| [search.beam](#searchbeam) | the search of a value network; its settings follow the tests and the acceptance test | How a value network is searched: solution length and reliability against time. |
| [search.beam_q](#searchbeam_q) | --search of evaluate | How a Q-and-V network is searched. |
| [search.beam_phased](#searchbeam_phased) | --search of accept, train whole and train tokens | How a whole-puzzle network is searched. |
| [updater.davi](#updaterdavi) | --up of train rung and train shape (--kind v) | Where a value network's training states and targets come from. |
| [updater.qv](#updaterqv) | --up of train rung and train shape (--kind qv) | Where a Q-and-V network's training states and labels come from. |
| [updater.whole](#updaterwhole) | --up of train whole | Where a whole-puzzle network's training states and targets come from. |
| [updater.token_q](#updatertoken_q) | --up of train tokens | Where the targets of a token network come from when it learns by itself. |
| [goal.landing](#goallanding) | --goal of train rung | Where the walks of a landing-aware rung start: how scrambled the next rung is. |
| [trainer](#trainer) | --tr of every train command | How a network is fitted to the data its updater makes. |
| [rounds](#rounds) | --rounds of train rung, train shape and train whole | How long a run is, how it is tested, and when it stops early. |
| [rounds.many](#roundsmany) | --rounds of train tokens | The same for token networks, which may be tested on many puzzles. |
| [tests](#tests) | --tests of train rung and train shape | How a network of one environment is tested, and which signs of progress keep its training going. |
| [rung.states](#rungstates) | --states of train rung | The states a rung's network is judged on, and those its own searches start from in training. |
| [rung.compare](#rungcompare) | --states of compare networks | Which states the networks are compared on, and how they search. |
| [shape](#shape) | --shape of train shape | Where the walks of a shape network start and which states it is tested on. |
| [task](#task) | --task of train tokens | The training walks of a task and the potential its network's output is added to. |
| [distil.fit](#distilfit) | --fit of train distil | How the student is fitted to its teachers. |
| [distil.states](#distilstates) | --states of train distil | Which states the student learns from. |
| [distil.steer](#distilsteer) | --steer of train distil | Which puzzles, and which of their rungs, get the training. |
| [distil.stop](#distilstop) | --stop of train distil | When the run ends. |
| [distil.check](#distilcheck) | --check of train distil | How the student is measured. The time this takes is not training time. |
| [auto](#auto) | --design of auto and analyse | The whole run: which ladder is designed, by which rules (`deeprubik.ladder.design`), and what happens when it fails. |
| [auto.train](#autotrain) | --train of auto | The autopilot's rules: how a rung is tested, when its training stops, and what is changed when it is stuck. |
| [accept](#accept) | --test of accept and auto | The protocol's numbers. Two reports compare only if these are the same. |

## nnet.resnet_fc

The size of a residual network: what it can represent, against the time of every search step. Used by: --net of train rung, train shape and train whole.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>H` | `1K` | width of every layer |
| `<int>B` | `4` | residual blocks of two layers each |
| `bn \| nobn` | `bn` | batch normalisation after every linear layer |

## nnet.tokens

How large the token network is, and which groups of tokens it reads. Used by: --net of train tokens and train distil.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>D` | `192` | width of a token |
| `<int>L` | `4` | attention blocks of the encoder |
| `<int>H` | `8` | attention heads; the width of one must be a multiple of 8 |
| `<int>ff` | `4` | width of the feed-forward layers, in token widths |
| `<int>de` | `32` | width of the learned description of what an action does to a token |
| `<int>hid` | `128` | width of the last layer of the advantage head |
| `home \| nohome` | `nohome` | stickers also show how far they are from home, and children how that changed |
| `gen \| nogen` | `nogen` | a token per turning region, with its axis and what it turns |
| `<int>DL` | `0` | cross-attention blocks of the action tokens; 0 is a small MLP per action |
| `<int>dd` | `96` | width of an action token |
| `<int>dh` | `4` | attention heads of the action tokens |
| `pc \| nopc` | `nopc` | a token per piece slot instead of per sticker, so the network need not find out which stickers make a piece |

## search.beam

How a value network is searched: solution length and reliability against time. Used by: the search of a value network; its settings follow the tests and the acceptance test.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>B` | `4096` | states kept per step. Wider beams find shorter solutions and fail less; time grows with the width |
| `<float>W` | `0.3` | weight on the cost so far in f = W * g + h: 0 is greedy, 1 trusts the values fully |
| `<int>first` | `0` | a quick try with this beam before the full width, whose solution is kept however long it is: faster, but solutions can be several times longer; 0 is off |
| `<int>x` | `8` | factor on the width each time a beam finds nothing |
| `<int>max` | `32768` | widest beam tried |

## search.beam_q

How a Q-and-V network is searched. Used by: --search of evaluate.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>B` | `1024` | states kept per step |
| `<float>W` | `0.3` | weight on the cost so far in f = W * g + h: 0 is greedy, 1 trusts the values fully |
| `<int>R` | `4` | children made per step, in beam widths, and ranked again by V: 1 trusts Q alone, more repairs what Q ranks wrongly among siblings |
| `<int>x` | `4` | factor on the width when the first beam finds nothing |
| `<float>rc \| norc` | `norc` | search again with a 4 times longer shortlist when a solution costs more than this many times V(start), and keep the cheaper |

## search.beam_phased

How a whole-puzzle network is searched. Used by: --search of accept, train whole and train tokens.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>B` | `4096` | states kept per step |
| `<float>W` | `0.3` | weight on the cost so far in f = W * g + h: 0 is greedy, 1 trusts the values fully |
| `<int>R` | `2` | with a Q head: children kept by Q, in beam widths, and ranked again by V; 1 trusts Q alone |
| `q \| noq` | `q` | let the Q head pick the children when the network has one; noq values every child by V |
| `<float>ahead` | `0.125` | share of the beam kept for states of the most advanced phase; 0 ranks by f alone, 1 puts the most advanced phase first |
| `rk \| nork` | `nork` | count states as the same when they agree on their phase's slots and the earlier ones |
| `<float>bud \| nobud` | `nobud` | most children per kept state and step, so a phase with many actions keeps fewer states and every step takes about as long |
| `<int>x` | `8` | factor on the width when a beam finds nothing |
| `<int>max` | `32768` | widest beam tried |

## updater.davi

Where a value network's training states and targets come from. Used by: --up of train rung and train shape (--kind v).

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>st` | `400K` | training states made per update; more gives fresher, more varied data and slower updates |
| `<int>w` | `30` | longest random walk, in actions; must be long enough to mix the pieces, or the network's values flatten beyond it (the autopilot measures it) |
| `<int>wmin` | `5` | longest walk at the start of a curriculum |
| `<float>cur` | `0.0` | minutes over which the longest walk grows from wmin to w, so values near the goal settle first; 0 is off |
| `<int>wk` | `0` | keep every state along this many walks of w moves instead of the last state of each walk: far cheaper where moves are slow to work out (bandaged puzzles); 0 is off |
| `ub \| noub` | `ub` | cap every target by the cost of the walk that made the state |
| `one \| lhbl \| search1` | `one` | how targets are made: from one action, backed up from a search (LHBL), or from one action on the search's states |
| `<int>se` | `20` | states expanded by each of those searches: the horizon |
| `<float>sw` | `0.3` | their weight on the cost so far: 0 greedy best-first, 1 A* |
| `<float>ss` | `0.2` | share of an update's states taken from those searches; near 1 the values drift high |
| `<int>sc` | `131072` | children valued at once by those searches; lower it if memory runs out |
| `<int>ps` | `0` | beam searches per update whose solution paths are used as labels; 0 is off |
| `<int>pw` | `1024` | beam width of the path searches |
| `<float>pt` | `2.0` | seconds allowed for each path search |
| `<float>pshare` | `0.15` | share of every batch drawn from the labelled path states |
| `<int>pbuf` | `100K` | labelled path states kept |
| `<int>tc` | `8192` | states whose targets are computed at once; lower it if memory runs out |

## updater.qv

Where a Q-and-V network's training states and labels come from. Used by: --up of train rung and train shape (--kind qv).

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>st` | `400K` | training states made per update; more gives fresher, more varied data and slower updates |
| `<int>w` | `40` | longest random walk, in actions |
| `<int>wmin` | `5` | longest walk at the start of a curriculum |
| `<float>cur` | `0.0` | minutes over which the longest walk grows from wmin to w, so values near the goal settle first; 0 is off |
| `<int>wk` | `0` | keep every state along this many walks of w moves instead of the last state of each walk: far cheaper where moves are slow to work out (bandaged puzzles); 0 is off |
| `teacher \| self` | `teacher` | who labels the states: a trained value network, or the network's own target copy |
| `<float>anchor` | `0.0` | with self labels: share of the walk states the teacher still labels |
| `<int>pool` | `0` | labelled walk states kept across updates (teacher labels only); 0 uses each update's own |
| `<float>sfrom` | `5.0` | minutes of training before the network's own searches feed the buffer |
| `<int>sn` | `24` | Q searches per update; 0 is off |
| `<int>sb` | `1024` | their beam width |
| `<int>sr` | `4` | their shortlist, in beam widths |
| `<float>sw` | `0.3` | their weight on the cost so far |
| `<float>sec` | `6.0` | seconds allowed for each search |
| `<float>ss` | `0.5` | share of every batch drawn from the states those searches visited |
| `<int>rb` | `1M` | visited states kept in the replay buffer |
| `<float>vw` | `1.0` | weight of V's error in the loss |
| `<float>cw` | `1.0` | weight of the error of Q with each state's mean removed: the ranking of a state's actions |

## updater.whole

Where a whole-puzzle network's training states and targets come from. Used by: --up of train whole.

| Lever | Default | What it does |
| --- | --- | --- |
| `unshaped \| pieces \| gated \| smooth` | `unshaped` | the potential the network's output is added to: nothing (plain value iteration), every unsolved slot, the current rung's slots, or those scaled so that rungs join up |
| `<float>wf` | `3.5` | walks are this many times the measured mixing length of a rung's actions |
| `<int>wmin` | `10` | shortest longest-walk of a phase |
| `<int>wmax` | `400` | longest walk of a phase |
| `<float>ex` | `0.25` | share of the states that also take a few actions their phase allows, with a mask looser than rung, so the network sees what the search can step into |
| `<int>exn` | `3` | most of those extra actions |
| `<int>st` | `200K` | training states made per update |
| `bellman \| teacher` | `bellman` | who says what a state costs: the network itself, or a teacher (the ladder) |
| `<int>kids` | `4` | teacher: random children trained on with each state, besides the teacher's best one |
| `double \| nodouble` | `nodouble` | the online network chooses the action of a target, the target copy values it |
| `twin \| notwin` | `notwin` | two networks, each valuing the children the other chooses |
| `twinA \| twinMean` | `twinA` | the twin's value in a search: one network alone, or the mean of both |
| `<float>cw` | `1.0` | with double or twin: share of a target that is the other network's value of the chosen child; the rest is the chooser's own |
| `<int>tc` | `4194304` | children valued at once for the targets; lower it if memory runs out |

## updater.token_q

Where the targets of a token network come from when it learns by itself. Used by: --up of train tokens.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>st` | `32768` | training states per update, shared by the puzzles drawn |
| `<int>ppu` | `4` | puzzles drawn per update when there are several |
| `<int>top` | `4` | actions per state chosen as the network's best ... |
| `<int>ex` | `4` | ... and chosen at random among the phase's actions |
| `<int>all` | `0` | a phase with at most this many actions has every action chosen, so its targets are value iteration's; 0 is never |
| `minTop \| greedy` | `minTop` | the target of V: the least of the top choices', or the greedy choice's alone |
| `<float>rw` | `0.0` | weight of a loss on the order of each state's chosen actions; the other losses weigh every action alike, but a search only needs the best few in the right order |
| `<float>rt` | `0.15` | its temperature, in mean action costs: smaller looks only at the very best actions |
| `<int>hz` | `1` | 2 looks one action further for a cheaper way (limited-horizon targets) |
| `<int>ht` | `8` | horizon 2: children per state, the network's best, whose own actions are valued ... |
| `<int>hi` | `4` | ... over this many of those actions, the network's best |
| `<int>bc` | `131072` | most states times actions in a training step; lower it if memory runs out |

## goal.landing

Where the walks of a landing-aware rung start: how scrambled the next rung is. Used by: --goal of train rung.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>nw \| nonw` | `nonw` | longest scramble of the next rung, in its own actions; by default as long as the walks it was trained with |
| `<float>nss` | `0.25` | share of the starts with the next rung solved, so the network sees landings that finish both rungs at once (what a short scramble needs) |

## trainer

How a network is fitted to the data its updater makes. Used by: --tr of every train command.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>bs` | `8192` | training examples per step |
| `<int>it` | `100` | training steps per update; more reuses each update's data longer |
| `<int>mu` | `100` | updates to train for, when no time is given |
| `<float>lr` | `0.001` | learning rate at the start |
| `decay \| cosine \| flat` | `decay` | how the learning rate falls: by dec every step, along a half cosine to min over the run, or not at all |
| `<float>dec` | `0.99995` | factor on the learning rate per step (schedule decay) |
| `<float>min` | `0.05` | share of the learning rate left at the end of the run (schedule cosine) |
| `<float>lt` | `0.06` | refresh the target copy when the loss is below this; lower waits for a better fit before bootstrapping from it |
| `onLast \| onMean` | `onLast` | which loss that is: the last step's, or the update's mean, steadier when batches come from different puzzles |
| `<int>fs` | `2` | ... or after this many updates without a refresh; higher is steadier and slower |
| `<float>tau` | `0.0` | after the first refresh, let the target copy follow the network as a running average with this rate instead of being replaced; 0 is off |
| `<float>clip` | `0.0` | largest gradient norm of a step; 0 is no limit |
| `<float>wd` | `0.0` | decoupled weight decay (AdamW); 0 is plain Adam |
| `amp \| noamp` | `amp` | 16-bit arithmetic on the GPU: faster, slightly rounded values |
| `<int>ts` | `500` | walk states the network is tested on by greedy rollout |
| `<int>te` | `5` | updates between two tests; 0 tests only after the last update |
| `<int>ck` | `5` | updates between two saves |
| `<int>seed` | `0` | seed of the network's first weights and of the training data |

## rounds

How long a run is, how it is tested, and when it stops early. Used by: --rounds of train rung, train shape and train whole.

| Lever | Default | What it does |
| --- | --- | --- |
| `<float>min` | `180.0` | training time, over every start of the run; tests do not count |
| `<float>round` | `10.0` | training between two tests |
| `<int>n` | `16` | deep scrambles each test solves, always the same ones |
| `<float>sec \| nosec` | `nosec` | longest a test state may take; by default worked out from the puzzle's size |
| `<int>gu` | `4` | end a test once this many states were tried and none was solved |
| `<int>pl` | `3` | stop when every test state is solved and this many tests in a row brought no gain; 0: never |
| `<float>gain` | `0.01` | how much shorter the mean solution must get to count as a gain |
| `<float>keep` | `0.0` | also keep a copy of the network every this many minutes, to compare networks of equal training time; 0 is off |
| `<int>seed` | `1` | of the test scrambles |

## rounds.many

The same for token networks, which may be tested on many puzzles. Used by: --rounds of train tokens.

| Lever | Default | What it does |
| --- | --- | --- |
| `<float>min` | `180.0` | training time, over every start of the run; tests do not count |
| `<float>round` | `10.0` | training between two tests |
| `<int>n` | `16` | deep scrambles each test solves, always the same ones |
| `<float>sec \| nosec` | `nosec` | longest a test state may take; by default worked out from the puzzle's size |
| `<int>gu` | `4` | end a test once this many states were tried and none was solved |
| `<int>pl` | `3` | stop when every test state is solved and this many tests in a row brought no gain; 0: never |
| `<float>gain` | `0.01` | how much shorter the mean solution must get to count as a gain |
| `<float>keep` | `0.0` | also keep a copy of the network every this many minutes, to compare networks of equal training time; 0 is off |
| `<int>seed` | `1` | of the test scrambles |
| `until \| nountil` | `nountil` | stop at the first test in which every puzzle solves every state, and note the minutes: how fast a pretrained network adapts, against a fresh one |

## tests

How a network of one environment is tested, and which signs of progress keep its training going. Used by: --tests of train rung and train shape.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>B` | `1024` | beam width of the tests; a narrow beam shows flaws in the values that a wide one hides |
| `<float>wt` | `0.3` | their weight on the cost so far |
| `cost \| targets \| values` | `cost` | what must have settled before training stops early: the cost of the solutions; also the training targets; or also the values over the costs |
| `<float>tg` | `0.01` | rule targets: go on while the mean training target grows by more than this share |
| `<float>cg` | `0.02` | rule values: go on while values / costs rises by more than this |
| `<float>near` | `0.02` | rule values: the best network is the latest within this share of the least cost, since its values have propagated further |

## rung.states

The states a rung's network is judged on, and those its own searches start from in training. Used by: --states of train rung.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>fst` | `64` | other states, on which install compares it with the ladder's network |
| `<int>dmin` | `2K` | shortest scramble behind such a state, in moves |
| `<int>dmax` | `5K` | longest scramble behind such a state, in moves |
| `<int>starts` | `96` | states the searches of a Q-and-V network start from while it trains; 0: walks only |
| `<int>tseed` | `100` | seed of those |

## rung.compare

Which states the networks are compared on, and how they search. Used by: --states of compare networks.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>n` | `16` | states after deep scrambles |
| `<int>seed` | `1` | of those scrambles |
| `<int>sseed` | `20261216` | of the short scrambles |
| `<int>short` | `10` | fewest moves of a short scramble; there are three of 10, 12, 15 and 20 moves each |
| `<int>few` | `11` | a probe has at most this many slots wrong |
| `<int>nB` | `256` | beam that shows where the values are wrong |
| `<int>B` | `4096` | beam the solver uses |
| `<float>wt` | `0.3` | weight on the cost so far |
| `<float>nsec` | `60.0` | longest a narrow search may take |
| `<float>sec` | `90.0` | longest a wide search may take |

## shape

Where the walks of a shape network start and which states it is tested on. Used by: --shape of train shape.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>pool` | `0` | walks start from this many random home-shape states instead of from the solved one, so the goal is seen in its spread of twists and arrangements; 0 is off |
| `<int>pr` | `30` | random home-puzzle moves behind each of them |
| `sim \| deep` | `sim` | the test states: the simulator's own scrambles, or walks of prop proposed moves, which are far harder |
| `walks \| far` | `walks` | where the searches of a Q-and-V network start while it trains: the ends of its walks, or deep walks of prop proposed moves |
| `<int>prop` | `40K` | moves proposed in a deep walk; the blocked ones are skipped |

## task

The training walks of a task and the potential its network's output is added to. Used by: --task of train tokens.

| Lever | Default | What it does |
| --- | --- | --- |
| `unshaped \| pieces \| gated \| smooth` | `unshaped` | the potential the network's output is added to: nothing (plain value iteration), every unsolved slot, the current rung's slots, or those scaled so that rungs join up |
| `<float>wf` | `3.5` | walks are this many times the measured mixing length of a rung's actions |
| `<int>wmin` | `10` | shortest longest-walk of a phase |
| `<int>wmax` | `400` | longest walk of a phase |
| `<float>ex` | `0.25` | share of the states that also take a few actions their phase allows, with a mask looser than rung, so the network sees what the search can step into |
| `<int>exn` | `3` | most of those extra actions |

## distil.fit

How the student is fitted to its teachers. Used by: --fit of train distil.

| Lever | Default | What it does |
| --- | --- | --- |
| `<float>min` | `120.0` | minutes of training; with the stop rule plateau only a safety limit |
| `<float>lr` | `0.0005` | learning rate after the warm-up |
| `<float>lrmin` | `0.05` | share of it left at the end of the half cosine (stop rule clock) |
| `<int>warm` | `300` | steps over which the learning rate rises |
| `<int>bs` | `2048` | states per optimiser step, made of micro-batches of one puzzle each |
| `<int>mt` | `200K` | most states times piece tokens in a micro-batch, for the GPU's memory: 200k suits a 12 GB card at 2.75 M parameters, 80k at 16.8 M |
| `<float>qw` | `0.0` | weight of the Q head's loss; 0 trains V only |
| `<float>qa` | `0.5` | within it, the weight of Q's level against the order of siblings: the fast search compares children of different parents |
| `<float>rw` | `0.2` | within it, the weight of the listwise ranking loss |
| `<float>rt` | `0.15` | that loss's temperature, in the phase's mean action costs |
| `<float>best` | `0.25` | share of the children V is fitted to that are the teacher's choice; the rest are random |
| `mixDraw \| mixQuota` | `mixDraw` | how a step is shared: each micro-batch's puzzle drawn by weight (a puzzle of few tokens then fills a whole step), or every step holding each puzzle's share of the states |
| `<int>mm` | `128` | quota: a puzzle whose share is smaller joins a step with this many states, by chance |
| `<float>nlr` | `1.0` | learning rate of tensors the --init network did not have, against the others' |
| `<float>wd` | `0.01` | decoupled weight decay (AdamW) |
| `<float>clip` | `1.0` | largest gradient norm of a step |
| `compile \| nocompile` | `nocompile` | torch.compile the encoder (Linux only) |
| `<int>seed` | `0` | seed of the network's first weights and of the draws |

## distil.states

Which states the student learns from. Used by: --states of train distil.

| Lever | Default | What it does |
| --- | --- | --- |
| `teacherOnly \| studentToo \| frontier` | `teacherOnly` | besides the walks: the teacher's search states, collected once; also those of the student's own searches every round; or also what those searches choose from, kept in a replay buffer |
| `<int>st` | `200K` | walk states labelled per puzzle and round |
| `<float>rmin` | `10.0` | minutes of training per round of labelled states |
| `<int>ts` | `4` | scrambles the teacher searches |
| `<float>tk` | `0.02` | share of the states it values that are kept |
| `<int>tcap` | `200K` | most of those per puzzle |
| `tsame \| notsame` | `notsame` | a resumed run keeps the teacher states it has, even if they were collected unevenly |
| `<float>own` | `0.2` | share of the pool states drawn from the student's searches |
| `byV \| byQ` | `byV` | the student's search: V values every child, or the Q head shortlists and V cuts |
| `<int>B` | `64` | its beam |
| `<int>R` | `2` | by Q: children kept by Q, in beam widths, before V cuts them |
| `<float>sec` | `15.0` | most seconds of it per puzzle and round |
| `<int>os` | `2` | studentToo: most scrambles per puzzle and round |
| `<int>ocap` | `20K` | studentToo: most states per puzzle and round |
| `<float>start` | `0.0` | frontier: minutes of training before the searches start (an untrained network searches nothing useful) |
| `<float>one` | `8.0` | frontier: most seconds of one search, so that a lost one stops |
| `<int>ps` | `64` | frontier: states recorded per search step, of each kind (kept, unselected, shortlisted) |
| `<int>buf` | `500K` | frontier: states kept per puzzle over the rounds, oldest dropped first |
| `<int>bd` | `100K` | frontier: of those, labelled again each round |
| `<int>bm` | `50K` | frontier: states needed before they are trained on |

## distil.steer

Which puzzles, and which of their rungs, get the training. Used by: --steer of train distil.

| Lever | Default | What it does |
| --- | --- | --- |
| `bySearch \| byRegret \| bySize` | `bySearch` | puzzles by what the screens show is left to learn; puzzles and rungs by their regret on held-out states (no search needed); or fixed shares, by the log of each rung's size |
| `<float>floor` | `0.03` | bySearch: least weight of a puzzle, so that none is forgotten |
| `<float>cap` | `0.5` | largest share of one puzzle |
| `<float>uni` | `0.3` | byRegret: share of the training spread evenly over puzzles, and by depth over rungs |
| `<float>noise` | `0.1` | byRegret: excess regret up to this counts as none |
| `<int>win` | `3` | byRegret: diagnostics averaged |

## distil.stop

When the run ends. Used by: --stop of train distil.

| Lever | Default | What it does |
| --- | --- | --- |
| `clock \| plateau` | `clock` | at the time limit; or when learning stops paying, whatever the puzzles |
| `<float>from` | `60.0` | plateau: no stop before this many minutes |
| `<int>pat` | `2` | plateau: diagnostics in a row without a gain |
| `<float>gain` | `0.05` | plateau: least relative drop of the best waste that counts as one |
| `<int>drops` | `2` | plateau: times the learning rate drops before a plateau ends the run |
| `<float>drop` | `0.3` | plateau: factor of each drop |
| `<int>gs` | `4` | plateau: states per puzzle in the screen that decides |
| `<float>gx` | `0.05` | plateau: the run ends when every puzzle solves all of them at most this much longer than its teacher |

## distil.check

How the student is measured. The time this takes is not training time. Used by: --check of train distil.

| Lever | Default | What it does |
| --- | --- | --- |
| `<float>diag` | `30.0` | minutes between two diagnostics on held-out states |
| `<int>ds` | `300` | held-out states per phase |
| `<float>screen` | `120.0` | minutes between two screens, which solve scrambles |
| `<int>n` | `16` | scrambles per puzzle in a full screen |
| `<int>slow` | `4` | of the slow puzzles, in the screens between full ones |
| `<int>B` | `1024` | beam of the student and the teacher |
| `<float>tf` | `3.0` | time limit per scramble, in the puzzle's usual ones |
| `byV \| byQ` | `byV` | V values every child, or the Q head shortlists and V cuts |
| `<int>R` | `2` | by Q: children kept by Q, in beam widths, before V cuts them |

## auto

The whole run: which ladder is designed, by which rules (`deeprubik.ladder.design`), and what happens when it fails. Used by: --design of auto and analyse.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>r` | `7` | radius of the ball of short words the build makes the rungs' macros from; larger finds cheaper macros and takes far longer |
| `<int>pr` | `6` | the same for the ladder's design |
| `<int>tb` | `10M` | largest rung, in cosets, that gets an exact table instead of a network |
| `<float>sb \| nosb` | `nosb` | rule 5: largest learned rung solved with single moves, in log2 cosets; by default no cap (64 for a subgroup ladder) |
| `<float>mb \| nomb` | `nomb` | rule 5: largest learned rung solved with macros, in log2 cosets |
| `<int>mixhi \| nomixhi` | `nomixhi` | rule 5: most random actions a learned rung's walks may need to mix |
| `moves \| slices` | `moves` | rule 6: what generates the subgroups, the puzzle's moves or its single layers |
| `fewlearned \| fewrungs \| cheap` | `fewlearned` | rule 6: what the chain has fewest of: learned rungs, rungs, or moves |
| `known \| noknown` | `noknown` | rule 6: choose the chain among the steps already measured (python -m deeprubik check steps), for lattices where the search over all of them takes too long |
| `<int>mixlo \| nomixlo` | `nomixlo` | rule 7: a learned rung's macros are the cheapest whose walks still mix in at least this many actions, so they do not get lost; 7 or more |
| `<int>rep` | `2` | times the rungs that failed the acceptance test are trained again |
| `<float>repmin` | `60.0` | training per failing rung each time |
| `whole \| build` | `whole` | end after building the macros, phases and exact tables, or go through to the test |

## auto.train

The autopilot's rules: how a rung is tested, when its training stops, and what is changed when it is stuck. Used by: --train of auto.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>ts` | `32` | test states: deep scrambles with the earlier rungs solved |
| `<int>fst` | `64` | other such states for the final test |
| `<int>dmin` | `2K` | shortest scramble behind a test state, in moves |
| `<int>dmax` | `5K` | longest scramble behind a test state, in moves |
| `<int>seed` | `1` | seed of the test states |
| `<float>rm` | `5.0` | training minutes between two tests |
| `<int>eB` | `4096` | beam width of the tests |
| `<float>eW` | `0.3` | their weight on the cost so far |
| `<float>es` | `15.0` | seconds per test state on a rung of up to em moves, in proportion for more |
| `<int>em` | `72` | ... that number of moves |
| `<int>gu` | `8` | a test stops early when none of its first states is solved |
| `<float>eshare` | `0.5` | ... or, once a state has failed, after this share of the round's training time |
| `<int>ff` | `8` | the final test stops once this many states have failed |
| `<float>target` | `1.0` | share of test states solved that ends phase A |
| `<float>min` | `120.0` | training minutes per rung at most |
| `<int>pt` | `3` | phase B: tests without a gain before stopping |
| `<float>pg` | `0.01` | ... a gain is a mean cost lower by this share |
| `<float>cg` | `0.02` | ... and phase B goes on while values / costs still rises by more than this |
| `<float>cwarn` | `0.5` | a rung that ends below this values / costs is reported as compressed |
| `<float>keep` | `0.02` | the network kept is the latest within this share of the best mean cost |
| `<float>wf` | `3.5` | longest walk = this times the number of actions in which walks mix |
| `<int>wlo` | `10` | ... but at least this long |
| `<int>whi` | `400` | ... and at most |
| `reach \| noreach` | `reach` | check that the rung's actions reach the test states, and add bridge words where they do not |
| `<int>rc` | `40` | bridge words drawn per round |
| `<int>rb` | `4` | bridge words kept at most |
| `counter \| nocounter` | `counter` | let an earlier rung keep the hidden label in step instead, where one can |
| `<int>st` | `3` | phase A: tests without progress before a repair |
| `<int>ur` | `30` | ... and at least this many updates since the last one |
| `<int>xw` | `2` | repairs that lengthen the walks |
| `<float>wg` | `1.5` | ... by this factor |
| `<int>xa` | `1` | repairs that add actions |
| `<int>ag` | `2` | ... by this factor |
| `<int>xn` | `2` | repairs that start a larger network |
| `<int>wide` | `2K` | ... the width after the largest size class |
| `size \| nosize` | `size` | choose the network's size from the rung's; otherwise the network config's |

## accept

The protocol's numbers. Two reports compare only if these are the same. Used by: --test of accept and auto.

| Lever | Default | What it does |
| --- | --- | --- |
| `<int>n` | `100` | deep scrambles to solve |
| `<int>dmin` | `2K` | shortest scramble, in moves |
| `<int>dmax` | `5K` | longest scramble, in moves |
| `<int>seed` | `42` | seed of the scrambles |
| `<float>sec \| nosec` | `nosec` | pass 1: seconds per state; by default 60 s scaled by the puzzle's size |
| `<float>pass` | `0.9` | share solved in pass 1 that earns a second pass |
| `<float>sec2 \| nosec2` | `nosec2` | pass 2: seconds per state still unsolved; by default 300 s scaled |
| `<int>B` | `4096` | first beam width of a search; it is widened 8 times when it finds nothing |
| `<float>W` | `0.3` | weight on the cost so far in the searches |
| `<int>max` | `32768` | pass 1: widest beam |
| `<int>max2` | `131072` | pass 2: widest beam |
| `<float>gw` | `0.1` | pass 2: weight of its first, greedier search |
| `ff \| noff` | `ff` | end pass 1 once too many states have failed for a pass |
| `warm \| nowarm` | `warm` | one solve that is not timed first, so one-time GPU set-up is not charged to a state |
