# Plan: beat Stockfish from a rented consumer card

_2026-12-27, rewritten the same day after a read of the source. The morning version
ranked seven bets and put the network first. This one puts the engine first, because the
source shows the play engine uses about 2 % of the GPU it runs on, and adds a first
experiment that says whether the goal is reachable at all._

_2026-12-28: two measurements reorder the work. The search rule was most of the gap to
Lc0 at equal nodes, and PUCT closes it (E5). On a rented 5090 the engine runs 12-55 times
slower than Lc0 at the same net size (E3). The order is now: PUCT for play, the inference
path, then the network. See "Where we stand"._

## The goal, and what counts

**Our engine on one rented consumer GPU box (RTX 5090 class, about $0.5-0.7 per hour)
scores over 50 % against Stockfish 19 using every CPU core of that same box, same clock.**
Same box, same clock, same dollars: the comparison is what one rental buys either way.

**Intermediate goal (Pontus, 2026-12-27): stage S3, Stockfish 19 at full strength on one
thread, equal time.** The ceiling check showed Lc0 itself reaches S3 on such a box
(47 %) and not S4 (31-36 %), so S3 comes first and S4 stays the goal beyond it.

| stage | opponent | our side | status |
|---|---|---|---|
| S1 | Stockfish at 1 / 10 / 100 / 1000 nodes and `UCI_LimitStrength` 1320-2600 | 128 nodes | Read once, 40 games a rung (`bench/results/2026-12-27-ladders-and-swa.md`): level with `UCI_Elo` 2200 (48.75 %), 27.5 % against 2600, 83.75 % against 100 nodes, 25 % against 1,000 nodes |
| S2 | Stockfish full strength, 1 thread, with 1/100 then 1/10 of our time | fixed time | |
| S3 | Stockfish full strength, 1 thread, equal time | fixed time | **the intermediate goal**; Lc0's two large nets score 47 % here |
| S4 | Stockfish full strength, all cores of the box, equal time (10+0.1 and 60+0.6) | fixed time | the goal beyond S3; Lc0 scores 31-36 % here |

A stage is passed at 50 % or better over at least 400 paired games.

**The box, pinned (2026-12-28):** an RTX 5090 under a current desktop CPU, as rented for
the ceiling check (Ryzen 7 7800X3D, 16 threads, $0.40/h). Stockfish's strength depends on
the CPU and ours on the CPU and the card, and rented CPUs differ by a factor of three per
thread, so a stage is passed on that class of box. `bench/rent_bench.sh` measures the CPU
before a box is used.

Rules (confirmed by Pontus, 2026-12-27): Lc0's public data and published nets may be
used as labels and as teachers; the weights we play are trained by us; the search and
the engine are ours. Running Lc0 itself would be the cheapest way to meet S4 and is not
the project. Anything we learn that is new goes back to Lc0.

Narrowed by Pontus the same evening: **a student distilled from an Lc0 net is a test, not
the end goal.** It may be trained to measure what a net of a given size can reach and
whether our distillation works; the net a stage is passed with is not one of those.
Lc0's public game data (its search policy and results, as in warm-A2) stays in: it gets
the net going at far lower cost. The route is to learn what that data can teach, then go
further by self-play.

Not known: whether any network on one consumer card reaches S4. Lc0 is the existence
proof to check, and Phase 0 checks it before anything is built.

## Where we stand (2026-12-28)

The gap to Lc0, taken apart. Fixed nodes, 100 games a match, Lc0's `11258-96x8-se-5` net
(the same size as ours) unless said. Sources: `bench/results/2026-12-28-gap-to-lc0/` on
`puct-play`, `bench/results/2026-12-28-rental/` on `head-bench`.

| part of the gap | measured | status |
|---|---|---|
| The search, node for node, same net | Lc0's net inside our engine against Lc0 itself: our Gumbel search **-168 ± 56** at 800 nodes; PUCT **+42 ± 51** at 800 and **+31 ± 35** at 3200 | **closed by PUCT** (branch `puct-play`, no PR yet) |
| How the search scales | The Gumbel search stops gaining above 1600 nodes even with Lc0's net (3200 against 1600: -3 ± 58; with ours -16 ± 43). PUCT with our net, 3200 against 800: +230 ± 60. Lc0 gains +133 to +166 a doubling from 128 to 4096 | closed by PUCT |
| What PUCT is worth with our net | **+263 ± 67** at 800 nodes and **+392 ± 105** at 3200, against the Gumbel search at the same nodes | |
| The network | At one node (the raw policy) warm-A2 scores 16 % against Lc0's net of the same size, -283 ± 39. With PUCT on both sides: running | **open, Phase 2** |
| Nodes per second | mercury: level (PUCT 5.2k, Lc0 3.9-5.1k). Rented 5090: 20k at 32 leaves a call, 52k at 256, against Lc0's 0.64-1.12M | **open, E3** |

Order of work from here:

1. **PUCT is the search for play.** Make it the engine's default; the Gumbel search stays
   for self-play, where it was built to give policy targets from few simulations. Open:
   how wide a network call PUCT tolerates at equal nodes (running), and a forced win
   behind a move with almost no prior, which PUCT does not look at for a long time.
2. **The inference path on CUDA (E3).** On the hardware the goal names we deliver a few
   percent of the nodes Lc0 does. Nothing else is worth as much there.
3. **The network (Phase 2).** Unchanged in content; what it costs is now measured,
   transformers included.

## What the source says (measured 2026-12-27 unless dated)

| fact | number | where |
|---|---|---|
| Play search sends **one position per network call** | 287 nodes/s (warm-A2, 512 nodes, mercury, while a match shared the GPU) | `uci.py:352` builds `ChessSearch([self.pos])`; `mcts.rs` yields one leaf per `prepare()` |
| Lc0 on the same machine, same moment, similar net (96x8) | 3.9-5.1k nodes/s, still rising at 3 s | `lc0` Metal backend |
| The network alone on MPS, batched | 9.8-15.1k positions/s at batch 128-2048 (2026-11-12, idle) | `2026-11-12-mps-bridge-and-native-metal.md` |
| Stockfish 19, one thread, same machine | 332k nodes/s | |
| **A clock search keeps a third of its work** | `go movetime 4000`: the move came from a 358-node search that ended at 2.4 s; 4 s buys about 1160 nodes | `uci.py:226` restarts at 24, 48, 96, ... nodes, drops each tree, stops when the next round would overrun, and first scales the time by 0.7 |
| Nothing carries over between moves | no tree reuse, no pondering, `stop` ignored, no evaluation cache | `uci.py`, `mcts.rs` |
| Play inference is eager fp32 PyTorch from Python | BatchNorm unfolded, no compile, no fp16; `az-metal`, CUDA graphs and the packed bridge serve self-play only | `uci.py:359` |
| Value target is the game result only | `value_mix = 0.0` in warm-A and warm-A2; the store already holds Lc0's root Q for every position | checkpoint meta; `gamestore.py`, `train_supervised.py --value-mix` |
| The opening book caps a noise-off match at 480 games | about ±30 Elo, larger than the gains several items below are expected to give | `bench/openings-4ply.epd`, 240 lines |
| What a doubling of nodes was worth | +248, +100, +90, +59, +42 ±65 for 32 -> 64 -> ... -> 1024 (gen695, 2026-10-07) | `2026-10-07-what-search-is-worth.md` |
| warm-A2 over warm-A, noise off | +150 ±34 at 128 nodes, +101 ±32 at 1 node (400 games each) | `runs/mA/report.log` |

Three consequences the morning plan missed:

1. **The engine, not the network, is the first limit at a clock.** 287 nodes/s against
   Lc0's roughly 4.5k is four doublings, and the clock loop gives away one to two more.
   None of it needs training or a rented card.
2. **"More nodes buy little" has two explanations.** The 128-vs-512 match (`q512`) was
   to decide between value-head work and speed work. A flat result could equally mean
   the search stops scaling: Gumbel with sequential halving is built for tens of
   simulations, not thousands. The plan now separates the two (E5).
3. **Some architecture bets already have an in-house result.** At 6x96 in self-play the
   flat 9.6M-parameter policy head beat the convolutional head by 125 Elo, a narrowed
   head lost 133, and an attention trunk came last at -230
   (`2026-09-25-policy-head-round-robin.md`). That was 180 generations of self-play, not
   600M supervised positions, so it is a prior and not a verdict; but the flat head is
   the control in every comparison below, and a replacement has to beat it.

## How strength is measured

Strength at a clock is two curves multiplied: **Elo against nodes** for a net and a
search, and **nodes per second** for an engine on a machine.

- Elo(nodes) comes from fixed-node matches. They are immune to contention, so they can
  share a machine and run in parallel. (A contended clock match once read +137 where the
  idle one read +241.)
- Nodes per second is measured on an idle machine, per position, at the target clock.
- A clock match on an idle machine, one game at a time per GPU, confirms the product at
  each stage gate. It is the verdict, not the daily instrument.

Needed first (M1-M3 below): a larger book, one gauntlet script, and the curve for warm-A2.

## Phase 0: measure the target and the gaps (about $10 and a few days)

| # | experiment | what it decides |
|---|---|---|
| P0a | **Ceiling check.** On one rented 5090 box: Lc0 with three or four of its published nets (from about 10M to its largest transformer) against Stockfish 19 at 1 thread and at all cores, 100 games each at 10+0.1, one game at a time; 60+0.6 only for the net nearest parity | Whether S4 is reachable on this hardware by anyone; which net size sits at parity for each stage; the nodes per second our engine must reach. If Lc0's best net loses badly at all cores, S4 is redefined before any money goes into training |
| | _P0a result, 2026-12-27_ (`bench/results/2026-12-27-ceiling/README.md` on `head-bench`): RTX 5090 with a Ryzen 7 7800X3D (16 threads), $4.38. Lc0 0.32.1 with default settings against Stockfish 19, 100 games a pairing at 10+0.1. Against 14 threads: BT4 32.5 % (-127 ± 32), t3-512x15 35.5 % (-104 ± 26), t1-256x10 25.5 %; t3-512x15 again at 60+0.6: 30.8 % (-140 ± 31, 60 games). Against one thread: BT4 and t3-512x15 47.0 % each (-21 ± 34), t1-256x10 34.5 % | **S4 is not reached by Lc0 on this box; S3 is about parity for its two large nets.** The stop rule below applied: S3 is now the intermediate goal. Lc0 was not tuned for the card |
| P0b | **Engine gap.** Lc0 (96x8 and 112x9 distilled nets) against warm-A2, equal time, mercury idle; and Lc0's own Elo per doubling of nodes from 128 to 4096 | How much of our deficit is engine and how much is net; the reference for whether our search scales (E5) |
| | _P0b result, 2026-12-28_: done at fixed nodes instead of equal time, and with Lc0's net inside our own search to hold the net equal. See "Where we stand" | The search rule was the larger part at equal nodes; the net is what is left; on a 5090 the node rate is a third gap of its own |
| M1 | Replace the 240-line book with a standard few-thousand-line one (verify source and licence first) | Matches of 2000+ games, so ±15 Elo is measurable |
| M2 | `bench/gauntlet.sh`: frozen opponents (Lc0 small nets at fixed nodes, Stockfish rungs), fixed nodes, one Elo fit over the whole pool | One number per net, comparable across weeks (open since STATUS 2026-10-26) |
| M3 | Elo(nodes) for warm-A2 at 64 ... 4096 in the gauntlet; `q512` landed: warm-A2 at 512 nodes beat itself at 128 by +197 ± 41 (300 games, noise off), about 100 Elo per doubling. The ladders landed (`2026-12-27-ladders-and-swa.md`): at 128 nodes warm-A2 is level with Lc0's 112x9 net at about 12 nodes. Overnight 2026-12-27, Gumbel search: warm-A2 1600 against 800 +56 ± 44 and 3200 against 1600 -16 ± 43; Lc0's 96x8 net +133 to +166 a doubling from 128 to 4096; warm-A2 at 3200 nodes level with that net at 128. The curve has to be read again under PUCT | The baseline every later change is judged against |

## Phase 1: the engine (mercury, no training)

Cheapest first. Each item is judged by Elo(nodes) x nodes/s, and E2 also by what batching
costs at equal nodes.

| # | change | why | expected |
|---|---|---|---|
| E1 | **Done** (PR #4, `bench/results/2026-12-27-clock-search.md`). One search per move, sized from the measured speed, cut at the deadline | The move was chosen by a third of the nodes the clock paid for | **+392 ± 77 Elo** new against old at 10+0.1 (200 games); `go movetime 2000` went from 95-166 nodes to 562-565. Less at longer clocks, not measured |
| E2 | Many leaves per network call from one tree. **Step 1 done** (PR #5, `bench/results/2026-12-27-batched-leaves.md`): one leaf per root contender in each call, the same search to the last bit. **Step 2 done** (PR #6, `bench/results/2026-12-27-wide-leaves.md`): up to 16 leaves waiting per root move, a wider search. **Open:** calls larger than 32. The Gumbel search cannot fill them (22 positions a call when asked for 128 or 256); PUCT can (98 of 128, 143 of 256), and what that costs per node is being measured | Batch 1 was the reason for 287 nodes/s | Step 1: about 290 to 1,200-1,300 nodes/s on mercury, **+308 ± 62 Elo** against one leaf at 10+0.1. Step 2: 3,200-4,300 nodes/s, **+78 ± 41 Elo** against step 1 at 10+0.1 (200 games each). Lc0 ran a 96x8 net at 3.9-5.1k nodes/s on this machine, so the speed gap is closed to within the gate. At equal nodes (800) the wide search loses nothing 200 games can see: -12 ± 43 at 16 leaves per move, +17 ± 41 at 4 |
| E3 | **Now first.** Inference path for play: fold BatchNorm, fp16, compiled graph, packed inputs; then a native UCI binary (Rust, with `az-metal` on Apple and ONNX Runtime or TensorRT on CUDA) so no Python sits in the loop | The play path uses none of the speed work done for self-play. On a rented 5090 (2026-12-28, `search_profile.py`) a call costs 1.25-1.9 ms whatever it carries: PUCT reaches 20k nodes/s at 32 leaves and 52k at 256, where Lc0 does 0.64-1.12M with a net the same size, and our own self-play path gets 241k evaluations/s from one thread on the same card | 1.3x measured for native Metal alone; on CUDA the self-play path says 5-10x is there before the tree is the limit |
| E4 | Keep the subtree after each move; search on the opponent's time; honour `stop`; evaluation cache keyed on position and history | Free nodes | Measure the cache hit rate before building it |
| E5 | **Done, and it was the search** (branch `puct-play`, 2026-12-28). PUCT with Lc0's constants as `Search=puct`; the Gumbel rule kept | Separates "the value head is the limit" from "the search stops scaling"; Lc0's curve from P0b is the yardstick | With our net **+263 ± 67** at 800 nodes and **+392 ± 105** at 3200 over the Gumbel search; with Lc0's net level with Lc0 itself. Narrowing the Gumbel root from 32 to 8 moves did nothing (+28 ± 54); the `c_visit`/`c_scale` sweep on saturn is still running and no longer decides anything for play |
| E6 | Tree cost on the CPU: no allocation per selection step (each one builds several vectors and two softmaxes today), then search threads | After E2 the single-threaded tree becomes the ceiling, as it did in self-play | **Not yet:** after E2 the tree is 5 % of search time on mercury and the network call 95 % (about 4 ms a call, whatever it carries). E3 comes first. On the 5090 (2026-12-28) the tree is 4-6 µs a node, 8-30 % of a search; once E3 lands it is the ceiling at about 200k nodes/s a thread, and Lc0's rate on that box needs search threads |

Gate to leave Phase 1: within 2x of Lc0's nodes per second at equal net size, on mercury
and on a 5090, and an Elo per doubling no worse than Lc0's at 1k-10k nodes.

_2026-12-28: mercury meets the speed half (level with Lc0); the 5090 does not (12-55x
behind). The scaling half is met by PUCT as far as it has been read: with Lc0's net it is
level with Lc0 at 800 and at 3200 nodes. Above 3200 is not measured._

## Phase 2: the network (rented 5090; small tests on mercury)

| # | experiment | cost | note |
|---|---|---|---|
| N0 | Free ones on the current net: SWA (**done, nothing**: -3 ± 30 and +2 ± 32 over 400 games each); `--value-mix` 0.25 / 0.5 continued from warm-A2 | hours on mercury or $1 | Lc0 is said to find its own Q mix roughly neutral (unchecked), so expect little; it costs almost nothing to know |
| N1 | **Scaling study**, as planned: families at about 5M / 20M / 80M trunk parameters on the same data, one pass each. Families: (a) current ResNet + flat head (control), (b) ResNet with a from-to/attention policy head and global pooling, (c) wider-not-deeper ResNet, (d) Lc0-style transformer over 64 squares | Measured on a 5090 (2026-12-28), $ per billion positions: 6x96 0.56, 10x128 1.08, 15x192 3.51; transformers over the 64 squares 256x10 (5M parameters) 3.12, 512x15 (28M) 12.5, 1024x15 (111M) 37. A transformer of 5M costs what a 20M residual net does. 24 GB holds every shape, the largest at batch 256 | Judged by Elo(nodes) x nodes/s on the play hardware, not by loss. The family that keeps gaining with size wins even if it loses at 5M |
| N2 | **Distillation, as a yardstick only** (see the rules): relabel positions with Lc0's strongest net (policy and value) and train a student on those, to learn what a net of our size can reach and to prove the pipeline. For the end goal the teacher has to be ours: a large net we train, distilled into the net we play | teacher inference on the rented card; measure rate | The literature's best strength-per-second trade; also replaces the noisy game-result value target |
| N3 | Data at scale: download and convert Lc0 data on the rented box itself, not through mercury | **Measured 2026-12-28** on the 5090 box: 2 MB/s a connection from Lc0's storage (5 MB/s over 3, 12 over 8, 22 over 16), 213 bytes a position, conversion 80k positions/s a core | The download is the limit, not the CPU: one connection brings 9.5k positions/s. Training 15x192 (32k/s) needs 4-5 connections; 6x96 (201k/s) about 30; all of test80 is 5 days at 16. The 48 GB store is about 300M positions; an 80M net needs billions |
| N4 | Play precision: fp16 first, int8 only with quantisation-aware training (post-training int8 wrecked the policy in one study) | part of E3 | |
| N5 | Inputs and extra heads: fewer history steps, attack planes, moves-left | cheap to try: the store keeps games, not planes, so inputs change without a re-import | Moves-left needs a re-import (`plies_left` is not stored) |

## Phase 3: the climb

Pick the family and the size that P0a says sits at the next stage, train it, pass the
stage, repeat. Self-play returns when more Lc0 data stops helping, and is how the net is
meant to go past what that data can teach. With 28 TB of public data that is not soon.

What self-play costs on a 5090 is now measured (2026-12-28, the fast path, 32
simulations a move): 469k evaluations/s at 6x96, 281k at 10x128, 109k at 15x192, which is
$1.2, $1.9 and $5.0 per million games, and 9-14 times what training on a stored position
costs at the same net. What it buys per Elo is not known and is measured before any of
it is bought.

**The tree stays on the CPU (decided 2026-12-28).** With a desktop CPU the card is full
in self-play at every net size (two threads at 15x192, eight at 6x96), so a tree on the
card could win 8 % at the smallest net and nothing above it. Under a slow server CPU a
small net leaves the card half idle; the answer there is to check the CPU before renting,
which `rent_bench.sh` does. The Rust core remains the play engine and the browser build,
which can carry a small net distilled from our own large one.

Hybrid search (a tiny incrementally updated net inside
alpha-beta, Stockfish's own design) stays the long shot after S3.

## Stop rules and budget

- P0a decides whether S4 stands. If Lc0's largest net on a 5090 cannot hold Stockfish on
  all cores, the goal becomes the hardest stage Lc0 does reach, and beating Lc0's
  strength per second at that stage.
  _2026-12-27: it cannot (32-36 % at 10+0.1, 31 % at 60+0.6, default settings). The
  hardest stage Lc0 reaches is S3, one Stockfish thread at equal time, at 47 %.
  Confirmed by Pontus the same day: S3 is the intermediate goal, S4 stays beyond it._
- No training run above $10 before Phase 1's gate: until then a stronger net is played at
  a small fraction of the nodes the card can deliver.
- Every training run states its price and the stage it is meant to pass before it starts.

## Kept from the morning plan

- Low-precision training is not a lever; bf16 + compile already gave 1.6-3x.
- The 1858-move policy head is not worth it: 1-13 % of a training step on CUDA and MPS.
- Literature figures (`docs/literature-architectures.md`) are unchecked; verify at the
  source before relying on one.

## Where things run

- **mercury** (M1 Pro, 16 GB): engine work, matches, node-rate measurements (idle only).
  At most 6 heavy processes. 21 GB disk free.
- **jupiter** (M2 Max, 96 GB): busy with FEA until about 2026-12-29; holds the Lc0 store
  (88 shards) and the warm-A2 checkpoints.
- **saturn** (Core i5-6600K, 4 cores, shared with FEA solves): at lowest priority only.
  The search-constant sweep, and hourly Vast price snapshots until 2027-01-04.
- **rented 5090**: P0a, training, and the play hardware for S2-S4.

## Renting: a 5090 under a desktop CPU (measured 2026-12-27 and 2026-12-28)

`bench/results/2026-12-27-rental/README.md` and `2026-12-28-rental/README.md` on
`head-bench`. Supervised training, compile + bf16, one host per row:

| card | $/h | 6x96 pos/s | 10x128 | 15x192 | M positions per $ |
|---|---:|---:|---:|---:|---|
| RTX 5090 (12-27) | 0.446 | 202.5k | 105.4k | 32.1k | **1635 / 851 / 259** |
| RTX 5090 (12-28, capped at 500 W) | 0.407 | 200.6k | 105.1k | 32.2k | **1774 / 930 / 285** |
| RTX 4090 | 0.363 | 121.3k | 49.2k | 20.5k | 1203 / 488 / 203 |
| RTX 3090 (12-28, capped at 260 W) | 0.239 | 68.2k | 34.7k | 10.8k | 1027 / 522 / 163 |
| H100 SXM | 2.335 | 222.9k | 110.0k | 40.5k | 344 / 170 / 62 |

- **Rent a 5090 under a desktop CPU.** The cheapest 5090 offers are that box (Ryzen 7
  7800X3D), and it is the box the goal names.
- **A 3090 only when its whole price is under about $0.14/h** ($0.20/h without a power
  cap) and the wall clock does not matter. The 5090 was 2.9-3.2 times the rented 3090 at
  every net, transformers included, so the choice of card does not depend on the family.
- **Check the box, not the listing.** Hosts cap card power, storage added 24 % to the
  3090's listed price, and four of seven offers could not send 5 Mbps back to Sweden.
  `rent_bench.sh` turns a box away on network or CPU speed and records the cap.
- **Ask for the card's full power** (`MINPOWER`). Vast lists the limit each host has set
  (`gpu_max_power`), and it decides the speed: a 3090 held to 160 W trained at half the
  rate of one held to 260 W. Most of the cheapest offers are capped.
- **A box of several cards runs one arm per card**, since our trainer uses one card. The
  cards do not slow each other (two 5090s, four 3090s, training and self-play), but a
  card costs more there than alone: $0.63 per card-hour on the cheapest two-5090 box
  against $0.41.
- **Waiting for cheap offers** (Pontus, 2026-12-28): listed single-card prices that
  morning ran $0.13-0.49/h for a 3090 and $0.40-1.34/h for a 5090, interruptible bids
  from $0.10/h for both. `bench/vast_prices.py` records every offer hourly until
  2027-01-04; the week decides whether training in bursts is worth arranging. It needs
  the trainer to resume with its optimiser and schedule, which is not checked.

The A100 host was faulty and is not a measurement. List prices that day (Vast median):
3090 $0.19, 4090 $0.42, 5090 $0.67, A100 80 GB $0.74, H100 $2.34 per hour; Runpod,
Lambda and Verda were 2-4x higher. Vast gotchas are in `docs/HANDOFF.md`.
