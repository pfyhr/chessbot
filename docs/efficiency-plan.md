# Plan: beat Stockfish from a rented consumer card

_2026-12-27, rewritten the same day after a read of the source. The morning version
ranked seven bets and put the network first. This one puts the engine first, because the
source shows the play engine uses about 2 % of the GPU it runs on, and adds a first
experiment that says whether the goal is reachable at all._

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
| M1 | Replace the 240-line book with a standard few-thousand-line one (verify source and licence first) | Matches of 2000+ games, so ±15 Elo is measurable |
| M2 | `bench/gauntlet.sh`: frozen opponents (Lc0 small nets at fixed nodes, Stockfish rungs), fixed nodes, one Elo fit over the whole pool | One number per net, comparable across weeks (open since STATUS 2026-10-26) |
| M3 | Elo(nodes) for warm-A2 at 64 ... 4096 in the gauntlet; `q512` landed: warm-A2 at 512 nodes beat itself at 128 by +197 ± 41 (300 games, noise off), about 100 Elo per doubling. The ladders landed (`2026-12-27-ladders-and-swa.md`): at 128 nodes warm-A2 is level with Lc0's 112x9 net at about 12 nodes. Running overnight 2026-12-27: 1600 against 800 and 3200 against 1600 for warm-A2, Lc0's own curve from 128 to 4096 with its 96x8 net, and anchors between the two | The baseline every later change is judged against |

## Phase 1: the engine (mercury, no training)

Cheapest first. Each item is judged by Elo(nodes) x nodes/s, and E2 also by what batching
costs at equal nodes.

| # | change | why | expected |
|---|---|---|---|
| E1 | **Done** (PR #4, `bench/results/2026-12-27-clock-search.md`). One search per move, sized from the measured speed, cut at the deadline | The move was chosen by a third of the nodes the clock paid for | **+392 ± 77 Elo** new against old at 10+0.1 (200 games); `go movetime 2000` went from 95-166 nodes to 562-565. Less at longer clocks, not measured |
| E2 | Many leaves per network call from one tree. **Step 1 done** (PR #5, `bench/results/2026-12-27-batched-leaves.md`): one leaf per root contender in each call, the same search to the last bit. **Step 2 done** (PR #6, `bench/results/2026-12-27-wide-leaves.md`): up to 16 leaves waiting per root move, a wider search. **Open:** calls larger than 32 (subtrees run out of distinct leaves and collide) | Batch 1 was the reason for 287 nodes/s | Step 1: about 290 to 1,200-1,300 nodes/s on mercury, **+308 ± 62 Elo** against one leaf at 10+0.1. Step 2: 3,200-4,300 nodes/s, **+78 ± 41 Elo** against step 1 at 10+0.1 (200 games each). Lc0 ran a 96x8 net at 3.9-5.1k nodes/s on this machine, so the speed gap is closed to within the gate. At equal nodes (800) the wide search loses nothing 200 games can see: -12 ± 43 at 16 leaves per move, +17 ± 41 at 4 |
| E3 | Inference path for play: fold BatchNorm, fp16, compiled graph, packed inputs; then a native UCI binary (Rust, with `az-metal` on Apple and ONNX Runtime or TensorRT on CUDA) so no Python sits in the loop | The play path uses none of the speed work done for self-play | 1.3x measured for native Metal alone; more from fp16 and from removing Python |
| E4 | Keep the subtree after each move; search on the opponent's time; honour `stop`; evaluation cache keyed on position and history | Free nodes | Measure the cache hit rate before building it |
| E5 | The search rule at large budgets: PUCT against the current Gumbel rule at 512-8192 nodes, same net, plus `c_visit`/`c_scale` and root width at those budgets | Separates "the value head is the limit" from "the search stops scaling"; Lc0's curve from P0b is the yardstick | Decides bet order in Phase 2 |
| E6 | Tree cost on the CPU: no allocation per selection step (each one builds several vectors and two softmaxes today), then search threads | After E2 the single-threaded tree becomes the ceiling, as it did in self-play | **Not yet:** after E2 the tree is 5 % of search time on mercury and the network call 95 % (about 4 ms a call, whatever it carries). E3 comes first. On a 5090, where a call is far cheaper, measure again |

Gate to leave Phase 1: within 2x of Lc0's nodes per second at equal net size, on mercury
and on a 5090, and an Elo per doubling no worse than Lc0's at 1k-10k nodes.

## Phase 2: the network (rented 5090; small tests on mercury)

| # | experiment | cost | note |
|---|---|---|---|
| N0 | Free ones on the current net: SWA (**done, nothing**: -3 ± 30 and +2 ± 32 over 400 games each); `--value-mix` 0.25 / 0.5 continued from warm-A2 | hours on mercury or $1 | Lc0 is said to find its own Q mix roughly neutral (unchecked), so expect little; it costs almost nothing to know |
| N1 | **Scaling study**, as planned: families at about 5M / 20M / 80M trunk parameters on the same data, one pass each. Families: (a) current ResNet + flat head (control), (b) ResNet with a from-to/attention policy head and global pooling, (c) wider-not-deeper ResNet, (d) Lc0-style transformer over 64 squares | measure positions/s first; 15x192 is 14 h and $6 per 1.6B positions on a 5090 | Judged by Elo(nodes) x nodes/s on the play hardware, not by loss. The family that keeps gaining with size wins even if it loses at 5M |
| N2 | **Distillation, as a yardstick only** (see the rules): relabel positions with Lc0's strongest net (policy and value) and train a student on those, to learn what a net of our size can reach and to prove the pipeline. For the end goal the teacher has to be ours: a large net we train, distilled into the net we play | teacher inference on the rented card; measure rate | The literature's best strength-per-second trade; also replaces the noisy game-result value target |
| N3 | Data at scale: download and convert Lc0 data on the rented box itself, not through mercury | measure conversion positions/s per core | The 48 GB store is about 300M positions; an 80M net needs billions |
| N4 | Play precision: fp16 first, int8 only with quantisation-aware training (post-training int8 wrecked the policy in one study) | part of E3 | |
| N5 | Inputs and extra heads: fewer history steps, attack planes, moves-left | cheap to try: the store keeps games, not planes, so inputs change without a re-import | Moves-left needs a re-import (`plies_left` is not stored) |

## Phase 3: the climb

Pick the family and the size that P0a says sits at the next stage, train it, pass the
stage, repeat. Self-play returns when more Lc0 data stops helping, and is how the net is
meant to go past what that data can teach. With 28 TB of public data that is not soon, so
the CUDA self-play re-measurement in the handoff is parked until a net trained on the
data stops gaining; what self-play costs per Elo on a 5090 is measured then, before any
of it is bought. Hybrid search (a tiny incrementally updated net inside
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
- **rented 5090**: P0a, training, and the play hardware for S2-S4.

## Renting: the 5090 is the card (measured 2026-12-27)

`bench/results/2026-12-27-rental/README.md` on `head-bench`. Supervised training,
compile + bf16, batch 4096, one host per card:

| card | $/h | 6x96 pos/s | 10x128 | 15x192 | M positions per $ |
|---|---:|---:|---:|---:|---|
| RTX 5090 | 0.446 | 202.5k | 105.4k | 32.1k | **1635 / 851 / 259** |
| RTX 4090 | 0.363 | 121.3k | 49.2k | 20.5k | 1203 / 488 / 203 |
| H100 SXM | 2.335 | 222.9k | 110.0k | 40.5k | 344 / 170 / 62 |

The A100 host was faulty and is not a measurement. List prices that day (Vast median):
3090 $0.19, 4090 $0.42, 5090 $0.67, A100 80 GB $0.74, H100 $2.34 per hour; Runpod,
Lambda and Verda were 2-4x higher. Vast gotchas are in `docs/HANDOFF.md`.
