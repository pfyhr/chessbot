# Plan: beat Stockfish from a rented consumer card

_2026-12-27, rewritten the same day after a read of the source. The morning version
ranked seven bets and put the network first. This one puts the engine first, because the
source shows the play engine uses about 2 % of the GPU it runs on, and adds a first
experiment that says whether the goal is reachable at all._

_2026-12-28: two measurements reorder the work. The search rule was most of the gap to
Lc0 at equal nodes, and PUCT closes it (E5). On a rented 5090 the engine runs 12-55 times
slower than Lc0 at the same net size (E3). The order is now: PUCT for play, the inference
path, then the network. See "Where we stand"._

_2026-12-28, evening: the inference path is three to four times faster on the 5090 and
worth +223 Elo at a clock (E3). Against Lc0 on that box at that clock we still score
5 %. Wide network calls turned out to cost strength at any budget tried, so the speed
that is left has to come from a cheaper call and a cheaper tree, not a wider one._

_2026-12-28, night: the gate is now a score (see Phase 1) and has its first reading:
with Lc0's net in both engines we score **23 %** against Lc0 at 5+0.05 on a 5090, where
the gate asks for 33 %. An evaluation cache is worth **+108 ± 37** at that clock. And the
network's deficit has a cause: our net is the better one on held-out Lc0 positions and
the worse one on the positions next to the game line, where a search spends its leaves
(`bench/results/2026-12-28-value-off-the-game-line.md` on `net-diagnosis`,
`bench/results/2026-12-28-clock-gate/` on `gate-match`)._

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

| S4x | the same as S4 on a box with two RTX 5090s under a Zen 6, Threadripper or used Epyc CPU | fixed time | **stretch goal (Pontus, 2026-12-29)**: more cards against the same CPU counts as fair |

A stage is passed at 50 % or better over at least 400 paired games.

_S4x, 2026-12-29:_ Lc0 gains strength with nodes, so a second card shifts the match
without new research. Two things follow. The play engine uses one card today and has to
drive two (Lc0 does it by sending calls to the cards in turn). And the CPU cuts both
ways: Stockfish on "all cores" gets every core of a Threadripper or Epyc, so the box
with the fewest cores that still feeds two cards is the kindest to us. Measure before
choosing the box: Lc0 with two cards against Stockfish on that CPU, as in P0a.

**What the competitions do (read 2026-12-29 from the TCEC wiki, the Fishtest wiki and
CCRL's conditions page; the Chess.com championship only from its front page):**

| event | hardware | clock | notes |
|---|---|---|---|
| TCEC, season 30 | Organiser's. CPU engines: 2x EPYC 9754, 512 threads, 768 GiB. Network engines: **8x RTX 5090** under 2x EPYC 9175F (64 threads). From season 30 an engine may use both machines on its move | Leagues 30+3, Premier Division 60+6, Superfinal 120+12 over 100 games | Organiser's book, each opening played with both colours; no pondering; own books disabled; 6-men Scorpio and 7-men Syzygy tablebases. Draw adjudicated at six or fewer pieces with the evaluation inside ±0.25 for 8 plies |
| Fishtest (Stockfish's own testing) | Volunteers' CPUs, Stockfish against itself, running continuously | 10+0.1 and 60+0.6 on one thread; 8 threads for the multi-thread tests | Sequential test (SPRT) on normalised Elo decides when a test stops |
| Chess.com CCC | Organiser's: "128 cores of AMD EPYC" by its own page (text pasted by Pontus, 2026-12-29); the cards for network engines are not stated there | Varies by event, one event after another | Formats and clocks change per event; no rules page was readable |
| CCRL 40/15 | Testers' PCs scaled to an i7-4770k | 40 moves in 15 minutes, repeating | No pondering, generic books of 12 moves, 4- to 6-piece tablebases, 256 or 512 MB hash |

No event puts both kinds of engine on the same CPU. TCEC's network engines play on
consumer cards, eight of them, so S4x (two 5090s) is a quarter of TCEC's card count
against a far smaller CPU than TCEC gives Stockfish. On originality the TCEC pages have
no rule for network engines beyond an unofficial NNUE guideline (2022): training data
"should be generated by the unique engine's own search and/or eval code". A net trained
on Lc0's data would not meet that; one trained on our own self-play would.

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
| The search, node for node, same net | Lc0's net inside our engine against Lc0 itself: our Gumbel search **-168 ± 56** at 800 nodes; PUCT **+42 ± 51** at 800 and **+31 ± 35** at 3200 | **closed by PUCT** (PR #9) |
| How the search scales | The Gumbel search stops gaining above 1600 nodes even with Lc0's net. PUCT with our net: +230 ± 60 for 800 to 3200, +139 ± 52 for 3200 to 6400, +269 ± 54 for 3200 to 12,800 (on the 5090). Lc0 gains +133 to +166 a doubling from 128 to 4096 | closed by PUCT |
| What PUCT is worth with our net | **+263 ± 67** at 800 nodes and **+392 ± 105** at 3200, against the Gumbel search at the same nodes | |
| The network | Under PUCT, against Lc0's net of the same size: **-177 ± 65** at 800 nodes each, +85 ± 66 against Lc0 at 200, +67 ± 53 at 3200 against Lc0 at 800, **-160 ± 48** at 12,800 each. About three times Lc0's nodes for the same strength | **open, Phase 2** |
| Nodes per second | mercury: level (PUCT 5.2k, Lc0 3.9-5.1k). Rented 5090, at the call width that plays best (128 leaves): 48k in the morning, **165k** through CUDA graphs, **228k** through TensorRT, against Lc0's 0.65-1.14M | **open: 3-7x behind** |
| Width of a network call | Leaves for one call are chosen blind to each other's results. 256 leaves against 32 at equal nodes: -156 ± 55 at 3,200 nodes, -92 ± 43 at 25,600. A doubling of the leaves in flight costs 30-50 Elo; a doubling of nodes is worth 115-140 | a cost, not a gap: it caps what wide calls can buy |
| At a clock, same box | 5+0.05 on the 5090: the new path against the old **+223 ± 67**; against Lc0 with its 96x8 net **5 %** (no wins, four draws in 40 games) | the sum of the two open rows |
| The gate (2026-12-28, night) | 5+0.05 on a 5090, Lc0's net in both engines, cache on: **23.0 %** (0 wins, 46 draws, 54 losses; -210 ± 49). Same net, nodes per second on a first search: ours 139-406k, Lc0 626-990k | **open: 33 % asked, about 90 Elo or 1.6x in nodes short** |
| The gate with TensorRT (2026-12-29) | Same box class, same match. TensorRT at 128 leaves: **28.5 %** (0 / 57 / 43; -160 ± 41). With overlap at 128 leaves 28.5 %, at 64 leaves 25.0 %. The search with Lc0's net: 184k nodes/s through graphs, 261k through TensorRT, 380k with overlap; Lc0 600-980k. The tree's thread is 42 % of a search at 128 leaves and 60 % with overlap | **open: about 40 Elo short.** Overlap buys nothing in play. What is left is the tree's one thread |
| The net's fix at a clock (2026-12-29) | Same box, TensorRT at 128 leaves both sides: the arm trained on positions off the game line against warm-A2 **+56 ± 44** (25 / 66 / 9), as at 800 nodes (+60 ± 39). Against Lc0 with its net 16 % in 40 games | holds at a clock; the distance to Lc0 is not closed |
| Evaluation cache | Cache on against off, our net: **+108 ± 37** at 5+0.05, -3 ± 31 at 3,200 nodes each. 40 % of the positions inside one 51,200-node search had been evaluated before in it | done (`eval-cache`, PR #14) |
| Why the net loses at equal size | Against Stockfish as reference, value error on game positions: ours 0.072, Lc0's 0.095. After our net's 2nd-5th choice: 0.207 against 0.172. After a random move: 0.293 against 0.174. In test80 one move in 180 loses more than 0.2 of search value | **cause found, and a fix (2026-12-29)**: mixing in the search's value and early test79 games change nothing; 1.3M positions one move off the games, labelled by Lc0's 15x192 net, take the error after a random move from 0.304 to 0.126 and the net **+60 ± 39** above the control at 800 nodes. Our own search at 50 nodes labels those positions as well as Lc0's bare 96x8 (0.169); that arm is running |
| The gate with the tree kept and early stop (2026-12-30) | Same box class, same match, 200 games. KeepTree: 30.0 % (-147 ± 29). KeepTree with EarlyStop 133 and the time it saves spent on later moves: **36.0 %** (4 / 136 / 60; -100 ± 24). The parts against each other: KeepTree +24 ± 23, early stop with its time spent +56 ± 22; early stop without that, nothing | **first reading above the gate**; to be repeated on a second box (`time-use`) |
| The tree off one thread (2026-12-30) | A level walk on three or four threads with overlap and 256 leaves reaches 59 to 80 % of Lc0's nodes a second (one thread, 128 leaves: 32 to 42 %). The first version lost Elo: -16 ± 22 with three threads, -98 ± 26 with overlap at 256, because it let several times the allowed collisions into a call. Fixed; distance of its root visits from the narrow search is back at the old walk's | fixed walk being measured at the clock (`tree-threads`) |
| The net's size (2026-12-30) | One pass over 374M positions each. At 800 nodes: 10x128 against 6x96 +63 ± 44, 15x192 against 10x128 +76 ± 40, attention 10x256 against 10x128 -49 ± 41. At 5+0.05: 10x128 against 6x96 +16 ± 33, 15x192 against 10x128 -69 ± 34 (half the nodes a second) | **10x128 is the size to train** at this time control (`size-study`) |

Sources added that evening: `bench/results/2026-12-28-play-on-cuda/` on `play-inference`.
Sources of the 2026-12-30 rows: `bench/results/2026-12-30-keep-tree`, `-time-use`,
`-tree-threads` and `-net-size-study` on the branches named.

Order of work from 2026-12-30: the fixed walk at the clock; a per-phase profile of one
call on the card; the search loop and the TensorRT call in Rust with no Python between
batches; the node layout only if the profile still points at the tree. The speed gap is
largest with a small net and shrinks as the net grows, so it is not chased past that. On
the net side: a longer run of 10x128.

Order of work from here:

1. **PUCT is the search for play.** Make it the engine's default, with 128 leaves a
   call on CUDA; the Gumbel search stays for self-play. Open: a forced win behind a move
   with almost no prior, which PUCT does not look at for a long time.
2. **The rest of the engine (E3, E4, E6).** Lc0 searches three to seven times our nodes
   on the 5090 and wide calls are not the way there. In order of cost: TensorRT as the
   default on CUDA and its wrapper trimmed (0.1 ms a call); keep the tree between moves
   and cache evaluations, both of which Lc0 has; then the tree off one Python-driven
   thread. To judge any of it, run an Lc0 net through the fast path, so that a clock
   match against Lc0 measures the engine alone.
   _Night of 2026-12-28: the cache is done and the judge exists (PR #12, #14). The gate
   reads 23 % of the 33 % asked. Next, in order: TensorRT for an Lc0 net (its call is
   0.86 ms at 128 leaves against our net's 0.55, and TensorRT halved ours); the tree
   off the thread that waits for the card (a quarter to a third of a search); raise the
   500,000-simulation cap on a clock move, which a 3 s move now reaches._
3. **The network (Phase 2).** It is about a third of the gap at the clock. Unchanged in
   content; what it costs is measured, transformers included.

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
| M3 | Elo(nodes) for warm-A2 at 64 ... 4096 in the gauntlet; `q512` landed: warm-A2 at 512 nodes beat itself at 128 by +197 ± 41 (300 games, noise off), about 100 Elo per doubling. The ladders landed (`2026-12-27-ladders-and-swa.md`): at 128 nodes warm-A2 is level with Lc0's 112x9 net at about 12 nodes. Overnight 2026-12-27, Gumbel search: warm-A2 1600 against 800 +56 ± 44 and 3200 against 1600 -16 ± 43; Lc0's 96x8 net +133 to +166 a doubling from 128 to 4096; warm-A2 at 3200 nodes level with that net at 128. The curve has to be read again under PUCT. **In the gauntlet's pool (2026-12-29, PUCT, zero is Lc0's 96x8 net at 800 nodes): -391 ± 28 at 200 nodes, -133 ± 29 at 800**; 3,200 playing | The baseline every later change is judged against |

## Phase 1: the engine (mercury, no training)

Cheapest first. Each item is judged by Elo(nodes) x nodes/s, and E2 also by what batching
costs at equal nodes.

| # | change | why | expected |
|---|---|---|---|
| E1 | **Done** (PR #4, `bench/results/2026-12-27-clock-search.md`). One search per move, sized from the measured speed, cut at the deadline | The move was chosen by a third of the nodes the clock paid for | **+392 ± 77 Elo** new against old at 10+0.1 (200 games); `go movetime 2000` went from 95-166 nodes to 562-565. Less at longer clocks, not measured |
| E2 | Many leaves per network call from one tree. **Step 1 done** (PR #5, `bench/results/2026-12-27-batched-leaves.md`): one leaf per root contender in each call, the same search to the last bit. **Step 2 done** (PR #6, `bench/results/2026-12-27-wide-leaves.md`): up to 16 leaves waiting per root move, a wider search. **Open:** calls larger than 32. The Gumbel search cannot fill them (22 positions a call when asked for 128 or 256); PUCT can (98 of 128, 143 of 256), and what that costs per node is being measured | Batch 1 was the reason for 287 nodes/s | Step 1: about 290 to 1,200-1,300 nodes/s on mercury, **+308 ± 62 Elo** against one leaf at 10+0.1. Step 2: 3,200-4,300 nodes/s, **+78 ± 41 Elo** against step 1 at 10+0.1 (200 games each). Lc0 ran a 96x8 net at 3.9-5.1k nodes/s on this machine, so the speed gap is closed to within the gate. At equal nodes (800) the wide search loses nothing 200 games can see: -12 ± 43 at 16 leaves per move, +17 ± 41 at 4 |
| E3 | **First part done on CUDA** (branch `play-inference`, `bench/results/2026-12-28-play-on-cuda/`): BatchNorm folded, fp16, one CUDA graph per batch size, packed planes up and legal logits down; `Inference=tensorrt` as an option; `Overlap` and `Compile` as options. **Open:** TensorRT as the default and its wrapper trimmed; an Lc0 net through the same path; a native UCI binary (Rust, with `az-metal` on Apple) so no Python sits in the loop | The play path used none of the speed work done for self-play: a call cost 1.1-2.1 ms whatever it carried. It is now 0.34-0.85 ms through the graphs and 0.22-0.45 ms through TensorRT | **+223 ± 67 Elo** new against old at 5+0.05 on a 5090, both at 128 leaves. Nodes/s at 32 / 128 / 256 leaves: 20k / 48k / 52k before, 63k / 165k / 208k graphs, 92k / 228k / 293k TensorRT. TensorRT against the graphs: -3 ± 59 at equal nodes, and at the clock +35 ± 55 at the same width, +61 ± 81 at half the width. Overlap loses at this clock (the leaves in flight double) and Compile was not played |
| E4 | Keep the subtree after each move; search on the opponent's time; honour `stop`; evaluation cache keyed on position and history | Free nodes | Measure the cache hit rate before building it |
| E5 | **Done, and it was the search** (branch `puct-play`, 2026-12-28). PUCT with Lc0's constants as `Search=puct`; the Gumbel rule kept | Separates "the value head is the limit" from "the search stops scaling"; Lc0's curve from P0b is the yardstick | With our net **+263 ± 67** at 800 nodes and **+392 ± 105** at 3200 over the Gumbel search; with Lc0's net level with Lc0 itself. Narrowing the Gumbel root from 32 to 8 moves did nothing (+28 ± 54); the `c_visit`/`c_scale` sweep on saturn is still running and no longer decides anything for play |
| E6 | Tree cost on the CPU, then search threads. **Cheap part done** for PUCT (`play-inference`): priors kept on the edges, selection scans only as far as the first untried move, legal logits applied in move order, a table for move indices, fewer allocations | After E3 the single-threaded tree is a third to a half of a search on the 5090 | On the 5090 the tree went from 4-6 µs a node to 1.3-1.6. With TensorRT it is 34-48 % of a search at 128-512 leaves; on mercury it is still a few percent. Threads, or the leaf work of one call spread over cores, are what is left |

Gate to leave Phase 1 (changed 2026-12-28, agreed with Pontus): **at a clock on a 5090,
our engine carrying Lc0's 96x8 net scores at least 33 % against Lc0 with the same net**,
and an Elo per doubling no worse than Lc0's at 1k-10k nodes. The nets are equal, so the
score is the engine alone; 33 % is about -120 Elo, what a factor of two in nodes is
worth. The gate until that day was "within 2x of Lc0's nodes per second at equal net
size, on mercury and on a 5090", and the notes below were written against it.

_2026-12-28: mercury meets the speed half (level with Lc0); the 5090 does not (12-55x
behind). The scaling half is met by PUCT as far as it has been read: with Lc0's net it is
level with Lc0 at 800 and at 3200 nodes. Above 3200 is not measured._

_2026-12-28, evening: the 5090 is 3-7x behind at the width that plays best, 1.5-2.6x at
the widest setting, which plays worse. Counting nodes per second no longer fits what the
gate is for: a wide call buys nodes and loses strength. The measure that does fit is a
clock match against Lc0 with the same net in both engines, which needs an Lc0 net
through the fast path. Scaling with our net is about 135 Elo a doubling from 3200 to 12,800 nodes (+269 ± 54 for
the two), against Lc0's 133-166 with its net: that half of the gate holds as far as it
has been read._

## Phase 2: the network (rented 5090; small tests on mercury)

| # | experiment | cost | note |
|---|---|---|---|
| N0 | Free ones on the current net: SWA (**done, nothing**: -3 ± 30 and +2 ± 32 over 400 games each); `--value-mix` 0.25 / 0.5 continued from warm-A2 | hours on mercury or $1 | Lc0 is said to find its own Q mix roughly neutral (unchecked), so expect little; it costs almost nothing to know |
| | _2026-12-28, night_: the value-mix test matters more than this row assumed. Our net's value is poor off the game line and the search's own value is the label that says so at once. Running on mercury: three arms from warm-A2 (mix 0, 0.5, 1.0; 12,000 steps), a fourth with early test79 games mixed in, each read on `bench/value_offline.py` | free | The test that decides what the first priced run trains on |
| | _2026-12-29_: done (`2026-12-29-what-fixes-the-value-off-the-line.md` on `net-diagnosis`). The value mix is slightly worse off the line (0.304, 0.320, 0.332 for a mix of 0, 0.5, 1) and early games do nothing. What works is the positions themselves: every game left at five plies by one move, the position after it labelled by a teacher, 512 of these on top of each batch of 1,024. With Lc0's 15x192 net as the teacher: 0.126 after a random move, **+60 ± 39 Elo** at 800 nodes | free, 75 minutes of training | **The first priced run trains on positions off the line.** With an Lc0 net's labels it is a test (N2); with our own search's labels it is ours, and a 50-node search labels them as well as Lc0's bare net of our size |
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
it is bought. That path runs the network in bf16, which on 2,048 positions moves the
most likely move on 3.9 % of them and a value by up to 0.04; fp16 moves 0.7 % and 0.006
(`bench/forward_check.py` on `play-inference`). Try fp16 there before buying games.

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
- ~~No training run above $10 before Phase 1's gate.~~ Changed 2026-12-28, agreed with
  Pontus: the engine's gap and the net's are separate, so a priced training run may go
  ahead before the gate **once a free test shows a gain and we can say which gap it
  closes**. Free tests first (mercury, saturn); then one run at a time, with its price
  and the stage it is meant to pass stated, and asked for, before it starts.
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
  3090's listed price, and six of ten offers could not send 5 Mbps back to Sweden.
  `rent_bench.sh` turns a box away on network or CPU speed and records the cap.
- **Matches on a rented card need MPS.** Several engines on one card take turns unless
  NVIDIA's MPS daemon runs; with it six fixed-node games at once went three times as
  fast. A 5090 at $0.41/h then plays 100 games at 12,800 nodes against 3,200 in under
  ten minutes, which would take mercury about seven hours. Clock matches run one game at a time.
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
