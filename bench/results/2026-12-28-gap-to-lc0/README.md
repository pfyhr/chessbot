# The gap to Lc0, taken apart: most of it was the search rule

2026-12-27 and 2026-12-28, mercury (M1 Pro). Fixed-node matches with fastchess, the
4-ply book (`bench/openings-4ply.epd`), every opening played with both colours, root
noise off, one game at a time per match. Fixed nodes make it safe to run several matches
at once. 100 games a match unless a count is given.

- **A2** is our warm-A2 net (6x96), trained on Lc0's game data.
- **Lc0** is Lc0 0.32.1 with default settings, one thread, and its `11258-96x8-se-5`
  net, which is about the size of ours.
- **Gumbel** is the search the engine had: sequential halving at the root, 32 root
  moves, up to 32 leaves a call. **PUCT** is the rule added on this branch
  (`Search=puct`), with Lc0's constants.

Raw lines: `matches.log` and `one-node.log`. The scripts that ran them: `lib.sh`,
`stream_a.sh` to `stream_l.sh` (paths are the session's scratch directory).

## What it says

1. **Node for node we were about 25 times behind Lc0, and most of that was the search
   rule, not the network.** With Lc0's own net inside our engine, the Gumbel search
   loses 168 Elo to Lc0 at 800 nodes each. PUCT is level with Lc0 at 800 and at 3200.
2. **The Gumbel search stops gaining above about 1600 nodes, whatever the network.**
   PUCT keeps gaining: +230 for 800 to 3200 nodes with our net.
3. **With our net PUCT is worth +263 Elo at 800 nodes and +392 at 3200** over the Gumbel
   search at the same nodes.
4. **What is left is the network: it needs about three times Lc0's nodes.** Under PUCT
   on both sides our net loses 177 Elo to Lc0's net of the same size at 800 nodes each,
   beats Lc0 at 200 nodes by 85, and at 3200 nodes beats Lc0 at 800 by 67. Under the
   Gumbel search it was twelve to twenty-five times.
5. **Wide network calls cost strength at equal nodes.** 32 leaves a call against 8 at 800
   nodes: -53. 128 against 32 at 3200 nodes: -92. 256 against 32: -156. On a fast card
   the speed comes from wide calls, so the width has to be chosen at a clock.

## 1. Where we stood: the Gumbel search against Lc0

| ours | Lc0 nodes | score | Elo |
|---|---:|---:|---:|
| A2, 800 nodes | 16 | 85.5 % | +308 ± 84 |
| A2, 800 nodes | 32 | 70.0 % | +147 ± 64 |
| A2, 800 nodes | 64 | 48.5 % | -10 ± 62 |
| A2, 800 nodes | 128 | 37.0 % | -92 ± 55 |
| A2, 3200 nodes | 64 | 67.5 % | +127 ± 66 |
| A2, 3200 nodes | 128 | 52.5 % | +17 ± 53 |
| A2, 3200 nodes | 256 | 28.5 % | -160 ± 73 |

Level at 800 nodes against about 64, and at 3200 against about 130: twelve times
behind, then twenty-five. Four times the nodes bought us one doubling of Lc0's.

## 2. What a doubling of nodes is worth

| search and net | step | Elo | games |
|---|---|---:|---:|
| Lc0 | 128 to 256 | +166 ± 41 | 200 |
| Lc0 | 256 to 512 | +160 ± 41 | 200 |
| Lc0 | 512 to 1024 | +133 ± 33 | 200 |
| Lc0 | 1024 to 2048 | +147 ± 46 | 100 |
| Lc0 | 2048 to 4096 | +156 ± 49 | 100 |
| Gumbel, A2 | 800 to 1600 | +56 ± 44 | 200 |
| Gumbel, A2 | 1600 to 3200 | -16 ± 43 | 200 |
| Gumbel, Lc0's net | 800 to 1600 | +70 ± 48 | 100 |
| Gumbel, Lc0's net | 1600 to 3200 | -3 ± 58 | 100 |
| PUCT, A2 | 800 to 3200 (two doublings) | +230 ± 60 | 100 |
| PUCT, A2 | 3200 to 6400 | +139 ± 52 | 100 |

- Lc0 gains about 150 Elo a doubling all the way to 4096 nodes.
- The Gumbel search gains a third of that from 800 to 1600 and nothing after, with our
  net and with Lc0's alike. So the flat curve was the search. In the 3200-against-1600
  match with our net, 173 of 200 games ended in mate: more nodes were not removing the
  blunders.
- Fewer root moves did not help: 8 against 32 at 3200 nodes, +28 ± 54.
- PUCT with our net gains 115 a doubling from 800 to 3200 and 139 from 3200 to 6400,
  against Lc0's 150 with its net. The difference is inside the error of these matches.

## 3. The same network in both searches

`chess-uci --lc0-net NET.onnx` runs an Lc0 network inside our search (`lc0_net.py`). It
reproduces Lc0's own numbers on 215 positions: move probabilities within 0.06 percentage
points, values to four decimals (`bench/lc0_net_check.py`). With the net equal, a match
against Lc0 at equal nodes measures the search.

| our search, with Lc0's net | opponent | score | Elo |
|---|---|---:|---:|
| Gumbel, 800 nodes | Lc0, 800 nodes | 27.5 % | **-168 ± 56** |
| PUCT, 800 nodes, 8 leaves a call | Lc0, 800 nodes | 56.0 % | **+42 ± 51** |
| PUCT, 3200 nodes, 32 leaves a call | Lc0, 3200 nodes | 54.5 % | **+31 ± 35** |
| PUCT, 800 nodes | Gumbel, 800 nodes | 79.5 % | +235 ± 67 |
| Gumbel, 800 nodes | Lc0, 200 nodes | 65.5 % | +111 ± 45 |

The Gumbel search at 800 nodes sits between Lc0 at 200 and at 800, so it wasted more
than half its nodes at this budget; the first section shows it wasting more as the
budget grows.

PUCT is level with Lc0, a little ahead if anything. Lc0 keeps its tree from move to move
and counts those nodes in its budget, so at equal `go nodes` it evaluates somewhat fewer
new positions than we do; "level" is the reading, not "ahead".

## 4. PUCT with our own net

| match | score | Elo |
|---|---:|---:|
| PUCT against Gumbel, 800 nodes each | 82.0 % | **+263 ± 67** |
| PUCT against Gumbel, 3200 nodes each | 90.5 % | **+392 ± 105** |
| PUCT, 3200 against 800 nodes | 79.0 % | +230 ± 60 |

The gain grows with the budget, as it should if the Gumbel search is the one that stops
scaling.

## 5. The network

One node a move, which is the raw policy, 400 games each:

| match | score | Elo |
|---|---:|---:|
| A2 against Lc0's 96x8 net | 16.4 % | -283 ± 39 |
| A2 against Lc0's 112x9 net | 10.0 % | -382 ± 48 |

Under search, PUCT on our side and Lc0 as it is:

| ours | Lc0 nodes | score | Elo |
|---|---:|---:|---:|
| A2, 800 nodes, 8 leaves a call | 800 | 26.5 % | **-177 ± 65** |
| A2, 800 nodes, 8 leaves a call | 200 | 62.0 % | +85 ± 66 |
| A2, 3200 nodes, 32 leaves a call | 800 | 59.5 % | +67 ± 53 |

At 800 nodes our net is level with Lc0 at roughly 300, and at 3200 with Lc0 at roughly
1100 (my interpolation, with Lc0's 150 Elo a doubling for the second): about three
times the nodes for the same strength. That is the network's share of the gap, and it
does not grow with the budget the way the Gumbel search's share did.

## 6. How wide a network call can be

PUCT with our net against itself at equal nodes, differing only in how many leaves go
into one network call:

| nodes | leaves a call | against | score | Elo |
|---:|---:|---:|---:|---:|
| 800 | 16 | 8 | 48.0 % | -14 ± 46 |
| 800 | 32 | 8 | 42.5 % | -53 ± 47 |
| 3200 | 32 | 8 | 40.0 % | -70 ± 35 |
| 3200 | 128 | 32 | 37.0 % | -92 ± 44 |
| 3200 | 256 | 32 | 29.0 % | -156 ± 55 |

A call's leaves are chosen before any of their results is known, so a wide call spends
part of the budget on lines an earlier result would have turned it away from. Four
times the width cost 50 to 90 Elo here, and a doubling of nodes is worth 115 to 140, so
a wider call pays only where it buys clearly more than its share of speed. The cost
does not go away at narrow calls: 32 leaves against 8 at 3200 nodes is 1 % of the
budget against a quarter of that and still costs 70 Elo. Twice the width at 800 nodes
(16 against 8) is within the error of nothing. Matches at larger budgets and at a clock
on a 5090 are with the engine work on `play-inference`
(`bench/results/2026-12-28-play-on-cuda/`).

PUCT's constants are Lc0's, tuned for Lc0's nets. Two of them against the defaults with
our net at 800 nodes:

| changed | score | Elo |
|---|---:|---:|
| policy temperature 1.0 (default 1.359) | 49.0 % | -7 ± 52 |
| exploration constant 2.5 (default 1.745) | 44.5 % | -38 ± 61 |

Both are within the error of level and neither reads above it, so the defaults stay.

## What PUCT is here

`crates/az-core/src/mcts.rs`, `Config.puct`. Lc0's rule and constants: `Q + c P
sqrt(N) / (1 + n)` with `c = 1.745 + 3.894 ln((N + 38739) / 38739)`, an unvisited move
valued at the node's value less `0.330 sqrt(visited prior)`, priors softened by a
temperature of 1.359, the most visited move played. Leaves are gathered for one network
call with a virtual visit each; a descent that meets a leaf already waiting is counted
as a collision, and a call goes out when a quarter of it is collisions.

The Gumbel search stays: it was built to give a policy target from a few dozen
simulations, and that is still what self-play uses it for.

## What this does not show

- **Matches of 100 games read to ±35-105 Elo.** The conclusions above rest on
  differences of 170 to 390; the smaller numbers (level with Lc0, a doubling's worth)
  are no finer than that.
- **The book is 240 four-ply lines**, and without noise a game is decided by its opening
  and the two engines, so a match cannot be made longer by repeating it.
- **Nothing above 6400 nodes for us here**, and Lc0's curve only to 4096. mercury does
  about 5,000 nodes a second; larger budgets were played on a rented 5090.
- **A forced win behind a move the policy gives almost no chance** is not looked at by
  PUCT for a long time; the Gumbel root would have tried it. The notes in `mcts.rs` say so.
- **Nodes per second.** Level with Lc0 on mercury, 12-55 times behind on a rented 5090
  as of this branch (`bench/results/2026-12-28-rental/` on `head-bench`). These matches
  are at fixed nodes and say nothing about it.
