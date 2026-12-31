# One network call, stage by stage, and what speed is worth

2026-12-30. A rented RTX 5090 under 8 cores of a Threadripper PRO 7965WX ($0.47 an hour, 1.6
hours), TensorRT, Lc0's 96x8 net. Tree: `call-profile` at `a7b97fc`; the one-graph call is the
commit after it. This box is slower than the 7800X3D boxes of the other write-ups of this day
(our engine 173k nodes a second from the start position against 263k, Lc0 327k against 792k),
so only comparisons inside it carry over.

**Forty percent more time is worth +44 ± 20 Elo at the setting we play. The wrapping around
the TensorRT engine is 44 % of a network call, but recording the whole call as one CUDA graph
takes off only 0.07 ms: 3 to 8 % more nodes a second, now the default. Lc0's own network path
is no faster than ours on this card; its lead in nodes a second is wide batches with the tree
walk overlapped.**

## 1. What time is worth

Our engine against itself, 7+0.07 against 5+0.05, both with 128 leaves, KeepTree, EarlyStop
133, TensorRT; 200 games, none lost on time (`matches/`).

| | won / drawn / lost | Elo |
|---|---|---:|
| 7+0.07 against 5+0.05 | 32 / 161 / 7 | **+44 ± 20** |

That is about 90 Elo for a doubling (50 to 130 inside the error). Lc0 does three times our
nodes a second on the 7800X3D box, 1.6 doublings, and stands 100 ± 24 Elo above us with the same
net: the speed accounts for the whole gap. A change that adds 10 % of speed is worth about 12
Elo, below what 200 games resolve.

## 2. The stages of a call

`bench/call_split.py`, milliseconds, each stage timed with the card synchronized after it, so
they add up to slightly more than the whole call (`box/split.log`).

| positions | to pinned | to card | unpack | engine | gather | back | whole |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.007 | 0.043 | 0.091 | 0.311 | 0.105 | 0.028 | 0.551 |
| 64 | 0.008 | 0.064 | 0.099 | 0.352 | 0.111 | 0.036 | 0.637 |
| 128 | 0.010 | 0.105 | 0.104 | 0.458 | 0.116 | 0.054 | 0.821 |
| 256 | 0.014 | 0.187 | 0.124 | 0.584 | 0.127 | 0.091 | 1.110 |

- The engine is 56 % of a call of 128, and 0.3 ms of it is there for 32 positions.
- The two graphs either side of it cost 0.2 ms whatever the batch; the copies grow with it.
- Two engines of one size queued on two streams at once take 1.5 times one: 0.70 ms for two
  calls of 128, where one call of 256 takes 0.58. No gain over a wider call.

Lc0's `backendbench` on the same card (`box/lc0bench.log`): 0.40 ms for 32 positions, 0.83 for
128, 1.43 for 256, 190k positions a second at best. Ours: 0.55, 0.82, 1.11.

## 3. The whole call as one graph

Unpacking, engine and gathering recorded as one CUDA graph (the engine built without auxiliary
streams). The 43 tests of `test_play_forward.py` and `test_lc0_net.py` pass with it on the card
(`box/post.log`).

| | three launches | one graph |
|---|---:|---:|
| network alone, 1 position, ms | 0.400 | 0.332 |
| network alone, 128, ms | 0.821 | 0.755 |
| network alone, 256, ms | 1.110 | 1.051 |
| search, 128 leaves, nodes/s | 163k | 176k |
| search, 256 leaves | 190k | 205k |
| search, 128, overlap | 263k | 281k |
| search, 256, overlap | 336k | 364k |
| engine, 1 s from the start / middlegame / rook ending | 169k / 130k / 328k | 181k / 128k / 338k |

The saving is 0.07 ms a call, a third of what the two graphs cost when timed alone: most of
their time is the card's, not the launches'.

**As the default, on a second box** (7800X3D, 2026-12-31, the box of
`2026-12-30-long-run` on branch `long-run`): the same 43 tests pass with nothing set, and with
our own 10x128 net the engine does 333k / 202k / 499k nodes a second from the start, a
middlegame and a rook ending, against 302k / 182k / 481k with `AZ_TRT_ONE_GRAPH=0`: 4 to 11 %.

## 4. What is left

At a fixed width a call of 128 on the 7800X3D box is 0.83 ms: 0.48 the network call, 0.29 the
gather, 0.06 the backup (`2026-12-30-tree-threads`, section 5). The engine's own share of the
network call cannot be had from our side. What can: the three copies to the card as one, and
the tree walk. Together perhaps a quarter more speed, about 30 Elo. The rest of Lc0's speed is
width, which our search pays for with quality (same write-up, sections 1 and 5).

## Files

`box/`: the box's scripts and logs (`split.log`, `lc0bench.log`, `post.log`). `matches/`: the
games.
