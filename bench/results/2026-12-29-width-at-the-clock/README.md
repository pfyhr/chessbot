# Width at the clock: why wide calls pay for Lc0 and not for us

2026-12-29, evening. A rented RTX 5090 (500 W) under a Ryzen 7 7800X3D, $0.41/h, the box class
of the gate. 5+0.05, one game at a time, the 8-move book, fastchess 1.8.3, Lc0 0.32.1,
TensorRT 11.5, Lc0's 96x8 net in every engine. Tree: `main` at `30d9b86`, and `early-stop` for
the one match that uses it.

**Per node our search is level with Lc0's, at 128 leaves and with overlap at 256. At the clock
every wider setting loses to 128 leaves, because in a real game it buys 4 to 25 % more nodes,
not the 45 to 80 % of the speed test. Lc0 gets a factor of 2.5 from its second search thread
and wins 104 Elo with it. What is missing is the second thread walking the tree (or less tree
to walk), not a wider call.**

## 1. Matches

| match | games | won / drawn / lost | Elo |
|---|---:|---|---:|
| gate: ours, overlap, 256 leaves, against Lc0 | 100 | 1 / 49 / 50 | -186 ± 50 (25.5 %) |
| equal nodes (40,000 a move): ours, 128 leaves, against Lc0 | 100 | 11 / 80 / 9 | +7 ± 24 |
| equal nodes: ours, overlap, 256 leaves, against Lc0 | 100 | 7 / 84 / 9 | -7 ± 24 |
| Lc0 at 40,000 nodes against Lc0 at 16,000 | 100 | 38 / 60 / 2 | +131 ± 40 |
| ours with EarlyStop 133 against ours without, 128 leaves | 200 | 33 / 146 / 21 | **+21 ± 23** |
| ours, overlap, 256 leaves, against ours at 128 | 200 | 17 / 151 / 32 | **-26 ± 21** |
| ours, 256 leaves, against ours at 128 | 200 | 15 / 151 / 34 | **-33 ± 20** |
| Lc0 at its defaults against Lc0 with one thread and 128 a call | 200 | 61 / 136 / 3 | **+104 ± 20** |

In the equal-node matches Lc0 ran with smart pruning off, so it searched the nodes it was given.
Lc0 counts the nodes it kept from the last move in that number; we start each move's tree empty.

- **A factor of 2.5 in nodes is worth 131 Elo here**, about 100 a doubling. The gate's 160 Elo
  are a factor of three.
- **A 100-game gate match cannot see 30 Elo** (± 42 at 28 %). Two of our settings against each
  other draw three games in four and resolve ± 21 in 200 games: use that for a setting.
- **Early stop** (end the move once the leader cannot be overtaken, keep the time) reads
  +21 ± 23. Positive, not settled.

## 2. Speeds

One move of 3 s, first search of the position, thousand nodes a second (`box/setup.log`,
`box/lc0w.log`):

| | start | middlegame | rook ending |
|---|---:|---:|---:|
| ours, 128 leaves | 236 | 186 | 482 |
| ours, 256 leaves | 279 | 228 | 530 |
| ours, overlap, 128 | 294 | 249 | 556 |
| ours, overlap, 256 | 329 | 285 | 595 |
| Lc0, one thread, 128 a call | 309 | 245 | 580 |
| Lc0, one thread, 256 a call | 377 | 284 | 736 |
| Lc0, two threads, 128 a call | 649 | 472 | 1007 |
| Lc0, defaults (two threads, 256) | 782 | 600 | 989 |

- **Like for like, Lc0 is 1.2 to 1.3 times faster than we are.** The "2 to 3.2 times" of the
  earlier write-ups set our one thread against its two.
- **Lc0's second thread doubles its nodes** (2.1 times at 128 a call). Our overlap, which
  walks the tree for the next call while the card works, gives 1.25.
- `MAX_TIMED_SIMS` (500,000) still ends every 3 s search of ours early.

## 3. What a wide call gives in a real game

20 gate games a setting with the engine's log (`diag/`, one line a move):

| setting | moves | time used a move | nodes a move, mean | nodes a second | against 128 leaves |
|---|---:|---:|---:|---:|---:|
| 128 leaves | 1358 | 0.099 s | 39,300 | 396,000 | |
| overlap, 128 | 1468 | 0.095 s | 44,300 | 465,000 | +17 % |
| 256 leaves | 1106 | 0.105 s | 43,600 | 414,000 | +4 % |
| overlap, 256 | 1084 | 0.106 s | 52,800 | 497,000 | +25 % |

- **In a game most of a search walks ground the cache already holds**, so the tree thread is the
  limit and a wider or overlapped call adds little: +4 % for twice the leaves in flight,
  +25 % for four times.
- **Leaves in flight cost about 35 Elo a doubling at 40,000 nodes a move**: 256 leaves buy 4 %
  more nodes and lose 33 Elo; overlap at 256 buys 25 % (worth about 32) and loses 26.
- **Lc0 pays about the same and gets far more for it.** Its defaults have four times the
  positions in flight of its narrow setting, search 2.5 times the nodes, and win 104 Elo where
  the nodes alone would be worth about 130.

## 4. What follows

1. **Keep the tree between moves.** The positions the cache answers are mostly the subtree
   under the move played and the reply. Kept, they cost nothing; today each is walked again at
   1.5 µs. No more leaves in flight, and the same result every run.
2. **A second thread walking the tree**, as Lc0 has. This is where its factor of two is.
3. **Early stop** on by default if a longer match confirms it.
4. Stay at 128 leaves without overlap until one of the first two changes the balance.

## Files

`matches/*.raw` (fastchess output) and `matches/matches.log`; `diag/*.clock` (the engine's line
for each move) and `diag/summary.txt`; `box/` (the scripts as run, their logs, the rental log).
The box was up for 4 h 57 min and cost about $2.
