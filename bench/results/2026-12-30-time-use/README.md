# Early stop with its time spent: the gate at 36 %

2026-12-30, morning. A rented RTX 5090 under a Ryzen 7 7800X3D, $0.40/h, the box class of the
gate. 5+0.05, one game at a time, the 8-move book, fastchess 1.8.3, Lc0 0.32.1, TensorRT, Lc0's
96x8 net in every engine, 128 leaves a call, no overlap. Tree: `time-use` at `8868fcf`.

**With the allowance divided by the share of it moves have been using, early stop on top of the
kept tree is worth +56 ± 22 Elo, where without that it was worth nothing. Against Lc0 at its
defaults the engine scores 36.0 % (-100 ± 24) over 200 games: the first reading above the
gate's 33 %. The kept tree alone scores 30.0 % on the same box.**

## Matches

| match | games | won / drawn / lost | Elo |
|---|---:|---|---:|
| KeepTree and EarlyStop 133 against KeepTree | 200 | 42 / 148 / 10 | **+56 ± 22** |
| gate: KeepTree and EarlyStop 133 against Lc0 at its defaults | 200 | 4 / 136 / 60 | **-100 ± 24 (36.0 %)** |
| gate: KeepTree against Lc0 at its defaults | 200 | 1 / 118 / 81 | -147 ± 29 (30.0 %) |

No game was lost on time and no engine fault in 640 games (the 40 logged ones included).
Last night's box (`2026-12-30-keep-tree`), before the change: the same two settings against
plain read +24 ± 23 (KeepTree) and -2 ± 21 (both), and the gate with both 29.75 %.

## What a move looks like

Twenty logged games against Lc0 (`diag/keep-es.clock`), with last night's rows beside them:

| | moves | allowed, s | used, s | nodes in the tree | of them kept | ended as settled |
|---|---:|---:|---:|---:|---:|---:|
| KeepTree | 1,585 | 0.100 | 0.097 | 49,600 | 18,500 | |
| KeepTree, EarlyStop, before | 1,231 | 0.156 | 0.083 | 37,100 | 10,100 | 83 % |
| KeepTree, EarlyStop, now | 1,608 | 0.214 | 0.101 | 50,900 | 17,500 | 81 % |

- **The time and the nodes of an average move are those of KeepTree alone.** What changed is
  where they go: a move that settles ends at half its allowance, and one that does not may
  take twice what it had before.
- The running share used reads 0.58 on average; the moves used 0.47 of what they were allowed.
  The estimate lags because the allowance it sets is itself larger.

## What follows

1. KeepTree and EarlyStop 133 are the setting to beat; they are still off by default in the
   code until the gate is repeated on a second box.
2. The gate's interval reaches down to 33 %. Passing it firmly needs more nodes: the threads
   walking the tree (`tree-threads`), measured next on this box.

## Files

`matches/` fastchess output and `matches.log`; `diag/` the logged games; `box/` the scripts and
the set-up log. Times in `matches.log` are UTC.
