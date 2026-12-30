# Net size: 10x128 is the size to train at this time control

2026-12-29 evening to 2026-12-30. Four nets trained for one pass over the same 374 million
positions of Lc0 data on a rented RTX 5090, then compared four ways: validation, move loss,
matches at 800 nodes on jupiter, and matches at 5+0.05 on a rented 5090.

**At equal nodes each step up in size wins: 10x128 beats 6x96 by 63 ± 44 Elo and 15x192 beats
10x128 by 76 ± 40. At the clock 10x128 still beats 6x96 (+16 ± 33), but 15x192 loses to both
(-69 ± 34 against 10x128, -38 ± 33 against 6x96): it runs at half the nodes a second. The
attention net (10x256) loses to 10x128 by 49 ± 41 at equal nodes after four times the training
time. 10x128 is the size to train further at 5+0.05.**

## Training

One pass each, the same shard order, batch 4096, constant rate after a warm-up with a copy split
off and annealed at 85M, 170M and 340M positions (the last copy ends at 374M), bf16, compiled.
Residual nets at 2e-3; the attention net at 1e-3, the best of three rates in an 8.8M-position
pilot (`logs/pilot.log`). Scripts in `box/`, logs in `logs/`.

| net | top-1 at 85M | at 170M | at 340M | policy loss | positions/s (median) | wall time |
|---|---:|---:|---:|---:|---:|---:|
| residual 6x96 | 43.96 % | 44.78 % | 47.31 % | 2.087 | 191,000 | 1.14 h |
| residual 10x128 | 44.17 % | 46.39 % | 48.22 % | 2.060 | 102,000 | 1.09 h |
| residual 15x192 | 45.34 % | 47.11 % | 48.28 % | 2.045 | 31,900 | 3.49 h |
| attention 10x256 | 41.78 % | 45.31 % | 47.78 % | 2.062 | 25,500 | 4.35 h |

Top-1 and policy loss are on the held-out validation shards, for the annealed copy at each mark.

- The 6x96 run took as long as the 10x128 run although its main line was done in 0.53 h. Its
  last annealed copy took 0.6 h for 34M positions, where the 10x128's took 0.09 h. The download
  had ended by then, so it was not waiting for data; I have not found the cause.
- The attention net is behind at 85M and still closing at 340M (41.8, 45.3, 47.8 %), so one pass
  does not say where it ends. It costs four times the 10x128's time per position.
- The 6x96 of this study reads 33 ± 37 Elo below the 6x96 we had (warm-A2) at 800 nodes: one
  pass with this schedule does not reproduce it. The sizes are compared with each other, not
  with warm-A2.

Box: instance 68815834, RTX 5090, 10.97 h, $5.18 (data download and conversion included).

## Move loss

`bench/move_loss.py`, points lost per 100 moves at 800 nodes on game positions, difference to
warm-A2 with a 95 % interval (`move_loss/`):

| net | loss | against warm-A2 |
|---|---:|---|
| warm-A2 (6x96) | 2.80 to 2.83 | |
| 6x96 | 3.10 | +0.29 [+0.08, +0.52] |
| 10x128 | 2.65 to 2.68 | -0.15 [-0.35, +0.05] |
| 15x192 | 2.69 | -0.14 [-0.35, +0.06] |
| attention 10x256 | 2.88 | +0.04 [-0.17, +0.26] |

Move loss saw the step from 6x96 to 10x128 and the attention net's place, but not the step from
10x128 to 15x192 that the matches below give as 76 Elo.

Value error off the game line (`bench/value_offline.py`, MSE on the game line and at one, two
and three moves off it): 6x96 0.074 / 0.210 / 0.305 / 0.309, 10x128 0.072 / 0.206 / 0.280 /
0.297. Not run for 15x192 and the attention net.

## Matches at 800 nodes

Jupiter, 200 games each, PUCT, 8 leaves a call, nine games at a time (`jupiter/`):

| match | won / drawn / lost | Elo |
|---|---|---:|
| 6x96 against warm-A2 | 62 / 57 / 81 | -33 ± 37 |
| 10x128 against 6x96 | 87 / 62 / 51 | **+63 ± 44** |
| 15x192 against 10x128 | 88 / 67 / 45 | **+76 ± 40** |
| attention 10x256 against 10x128 | 58 / 56 / 86 | -49 ± 41 |

## Matches at the clock

A rented RTX 5090 under a Ryzen 7 7800X3D ($0.40/h), 5+0.05, one game at a time, the 8-move
book, 200 games each, CUDA graphs, 128 leaves a call, KeepTree and EarlyStop 133 (`clock/`):

| match | won / drawn / lost | Elo |
|---|---|---:|
| 10x128 against 6x96 | 51 / 107 / 42 | **+16 ± 33** |
| 15x192 against 10x128 | 26 / 109 / 65 | **-69 ± 34** |
| 15x192 against 6x96 | 35 / 108 / 57 | -38 ± 33 |

No game was lost on time and no engine fault in 600 games. Speeds on the same box, thousand
nodes a second in a one-second first search (start position / middlegame / rook ending):

| net | 128 leaves | 256 leaves | of the 6x96's nodes |
|---|---|---|---:|
| 6x96 | 279 / 173 / 472 | | |
| 10x128 | 228 / 132 / 381 | 260 / 161 / 441 | 0.76 to 0.82 |
| 15x192 | 136 / 72 / 229 | 164 / 88 / 290 | 0.42 to 0.49 |

- 10x128 gives up a fifth of the nodes for 63 Elo at equal nodes and keeps 16 at the clock.
- 15x192 gives up half the nodes. A doubling of nodes was worth 115 to 140 Elo in the gate
  write-up, so half the nodes cost more than the 76 Elo the net gains.
- The larger nets were played at 128 leaves, where they are a little slower than at 256; at 256
  the 15x192 gains about a fifth in nodes, which does not cover 69 Elo.

Box: instance 68942648, 3.0 h, about $1.20. A second phase on the same box (the fixed tree
walk) did not run; see `2026-12-30-tree-threads` on the `tree-threads` branch.

## What this does not say

- One pass, one seed, one schedule for each size. The differences at equal nodes are two
  standard errors or a little more; the order 6x96 < 10x128 < 15x192 at equal nodes agrees with
  validation, the sizes of the steps are loose.
- The clock result holds for 5+0.05 on this box. At a longer time control, or with a faster
  search around the net, the larger net pays less for its speed, and the order can change.
- The attention net was not played at the clock and had the least training for its size.
