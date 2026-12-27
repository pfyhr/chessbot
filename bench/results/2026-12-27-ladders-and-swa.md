# warm-A2 at 128 nodes: Lc0 ladder, Stockfish ladder, SWA

2026-12-27, mercury (M1 Pro). Our engine: `root-noise` build, `RootNoise` off,
`RootActions` 32, 128 nodes a move (the search spends 120 of them). Fixed nodes, so the
shared GPU does not matter. Openings from `bench/openings-4ply.epd`, both colours.
Raw output in `runs/lc0-ladder/raw` and `runs/mA` on mercury (not in the repo).

## Against Lc0 nets at fixed nodes (40 games a rung)

Lc0 0.32.1, one thread. Score of our engine:

| Lc0 net | Lc0 nodes | warm-A2 | warm-A |
|---|---:|---:|---:|
| maia-1100 ... maia-2200 | 1 | 97.5-100 % | 88.75-98.75 % |
| 11258-16x2-se-4 | 1 | 98.75 % | 98.75 % |
| 11258-24x3-se | 1 | 100 % | 96.25 % |
| 11258-96x8-se-5 | 1 | 90.0 % | 87.5 % |
| 11258-112x9-se | 1 | 83.75 % | 78.75 % |
| 11258-112x9-se | 4 | 70.0 % (+147 ± 102) | 47.5 % |
| 11258-112x9-se | 16 | 43.75 % (-44 ± 107) | 43.75 % |
| 11258-112x9-se | 64 | 20.0 % (-241 ± 119) | 12.5 % |
| t40-42850 | 1 | 58.75 % (+61 ± 107) | 45.0 % |

warm-A2 with 128 nodes is level with Lc0's 112x9 net at about 12 nodes, and a little
ahead of the raw policy of a late T40 net. A rung of 40 games is ±100 Elo.

## Against Stockfish 19 (warm-A2, 40 games a rung)

One thread, 16 MB hash. Fixed-node rungs, and `UCI_LimitStrength` rungs played with
Stockfish on a 10+0.1 clock (the limiter is calibrated on a clock):

| Stockfish | warm-A2 score | Elo |
|---|---:|---:|
| 1 node | 82.5 % | +269 |
| 10 nodes | 86.25 % | +319 |
| 100 nodes | 83.75 % | +285 |
| 1,000 nodes | 25.0 % | -191 ± 107 |
| `UCI_Elo` 1320 | 95.0 % | |
| `UCI_Elo` 1600 | 90.0 % | |
| `UCI_Elo` 1800 | 77.5 % | +215 |
| `UCI_Elo` 2000 | 60.0 % | +70 ± 83 |
| `UCI_Elo` 2200 | 48.75 % | -9 ± 94 |
| `UCI_Elo` 2600 | 27.5 % | -168 ± 105 |

At 128 nodes warm-A2 is level with Stockfish limited to 2200, and sits between
Stockfish at 100 and at 1,000 nodes.

## More nodes for the same net

| match | games | score | Elo |
|---|---:|---:|---:|
| warm-A2 at 512 nodes against 128 | 300 | 75.67 % | +197 ± 41 |

## Weight averaging (SWA) of the last checkpoints: nothing

Averages of the last 7 and the last 14 checkpoints of warm-A2 against the final
checkpoint, 400 games each:

| average | nodes | score | Elo |
|---|---:|---:|---:|
| last 14 | 1 | 50.25 % | +2 ± 32 |
| last 7 | 1 | 50.38 % | +3 ± 31 |
| last 14 | 128 | 49.62 % | -3 ± 30 |
| last 7 | 128 | 49.62 % | -3 ± 30 |
