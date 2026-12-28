# The gate, first reading: 23 % against Lc0 with its own net

2026-12-28, evening. A rented RTX 5090 (capped at 500 W of 600) under a Ryzen 7 7800X3D,
$0.407/h, the same class of box as that afternoon. 5+0.05, one game at a time, the
8-move book (`bench/openings-8moves-4000.epd`), fastchess 1.8.3, Lc0 0.32.1 at its
defaults. Our engine: PUCT, CUDA graphs in half precision, 128 leaves a call, the
evaluation cache on. Tree: `gate-match` (`puct-default` with `lc0-fast-path`,
`eval-cache` and the book merged).

**With Lc0's 96x8 net in both engines we score 23 % against Lc0. The gate is 33 %, so
the engine is about 90 Elo short of it, a factor of 1.6 or so in nodes. The evaluation
cache is worth +108 ± 37 Elo at this clock and nothing at equal nodes.**

## 1. The gate match

| ours | against | games | won / drawn / lost | score | Elo |
|---|---|---:|---|---:|---:|
| our engine, Lc0's net | Lc0, same net | 100 | 0 / 46 / 54 | **23.0 %** | **-210 ± 49** |
| our engine, our net (warm-A2) | Lc0, its net | 40 | 0 / 17 / 23 | 21.2 % | -228 ± 67 |

No game was lost on time. The plan's gate (2026-12-28) is 33 % in the first row.

That afternoon our net scored 5 % against Lc0 on this class of box. Two things differ
in the second row: the cache, and the book (the afternoon's was the 4-ply one, whose
positions are further from the games our net was trained on). The row does not say
how much each is worth.

## 2. Speed with the same net

One move of 3 s from three positions, read from each engine's own last `info` line
(`bench/uci_speed.py`). Nodes per second, first search of the position:

| | start | middlegame | rook ending |
|---|---:|---:|---:|
| our engine, Lc0's net, cache | 185k | 139k | 406k |
| our engine, Lc0's net, no cache | 107k | 109k | 122k |
| Lc0 | 761k | 626k | 990k |
| Lc0 over ours with the cache | 4.1x | 4.5x | 2.4x |

Searching the same position a second time our engine reads 465k, 304k and 731k: the
first search's evaluations are all in the cache. A 3 s move runs into the engine's cap
of 500,000 simulations (`MAX_TIMED_SIMS`); at 5+0.05 a move is a tenth of that. The cap
has to go up before longer clocks.

Why the same net is slower in our engine than our own: Lc0's net has eight blocks with
squeeze-excitation to our six without, and it runs through a small interpreter for
its ONNX file. The network call alone, in ms (`bench/search_profile.py`):

| positions in the call | 1 | 8 | 32 | 128 | 256 |
|---|---:|---:|---:|---:|---:|
| our net | 0.32 | 0.35 | 0.43 | 0.55 | 0.76 |
| Lc0's net in our engine | 0.47 | 0.50 | 0.55 | 0.86 | 1.17 |

## 3. The evaluation cache

| match | games | won / drawn / lost | Elo |
|---|---:|---|---:|
| cache on against off, our net, 5+0.05 | 100 | 34 / 62 / 4 | **+108 ± 37** |
| cache on against off, our net, 3,200 nodes each, 32 leaves | 200 | 51 / 96 / 53 | -3 ± 31 |

At equal nodes the cache changes nothing, as it should: a cached answer is the
network's answer. At a clock it is worth most of a doubling.

Inside one search of 51,200 nodes, four positions in ten were already evaluated
earlier in that same search, reached by another order of moves. Thousand nodes per
second over six positions, each line starting with an empty cache:

| leaves a call | 32 | 64 | 128 | 256 | from the cache |
|---|---:|---:|---:|---:|---:|
| our net, no cache | 66 | 118 | 172 | 221 | |
| our net, cache | 101 | 170 | 246 | 295 | 40-42 % |
| Lc0's net, no cache | 53 | 80 | 121 | 165 | |
| Lc0's net, cache | 86 | 128 | 185 | 234 | 43 % |

On top of that comes what the next move's search finds from the last one's, which
these lines do not include.

## 4. Call width with Lc0's net

64 leaves a call against 128, Lc0's net in both, 5+0.05, 80 games: 7 / 59 / 14,
**-30 ± 32**. Narrower is not better here; 128 stays.

## 5. Where the 90 Elo are

A doubling of nodes is worth 115 to 140 Elo, so the gate asks for about 1.6 times the
nodes per second we have, at the same quality per node.

- **The call.** For our own net TensorRT cut a call of 128 from 0.59 ms to 0.35 in the
  engine and played +35 ± 55 at this clock. Lc0's net does not have a TensorRT path in
  our engine: its translation of planes and policy has to be split around the engine.
  Its call is the slower one (0.86 ms at 128), so it has the most to gain.
- **The tree.** With the cache on, the network is 64 to 73 % of a search at 128
  leaves. The rest is the tree walk and Python, on one thread, while the card waits.
- **Not the width.** Both narrower (this page) and wider (that afternoon) lose.

## 6. Tests on the card

`test_play_forward.py`, `test_lc0_net.py`, `test_eval_cache.py`: 42 passed, 3 skipped
(TensorRT was not installed this time). The first run had three failures, all in
what the tests expected: two counted rows sent to the network where the cache had
answered some, and one held single precision on a random network with logits up to 25
to an absolute 0.002. No fault in the engine was found.

## What this does not show

- **One box, one session, 100 games.** The gate reading is 23 %, and by its error
  somewhere between 18 and 28 %.
- **Lc0 at its defaults.** Its thread count and batch size were not tuned for the box
  either way.
- **One clock.** 5+0.05 only.
- **What our net is worth at this clock.** The second row of section 1 changes two
  things at once.

## Cost

Box up 108 minutes, $0.92 with the five offers that were turned away first (the
cheapest host's machines sent 1 to 3 Mbps back to Sweden that evening; this session
needed only logs back, so the sixth was taken at 1 Mbps). Destroyed and checked.

## Files

- `matches/`: fastchess output of every match, `matches.log` the summary lines.
- `box/setup.sh`, `box/matches.sh`, `box/matches2.sh`: what ran on the box.
- `box/setup.log`: speeds; `box/after.log`: tests and profiles; `box/rental-log.txt`.
