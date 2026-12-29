# The gate with TensorRT: 28.5 % against Lc0 with its own net

2026-12-29, morning. A rented RTX 5090 (capped at 500 W of 600) under a Ryzen 7 7800X3D,
$0.401/h, the same class of box as the first reading. 5+0.05, one game at a time, the
8-move book, fastchess 1.8.3, Lc0 0.32.1 at its defaults, TensorRT 11.5. Our engine:
PUCT, half precision, the evaluation cache on. Tree: `lc0-tensorrt` (`gate-match` with
an Lc0 net through TensorRT and the byte unpack).

**With Lc0's 96x8 net in both engines we score 28.5 % against Lc0 through TensorRT,
up from 23.0 % through CUDA graphs. The gate is 33 %. Sending the next call while the
last is on the card raises the nodes per second by 45 % and the score by nothing.**

## 1. The gate matches

Our engine with Lc0's net against Lc0 with the same net, 100 games each, the same
openings in the same order.

| network calls | leaves a call | won / drawn / lost | score | Elo |
|---|---:|---|---:|---:|
| CUDA graphs (2026-12-28) | 128 | 0 / 46 / 54 | 23.0 % | -210 ± 49 |
| TensorRT | 128 | 0 / 57 / 43 | **28.5 %** | **-160 ± 41** |
| TensorRT, overlap | 128 | 0 / 57 / 43 | 28.5 % | -160 ± 38 |
| TensorRT, overlap | 64 | 0 / 50 / 50 | 25.0 % | -191 ± 43 |

No game was lost on time, and we did not win one of the 400. The gate asks for 33 %,
which is -123 Elo: TensorRT closes about 50 of the 90 Elo that were missing.

## 2. What a search costs with Lc0's net

`bench/search_profile.py`, 51,200 nodes from six positions, cache on (43 % of the
positions come from it). Thousand nodes per second:

| leaves a call | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|
| CUDA graphs | 81 | 126 | 184 | 235 |
| TensorRT | 119 | 182 | 261 | 326 |
| TensorRT, overlap | 169 | 275 | 380 | |

The network call alone, in ms:

| positions in the call | 1 | 8 | 32 | 128 | 256 |
|---|---:|---:|---:|---:|---:|
| Lc0's net, CUDA graphs | 0.48 | 0.51 | 0.58 | 0.85 | 1.17 |
| Lc0's net, TensorRT | 0.28 | 0.34 | 0.36 | 0.47 | 0.61 |
| our net, TensorRT | 0.21 | 0.25 | 0.25 | 0.32 | |

- TensorRT takes the call at 128 leaves from 0.86 to 0.48 ms and the search from 184k
  to 261k nodes a second, a factor of 1.42. The estimate before the rental was 1.35 to
  1.45.
- With the call that cheap the network is 58 % of a search at 128 leaves and the tree
  42 %. With overlap the network is 40 %: **the thread that walks the tree is now the
  larger part.** It costs 1.4 µs a node in the core (`bench/tree_cost.py`) and 1.6 with
  the Python around it.

One move of 3 s (`bench/uci_speed.py`), nodes per second on the first search of a
position:

| | start | middlegame | rook ending |
|---|---:|---:|---:|
| ours, CUDA graphs, 128 | 183k | 138k | 405k |
| ours, TensorRT, 128 | 237k | 188k | 478k |
| ours, TensorRT, overlap, 64 | 241k | 191k | 475k |
| ours, TensorRT, overlap, 128 | 299k | 252k | 557k |
| Lc0 | 770k | 603k | 976k |
| Lc0 over ours with TensorRT at 128 | 3.2x | 3.2x | 2.0x |

## 3. Why overlap does not pay

Overlap keeps one call on the card while the tree is walked for the next, so twice the
leaves are chosen without each other's results. At 128 leaves it searches 1.45 times
the nodes and scores the same 28.5 %; at 64 leaves it has the in-flight count of plain
128, 5 % more nodes, and scores 25.0 % (inside the noise of 28.5).

A move at this clock is about 0.15 s, 40,000 nodes. Doubling the leaves in flight was
measured to cost 30 to 50 Elo at equal nodes, and 1.45 times the nodes is worth 60 to
75: the two nearly cancel, and the matches cannot tell the remainder from nothing.
Overlap stays off by default.

## 4. Our own nets at this clock

TensorRT at 128 leaves on both sides. The off-line arm is warm-A2 continued for
12,000 steps with positions one move off the games added (`net-diagnosis`,
`2026-12-29-what-fixes-the-value-off-the-line.md`).

| match | games | won / drawn / lost | score | Elo |
|---|---:|---|---:|---:|
| off-line arm against warm-A2 | 100 | 25 / 66 / 9 | **58.0 %** | **+56 ± 44** |
| off-line arm against Lc0 with its 96x8 net | 40 | 0 / 13 / 27 | 16.2 % | -285 ± 84 |

- **The net's gain holds at a clock.** It was +60 ± 39 at 800 nodes on mercury and is
  +56 ± 44 here, at 40,000 to 60,000 nodes a move.
- Against Lc0 the whole distance is still large. warm-A2 read 21 % in 40 games on
  2026-12-28 through CUDA graphs; the two readings are inside each other's noise, so
  this row says only that the distance has not closed.
- Our own net is faster than Lc0's in our engine (six blocks without
  squeeze-excitation against eight with): 405k, 236k and 535k nodes a second on the
  first search of the three positions.

## What is left to the gate

About 40 Elo, a factor of 1.25 in nodes that count. Lc0 searches 2 to 3.2 times our
nodes with the same net, on two threads. In order of what the profile says:

- **The tree.** One thread walks it, driven from Python, and the card waits for it. A
  second thread in the core, or the walk for the next call started before the last
  one's results are applied without doubling what is in flight, is where the factor is.
- The wrapper around the engine (unpack, translation, gather) is two small CUDA graphs,
  0.08 to 0.12 ms of a call for our net when it was measured on 2026-12-28. Not
  measured again here.
- `MAX_TIMED_SIMS` (500,000) is reached by a 3 s move with every setting above. It has
  to go up before longer clocks.

## Tests on the card

`tests/test_play_forward.py`, `test_lc0_net.py`, `test_eval_cache.py`,
`test_pipeline.py`: 63 passed, the four TensorRT tests for an Lc0 net among them for
the first time.

## Files

`box/setup.sh` (install, tests, profiles, speeds) and its log, `box/matches.sh` (the
gate matches), `box/own_nets.sh`, `box/rental-log.txt`, `matches/*.raw` (fastchess
output). The box was up for 2 h 10 min and cost $0.90.
