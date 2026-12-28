# The play engine on a CUDA card: +223 Elo at a clock, and 5 % against Lc0

2026-12-28, one rented box: RTX 5090 (capped by its host at 500 W of 600), Ryzen 7
7800X3D, PyTorch 2.14.1 with CUDA 13.0. Our warm-A2 net (6x96, 11.0M parameters), PUCT
(`Search=puct`). Lc0 0.32.1 with its `11258-96x8-se-5` net was built on the same box.

Speeds are `bench/search_profile.py`: six positions, 51,200 nodes each, nothing else on
the card. Matches are fastchess with the 4-ply book, both colours, root noise off, 100
games unless a count is given. Raw files: `profiles/`, `matches/`; the scripts that ran
on the box, the rental's log and the round-robin scorer: `box/`.

The box was up for 3 h 29 min at $0.407 an hour. With two boxes turned away first, the
session cost $1.50.

## What it says

1. **The engine is three to four times faster on the card at any width.** At 128
   leaves a call: 48k nodes/s this morning, 165k now, 228k through TensorRT. At 256:
   52k, 208k, 293k. Walking the tree while the card works (`Overlap`) and compiling the
   network (`Compile`) take the widest setting to 435k. Lc0 does 0.65M to 1.14M on the
   same box.
2. **A network call fell from 1.1-2.1 ms to 0.34-0.85 ms**, and to 0.23-0.63 ms
   compiled. What is left is a floor of about 0.3 ms that does not depend on how many
   positions the call carries.
3. **Nodes per second is not strength.** Leaves chosen for one call are chosen blind to
   each other's results. At 25,600 nodes, 256 leaves a call lose 92 Elo to 32 leaves,
   and the overlap loses another 81 at equal nodes. A doubling of nodes is worth 115 to
   140.
4. **At a clock (5+0.05) the new path beats the old by 223 ± 67 Elo**, both at 128
   leaves a call. Among five settings of the new path, 128 leaves without Overlap came
   first and the two widest, fastest settings came last.
5. **Against Lc0 on the same box at the same clock we score 5 %**: no wins and four
   draws in 40 games. Lc0 searches four to seven times our nodes there, and node for
   node its net is worth about three times ours.
6. **The lever that is left is the time a call takes.** Speed is the leaves in flight
   divided by the time a call takes, and leaves in flight cost strength. TensorRT runs
   the same network in 0.17 ms for 32 positions where the graphs take 0.41, and is in
   the engine as `Inference=tensorrt`: 228k nodes/s at 128 leaves against 165k. At the
   clock it is ahead of the graphs by 35 ± 55 at the same width and by 61 ± 81 with a
   call half as wide.

## 1. Nodes per second

PUCT, 51,200 nodes a search, thousands of nodes per second:

| leaves a call | eager PyTorch | CUDA graphs | + Overlap | + Compile |
|---:|---:|---:|---:|---:|
| 32 | 22 | 63 | 79 | 101 |
| 64 | | 113 | 137 | 186 |
| 128 | 63 | 164 | 220 | 279 |
| 256 | 80 | 208 | 289 | 393 |
| 384 | | 233 | 316 | 400 |
| 512 | | 258 | 333 | 435 |

- **Eager PyTorch** is the path the engine had, with today's cheaper tree. This morning,
  before the tree work, it read 20k at 32 leaves and 52k at 256
  (`bench/results/2026-12-28-rental/` on `head-bench`).
- **CUDA graphs** (`Inference`, on by default on CUDA): `play_forward.PlayForward`.
  BatchNorm folded into the convolutions, half precision, channels-last, one CUDA graph
  per batch size, bit-packed planes up and only the legal moves' logits down.
- **Overlap** (off by default): the next call's leaves are chosen while the card works
  on the current one, so up to two calls' leaves are in flight.
- **Compile** (off by default): `torch.compile` on the folded network before the graphs
  are captured. About a second of start-up per batch size.

Lc0 on the same box, `go movetime 5000`, default settings: 768k nodes/s from the start
position, 651k in a middlegame, 1,145k in a rook ending. Our six positions include those
three, and the figures above are their average, so we are 1.5 to 2.6 times behind at
our widest and fastest setting, 3 to 5.5 times behind at 256 leaves without the two
options, and 4 to 7 times behind at 128 leaves, which is the setting that plays best
(section 5).

## 2. Where a call's time goes

One network call through the engine's own path, milliseconds, by positions in the call:

| positions | eager | graphs | graphs, compiled |
|---:|---:|---:|---:|
| 1 | 1.14 | 0.34 | 0.23 |
| 8 | 1.21 | 0.35 | 0.25 |
| 32 | 1.32 | 0.45 | 0.33 |
| 128 | 1.56 | 0.59 | 0.46 |
| 256 | 2.10 | 0.85 | 0.63 |

Inside a graphed call of one position (0.32 ms): 0.006 ms filling the pinned buffers,
0.016 ms copying up, **0.29 ms replaying the graph**, 0.007 ms copying down. The replay
is about 120 small kernels one after another, 2-3 µs each whatever they compute (my
count from the network's layers, not a trace). Compiling fuses some of them. Past that
floor a position costs 2.0 µs of card time, 1.5 µs compiled.

The tree, on one CPU thread, per node:

| | µs a node |
|---|---:|
| eager path this morning (3,200 nodes a search) | 4-6 |
| packed planes instead of 7,616 floats a position | 2.5-2.7 |
| priors kept on the edges | 1.9-2.3 |
| short scans, no scatter, table for move indices, fewer allocations | 1.3-1.6 |

With graphs alone the network call is 66-90 % of a search. With Overlap and Compile it
is 38-48 % at 256 leaves and more, and the tree is the rest.

## 3. Half precision

2,048 positions from random games, the graphed call against the eager fp32 net
(`bench/forward_check.py`):

| precision | most likely move unchanged | largest change in a move's probability | largest change in the value |
|---|---:|---:|---:|
| fp32 | 99.95 % | 0.2 points | 0.003 |
| fp16 | 99.3 % | 0.7 points | 0.006 |
| bf16 | 96.1 % | 5.4 points | 0.041 |

fp16 is the default. bf16 is what the self-play fast path uses; it is clearly coarser,
and whether that costs self-play anything has not been measured.

In a match at 800 nodes the graphed fp16 call against the eager one scores -21 ± 44
(100 games), and -8 ± 41 in the 82 games of an earlier run of the same match that was
cut short: no difference these can see.

## 4. What a wide call costs at equal nodes

PUCT against itself, same nodes, differing only in the setting named:

| nodes | setting | against | score | Elo | where |
|---:|---|---|---:|---:|---|
| 800 | 32 leaves | 8 leaves | 42.5 % | -53 ± 47 | mercury |
| 3,200 | 128 leaves | 32 leaves | 37.0 % | -92 ± 44 | mercury |
| 3,200 | 256 leaves | 32 leaves | 29.0 % | -156 ± 55 | mercury |
| 25,600 | 256 leaves | 32 leaves | 37.0 % | -92 ± 43 | 5090 |
| 25,600 | 256 leaves, Overlap | 256 leaves | 38.5 % | -81 ± 42 | 5090 |

Eight times the budget did not make 256 leaves much cheaper: -156 at 3,200 nodes, -92
at 25,600. Over these matches a doubling of the leaves in flight costs 30 to 50 Elo
(my reading of five matches, each ± 45). A doubling of nodes is worth 115 to 140
(`bench/results/2026-12-28-gap-to-lc0/`). So a wider call pays while doubling it
brings clearly more than a third of a doubling in speed: 32 to 64 leaves does (1.8
times the nodes per second), 128 to 256 barely (1.27 times).

## 5. At a clock

5+0.05, one game at a time so the engine to move has the card to itself. A move gets
about a tenth of a second. No game was lost on time.

Five settings of the new path, all against all, 120 games, 48 for each setting:

| setting | nodes/s (section 1) | leaves in flight | score | Elo against the field |
|---|---:|---:|---:|---:|
| 128 leaves | 164k | 128 | 63.5 % | +97 (+25 to +177) |
| 64 leaves, Overlap | 137k | 128 | 53.1 % | +22 (-49 to +95) |
| 32 leaves | 63k | 32 | 46.9 % | -22 (-95 to +49) |
| 128 leaves, Overlap | 220k | 256 | 44.8 % | -36 (-107 to +31) |
| 256 leaves, Overlap | 289k | 512 | 41.7 % | -58 (-138 to +15) |

Twelve games a pair, so only the ends of the table are settled: 128 leaves is ahead,
and going wider or overlapping from there loses more per node than it gains in nodes.
At the same number of leaves in flight (128), the plain setting is the faster one and
came out ahead. **Overlap does not pay at this clock**; it stays an option for longer
ones, where it has not been tried.

Then, head to head:

| ours | opponent | games | score | Elo |
|---|---|---:|---:|---:|
| graphs, 128 leaves | eager PyTorch, 128 leaves | 60 | 78.3 % | **+223 ± 67** |
| graphs, 128 leaves, Overlap | eager PyTorch, 128 leaves | 60 | 65.0 % | +108 ± 61 |
| graphs, 128 leaves | Lc0 0.32.1, its 96x8 net | 40 | 5.0 % | 0 wins, 4 draws |
| TensorRT, 128 leaves | graphs, 128 leaves | 60 | 55.0 % | +35 ± 55 |
| TensorRT, 64 leaves | graphs, 128 leaves | 40 | 58.8 % | +61 ± 81 |

- The new path searches 2.6 times the nodes of the old at 128 leaves (164k against
  63k), which is 1.4 doublings; at 115 to 140 Elo a doubling that predicts 160 to 195,
  and the match says 223 ± 67.
- **Against Lc0 the engine is not close.** At equal nodes our net lost 177 ± 65 to
  Lc0's (800 nodes each, `bench/results/2026-12-28-gap-to-lc0/`). At this clock Lc0
  also searches four to seven times our nodes, which at its 150 Elo a doubling is
  another 300 to 420. The two together are what a 5 % score looks like. Lc0 keeps
  its tree from move to move as well, which we do not.

## 6. TensorRT

`bench/trt_trial.py`: the folded half-precision network exported to ONNX and built
into a TensorRT 11.5 engine per batch size (2.3 s each, 51 to 56 layers). One call
with the planes already on the card, against the graphed call from packed planes:

| positions | TensorRT | graphs |
|---:|---:|---:|
| 1 | 0.14 ms | 0.32 ms |
| 8 | 0.16 | 0.33 |
| 32 | 0.17 | 0.41 |
| 128 | 0.24 | 0.57 |
| 256 | 0.34 | 0.82 |

On 512 real positions its half precision keeps the most likely move on 98.4 %, moves
a probability by at most 2.6 points and a value by at most 0.010: coarser than
PyTorch's half precision (section 3), finer than bf16. (The trial's own check used
random planes, which the network was never trained on, and reads as nonsense; the
figures here are from positions out of random games.)

In the engine (`Inference=tensorrt`, `play_forward.TrtForward`) the planes are
unpacked and the legal logits gathered by two small CUDA graphs either side of the
TensorRT call. That adds 0.08 to 0.12 ms to the bare call, so the engine's call is
0.22 ms for one position and 0.45 ms for 256:

| leaves a call | graphs | TensorRT | TensorRT + Overlap |
|---:|---:|---:|---:|
| 32 | 63k | 92k | 129k |
| 64 | 113k | 155k | 226k |
| 128 | 165k | 228k | 341k |
| 256 | 208k | 293k | 438k |
| 512 | 258k | 324k | 461k |

At the clock (the last two rows of section 5's second table) TensorRT is ahead of
the graphs by 35 ± 55 at the same width, where 1.38 times the nodes predict about 55.
Spending the speed on a narrower call instead (64 leaves at 155k nodes/s, against the
graphs' 128 leaves at 165k) reads +61 ± 81. Neither is settled by 40 to 60 games; both
point the way section 4 does.

Three widths of the TensorRT path against each other at the same clock, 60 games, 40
for each: 64 leaves 56.2 % (+44, -41 to +134), 128 leaves 50.0 %, 32 leaves 43.8 %
(-44, -134 to +41). Not separated; 64 and 128 are both reasonable, and the narrower one
has the two hints in its favour.

`Inference=tensorrt` is off by default: it needs a package PyTorch does not bring.
At equal nodes it plays the same: -3 ± 59 against the graphs at 800 nodes each.

## 7. Larger budgets at fixed nodes

mercury does about 5,000 nodes a second, so these were played here: the graphed path,
32 leaves a call, six games at once.

| match | score | Elo |
|---|---:|---:|
| A2, 12,800 nodes against 3,200 | 82.5 % | +269 ± 54 |
| A2, 12,800 nodes against Lc0, 12,800 nodes | 28.5 % | -160 ± 48 |

- Two doublings from 3,200 are worth about 135 each. With mercury's matches (+230 for
  800 to 3,200, +139 for 3,200 to 6,400) PUCT gains 115 to 139 a doubling with our net
  from 800 to 12,800 nodes, against Lc0's 133 to 166 with its net.
- The network's deficit at equal nodes is the same at 12,800 nodes as at 800 (-177 ±
  65). It is a fixed handicap of about three times the nodes, not one that search
  grows or shrinks.

## 8. What went wrong on the way

- **The graphs outlived the weights they were captured from.** A CUDA graph records
  addresses. The folded copy of the network was a local of the constructor, so its
  memory was free for reuse as soon as the constructor returned. The engine ran
  correctly until an eager call followed the capture, which let cuDNN time its
  algorithms and empty the cache: an illegal memory access. The copy is now kept on the
  object and a test runs eager calls and frees memory between two replays. The first
  speed figures were taken before the fix; they were repeated after it.
- **`torch.compile` stopped compiling after eight batch sizes** and ran the rest
  uncompiled with only a warning. The limit is raised to cover every size.
- **Six games at once were no faster than one**: the engines took turns on the card.
  With NVIDIA's MPS daemon running they share it, and fixed-node matches went three
  times as fast. The first 82 games of the first match were played without it.
- **Two of five offers were turned away** for sending under 5 Mbps back to Sweden; all
  three were the same host's machines in South Korea.

## What this does not show

- **One box, one net size, one clock.** 5+0.05 gives a move about a tenth of a second.
  Longer clocks give larger budgets, where wide calls cost less; how much less is one
  match here (25,600 nodes).
- **Lc0 with the same net at a clock.** The engine can search with an Lc0 net, but only
  through the eager path. Until that net runs through the graphs, a clock match against
  Lc0 mixes the engine's speed with our network's weakness.
- **Search threads.** The tree runs on one thread; Lc0 used its default two.
- **Compile in a match.** Its 20 seconds of start-up were not tried against fastchess.
- **The 0.1 ms TensorRT's call loses to unpacking and gathering** around it. Doing
  both inside the engine, or sending small calls as plain planes, would recover most
  of it.
- **mercury.** Nothing here changes the engine off CUDA except the cheaper tree.
