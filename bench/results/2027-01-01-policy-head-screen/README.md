# Policy-head screening: three things Lc0's training does differently

2027-01-01. After the 15x192 long run (`../2026-12-31-15x192-long-run`) showed that a larger
net gains little over 10x128, I read Lc0's training code (`lczero-training`) against ours. Our
residual net is Lc0's old one except for the policy head, the policy loss and the value
target. This run tries those three on the size study's recipe and data (one pass, 374M
positions, a copy annealed at the 340M mark), so each net can be set beside the ones we have.

**The conv policy head is worth half a point of top-1 at both sizes. Masking illegal moves in
the policy loss costs 0.6 points. Mixing 30 % of the search value into the value target is
worth 1.9 points on top: the 10x128 net with all three reads 49.82 % after 374M positions,
which the old recipe reached between 748M and 1122M. The step from 10x128 to 15x192 stays
small with the conv head (+0.43 points, +0.39 with the old head), so the head was not what
holds the larger net back. At 800 nodes the net with all three beats the old recipe on the
same data by 135 ± 40 Elo and is level with it on twice the data (+23 ± 32); 15x192 is not
ahead of 10x128 there (-7 ± 37). The box cost $3.13.**

## The arms

All: residual net with SE blocks, batch 4096, 2e-3 constant after a 1000-step warm-up, a copy
split off at 340M and annealed over 34M, bf16, compiled, the first 92 shards of the long
runs' order. Scripts in `box/`, logs in `logs/`.

| arm | net | policy head | policy loss | value target |
|---|---|---|---|---|
| `r10-fc` (long run, 340M copy) | 10x128 | dense, 2048 to 4672 | softmax over all outputs | game result |
| `r15-fc` (15x192 run, 340M copy) | 15x192 | dense | all outputs | game result |
| `r10-conv` | 10x128 | conv | all outputs | game result |
| `r15-conv` | 15x192 | conv | all outputs | game result |
| `r10-conv-mask` | 10x128 | conv | legal moves only (`--mask-illegal`) | game result |
| `r10-conv-mask-mix` | 10x128 | conv | legal moves only | 0.7 game result + 0.3 search value (`--value-mix 0.3`) |

- The dense head takes the trunk through a 1x1 conv to 32 channels and one dense layer; its
  2048 inputs are the same whatever the trunk's width. The conv head is a 3x3 conv at the
  trunk's width and a 1x1 conv to the 73 move planes (Lc0's default for residual nets). It
  has 0.4M parameters where the dense head has 9.8M: 10x128 is 3.64M parameters with it
  (13.06M before), 15x192 is 11.21M (20.44M before).
- `--mask-illegal` is new on this branch (`tests/test_masked_policy_loss.py`). The search
  already softmaxes over the legal moves only.
- The search value is the root value Lc0's search stored with each position.

## Validation

`bench/val_large.py`, 307,200 positions of the validation shard, the same for every net
(`logs/val_large.jsonl`; the older nets on the same sample in `logs/val_large-older.jsonl`). The policy loss is the cross-entropy over the legal moves, so that
nets trained either way can be compared; the value loss is against the game result for all.

| net | top-1 | policy loss (legal) | value loss | hours on the card |
|---|---:|---:|---:|---:|
| `r10-fc` | 47.99 % | 2.0660 | 0.6790 | 1.15 |
| `r15-fc` | 48.39 % | 2.0579 | 0.6802 | 3.63 |
| `r10-conv` | 48.50 % | 2.0521 | 0.6793 | 1.04 |
| `r15-conv` | 48.93 % | 2.0402 | 0.6803 | 3.37 |
| `r10-conv-mask` | 47.87 % | 2.0663 | 0.6816 | 1.03 |
| `r10-conv-mask-mix` | **49.82 %** | **2.0208** | **0.6738** | 1.03 |

Paired differences (standard error 0.07 to 0.08 points of top-1, 0.0005 in policy loss):

| step | top-1 | policy loss | value loss |
|---|---:|---:|---:|
| conv head at 10x128 (`r10-conv` - `r10-fc`) | +0.50 | -0.0139 | +0.0003 |
| conv head at 15x192 (`r15-conv` - `r15-fc`) | +0.54 | -0.0177 | +0.0001 |
| size with the dense head (`r15-fc` - `r10-fc`) | +0.39 | -0.0081 | +0.0011 |
| size with the conv head (`r15-conv` - `r10-conv`) | +0.43 | -0.0119 | +0.0010 |
| masking (`r10-conv-mask` - `r10-conv`) | -0.63 | +0.0142 | +0.0022 |
| value mix, on the masked net (`r10-conv-mask-mix` - `r10-conv-mask`) | +1.95 | -0.0455 | -0.0077 |
| all three (`r10-conv-mask-mix` - `r10-fc`) | +1.83 | -0.0452 | -0.0052 |

- **Conv head.** Better at both sizes by the same half point, with a third of the parameters
  and a little faster to train (100,100 positions/s against 98,500 at 10x128). 10x128 with
  it is already ahead of 15x192 with the dense head (+0.11 ± 0.07 points, -0.0058) at a third
  of the card time.
- **Size.** The larger net's lead in policy loss grows from 0.008 to 0.012 with the conv head
  and its lead in top-1 does not move. The dense head's bottleneck held both sizes back
  alike; it is not why 15x192 gains so little.
- **Masking.** Worse by 0.63 ± 0.07 points. I do not know why; one guess is that pushing
  down illegal moves is a useful extra task for the trunk. Lc0's old trainer has masking as
  an option that is off unless set; its current example config masks.
- **Value mix.** The largest effect here by far, and on the policy as much as on the value.
  It shows on the main line at the constant rate too (49 % just before the mark against
  45.5 to 46 % for the masked arm), so it is not an effect of the anneal. The value head is
  better even against the game result alone (0.6738 against 0.6816). For scale: on the old
  recipe 10x128 read 49.58 % after 748M positions and 50.56 % after 1122M.
- **What the run does not separate.** The mix was tried only with masking, and only at 0.3.
  Conv head with the mix and without masking is untested and is the likely best of these.

### Value off the game line

An earlier test (`net-diagnosis`, PR #13) found the search value as the whole target worse
than the game result, on a short continuation judged by the value after a random move. The
same check on the two masked nets (`bench/value_offline.py`, 1200 game positions and three
neighbours of each, mean squared error against Stockfish 19 at 40,000 nodes;
`logs/value_offline-*.txt`):

| net | game position | one of the net's other choices | one random move off | two off |
|---|---:|---:|---:|---:|
| `r10-conv-mask` (game result) | 0.072 | 0.207 | 0.318 | 0.328 |
| `r10-conv-mask-mix` (30 % search value) | 0.067 | 0.188 | 0.267 | 0.297 |
| Lc0's 96x8 net, for scale | 0.094 | 0.177 | 0.174 | 0.189 |

The mix is better in all four columns, most of all off the line (0.318 to 0.267 after a
random move). The gap to Lc0's net off the line, known since that diagnosis, is narrower but
still there.

## Matches at 800 nodes

Jupiter, 200 games each, PUCT, 8 leaves a call, nine games at a time (`jupiter/`):

| match | won / drawn / lost | Elo |
|---|---|---:|
| `r10-conv-mask-mix` against `r10-fc` (same 374M positions) | 104 / 66 / 30 | **+135 ± 40** |
| `r10-conv-mask-mix` against the long run's 680M copy (twice the data, old recipe) | 70 / 73 / 57 | +23 ± 32 |
| `r10-conv` against `r10-fc` | 66 / 81 / 53 | +23 ± 36 |
| `r15-conv` against `r10-conv` | 62 / 72 / 66 | -7 ± 37 |

- **Play confirms the validation figures.** The net with all three changes beats the old
  recipe on the same data by 135 Elo and is level with or ahead of the old recipe on twice
  the data. For scale, doubling the data on the old recipe was worth 76 ± 35 at 800 nodes.
- The conv head alone is +23 ± 36: in the direction of its half point of top-1, not resolved
  by 200 games.
- **15x192 is not ahead of 10x128 at equal nodes** with the conv head (-7 ± 37), although it
  leads by 0.43 points of top-1. With the dense head the size study had +76 ± 40 at this
  amount of data and the long runs +3 ± 35 and +42 ± 40 at twice and three times it. Taken
  together the larger net has never shown a lead that would pay for its speed.

## The run

Box: instance 69338214, RTX 5090 (500 W limit) under a 7800X3D in South Korea, $0.400/h,
6.79 h, $3.13 as Vast charged it ($2.72 card, $0.30 for 58 GB received, $0.10 disk). The
large net trained first, while the 92 shards (51 GB) were still arriving; the push took two
hours, with four transfers that hung and were ended by the guard after 15 minutes each.

One slip: the driver checked the box's trainer by counting help lines, expected one and found
two, and stopped with the box held. Fixed and restarted within five minutes.

## What is next

- 10x128 with the conv head and the value mix, without masking; and the mix at other ratios.
- The same recipe at 15x192, to see whether the larger net pulls ahead once the value target
  is less noisy.
