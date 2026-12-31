# Long run: 10x128 over 1.1 billion positions

2026-12-30 evening. The size study (`../2026-12-30-net-size-study`) picked 10x128 after one
pass over 374 million positions. This run asks what three times the data buys: the same net and
recipe over 1122 million positions of Lc0 data, with a copy split off and annealed at 340M, 680M
and 1020M, so the three checkpoints are the same run stopped at three lengths.

**At 5+0.05 the 680M checkpoint beats the 340M one by 96 ± 29 Elo and the 1020M one beats it
by 104 ± 29: the second 340M positions are worth about 100 Elo; what the third 340M adds at
the clock is not resolved (8 Elo, ± about 40), though at 800 nodes 1020M beats 680M by 38 ± 36. The 1020M net plays level with Lc0's 96x8 net in our own engine (-5 ± 28), the net
the gate is measured with. Validation top-1 rises from 47.9 to 49.3 to 50.5 % and has not
flattened. The run cost $9.49, of which $6.45 was the host's charge for the 165 GB of shards sent
to the box and $2.27 the card; the matches cost $1.31.**

## Training

Residual 10x128, batch 4096, 2e-3 constant after a 1000-step warm-up, a copy split off at each
mark and annealed over a tenth of the mark, bf16, compiled, eight sampler processes. One pass,
no position seen twice. The first 88 shards are the size study's. Scripts in `box/`, logs in
`logs/`.

| checkpoint | positions seen | top-1 | policy loss | value loss | hours into the run |
|---|---:|---:|---:|---:|---:|
| 340M | 374M | 47.88 % | 2.054 | 0.689 | 1.15 |
| 680M | 748M | 49.28 % | 2.014 | 0.680 | 2.47 |
| 1020M | 1122M | 50.46 % | 1.999 | 0.677 | 3.52 |

Top-1 and the losses are on the validation shard the size study used, for the annealed copy.
The size study's 10x128 read 48.22 % and 2.060 at its 340M mark with the same recipe and the
same first shards: the two runs agree to 0.3 points of top-1.

- Each doubling of the data still adds: +1.4 points of top-1 from 340M to 680M, +1.2 from 680M
  to 1020M. The curve has not flattened.
- The main line, at the constant rate, reads about 46 %, 48 % and 48.5 to 49 % just before the
  three marks (it moves half a point between readings); annealing adds 1.5 to 2 points at each.
- 98,500 positions/s while the main line runs alone, half that for the main line while a copy
  anneals beside it (both step on the same batches).

## Where the data came from

The shards were already converted on a home NAS (288 shards, 1168M positions, 151 GB) and were
pushed to the box while it trained: rsync at 25 MB/s at most, each shard moved into place whole,
the trainer's stream waiting for shards that had not arrived (`box/push.sh`, `box/fetch3.sh`).
A 5090 at 10x128 consumes about 13 MB/s of shards, so the push keeps ahead at half the cap.

Two interruptions, both on the push side:

- One transfer hung for half an hour (21:00 to 21:30) with its connection open. The box used up
  its buffer of 61 shards and training waited 5 minutes in all. `box/guard.sh` now ends a
  transfer that runs over 3 minutes, and the push's retry takes over.
- At 21:41 Vast rewrote the box's `authorized_keys` and dropped the key the NAS pushes with;
  the push gave up after six tries. The buffer covered the eight minutes until it was restarted.
  A loop on the box now puts the key back when it is gone.

Box: instance 69015293, RTX 5090 under an EPYC 7452 (12.8 cores), $0.604/h, 3.78 h. Training
itself was 3.52 h, of which about 5 minutes were spent waiting for data.

**The traffic cost more than the training.** Vast charged $9.49 for this box: $2.27 for the
card, $6.45 for 165 GB received ($0.039 a GB at this host), $0.70 for 250 GB of disk and $0.07
for traffic out. I chose the box by its hourly price and did not look at its traffic price.
Among the 5090 offers that night the price ran from $0.002 to $0.039 a GB, so the same push
costs between $0.35 and $6.45. A box that is sent data has to be chosen by card price plus
traffic (`inet_down_cost` in the offer), and with the disk the buffer needs (60 GB here), not
250.

## Matches at the clock

A rented RTX 5090 under a Ryzen 7 7800X3D ($0.40/h), 5+0.05, one game at a time, the 8-move
book, 200 games each. Both sides in our engine as it is played: the `call-profile` build,
TensorRT, 128 leaves a call, KeepTree and EarlyStop 133 (`clock/`). No game was lost on time
and no engine faulted.

| match | won / drawn / lost | Elo |
|---|---|---:|
| 1020M against 340M | 68 / 122 / 10 | **+104 ± 29** |
| 680M against 340M | 62 / 130 / 8 | **+96 ± 29** |
| 1020M against Lc0's 96x8 net (11258) in our engine | 39 / 119 / 42 | **-5 ± 28** |

- 680M and 1020M were not played against each other at the clock. The two matches against 340M
  differ by 8 Elo with an error of about ± 40, so this does not say whether the third 340M
  positions added anything at the clock. The match at 800 nodes below plays the two directly.
- **Our net is level with the gate's net.** The gate has our engine at 36 % (-100 ± 24) against
  Lc0 when both use Lc0's 96x8 net. With our own 1020M net in our engine the distance to Lc0
  with that net should be the same, which is the engine's share, mostly nodes a second
  (`2026-12-30-call-split` on `call-profile`). Not played directly.
- Lc0's 96x8 is a smaller net than ours (8 blocks of 96 filters against 10 of 128), from Lc0's
  own self-play training. In our engine the two run at about the same speed (below), so the
  comparison is at about equal nodes as well as equal time.

Nodes a second, first search of each position, 128 leaves (`clock/setup.log`):

| net | start | middlegame | rook ending |
|---|---:|---:|---:|
| 1020M (10x128) | 333,000 | 202,000 | 499,000 |
| the same, three launches a call (`AZ_TRT_ONE_GRAPH=0`) | 302,000 | 182,000 | 481,000 |
| Lc0's 96x8 in our engine | 301,000 | 215,000 | 525,000 |

The one-graph call, now the default, passed the 43 card tests on this box and is 4 to 11 %
faster than three launches with our own net.

Box: instance 69050625, 3.15 h, $1.31 as charged (10 minutes of it uploading the checkpoints from here).

## Matches at 800 nodes

Jupiter, 200 games each, PUCT, 8 leaves a call, nine games at a time (`jupiter/`):

| match | won / drawn / lost | Elo |
|---|---|---:|
| 340M against the size study's 10x128 (340M) | 70 / 72 / 58 | +21 ± 35 |
| 680M against 340M | 84 / 75 / 41 | **+76 ± 35** |
| 1020M against 340M | 110 / 62 / 28 | **+151 ± 39** |
| 1020M against 680M | 66 / 90 / 44 | +38 ± 36 |

- The first row is a repeat of the same recipe on the same first shards, with eight sampler
  processes instead of four: the two nets are within the error of one another.
- At equal nodes the third 340M positions do show: 1020M beats 340M by twice what 680M does,
  and beats 680M directly by 38 ± 36. The three matches are consistent with one another
  (76 + 38 = 114 against 151 measured, within the errors).
- The clock matches gave +96 and +104 over 340M. The fixed-node figures bracket them, so the
  clock result for the last third (8 ± 40) and this one (38 ± 36) do not contradict each other:
  the gain from the last third is somewhere between nothing and 75 Elo, most likely a few tens.

## What is next

- The 288 shards on the NAS are used up (1122M of their 1168M positions); 136 more, about 550M
  positions, were downloaded by 04:57 on 2026-12-31 (424 shards, 221 GB). The main line's own checkpoint (`resume.pt`) was not fetched
  before the box was destroyed, so a longer run either starts again over the larger set or
  continues from the annealed 1020M copy with a new warm-up. The driver should fetch
  `resume.pt` next time.
- The size study had 15x192 losing to 10x128 at the clock after 374M positions because of its
  speed, while winning by 76 Elo at equal nodes. Whether the larger net pays for its speed once
  it has three times the data is the next question for the net line.
