# Rented 3090 and 5090: transformers, self-play, the play engine, Lc0's data

2026-12-28, `bench/rent_bench.sh` on Vast.ai, one box per card, torch 2.14.1+cu130.
Follows `../2026-12-27-rental/README.md`, which chose the 5090 from training speed alone
and left four things unmeasured: a rented 3090, transformer nets, self-play on the fast
path, and how fast Lc0's data arrives and converts. Single runs throughout.

## What to rent

- **A 5090 under a current desktop CPU.** The cheapest 5090 offers are exactly that
  (Ryzen 7 7800X3D, $0.40/h), and they are also the hardware the goal names.
- **A 3090 only when its whole price is under about $0.14/h**, or $0.20/h for one that
  is not power-capped, and the wall clock does not matter. The 5090 was 2.9-3.2 times
  this 3090 at every net, residual or transformer, at 1.7 times its price.
- **Look at the box, not the listing.** Both cards were power-capped by their hosts, the
  3090's storage fee added 24 % to its listed price, and four of the first seven offers
  could not send 5 Mbps back to Sweden. The script now turns away a box on network or CPU
  speed and records the power cap.
- **Ask for the card's full power.** Vast lists each host's power limit, and it decides
  the speed: a 3090 held to 160 W trained at half the rate of one held to 260 W. The
  script takes `MINPOWER`.
- **A box of several cards is several single cards, at a higher price each.** The cards
  do not slow each other, but they are not cheaper together, and our trainer uses one
  card, so such a box runs one arm per card. See "Boxes of several cards".
- **The CPU matters for play and for small nets in self-play, and not for training.** A
  tree on the card is not worth building: see "Self-play".

## The two boxes

| | RTX 3090 | RTX 5090 |
|---|---|---|
| where | Quebec | South Korea |
| listed, charged with a 40 GB disk | $0.193/h, $0.239/h | $0.401/h, $0.407/h |
| CPU | Xeon E5-2683 v4, 2.1 GHz (2016), 16 threads of the host's 32 | Ryzen 7 7800X3D, 16 threads |
| RAM | 62 GB | 30 GB |
| card power limit (standard) | 260 W (350 W) | 500 W (600 W) |
| sent back to Sweden | 30 Mbps | 10 Mbps |
| offers turned away first | 3, all California, 0-0.4 Mbps back to here | 2 at 3-4 Mbps, 1 that never started |

Per-dollar figures below use the charged price.

## Training (`supervised_throughput.py`, GPU step on a reused batch)

Best of bf16 and compile+bf16 at batch 256, 1024 and 4096; compile+bf16 won everywhere.
`tWxL` is a transformer over the 64 squares, W wide and L layers deep, heads of 32,
feed-forward 1.5 W, our inputs and outputs, no smolgen: about the shape of Lc0's nets of
the same name, and somewhat cheaper than theirs. Nothing has been trained with it.

| net | parameters | 3090 pos/s | 5090 pos/s | 5090 / 3090 | $ per billion positions, 3090 | 5090 |
|---|---:|---:|---:|---:|---:|---:|
| 6x96 | 11.0M | 68.2k | 200.6k | 2.9 | 0.97 | **0.56** |
| 10x128 | 13.1M | 34.7k | 105.1k | 3.0 | 1.92 | **1.08** |
| 15x192 | 20.4M | 10.8k | 32.2k | 3.0 | 6.13 | **3.51** |
| t256x10 | 5.0M | 12.7k | 36.2k | 2.9 | 5.23 | **3.12** |
| t512x15 | 28.0M | 3.1k | 9.1k | 2.9 | 21.4 | **12.5** |
| t1024x15 | 110.8M | 0.96k | 3.06k | 3.2 | 69.0 | **37.0** |

- **The cards rank the same for transformers as for residual nets**, and by the same
  factor. Nothing about a transformer changes which card to rent.
- **The 5090 repeats**: 200.6k / 105.1k / 32.2k here against 202.5k / 105.4k / 32.1k on
  yesterday's host.
- **This 3090 is a third slower than the borrowed one** (68k against 101k at 6x96,
  2026-11-15, an older torch). It ran pinned at its 260 W cap with the clock moving
  between 1365 and 1590 MHz. One rented 3090 is not the card; it is what one host gives.
- **A transformer costs far more per position than its size suggests.** t256x10 has a
  quarter of 15x192's parameters and trains barely faster. A net the size of Lc0's largest
  (t1024x15) is $37 per billion positions.
- **Memory limits the batch, not the speed.** Peak memory at batch 1024: 4.5 GB
  (t256x10), 13.2 GB (t512x15), 27.2 GB (t1024x15); four times that at 4096. But the
  rate hardly moves with the batch: t1024x15 does 2.95k at batch 256 and 3.06k at 1024
  on the 5090. So 24 GB trains every shape here, at batch 256 for the largest.
- Sampler, one core: 120k pos/s on the Xeon, 281k on the Ryzen. Feeding 6x96 on a 5090
  takes two workers on either.

## CPU check (`tree_speed.py`, one thread, a fake network)

| CPU | self-play evaluations/s | one large tree, nodes/s |
|---|---:|---:|
| Ryzen 7 7800X3D (the 5090 box) | 666k | 454k |
| Xeon E5-2683 v4, 2.1 GHz (the 3090 box) | 244k | 145k |
| Core i5-6600K (saturn, sharing its cores) | 151k | 115k |

The check predicts what one self-play thread delivers with a real net: 0.36 of the
figure on both boxes (241k of 666k, 90k of 244k). `rent_bench.sh` turns a box away
below `MINTREE`, 200k by default; ask for 500k when the box is to play or to run
self-play with a small net.

## Self-play (`generation_profile.py`, streaming, packed bridge, CUDA graphs, compiled, bf16)

32 simulations a move, 1024 games in flight per pool, one pool per CPU thread.

| net | pools | 5090 evaluations/s | card busy |
|---|---:|---:|---:|
| 6x96 | 1 | 241k | 44 % |
| 6x96 | 2 | 260k | 61 % |
| 6x96 | 4 | 356k | 83 % |
| 6x96 | 8 | 469k | 91 % |
| 6x96 | 12 | 495k | 92 % |
| 10x128 | 2 | 196k | not read |
| 10x128 | 6 | 281k | 96 % |
| 15x192 | 2 | 109k | not read |
| 15x192 | 6 | 109k | 98 % |

- **With a desktop CPU the card can be filled at every size.** 15x192 needs two threads;
  6x96 needs eight or more and still leaves 8 % of the card.
- **So a tree on the card has almost nothing to win**: at most that 8 % for the smallest
  net, before paying for move generation on the card, and nothing for the nets we are
  heading to. The slow Xeon is a different matter for small nets (one thread gave 90k
  with the 3090 half idle), and the answer there is the CPU check, not a rewrite.
- Threads do not add up: two pools gave 8 % more than one. The pools share Python.
- **What self-play costs on this box** ($0.407/h, 32 simulations, about 150 plies):

  | net | games/h | $ per million games | $ per billion positions |
  |---|---:|---:|---:|
  | 6x96 (8 pools) | 352k | 1.16 | 7.7 |
  | 10x128 | 211k | 1.93 | 12.9 |
  | 15x192 | 82k | 4.98 | 33 |

  A self-play position costs 9 to 14 times a training position at the same net, before
  counting that Lc0's positions were searched with 800 nodes and these with 32.
- The 3090 rows (`RTX_3090-selfplay_fast.txt`) split one 1024-game pool across the
  threads, which shrinks the batches; only its one-pool row is a fair reading: 90k
  evaluations/s, card 51 % busy. `RTX_5090-selfplay_fast.txt` has the first attempt on
  the 5090, which ran out of memory above one pool; `RTX_5090-selfplay_fast2.txt` is
  the table above. "Not read": the load sampler returned 0 on the two-pool runs.

## The play engine on the 5090 (`search_profile.py`, branch `puct-play`, warm-A2, 3200 nodes)

| search | leaves asked per call | positions per call | nodes/s | network share |
|---|---:|---:|---:|---:|
| Gumbel | 8 | 7.6 | 5.8k | 96 % |
| Gumbel | 32 | 18.9 | 13.1k | 92 % |
| Gumbel | 128 | 22.2 | 14.9k | 91 % |
| PUCT | 8 | 7.9 | 6.2k | 97 % |
| PUCT | 32 | 29.9 | 20.3k | 92 % |
| PUCT | 128 | 97.5 | 48.5k | 80 % |
| PUCT | 256 | 143.3 | 52.3k | 70 % |

The network alone through the engine's call: 0.9k positions/s at batch 1, 23.8k at 32,
81k at 128, 126k at 256. Lc0 0.32.1 on the same box with its 96x8 net (`cuda-auto`,
default settings, 5 s on three positions): **0.64M, 0.76M and 1.12M nodes/s**.

- **On the 5090 our engine is far behind Lc0 at the same net size**: 12 to 21 times
  slower at its widest setting (52k nodes/s), 30 to 55 times at the default 32 leaves.
  On mercury the two are level (PUCT at 32 leaves 5.2k, Lc0 3.9-5.1k), so this is about
  the card: Lc0 keeps it busy and we do not.
- **A call costs 1.25-1.9 ms whatever it carries**, which is Python and eager PyTorch,
  not the card: self-play on the same card gets 241k evaluations/s from one thread.
  The inference path (plan item E3) is the engine work that matters on rented hardware.
- PUCT fills wider calls than the Gumbel search can: 143 positions a call against 22.
  Whether a call that wide costs strength per node is not measured.
- Lc0's node counts include positions it found in its cache, so its network calls per
  second are fewer than its nodes per second.

## Lc0's data on the box (plan item N3)

From `storage.lczero.org` to the 5090 box, test80 tars from 2025:

| streams | MB/s in all |
|---:|---:|
| 1 | 2.0 |
| 3 | 5.1 |
| 8 | 11.9 |
| 16 | 21.6 |

- One 1.17 GB tar holds 5.48M positions in 49.9k games (4 % of games skipped, Chess960
  mostly): 213 bytes a position. The shard is 136 bytes a position.
- Conversion, one core: **80k positions/s** with every game replayed and checked, 85k
  without. Four workers on four tars: 246k/s.
- **The download is the limit, by connection.** One stream brings 9.5k positions/s; one
  core converts eight streams' worth. Training 15x192 (32k/s) needs four or five streams
  and half a core; 6x96 (201k/s) would need about thirty. All of test80 (9.4 TB) is five
  days at sixteen streams.
- One host and one morning. A host elsewhere may see a different rate per stream. The
  storage is a volunteer project's; a long pull should stay at a few streams.

## Boxes of several cards (`train-all`, `selfplay-all`)

Each measurement on card 0 alone, then on every card at once, one process a card.

| | 2 x RTX 5090 | 4 x RTX 3090 |
|---|---|---|
| where | Estonia | Argentina |
| listed, charged, per card | $1.23/h, $1.26/h, $0.63/h | $0.865/h, $0.875/h, $0.22/h |
| CPU | EPYC 7452, 24.6 cores of the host's 64 threads | Threadripper 1900X, 8 cores, 16 threads |
| card power limit (standard) | 575 W (575 W) | **160 W** (350 W) |
| CPU check, self-play evaluations/s | 370k | 353k |

Training, batch 1024, compile + bf16, positions/s per card:

| net | 2 x 5090, alone | both busy | 4 x 3090, alone | all four busy |
|---|---:|---:|---:|---:|
| sampler, one core | 130k | 128k, 130k | 131k | 118-120k |
| 6x96 | 59.8k | 64.6k, 64.2k | 30.9k | 30.4-33.8k |
| 15x192 | 31.0k | 27.1k, 26.9k | 5.5k | 5.4-6.0k |
| t512x15 | 9.2k | 9.2k, 9.2k | 1.35k | 1.32-1.45k |

Self-play, the fast path, evaluations/s per card:

| net, pools a card | 2 x 5090, alone | both busy | 4 x 3090, alone | all four busy |
|---|---:|---:|---:|---:|
| 6x96, 4 pools | 306k | 323k, 318k | 93k | 90-99k |
| 15x192, 2 pools | 92.6k | 93.1k, 93.6k | 17.3k | 16.5-17.7k |

- **Cards on one box do not slow each other.** Every row is within 8 % of the card
  alone, but one: 15x192 training on the two 5090s lost 13 % with both busy. The
  transformer that ran straight after it lost nothing, so the cause is not known, and it
  is one run.
- **They are not cheaper together.** The cheapest two-5090 box cost $0.63 per card-hour
  against $0.41 for a single card, which makes it a third worse per dollar. The cheapest
  usable four-3090 box cost $0.22 per card-hour, about a single 3090's price, and it was
  cheap because its cards are held to 160 W.
- **A small net at a small batch is held back by a slow CPU even in training**: 6x96 at
  batch 1024 ran at 60k positions/s on this 5090 and 126k on the 7800X3D box. 15x192 and
  the transformer do not care.
- Eight cores fed four cards: self-play with sixteen pool threads lost nothing, because
  cards at 160 W ask for little.

## Power caps

Vast lists the power limit a host has set on its cards (`gpu_max_power`, searchable). On
three boxes it was exactly what `nvidia-smi` reported there: 160, 260 and 575 W.

| RTX 3090 held to | 6x96 pos/s | 15x192 | t512x15 | self-play 15x192, evaluations/s |
|---|---:|---:|---:|---:|
| 160 W (the box of four) | 30.9k | 5.5k | 1.35k | 17k |
| 260 W (the single card) | 60.4k | 10.8k | 3.1k | not run |

Batch 1024, compile + bf16. The borrowed 3090 at its standard 350 W did 101k at 6x96
(batch 4096, an older torch, 2026-11-15), where the 260 W card does 68k.

- **100 W less halved the card.** A 3090 at 160 W is a sixth of a 5090 in self-play at
  15x192 (17k against 109k evaluations/s), at half a 5090's price per card.
- That morning 42 of 76 listed 3090 offers were below 350 W (down to 200 W) and 64 of
  139 5090 offers below 575 W (down to 400 W). Among single 3090s passing the script's
  filters, the cheapest at full power was $0.174/h listed, against $0.153/h for any.
- `rent_bench.sh` takes `MINPOWER=<watts>` and shows the limit beside each offer.
  `vast_prices.py` records it from 2026-12-28 10:00.

## What went wrong, and what the script does now

- Three 3090 offers and two 5090 offers failed the network test; one 5090 never left
  "loading". The script moves to the next offer by machine, not by offer id.
- `selfplay-fast` first split one pool's games across the threads (the 3090 rows), then
  held too many finished games in RAM (2048 a generation ran the 30 GB box out of
  memory). It now keeps 1024 games in flight per pool and a fixed number per generation.
- The engine part shared a cargo target directory with the benchmark tree and linked the
  wrong `az-core`. Each tree now builds in its own.
- `ATTACH=<instance>` runs parts on a box already set up; the 5090's later parts ran
  that way after the first script was stopped.

## Not measured

- A rented 3090 at its full 350 W. The borrowed card says about 1.5 times the 260 W one,
  which at $0.17-0.20/h would be level with a 5090 per dollar, at half the speed.
- Self-play on a 5090 under a slow CPU, and on a 3090 with the corrected settings.
- Interruptible instances: the lowest bids were $0.10/h for both cards that morning.
- The engine with the inference path fixed, which is what a node-rate comparison with
  Lc0 on this card should be made with.

Listed prices that morning, single-card offers passing the script's filters:
3090 $0.13-0.49/h (median 0.28), 5090 $0.40-1.34/h (median 0.79). `bench/vast_prices.py`
is recording every offer hourly for a week (on saturn, until 2027-01-04).

Spent: $1.81 in all (Vast credit 19.05 -> 17.24): $0.82 on the two single-card boxes,
$0.99 on the two boxes of several cards.
