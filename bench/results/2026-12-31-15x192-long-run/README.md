# 15x192 over 1.1 billion positions

2026-12-31. The size study (`../2026-12-30-net-size-study`) had 15x192 beating 10x128 by 76 Elo at
equal nodes and losing by 69 at the clock, after 374 million positions. The 10x128 long run
(`../2026-12-30-long-run`) then showed that three times the data is worth about 100 Elo. This
run asks whether 15x192 pays for its speed once it has that much data: the same 288 shards in
the same order, the same recipe and the same three marks as the 10x128 long run.

**It does not. At 5+0.05, 15x192 loses to 10x128 at equal data by 60 ± 28 Elo at 680M and by
69 ± 26 at 1020M, the same margin as at 340M in the size study. Against Lc0's 96x8 net in our
engine it scores -30 ± 32, where 10x128 was level (-5 ± 28). On 307,000 validation positions
its lead over 10x128 is 0.39 points of top-1 at 340M, 0.37 at 680M and 0.02 at 1020M: the
larger net gains less from the last third of the data than the smaller one. It searches at
62 to 69 % of 10x128's speed; at 800 nodes it is ahead by 3 ± 35 at 680M and 42 ± 40 at 1020M,
less than the speed costs. 10x128 stays the net to play. The box cost $6.78. A recipe
test from the run's resume file (last section but one) found that the tail of the schedule is
worth a third of a point of top-1 but does not put the larger net ahead; it cost $1.92.**

## Training

Residual 15x192 (20.4M parameters), batch 4096, 2e-3 constant after a 1000-step warm-up, a copy
split off at each mark and annealed over a tenth of the mark, bf16, compiled, six sampler
processes. One pass, no position seen twice. Scripts in `box/`, logs in `logs/`.

| checkpoint | positions seen | top-1 | policy loss | value loss | hours into the run |
|---|---:|---:|---:|---:|---:|
| 340M | 374M | 48.19 % | 2.050 | 0.688 | 3.63 |
| 680M | 748M | 49.98 % | 2.009 | 0.677 | 7.48 |
| 1020M | 1122M | 50.26 % | 1.993 | 0.679 | 10.75 |

These are the trainer's own readings, for the annealed copy, on 8,192 positions of the
validation shard. That sample leaves about half a point of top-1 unresolved; the next section
scores the nets on a larger one.

- 31,800 positions/s while the main line runs alone, 16,000 while a copy anneals beside it. The
  card ran under a 500 W limit.
- The main line, at the constant rate, reads 46.3 to 46.5 % before the first mark, 47.5 to
  49.3 % before the second and 48.7 to 49.6 % before the third. The 10x128 main line read about
  46 %, 48 % and 48.5 to 49 % at the same points: at the constant rate the two nets are not
  apart.
- All three annealed copies and the main line's `resume.pt` (step 273,927, 1,122M positions)
  are on mercury in `~/repos/chessbot/runs/n3/res-15x192/`.

## Validation on a larger sample

`bench/val_large.py` draws 300 batches of 1024 positions from the validation shard once and
scores every net on the same positions, so differences between nets are paired
(`logs/val_large.jsonl`; standard errors from the spread over batches).

| mark | 10x128 top-1 | 15x192 top-1 | difference | 10x128 policy loss | 15x192 policy loss | difference |
|---|---:|---:|---:|---:|---:|---:|
| 340M | 47.99 % | 48.39 % | +0.39 ± 0.07 | 2.0684 | 2.0603 | -0.0081 |
| 680M | 49.58 % | 49.95 % | +0.37 ± 0.07 | 2.0289 | 2.0219 | -0.0070 |
| 1020M | 50.56 % | 50.58 % | +0.02 ± 0.07 | 2.0100 | 2.0063 | -0.0037 |

- From 680M to 1020M, 10x128 gains 0.98 ± 0.06 points of top-1 and 15x192 gains 0.64 ± 0.06.
  The larger net's lead in policy loss halves and its lead in top-1 is gone.
- Value loss is the same for the two at every mark (10x128 and 15x192: 0.679 and 0.680, 0.672
  and 0.672, 0.668 and 0.667).
- Why the larger net gains less is not known. The recipe was set on the smaller nets (the
  rate, and an anneal over a tenth of the mark), and the main lines of the two nets read the
  same at the constant rate, which points at the rate rather than the size as what bounds
  both. That is a guess; no run here tests it.

## Matches at the clock

Same box as the training (RTX 5090 under a 7800X3D), our engine on both sides with TensorRT,
128 leaves a call, KeepTree, EarlyStop 133, one game at a time, 200 games each from the 8-move
book, 5+0.05. No time losses, no faults. Raw output in `clock/`.

| match | won / drawn / lost | Elo |
|---|---|---:|
| 15x192 against 10x128, both at 1020M | 13 / 135 / 52 | **-69 ± 26** |
| 15x192 against 10x128, both at 680M | 17 / 132 / 51 | **-60 ± 28** |
| 15x192 at 1020M against Lc0's 96x8 net | 34 / 115 / 51 | -30 ± 32 |
| size study: 15x192 against 10x128, both at 340M | 26 / 109 / 65 | -69 ± 34 |

Nodes a second in the first search of a position, in thousands (`clock/setup.log`):

| net | start | middlegame | rook ending |
|---|---:|---:|---:|
| 15x192 at 1020M | 229 | 126 | 383 |
| 10x128 at 1020M | 336 | 204 | 492 |
| Lc0's 96x8 | 296 | 214 | 483 |

- 15x192 runs at 68 % of 10x128's speed from the start position, 62 % in the middlegame and
  78 % in the rook ending. At about 90 Elo for a doubling of time (the yardstick measured on the
  engine line, PR #22), 62 to 68 % of the nodes costs 50 to 60 Elo.
- The clock margin is the same at all three amounts of data (-69, -60, -69), so more data did
  not move the trade. At 1020M, where validation finds no difference between the nets, the
  margin is about what the speed alone costs.
- At equal nodes the larger net's lead is small at these amounts of data: see the next
  section.
- The 43 card tests passed on this box before the matches.

## Matches at 800 nodes

Jupiter, 200 games each, PUCT, 8 leaves a call, nine games at a time (`jupiter/`), 15x192
against 10x128 at equal data:

| data | won / drawn / lost | Elo |
|---|---|---:|
| 340M (size study) | 88 / 67 / 45 | +76 ± 40 |
| 680M | 61 / 80 / 59 | +3 ± 35 |
| 1020M | 69 / 86 / 45 | +42 ± 40 |

- The three do not agree well with one another; 680M and 1020M together give +23 ± 27. The
  larger net is ahead at equal nodes by a few tens of Elo at most, less than the 50 to 60 its
  speed costs at the clock.
- The order of the three follows nothing in the validation figures, where the lead is the same
  at 340M and 680M and gone at 1020M. With 200 games a match the errors are as large as the
  differences.

## Where the data came from, and the cost

The 288 shards (151 GB) were pushed from the home NAS while the box trained, as in the 10x128
run, with three changes:

- **Three streams.** One rsync stream from Sweden to this host in South Korea carried 4 to
  5 MB/s, about what the trainer consumes; three side by side, each taking every third shard,
  carried 13 MB/s (`box/push3.sh`).
- **A cap on the box's buffer** (80 shards, later 140): the push pauses while that many shards
  wait unread, so the box needs 100 GB of disk and not 250.
- **A keeper** on mercury that restarts the push when the NAS answers and is not pushing
  (`box/keeper.sh`), and a standby copy of the unsent shards on a second machine
  (`box/jpull.sh`, `box/jpush.sh`). A planned power cut at home came after the last shard had
  arrived at 13:44, so neither was used. The push ran without one retry.

Box: instance 69122738, $0.400/h, 13.96 h (training 10.75 h, matches 2.8 h). Vast charged
$6.78: $5.58 for the card, $0.91 for 175 GB received at $0.0052 a GB, $0.26 for 100 GB of
disk, $0.03 for traffic out. The 10x128 run's host charged $0.039 a GB and its traffic cost
$6.45.

## Recipe test

The guess above, that the schedule holds the larger net back, was tested the same night. Three
arms continue the 15x192 main line from `resume.pt` (1122M positions at a constant 2e-3, with
its optimiser state) over the same 36 shards it had not seen, 136M positions each
(`recipe/box/`, `recipe/logs/`):

| arm | schedule over the 136M | top-1 | policy loss | value loss |
|---|---|---:|---:|---:|
| `std` | 2e-3 held for 109M, then a copy annealed over 27M | 50.44 % | 2.0100 | 0.6718 |
| `low` | 5e-4 held for 109M, then a copy annealed over 27M | 50.77 % | 2.0013 | 0.6667 |
| `long` | a copy annealed from 2e-3 to 0 over all 136M | 50.77 % | 2.0015 | 0.6671 |
| the 1020M copy above (1122M seen, annealed over 102M) | | 50.58 % | 2.0063 | 0.6672 |
| 10x128 at 1020M (1122M seen, annealed over 102M) | | 50.56 % | 2.0100 | 0.6680 |

Scored with `bench/val_large.py` on the same 307,200 positions (`recipe/logs/val_large.jsonl`).

- **The tail of the schedule matters.** `low` and `long` beat `std` by 0.33 ± 0.05 points of
  top-1 and 0.0085 in policy loss on the same data, and are equal to each other (0.00 ± 0.05).
  What they share is many positions at a low rate: 136M against 27M.
- **A short anneal loses more than 136M positions gain.** `std` saw 12 % more data than the
  1020M copy and is 0.14 ± 0.06 points worse; its anneal was 27M where the copy's was 102M.
  `std` is therefore not the recipe as it was, which would have annealed over about 123M at
  this mark: the arm shows what cutting the anneal costs.
- **It does not open a lead for the larger net.** `low` and `long` are 0.19 ± 0.06 points
  ahead of the 1020M copy with 136M more positions, which is the slope 15x192 already had
  (0.64 points over the 340M before). 10x128 gained 0.98 over that stretch. Nothing here says
  a better tail would have put 15x192 ahead of 10x128 at equal data.
- Dropping the rate does most of the work at once: the `low` main line reads 50.0 to 50.4 %
  at a constant 5e-4 (trainer's small sample), against 49.0 to 49.6 % for `std` at 2e-3.
- Not tested, because it cannot be from a resume file: a lower rate through the bulk of the
  run, the batch size, weight decay, and the net's shape (the two heads hold 9.9M of the
  20.4M parameters).

Box: instance 69251271 (5090 under a 7800X3D, South Korea), 4.36 h, $1.92 as charged. About a
quarter of an hour of that went on fetching two resume files over a slow link after training
had ended.

## What is next

- 10x128 is the net to play and to give more data. Its curve had not flattened at 1020M
  (+0.98 points of top-1 over the last third), and the NAS now holds 424 shards, about 1.7
  billion positions.
- For that run, keep the anneal at a tenth of the mark or longer; the recipe test says a
  shorter one costs a third of a point.
- A larger net needs a different lever than the schedule's tail. Candidates are in the last
  bullet of the recipe test; none has been tried.
