# Tree threads at the clock: the first version lost, and why

2026-12-30. A rented RTX 5090 under a Ryzen 7 7800X3D (the box of `2026-12-30-time-use`, same
session), 5+0.05, TensorRT, Lc0's 96x8 net, one game at a time. Tree: `tree-threads` at
`8c07c67` for sections 1 and 2; the fix of section 3 is `f2d5517`.

**The first level walk was faster and played worse: -16 ± 22 Elo with three threads at 128
leaves, -98 ± 26 with overlap at 256. At equal nodes it moved the root's visits as far from a
narrow search as the old walk does at two to four times the width, because one call could carry
several times the collisions it is allowed. Bounding them restores the old walk's quality, and
taking the collisions back when the gather ends halves the cost of overlap for both walks.**

**The fixed walk still lost at the clock (section 5): -26 ± 20 with three threads and overlap at
128 leaves, -31 ± 23 at 256 leaves, with 34 % and 64 % more nodes a second. One thread, 128
leaves and no overlap stays the setting to play. The profile of a call says where its time goes:
58 % in the network call, which costs about 0.3 ms before the first position, and almost none
in Python between the calls.**

## 1. Matches (first version)

Against the same engine with one thread, 128 leaves, KeepTree and EarlyStop 133; 200 games each.

| setting | won / drawn / lost | Elo |
|---|---|---:|
| TreeThreads 3 | 18 / 155 / 27 | -16 ± 22 |
| TreeThreads 3, Overlap, 256 leaves | 10 / 125 / 65 | **-98 ± 26** |

## 2. Speeds (first version)

One move of 1 s, first search, thousand nodes a second: start, middlegame, rook ending
(`box/threads.log`).

| leaves | overlap | 1 thread | 2 | 3 | 4 |
|---:|---|---|---|---|---|
| 128 | no | 252 / 191 / 504 | 270 / 214 / 507 | 285 / 221 / 556 | 293 / 226 / 578 |
| 128 | yes | 313 / 259 / 555 | 345 / 300 / 592 | 371 / 312 / 648 | 379 / 323 / 674 |
| 256 | no | 317 / 230 / 540 | 327 / 277 / 608 | 350 / 293 / 669 | 377 / 314 / 706 |
| 256 | yes | 351 / 304 / 607 | 395 / 367 / 669 | 445 / 417 / 751 | 470 / 437 / 831 |

Lc0 at its defaults on the same box: 799 / 546 / 1213.

- At 128 leaves without overlap the network call is the limit: four threads add 16 %.
- With overlap at 256 leaves the tree is the limit and four threads add 34 to 44 %.

## 3. Why it played worse: distance from a narrow search at equal nodes

`width/`: 48 openings, warm-A2 on an M1 Pro, 25,600 nodes a search. Each setting's root visit
shares are compared with those of the old walk at 8 leaves a call (total variation, mean over
the positions). Two searches that differ in nothing that matters read about 0.02 apart.

| setting | old walk | level walk, first version | level walk, collisions bounded |
|---|---:|---:|---:|
| 128 leaves | 0.019 | 0.069 | 0.044 |
| 256 leaves | 0.063 | 0.180 | 0.068 |
| 512 leaves | 0.143 | 0.270 | 0.131 |
| overlap, 128 | 0.052 | | |
| overlap, 256 | 0.138 | | 0.111 |
| overlap, 128, collisions taken back when the gather ends | 0.042 | | 0.042 |
| overlap, 256, collisions taken back when the gather ends | 0.078 | | 0.084 |

- **The distance tracks the games.** Old walk at 256 against 128: 0.063 against 0.019, and
  -33 ± 20 at the clock with 4 % more nodes (`2026-12-29-width-at-the-clock`). First level walk at
  128: 0.069, and -16 with 13 % more nodes. With overlap at 256 it is off the table, and -98.
  Roughly 700 Elo for a unit of distance; a guide for choosing what to play on a card, not a
  measurement of strength.
- **Collisions are what a wide call costs.** A simulation that runs into a leaf already waiting
  is counted as a visit until it is taken back, and sends the next ones elsewhere. The old walk
  sends a call out after a quarter of its width in collisions. The first level walk looked only
  after a whole pass, which hands out up to the full width at once.
- **A lower allowance buys distance for fill.** Old walk, 512 leaves, a sixteenth instead of a
  quarter: 0.044 with 161 leaves a call, where 256 leaves at a quarter give 0.063 with 157.
- **Under overlap the collisions of a call that is out were still counted while the next call was
  gathered.** They carry no value back. Taking them back when the gather ends changes nothing
  without overlap and nearly halves the distance with it.

- **Narrower calls do not buy overlap's distance back** (`runs4.sh`, the fixed build at its
  defaults): overlap at 48, 64, 96 and 128 leaves reads 0.032, 0.048, 0.042 and 0.042; without
  overlap 64, 96 and 128 read 0.028, 0.035 and 0.019. Differences of this size are inside what
  the measure resolves.

## 4. What changed in the code

`4f5d135`, `f2d5517`: a level-walk call never commits more collisions than allowed (a full pass
is cut at the turn of the first collision too many, which keeps most of the threads' speed);
both walks take collisions back when the gather ends; the allowance is the option `Collisions`
(percent of `Leaves`, default 25). With one thread and no overlap the engine's output is what
it was.

## 5. The fixed walk on a card

A second box of the same kind (RTX 5090, Ryzen 7 7800X3D, $0.40 an hour), tree `tree-threads`
at `acb14e4` built from scratch, profile script from `call-profile` at `a38720e`. `fixed/`.

**Matches.** Against one thread, 128 leaves, no overlap; all arms KeepTree, EarlyStop 133,
TensorRT; 5+0.05, 200 games each, no game lost on time.

| setting | won / drawn / lost | Elo | nodes a second, start position |
|---|---|---:|---:|
| 128 leaves, Overlap, TreeThreads 3 | 10 / 165 / 25 | **-26 ± 20** | 352k against 263k |
| 256 leaves, Overlap, TreeThreads 3, Collisions 12 | 22 / 138 / 40 | **-31 ± 23** | 432k against 263k |

Neither won, so the gate match against Lc0 was not played. Overlap and threads were not
separated in these two matches.

**Speeds.** One move of 1 s, first search, thousand nodes a second: start, middlegame, rook
ending (`fixed/box/setup.log`).

| setting | speed |
|---|---|
| 128 leaves | 263 / 196 / 510 |
| 128, 3 threads | 277 / 216 / 520 |
| 128, overlap | 319 / 260 / 563 |
| 128, overlap, 3 threads | 352 / 299 / 594 |
| 256, overlap | 388 / 304 / 606 |
| 256, overlap, 3 threads | 429 / 400 / 708 |
| 256, overlap, 4 threads | 456 / 413 / 798 |
| 256, overlap, 3 threads, Collisions 12 | 432 / 388 / 709 |
| 256, overlap, 4 threads, Collisions 12 | 454 / 411 / 771 |
| Lc0 at its defaults | 792 / 577 / 1198 |

**Where a call's time goes.** `bench/search_profile.py --phases`, 51,200 nodes on six positions,
cache of a million, microseconds a node (`fixed/box/profile.log`). Gather is the tree walk with
move generation, the cache and the encoding; apply is the backup; other is Python between them.

| setting | nodes/s | network | gather | apply | other |
|---|---:|---:|---:|---:|---:|
| 128 leaves | 262k | 2.22 | 1.31 | 0.27 | 0.02 |
| 256 leaves | 334k | 1.46 | 1.24 | 0.28 | 0.01 |
| 128, 3 threads | 272k | 2.23 | 1.22 | 0.21 | 0.02 |
| 256, 3 threads | 370k | 1.49 | 1.02 | 0.19 | 0.01 |
| 128, overlap | 371k | 1.06 | 1.33 | 0.28 | 0.02 |
| 256, overlap | 466k | 0.63 | 1.23 | 0.28 | 0.01 |
| 128, overlap, 3 threads | 389k | 1.11 | 1.23 | 0.21 | 0.02 |
| 256, overlap, 3 threads | 534k | 0.65 | 1.03 | 0.18 | 0.01 |
| 256, overlap, 3 threads, Collisions 12 | 494k | 0.68 | 1.13 | 0.21 | 0.01 |
| 256, overlap, 4 threads, Collisions 12 | 515k | 0.69 | 1.06 | 0.18 | 0.01 |

The network by itself (same call, no search), milliseconds a call: 0.277 for 1 position, 0.351
for 8, 0.355 for 32, 0.470 for 128, 0.605 for 256.

- **Python between the calls is 1 % or less.** Moving the loop into Rust would not show.
- **The network call is 58 % at the setting we play, and most of it does not depend on the
  batch.** A call in the search takes 0.483 ms for 125 positions, the same as the network by
  itself. About 0.3 ms of it is there for a single position; each further position between 128
  and 256 costs about 1 µs. The profile does not say how those 0.3 ms split between the card,
  the copies and the Python call into TensorRT.
- **Three threads take 7 to 17 % off the gather**, not the factor the thread count suggests.
- **With overlap the search waits on the network, not on the tree**: gather and apply of a call
  at 256 leaves take 0.35 ms, the network call for its positions about 0.5 ms.
- **The table of section 3 does not explain the two losses.** At 700 Elo for a unit it gives
  -16 for overlap at 128 and -45 at 256 before any gain from speed; the games gave -26 and -31
  after it.
- 257 tests passed on the box, the card tests among them. The first try at this section, on
  the box of the first version, never played: the sources were unpacked with dates older than
  the first build, so the build step kept the old library (`fixed/box/setup.sh` now checks the
  import).

## Files

`matches/`, `box/`: the first version's games and the box's log. `width/`: scripts, each arm's
root visits (`r25600/*.json`) and `width-table.txt`. `fixed/`: the fixed walk on a card
(section 5): games, the box's scripts and logs, the profile.
