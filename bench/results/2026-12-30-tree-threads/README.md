# Tree threads at the clock: the first version lost, and why

2026-12-30. A rented RTX 5090 under a Ryzen 7 7800X3D (the box of `2026-12-30-time-use`, same
session), 5+0.05, TensorRT, Lc0's 96x8 net, one game at a time. Tree: `tree-threads` at
`8c07c67` for sections 1 and 2; the fix of section 3 is `f2d5517`.

**The first level walk was faster and played worse: -16 ± 22 Elo with three threads at 128
leaves, -98 ± 26 with overlap at 256. At equal nodes it moved the root's visits as far from a
narrow search as the old walk does at two to four times the width, because one call could carry
several times the collisions it is allowed. Bounding them restores the old walk's quality, and
taking the collisions back when the gather ends halves the cost of overlap for both walks. The
fixed walk's games are in `fixed/`.**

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

## 4. What changed in the code

`4f5d135`, `f2d5517`: a level-walk call never commits more collisions than allowed (a full pass
is cut at the turn of the first collision too many, which keeps most of the threads' speed);
both walks take collisions back when the gather ends; the allowance is the option `Collisions`
(percent of `Leaves`, default 25). With one thread and no overlap the engine's output is what
it was.

## Files

`matches/`, `box/`: the first version's games and the box's log. `width/`: scripts, each arm's
root visits (`r25600/*.json`) and `width-table.txt`. `fixed/`: the fixed walk on a card.
