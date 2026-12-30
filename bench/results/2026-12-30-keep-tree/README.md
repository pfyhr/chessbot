# Keeping the tree between moves, at the clock

2026-12-30, night. A rented RTX 5090 under a Ryzen 7 7800X3D, $0.40/h, 2.8 h, $1.16: the box
class of the gate, not the same box as `2026-12-29-width-at-the-clock`. 5+0.05, one game at a
time, the 8-move book, fastchess 1.8.3, Lc0 0.32.1, TensorRT, Lc0's 96x8 net in every engine,
128 leaves a call, no overlap. Tree: `tree-reuse` at `8273918`.

**Keeping the tree gives 26 % more nodes a move and reads +24 ± 23 Elo against the same engine
without it. Early stop on top of it takes the gain away again: with a kept tree the leader is
settled after half the allowance on four moves in five, and the time manager does not spend
what is saved. The gate reads 29.75 % (-149 ± 27) over 200 games; it needs 33 %.**

## 1. Matches

| match | games | won / drawn / lost | Elo |
|---|---:|---|---:|
| KeepTree against the same engine without | 200 | 33 / 148 / 19 | **+24 ± 23** |
| KeepTree and EarlyStop 133 against the same engine with neither | 200 | 23 / 153 / 24 | **-2 ± 21** |
| gate: KeepTree and EarlyStop 133 against Lc0 at its defaults | 200 | 0 / 119 / 81 | -149 ± 27 (29.75 %) |

For scale, from the earlier box: EarlyStop alone against plain read +21 ± 23, and the gate with
neither read 28.5 % and 25.5 % in two 100-game matches (± 42 each).

## 2. What a move looks like

Twenty logged games against Lc0 for each setting (`diag/*.clock`, one line a move); the plain
row is yesterday's log from the other box.

| | moves | allowed, s | used, s | nodes in the tree | of them kept | moves ended as settled |
|---|---:|---:|---:|---:|---:|---:|
| plain (other box) | 1,358 | 0.103 | 0.099 | 39,300 | 0 | |
| KeepTree | 1,585 | 0.100 | 0.097 | 49,600 | 18,500 (37 %) | |
| KeepTree, EarlyStop 133 | 1,231 | 0.156 | 0.083 | 37,100 | 10,100 (27 %) | 83 % |

- **The kept nodes are extra, not a replacement.** Without KeepTree the new search walks last
  move's subtree again and finds those positions in the evaluation cache, so they cost tree
  time and no card time. With it they cost nothing, and the move ends with 49,600 nodes in the
  tree where it had 39,300: a factor of 1.26, which at about 100 Elo a doubling is +33. The
  match reads +24 ± 23.
- **With early stop the engine uses 53 % of what it is allowed.** The kept visits sit mostly
  under one move, so the leader is ahead from the first batch and "cannot be overtaken" comes
  true halfway. The time saved goes back to the clock, the allowance rises from 0.10 to
  0.156 s, and the move still ends at 0.083 s. The clock is never spent: Lc0's time manager
  divides its allowance by the share of it that early stops have been leaving used, and ours
  does not.
- Lc0 counts kept nodes in its node rate, so like for like our rate in these games is
  514,000 nodes a second of time used (plain: 396,000).

## 3. What follows

1. Spend the time early stop saves: scale the allowance by the measured share used, as Lc0's
   time manager does, then play the two pair matches again.
2. KeepTree on by default: 640 games on TensorRT here without a fault or a loss on time, and
   the box passed the 193 tests of the card, cache, clock and keep-tree files. Its use together
   with overlap has not been run.
3. The second thread walking the tree is still the large step: Lc0's is worth 104 Elo.

## Files

- `matches/`: fastchess output of the three matches and `matches.log`.
- `diag/`: the two logged 20-game matches, one clock line a move.
- `box/`: the scripts the box ran, its set-up log (tests, speed section), the driver's log.
  Times in `matches.log` and `setup.log` are UTC, in `drive.log` CET.
