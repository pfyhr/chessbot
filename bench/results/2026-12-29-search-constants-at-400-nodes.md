# The search's constants at 400 nodes: the defaults hold, and 16 root moves beat 32

2026-12-28 to 29, saturn (4 cores, CPU only, lowest priority). `bench/sweep_constants.sh`,
log in `data/2026-12-29-search-constants.log`.

warm-A2 against itself under the sequential-halving search, 400 nodes a move, root
noise off, 200 games a variant from the 4-ply book. One side has the defaults (CVisit
50, CScale 0.1, 32 root moves), the other differs in one setting.

| variant | Elo against the defaults | wins / draws / losses |
|---|---:|---:|
| CScale 0.03 | -230 ± 51 | 22 / 40 / 138 |
| CScale 0.3 | -37 ± 45 | 80 / 19 / 101 |
| CScale 1.0 | -129 ± 46 | 56 / 17 / 127 |
| CVisit 10 | -80 ± 42 | 59 / 37 / 104 |
| CVisit 200 | -72 ± 45 | 67 / 25 / 108 |
| 16 root moves | **+89 ± 41** | 105 / 40 / 55 |
| 64 root moves | +9 ± 39 | 84 / 37 / 79 |

- **CVisit 50 and CScale 0.1 stay.** They were chosen for tens of simulations a move,
  and at 400 every step away from them loses. CScale 0.3 is the only one inside its
  interval.
- **16 root moves are better than 32 at this budget with this net.** 64 is the same
  as 32, which already covers nearly every legal move.

The width result agrees with `2026-10-10-width-budget-sweep.md`, where the best width
grew with the budget: 8 at 128 nodes, 16 to 32 at 512, 32 from 1,024 up. That was the
old self-play net. warm-A2's policy is far better, so trusting it over more of the
budget pays for longer. The note in `uci.py` that 16 is worth 160 Elo less than 32
comes from the old net at a large budget and does not hold here.

## What it is for

This search is the one self-play uses, at a few hundred nodes a move. For self-play
from warm-A2 at about 400 nodes, 16 root moves is the setting to start from. Play at a
clock uses PUCT, which has no root width.

## Not measured

8 root moves at 400 nodes, any width at another budget with this net, and whether
games from a 16-wide search train a better net than games from a 32-wide one. The last
is what matters for self-play, and strength in a match is only a stand-in for it.
