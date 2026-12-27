# One search per clock move: +392 ± 77 Elo at 10+0.1

2026-12-27, mercury (M1 Pro, 16 GB), MPS, torch 2.16.0. warm-A2 (6x96), `RootNoise`
off, `RootActions` 32. Old and new ran from the same venv and the same build of the
core; only `python/chessbot/uci.py` differs. A fixed-node match shared the GPU the whole
time (two other engines), so absolute speeds are low; both sides saw the same load.

## What was wrong

On a clock the engine deepened in rounds: a fresh search of 24 simulations, then 48, 96,
and so on, stopping when the next round would overrun. Each round threw the previous
tree away, so the move came from the last round alone. The time was also scaled by 0.7
first, and the first moves of a game were sized from a guessed speed of 120 nodes/s.

## The change

- One search per move. Its budget is the measured speed times the time allowed, and the
  clock is checked before every network call, so an optimistic estimate is cut at the
  deadline and a pessimistic one returns early and corrects the estimate.
- The budget asked for is the one whose halving schedule spends the time (see the side
  finding below).
- The speed is measured once at `isready`.
- `movetime` keeps back 20 ms plus room for one slow network call, instead of 30 % of
  the time. A game clock gets an even share of what is left plus the increment, never
  more than half the clock.
- `stop` is read between network calls.
- The first reported line now names the move that is played. It could name another:
  the report ranked every root move, the search plays the best survivor of the halving.
  Both engines did this in about one move per game in the match below.

## Measured

Same commands to both engines, position after 1.e4 e5 2.Nf3:

| command | old: move chosen from | old: returned after | new: move chosen from | new: returned after |
|---|---|---|---|---|
| `go movetime 2000` (three times) | 95, 166, 166 nodes | 0.72, 1.17, 1.20 s | 563, 565, 562 nodes | 1.97, 1.92, 1.93 s |
| first move at 10+0.1 | 25 nodes | 0.14 s | 112 nodes | 0.40 s |

Speed was 287-290 nodes/s for both.

## Match

New against old, `tc=10+0.1`, one game at a time, 100 openings from
`bench/openings-4ply.epd` played with both colours:

| games | wins | losses | draws | score | Elo |
|---:|---:|---:|---:|---:|---:|
| 200 | 174 | 12 | 14 | 90.5 % | **+392 ± 77** |

Pairs (0 to 2 points): 0, 2, 10, 12, 76. No game was lost on time by either side.

The size of the gain belongs to this clock. At 10+0.1 the old engine chose its moves
from searches of 25 to about 100 nodes, where one doubling was worth 100-250 Elo
(`2026-10-07-what-search-is-worth.md`). At longer clocks the same factor of 3-6 in nodes
is worth less. Not measured at a longer clock.

## Side finding: a search does not spend its budget

Sequential halving gives every contender in a phase the same whole number of visits,
`sims // (phases * contenders)`, and the remainder is never used:

| legal moves | budget asked | simulations run |
|---:|---:|---:|
| 20 | 196 | 162 |
| 27 | 130 | 112 |
| 32 or more | 128 | 120 |
| 32 or more | 319 | 258 |
| 32 or more | 320 | 320 |

So "128 nodes" in this repo's matches has meant 120 simulations or fewer, and the loss
is up to a fifth of the budget just below a multiple of 160. The search itself is left
alone here, because changing the schedule changes self-play and the browser parity gate.
The clock path works around it: `budget_for` asks for the budget that runs the
simulations there is time for, and `tests/test_uci_clock.py` holds its arithmetic to the
real search.

## Not done

- The search cannot be extended. If the speed estimate is low the move comes back early;
  if it is high the deadline cuts into the last halving phase.
- The time allocation is still an even share over 30 moves.
- Batch size is still one position per network call (plan, E2).
