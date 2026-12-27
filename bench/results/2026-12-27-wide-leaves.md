# Several leaves per root move: +78 ± 41 Elo at 10+0.1 over the exact batched search

2026-12-27, mercury (M1 Pro, 16 GB), MPS, torch 2.16.0. warm-A2 (6x96), `RootNoise`
off, `RootActions` 32, `Leaves` 32. Both sides ran the same code and build; only the UCI
option `LeavesPerMove` differs. Fixed-node matches shared the GPU the whole time, so
absolute speeds are low; both sides saw the same load. Builds on
`2026-12-27-batched-leaves.md`.

## The change

One leaf per root contender fills a network call only while there are many contenders.
With 32 contenders and 2,000 simulations, 300 of the 387 calls carried 4 positions or
fewer.

`LeavesPerMove` lets one root move have several simulations waiting for the network at
once. A simulation that starts while others wait in the same subtree counts the edges
they went through as visited, so the selection rule below the root
(`argmax pi'(a) - N(a)/(1 + sum N)`) sends it somewhere else. Values and the improved
policy use finished results only. If a simulation still arrives at a leaf that is
already waiting, it is handed back and that root move starts nothing more in this call.

At `LeavesPerMove` 1 the search is the exact one, bit for bit (the tests of
`2026-12-27-batched-leaves.md` still hold it there). Above 1 it is a wider search: the
same budget and the same visits per root contender, spread differently inside each
subtree. `wide_batches_keep_the_books` and `wide_batches_still_see_tactics` check the
budget, the root visits, that nothing stays marked as waiting, and that a win in one and
a threat are still seen.

## Speed

`go movetime 2000` on three positions (an opening, a middlegame, a pawn ending),
nodes per second:

| `Leaves` | `LeavesPerMove` | opening | middlegame | ending |
|---:|---:|---:|---:|---:|
| 1 | 1 | 286 | 286 | 294 |
| 32 | 1 | 1,244 | 1,291 | 1,009 |
| 32 | 2 | 2,190 | 2,211 | 1,743 |
| 32 | 4 | 2,737 | 2,957 | 2,585 |
| 32 | 8 | 3,355 | 3,718 | 2,989 |
| 32 | 16 | 3,493 | 4,336 | 3,173 |
| 32 | 32 | 3,400 | 4,553 | 3,411 |
| 64 | 32 | 3,571 | 4,414 | 3,117 |
| 128 | 64 | 3,560 | 4,850 | 3,261 |

Where the time goes, one 4,000-simulation search of the middlegame position:

| `Leaves` / `LeavesPerMove` | total | network calls | per call | tree (Rust and the bridge) |
|---|---:|---:|---:|---:|
| 32 / 1 | 3,025 ms | 776 | 3.81 ms | 60 ms |
| 32 / 4 | 1,221 ms | 260 | 4.52 ms | 45 ms |
| 32 / 16 | 914 ms | 185 | 4.70 ms | 44 ms |
| 128 / 64 | 949 ms | 161 | 5.63 ms | 41 ms |

Two readings:

- The tree is 5 % of the time at most. The limit is the cost of one network call, about
  4 ms on this (shared) GPU however few positions it carries. The next gain on this
  machine is in the call (fp16, a compiled graph, no Python in it), not in the tree.
- Larger calls than 32 do not come. With `Leaves` 128 only 6 of the 161 calls reached
  128 positions: a subtree runs out of distinct leaves and its simulations collide.
  Filling calls of 128 and more, which a large GPU wants, needs a different answer to
  collisions than handing the visit back.

## Match at a clock

`LeavesPerMove` 16 against 1, `tc=10+0.1`, one game at a time, 100 openings from
`bench/openings-4ply.epd` played with both colours:

| games | wins | losses | draws | score | Elo |
|---:|---:|---:|---:|---:|---:|
| 200 | 106 | 62 | 32 | 61.0 % | **+78 ± 41** |

Pairs (0 to 2 points): 6, 11, 41, 17, 25. No game was lost on time by either side.

## Matches at equal nodes

Does the wider search cost strength per node? `LeavesPerMove` 16 and 4 against 1, every
move searched with 800 nodes, 200 games each:

| `LeavesPerMove` | games | wins | losses | draws | score | Elo against the exact search |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 200 | 78 | 85 | 37 | 48.25 % | **-12 ± 43** |
| 4 | 200 | 87 | 77 | 36 | 52.5 % | **+17 ± 41** |

No loss that 200 games can see: at 800 nodes the wide search costs less than about 55
Elo, and the best estimate is nothing.

That fits the clock result. Three times the nodes bought 78 Elo because a doubling is
worth less and less for this net: +197 ± 41 for 128 to 512 nodes (`q512`, two
doublings), and at the clock the two sides searched about 500 and 1,500 nodes a move.
The earlier curve for gen695 read +59 and +42 for the doublings to 512 and 1,024
(`2026-10-07-what-search-is-worth.md`).

`LeavesPerMove` is 16 by default from here on. 4 and 8 were not played at a clock; by
speed alone 8 is within 10 % of 16.

## Known gap

The speed is measured once at `isready`, from a search the size of a 0.3 s move. Wide
batches fill better in larger trees, so the first one or two moves at a slow clock
underestimate the speed and return early (1.3 s of a 2 s `movetime`); the running
estimate has caught up by the third move.
