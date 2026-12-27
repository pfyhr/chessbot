# One leaf per root contender in each network call: +308 ± 62 Elo at 10+0.1

2026-12-27, mercury (M1 Pro, 16 GB), MPS, torch 2.16.0. warm-A2 (6x96), `RootNoise`
off, `RootActions` 32. Both sides ran the same code and the same build of the core; only
the UCI option `Leaves` differs (32 against 1). Fixed-node matches shared the GPU the
whole time, so absolute speeds are low; both sides saw the same load. Builds on the
clock search (`2026-12-27-clock-search.md`).

## The change

The UCI search sent one position to the network per call. A call costs nearly the same
for 1 position as for 16 on this GPU:

| positions per call | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ms per call | 3.40 | 3.93 | 3.95 | 4.26 | 3.76 | 6.16 | 8.97 | 12.08 |
| positions/s | 295 | 509 | 1,013 | 1,878 | 4,257 | 5,193 | 7,135 | 10,596 |

Inside one halving phase every root contender gets the same number of visits and owns
its subtree, so a simulation under one contender cannot change what a simulation under
another one selects. The search now keeps one simulation in flight per contender and
sends their leaves in one call (`Search::prepare_batch` / `apply_batch` in
`crates/az-core/src/mcts.rs`, `leaves=` on `ChessSearch`, UCI option `Leaves`, default
32).

This is the same search, not an approximation of it. With a deterministic evaluation
the batched search gives the same visits and values on every root move, the same chosen
move and the same training target as the one-leaf search, to the last bit. The tests
check this for at most 1, 2, 3, 5 and 64 leaves per call, with and without root noise,
over 1 to 1,000 simulations, on Connect4 and chess positions
(`batched_search_is_the_same_search`, `batched_chess_search_is_the_same_search`).

Two things were needed on the Python side:

- Batches are padded to a fixed set of sizes (1, 2, 4, 8, 12, 16, 24, 32, ...). MPS
  builds a graph the first time it sees an input shape, about 0.1 s each, and a search
  produces many shapes. Without padding the first moves of a game paid for this on the
  clock (158 simulations in 0.4 s, one call of 148 ms).
- Every size is run once at `isready`, which now takes 0.91 s instead of 0.69 s.

## Measured

Position after 1.e4 e5 2.Nf3, same engine, `Leaves` 1 against 32:

| command | Leaves 1 | Leaves 32 |
|---|---|---|
| `go nodes 512` | 1,628 ms | 392 ms, same move |
| `go movetime 2000` (three times) | 555-568 nodes | 2,082-2,408 nodes |
| first moves at 10+0.1 | 109-112 nodes | 491-521 nodes |
| nodes/s reported | about 290 | 1,200-1,300 |

Network calls for a 320-simulation search from the start position: 308 with one leaf,
75 with 32.

## Match

`Leaves` 32 against `Leaves` 1, `tc=10+0.1`, one game at a time, 100 openings from
`bench/openings-4ply.epd` played with both colours:

| games | wins | losses | draws | score | Elo |
|---:|---:|---:|---:|---:|---:|
| 200 | 158 | 16 | 26 | 85.5 % | **+308 ± 62** |

Pairs (0 to 2 points): 1, 2, 14, 20, 63. No game was lost on time by either side.

As with the clock search, the size belongs to this clock and this net: about four times
the nodes, at node counts (100 against 500 on the first moves) where a doubling is worth
100-250 Elo.

## What is left

A batch is as wide as the number of contenders, which halves each phase. With 32
contenders and 2,000 simulations the five phases send 12, 25, 50, 100 and 200 calls of
32, 16, 8, 4 and 2 positions: 300 of the 387 calls carry 4 positions or fewer. Filling
those needs several leaves from the same subtree (virtual visits). That is no longer
the same search, so it has to be judged by Elo at equal nodes as well as by nodes/s.
If every call carried 32 positions the same search would take 63 calls.
