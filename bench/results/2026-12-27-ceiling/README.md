# Ceiling check: Lc0's own nets against Stockfish 19 on one rented RTX 5090 box

2026-12-27. Plan item P0a: before anything is trained, see what the existence proof
(Lc0 with its published nets) scores against Stockfish on the hardware the goal names.

**Result: on this box Lc0 is about level with one Stockfish thread and 100-140 Elo
behind Stockfish on all cores, at 10+0.1 and at 60+0.6.**

## Setup

- Box (Vast, $0.446/h, whole host): RTX 5090 32 GB, Ryzen 7 7800X3D (8 cores, 16
  threads), 30 GB RAM. Up 9.5 h, $4.38.
- Lc0 0.32.1 built on the box, `--backend=cuda-auto`, otherwise default settings
  (`MoveOverheadMs` 30). Not tuned for the card.
- Stockfish 19 (`sf_19`, profile build, avx512icl). "All cores" is 14 threads with a
  2 GB hash, leaving two threads for Lc0; "one thread" has a 256 MB hash.
- fastchess 1.8.2, one game at a time, `UHO_Lichess_4852_v1.epd` (unbalanced openings,
  each played with both colours), draws adjudicated after move 40 at 8 moves within
  8 cp, wins at 4 moves beyond 800 cp agreed by both engines.
- Scripts: `bench/ceiling_check.sh` (rent, set up, watch, destroy) and
  `bench/ceiling_remote.sh` (the matches). Games: the `.pgn` files next to this note.

Speeds on the box:

| | nodes/s |
|---|---:|
| Lc0, BT4-1024x15x32h (it332) | 27.6k |
| Lc0, t3-512x15x16h distilled | 94k |
| Lc0, t1-256x10 distilled | 319k |
| Stockfish, 1 thread | 1.38M |
| Stockfish, 14 threads | 13.7M |

## Matches (score and Elo are Lc0's)

| Lc0 net | Stockfish | clock | games | W | L | D | score | Elo |
|---|---|---|---:|---:|---:|---:|---:|---:|
| BT4 (largest) | 14 threads | 10+0.1 | 100 | 8 | 43 | 49 | 32.5 % | -127 ± 32 |
| BT4 (largest) | 1 thread | 10+0.1 | 100 | 20 | 26 | 54 | 47.0 % | -21 ± 34 |
| t3-512x15 | 14 threads | 10+0.1 | 100 | 10 | 39 | 51 | 35.5 % | -104 ± 26 |
| t3-512x15 | 1 thread | 10+0.1 | 100 | 21 | 27 | 52 | 47.0 % | -21 ± 34 |
| t1-256x10 | 14 threads | 10+0.1 | 100 | 2 | 51 | 47 | 25.5 % | -186 ± 20 |
| t1-256x10 | 1 thread | 10+0.1 | 100 | 9 | 40 | 51 | 34.5 % | -111 ± 34 |
| t3-512x15 | 14 threads | 60+0.6 | 60 | 4 | 27 | 29 | 30.8 % | -140 ± 31 |

No game was lost on time.

## Reading

- **All cores is out of reach for Lc0 here.** Its two large nets score 32-36 % at
  10+0.1, and six times the clock did not help (30.8 % at 60+0.6).
- **One thread is about parity** for the two large nets (47 %, -21 ± 34).
- **The small fast net is worse**, at 12 times the nodes per second of the largest. Net
  quality per node matters more than speed in this range.
- The two large nets are indistinguishable at 100 games each.

## What this does not show

- Lc0 ran with default settings. Threads, batch size and cache tuned for a 5090 would
  help it; how much was not measured. A gap of 100-140 Elo is more than tuning usually
  finds.
- One box, one CPU. A box with fewer or slower cores next to the same card moves the
  all-cores result toward Lc0.
- UHO openings are chosen to be unbalanced, which lowers the draw rate and spreads the
  scores; from balanced openings both results would sit nearer 50 %.
- 60 to 100 games a pairing: ±20 to ±34 Elo.
