# Handoff: efficiency work toward beating Stockfish (2026-12-27)

Start here, then read `docs/efficiency-plan.md`, rewritten later the same day: engine
first, and a Phase 0 that checks the goal is reachable (the previous handoff is [`handoff-2026-10-28.md`](handoff-2026-10-28.md)). The goal, the measure and the bets are in `docs/efficiency-plan.md`;
literature in `docs/literature-architectures.md`; README "Next: strength per second"
is the to-do list. Rules that carry over: commit and push finished work on a branch,
not main; the user merges PRs. FEA solves never run on mercury; chessbot matches and
short Metal runs may, at most 6 heavy processes at a time.

## Where things are (all on mercury unless stated)

| worktree | branch | what |
|---|---|---|
| `~/repos/chessbot` | `warm-start` | main venv (`.venv`, no `RootNoise` option); `runs/mA` (matches, checkpoints), `runs/lc0-ladder` |
| `~/repos/chessbot-fixes` | `root-noise` (pushed) | its `.venv/bin/chess-uci` has `RootNoise`; **every queued match uses it, so do not edit `python/` there while matches run** |
| `~/repos/chessbot-headbench` | `head-bench` (pushed) | `bench/head_cost.py`, `bench/rent_bench.sh`, results in `bench/results/2026-12-27-*` |
| `~/repos/chessbot-page` | `efficiency-plan` (pushed) | this file, the plans, README to-do |

- `main` has the live page (warm-A2, root noise off) and the updated README (PRs #1, #2 merged).
- Checkpoints: `runs/mA/A/gen1.pt` (warm-A), `runs/mA/A2/gen1.pt` (warm-A2), averaged nets
  `runs/mA/A2swa14`, `A2swa7`. The step checkpoints they were built from
  (`A2ckpt/step340000..600000.pt`) and `chessbot-fixes/target` were deleted from mercury on
  2026-12-27; the checkpoints are on jupiter.
  Originals and the 48 GB Lc0 game store are on jupiter (`~/repos/chessbot/runs/lc0-data/store`,
  `~/repos/chessbot-warm/runs/warm-A2`). Jupiter is busy with FEA until about 2026-12-29.
- Mercury disk: ~21 GB free. Prune checkpoints you no longer need.

## Running unattended on mercury (in this order)

1. `runs/mA/chain3.sh`: noise-off A2 vs A at 128 nodes (`q128`), at 1 node (`q1`),
   A2@512 vs A2@128 (`q512`), then `runs/lc0-ladder/ladder2.sh` (harder lc0 rungs).
2. `runs/mA/chain4.sh` (waits for chain3): A2swa14 and A2swa7 vs A2 at 1 and 128 nodes,
   then `runs/lc0-ladder/ladder_sf.sh` (Stockfish 19 rungs).

Results: `runs/mA/report.log`, `runs/lc0-ladder/ladder.log`, `runs/lc0-ladder/ladder_sf.log`.
Noise off makes games deterministic: never reuse an opening beyond the colour swap
(the 4-ply book has 240 openings, so at most 480 games per match).

## Open threads

- `q128`/`q1` landed (+150 ± 34, +101 ± 32); the README update is PR #3 to main.
- `q512` no longer decides alone between value-head work and speed work: a flat result can
  also mean the search stops scaling (plan, E5).
- SWA result: if it helps, it is a free improvement for the page net.
- Rental: the 5090 is the training card (`bench/results/2026-12-27-rental/README.md`).
  The A100 host was faulty; re-test only if it matters. Self-play on CUDA was measured
  without CUDA graphs and the packed bridge; re-measure with them before a self-play run.
- Literature numbers are unchecked: verify a figure at its source before relying on it.
- Next: Phase 0 of the plan (ceiling check on a rented 5090, engine gap against Lc0,
  larger book, gauntlet), then the engine items E1-E3. The scaling study comes after.

## Gotchas learned the hard way

- **zsh `$VAR:x` is a modifier**: `root@$HOST:dir/` silently becomes a local path, and
  rsync/scp exit 0. Write `${HOST}:dir/`; `rent_bench.sh` uses tar over ssh.
- `vastai destroy instance` now asks for confirmation: use `-y`, then check
  `vastai show instances`. `rent_bench.sh` does both and has a 90-minute watchdog.
- Vast China hosts gave ~0 Mbps egress and dropped ssh; the script excludes them and
  rejects any box under 5 Mbps.
- In a zsh script that is already running, appended lines never run; chain by PID
  (`while kill -0 PID`), and never `pgrep -f` a pattern that matches your own waiter.
- `maturin build` may pick the wrong Python: pass `-i .venv/bin/python`.
