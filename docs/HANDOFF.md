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
  The A100 host was faulty; re-test only if it matters. 2026-12-28
  (`2026-12-28-rental/README.md`): a rented 3090, transformer shapes, self-play on the
  fast path, the play engine's node rate against Lc0's, and Lc0 data download and
  conversion, all measured; rent a 5090 under a desktop CPU.
- 2026-12-28: PUCT (`Search=puct`) closes the search gap to Lc0 at equal nodes, and the
  play engine on CUDA is three to four times faster (+223 ± 67 Elo at 5+0.05 on a
  rented 5090). Against Lc0 on that box we still score 5 %. The plan's "Where we stand"
  has the numbers and the order of work. Open PRs, stacked, to merge in order: #7
  `search-params`, #8 `lc0-net-probe`, #9 `puct-play`, #10 `play-inference`, #11
  `puct-default`. Branches without a PR: `head-bench`, `efficiency-plan`.
- Still running when the session ended: on mercury, PUCT's exploration constant (2.5
  against 1.745) and call widths at small budgets (32 against 8 leaves at 3200 nodes,
  16 against 8 at 800), logged in the session's `curve.log`; their rows belong in
  `bench/results/2026-12-28-gap-to-lc0/README.md` on `puct-play`, which says so. On
  saturn, the sweep of the halving search's constants (defaults best so far).
- Next engine steps, none started: TensorRT as the CUDA default and its wrapper trimmed;
  an Lc0 net through the fast path, so a clock match against Lc0 measures the engine
  alone; the tree kept between moves and an evaluation cache; the tree off one thread.
- Hourly Vast price snapshots run on saturn until 2027-01-04
  (`~/repos/chessbot-tools/vast-prices/`, `bench/vast_prices.py`); plots are owed after.
- Literature numbers are unchecked: verify a figure at its source before relying on it.
- Not started from Phase 0: the larger book and the gauntlet script (M1, M2). The
  240-line book limits a noise-off match to about ±30 Elo.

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
- Two worktrees must not share a cargo target directory: cargo names their crates alike
  and linked one tree's `az-py` against the other's `az-core`.
- `generation_profile.py --stream`: `--concurrency` and `--games` are totals split
  across the pools, and a generation's positions are held in RAM (about 5 GB per 1000
  games). Scale `--concurrency` with the pools and leave `--games` alone.
- Vast: the three cheapest 3090 offers (California) sent nothing back to Sweden; a host's
  storage fee can add a quarter to the listed price; both rented cards were power-capped
  (`nvidia-smi --query-gpu=power.limit,power.default_limit`).
- To keep a box when a rental script must be replaced, `kill -9` the script (its exit
  trap destroys the box) and attach the new one with `ATTACH=<instance>`.
- `pkill -f PATTERN` over ssh kills the remote shell too when its own command line
  contains the pattern; write the pattern with a bracket (`[s]upervised`).
- **A CUDA graph holds addresses, not references.** Capture one from a temporary copy
  of a network and the copy's memory is free for reuse: the graph keeps working until
  something allocates, then returns garbage or dies with an illegal memory access. An
  eager call after the capture is enough, since cuDNN's algorithm timing empties the
  cache. `PlayForward` keeps the folded network on the object for this.
- **Several engines on one card take turns unless MPS is running.** Six games at once
  were no faster than one. `nvidia-cuda-mps-control -d` with `CUDA_MPS_PIPE_DIRECTORY`
  set (and exported to the engines) works inside a Vast container without root tricks
  and tripled the rate of fixed-node matches. Clock matches still run one game at a time.
- To time something on a box that is playing fixed-node matches, stop them with
  `kill -STOP` (engines and fastchess), measure, `kill -CONT`. Never do this to a clock
  match.
- `torch.compile` stops compiling after 8 recompilations of one function and runs the
  rest uncompiled, with only a warning. One batch size is one recompilation: raise
  `torch._dynamo.config.recompile_limit` (older name `cache_size_limit`).
- `ssh host 'nohup job > log 2>&1 &'` followed by more commands keeps the ssh open
  until the job ends if the job is part of a list (`cd x && nohup ... &`): the
  backgrounded list holds the channel. Write `(nohup job > log 2>&1 < /dev/null &)`.
- macOS `tar`: `--exclude` goes before the paths; after them it is read as a path.
- On macOS a plain `cargo build -p az-py` fails at the link (Python's symbols are
  resolved at load). Use maturin, or `RUSTFLAGS="-C link-arg=-undefined -C
  link-arg=dynamic_lookup"` with a target directory of its own, and copy
  `libchessbot_core.dylib` to `python/chessbot_core/_core.cpython-312-darwin.so`.
- `rent_bench.sh`'s `hold` part keeps a box for work by hand until
  `<results>/release` exists; the watchdog still destroys it after `MAXMIN` minutes.
