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
  `~/repos/chessbot-warm/runs/warm-A2`). Jupiter (M2 Max, 12 cores, 96 GB) is free for
  chessbot since 2026-12-29 and is used like mercury: training arms, labelling, matches,
  value references. My folders there: `~/repos/chessbot-n1` (a copy of the tree with the
  extension built, nets under `runs/n0/`, log `runs/j.log`, scripts `j1.sh`, `j3.sh`,
  `jmatch.sh`, `jchain.sh`), `~/repos/chessbot-gauntlet` (the match engine),
  `~/repos/chessbot-engines`. Its venv is `~/repos/chessbot/.venv` (Python 3.14,
  python-chess 2.1.0 as on mercury since that day).
- **Reference engines** are two files of our own in `~/repos/chessbot-engines/bin` on
  mercury and jupiter (identical; `README.md` and `SHA256` beside them): Stockfish 19
  and Lc0 v0.32.1 built from source. `bench/gauntlet.sh` and `bench/engines.py` take
  them before PATH (branch `pinned-engines`, PR #18). Homebrew's copies are still
  installed on both and no longer the ones to rate with; jupiter's Stockfish was
  upgraded 18 to 19 the same day. Ratings started before PR #18 used Homebrew's Lc0,
  which is the same commit.
- Mercury disk: ~21 GB free. Prune checkpoints you no longer need.

## State on 2026-12-30 (evening)

Read this section first; the afternoon section below it is older where the two differ.

**Engine line**: PR #22 (`call-profile`, worktree `chessbot-threads`) holds the whole stack:
EarlyStop, KeepTree, time use, TreeThreads/Collisions with the fixed level walk, the
phase profile and the one-graph TensorRT call. Write-ups: `bench/results/2026-12-30-tree-threads`
(section 5) and `bench/results/2026-12-30-call-split`.

- **The fixed walk did not win either**: three threads with overlap at 128 leaves
  -26 ± 20, at 256 leaves with Collisions 12 -31 ± 23, each over 200 games at 5+0.05
  against one thread, 128 leaves, no overlap. The played setting stays one thread, 128
  leaves, KeepTree, EarlyStop 133.
- **Where a node's time goes** at the played setting (7800X3D, 5090, 262k nodes/s):
  network call 2.22 µs of 3.8, choosing leaves 1.31, applying results 0.27, Python between
  calls under 1 %. A call of 128 positions is 0.82 ms, of which the TensorRT engine is 0.46
  and three copies to the card plus two small graphs the rest; about 0.3 ms does not depend
  on the width.
- **Lc0's network path is not faster than ours** (`backendbench`, same card: 0.83 ms at
  128). Its lead in nodes a second is wide batches with an overlapped tree walk that keeps
  its strength, which ours does not yet.
- **Yardstick**: 40 % more time (7+0.07 against 5+0.05) is worth +44 ± 20, about 90 Elo a
  doubling. Lc0's three times our nodes a second is about 1.6 doublings, which accounts for
  the whole 100 Elo of the gate.
- **One-graph call** (unpack, engine and gather captured as one CUDA graph; default,
  `AZ_TRT_ONE_GRAPH=0` for the old path): 3 to 8 % more nodes a second. The 43 card tests
  passed with the variable set by hand; the default itself has not run on a card.
- Recommendation given to the user, not yet answered: take the cheap gains left (one copy
  to the card instead of three; a leaner walk), about a quarter more speed or 30 Elo, then
  stop speed work and put the effort in the net.

**Data store: diskdatorn** (the user's home NAS, `ssh pontus@diskdatorn` over Tailscale;
4 cores, 7.8 GB RAM, Wi-Fi). This paragraph is from 2026-12-30: the store has since moved to
`/mnt/scratch1/chessbot` (see "diskdatorn storage" above); touch only that there. It holds 288
converted Lc0 shards (about 1168M positions, 151 GB) in `lc0-store/`, the validation shard
in `lc0-val/`, and a download of 136 more (`fetch2.sh`, four connections; Lc0's storage
answers most requests with HTTP 525, so it trickles). Disk: 120 MB/s write, 130 to 200
read, 1.4 TB free. Uplink from there: 33 to 35 MB/s measured; `push.sh` sends shards to a
rented box at 25 MB/s at most, which is about what a 5090 consumes at 10x128
(100k positions/s, 13 MB/s averaged with the push's pauses).

**Net line: the long run** (`bench/results/2026-12-30-long-run` on branch `long-run`, worktree
`chessbot-lc0fast`, on top of `size-study`). 10x128, one pass over 1122M positions, copies
annealed at 340M, 680M and 1020M: top-1 47.9, 49.3, 50.5 %.

- At 5+0.05 (200 games each, our engine with TensorRT, 128 leaves, KeepTree, EarlyStop 133):
  680M beats 340M by 96 ± 29, 1020M beats 340M by 104 ± 29, and **1020M is level with Lc0's
  96x8 net in our engine (-5 ± 28)**, the net the gate uses.
- At 800 nodes on jupiter (200 games each): the 340M copy against the size study's 10x128,
  +21 ± 35 (a repeat of one recipe); 680M against 340M +76 ± 35; 1020M against 340M
  +151 ± 39; 1020M against 680M +38 ± 36. The chain ended 07:04 on 2026-12-31 and its
  booking row is marked done.
- Checkpoints: `~/repos/chessbot/runs/n2/res-10x128/branch_{340,680,1020}M.pt` on mercury,
  `~/repos/chessbot-n1/runs/n0/n2-{340,680,1020}/gen1.pt` on jupiter. The main line's
  `resume.pt` was not fetched before the box was destroyed.
- The one-graph call as the default passed the 43 card tests and is 4 to 11 % faster with our
  own net (same write-up, `clock/setup.log`).
- diskdatorn's store is complete since 04:57 on 2026-12-31: 424 shards, 221 GB, about 1.7
  billion positions.

**The 15x192 run (2026-12-31, done)** (`bench/results/2026-12-31-15x192-long-run` on branch
`long-run-15x192`, PR #24, stacked on #23). Same 288 shards, order, recipe and marks as the
10x128 long run; box 69122738 (5090 under a 7800X3D, South Korea), destroyed 20:59.

- **15x192 does not pay for its speed.** At 5+0.05, 200 games each: against 10x128 at equal
  data -60 ± 28 at 680M and -69 ± 26 at 1020M (size study at 340M: -69 ± 34); against Lc0's
  96x8 net in our engine -30 ± 32, where 10x128 was level. It searches at 62 to 69 % of
  10x128's speed.
- **Its validation lead shrinks with data**: on 307,000 positions (`bench/val_large.py`, same
  positions for every net) top-1 is ahead of 10x128 by 0.39 ± 0.07 at 340M, 0.37 at 680M and
  0.02 at 1020M. Cause unknown; the recipe (2e-3 constant, anneal over a tenth of the mark)
  is the first suspect and is untested at this size.
- The trainer's own validation reads 8 batches of 1024 positions: about half a point of
  top-1 is noise there. Use `bench/val_large.py` to compare nets.
- Files on mercury: `~/repos/chessbot/runs/n3/res-15x192/branch_{340,680,1020}M.pt` and
  **`resume.pt`** (main line at 1122M, constant rate); the validation shard is in
  `~/repos/chessbot/runs/lc0-val/`; the run's scripts are in `runs/n3/` and in the write-up's
  `box/`.
- The push ran as three streams (one stream to Korea carries only 4 to 5 MB/s) with a cap on
  the box's buffer, without a retry. A keeper on mercury and a standby push on jupiter were
  prepared for a power cut at home and not needed; `~/repos/chessbot-n1/runs/n3-backup/` on
  jupiter holds only the scripts now.
- **At 800 nodes on jupiter** (200 games each, done 05:28 on 2027-01-01, booking row marked
  done): 15x192 against 10x128 at equal data, +3 ± 35 at 680M (61 / 80 / 59) and +42 ± 40
  at 1020M (69 / 86 / 45); the size study had +76 ± 40 at 340M. Ahead at equal nodes by a
  few tens of Elo at most, less than the 50 to 60 its speed costs at the clock.
- Next, not yet agreed with the user: more data for 10x128 (the store holds 424 shards, about
  1.7 billion positions), with the anneal kept at a tenth or longer.

**Lc0's training code, read on 2027-01-01** (`github.com/LeelaChessZero/lczero-training`,
`tf/tfprocess.py`, `tf/chunkparser.py`, `docs/example.textproto`, `docs/heads.md`; a copy is
in the scratchpad `lc0src/`, read only, never run). Our residual net is Lc0's old one
(SE blocks, WDL value head 32 channels to 128 to 3) except for what follows. None of these is
tested on our side yet.

- **Policy head.** Ours (`fc`): 1x1 conv to 32 channels, then one dense layer 2048 to 4672.
  The 2048 features are the same whatever the trunk's width, so a wider trunk feeds the same
  bottleneck. Lc0's default for residual nets is a 3x3 conv at the trunk's width then a conv
  to the move planes; our `--policy-head conv` is that head and has not been used in the
  size study or the long runs. Lc0's newer nets use an attention policy head.
- **Policy loss.** Lc0 masks illegal moves before the softmax (`illegal_moves: MASK`); ours
  takes the softmax over all 4672 outputs.
- **Value target.** Ours is the game result (`--value-mix 0`). Lc0 mixes in the search value
  (`q_ratio`), repairs results after blunders (`deblunder_threshold`) and rescores with
  tablebases. Our shards store the search value, so `--value-mix` is free to try.
- **Sampling.** Lc0 takes about 3 % of a game's positions at each visit
  (`position_sampling_rate: 0.03`); we take every position once, so 1.1 billion positions
  are about 8 million games.
- **Optimiser.** Lc0's residual nets: SGD with Nesterov momentum, rate in steps, weight
  averaging (SWA), batch renorm. Its current trainer: NadamW with beta2 0.98, weight decay on
  the heads only, gradient clipping at 10, rate 1e-3 after a warm-up. Ours: AdamW with
  default betas, decay 1e-4 on everything, no clipping, no averaging.
- **Also**: a moves-left head as an extra task; mish instead of relu; and for the nets that
  carry Lc0 today a transformer body with smolgen (our `attn` trunk has none of that).

**The policy-head screening (2027-01-01, done)**: `bench/results/2027-01-01-policy-head-screen`
on branch `policy-screen` (worktree `chessbot-lc0fast`, PR #25, stacked on #24). Size study's recipe and data, 374M positions, scored on 307,200 validation
positions with the policy loss over legal moves (`bench/val_large.py`, `policy_legal`):

| net | top-1 | policy loss | value loss |
|---|---:|---:|---:|
| 10x128, dense head (long run's 340M copy) | 47.99 % | 2.0660 | 0.6790 |
| 15x192, dense head | 48.39 % | 2.0579 | 0.6802 |
| 10x128, conv head | 48.50 % | 2.0521 | 0.6793 |
| 15x192, conv head | 48.93 % | 2.0402 | 0.6803 |
| 10x128, conv head, `--mask-illegal` | 47.87 % | 2.0663 | 0.6816 |
| 10x128, conv head, `--mask-illegal`, `--value-mix 0.3` | 49.82 % | 2.0208 | 0.6738 |

- **Conv head +0.5 points at both sizes; masking -0.63; value mix +1.95 on the masked net.**
  The last net at 374M positions sits between the old recipe's 748M (49.58 %) and 1122M
  (50.56 %). The size step stays +0.4 points with the conv head.
- `bench/value_offline.py` agrees: against Stockfish the mixed net's value error is lower on
  the game line (0.067 against 0.072) and after a random move (0.267 against 0.318; Lc0's
  96x8 reads 0.174). The earlier finding that the search value hurts was for it as the whole
  target.
- Not separated: the mix without masking, and other ratios than 0.3. Conv head + mix without
  masking is the likely best and is untested. Then the same at 15x192.
- Nets on mercury: `~/repos/chessbot/runs/n5/*/branch_340M.pt`; on jupiter as
  `runs/n0/{r10-conv,r15-conv,r10-conv-mask,r10-conv-mask-mix}/gen1.pt`. The size study's
  four nets are copied to `~/repos/chessbot/runs/n1-nets/` on mercury.
- **At 800 nodes on jupiter** (200 games each, done 07:54 on 2027-01-02, booking marked done):
  the net with all three changes against the old recipe on the same data **+135 ± 40**
  (104 / 66 / 30), against the old recipe's 680M copy +23 ± 32; conv head alone against the
  old 340M copy +23 ± 36; **15x192 conv against 10x128 conv -7 ± 37**. Play confirms the
  value mix; the larger net still shows no lead.
- PR #25 (`policy-screen`, stacked on #24).
- Box 69338214, 6.79 h, $3.13 as charged.

**diskdatorn storage (2027-01-01).** The store is on **`/mnt/scratch1/chessbot`** since 20:26:
moved from `/mnt/st3raid/chessbot` with the user's OK (sha256 of all 3,456 files identical,
then deleted on st3raid; nothing of ours is left there). `/mnt/scratch1` is an old single 3 TB
disk without RAID or backup, for replaceable data only; check `mountpoint -q /mnt/scratch1`
before writing. The user gave it to this session and said to fetch and store more data there
as we see fit.

- **Running since 20:28 on 2027-01-01** (212 of 320 converted at 07:58 on 2027-01-02): `fetch3.sh` there (`fetch3.log`, 3 connections) downloads and
  converts the 320 files of `want3.txt`, to bring the store from 424 shards (1.7 billion
  positions) to about 744 (3 billion). The 136 files before took 10 hours.
- The older scripts on mercury and in the write-ups (`push*.sh`, `start*.sh`, `fetch2.sh`)
  have `/mnt/st3raid/chessbot` in them: change `D=` to `/mnt/scratch1/chessbot` before
  reusing one. `all.txt` there lists the 3,098 files Lc0's storage had for test80 in 2025.

**Rented boxes** are in `docs/progress-page/rentals.csv`, as Vast charged them: $43.36 for
chessbot up to 2027-01-01 (10x128 long run $9.49, of which $6.45 traffic; 15x192 run $6.78;
recipe test $1.92; screening $3.13). **Vast credit: $2.07 at 15:00 on 2027-01-01**, which
does not cover another run of more than four hours. When a driver fetches large files from
a Korean box to mercury it gets about 0.5 MB/s: fetch only what is needed before the
release, or the box idles meanwhile.

## State on 2026-12-30 (afternoon)

Older than the evening section above; the ones below it are older still.

**Engine line** (worktrees under `~/repos/`, all pushed, no PR yet; each branch sits on the
one before it):

| worktree | branch | what | result |
|---|---|---|---|
| `chessbot-gate` | `early-stop` | `EarlyStop` option (133 is Lc0's factor) | |
| `chessbot-reuse` | `tree-reuse`, then `time-use` | `KeepTree`; the allowance divided by the share of it moves use | KeepTree +24 ± 23; EarlyStop with its time spent +56 ± 22 on top |
| `chessbot-threads` | `tree-threads`, then `call-profile` | `TreeThreads`, `Collisions`, the level walk; `search_profile.py --phases` | first walk lost (-16 ± 22, -98 ± 26 with overlap at 256); the fixed walk is being measured |

- **Gate: 36.0 % (-100 ± 24) over 200 games** with KeepTree and EarlyStop 133, the first
  reading above the gate's 33 % (`bench/results/2026-12-30-time-use`). One box, one
  session: repeat it on a second box before making the two options defaults.
- Speed against Lc0, same net and card: 32 to 42 % of its nodes a second at 128 leaves
  and one thread; 59 to 80 % with three or four tree threads, overlap and 256 leaves, which
  lost Elo with the first walk because the search got too wide.
- **Width distance** (`bench/results/2026-12-30-tree-threads/width/`) finds such a loss on
  mercury without a card: total-variation distance of root visit shares at 25,600 nodes
  from the old walk at 8 leaves, noise about 0.02.
- Agreed next (2026-12-30): (1) the fixed walk at the clock, (2) a per-phase profile of a
  call on the card, (3) the search loop and the TensorRT call in Rust, no Python between
  batches, (4) the node layout only if the profile still points at the tree. Develop on
  mercury, rent for the profile and for Elo. If Rust is still slow after that: AVX-512
  intrinsics in the hot spots before another language.
- A build on a rented box that is laid over an older one must not keep the files' times:
  `tar` restores them, cargo then sees nothing newer than its last build and keeps the old
  binary. Build from scratch (`ENGINE=<worktree>` in `rent_bench.sh`) or extract with
  `tar xzmf`. This cost one box phase on 2026-12-30.

**Net line**: `bench/results/2026-12-30-net-size-study` on branch `size-study`
(`chessbot-lc0fast`, on top of `off-line-controls`). One pass over 374M positions each:
at 800 nodes 10x128 beats 6x96 by 63 ± 44 and 15x192 beats 10x128 by 76 ± 40; at 5+0.05
10x128 beats 6x96 by 16 ± 33 and 15x192 loses to 10x128 by 69 ± 34. The attention net
(10x256) loses to 10x128 by 49 ± 41 at 800 nodes. **10x128 is the size to train further.**
Checkpoints: `~/repos/chessbot/runs/n1/<net>/branch_340M.pt` on mercury,
`~/repos/chessbot-n1/runs/n0/n1-{r6,r10,r15,attn}/gen1.pt` on jupiter.

**Progress page**: a private Claude artifact (dashboard); its data files and page source
are in `docs/progress-page/` on this branch. Update a file there and upload it to the
artifact when a result lands.

**Rules added today**
- Jupiter is shared with another project. Before anything big there (4 or more cores, or
  16 GB or more, for over 10 minutes) book it in `/Users/pontus/repos/JUPITER-BOOKINGS.md`
  on jupiter (`ssh pontus@jupiter`), as `chess`, and mark the row done afterwards.
- Vast rentals for chessbot need no asking, inside the existing credit; destroy the box
  when done. The account's total spend is mostly another project's: count chessbot's
  boxes from `bench/rentals.tsv` (`head-bench`), $16.88 up to the morning of 2026-12-30
  plus about $1.20 for the net-size box.

**Still owed**
- PRs for `uv-lock`, `off-line-controls` with `size-study`, `arm-ratings`, and the engine
  stack above. The user merges.
- `uv sync` on Python 3.14 on mercury and jupiter once `uv-lock` is merged (the user said
  yes on 2026-12-29).
- Saturn collects Vast prices hourly until 2027-01-04; plots after.
- Found and not acted on: `EvalCache` never caches a position whose key collides with an
  entry of a different move count; `cargo clippy --all-targets` fails on `EULER_GAMMA` in
  a test; the Mac figures in `2026-12-29-tree-cost.md` are inflated by a wake-up effect.

## After the tmux restart of 2026-12-29 (about 15:25)

Mercury's tmux server was restarted that afternoon; this session's local jobs and
watchers stopped with it. Nothing on jupiter was affected. To pick up:

1. **Control's pool rating** (two of four pairings were played; the script skips those):
   `cd ~/repos/chessbot-clock && NETS=~/repos/chessbot/runs/lc0-ladder/nets
   PY=~/repos/chessbot-page/.venv/bin/python CONC=2 GAMES=100
   AGAINST="lc0-96x8@200 lc0-96x8@800 sf19@1000 sf19@4000"
   bench/gauntlet.sh rate ~/repos/chessbot/runs/n0/mix0.0 1 800`.
   That worktree is still on the old `gauntlet` branch (Homebrew's engines, as for the
   pairings already played). Afterwards commit `bench/gauntlet/runs/offline-g1@800.tsv`,
   `mix0.0-g1@800.tsv` and `ratings.tsv` on a new branch off `main` and add both rows to
   the README table. The off-line arm's row is in: **−60 ± 33** over 400 games.
2. **Move loss** (`scratchpad/ml/run2.sh TAG name=checkpoint ...`, cache
   `scratchpad/ml/sf-cache.json`; a copy of the scratchpad's working folders is in
   `~/repos/chessbot/runs/session-2026-12-29/scratchpad/`). Scored so far: control,
   `offline`, `self50` (`bench/results/2026-12-29-move-loss.md`); `t40-long` was running
   (`ml/move_loss-long.txt`). Each new arm: copy its `gen1.pt` from jupiter to
   `~/repos/chessbot/runs/n0/<arm>/` and add it to the list.
3. **Jupiter** (`ssh jupiter.tail1472fc.ts.net`, log `~/repos/chessbot-n1/runs/j.log`):
   `j3.sh` trains and scores `t40-online`, `t40-policy`, `t40-value` (ends `J3_DONE`,
   about 18:30), then `j2.sh` runs the second own-search round (ends `J2_DONE`, late
   evening). `jchain.sh` plays 200-game matches on CPU cores: `offline` against the
   control (seed 7302), `t40-online` against the control, `t40-long` against `offline`
   (ends `JCHAIN_DONE`). `t40-long` is trained: value error off the line 0.076 / 0.155 /
   0.123 / 0.160, no better than the short arm (0.075 / 0.159 / 0.126 / 0.170).
4. Results go into `bench/results/2026-12-29-what-fixes-the-value-off-the-line.md` and
   `2026-12-29-move-loss.md` on branch `off-line-controls` (`~/repos/chessbot-lc0fast`),
   then a PR.
5. Open with Pontus: whether to add a `uv.lock`, move both machines to Python 3.14 and
   rebuild the venvs with uv once the jobs are done (asked 2026-12-29, not answered).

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
- PUCT's constants are settled for now: policy temperature 1.0 read -7 ± 52 and an
  exploration constant of 2.5 read -38 ± 61 against Lc0's defaults (800 nodes, on
  `puct-play`). Still running on the evening of 2026-12-28: call widths at small
  budgets (32 against 8 leaves at 3200 nodes, 16 against 8 at 800), logged in the
  session's `curve.log`; their rows belong in
  `bench/results/2026-12-28-gap-to-lc0/README.md` on `puct-play`, which says so. On
  saturn, the sweep of the halving search's constants (defaults best so far).
- Evening of 2026-12-28, three branches off `puct-default`, each in its own worktree:
  - `gauntlet` (`~/repos/chessbot-clock`): M1 and M2. `bench/openings-8moves-4000.epd`
    is a seeded sample of `8moves_v3.pgn` from official-stockfish/books (CC0), made by
    `bench/make_book.py`. `bench/gauntlet.sh pool` plays a round robin among eight
    frozen opponents (Lc0 96x8 at 50, 200, 800, 3200 nodes; Stockfish 19 at 250, 1000,
    4000, 16000) and `bench/gauntlet.sh rate <run> <gen> [nodes]` rates a net against
    them with one fit (`bench/gauntlet_fit.py`, zero at `lc0-96x8@800`). The pool's
    round robin was started that evening (about 6 hours on mercury) and writes
    `bench/gauntlet/pool.tsv`; it resumes where it stopped if run again. Owed: commit
    the pool, rate warm-A2 at 800 nodes and then at 200 and 3200 (M3), write it up,
    open the PR.
  - `lc0-fast-path` (PR #12, `~/repos/chessbot-lc0fast` when checked out): an Lc0 net
    through the CUDA graphs (`lc0_net.Lc0Module`). Its two CUDA tests have not run.
  - `eval-cache` (`~/repos/chessbot-lc0fast`): evaluations kept by position between
    searches (`mcts::EvalCache`, option `NNCacheSize`). warm-A2 playing itself on
    mercury: 43 % of simulations from the cache at 800 nodes a move, 58 % at 3,200,
    searches in about half the time. Matches of cache on against off (800 nodes, then
    10+0.1) were queued behind the call-width stream; log in the session scratchpad
    `cache/matches.log`. Owed: their rows, a results file, the PR.
- **The gate** (changed 2026-12-28, see the plan): our engine with Lc0's 96x8 net must
  score 33 % against Lc0 at a clock on a 5090. First reading that night: **23 %**
  (`gate-match`, `bench/results/2026-12-28-clock-gate/`; the branch is `puct-default`
  with `gauntlet`, `lc0-fast-path` and `eval-cache` merged, and is the tree to ship to a
  box). The cache is worth +108 ± 37 at 5+0.05 and nothing at equal nodes (PR #14).
  A priced training run may now go ahead before the gate once a free test shows a
  gain; state its price and target and ask first. Vast spend that day: $1.50 + $0.92
  of a $3 allowance for engine measurements; the next rental is a new ask.
- **PRs #7 to #17 are merged** (2026-12-29, in number order, after Pontus said the
  queue could be merged; the merged tree passed 253 Python and 80 Rust tests on
  jupiter first). Open: #18 `pinned-engines`. New work branches off `main`:
  `off-line-controls` in `~/repos/chessbot-lc0fast` for the net line's results still
  to come. `~/repos/chessbot-clock` stays on `gauntlet` while ratings write there;
  commit their files on a new branch off `main` afterwards.
- **The pool is played and committed** (2026-12-29, `gauntlet`, `bench/gauntlet/`):
  sf19@250 -670, lc0@50 -480, sf19@1000 -297, lc0@200 -247, lc0@800 0, lc0@3200 +207,
  sf19@4000 +207, sf19@16000 +547. One number does not fit every pairing: a step in
  nodes reads up to 100 Elo larger inside one engine than across engines
  (`bench/gauntlet/README.md`), so compare nets by their rating against the whole pool.
  **warm-A2 in the pool: -133 ± 29 at 800 nodes and -391 ± 28 at 200** (800 games
  each). 3,200 nodes against four members was playing on 2026-12-29 until about 11:00
  (session scratchpad `cache/rate.sh`, log `cache/rate.log`, ends `RATE_DONE`). The
  files are in `~/repos/chessbot-clock/bench/gauntlet/runs/` and `ratings.tsv` and are
  still to be committed on `gauntlet` with the README's table.
- **`lc0-tensorrt`** (`~/repos/chessbot-gate`, on `gate-match`, PR #17): an Lc0 net
  through TensorRT (`play_forward.Cut`: the translation sits in the two small graphs
  either side of the engine), the packed planes unpacked by bytes
  (`pipeline.unpack_obs`, exact, 1.4 to 1.8 times faster on MPS), and
  `bench/tree_cost.py` with `bench/results/2026-12-29-tree-cost.md`. This is the tree
  to ship to a box.
- The tree itself has no cheap win: 1.4 to 1.5 µs a node on the 7800X3D with Python,
  a third of it the walk down the tree, 6 % allocation. Per thread that is where Lc0
  is; Lc0 runs two search threads.
- The halving search's constants at 400 nodes with warm-A2 (saturn, on `search-params`,
  `bench/results/2026-12-29-search-constants-at-400-nodes.md`): CVisit 50 and CScale
  0.1 hold, 16 root actions read +89 ± 41 against 32, and 64 the same as 32. That is
  the search self-play uses, so start self-play at 16. The note in `uci.py` that 16
  costs 160 Elo is from the old net at a large budget; fix it at the top of the stack.
- Stockfish at fixed nodes is far above our net: warm-A2 under PUCT at 800 nodes scored
  10 % against Stockfish 19 at 4,000 nodes, 5 % at 16,000 and 2.5 % at 64,000 (20 games
  each), and beat it 4-0 at 1,000.
- **The gate with TensorRT (2026-12-29, PR #17 `lc0-tensorrt`,
  `bench/results/2026-12-29-trt-gate/`)**: 28.5 % against Lc0 with Lc0's net in both
  engines (23.0 % through CUDA graphs; the gate is 33 %). Overlap gives 1.45 times the
  nodes and the same 28.5 % at 128 leaves, 25.0 % at 64: leave it off. All 63 card
  tests pass, the four TensorRT tests for an Lc0 net included. The off-line arm beat
  warm-A2 by 56 ± 44 at that clock. Rental: one 5090 for 2 h 10 min, $0.90, approved
  by Pontus that morning, destroyed and checked; Vast credit after it $13.87. **Any
  further rental is a new ask.**
- **What is left to the gate is the tree.** With TensorRT the network is 58 % of a
  search at 128 leaves and 40 % with overlap; the walk costs 1.4 µs a node in the core
  and 1.6 with Python. Lc0 searches 2 to 3.2 times our nodes on two threads. Next
  engine work, in order: a second thread walking the tree in the core (or the walk for
  the next call started early without doubling what is in flight); the wrapper around
  the TensorRT engine (0.08 to 0.12 ms a call); `MAX_TIMED_SIMS` (500,000), which a
  3 s move reaches with every setting. To rent again for it: `rent_bench.sh` with
  `PARTS="engine lc0 hold" ENGINE=~/repos/chessbot-gate MINEGRESS=1`, ship `tests/` by
  hand (the script does not), `pip install tensorrt-cu13 onnx onnxruntime pytest`, then
  `box/setup.sh` and `box/matches.sh` from that results folder.
- **Why our net loses to Lc0's of the same size, and what fixes it** (`net-diagnosis`,
  PR #13; `bench/results/2026-12-28-value-off-the-game-line.md` and
  `2026-12-29-what-fixes-the-value-off-the-line.md`). On held-out Lc0 positions ours
  is the better net, but against Stockfish as reference its value has 1.7 times the
  error after a random move. `bench/value_offline.py` measures it in seven minutes;
  read every new net on it as well as on held-out loss. Continuations of warm-A2
  (12,000 steps, lr 1e-4, mercury, `~/repos/chessbot/runs/n0/`, log `n0.log`), error
  after a random move:
  - control 0.304; search value as the target 0.332 (worse); early test79 games mixed
    in 0.297 (noise). Neither the target nor early games is the cause.
  - **1.3M positions one move off the games, labelled by Lc0's 15x192 net: 0.126**
    (Lc0 96x8 reads 0.173), **and +60 ± 39 Elo against the control at 800 nodes**
    (200 games). By the rules this arm is a test, since its labels are an Lc0 net's.
  - Our own search labels those positions as well as Lc0's bare 96x8 does: warm-A2 at
    50 nodes reads 0.169, and more nodes do not improve it. The arm with those labels
    (`runs/n0/self50`) reads 0.205 after a random move, a bit over half the teacher's
    gain, and **in play it is level with the control**: 74 wins, 94 draws, 76 losses
    after 244 of 400 games (mercury `n2/run.sh`, jupiter `jmatch.sh`, different seeds).
    So the value error off the line does not by itself say how a net plays. A second
    own-search round on jupiter was stopped for that reason.
  - Running on jupiter to tell the arms apart (`j3.sh`, `jchain.sh`; everything logs to
    `~/repos/chessbot-n1/runs/j.log`): the teacher's labels on the game line
    (`t40-online`), its policy alone (`t40-policy`), its value alone (`t40-value`);
    the teacher arm with 5.2M lines and 36,000 steps (`t40-long`, `j1.sh`); matches of
    200 games on CPU cores (off-line arm against control on another seed, on-line
    control against control, long arm against the short one).
  - `bench/move_loss.py` has Stockfish price the move each net picks on the same
    positions, with paired intervals: meant as a faster reading than a match. Tried on
    60 positions only; the first full run (control, `offline`, `self50` at 0, 200 and
    800 nodes) says whether it tells `offline` from the control.
  - On mercury `n1/after.sh` rates the `offline` arm and the control against four pool
    members (log `scratchpad/n1/after.log`, ends `AFTER_DONE`).
  - Tools, all on `net-diagnosis`: `bench/offline_shard.py` (teacher: an Lc0 `.onnx`,
    or one of our checkpoints with `--nodes`), `gamestore.write_lines` (a shard of
    lines, each ending in one training position), `train_supervised --extra`,
    `value_offline.py --search`, `ChessSearch.root_visits()`.
  - Data on mercury under `~/repos/chessbot/runs/lc0-data/`: `store` (six test80
    shards, 29M positions), `store-val`, `store-early79`, `store-offline-t40` (the
    1.3M lines, 631 MB), `store-offline-self50`. The teacher's ONNX file is made with
    `lc0 leela2onnx` from `runs/lc0-ladder/nets/t40-42850.pb.gz` (15 blocks of 192).
  - What this means for the route: positions off the game line with a strong teacher's
    labels are worth about 60 Elo; the same positions with our own 50-node labels have
    shown nothing in play. The priced run of own-search labels at scale is therefore
    not proposed. Next is to find which part of the teacher's labels carries the gain
    (the controls above), then decide.
- Hourly Vast price snapshots run on saturn until 2027-01-04
  (`~/repos/chessbot-tools/vast-prices/`, `bench/vast_prices.py`); plots are owed after.
- Literature numbers are unchecked: verify a figure at its source before relying on it.
- The old 240-line book (`bench/openings-4ply.epd`) limits a noise-off match to about
  ±30 Elo; new matches use the 4,000-line one on `gauntlet`.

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
- **Speed on mercury's GPU depends on what else uses it.** The same 800-node search
  took 860 ms on a quiet machine and 365-430 ms while another match kept the GPU busy
  (it clocks down when idle). Two engine builds timed minutes apart looked 1.8x
  different and were not. Time both in turn, several times, under the same load, or
  count network calls instead.
- A fresh worktree runs the tests only after it is given the built extension
  (`python/chessbot_core/_core*.so`), the `dump` binary (`target/release/dump`, used by
  `test_encoding_vs_python_chess.py`), and for the eight end-to-end tests in
  `test_uci.py` a launcher at `.venv/bin/chess-uci` and a checkpoint under `runs/`.
  Without them those tests error or skip, which reads like a pass.
- `bench/search_profile.py` searches the same positions at every width. With the cache
  on, each line was handed the one before's answers and read 1.07M nodes/s where the
  search does 165k. It now starts each line with an empty cache (`--cache`, off by
  default) and prints the cached share.
- A CUDA test that counts rows sent to the network must add the cached ones
  (`last["rows"] + last["cached"]`), and a tolerance on logits must be relative to
  their size: a random test network's reach 25.
- Vast, evening of 2026-12-28: every machine of the cheapest 5090 host (South Korea,
  7800X3D) sent 1-3 Mbps back to Sweden, five in a row; in the afternoon one in three
  passed at 27. `rent_bench.sh` gives up after five offers. Uploads to the box were fast.
- A wide network call makes a repeated search differ from the first: with the cache
  warm, leaves that were chosen blind the first time are chosen with answers in hand.
  Tests that need "the same search again" use one leaf a call.
- ssh inside a `while read` loop reads the loop's input: the loop ends after one round.
  Give ssh and rsync `< /dev/null`.
- `[ test ] && cmd` as the last command of a `{ ...; }` group or function makes the whole
  group fail when the test is false. Write `if`.
- Append a key to `authorized_keys` with a newline first (`(echo; cat key.pub) >>`): the
  file's last line may lack one, and the two keys then merge into one that matches nothing.
- An rsync over ssh can hang for half an hour with the connection alive
  (`ServerAliveInterval` does not catch it). A push that feeds a paid box needs a guard that
  ends a transfer running far beyond its usual time, so the retry loop takes over
  (`guard.sh` on diskdatorn).
- Lc0's storage sometimes answers with an error page, which plain `curl` saves as the tar:
  download with `curl -f` and check the size against the listing before converting.
- Vast rewrites a box's `authorized_keys` now and then (seen once, two and a half hours into
  a rental): a key added by hand is gone and a push from a third machine fails with
  "Permission denied (publickey)". Keep a loop on the box that puts the key back
  (`keep_key.sh` in the long run's write-up).
- A driver that releases a training box must fetch `resume.pt` as well as the checkpoints,
  or the run cannot be continued.
- The trainer's `pos_per_s` halves while an annealed copy trains beside the main line; that is
  not starvation.
- **Vast hosts charge for traffic, from $0.002 to $0.04 a GB, and for disk.** Sending 165 GB
  of shards to a box at $0.039 a GB cost $6.45, against $2.27 for the card. Before a run that
  is sent data, read `inet_down_cost` of the offer and choose by card price plus traffic; ask
  for the disk the run needs. `bench/rental_ledger.py` (`head-bench`) gives what was charged;
  hours times the hourly price leaves traffic and disk out.
