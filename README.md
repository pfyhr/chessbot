# chessbot

An AlphaZero-style chess engine. Rust core, PyTorch training, built to run on a single
Apple Silicon machine, with CUDA paths for a borrowed or rented GPU. It learned first from
its own self-play, and the network on the page now comes from a supervised warm start on
Lc0's public training data.

Three goals, in order:

1. A **demonstrably self-improving** RL loop — Elo rises over generations, verified by SPRT.
2. A **fast** loop on an M2 Max (no CUDA). Performance engineering is a feature, not a
   postscript.
3. Learning Rust by writing the hot path in it.

## Status

- [x] **Phase 0** — workspace scaffold, toolchain
- [x] **Phase 1a** — perft correctness + movegen backend benchmark
- [x] **Phase 1b** — position/move encoding (4672-move policy), cross-checked vs `python-chess`
- [x] **Phase 1c** — PyO3/maturin bridge, measured against a network forward
- [x] **Phase 2** — Gumbel MCTS + batched self-play, validated on Connect4
- [x] **Phase 3** — chess self-play, and the search work it turned into:
  +531 Elo of self-improvement in 10h, plus +160 from proven-win propagation
  and a wider root search
- [~] Phase 4 — UCI engine (`chess-uci`) and fixed-node fastchess matches with paired
  openings are done; time-ladder checkpoints, Ordo and SPRT are not
- [~] Phase 5 — performance engineering: self-play from 765 to 201k evals/s on a 3090
  (CUDA graphs, packed bridge), a native Metal prototype; the root-action sweep is open
- [x] Phase 6 — tabula-rasa vs warm-start: a warm start on Lc0's data beat 72 hours of
  our own self-play **295-0-5** (see [Warm start](#warm-start-from-lc0s-data))

## Layout

```
crates/az-core     game abstraction, encodings, Gumbel MCTS, self-play driver
crates/az-perft    perft correctness + movegen throughput benchmark
crates/az-py       PyO3 bindings -> the `chessbot_core` Python module
crates/az-wasm     the same core compiled to wasm for the browser build
crates/az-metal    native Metal (MPSGraph) prototype of the network
python/chessbot    network, self-play and supervised training, Lc0 importer, UCI engine
web/               the browser build and its parity gates
tests/             cross-language checks against python-chess
bench/results      committed benchmark results and the decisions they drove
docs/              plans: rented training, the big run, the policy-head question
```

## Play it in a browser

<https://pfyhr.github.io/chessbot/> — `warm-A2`, client-side, no server. The same
6x96 network as before, trained supervised on Lc0's public test80 self-play data
(warm start from `warm-A`), and played without root Gumbel noise: the engine plays
the move its search ranks best. Measured at 128 nodes, paired openings: warm-A2
beat warm-A by +74 +/- 31 Elo (300 games), warm-A beat the previous page net
`long-oct/gen2600` 295-0-5, and turning the root noise off was worth +299 +/- 48.

The page is not a reimplementation. `crates/az-wasm` compiles the same `az-core`
the trainer uses to `wasm32-unknown-unknown`, so the browser's search, position
encoding and move generation are the ones training ran on; only the network
evaluation is different, as ONNX Runtime Web instead of PyTorch. `az-core`'s
MCTS was already resumable -- that is how self-play batches leaf evaluations --
which is exactly the shape an asynchronous evaluator needs.

Porting an encoding fails silently, so the deploy is gated on reproducing the
trainer exactly: FEN, legal move order, every policy index and a hash of the raw
observation bytes over 127 positions, plus fixed-seed searches that must choose
the same move. See [`web/README.md`](web/README.md) and
[`bench/results/2026-10-26-browser-build-parity.md`](bench/results/2026-10-26-browser-build-parity.md).

## Playing against a generation

Every generation is a saved checkpoint, so "how good was it after N generations?" is a
question you answer by playing it:

```
.venv/bin/c4-play --gen 39      # or: .venv/bin/python -m chessbot.play_connect4
.venv/bin/c4-play --ladder
```

`--ladder` runs a staircase: win and you face a later generation, lose and you drop back,
so it finds your level in a handful of games rather than forty. This is a rehearsal for the
chess time-ladder in Phase 4, where checkpoints are saved against wall-clock instead of
generation — so the question becomes *how many minutes of training* it takes to pass you.

## Running the Connect4 loop

Connect4 is not a side quest — it is the gate. A correct RL loop converges here in
minutes, so a wrong one is *loud* instead of looking like "chess is slow to learn".

```
.venv/bin/c4-train --generations 40
```

Four gates, ordered by how much they tell you:

| gate | what it proves |
|---|---|
| **tactics** | positions with a forced win or forced block, generated from real play and checked against exact ground truth — cannot be gamed by a degenerate policy |
| **centre** | Connect4 is solved and the first player wins only by taking the middle; nothing in the loop is told this |
| **vs-random** | the floor — anything that learned at all clears it |
| **vs-prev** | is generation N actually better than N-1 |

Match play randomises openings. Greedy policy play is deterministic, so without that
a 200-game match is two distinct games repeated 100 times, and the score it reports is
noise dressed as data.

### Result

40 generations, 10,240 games, **14 minutes** on an M2 Max
([full report](bench/results/2026-08-19-connect4-loop.md)):

| metric | gen 0 | gen 39 |
|---|---:|---:|
| tactics, raw policy | 0.295 | **0.583** |
| tactics, with search @32 | 0.605 | **0.750** |
| centre preference | 0.193 | **0.999** |
| vs random | 0.718 | **0.975** |

Last against first over 400 games: **395W–5L on raw policy** (+759 Elo), 357W–43L
with search (+368 Elo). The searched margin is narrower because search partly
compensates for a weak policy — that is the honest number for how much better the
*engine* got, while the raw margin is how much better the *network* got.

The centre figure is the one worth trusting most: Connect4 is solved and the first
player wins only by taking the middle, and nothing in the loop is told that.

## Encoding

Policy is AlphaZero's 4672 = 73 planes x 64 origin squares, flat index
`plane * 64 + from_square` — plane-major, matching a `(73, 8, 8)` conv head flattened in
PyTorch's `(C, H, W)` order. Observations are 119 planes (8 history steps x 14, plus 7
metadata). Everything is from the mover's perspective; Black's board is mirrored vertically.

Verified two ways, because they catch different things:

- **Rust unit tests** — injectivity and round-trip over a 200-game random walk. These prove
  the encoding is *a* bijection.
- **[`tests/test_encoding_vs_python_chess.py`](tests/test_encoding_vs_python_chess.py)** — a
  second encoder written from the paper's description, checked against the Rust one over
  **61,547 positions / 1,815,170 moves**. This is what proves it is *AlphaZero's* bijection:
  a coherently wrong plane layout passes every self-consistency test while training the
  network against targets that mean nothing.

```
cargo build --release --bin dump
python3 -m pytest tests/ -v
```

## Node cost

`Game::expand` returns the legal moves and the terminal outcome from a single move
generation. Asking separately costs three movegens per node, because shakmaty's
`is_checkmate` and `is_stalemate` each regenerate the list internally — measured at
**1.9x** on the hottest operation in the search:

```
./target/release/nodecost
```

It verifies both spellings agree on all 4000 sampled positions before reporting a
timing, so the fast path cannot quietly become the wrong path.

## Bridge cost

```
.venv/bin/python bench/bridge_throughput.py
```

The boundary costs **0.0–2.5%** of encode-plus-forward — it is not the bottleneck, and the
once-per-batch design has room to spare. See
[`bench/results/2026-08-16-bridge-throughput.md`](bench/results/2026-08-16-bridge-throughput.md).

The number that shapes Phase 2 is the other one: MPS has a ~2 ms fixed cost per call, so a
batch of 1 gets 482 positions/sec against 24,411 at batch 512 — **50x from batching alone**.
Self-play has to run ~128 games concurrently and pool their leaf evaluations, or the GPU
sits 98% idle.

## Chess

```
.venv/bin/chess-train --generations 25 --games 256 --out runs/chess-v1
.venv/bin/chess-report runs/chess-v1
.venv/bin/chess-uci                             # UCI engine — use any chess GUI
.venv/bin/chess-play --ladder --device cpu      # terminal client with a staircase
.venv/bin/chess-serve                           # built-in browser board
```

### Using a real chess GUI

The engine speaks UCI, so any GUI from
[Stockfish's list](https://official-stockfish.github.io/docs/stockfish-wiki/Download-and-usage.html#download-a-chess-gui)
works. Point it at the absolute path of `.venv/bin/chess-uci`.

Free and open source, all cross-platform: **En Croissant** (modern, the easiest start),
**Nibbler** (built for AlphaZero-style engines), **Cute Chess** (also a tournament
runner), **BanksiaGUI**.

Options the GUI will show:

| option | default | note |
|---|---|---|
| `Generation` | latest | which checkpoint to play — set it low to handicap it |
| `Sims` | 128 | simulations per move when no clock is given |
| `Search` | puct | the rule that decides where the search looks. `puct` is the one that plays: with the same net it beat `gumbel` by **263 ± 67 Elo** at 800 nodes and **392 ± 105** at 3200, and it keeps gaining where `gumbel` stops ([report](bench/results/2026-12-28-gap-to-lc0/README.md)). `gumbel` is sequential halving, which self-play uses |
| `Leaves` | 0 | positions in one network call. 0 picks 32, or on a CUDA card 128 (64 through TensorRT). Wider is faster and worse per node |
| `Inference` | auto | how the network is called. On CUDA `auto` runs it as CUDA graphs in half precision, **+223 ± 67 Elo** at 5+0.05 over plain PyTorch on a 5090 ([report](bench/results/2026-12-28-play-on-cuda/README.md)); `tensorrt` is faster still where TensorRT is installed; `eager` is plain PyTorch. Other devices are always eager |
| `NNCacheSize` | 1000000 | PUCT only. Evaluations are kept by position, this many of them, so a position is sent to the network once: when a search reaches it by another order of moves, and when the next move's search starts inside the tree the last one built. A leaf found there is expanded without a network call and counts as a node. Playing itself on an M1 Pro, 43 % of the simulations at 800 nodes a move came from the cache and 58 % at 3,200, and the searches took 12 s against 22 s and 8 s against 16 s. `0` turns it off |
| `KeepTree` | false | PUCT only. A move's search starts from the tree the last one built under the moves played since, as Lc0's does, instead of from nothing, and `go nodes N` counts the visits kept as searched. What it saves is making and walking those nodes again; their network calls the cache above saves already. Playing itself on an M1 Pro at 800 nodes, where the network is the limit, 24 % of a move's nodes were kept and a move took the same 0.16 s (`bench/keep_tree.py`). On a 5090 at 5+0.05 a move ends with 26 % more nodes in the tree, **+24 ± 23 Elo** against the same engine without it ([report](bench/results/2026-12-30-keep-tree/README.md)) |
| `TreeThreads` | 1 | PUCT only. Threads that gather a network call's leaves and take in its results. `1` is the walk as it always was, one simulation after another, and the engine's output is what it was. With `2` or more the call's visits are handed down the tree level by level, as Lc0 does it, each subtree on its own thread (`crates/az-core/src/mcts/levels.rs`): the same search for every number of threads, node for node, and another one than at `1`. A call stops where one simulation after another would have stopped it, at the collisions it is allowed (`Collisions`). The first version did not, and lost 16 ± 22 Elo at 128 leaves and 98 ± 26 at 256 with `Overlap`, on three threads against one on a 5090 (`bench/results/2026-12-30-tree-threads`); as it is now it has not been played. At equal nodes it is close to the old walk: on 200 opening positions at 6,400 nodes and 32 leaves a call it plays the old walk's move in 95.5 % of them, where the old walk agrees with itself at 64 leaves in 92.5 % (`bench/walk_agreement.py`). It is for where the network is fast and the tree is what the time goes to: the threads stay awake 3 ms after a call and are no help to a slower network. On an M1 Pro with calls back to back, 102,400 nodes and 128 leaves a call, the core costs 1.60 µs a node on one thread, 1.30 on two and 1.14 on three (`walkcost`; `bench/tree_cost.py --threads`) |
| `Collisions` | 25 | PUCT only. How many simulations of a network call may run into leaves that are already waiting before the call goes out as it is, in percent of `Leaves`. Each one is counted as a visit while the call is gathered, which is what sends the next simulation elsewhere, so the more a call may have, the fuller it gets and the further from the best lines its last leaves are chosen. 25 is what it always was. At 25,600 nodes and 256 leaves a call, 6 instead of 25 leaves the root's visit shares 0.050 from a narrow search's in total variation instead of 0.063, in calls that are less full (`bench/results/2026-12-30-tree-threads`). Not yet measured in games |
| `EarlyStop` | 0 | PUCT only, on a clock. Ends a move once the most visited move cannot be overtaken in the time left, taking the visits still to come as the speed so far times the time left, divided by this over 100 (Lc0's smart pruning; its factor of 1.33 is 133). 0 is off. On a game clock the move's share of the time is then divided by the share the moves so far have used, so what is saved is spent on the moves that do not settle |
| `RootActions` | 32 | `gumbel` only. Root actions considered; 16 was the training default and is worth ~160 Elo less |
| `RootNoise` | true | `gumbel` only. Root Gumbel noise. Off, the engine plays the move its search ranks best: **+299 ± 48 Elo** for warm-A2 at 128 nodes. Self-play needs it on |
| `Device` | mps | `cpu` to leave the GPU to a training run |

It accepts clocks (`wtime`/`btime`), fixed times (`movetime`) and node limits
(`go nodes N`), so `fastchess` and `cutechess-cli` can run tournaments and SPRT
against it.

Ten-hour runs, two at a time on one GPU so they contend equally. Each configuration
differs from the previous by one change
([report](bench/results/2026-08-22-proven-win-and-search-width.md)):

| | baseline | + proven-win | + 32 root actions |
|---|---:|---:|---:|
| material vs random | +14.7 | +14.4 | **+21.6** |
| games truncated | 36% | 19% | **14%** |
| mean game length | 165 | 146 | **123** |
| **Elo vs baseline** | — | **+49** | **+160** |

**Proven-win propagation** (+49): a terminal result is a fact, not a score, and was
being min-max rescaled alongside value estimates — a certain checkmate beat a
confidently wrong guess by 0.13, against Gumbel noise of σ ≈ 1.28. Mate-in-1 with the
trained network went 0.217 → 1.000; a *flat* network had scored 0.975 on the same
suite, so training had made the engine worse at mates than knowing nothing.

**Wider root search** (+160): with 16 root actions and ~40 legal moves the winning
move is often never sampled. Doubling to 32 wins on *fewer* evaluations.

## What it is worth

Every figure above is relative. `fastchess` and a purpose-built random-mover UCI engine
put four players on one scale ([report](bench/results/2026-08-24-external-rating.md)):

| engine | Elo | score |
|---|---:|---:|
| Stockfish, **one node** | +759 | 98.8% |
| chessbot, 24h training | **+57** ±93 | 58.1% |
| chessbot, 10h | −17 ±86 | 47.5% |
| chessbot, 11h | −39 ±95 | 44.4% |
| random mover | −759 | 1.2% |

**~816 Elo above a random mover**, and roughly 700 below Stockfish limited to one node.
The random mover had to be built because no Stockfish setting is weak enough — at one
node it still runs NNUE over every root move.

An earlier version of this table ran **without an opening book** and reported the same
network as 344 Elo above random. The tell is the random mover's own score: 18.8% unbooked
against 1.2% booked. With no book and near-deterministic engines every game is the same
game, so one line where random survived was replayed dozens of times. **A match without an
opening book is not a measurement.**

The opening "instability" is also resolved: the metric read the **raw policy**, which
really does prefer 1.g4. After search the engine plays 1.e4 with 69.5% of the mass. Four
hypotheses were spent explaining a number that was never measuring what it was read as
measuring — the third time a proxy has done that here.

## Warm start from Lc0's data

Lc0 publishes its self-play training data. `chessbot.lc0_data` converts its V6
records into our own compact game store (replayable games plus sparse policies,
~160 bytes per position), with zero mismatches against our move generator and policy
indexing over 31,340 positions
([report](bench/results/2026-11-12-lc0-data-as-a-warm-start.md)). `chessbot.train_supervised`
trains on it; `bench/relay_shards.sh` streams shards to a GPU machine through a third one.

| net | data | steps | result (fixed nodes, paired openings) |
|---|---|---:|---|
| warm-A | 86M test80 positions | 200k | beat `long-oct/gen2600` (72 h of self-play) **295-0-5** at 128 nodes |
| warm-A2 | warm-A, continued on ~280M positions | +600k | beat warm-A **+150 ± 34** at 128 nodes, **+101 ± 32** at 1 node (400 games each) |

Same 6x96 network (10.99M parameters) in all three. The warm-A2 figures are with root
noise off on both sides (with noise on they were +74 ± 31 and +86 ± 27); the warm-A figure
was measured with root noise on.

Against Lc0's own small networks at one node, warm-A2 (128 nodes, noise off) scores
97-100% against the Maia nets (1100-2200), 90% against a distilled 96x8 net and 84%
against a distilled 112x9 net, 40 games per rung. Harder rungs are next, to find where it
scores 30-70%.

**6x96 is near its ceiling.** warm-A2's training and validation policy losses are equal
(2.079 vs 2.069): it is not memorising, it cannot fit the data any better. 3x the steps on
3.5x the data moved the loss by 0.06. A bigger net is the next lever; on a 3090 one pass
over 1.6B positions is ~4.5 h for 6x96, ~7.6 h for 10x128 and ~23 h for 15x192
([throughput](bench/results/2026-11-15-supervised-throughput-3090.md)).

`val_top1` in the training logs read too high before
[the fix](python/chessbot/train_supervised.py) (it ignored the network's worst picks); the
losses were always right, and matches decide.

## Compute budget

AlphaZero used 5,000 TPUs for nine hours. Measured against that
([details](bench/results/2026-08-20-compute-budget.md)):

| | games/sec | 44M games |
|---|---:|---:|
| AlphaZero, all 5,000 TPUs | 1,358 | 9 hours |
| AlphaZero, one TPU | 0.272 | 5.1 years |
| M2 Max, AlphaZero settings | 0.020 | 68.8 years |
| M2 Max, our settings | 5.50 | **93 days** |

The per-chip gap is **13.4x**, not 66,898x — almost the entire deficit is parallelism,
not silicon. And **271x** is already recovered by algorithm choice on the same machine:
25x from Gumbel running 32 simulations instead of 800, 10.9x from sizing the net to the
hardware. At ~20,000 games/hour a week of self-play is 3.3M games, so the open question
is games-to-target, not games-per-hour.

## Design notes

**Inverted control flow.** Python drives the training loop, but Rust owns every board and
search tree. The FFI boundary is crossed once per neural-net batch, never per node:

```python
sp = chessbot_core.Connect4SelfPlay(concurrency=256, total_games=256, sims=32)
while (obs := sp.next_batch()) is not None:   # Rust steps every game to its next leaf
    logits, wdl = net(obs)                    # PyTorch on MPS, one forward
    sp.submit(logits, wdl_to_scalar(wdl))     # Rust expands, backs up, advances
obs, policy, z = sp.take_training_data()
```

**One leaf per tree, many trees.** Because Gumbel runs at a small simulation budget, each
tree only needs one leaf evaluated per pass — so concurrency comes from the number of games,
not from forcing one tree to yield several leaves. That removes virtual loss from the design
entirely. Batch size is simply the live game count.

**Gumbel AlphaZero**, not vanilla PUCT. Root Gumbel-top-k plus sequential halving, with the
completed-Q improved policy as the training target. It keeps learning at very low simulation
budgets, so we run 32 sims instead of 800 — roughly a 25x throughput multiplier, and the
difference between this working on one machine and not.

That is self-play. For playing a game the engine uses PUCT (since 2026-12-28): the
halving search stops gaining above about 1600 nodes whatever the network, and with the
same net PUCT is level with Lc0 node for node where the halving search lost 168 Elo.

The sigma transform has two details that are easy to miss and fatal to skip: completed-Q
values are **min-max rescaled to [0, 1]** and scaled by **0.1**, not 1.0. With raw Q in
[-1, 1] and a unit scale the term reaches ~60 against O(1) logits, so the improved policy
collapses onto argmax-Q and discards the network's prior. The symptom is subtle — the loop
still trains, just badly.

**Generic over a `Game` trait**, with Connect4 alongside Chess. Connect4 converges in
minutes, giving a hard pass/fail on the RL loop before chess — where a subtly wrong training
target is indistinguishable from slow learning for weeks.

## Building

Requires a Rust toolchain (`rustup`) and Python 3.11+.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/maturin develop --release     # builds the Rust core into the venv

cargo build --release
cargo test --release
.venv/bin/python -m pytest tests/ -v          # 94 tests, no PYTHONPATH needed
```

Always build in release. Debug builds are 20–50x slower and any timing from one is
meaningless — which is why `[tool.maturin] profile = "release"` is set even for
`maturin develop`.

The `extension-module` feature is off by default and enabled only by maturin. With it
always on, `cargo test` builds a standalone binary whose Python symbols resolve to nothing
and it aborts at startup.

## Perft

```
./target/release/az-perft verify --max-depth 4      # correctness gate, 48 reference counts
./target/release/az-perft bench --depth 5 --repeat 5
```

Movegen backend is **shakmaty**, chosen on measurement — see
[`bench/results/2026-08-15-movegen-backend.md`](bench/results/2026-08-15-movegen-backend.md).
The short version: cozy-chess is up to 2.6x faster at bulk move *enumeration*, but shakmaty
is 3–22% faster on the make-move path, and make-move is what MCTS actually does.

`perft(6)` from startpos: 119,060,324 nodes in 1.90s, single-threaded.

## Thanks

Thanks to [sskoog](https://github.com/sskoog) for lending us training time on aida.
