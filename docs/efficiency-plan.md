# Efficiency plan: strength per second, not strength per dollar of someone else's cluster

_2026-12-27._ Goal: beat Stockfish, in steps, by being efficient rather than big. Lc0
needed years of distributed training and large GPUs to trade blows with Stockfish; we
will not match that budget, so every design decision is judged by **strength per unit of
compute on our own hardware**.

## The metric

Matches at a **fixed time per move** on the machine the engine will run on (mercury, or
one rented GPU), against a fixed reference: Stockfish 19 rungs (`runs/lc0-ladder/ladder_sf.sh`)
and Lc0's public nets. Fixed time makes every choice pay for its own cost: a bigger net
must win more than it loses in nodes per second. Fixed-node matches stay, for diagnosis
(e.g. is the policy or the value the limit).

Stockfish milestones: 1 node, 10 and 100 nodes, `UCI_LimitStrength` 1800 / 2200 / 2600
(10+0.1 clock, as calibrated), then a short fixed time on the same machine.

## Bets, cheapest first

| # | idea | why | first test | status |
|---|---|---|---|---|
| 1 | weight averaging (SWA) | Lc0 ships averaged nets; free at inference | average warm-A2 steps 340k-600k (14) and 480k-600k (7), match vs A2 | queued on mercury |
| 2 | fewer input planes | 8 history steps (119 planes) are likely mostly waste; cheaper stem and encoder | 6x96 with 1-2 history steps on the same data: loss, then speed and Elo | |
| 3 | faster inference | native Metal 1.3x over PyTorch MPS; the Neural Engine is idle; fp16/int8 via Core ML; int8 after quantisation-aware training (a short last phase), FP8 on Ada/Hopper/Blackwell via TensorRT | evals/s at search batch sizes: MPS vs Metal vs Core ML/ANE | |
| 4 | search efficiency | eval cache (transpositions), tree reuse between moves, time management | cache hit rate; Elo at fixed time | |
| 5 | sharper value targets | if 4x nodes buys little, value is the limit; Lc0 data re-scored by Stockfish exists | after the 128-vs-512 match | match queued |
| 6 | Elo per FLOP architecture | depth vs width, cheaper blocks, attention policy | small sweep at fixed training budget, fixed-time matches | |
| 7 | hybrid search (long shot) | Stockfish's edge is a tiny incrementally updated net inside alpha-beta | only after 1-6 | |

## Architecture: not tied to the conv net

The network only has to read the 119 input planes and output the 4672 move logits and
WDL; search, data, trainer and page stay the same. Lc0's data are labels, so any
architecture trains on them. Candidates, judged at equal training budget by the
fixed-time metric (and, for the page, ONNX Runtime Web latency):

| candidate | why |
|---|---|
| ResNet + squeeze-excitation | small change, Lc0's classic nets; the baseline |
| efficient convolutions (depthwise / mobile blocks) | more strength per inference FLOP |
| transformer over the 64 squares (Lc0 BT-style, learned position bias) | Lc0's strongest nets; attention over 64 tokens is cheap |
| attention policy head (from-square query x to-square key) | removes the 9.6M-parameter dense head; works with either trunk |
| distillation: large teacher -> fast student | often the best strength-per-second trade |

**Choose for the size we will grow into, not the size we are at.** The north star is
Stockfish, and at Lc0's scale (80-190M parameters) transformers clearly lead, while at
~6M two studies found convolutions as good or better (`docs/literature-architectures.md`).
So the main experiment is a **scaling study**: the improved ResNet (better policy head,
global pooling) and a small Lc0-style transformer, each at ~5M, ~20M and ~80M parameters
on the same data, plotted as strength against training cost and against inference cost
(fixed-time matches on the machine that will play). The family that keeps gaining with
size wins, even if it loses at 6M. Distillation decouples the two choices: a large
teacher can be a transformer while the player is the fastest student.

Low-precision *training* is not a lever here: FP8/int8 training paths cover linear
layers, our step is small convolutions and overhead, and bf16 + compile already gave
1.6-3x. Low precision pays at inference (bet 3). A literature survey feeds this list.

Already decided: the 1858-move policy head is not worth it on MPS (2-11 % of a step,
`bench/results/2026-12-27-policy-head-cost-mps.md`); re-check on CUDA.

## Where things run

- **mercury** (M1 Pro, 16 GB): Metal experiments, matches, short trainings. At most 6
  heavy processes; 19 GB disk free, so checkpoints are pruned.
- **jupiter** (M2 Max, 96 GB): busy with FEA until about 2026-12-29; then the Lc0 store
  (48 GB) and longer Metal trainings.
- **rented GPU**: the real training runs. Which card is decided by measurement, below.

## Renting: which card per dollar

List prices fetched 2026-12-27 (on-demand, per GPU-hour; Vast is a live marketplace,
64 single-GPU offers from its public offers API at that moment, so treat as a snapshot):

| card | Vast.ai (min / median) | Runpod | Lambda | Verda (on-demand / spot) |
|---|---|---|---|---|
| RTX 3090 | $0.07 / $0.19 | $0.50 | - | - |
| RTX 4090 | $0.28 / $0.42 | $0.89 | - | - |
| RTX 5090 | $0.45 / $0.67 | $1.39 | - | - |
| L40S | $0.60 / $0.72 | $1.09 | - | $1.49 / $0.60 |
| A100 SXM 80 GB | $0.42 / $0.74 | $2.19 | $3.19 | $2.07 / $0.83 |
| H100 SXM | $1.94 / $2.34 | $4.39 | $4.59-4.89 | $5.68 / $2.27 |

Sources: vast.ai public offers API (`console.vast.ai/api/v0/bundles`), runpod.io/pricing
("updated 2026-12-15"), lambda.com/pricing, verda.com/pricing (formerly DataCrunch). Hetzner
only rents monthly dedicated GPU servers (RTX PRO 4000/6000 Blackwell, setup fees); not a fit
for bursts.

Measured so far, only one card: 3090 (aida) trains 6x96 at 101k positions/s with
compile+bf16 at batch 4096 (`bench/results/2026-11-15-supervised-throughput-3090.md`).

**The measurement session** (`bench/vast_deploy.sh ... measure` plus `bench/supervised_throughput.py`,
`bench/head_cost.py --device cuda` and the self-play driver benchmark): rent the cheapest
reliable Vast offer of each of 4090, 5090, A100 80 GB, H100 for about 45 minutes each, and
record **positions/s per dollar** for supervised training at 6x96, 10x128 and 15x192, and
self-play evals/s per dollar. Check host egress first (one host delivered 0.2 Mbps in
October). At the medians above that is roughly $3 of GPU time; the decision it buys is the
card for every later run.
