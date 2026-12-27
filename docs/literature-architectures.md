# Literature: architectures for strength per compute

_2026-12-27. Compiled by a research agent from web sources; **numbers and links not yet
checked one by one** -- open the source before relying on a figure. M = measured in the
source, I = inference._

## Lc0's transformers (lczero.org/blog/2024/02/transformer-progress, M)

| net | params | GFLOPs/pos | policy Elo vs T78 (no search) |
|---|---|---|---|
| T78 (conv) | 194.5M | 12.45 | - |
| BT1 12L/1024 | 92M | 5.6 | +13 |
| BT2 15L/768 + smolgen | 82M | 3.96 | +123 |
| BT3 | 105.5M | 4.16 | +179 |
| BT4 15L/1024/32h | 191M | 7.6 | +270 |

- Smolgen: plays like a 50 % larger net for 10 % throughput (self-reported). FFN 1x -> 4x gave little.
- Chessformer (arXiv 2605.19091): BT4 vs Leela CNN +105-112 Elo at fixed playouts (not fixed
  time); policy-only 2374 at 7.6 GFLOPs vs CNN 2096 at 12.5. At ~4M params smolgen-style
  bias +83 +/- 18 Elo over absolute position embeddings.
- History planes (Chessformer, 5M params, human data): 0 plies 54.0 %, 7 plies 55.4 %,
  31 plies 55.4 % move accuracy. No Elo ablation on engine data found.
- WDL value head was the one Lc0 test50 change that gained strength (lczero.org 2019 blog).

## Transformers vs CNNs at small scale

- DeepMind "Grandmaster-level chess without search" (arXiv 2402.04494): 9M / 136M / 270M
  params -> 2025 / 2259 / 2299 Elo, Stockfish-labelled data.
- Monroe & Chalmers (arXiv 2409.12272): CF-6M (8 layers, d=256) beats the AlphaZero policy
  at 8x fewer FLOPs; relative position encoding +1.8 points accuracy.
- Against, at our size: Czech et al. (arXiv 2304.14918) plain ViT lost to ResNet at equal
  time; MobileNet+NextViT hybrid +30 Elo; better input features +97; WDL + plies-left +33.
  Braun (arXiv 2609.37447): at ~6M params conv beat attention trunk, and attention was slower.

## Efficiency at our exact size

- Mathiot, Goudet, Cazenave (ICGA; lamsade.dauphine.fr/~cazenave/papers/Mobilenet_BRK_Chess_ICGA.pdf),
  1M T80 games, fixed-time on a V100: 6x96 MobileNet blocks with knight/rook/bishop-shaped
  depthwise kernels 3159 vs plain 3x3 ResNet 3020 (**+140**); without their custom CUDA
  kernel 3110 (speed alone ~50 Elo). **6x192 beat 18x96 at fixed time: width over depth.**
- Braun: from-to policy head 50k params vs 484k dense, and 0.030 nats better policy.
  Global pooling every 2nd block learned faster than SE, same final strength.
  INT8 post-training wrecked the policy (13-26 % top-1 agreement); INT8 with
  quantisation-aware training 1.31x over TensorRT FP16 (FP16 was 1.86x over BF16 TorchScript).
  Distilled 1.33M student: -176 Elo vs teacher.
- KataGo (arXiv 1902.10565): its techniques together ~50x less compute, global pooling one of them.
- Distilled Lc0 nets (github.com/dkappe/leela-chess-weights wiki): 64x6 to 112x9 SE students
  of 11258 all ~2966-2988 Elo on CPU, beating their slow teacher; sharp drop below 48x5.

## Value targets

- DeepMind 99M: Stockfish action-values +492 Elo over behavioural cloning at equal games;
  roughly equal to state-values at equal data points.
- Lc0 q_ratio (search Q mixed with result): "roughly same strength". No measured result
  found for relabelling Lc0 data with Stockfish for an MCTS value head.

## Ranked shortlist (agent's, to test by the fixed-time metric)

1. Current ResNet with the dense head replaced by a from-to / attention policy head, plus
   global pooling; spend the freed parameters on the trunk (8-10x128 at equal speed).
2. Wider rather than deeper at matched latency (6x160-192).
3. Small Chessformer, 4-6M params (8 layers, d=256, smolgen-style bias, attention policy);
   best Elo per FLOP in the literature, but throughput on MPS / a small GPU must be measured.
4. MobileNet inverted bottleneck with chess-shaped depthwise kernels (+140 at our size,
   but needs a custom kernel; CUDA only).
5. Data, not architecture: relabel targets with a big Lc0 net (distillation), if
   train = val loss partly reflects noisy targets.

Open: history planes on engine data; conv vs attention throughput on Metal; INT8 QAT on
Apple Silicon; no sourced Elo for SE, mish or a moves-left head; all Chessformer-vs-CNN
numbers are at fixed playouts, not fixed time.
