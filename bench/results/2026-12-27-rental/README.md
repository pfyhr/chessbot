# Rented GPUs: supervised training throughput per dollar

2026-12-27, `bench/rent_bench.sh` on Vast.ai, one cheapest verified offer per card
(reliability > 0.98, CUDA >= 12.8, China excluded, boxes with < 5 Mbps egress to Sweden
rejected), torch 2.14.1+cu132. `bench/supervised_throughput.py` on one test80 shard: GPU step
(unpack, forward, loss, backward, AdamW) on a reused batch. Best mode, which was
compile+bf16 at batch 4096 everywhere. One host per card, so host variation is unmeasured.

| card | host | $/h | 6x96 pos/s | 10x128 | 15x192 | M pos per $ (6x96 / 10x128 / 15x192) |
|---|---|---:|---:|---:|---:|---|
| RTX 5090 | South Korea | 0.446 | 202.5k | 105.4k | 32.1k | **1635 / 851 / 259** |
| RTX 4090 | Spain | 0.363 | 121.3k | 49.2k | 20.5k | 1203 / 488 / 203 |
| H100 SXM | Latvia | 2.335 | 222.9k | 110.0k | 40.5k | 344 / 170 / 62 |
| A100 SXM4 80 GB | Wyoming | 0.987 | (33k) | (16.8k) | (6.3k) | invalid, see below |
| RTX 3090 (aida, 2026-11-15) | - | - | 101.4k | 58.2k | 19.4k | - |

- **The 5090 is the card**: within 10 % of the H100 at 6x96 and 10x128, at a fifth of
  the price, so 4-5x more positions per dollar. The H100 pulls ahead only at 15x192
  (+26 %), still at 4x the price.
- The A100 host was faulty: even fp32 eager ran at a third of the 4090's rate, which no
  healthy A100 does. Not a measurement of the card; re-test on another host if needed.
- Sampler (one CPU core): 142-286k pos/s, ahead of every GPU rate except the H100's and
  5090's at 6x96, where the trainer needs two sampler workers.
- One pass over 1.6B positions on a 5090: 6x96 ~2.2 h (~$1.0), 10x128 ~4.2 h (~$1.9),
  15x192 ~14 h (~$6.2).
- Policy head on CUDA (`*-head_cost.txt`, batch 4096): 7-13 % of a step at 6x96, 4-7 %
  at 10x128, 1-3 % at 15x192. Same conclusion as on MPS: the 1858 head is not worth it.
- Self-play (`generation_profile.py`, bf16, defaults without CUDA graphs or the packed
  bridge, so not comparable with the 201k evals/s 3090 figure): 5090 46.8k, H100 32.8k,
  A100 23.4k, 4090 15.6k pos/s.
- Egress to Sweden varied 2-83 Mbps; China hosts gave ~0 and dropped ssh.

Total spent including the failed first attempts: $1.73 (Vast credit 25.20 -> 23.47).
