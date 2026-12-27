# The policy head is a small part of a training step: 1858 is not worth it here

2026-12-27, mercury (M1 Pro, 16 GB), MPS eager, torch 2.16.0. `bench/head_cost.py`:
one supervised step (forward, sparse policy + WDL loss, backward, AdamW) on
synthetic batches, 30 timed steps after 8 warm-up. Raw rows: `runs/bench/head_cost.jsonl`.

| net | batch | 4672 ms | 1858 ms | no head ms | head share | 1858 saves |
|---|---:|---:|---:|---:|---:|---:|
| 6x96 | 1024 | 195.5 | 183.0 | 174.7 | 11 % | 6 % |
| 6x96 | 4096 | 749.7 | 708.9 | 680.7 | 9 % | 5 % |
| 10x128 | 1024 | 450.7 | 439.0 | 430.3 | 5 % | 3 % |
| 10x128 | 4096 | 1769.4 | 1729.3 | 1700.2 | 4 % | 2 % |
| 15x192 | 1024 | 1254.0 | 1241.2 | 1232.6 | 2 % | 1 % |

15x192 at batch 4096 is left out: it did not fit in 16 GB and swapped (84 s a step).
The model export for the page ran on the same machine during the first rows, so the
6x96 numbers may be slightly noisy; the conclusion does not depend on them.

## Decision

The plan's threshold (`docs/plan-policy-head-1858.md`) was a head share above about a
third of the step on the net we would train. It is 4-5 % at 10x128 and 2 % at 15x192,
so the 1858 head is **not** worth the rewrite of the search, trainer, importer and web
parity gate. The head holds most of the parameters (9.57M of 10.99M at 6x96) but little
of the time: the step is dominated by the convolutional trunk.

Open: a 3090 could differ, since its tensor cores speed up the convolutions far more
than the dense head. Re-run `bench/head_cost.py --device cuda` there before the big run.
