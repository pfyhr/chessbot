# Plan: is Lc0's 1858-move policy head worth it for the next, bigger net?

_2026-12-26._ Warm-A2 (6x96) looks capacity-bound: train and val policy loss are equal (2.079 vs
2.069) and 3x the steps on ~3.5x the Lc0 data moved val policy by only 0.06 (still +75 Elo over
warm-A). The next net is bigger (10x128 or 15x192), so the policy head's cost matters again.

**Not a head-shrinking experiment.** The flat head holds 87 % of 6x96's parameters, and every
smaller head lost (`bench/results/2026-09-25-policy-head-round-robin.md`: 8-channel bottleneck
-133 Elo, conv head -125). The 1858 head is different: about 60 % of our 4672 outputs are moves
that can never be legal, so their rows never see a target. 1858 keeps every geometrically possible
move and drops only those. Expected: fewer head FLOPs and parameters, no capacity lost per real move.
That is reasoning, not a measurement.

## Steps

1. **Time split** (`bench/head_cost.py`): one supervised step (forward, sparse loss, backward,
   AdamW) for policy lengths 4672, 1858 and 8 ("no head"), at 6x96 / 10x128 / 15x192 and batch
   1024 / 4096. First on mercury (MPS, eager), then on a rented or borrowed 3090/4090 (CUDA,
   compile+bf16), where the real run would train.
2. **Decision rule:** if the 4672 head is more than about a third of the step on the net we would
   actually train, build the 1858 head and test it. Below that, leave the indexing alone: the
   search, trainer, Lc0 converter and web page all use 4672, and the browser parity gate would
   have to be redone.
3. **If built:** train a 1858-head net and a 4672-head net of the same trunk on the same Lc0 store
   and steps, then a paired fixed-node match (128 nodes, 400+ games) and the lc0 ladder.

Results go in `bench/results/` with the raw rows in `runs/bench/head_cost.jsonl`.
