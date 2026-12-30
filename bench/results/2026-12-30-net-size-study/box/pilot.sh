#!/bin/bash
# Short runs on the first shards to pick a learning rate: 8M positions at a constant rate, then a
# copy annealed over 0.8M more. One line a run in ~/runs/n1/pilot.log.
run() { # trunk blocks channels lr
  n=pilot-$1-$2x$3-$4
  BRANCH=8e6 EVERY=250 WARMUP=${WARMUP:-250} ~/train.sh $n $1 $2 $3 $4
  echo "$n: $(grep -h '"kind": "branch"' ~/runs/n1/$n/log.jsonl | tail -1 | cut -c1-300)" >> ~/runs/n1/pilot.log
}
for lr in 1e-3 2e-3 4e-3; do run res 6 96 $lr; done
for lr in 5e-4 1e-3 2e-3; do run attn 10 256 $lr; done
echo PILOT_DONE >> ~/runs/n1/pilot.log
