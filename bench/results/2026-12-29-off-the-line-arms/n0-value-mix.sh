#!/bin/zsh
# N0: the value target as a mix of the game result and Lc0's search value, continued from warm-A2.
# Arms differ only in --value-mix: same six shards (20M positions), same seed, same short schedule.
# After each arm: its value against Stockfish on and off the game line (bench/value_offline.py).
# Waits for the call-width stream (pid 1032) so that mercury stays at six processes.
S=/private/tmp/claude-501/s/584383381768/scratchpad; SNAP=$S/n0/snap
R=$HOME/repos/chessbot; PY=$HOME/repos/chessbot-page/.venv/bin/python
D=$R/runs/lc0-data; OUT=$R/runs/n0; STEPS=${STEPS:-12000}; ONNX=$S/probe/96x8.onnx
mkdir -p $OUT
while kill -0 1032 2>/dev/null; do sleep 30; done
train() { # mix steps dir
  mkdir -p $3
  PYTHONPATH=$SNAP/python nice -n 10 $PY -m chessbot.train_supervised --data $D/store --val $D/store-val \
    --out $3 --init $R/runs/mA/A2/gen1.pt --lr 1e-4 --warmup 200 --steps $2 --value-mix $1 \
    --eval-every 2000 --save-every 4000 --seed 0 > $3/train.log 2>&1
  grep -q "^stopped: step $2," $3/train.log
}
print "$(date '+%F %T') smoke" >> $OUT/n0.log
train 0.5 50 $OUT/smoke || { print "$(date '+%F %T') SMOKE FAILED: $(tail -3 $OUT/smoke/train.log | tr '\n' ' ' | cut -c1-300)" >> $OUT/n0.log; exit 1 }
print "$(date '+%F %T') smoke ok: $(grep pos_per_s $OUT/smoke/train.log | tail -1 | cut -c1-200)" >> $OUT/n0.log
for MIX in 0.0 0.5 1.0; do
  A=$OUT/mix$MIX
  if [[ ! -f $A/gen1.pt ]]; then
    train $MIX $STEPS $A || { print "$(date '+%F %T') mix $MIX FAILED" >> $OUT/n0.log; continue }
    cp $A/latest.pt $A/gen1.pt
  fi
  print "$(date '+%F %T') mix $MIX trained: $(grep 'kind=main' $A/train.log | tail -1 | cut -c1-220)" >> $OUT/n0.log
  PYTHONPATH=$SNAP/python nice -n 10 $PY $SNAP/bench/value_offline.py $D/store-val $A/gen1.pt $ONNX --count 1200 > $A/value_offline.txt 2>&1
  print "$(date '+%F %T') mix $MIX off the line: $(grep '^ours ' $A/value_offline.txt)" >> $OUT/n0.log
done
print "$(date '+%F %T') N0_DONE" >> $OUT/n0.log
