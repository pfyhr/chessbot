#!/bin/zsh
# One more arm after N0: the same continuation from warm-A2 with early test79 games mixed in.
# The early games come from saturn (first two weeks of that run, converted there). Shards are drawn
# by their number of games, so about a third of the games are early ones. Value target: the game result.
S=/private/tmp/claude-501/s/584383381768/scratchpad; SNAP=$S/n0/snap
R=$HOME/repos/chessbot; PY=$HOME/repos/chessbot-page/.venv/bin/python
D=$R/runs/lc0-data; OUT=$R/runs/n0; STEPS=${STEPS:-12000}; ONNX=$S/probe/96x8.onnx
until ssh -o BatchMode=yes -o ConnectTimeout=10 saturn 'grep -q EARLY_DONE ~/repos/chessbot-tools/early79/log' 2>/dev/null; do sleep 300; done
mkdir -p $D/store-early79
rsync -a saturn:repos/chessbot-tools/early79/store/ $D/store-early79/ || { print "$(date '+%F %T') early: rsync failed" >> $OUT/n0.log; exit 1 }
print "$(date '+%F %T') early data here: $(ls $D/store-early79 | wc -l | tr -d ' ') shards, $(du -sh $D/store-early79 | cut -f1)" >> $OUT/n0.log
while kill -0 14044 2>/dev/null; do sleep 60; done
A=$OUT/early; mkdir -p $A
PYTHONPATH=$SNAP/python nice -n 10 $PY -m chessbot.train_supervised --data $D/store $D/store-early79 --val $D/store-val \
  --out $A --init $R/runs/mA/A2/gen1.pt --lr 1e-4 --warmup 200 --steps $STEPS --value-mix 0.0 \
  --eval-every 2000 --save-every 4000 --seed 0 > $A/train.log 2>&1
grep -q "^stopped: step $STEPS," $A/train.log || { print "$(date '+%F %T') early arm FAILED" >> $OUT/n0.log; exit 1 }
cp $A/latest.pt $A/gen1.pt
print "$(date '+%F %T') early arm trained: $(grep 'kind=main' $A/train.log | tail -1 | cut -c1-220)" >> $OUT/n0.log
PYTHONPATH=$SNAP/python nice -n 10 $PY $SNAP/bench/value_offline.py $D/store-val $A/gen1.pt $ONNX --count 1200 > $A/value_offline.txt 2>&1
print "$(date '+%F %T') early arm off the line: $(grep '^ours ' $A/value_offline.txt)" >> $OUT/n0.log
print "$(date '+%F %T') EARLY_ARM_DONE" >> $OUT/n0.log
