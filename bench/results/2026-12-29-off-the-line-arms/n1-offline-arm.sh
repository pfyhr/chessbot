#!/bin/zsh
# N1: the control arm's continuation from warm-A2 (N0, mix 0) with positions next to the games
# added. bench/offline_shard.py leaves each game of the six training shards at five plies by one
# move and has Lc0's 15x192 net (t40-42850) label the position after it. Each step takes the
# control's 1,024 game positions (same seed, so the same ones) and 512 of these on top.
# Then the arm's value against Stockfish on and off the game line, as for the other arms.
S=/private/tmp/claude-501/s/584383381768/scratchpad; SNAP=$S/n1/snap
R=$HOME/repos/chessbot; PY=$HOME/repos/chessbot-page/.venv/bin/python
D=$R/runs/lc0-data; OUT=$R/runs/n0; STEPS=${STEPS:-12000}; ONNX=$S/probe/96x8.onnx
T=$S/n1/t40-42850.onnx; X=$D/store-offline-t40
log() { print "$(date '+%F %T') $*" >> $OUT/n0.log }
if [[ ! -f $X/DONE ]]; then
  rm -rf $X
  PYTHONPATH=$SNAP/python nice -n 10 $PY $SNAP/bench/offline_shard.py $X $T $D/store --per-game 5 > $S/n1/shard.log 2>&1 \
    || { log "offline shard FAILED: $(tail -2 $S/n1/shard.log | tr '\n' ' ' | cut -c1-300)"; exit 1 }
  touch $X/DONE
fi
log "offline lines: $(tail -1 $S/n1/shard.log | cut -c1-200), $(du -sh $X | cut -f1)"
A=$OUT/offline; mkdir -p $A
PYTHONPATH=$SNAP/python nice -n 10 $PY -m chessbot.train_supervised --data $D/store --extra $X --extra-share 0.3333 \
  --batch 1536 --val $D/store-val --out $A --init $R/runs/mA/A2/gen1.pt --lr 1e-4 --warmup 200 --steps $STEPS \
  --value-mix 0.0 --eval-every 2000 --save-every 4000 --seed 0 > $A/train.log 2>&1
grep -q "^stopped: step $STEPS," $A/train.log || { log "offline arm FAILED: $(tail -2 $A/train.log | tr '\n' ' ' | cut -c1-300)"; exit 1 }
cp $A/latest.pt $A/gen1.pt
log "offline arm trained: $(grep 'kind=main' $A/train.log | tail -1 | cut -c1-220)"
PYTHONPATH=$SNAP/python nice -n 10 $PY $SNAP/bench/value_offline.py $D/store-val $A/gen1.pt $ONNX --count 1200 > $A/value_offline.txt 2>&1
log "offline arm off the line: $(grep '^ours ' $A/value_offline.txt)"
log "N1_DONE"
