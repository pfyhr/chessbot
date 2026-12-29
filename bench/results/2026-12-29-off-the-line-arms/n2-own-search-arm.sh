#!/bin/zsh
# The off-line arm again with our own search as the teacher: the same 1.3M lines (same seed),
# each labelled by a 50-node PUCT search of warm-A2 (visit shares, root value) instead of Lc0's
# 15x192 net. Then the arm as before: the control's batches with 512 of these on top, its value
# off the game line, and 200 games against the control at 800 nodes.
S=/private/tmp/claude-501/s/584383381768/scratchpad; SNAP=$S/n2/snap
R=$HOME/repos/chessbot; C=$HOME/repos/chessbot-clock; PY=$HOME/repos/chessbot-page/.venv/bin/python
D=$R/runs/lc0-data; OUT=$R/runs/n0; STEPS=${STEPS:-12000}; ONNX=$S/probe/96x8.onnx
NODES=${NODES:-50}; X=$D/store-offline-self$NODES; A=$OUT/self$NODES
log() { print "$(date '+%F %T') $*" >> $OUT/n0.log }
if [[ ! -f $X/DONE ]]; then
  rm -rf $X
  PYTHONPATH=$SNAP/python nice -n 10 $PY $SNAP/bench/offline_shard.py $X $R/runs/mA/A2/gen1.pt $D/store --per-game 5 --nodes $NODES > $S/n2/shard.log 2>&1 \
    || { log "self$NODES shard FAILED: $(tail -2 $S/n2/shard.log | tr '\n' ' ' | cut -c1-300)"; exit 1 }
  touch $X/DONE
fi
log "self$NODES lines: $(tail -1 $S/n2/shard.log | cut -c1-200), $(du -sh $X | cut -f1)"
mkdir -p $A
PYTHONPATH=$SNAP/python nice -n 10 $PY -m chessbot.train_supervised --data $D/store --extra $X --extra-share 0.3333 \
  --batch 1536 --val $D/store-val --out $A --init $R/runs/mA/A2/gen1.pt --lr 1e-4 --warmup 200 --steps $STEPS \
  --value-mix 0.0 --eval-every 2000 --save-every 4000 --seed 0 > $A/train.log 2>&1
grep -q "^stopped: step $STEPS," $A/train.log || { log "self$NODES arm FAILED: $(tail -2 $A/train.log | tr '\n' ' ' | cut -c1-300)"; exit 1 }
cp $A/latest.pt $A/gen1.pt
log "self$NODES arm trained: $(grep 'kind=main' $A/train.log | tail -1 | cut -c1-220)"
PYTHONPATH=$SNAP/python nice -n 10 $PY $SNAP/bench/value_offline.py $D/store-val $A/gen1.pt $ONNX --count 1200 > $A/value_offline.txt 2>&1
log "self$NODES arm off the line: $(grep '^ours ' $A/value_offline.txt)"
E=$S/n1/engine; M=$S/n2/match-self$NODES.raw
( cd $E/cwd && nice -n 10 $HOME/repos/fastchess/fastchess \
    -engine cmd=$E/uci "args=--run $A" option.Generation=1 option.Search=puct option.Leaves=8 nodes=800 name=self$NODES \
    -engine cmd=$E/uci "args=--run $OUT/mix0.0" option.Generation=1 option.Search=puct option.Leaves=8 nodes=800 name=control \
    -rounds 100 -games 2 -concurrency 1 -srand 7301 \
    -openings file=$C/bench/openings-8moves-4000.epd format=epd order=random -log file=/dev/null ) > $M 2>&1
log "self$NODES against control at 800: $(grep -E '^(Games|Elo)' $M | tail -2 | tr '\n' ' '); faults $(grep -ciE 'disconnect|illegal move|stall|loses on time' $M)"
log "N2_DONE"
