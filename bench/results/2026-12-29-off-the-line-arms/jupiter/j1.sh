#!/bin/zsh
# jupiter, 2026-12-29: the off-line arm with more of everything. Lines from 12,000 games of each
# of the store's 88 shards (five plies a game, Lc0's 15x192 net as the teacher), then warm-A2
# continued for 36,000 steps on the whole store with 512 lines on top of each 1,024 game positions.
export PATH=/opt/homebrew/bin:$HOME/.cargo/bin:$PATH; ulimit -n 8192
T=$HOME/repos/chessbot-n1; PY=$HOME/repos/chessbot/.venv/bin/python; D=$HOME/repos/chessbot/runs/lc0-data
X=$T/runs/store-offline-t40-88; A=$T/runs/n0/t40-long; L=$T/runs/j.log
log() { print "$(date '+%F %T') $*" >> $L }
cd $T
if [[ ! -f $X/DONE ]]; then
  rm -rf $X
  PYTHONPATH=python nice -n 5 $PY bench/offline_shard.py $X nets/t40-42850.onnx $D/store --per-game 5 --games 12000 --seed 1 > runs/shard-t40-88.log 2>&1 \
    || { log "lines FAILED: $(tail -2 runs/shard-t40-88.log | tr '\n' ' ' | cut -c1-300)"; exit 1 }
  touch $X/DONE
fi
log "lines: $(tail -1 runs/shard-t40-88.log | cut -c1-160), $(du -sh $X | cut -f1)"
mkdir -p $A
PYTHONPATH=python nice -n 5 $PY -m chessbot.train_supervised --data $D/store --extra $X --extra-share 0.3333 \
  --batch 1536 --val $D/store-val --out $A --init runs/mA/A2/gen1.pt --lr 1e-4 --warmup 200 --steps 36000 \
  --value-mix 0.0 --eval-every 4000 --save-every 4000 --seed 0 > $A/train.log 2>&1
grep -q "^stopped: step 36000," $A/train.log || { log "t40-long FAILED: $(tail -2 $A/train.log | tr '\n' ' ' | cut -c1-300)"; exit 1 }
cp $A/latest.pt $A/gen1.pt
log "t40-long trained: $(grep 'kind=main' $A/train.log | tail -1 | cut -c1-220)"
log "J1_DONE"
