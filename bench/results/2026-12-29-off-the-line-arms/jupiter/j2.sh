#!/bin/zsh
# jupiter, 2026-12-29: a second round of our own search as the teacher. Round one (mercury,
# runs/n0/self50) labelled 1.3M positions off the games with a 50-node search of warm-A2 and
# trained on them. Here its net labels new positions (3,000 games from each of the 88 shards,
# another seed) with its own 50-node search, and training continues from it for 12,000 steps
# on the whole store with 512 of these on top of each 1,024 game positions.
export PATH=/opt/homebrew/bin:$HOME/.cargo/bin:$PATH; ulimit -n 8192
T=$HOME/repos/chessbot-n1; PY=$HOME/repos/chessbot/.venv/bin/python; D=$HOME/repos/chessbot/runs/lc0-data
X=$T/runs/store-offline-self50-r2; A=$T/runs/n0/self50-r2; L=$T/runs/j.log
log() { print "$(date '+%F %T') $*" >> $L }
cd $T
if [[ ! -f $X/DONE ]]; then
  rm -rf $X
  PYTHONPATH=python nice -n 5 $PY bench/offline_shard.py $X runs/n0/self50-gen1.pt $D/store --per-game 5 --games 3000 --seed 2 --nodes 50 > runs/shard-self50-r2.log 2>&1 \
    || { log "r2 lines FAILED: $(tail -2 runs/shard-self50-r2.log | tr '\n' ' ' | cut -c1-300)"; exit 1 }
  touch $X/DONE
fi
log "r2 lines: $(tail -1 runs/shard-self50-r2.log | cut -c1-200), $(du -sh $X | cut -f1)"
mkdir -p $A
PYTHONPATH=python nice -n 5 $PY -m chessbot.train_supervised --data $D/store --extra $X --extra-share 0.3333 \
  --batch 1536 --val $D/store-val --out $A --init runs/n0/self50-gen1.pt --lr 1e-4 --warmup 200 --steps 12000 \
  --value-mix 0.0 --eval-every 4000 --save-every 4000 --seed 0 > $A/train.log 2>&1
grep -q "^stopped: step 12000," $A/train.log || { log "self50-r2 FAILED: $(tail -2 $A/train.log | tr '\n' ' ' | cut -c1-300)"; exit 1 }
cp $A/latest.pt $A/gen1.pt
log "self50-r2 trained: $(grep 'kind=main' $A/train.log | tail -1 | cut -c1-220)"
log "J2_DONE"
