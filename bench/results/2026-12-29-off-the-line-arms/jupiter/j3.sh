#!/bin/zsh
# jupiter, 2026-12-29: three controls of the off-line arm (runs/n0/offline on mercury: 1.3M
# positions one move off the games of the six training shards, labelled by Lc0's 15x192 net,
# 512 of them on top of each 1,024 game positions, 12,000 steps from warm-A2). Each control
# changes one thing and keeps the games, the plies, the seed and the schedule:
#   t40-online   the game's own move at those plies: the teacher's labels, on the game line
#   t40-policy   off the line, the teacher's policy, the value target from warm-A2's bare net
#   t40-value    off the line, the teacher's value, the policy target from warm-A2's bare net
# j3.sh ARM [ARM ...] runs them one after another.
export PATH=/opt/homebrew/bin:$HOME/.cargo/bin:$PATH; ulimit -n 8192
T=$HOME/repos/chessbot-n1; PY=$HOME/repos/chessbot/.venv/bin/python; D=$HOME/repos/chessbot/runs/lc0-data
L=$T/runs/j.log; D6=$T/runs/store6
log() { print "$(date '+%F %T') $*" >> $L }
cd $T
if [[ ! -d $D6 ]]; then
  mkdir -p $D6
  for s in 20250102-1717 20250214-0417 20250323-1817 20250426-1217 20250804-2117 20250819-0817; do
    ln -s $D/store/training-run1-test80-$s $D6/
  done
fi
for ARM in "$@"; do
  case $ARM in
    t40-online) HOW=(--stay) ;;
    t40-policy) HOW=(--own runs/mA/A2/gen1.pt --own-head value) ;;
    t40-value)  HOW=(--own runs/mA/A2/gen1.pt --own-head policy) ;;
    *) log "j3: no arm called $ARM"; continue ;;
  esac
  X=$T/runs/store-$ARM; A=$T/runs/n0/$ARM
  if [[ ! -f $X/DONE ]]; then
    rm -rf $X
    PYTHONPATH=python nice -n 5 $PY bench/offline_shard.py $X nets/t40-42850.onnx $D6 --per-game 5 $HOW > runs/shard-$ARM.log 2>&1 \
      || { log "$ARM lines FAILED: $(tail -2 runs/shard-$ARM.log | tr '\n' ' ' | cut -c1-300)"; continue }
    touch $X/DONE
  fi
  log "$ARM lines: $(tail -1 runs/shard-$ARM.log | cut -c1-260), $(du -sh $X | cut -f1)"
  mkdir -p $A
  PYTHONPATH=python nice -n 5 $PY -m chessbot.train_supervised --data $D6 --extra $X --extra-share 0.3333 \
    --batch 1536 --val $D/store-val --out $A --init runs/mA/A2/gen1.pt --lr 1e-4 --warmup 200 --steps 12000 \
    --value-mix 0.0 --eval-every 4000 --save-every 4000 --seed 0 > $A/train.log 2>&1
  grep -q "^stopped: step 12000," $A/train.log || { log "$ARM FAILED: $(tail -2 $A/train.log | tr '\n' ' ' | cut -c1-300)"; continue }
  cp $A/latest.pt $A/gen1.pt
  log "$ARM trained: $(grep 'kind=main' $A/train.log | tail -1 | cut -c1-220)"
  # The value against Stockfish 19 (mercury's binary, in bin/) on the game line and off it.
  PATH=$T/bin:$PATH PYTHONPATH=python nice -n 5 $PY bench/value_offline.py $D/store-val $A/gen1.pt nets/96x8.onnx --count 1200 > $A/value_offline.txt 2>&1
  log "$ARM off the line: $(grep '^ours ' $A/value_offline.txt | cut -c1-200)"
done
log "J3_DONE $*"
