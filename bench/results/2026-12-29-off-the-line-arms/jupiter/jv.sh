#!/bin/zsh
# jupiter: the value test for the second own-search round, then the queued matches.
export PATH=/opt/homebrew/bin:$HOME/.cargo/bin:$PATH
T=$HOME/repos/chessbot-n1; PY=$HOME/repos/chessbot/.venv/bin/python; D=$HOME/repos/chessbot/runs/lc0-data; cd $T
for ARM in self50-r2 n1-r6 n1-r10; do A=$T/runs/n0/$ARM
  PATH=$T/bin:$PATH PYTHONPATH=python nice -n 5 $PY bench/value_offline.py $D/store-val $A/gen1.pt nets/96x8.onnx --count 1200 > $A/value_offline.txt 2>&1
  print "$(date "+%F %T") $ARM off the line: $(grep "^ours " $A/value_offline.txt | cut -c1-200)" >> $T/runs/j.log
done
print "$(date "+%F %T") JV_DONE" >> $T/runs/j.log
