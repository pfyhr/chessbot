#!/bin/zsh
# jupiter: matches one after another on the CPU cores, each waiting for the one before.
# jchain.sh "A B SEED" ["A B SEED" ...]   (jmatch.sh arguments; a net not trained yet is waited for)
T=$HOME/repos/chessbot-n1
for m in "$@"; do
  a=(${=m})
  while pgrep -f "jmatch.sh " > /dev/null; do sleep 60; done
  until [[ -f $T/runs/n0/$a[1]/gen1.pt && -f $T/runs/n0/$a[2]/gen1.pt ]]; do sleep 120; done
  $T/jmatch.sh $a[1] $a[2] $a[3] 100 800 9
done
print "$(date "+%F %T") JCHAIN_DONE" >> $T/runs/j.log
