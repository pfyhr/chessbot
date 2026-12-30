#!/bin/bash
# The fixed level walk at the clock: two settings against the best one-thread setting, then the
# gate with the better of the two if it won its match.
grep -q SETUP_DONE ~/setup.log || { mkdir -p ~/matches; echo "$(date "+%F %T") CHAIN_DONE (setup failed)" >> ~/matches/matches.log; exit 1; }
P="option.Inference=tensorrt option.KeepTree=true option.EarlyStop=133"
A="$P option.Leaves=256 option.Overlap=true option.TreeThreads=3 option.Collisions=12"
B="$P option.Leaves=128 option.Overlap=true option.TreeThreads=3"
~/matches.sh pair ov256-t3-c12 "$A" "$P option.Leaves=128" 100
~/matches.sh pair ov128-t3 "$B" "$P option.Leaves=128" 100
elo() { grep "pair_$1:" ~/matches/matches.log | sed -E 's/.*Elo: (-?[0-9.]+).*/\1/'; }
ea=$(elo ov256-t3-c12); eb=$(elo ov128-t3)
best=$(python3 -c "a,b=float('${ea:-nan}'),float('${eb:-nan}'); print('none' if not max(a,b)>0 else ('ov256-t3-c12' if a>=b else 'ov128-t3'))")
echo "$(date "+%F %T") best of the two: $best (ov256-t3-c12 $ea, ov128-t3 $eb)" >> ~/matches/matches.log
[ "$best" = ov256-t3-c12 ] && ~/matches.sh gate ov256-t3-c12 "$A" 100
[ "$best" = ov128-t3 ] && ~/matches.sh gate ov128-t3 "$B" 100
echo "$(date "+%F %T") CHAIN_DONE" >> ~/matches/matches.log
