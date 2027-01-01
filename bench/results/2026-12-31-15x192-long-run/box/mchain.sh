#!/bin/bash
# Clock matches after the 15x192 run: 15x192 against 10x128 at equal data (1020M, 680M), and
# 15x192 at 1020M against Lc0's 96x8 net in our engine.
mkdir -p ~/matches
grep -q SETUP_DONE ~/setup.log || { echo "$(date "+%F %T") CHAIN_FAILED setup" >> ~/matches/matches.log; exit 1; }
~/matches.sh 15x192-1020-vs-10x128-1020 n3-1020 n2-1020 100
~/matches.sh 15x192-1020-vs-lc0 n3-1020 lc0 100
~/matches.sh 15x192-680-vs-10x128-680 n3-680 n2-680 100
echo "$(date "+%F %T") CHAIN_DONE" >> ~/matches/matches.log
