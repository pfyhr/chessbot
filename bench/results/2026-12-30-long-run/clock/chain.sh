#!/bin/bash
grep -q SETUP_DONE ~/setup.log || { echo "$(date "+%F %T") CHAIN_FAILED setup" >> ~/matches/matches.log; exit 1; }
~/matches.sh 1020-vs-340 n2-1020 n2-340 100
~/matches.sh 1020-vs-lc0 n2-1020 lc0 100
~/matches.sh 680-vs-340 n2-680 n2-340 100
echo "$(date "+%F %T") CHAIN_DONE" >> ~/matches/matches.log
