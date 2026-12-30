#!/bin/bash
~/matches.sh r10-vs-r6 r10 r6 100
~/matches.sh r15-vs-r10 r15 r10 100
~/matches.sh r15-vs-r6 r15 r6 100
echo "$(date "+%F %T") CHAIN_DONE" >> ~/matches/matches.log
