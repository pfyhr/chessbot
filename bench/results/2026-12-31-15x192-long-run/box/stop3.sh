#!/bin/bash
# diskdatorn: end the push3.sh copies and their transfers (their guard ends by itself).
for p in $(pgrep -f "push3.s[h]"); do kill $p 2>/dev/null; done; sleep 1
for p in $(pgrep -f "rsyn[c] -a --bwlimit=[0-9]* -e ssh -p"); do kill $p 2>/dev/null; done
sleep 2; pgrep -f "push3.s[h]|rsyn[c] -a --bwlimit" | wc -l
