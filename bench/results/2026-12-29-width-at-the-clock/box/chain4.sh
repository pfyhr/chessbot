#!/bin/bash
# Direct A/B at the gate's clock, 200 games each, Lc0's net in both sides.
until grep -q "nodes_n40k-ov256:" ~/matches/matches.log; do sleep 15; done
P="option.Inference=tensorrt option.Leaves=128"
~/matches.sh pair es133 "$P option.EarlyStop=133" "$P" 100
~/nodes.sh lc0 40k-16k 40000 16000
~/matches.sh pair ov256 "option.Inference=tensorrt option.Overlap=true option.Leaves=256" "$P" 100
~/matches.sh pair p256 "option.Inference=tensorrt option.Leaves=256" "$P" 100
echo "$(date "+%F %T") CHAIN4_DONE" >> ~/matches/matches.log
