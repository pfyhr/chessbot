#!/bin/bash
P="option.Inference=tensorrt option.Leaves=128"
~/matches.sh pair keep "$P option.KeepTree=true" "$P" 100
~/diag.sh
~/matches.sh pair keep-es "$P option.KeepTree=true option.EarlyStop=133" "$P" 100
~/matches.sh gate keep-es "$P option.KeepTree=true option.EarlyStop=133" 100
echo "$(date "+%F %T") CHAIN_DONE" >> ~/matches/matches.log
