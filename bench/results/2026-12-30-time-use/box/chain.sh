#!/bin/bash
P="option.Inference=tensorrt option.Leaves=128 option.KeepTree=true"
~/matches.sh pair es-on-keep "$P option.EarlyStop=133" "$P" 100
~/diag.sh
~/matches.sh gate keep-es "$P option.EarlyStop=133" 100
~/matches.sh gate keep "$P" 100
echo "$(date "+%F %T") CHAIN_DONE" >> ~/matches/matches.log
