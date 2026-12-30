#!/bin/bash
~/matches.sh gate trtov256 "option.Inference=tensorrt option.Overlap=true option.Leaves=256"
echo "$(date "+%F %T") CHAIN_DONE" >> ~/matches/matches.log
