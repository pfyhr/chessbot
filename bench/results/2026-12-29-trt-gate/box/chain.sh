#!/bin/bash
~/matches.sh gate trt128 "option.Inference=tensorrt option.Leaves=128"
~/matches.sh gate trtov128 "option.Inference=tensorrt option.Overlap=true option.Leaves=128"
~/matches.sh gate trtov64 "option.Inference=tensorrt option.Overlap=true option.Leaves=64"
echo "$(date "+%F %T") CHAIN_DONE" >> ~/matches/matches.log
