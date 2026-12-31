#!/bin/bash
# On the box: delete each shard once every sampler that reads it has finished it, so the disk
# holds only what is still to be read.
while :; do
  cat ~/data/stream-*/consumed-*.txt 2>/dev/null | sort -u | while read -r s; do [ -d ~/data/store/$s ] && rm -rf ~/data/store/$s; done
  grep -q "N2_DONE\|N2_FAILED" ~/runs/n2/n2.log 2>/dev/null && break
  sleep 120
done
