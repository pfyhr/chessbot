#!/bin/bash
# On the box: Vast rewrites authorized_keys now and then. Put the data store's public key back
# when it is gone.   keep_key.sh "ssh-ed25519 AAAA... comment"
K=$1
while :; do
  if ! grep -qF "${K#* }" ~/.ssh/authorized_keys; then (echo; echo "$K") >> ~/.ssh/authorized_keys; echo "$(date '+%F %T') key re-added" >> ~/keep_key.log; fi
  sleep 15
done
