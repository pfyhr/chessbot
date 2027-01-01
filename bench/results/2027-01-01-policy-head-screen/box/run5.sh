#!/bin/zsh
# mercury: the policy-head screening. Puts this branch's trainer on the held box, starts the
# push of the first 92 shards from diskdatorn and the four arms, copies logs and the annealed
# nets as they appear and releases the box when the last one is fetched. A failed run leaves
# the box held (the watchdog still ends it).
O=$HOME/repos/chessbot-headbench/runs/rentbench/RTX_5090-n5; S=${0:h}; L=$HOME/repos/chessbot/runs/n5; mkdir -p $L
T=$HOME/repos/chessbot-lc0fast; DD=pontus@diskdatorn
log() { print "$(date '+%F %T') $*" >> $L/fetch.log }
until grep -q "holding instance" $O/log.txt 2>/dev/null && [[ -s $O/ssh.txt ]]; do grep -q "destroyed\|no offer" $O/log.txt 2>/dev/null && { log "no box"; exit 1; }; sleep 20; done
SSH=(${=$(cut -d'#' -f1 $O/ssh.txt)})
PORT=$SSH[(i)-p]; PORT=$SSH[$((PORT+1))]; HOST=${SSH[-1]#root@}
for f in train.sh chain.sh keep_key.sh; do $SSH[@] "cat > ~/$f; chmod +x ~/$f" < $S/$f; done
$SSH[@] 'cat > ~/order.txt' < $S/order-n5.txt
$SSH[@] 'cat > ~/engine/python/chessbot/train_supervised.py' < $T/python/chessbot/train_supervised.py
$SSH[@] 'cd ~/engine && .venv/bin/python -m chessbot.train_supervised --help' < /dev/null 2>/dev/null | grep -q "mask-illegal" || { log "the box does not run this branch's trainer; box left held"; exit 2; }
KEY=$(ssh $DD 'cat ~/.ssh/chessbot_box.pub' < /dev/null)
$SSH[@] "(echo; echo '$KEY') >> ~/.ssh/authorized_keys; nohup ~/keep_key.sh '$KEY' > /dev/null 2>&1 < /dev/null & mkdir -p ~/data/incoming ~/data/store ~/data/val; which rsync > /dev/null || (apt-get install -y -q rsync > /dev/null 2>&1); which rsync" < /dev/null >> $L/fetch.log 2>&1
scp -q $S/push5.sh $S/guard5.sh $S/start5.sh $S/order-n5.txt $DD:/mnt/st3raid/chessbot/
ssh $DD "cd /mnt/st3raid/chessbot && chmod +x push5.sh guard5.sh start5.sh && rm -f pushed5.txt && ./start5.sh $HOST $PORT 200" < /dev/null >> $L/fetch.log 2>&1
$SSH[@] 'nohup bash -c "~/chain.sh > ~/chain.log 2>&1" > /dev/null 2>&1 < /dev/null &' < /dev/null
log "started push and arms ($HOST $PORT)"
while :; do
  ssh $DD 'tail -n 80 /mnt/st3raid/chessbot/push5.log' < /dev/null > $L/push.log.new 2>/dev/null && mv $L/push.log.new $L/push.log
  $SSH[@] 'cd ~/runs/n5 && for f in n5.log */log.jsonl */train.log */branch_*.pt; do [ -f $f ] && echo "$(stat -c %s $f) $f"; done; true' 2>/dev/null > $L/.remote || { sleep 120; continue; }
  while read -r size f; do
    case $f in *.pt) [ -f $L/$f ] && [ $(stat -f %z $L/$f) = $size ] && continue ;; esac
    mkdir -p $L/${f:h}
    $SSH[@] "cat ~/runs/n5/$f" < /dev/null > $L/$f.part 2>/dev/null && [ $(stat -f %z $L/$f.part) -ge $size ] && mv $L/$f.part $L/$f
    case $f in *.pt) [ -f $L/$f ] && log "fetched $f ($size bytes)" ;; esac
  done < $L/.remote
  grep -q N5_FAILED $L/n5.log 2>/dev/null && { log "FETCH_DONE after a failed run; box left held"; exit 2; }
  grep -q N5_DONE $L/n5.log 2>/dev/null && [ $(grep -c '\.pt$' $L/.remote) = $(ls $L/*/branch_*.pt 2>/dev/null | wc -l) ] && break
  grep -q "destroyed" $O/log.txt 2>/dev/null && { log "box gone"; exit 3; }
  sleep 240
done
touch $O/release
log "RUN5_DONE"
