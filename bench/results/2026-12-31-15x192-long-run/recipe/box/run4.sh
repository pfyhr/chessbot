#!/bin/zsh
# mercury: the recipe test. Sends the 15x192 resume file and the scripts to the held box,
# starts the push of 36 unseen shards from diskdatorn and the three arms, copies logs and
# checkpoints as they appear and releases the box when all is fetched. A failed run leaves
# the box held (the watchdog still ends it).
O=$HOME/repos/chessbot-headbench/runs/rentbench/RTX_5090-n4; S=${0:h}; L=$HOME/repos/chessbot/runs/n4; mkdir -p $L
DD=pontus@diskdatorn
log() { print "$(date '+%F %T') $*" >> $L/fetch.log }
until grep -q "holding instance" $O/log.txt 2>/dev/null && [[ -s $O/ssh.txt ]]; do grep -q "destroyed\|no offer" $O/log.txt 2>/dev/null && { log "no box"; exit 1; }; sleep 20; done
SSH=(${=$(cut -d'#' -f1 $O/ssh.txt)})
PORT=$SSH[(i)-p]; PORT=$SSH[$((PORT+1))]; HOST=${SSH[-1]#root@}
for f in arm.sh chain.sh keep_key.sh; do $SSH[@] "cat > ~/$f; chmod +x ~/$f" < $S/$f; done
$SSH[@] 'cat > ~/order.txt' < $S/order-n4.txt
KEY=$(ssh $DD 'cat ~/.ssh/chessbot_box.pub' < /dev/null)
$SSH[@] "(echo; echo '$KEY') >> ~/.ssh/authorized_keys; nohup ~/keep_key.sh '$KEY' > /dev/null 2>&1 < /dev/null & mkdir -p ~/data/incoming ~/data/store ~/data/val; which rsync > /dev/null || (apt-get install -y -q rsync > /dev/null 2>&1); which rsync" < /dev/null >> $L/fetch.log 2>&1
scp -q $S/push4.sh $S/guard4.sh $S/start4.sh $S/order-n4.txt $DD:/mnt/st3raid/chessbot/
ssh $DD "cd /mnt/st3raid/chessbot && chmod +x push4.sh guard4.sh start4.sh && rm -f pushed4.txt && ./start4.sh $HOST $PORT 200" < /dev/null >> $L/fetch.log 2>&1
for k in 1 2 3; do $SSH[@] 'cat > ~/resume.pt' < $HOME/repos/chessbot/runs/n3/res-15x192/resume.pt && break; sleep 20; done
[[ $($SSH[@] 'stat -c %s ~/resume.pt' < /dev/null) = $(stat -f %z $HOME/repos/chessbot/runs/n3/res-15x192/resume.pt) ]] || { log "resume.pt did not arrive whole; box left held"; exit 2; }
$SSH[@] 'nohup bash -c "~/chain.sh > ~/chain.log 2>&1" > /dev/null 2>&1 < /dev/null &' < /dev/null
log "started push and arms ($HOST $PORT)"
get() { # remote path under ~/runs/n4, size
  mkdir -p $L/${1:h}
  $SSH[@] "cat ~/runs/n4/$1" < /dev/null > $L/$1.part 2>/dev/null && [ $(stat -f %z $L/$1.part) -ge $2 ] && mv $L/$1.part $L/$1
}
while :; do
  ssh $DD 'tail -n 80 /mnt/st3raid/chessbot/push4.log' < /dev/null > $L/push.log.new 2>/dev/null && mv $L/push.log.new $L/push.log
  $SSH[@] 'cd ~/runs/n4 && for f in n4.log */log.jsonl */train.log */branch_*.pt; do [ -f $f ] && echo "$(stat -c %s $f) $f"; done; true' 2>/dev/null > $L/.remote || { sleep 120; continue; }
  while read -r size f; do
    case $f in *.pt) [ -f $L/$f ] && [ $(stat -f %z $L/$f) = $size ] && continue ;; esac
    get $f $size
    case $f in *.pt) log "fetched $f ($size bytes)" ;; esac
  done < $L/.remote
  grep -q N4_FAILED $L/n4.log 2>/dev/null && { log "FETCH_DONE after a failed run; box left held"; exit 2; }
  grep -q N4_DONE $L/n4.log 2>/dev/null && [ $(grep -c '\.pt$' $L/.remote) = $(ls $L/*/branch_*.pt 2>/dev/null | wc -l) ] && break
  grep -q "destroyed" $O/log.txt 2>/dev/null && { log "box gone"; exit 3; }
  sleep 240
done
for a in std low; do
  size=$($SSH[@] "stat -c %s ~/runs/n4/$a/resume.pt" < /dev/null 2>/dev/null)
  [[ -n $size ]] && get $a/resume.pt $size && log "fetched $a/resume.pt ($size bytes)"
done
touch $O/release
log "RUN4_DONE"
