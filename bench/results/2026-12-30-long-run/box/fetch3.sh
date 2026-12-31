#!/bin/zsh
# mercury: the long run fed from diskdatorn. Starts the push there and chain.sh on the held
# box, copies checkpoints and logs as they appear, releases the box when the run is done and
# everything is fetched.
O=$HOME/repos/chessbot-headbench/runs/rentbench/RTX_5090-n2c; S=${0:h}; L=$HOME/repos/chessbot/runs/n2; mkdir -p $L
DD=pontus@diskdatorn
until grep -q "holding instance" $O/log.txt 2>/dev/null && [[ -s $O/ssh.txt ]]; do grep -q "destroyed\|no offer" $O/log.txt 2>/dev/null && exit 1; sleep 20; done
SSH=(${=$(cut -d'#' -f1 $O/ssh.txt)})
PORT=$SSH[(i)-p]; PORT=$SSH[$((PORT+1))]; HOST=${SSH[-1]#root@}
for f in train.sh chain.sh clean.sh; do $SSH[@] "cat > ~/$f; chmod +x ~/$f" < $S/$f; done
$SSH[@] 'cat > ~/order.txt' < $S/order-288.txt
ssh $DD 'cat ~/.ssh/chessbot_box.pub' < /dev/null | $SSH[@] '(echo; cat) >> ~/.ssh/authorized_keys; mkdir -p ~/data/incoming ~/data/store ~/data/val; which rsync > /dev/null || (apt-get install -y -q rsync > /dev/null 2>&1); which rsync'
scp -q $S/push.sh $S/order-288.txt $DD:/mnt/st3raid/chessbot/
ssh $DD "cd /mnt/st3raid/chessbot && chmod +x push.sh && nohup ./push.sh $HOST $PORT > push.out 2>&1 < /dev/null &" < /dev/null > /dev/null 2>&1 &
$SSH[@] 'export BRANCH=340e6,680e6,1020e6 WORKERS=8; nohup bash -c "~/chain.sh > ~/chain.log 2>&1" > /dev/null 2>&1 < /dev/null & nohup ~/clean.sh > /dev/null 2>&1 < /dev/null &' < /dev/null
print "$(date '+%F %T') started push and chain ($HOST $PORT)" >> $L/fetch.log
while :; do
  ssh $DD 'tail -n 60 /mnt/st3raid/chessbot/push.log' < /dev/null > $L/push.log 2>/dev/null
  $SSH[@] 'cd ~/runs/n2 && for f in n2.log */log.jsonl */train.log */branch_*.pt; do [ -f $f ] && echo "$(stat -c %s $f) $f"; done; true' 2>/dev/null > $L/.remote || { sleep 120; continue; }
  while read -r size f; do
    case $f in *.pt) [ -f $L/$f ] && [ $(stat -f %z $L/$f) = $size ] && continue ;; esac
    mkdir -p $L/${f:h}
    $SSH[@] "cat ~/runs/n2/$f" < /dev/null > $L/$f.part 2>/dev/null && [ $(stat -f %z $L/$f.part) -ge $size ] && mv $L/$f.part $L/$f
    case $f in *.pt) print "$(date '+%F %T') fetched $f ($size bytes)" >> $L/fetch.log ;; esac
  done < $L/.remote
  grep -q N2_DONE $L/n2.log 2>/dev/null && [ $(grep -c '\.pt$' $L/.remote) = $(ls $L/*/branch_*.pt 2>/dev/null | wc -l) ] && { print "$(date '+%F %T') FETCH_DONE" >> $L/fetch.log; break; }
  grep -q N2_FAILED $L/n2.log 2>/dev/null && { print "$(date '+%F %T') FETCH_DONE after a failed run" >> $L/fetch.log; break; }
  sleep 300
done
cp $S/push.sh $S/train.sh $S/chain.sh $S/clean.sh $S/order-288.txt $L/
touch $O/release
