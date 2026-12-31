#!/bin/zsh
# mercury: the 15x192 run fed from diskdatorn, then clock matches on the same box. Starts the
# push there and chain.sh on the held box, copies checkpoints and logs as they appear, fetches
# resume.pt at the end, runs setup.sh and mchain.sh, and releases the box when all is fetched.
# A failed training run leaves the box held (the watchdog still ends it).
O=$HOME/repos/chessbot-headbench/runs/rentbench/RTX_5090-n3; S=${0:h}; L=$HOME/repos/chessbot/runs/n3; N2=$HOME/repos/chessbot/runs/n2
T=$HOME/repos/chessbot-threads; R=$L/clock; mkdir -p $L $R
DD=pontus@diskdatorn
log() { print "$(date '+%F %T') $*" >> $L/fetch.log }
until grep -q "holding instance" $O/log.txt 2>/dev/null && [[ -s $O/ssh.txt ]]; do grep -q "destroyed\|no offer" $O/log.txt 2>/dev/null && { log "no box"; exit 1; }; sleep 20; done
SSH=(${=$(cut -d'#' -f1 $O/ssh.txt)})
PORT=$SSH[(i)-p]; PORT=$SSH[$((PORT+1))]; HOST=${SSH[-1]#root@}
if [[ ${1:-} != resume ]]; then
  for f in train.sh chain.sh clean.sh keep_key.sh setup.sh matches.sh mchain.sh; do $SSH[@] "cat > ~/$f; chmod +x ~/$f" < $S/$f; done
  $SSH[@] 'cat > ~/order.txt' < $S/order-288.txt
  KEY=$(ssh $DD 'cat ~/.ssh/chessbot_box.pub' < /dev/null)
  $SSH[@] "(echo; echo '$KEY') >> ~/.ssh/authorized_keys; nohup ~/keep_key.sh '$KEY' > /dev/null 2>&1 < /dev/null & mkdir -p ~/data/incoming ~/data/store ~/data/val; which rsync > /dev/null || (apt-get install -y -q rsync > /dev/null 2>&1); which rsync" < /dev/null >> $L/fetch.log 2>&1
  scp -q $S/push3.sh $S/guard3.sh $DD:/mnt/st3raid/chessbot/
  ssh $DD "cd /mnt/st3raid/chessbot && rm -f pushed3.txt && (nohup ./push3.sh $HOST $PORT ${BW:-12000} ${CAP:-80} > push3.out 2>&1 < /dev/null & echo \$! > push3.pid; nohup ./guard3.sh \$(cat push3.pid) > guard3.out 2>&1 < /dev/null &)" < /dev/null > /dev/null 2>&1
  $SSH[@] 'export WORKERS=6; nohup bash -c "~/chain.sh > ~/chain.log 2>&1" > /dev/null 2>&1 < /dev/null & nohup ~/clean.sh > /dev/null 2>&1 < /dev/null &' < /dev/null
  log "started push and chain ($HOST $PORT)"
fi
get() { # remote path under ~/runs/n3, size
  mkdir -p $L/${1:h}
  $SSH[@] "cat ~/runs/n3/$1" < /dev/null > $L/$1.part 2>/dev/null && [ $(stat -f %z $L/$1.part) -ge $2 ] && mv $L/$1.part $L/$1
}
while :; do
  ssh $DD 'tail -n 80 /mnt/st3raid/chessbot/push3.log' < /dev/null > $L/push.log.new 2>/dev/null && mv $L/push.log.new $L/push.log
  $SSH[@] 'cd ~/runs/n3 && for f in n3.log */log.jsonl */train.log */branch_*.pt; do [ -f $f ] && echo "$(stat -c %s $f) $f"; done; true' 2>/dev/null > $L/.remote || { sleep 120; continue; }
  while read -r size f; do
    case $f in *.pt) [ -f $L/$f ] && [ $(stat -f %z $L/$f) = $size ] && continue ;; esac
    get $f $size
    case $f in *.pt) log "fetched $f ($size bytes)" ;; esac
  done < $L/.remote
  grep -q N3_FAILED $L/n3.log 2>/dev/null && { log "FETCH_DONE after a failed run; box left held"; exit 2; }
  grep -q N3_DONE $L/n3.log 2>/dev/null && [ $(grep -c '\.pt$' $L/.remote) = $(ls $L/*/branch_*.pt 2>/dev/null | wc -l) ] && break
  grep -q "destroyed" $O/log.txt 2>/dev/null && { log "box gone"; exit 3; }
  sleep 300
done
for k in 1 2 3 4 5; do
  size=$($SSH[@] 'stat -c %s ~/runs/n3/res-15x192/resume.pt' < /dev/null 2>/dev/null)
  [[ -n $size ]] && get res-15x192/resume.pt $size && { log "fetched resume.pt ($size bytes)"; break; }
  sleep 60
done
log "FETCH_DONE"
# Clock matches on the same box.
$SSH[@] 'mkdir -p ~/nets/n2-680 ~/nets/n2-1020 ~/lc0net ~/matches' < /dev/null
for t in 680 1020; do $SSH[@] "cat > ~/nets/n2-$t/gen1.pt" < $N2/res-10x128/branch_${t}M.pt; done
$SSH[@] 'cat > ~/lc0net/net.onnx' < $S/../nets/96x8.onnx
tar czf - -C $T tests | $SSH[@] 'tar xzmf - -C ~/engine'
$SSH[@] 'ls -la ~/nets/*/gen1.pt ~/lc0net/net.onnx' < /dev/null > $R/sent.txt 2>&1
$SSH[@] 'nohup bash -c "~/setup.sh > ~/setup.log 2>&1; ~/mchain.sh > ~/mchain.log 2>&1" > /dev/null 2>&1 < /dev/null &' < /dev/null
log "started the match scripts"
while :; do
  sleep 180
  for f in setup mchain; do $SSH[@] "cat ~/$f.log" < /dev/null > $R/$f.log.new 2>/dev/null && [[ -s $R/$f.log.new ]] && mv $R/$f.log.new $R/$f.log; done
  $SSH[@] 'cd ~/matches 2>/dev/null && tar czf - *.raw matches.log' < /dev/null 2>/dev/null | tar xzf - -C $R 2>/dev/null
  grep -q "CHAIN_DONE\|CHAIN_FAILED" $R/matches.log 2>/dev/null && break
  grep -q "destroyed" $O/log.txt 2>/dev/null && break
done
touch $O/release
log "RUN3_DONE"
