#!/bin/zsh
# mercury: wait for the held box, send the three checkpoints of the long run and Lc0's net,
# run setup.sh and chain.sh there, copy results as they come, release the box at the end.
O=$HOME/repos/chessbot-headbench/runs/rentbench/RTX_5090-n2k; S=${0:h}; N=$HOME/repos/chessbot/runs/n2
T=$HOME/repos/chessbot-threads; R=$N/clock; mkdir -p $R
until grep -q "holding instance" $O/log.txt 2>/dev/null && [[ -s $O/ssh.txt ]]; do grep -q "destroyed\|no offer" $O/log.txt 2>/dev/null && { print "$(date '+%F %T') no box" >> $R/drive.log; exit 1; }; sleep 20; done
SSH=(${=$(cut -d'#' -f1 $O/ssh.txt)})
$SSH[@] 'mkdir -p ~/nets/n2-340 ~/nets/n2-680 ~/nets/n2-1020 ~/lc0net ~/matches' < /dev/null
for t in 340 680 1020; do $SSH[@] "cat > ~/nets/n2-$t/gen1.pt" < $N/res-10x128/branch_${t}M.pt; done
$SSH[@] 'cat > ~/lc0net/net.onnx' < $S/../nets/96x8.onnx
tar czf - -C $T tests | $SSH[@] 'tar xzmf - -C ~/engine'
for f in setup.sh matches.sh chain.sh; do $SSH[@] "cat > ~/$f; chmod +x ~/$f" < $S/$f; done
$SSH[@] 'ls -la ~/nets/*/gen1.pt ~/lc0net/net.onnx' < /dev/null > $R/sent.txt 2>&1
$SSH[@] 'nohup bash -c "~/setup.sh > ~/setup.log 2>&1; ~/chain.sh > ~/chain.log 2>&1" > /dev/null 2>&1 < /dev/null &' < /dev/null
print "$(date '+%F %T') started the box scripts" >> $R/drive.log
while :; do
  sleep 180
  for f in setup chain; do $SSH[@] "cat ~/$f.log" < /dev/null > $R/$f.log.new 2>/dev/null && [[ -s $R/$f.log.new ]] && mv $R/$f.log.new $R/$f.log; done
  $SSH[@] 'cd ~/matches 2>/dev/null && tar czf - *.raw matches.log' < /dev/null 2>/dev/null | tar xzf - -C $R 2>/dev/null
  grep -q "CHAIN_DONE\|CHAIN_FAILED" $R/matches.log 2>/dev/null && break
  grep -q "destroyed" $O/log.txt 2>/dev/null && break
done
cp $S/setup.sh $S/matches.sh $S/chain.sh $R/
touch $O/release
print "$(date '+%F %T') DRIVE_DONE" >> $R/drive.log
