#!/bin/zsh
# mercury: keep the shard push alive. Every three minutes: read the box's buffer; start
# diskdatorn's push again if it is reachable and not pushing (after a reboot or a failed
# push); stop with an alert when fewer than 40 shards wait while some are still unsent, so
# the standby push on jupiter can be started by hand. Ends when nothing is left to send.
O=$HOME/repos/chessbot-headbench/runs/rentbench/RTX_5090-n3; L=$HOME/repos/chessbot/runs/n3
SSH=(${=$(cut -d'#' -f1 $O/ssh.txt)}); PORT=$SSH[(i)-p]; PORT=$SSH[$((PORT+1))]; HOST=${SSH[-1]#root@}
log() { print "$(date '+%F %T') $*" >> $L/keeper.log }
log "start"; last=""
while :; do
  st=($($SSH[@] '~/state.sh' < /dev/null 2>/dev/null))
  if [[ ${#st} = 3 ]]; then
    [[ "$st" != "$last" ]] && { log "box: $st[1] waiting, $st[2] unsent"; last="$st" }
    [[ $st[3] = 1 || $st[2] = 0 ]] && { log "KEEPER_DONE nothing left to send"; exit 0 }
    [[ $st[1] -lt 40 ]] && { log "ALERT only $st[1] shards wait, $st[2] unsent"; exit 4 }
  fi
  grep -q "destroyed" $O/log.txt 2>/dev/null && { log "box gone"; exit 3 }
  if [[ ! -e $L/failover ]]; then
    r=$(ssh -o ConnectTimeout=10 -o BatchMode=yes pontus@diskdatorn "/mnt/st3raid/chessbot/start3.sh $HOST $PORT 140" < /dev/null 2>/dev/null)
    [[ "$r" = started* ]] && log "diskdatorn push restarted ($r)"
  fi
  sleep 180
done
