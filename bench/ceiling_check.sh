#!/bin/zsh
# Ceiling check (docs/efficiency-plan.md, P0a): on one rented RTX 5090 box, Lc0 with
# its own published nets against Stockfish 19 at one thread and at all cores.
# Says whether beating Stockfish from this hardware is reachable by anyone, and
# which net size sits at parity.
#
#   bench/ceiling_check.sh up      rent a whole-host 5090 box, start the kill timer
#   bench/ceiling_check.sh setup   build lc0, Stockfish 19, fastchess; fetch nets and book
#   bench/ceiling_check.sh run     start the matches on the box (nohup)
#   bench/ceiling_check.sh pull    copy the results so far to runs/ceiling/out
#   bench/ceiling_check.sh watch   pull every 10 min; destroy the box when it is done
#   bench/ceiling_check.sh down    destroy the box
#
# The box is destroyed by a detached timer after MAXH hours whatever happens.
set -u
R=$(cd "$(dirname "$0")/.." && pwd); S=$R/runs/ceiling; mkdir -p $S/out
MAXH=${MAXH:-14}
IMAGE=nvidia/cuda:12.9.2-cudnn-devel-ubuntu24.04
SSHOPTS=(-o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=30)
say () { print "== $(date '+%F %T') $*" | tee -a $S/log.txt; }
load () { [ -s $S/instance ] || { print "no instance; run: $0 up"; exit 1; }; read ID HOST PORT < $S/instance; SSH=(ssh -p $PORT $SSHOPTS root@$HOST); }
exists () { vastai show instances --raw 2>/dev/null | python3 -c "import sys,json; sys.exit(0 if any(str(i['id'])=='$1' for i in json.load(sys.stdin)) else 1)"; }
destroy () {
  for k in 1 2 3 4 5; do
    vastai destroy instance -y $1 >/dev/null 2>&1; sleep 5
    exists $1 || { say "destroyed instance $1"; rm -f $S/instance; return 0; }
  done
  say "WARNING: instance $1 may still be running"; return 1
}

case ${1:-} in
up)
  [ -s $S/instance ] && { print "instance already recorded: $(cat $S/instance)"; exit 1; }
  # A whole host (every core ours), so no other tenant shares the CPU with the match.
  Q='gpu_name="RTX 5090" num_gpus=1 rentable=true verified=true reliability>0.98 cuda_max_good>=12.9 inet_up>=100 inet_down>=200 disk_space>=40 cpu_cores_effective>=16 geolocation notin [CN]'
  BAD=""
  for TRY in 1 2 3; do
    OFFER=$(vastai search offers "$Q" -o dph_total --raw 2>/dev/null | python3 -c "
import sys,json
o=[x for x in json.load(sys.stdin) if x['cpu_cores_effective']==x['cpu_cores'] and str(x['id']) not in sys.argv[1].split()]
x=o[0]; print(x['id'], round(x['dph_total'],3), x['geolocation'].replace(' ',''), int(x['cpu_cores']), x['cpu_name'].replace(' ','_'), round(x['cpu_ram']/1024), round(x['inet_up']))" "$BAD")
    [ -z "$OFFER" ] && { say "no offer"; exit 1; }
    say "offer: $OFFER  (id \$/h location threads cpu GB-RAM up-Mbps)"; print "$OFFER" > $S/offer.txt
    OID=${OFFER%% *}
    ID=$(vastai create instance $OID --image $IMAGE --disk 40 --ssh --direct --raw 2>&1 | python3 -c "import sys,json; print(json.load(sys.stdin)['new_contract'])" 2>/dev/null)
    [ -z "$ID" ] && { say "create failed on $OID"; BAD="$BAD $OID"; continue; }
    say "instance $ID; kill timer $MAXH h"
    nohup zsh -c "sleep $((MAXH*3600)); vastai destroy instance -y $ID; sleep 20; vastai destroy instance -y $ID" >/dev/null 2>&1 &
    print $! > $S/killtimer.pid; disown
    HOST=""; PORT=""; ST=""
    for i in {1..60}; do
      read ST HOST PORT <<< $(vastai show instance $ID --raw 2>/dev/null | python3 -c "
import sys,json
d=json.load(sys.stdin); p=(d.get('ports') or {}).get('22/tcp')
print(d.get('actual_status'), d.get('public_ipaddr') if p else d.get('ssh_host'), p[0]['HostPort'] if p else d.get('ssh_port'))" 2>/dev/null)
      if [ "$ST" = "running" ] && ssh -p $PORT $SSHOPTS root@$HOST true 2>/dev/null; then break; fi
      ST=""; sleep 15
    done
    if [ -n "$ST" ]; then print "$ID $HOST $PORT" > $S/instance; say "up: $HOST:$PORT"; exit 0; fi
    say "instance $ID did not come up; destroying"; destroy $ID; kill $(cat $S/killtimer.pid) 2>/dev/null; BAD="$BAD $OID"
  done
  exit 1 ;;
setup)
  load
  $SSH[@] 'bash -s' 2>&1 <<'REMOTE' | tee $S/setup.txt
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git build-essential ninja-build meson pkg-config zlib1g-dev curl unzip python3 >/dev/null
mkdir -p ~/ceiling/nets && cd ~
[ -x lc0/build/release/lc0 ] || { rm -rf lc0; git clone -q -b v0.32.1 --depth 1 --recurse-submodules --shallow-submodules https://github.com/LeelaChessZero/lc0.git && (cd lc0 && ./build.sh -Dgtest=false 2>&1 | tail -4); }
[ -x Stockfish/src/stockfish ] || { rm -rf Stockfish; git clone -q -b sf_19 --depth 1 https://github.com/official-stockfish/Stockfish.git && (cd Stockfish/src && (make -j$(nproc) profile-build >/dev/null 2>&1 || make -j$(nproc) profile-build ARCH=x86-64-avx2 >/dev/null 2>&1)); }
[ -x fastchess/fastchess ] || { rm -rf fastchess; git clone -q -b v1.8.2-alpha --depth 1 https://github.com/Disservin/fastchess.git && (cd fastchess && make -j$(nproc) >/dev/null 2>&1); }
cd ~/ceiling
get () { [ -s nets/$1.pb.gz ] || curl -sfL -o nets/$1.pb.gz https://storage.lczero.org/files/$2; }
get bt4    networks-contrib/BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz
get t3-512 networks-contrib/big-transformers/t3-512x15x16h-distill2-swa-03477500.pb.gz
get t1-256 networks-contrib/t1-256x10-distilled-swa-2432500.pb.gz
[ -s UHO_Lichess_4852_v1.epd ] || { curl -sfL -o uho.zip https://github.com/official-stockfish/books/raw/master/UHO_Lichess_4852_v1.epd.zip && unzip -q -o uho.zip && rm uho.zip; }
echo "--- box"; lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core'; free -g | awk '/Mem:/{print $2" GB RAM"}'; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "--- built"; ls -la ~/lc0/build/release/lc0 ~/Stockfish/src/stockfish ~/fastchess/fastchess | awk '{print $5, $9}'; ls -la nets; wc -l UHO_Lichess_4852_v1.epd
echo "--- versions"; ~/lc0/build/release/lc0 --version 2>&1 | grep -v '^ *$' | tail -1; echo uci | ~/Stockfish/src/stockfish | grep -m1 'id name'; ~/fastchess/fastchess --version | head -1
REMOTE
  ;;
run)
  load
  $SSH[@] 'cat > ~/ceiling/ceiling_remote.sh && chmod +x ~/ceiling/ceiling_remote.sh' < $R/bench/ceiling_remote.sh
  # setsid -f and ssh -n: with a plain "nohup ... &" this ssh never returns.
  $SSH[@] -n "cd ~/ceiling && ROUNDS=${ROUNDS:-50} LONGROUNDS=${LONGROUNDS:-30} setsid -f nohup ./ceiling_remote.sh > run.log 2>&1 < /dev/null; sleep 1; pgrep -f ceiling_remote.sh | head -1"
  say "matches started" ;;
pull)
  load
  $SSH[@] 'cd ~/ceiling && tar czf - out run.log 2>/dev/null' | tar xzf - -C $S && cat $S/out/summary.log 2>/dev/null ;;
watch)
  load
  while true; do
    $SSH[@] 'cd ~/ceiling && tar czf - out run.log 2>/dev/null' 2>/dev/null | tar xzf - -C $S 2>/dev/null
    grep -q ALLDONE $S/out/summary.log 2>/dev/null && { say "matches done"; destroy $ID; kill $(cat $S/killtimer.pid) 2>/dev/null; exit 0; }
    exists $ID || { say "instance $ID is gone"; exit 1; }
    sleep 600
  done ;;
down)
  load; destroy $ID; kill $(cat $S/killtimer.pid) 2>/dev/null ;;
*) print "usage: $0 up|setup|run|pull|watch|down"; exit 1 ;;
esac
