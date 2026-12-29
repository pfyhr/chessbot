#!/bin/zsh
# Rent one Vast box, run the measurements asked for, destroy it.
#
#   bench/rent_bench.sh "RTX 4090"            # cheapest reliable offer of that card
#   GPUS=4 PARTS="train-all" bench/rent_bench.sh "RTX 3090"   # a box of four
#   bench/rent_bench.sh "A100 SXM4" 'gpu_ram>=79'
#   PARTS="train tf" bench/rent_bench.sh "RTX 3090"
#   PARTS="tf selfplay-fast engine lc0 data" ENGINE=~/repos/chessbot-clock \
#     RUN=~/repos/chessbot/runs/mA/A2 LC0NET=~/nets/11258-96x8-se-5.pb.gz bench/rent_bench.sh "RTX 5090"
#
# A box is kept only if it sends MINEGRESS Mbps (5) back here and its CPU runs
# bench/tree_speed.py at MINTREE self-play evaluations/s on one thread (200000:
# a 2016 server core does 244k, a 7800X3D 666k; ask for 500000 when the box is
# to play, or to run self-play with a small net). A box that fails either is
# destroyed and the next cheapest offer tried. The CPU under a rented card is
# whatever its owner had, and it feeds the card.
#
# MINPOWER=<watts> asks for cards whose host has not capped them below that. Vast
# lists the limit (gpu_max_power) and it is what nvidia-smi shows on the box. A
# 3090 ships at 350 W and a 5090 at 575 or 600 W; hosts set them as low as 160 W
# and 400 W, and a 3090 at 160 W trains at half the rate of one at 260 W.
#
# ATTACH=<instance id> runs the parts on a box an earlier run of this script
# set up and left (it was killed, say), instead of renting one. The box is
# still destroyed at the end.
#
# PARTS (default "train head selfplay"), run in the order given:
#   train          supervised_throughput.py for 6x96, 10x128, 15x192
#   tf             the same for transformers t256x10, t512x15, t1024x15
#   train-all      for a box of several cards (GPUS=n): three nets on card 0 alone,
#                  then on every card at once, one process a card, sampler included.
#                  Says what a card loses when its neighbours work. Our trainer
#                  uses one card, so such a box runs one arm a card, not one
#                  faster run. Every other part but selfplay-all uses card 0 only
#   selfplay-all   the fast self-play path on card 0 alone and then on every card
#                  at once: 6x96 with 4 pools a card, 15x192 with 2. Says whether
#                  the box has the CPU for all its cards
#   head           head_cost.py on CUDA
#   selfplay       one self-play generation profile, the plain path
#   selfplay-fast  streaming self-play, packed bridge, CUDA graphs, compiled,
#                  1024 games in flight a pool: 6x96 at 1, 2, 4, 8 pools, 10x128
#                  and 15x192 at 2 and 6, with the card's load beside each.
#                  SPSIZES is "net:pools:games ...". `games` is what one timed
#                  generation finishes, over all pools; its positions are held
#                  in RAM, about 5 GB per 1000 games, so it does not grow with
#                  the pools (2048 games ran a 30 GB box out of memory)
#   engine         nodes/s and the tree's share of a search, for the play engine
#                  in $ENGINE (a worktree) with the checkpoints in $RUN
#   lc0            Lc0 0.32.1 built on the box, its nodes/s with the net $LC0NET
#   data           download speed from Lc0's storage, conversion positions/s a core
#   hold           keep the box for work by hand: writes how to reach it to
#                  <results>/ssh.txt and waits until <results>/release exists.
#                  The watchdog still destroys the box after MAXMIN minutes
#
# Results: runs/rentbench/<card>[-TAG]/. The instance is destroyed on exit, on
# error, and by a watchdog after MAXMIN minutes whatever happens.
set -u
CARD=$1; EXTRA=${2:-}; MAXMIN=${MAXMIN:-90}
PARTS=${PARTS:-train head selfplay}; MINTREE=${MINTREE:-200000}; MINEGRESS=${MINEGRESS:-5}
ATTACH=${ATTACH:-}
DISK=${DISK:-40}   # GB of disk on the box; a training run with the 48 GB store needs 150
ENGINE=${ENGINE:-}; RUN=${RUN:-}; LC0NET=${LC0NET:-}; GPUS=${GPUS:-1}; MINPOWER=${MINPOWER:-0}
R=$(cd "$(dirname "$0")/.." && pwd)
OUT=$R/runs/rentbench/${CARD// /_}$([ $GPUS -gt 1 ] && print x$GPUS)${TAG:+-$TAG}; mkdir -p $OUT
LOG=$OUT/log.txt; [ -z "$ATTACH" ] && : > $LOG
say () { print "== $(date +%T) $*" | tee -a $LOG; }
has () { [[ " $PARTS " == *" $1 "* ]] }
TEMPLATE=ac912036199c0817a9d1a5d4ff4ffd96   # "PyTorch (Vast)": torch in /venv/main, CUDA tag matched to the host
SHARD=$R/runs/bench-shard/training-run1-test80-20250101-0817
SSHOPTS=(-o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=30)
if has engine; then
  [ -d "$ENGINE/crates" ] && ls $RUN/gen*.pt >/dev/null 2>&1 || { print "engine needs ENGINE (a worktree) and RUN (gen*.pt)"; exit 1; }
fi
if has lc0; then [ -s "$LC0NET" ] || { print "lc0 needs LC0NET (a .pb.gz)"; exit 1; }; fi

Q="gpu_name=\"$CARD\" num_gpus=$GPUS rentable=true verified=true reliability>0.98 cuda_max_good>=12.8 inet_up>=100 inet_down>=200 disk_space>=$DISK cpu_cores_effective>=8 geolocation notin [CN] $EXTRA"
[ $MINPOWER -gt 0 ] && Q="$Q gpu_max_power>=$MINPOWER"
ID=""; WD=""; BAD=""
destroy () {
  [ -n "$WD" ] && kill $WD 2>/dev/null; WD=""
  [ -z "$ID" ] && return
  for k in 1 2 3 4 5; do
    vastai destroy instance -y $ID >/dev/null 2>&1; sleep 5
    vastai show instances --raw 2>/dev/null | python3 -c "import sys,json; sys.exit(0 if any(str(i['id'])=='$ID' for i in json.load(sys.stdin)) else 1)" || { say "destroyed instance $ID"; break; }
    [ $k = 5 ] && say "WARNING: instance $ID may still be running"
  done
  ID=""
}
trap destroy EXIT INT TERM

# One attempt: rent the cheapest offer not yet turned away, and check the box.
# Returns 0 with SSH set if it is worth measuring on, 1 to try another, 2 to give up.
try_box () {
  OFFER=$(vastai search offers "$Q" -o dph_total --raw 2>/dev/null | python3 -c "
import sys,json
o=json.load(sys.stdin); skip=set(sys.argv[1].split())
o=[x for x in o if str(x['machine_id']) not in skip]
x=o[0]; print(x['id'], x['machine_id'], round(x['dph_total'],3), str(x['num_gpus'])+'x'+x['gpu_name'].replace(' ','_'), round(x['gpu_ram']/1024), x['geolocation'].replace(' ',''), round(x['inet_up']), x['cpu_cores_effective'], str(round(x.get('gpu_max_power') or 0))+'W', x.get('cpu_name'))" "$BAD")
  [ -z "$OFFER" ] && { say "no offer matches: $Q"; return 2; }
  say "offer: $OFFER  (id machine \$/h card GiB location up-Mbps cores card-power-limit cpu)"
  print "$OFFER" > $OUT/offer.txt
  OID=${OFFER%% *}; MID=${${OFFER#* }%% *}; BAD="$BAD $MID"
  ID=$(vastai create instance $OID --template_hash $TEMPLATE --disk $DISK --ssh --direct --raw 2>&1 | python3 -c "import sys,json; print(json.load(sys.stdin)['new_contract'])" 2>/dev/null)
  [ -z "$ID" ] && { say "create failed on $OID"; return 1; }
  say "instance $ID"
  ( sleep $((MAXMIN*60)); vastai destroy instance -y $ID >/dev/null 2>&1; print "== watchdog destroyed $ID" >> $LOG ) &
  WD=$!
  HOST=""; PORT=""; ST=""
  for i in {1..60}; do   # up to 15 min for the image to pull and start
    read ST HOST PORT <<< $(vastai show instance $ID --raw 2>/dev/null | python3 -c "
import sys,json
d=json.load(sys.stdin); p=(d.get('ports') or {}).get('22/tcp')
print(d.get('actual_status'), d.get('public_ipaddr') if p else d.get('ssh_host'), p[0]['HostPort'] if p else d.get('ssh_port'))" 2>/dev/null)
    if [ "$ST" = "running" ] && ssh -p $PORT $SSHOPTS root@$HOST true 2>/dev/null; then break; fi
    ST=""; sleep 15
  done
  [ -z "$ST" ] && { say "instance $ID did not come up"; return 1; }
  SSH=(ssh -p $PORT $SSHOPTS root@$HOST)

  say "egress"
  $SSH[@] 'head -c 41943040 /dev/urandom > /tmp/e.bin'
  t0=$(date +%s); $SSH[@] -o Compression=no 'cat /tmp/e.bin' > $OUT/e.bin & EP=$!
  ( sleep 90; kill $EP 2>/dev/null ) & EK=$!; wait $EP; kill $EK 2>/dev/null
  el=$(( $(date +%s) - t0 )); [ $el -lt 1 ] && el=1; sz=$(wc -c < $OUT/e.bin); rm -f $OUT/e.bin
  print "egress: $(( sz*8/el/1000000 )) Mbps ($(( sz/1048576 )) MB in ${el}s)" | tee -a $LOG
  [ $(( sz*8/el/1000000 )) -ge $MINEGRESS ] || { say "egress below $MINEGRESS Mbps"; return 1; }

  say "up: $HOST:$PORT"
  $SSH[@] 'nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,power.default_limit --format=csv,noheader; lscpu | grep -E "Model name" | sed "s/  */ /g"; echo "$(nproc) threads on the host, cpu quota $(cat /sys/fs/cgroup/cpu.max 2>/dev/null), $(free -g | awk "/Mem:/{print \$2}") GB RAM"' 2>&1 | tee -a $LOG

  say "shipping source$( (has train || has tf || has train-all) && print ' and one shard')"
  # tar over ssh: macOS now ships openrsync, which exits 0 here having copied nothing.
  $SSH[@] 'mkdir -p ~/chessbot/runs/shard'
  tar czf - -C $R crates python bench Cargo.toml Cargo.lock pyproject.toml | $SSH[@] 'tar xzf - -C ~/chessbot'
  if has train || has tf || has train-all; then   # only the training parts read it
    tar cf - -C ${SHARD:h} ${SHARD:t} | $SSH[@] 'tar xf - -C ~/chessbot/runs/shard'
    $SSH[@] 'du -sh ~/chessbot/runs/shard' 2>&1 | tee -a $LOG
  fi
  $SSH[@] 'test -f ~/chessbot/Cargo.toml' || { say "source did not arrive"; return 1; }

  say "building"
  $SSH[@] 'bash -s' > $OUT/build.txt 2>&1 <<'REMOTE'
set -e
cd ~/chessbot
for c in /venv/main/bin/python /opt/conda/bin/python /usr/bin/python3; do
  [ -x "$c" ] && "$c" -c "import torch" 2>/dev/null && { BASEPY=$c; break; }
done
echo "$BASEPY" > ~/basepy
command -v cc >/dev/null || { apt-get update -qq && apt-get install -y -qq build-essential >/dev/null; }
command -v cargo >/dev/null 2>&1 || [ -x ~/.cargo/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
. "$HOME/.cargo/env"
"$BASEPY" -m venv --system-site-packages .venv
.venv/bin/pip install -q maturin "chess>=1.11"
.venv/bin/pip install -q -e . --no-build-isolation 2>&1 | tail -1 || true
.venv/bin/maturin develop --release 2>&1 | tail -1
.venv/bin/python -c "import torch,chessbot_core; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), 'policy', chessbot_core.POLICY_LEN)"
REMOTE
  tail -1 $OUT/build.txt | tee -a $LOG
  grep -q "policy 4672" $OUT/build.txt || { say "build failed, see build.txt"; return 2; }

  say "tree speed (CPU, one thread)"
  $SSH[@] 'cd ~/chessbot && .venv/bin/python bench/tree_speed.py --seconds 12' > $OUT/tree_speed.json 2>$OUT/tree_speed.err
  cat $OUT/tree_speed.json | tee -a $LOG
  TREE=$(python3 -c "import sys,json; print(json.load(open(sys.argv[1]))['selfplay_evals_per_s'])" $OUT/tree_speed.json 2>/dev/null)
  [ -z "$TREE" ] && { say "tree speed did not run, see tree_speed.err"; return 2; }
  [ $TREE -ge $MINTREE ] || { say "CPU too slow: $TREE self-play evaluations/s, need $MINTREE"; return 1; }
  return 0
}

if [ -n "$ATTACH" ]; then
  ID=$ATTACH
  read ST HOST PORT <<< $(vastai show instance $ID --raw 2>/dev/null | python3 -c "
import sys,json
d=json.load(sys.stdin); p=(d.get('ports') or {}).get('22/tcp')
print(d.get('actual_status'), d.get('public_ipaddr') if p else d.get('ssh_host'), p[0]['HostPort'] if p else d.get('ssh_port'))" 2>/dev/null)
  SSH=(ssh -p $PORT $SSHOPTS root@$HOST)
  [ "$ST" = "running" ] && $SSH[@] 'test -x ~/chessbot/.venv/bin/python' || { say "cannot attach to $ID"; ID=""; exit 1; }
  say "attached to instance $ID at $HOST:$PORT"
  ( sleep $((MAXMIN*60)); vastai destroy instance -y $ID >/dev/null 2>&1; print "== watchdog destroyed $ID" >> $LOG ) &
  WD=$!
  # Whatever the earlier run left going would share the card with these parts.
  $SSH[@] 'pkill -f "bench/[a-z_]*\.py"; sleep 2; nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l | sed "s/^/processes on the card: /"' 2>&1 | tee -a $LOG
  tar czf - -C $R python bench | $SSH[@] 'tar xzf - -C ~/chessbot'
else
  OK=""
  for TRY in 1 2 3 4 5; do
    try_box; RC=$?
    [ $RC = 0 ] && { OK=1; break; }
    [ $RC = 2 ] && break
    say "turning this box away and trying another offer"
    [ -n "$ID" ] && cp $OUT/log.txt $OUT/rejected-$ID.txt
    destroy
  done
  [ -z "$OK" ] && exit 1
fi

for PART in ${=PARTS}; do case $PART in
train)
  say "supervised throughput, residual nets"
  $SSH[@] 'cd ~/chessbot && .venv/bin/python bench/supervised_throughput.py --data runs/shard --device cuda --batches 1024,4096' > $OUT/throughput.jsonl 2>$OUT/throughput.err
  grep -c pos_per_s $OUT/throughput.jsonl | sed 's/^/rows: /' | tee -a $LOG ;;
tf)
  say "supervised throughput, transformers"
  $SSH[@] 'cd ~/chessbot && .venv/bin/python bench/supervised_throughput.py --data runs/shard --device cuda --skip-sampler --sizes t256x10,t512x15,t1024x15 --batches 256,1024,4096 --modes bf16,compile+bf16' > $OUT/throughput_tf.jsonl 2>$OUT/throughput_tf.err
  grep -c pos_per_s $OUT/throughput_tf.jsonl | sed 's/^/rows: /' | tee -a $LOG ;;
train-all)
  say "supervised throughput, card 0 alone and then every card at once"
  $SSH[@] 'bash -s' > $OUT/throughput_all.txt 2>$OUT/throughput_all.err <<'REMOTE'
cd ~/chessbot
N=$(nvidia-smi -L | wc -l)
ARGS="--data runs/shard --device cuda --sizes 6x96,15x192,t512x15 --batches 1024 --modes compile+bf16"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python bench/supervised_throughput.py $ARGS | sed "s/^/ALONE card 0: /"
for i in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=$i .venv/bin/python bench/supervised_throughput.py $ARGS > /tmp/all_$i.jsonl &
done
wait
for i in $(seq 0 $((N - 1))); do sed "s/^/TOGETHER card $i of $N: /" /tmp/all_$i.jsonl; done
REMOTE
  grep -cE '^TOGETHER.*pos_per_s' $OUT/throughput_all.txt | sed 's/^/rows with every card busy: /' | tee -a $LOG ;;
selfplay-all)
  say "self-play, card 0 alone and then every card at once"
  $SSH[@] 'bash -s' > $OUT/selfplay_all.txt 2>&1 <<'REMOTE'
cd ~/chessbot
N=$(nvidia-smi -L | wc -l)
run () {  # card net pools
  CUDA_VISIBLE_DEVICES=$1 timeout 900 .venv/bin/python bench/generation_profile.py --device cuda --stream --bridge packed --graphs --compile \
    --channels-last --precision bf16 --blocks ${2%x*} --channels ${2#*x} --pools $3 --concurrency $((1024 * $3)) \
    --games 512 --sims 32 --considered 32 --steps 20 > /tmp/spall_$1.txt 2>&1
}
for spec in 6x96:4 15x192:2; do
  size=${spec%%:*}; p=${spec#*:}
  run 0 $size $p
  echo "ALONE card 0, $size, $p pools: $(grep 'steady state' /tmp/spall_0.txt | tail -1)"
  grep -q 'steady state' /tmp/spall_0.txt || tail -5 /tmp/spall_0.txt
  for i in $(seq 0 $((N - 1))); do run $i $size $p & done
  wait
  for i in $(seq 0 $((N - 1))); do
    echo "TOGETHER card $i of $N, $size, $p pools: $(grep 'steady state' /tmp/spall_$i.txt | tail -1)"
    grep -q 'steady state' /tmp/spall_$i.txt || tail -5 /tmp/spall_$i.txt
  done
done
free -g | awk '/Mem:/{print "RAM GB used, total: "$3", "$2}'
REMOTE
  grep -E '^ALONE|^TOGETHER' $OUT/selfplay_all.txt | cut -c1-200 | tee -a $LOG ;;
head)
  say "head cost"
  $SSH[@] 'cd ~/chessbot && .venv/bin/python bench/head_cost.py --device cuda --out runs/head_cost.jsonl' > $OUT/head_cost.txt 2>&1
  $SSH[@] 'cat ~/chessbot/runs/head_cost.jsonl' > $OUT/head_cost.jsonl 2>/dev/null ;;
selfplay)
  say "self-play generation profile"
  $SSH[@] 'cd ~/chessbot && .venv/bin/python bench/generation_profile.py --device cuda --games 256 --concurrency 256 --sims 32 --considered 32 --steps 250 --precision bf16 --driver-threads 4' > $OUT/selfplay.txt 2>&1
  grep -E 'generation total|inference throughput|GPU-bound' $OUT/selfplay.txt | tee -a $LOG ;;
selfplay-fast)
  say "self-play, the fast path"
  $SSH[@] "SIZES='${SPSIZES:-6x96:1,2,4,8:1024 10x128:2,6:1024 15x192:2,6:512}' bash -s" > $OUT/selfplay_fast.txt 2>&1 <<'REMOTE'
cd ~/chessbot
for spec in $SIZES; do
  size=${spec%%:*}; rest=${spec#*:}; pools=${rest%%:*}; games=${rest#*:}
  for p in ${pools//,/ }; do
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 2 > /tmp/util.txt & U=$!
    timeout 1200 .venv/bin/python bench/generation_profile.py --device cuda --stream --bridge packed --graphs --compile \
      --channels-last --precision bf16 --blocks ${size%x*} --channels ${size#*x} --pools $p --concurrency $((1024 * p)) \
      --games $games --sims 32 --considered 32 --steps 20 > /tmp/sp.txt 2>&1
    kill $U 2>/dev/null
    # GPU load over the second half of the run, which is the generation that is timed.
    busy=$(tail -n +$(( $(wc -l < /tmp/util.txt) / 2 + 1 )) /tmp/util.txt | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
    echo "FAST $size pools=$p: $(grep 'steady state' /tmp/sp.txt | tail -1) | GPU busy, median ${busy} % of $(wc -l < /tmp/util.txt) samples"
    grep -q 'steady state' /tmp/sp.txt || { echo "--- no result, last lines:"; tail -8 /tmp/sp.txt; }
  done
done
REMOTE
  grep -E '^FAST|no result' $OUT/selfplay_fast.txt | tee -a $LOG ;;
engine)
  say "play engine: shipping $ENGINE and $RUN"
  $SSH[@] 'mkdir -p ~/engine/run'
  tar czf - -C $ENGINE crates python bench Cargo.toml Cargo.lock pyproject.toml | $SSH[@] 'tar xzf - -C ~/engine'
  tar cf - -C $RUN $(cd $RUN && ls gen*.pt) | $SSH[@] 'tar xf - -C ~/engine/run'
  $SSH[@] 'bash -s' > $OUT/engine.txt 2>&1 <<'REMOTE'
set -e
# Its own target directory: sharing ~/chessbot/target reused that tree's az-core,
# since cargo names a workspace's crates the same wherever the workspace sits.
cd ~/engine && . "$HOME/.cargo/env"
"$(cat ~/basepy)" -m venv --system-site-packages .venv
.venv/bin/pip install -q maturin "chess>=1.11"
.venv/bin/pip install -q -e . --no-build-isolation 2>&1 | tail -1 || true
.venv/bin/maturin develop --release 2>&1 | tail -1
.venv/bin/python bench/search_profile.py --run run --device cuda --nodes 3200 --leaves 8,32,128,256
REMOTE
  grep -E '^\{' $OUT/engine.txt > $OUT/engine.jsonl; grep -E 'nodes_per_s|network_alone' $OUT/engine.jsonl | tee -a $LOG
  [ -s $OUT/engine.jsonl ] || tail -5 $OUT/engine.txt | tee -a $LOG ;;
lc0)
  say "Lc0 on the box"
  $SSH[@] 'mkdir -p ~/lc0net' && cat $LC0NET | $SSH[@] 'cat > ~/lc0net/net.pb.gz'
  $SSH[@] 'bash -s' > $OUT/lc0.txt 2>&1 <<'REMOTE'
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git build-essential ninja-build meson pkg-config zlib1g-dev curl >/dev/null
cd ~ && [ -x lc0/build/release/lc0 ] || { rm -rf lc0; git clone -q -b v0.32.1 --depth 1 --recurse-submodules --shallow-submodules https://github.com/LeelaChessZero/lc0.git && (cd lc0 && ./build.sh -Dgtest=false 2>&1 | tail -3); }
LC0=~/lc0/build/release/lc0; [ -x $LC0 ] || { echo "lc0 did not build"; exit 1; }
speed () {  # label, lc0 flags...: nodes/s after 5 s on three positions
  local label=$1; shift
  for fen in "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" \
             "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 4 8" \
             "8/5pk1/6p1/R6p/7P/6P1/r4PK1/8 w - - 0 40"; do
    (printf 'uci\nisready\nposition fen %s\ngo movetime 5000\n' "$fen"; sleep 12; printf 'quit\n') \
      | $LC0 --weights=$HOME/lc0net/net.pb.gz --backend=cuda-auto "$@" 2>/dev/null \
      | grep -E '^info depth' | tail -1 | sed -E "s/.* nodes ([0-9]+) .*nps ([0-9]+).*/LC0 $label: \1 nodes, \2 nodes\/s/"
  done
}
speed default
speed "threads 4, minibatch 512" --threads=4 --minibatch-size=512
REMOTE
  grep -E '^LC0|did not build' $OUT/lc0.txt | tee -a $LOG ;;
data)
  say "Lc0 data: download and conversion"
  $SSH[@] 'bash -s' > $OUT/data.txt 2>&1 <<'REMOTE'
cd ~/chessbot && mkdir -p runs/dl && cd runs/dl
BASE=https://storage.lczero.org/files/training_data/test80
PY=~/chessbot/.venv/bin/python
curl -s -m 180 $BASE/ | grep -oE 'training-run1-test80-2025[0-9]{4}-[0-9]{4}\.tar' | sort -u > list.txt
N=$(wc -l < list.txt); echo "DATA listing: $N tars from 2025"
if [ "$N" -ge 8 ]; then T=($(awk -v n=$N 'NR==int(n/5)||NR==int(2*n/5)||NR==int(3*n/5)||NR==int(4*n/5)' list.txt))
else T=(training-run1-test80-20250101-0817.tar); fi
curl -s -m 900 -o ${T[0]} -w 'DATA download, one stream: %{size_download} bytes in %{time_total} s\n' $BASE/${T[0]}
if [ ${#T[@]} -gt 1 ]; then
  t0=$(date +%s.%N); for t in "${T[@]:1}"; do curl -s -m 900 -O $BASE/$t & done; wait; t1=$(date +%s.%N)
  echo "DATA download, three streams: $(du -cb "${T[@]:1}" | tail -1 | cut -f1) bytes in $(echo "$t1 $t0" | awk '{printf "%.1f", $1 - $2}') s"
fi
conv () {  # label out workers flags tars...
  local label=$1 out=$2 w=$3 flags=$4; shift 4
  t0=$(date +%s.%N); last=$(timeout 1500 $PY -m chessbot.lc0_data "$@" --out $out --workers $w $flags | tail -1); t1=$(date +%s.%N)
  echo "DATA convert, $label: $last | $(echo "$t1 $t0" | awk '{printf "%.1f", $1 - $2}') s wall | tar bytes $(du -cb "$@" | tail -1 | cut -f1) | shard bytes $(du -sb $out | cut -f1)"
}
conv "one tar, one worker, replay checked" store1 1 "" ${T[0]}
conv "one tar, one worker, unchecked" store1n 1 --no-check ${T[0]}
[ ${#T[@]} -gt 1 ] && conv "four tars, four workers, replay checked" store4 4 "" "${T[@]}"
REMOTE
  grep -E '^DATA' $OUT/data.txt | tee -a $LOG ;;
hold)
  rm -f $OUT/release
  print "ssh -p $PORT $SSHOPTS root@$HOST   # instance $ID" > $OUT/ssh.txt
  say "holding instance $ID until $OUT/release exists (watchdog at $MAXMIN min)"
  while [ ! -e $OUT/release ]; do
    sleep 20
    # Gone only if the listing answered and the box is not in it: a failed call
    # must not end the hold with the box still running.
    vastai show instances --raw 2>/dev/null | python3 -c "
import sys,json
try: up=json.load(sys.stdin)
except Exception: sys.exit(0)
sys.exit(0 if any(str(i['id'])=='$ID' for i in up) else 1)" || { say "instance $ID is gone"; break; }
  done
  rm -f $OUT/ssh.txt ;;
*) say "unknown part: $PART" ;;
esac; done
say "done"
