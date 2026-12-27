#!/bin/zsh
# Rent one single-GPU Vast box, measure training throughput per dollar, destroy it.
#
#   bench/rent_bench.sh "RTX 4090"            # cheapest reliable offer of that card
#   bench/rent_bench.sh "A100 SXM4" 'gpu_ram>=79'
#
# Measures: egress to here, supervised_throughput.py (6x96/10x128/15x192, batch
# 1024/4096, eager/bf16/compile+bf16), head_cost.py on CUDA, one self-play
# generation profile. Results: runs/rentbench/<card>/. The instance is destroyed
# on exit, on error, and by a watchdog after MAXMIN minutes whatever happens.
set -u
CARD=$1; EXTRA=${2:-}; MAXMIN=${MAXMIN:-90}
R=$(cd "$(dirname "$0")/.." && pwd)
OUT=$R/runs/rentbench/${CARD// /_}; mkdir -p $OUT
LOG=$OUT/log.txt; : > $LOG
say () { print "== $(date +%T) $*" | tee -a $LOG; }
TEMPLATE=ac912036199c0817a9d1a5d4ff4ffd96   # "PyTorch (Vast)": torch in /venv/main, CUDA tag matched to the host
SHARD=$R/runs/bench-shard/training-run1-test80-20250101-0817
SSHOPTS=(-o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=30)

Q="gpu_name=\"$CARD\" num_gpus=1 rentable=true verified=true reliability>0.98 cuda_max_good>=12.8 inet_up>=100 inet_down>=200 disk_space>=40 cpu_cores_effective>=8 geolocation notin [CN] $EXTRA"
ID=""
cleanup () {
  if [ -n "$ID" ]; then
    for k in 1 2 3 4 5; do
      vastai destroy instance -y $ID >/dev/null 2>&1; sleep 5
      vastai show instances --raw 2>/dev/null | python3 -c "import sys,json; sys.exit(0 if any(str(i['id'])=='$ID' for i in json.load(sys.stdin)) else 1)" || { say "destroyed instance $ID"; break; }
      [ $k = 5 ] && say "WARNING: instance $ID may still be running"
    done
  fi
  [ -n "${WD:-}" ] && kill $WD 2>/dev/null
}
trap cleanup EXIT INT TERM

for TRY in 1 2 3 4; do
  OFFER=$(vastai search offers "$Q" -o dph_total --raw 2>/dev/null | python3 -c "
import sys,json
o=json.load(sys.stdin); skip=set(sys.argv[1].split())
o=[x for x in o if str(x['id']) not in skip]
x=o[0]; print(x['id'], round(x['dph_total'],3), x['gpu_name'], round(x['gpu_ram']/1024), x['geolocation'], round(x['inet_up']), x['cpu_cores_effective'])" "${BAD:-}")
  [ -z "$OFFER" ] && { say "no offer matches: $Q"; exit 1; }
  say "offer: $OFFER  (id \$/h card GiB location up-Mbps cores)"
  print "$OFFER" > $OUT/offer.txt
  OID=${OFFER%% *}
  ID=$(vastai create instance $OID --template_hash $TEMPLATE --disk 40 --ssh --direct --raw 2>&1 | python3 -c "import sys,json; print(json.load(sys.stdin)['new_contract'])" 2>/dev/null)
  [ -z "$ID" ] && { say "create failed on $OID"; BAD="${BAD:-} $OID"; continue; }
  say "instance $ID"
  ( sleep $((MAXMIN*60)); vastai destroy instance -y $ID >/dev/null 2>&1; print "== watchdog destroyed $ID" >> $LOG ) &
  WD=$!
  HOST=""; PORT=""
  for i in {1..60}; do   # up to 15 min for the image to pull and start
    read ST HOST PORT <<< $(vastai show instance $ID --raw 2>/dev/null | python3 -c "
import sys,json
d=json.load(sys.stdin); p=(d.get('ports') or {}).get('22/tcp')
print(d.get('actual_status'), d.get('public_ipaddr') if p else d.get('ssh_host'), p[0]['HostPort'] if p else d.get('ssh_port'))" 2>/dev/null)
    if [ "$ST" = "running" ] && ssh -p $PORT $SSHOPTS root@$HOST true 2>/dev/null; then break; fi
    ST=""; sleep 15
  done
  if [ -n "$ST" ]; then
    say "egress"
    ssh -p $PORT $SSHOPTS root@$HOST 'head -c 41943040 /dev/urandom > /tmp/e.bin'
    t0=$(date +%s); ssh -p $PORT $SSHOPTS root@$HOST -o Compression=no 'cat /tmp/e.bin' > $OUT/e.bin & EP=$!
    ( sleep 90; kill $EP 2>/dev/null ) & EK=$!; wait $EP; kill $EK 2>/dev/null
    el=$(( $(date +%s) - t0 )); [ $el -lt 1 ] && el=1; sz=$(wc -c < $OUT/e.bin)
    print "egress: $(( sz*8/el/1000000 )) Mbps ($(( sz/1048576 )) MB in ${el}s)" | tee -a $LOG; rm -f $OUT/e.bin

    [ $(( sz*8/el/1000000 )) -ge 5 ] && break
    say "egress below 5 Mbps; rejecting this box"
  fi
  say "instance $ID not usable; destroying and trying another offer"
  vastai destroy instance -y $ID >/dev/null 2>&1; kill $WD 2>/dev/null; ID=""; BAD="${BAD:-} $OID"
done
[ -z "$ID" ] && exit 1
SSH=(ssh -p $PORT $SSHOPTS root@$HOST)
say "up: $HOST:$PORT"

$SSH[@] 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; nproc; free -g | awk "/Mem:/{print \$2\" GB RAM\"}"' 2>&1 | tee -a $LOG

say "shipping source and one shard"
# tar over ssh: macOS now ships openrsync, which exits 0 here having copied nothing.
$SSH[@] 'mkdir -p ~/chessbot/runs/shard'
tar czf - -C $R crates python bench Cargo.toml Cargo.lock pyproject.toml | $SSH[@] 'tar xzf - -C ~/chessbot'
tar cf - -C ${SHARD:h} ${SHARD:t} | $SSH[@] 'tar xf - -C ~/chessbot/runs/shard'
$SSH[@] 'test -f ~/chessbot/Cargo.toml && du -sh ~/chessbot/runs/shard' 2>&1 | tee -a $LOG
$SSH[@] 'test -f ~/chessbot/Cargo.toml' || { say "source did not arrive"; exit 1; }

say "building"
$SSH[@] 'bash -s' > $OUT/build.txt 2>&1 <<'REMOTE'
set -e
cd ~/chessbot
for c in /venv/main/bin/python /opt/conda/bin/python /usr/bin/python3; do
  [ -x "$c" ] && "$c" -c "import torch" 2>/dev/null && { BASEPY=$c; break; }
done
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
grep -q "policy 4672" $OUT/build.txt || { say "build failed, see build.txt"; exit 1; }

say "supervised throughput"
$SSH[@] 'cd ~/chessbot && .venv/bin/python bench/supervised_throughput.py --data runs/shard --device cuda --batches 1024,4096' > $OUT/throughput.jsonl 2>$OUT/throughput.err
grep -c pos_per_s $OUT/throughput.jsonl | sed 's/^/rows: /' | tee -a $LOG

say "head cost"
$SSH[@] 'cd ~/chessbot && .venv/bin/python bench/head_cost.py --device cuda --out runs/head_cost.jsonl' > $OUT/head_cost.txt 2>&1
$SSH[@] 'cat ~/chessbot/runs/head_cost.jsonl' > $OUT/head_cost.jsonl 2>/dev/null

say "self-play generation profile"
$SSH[@] 'cd ~/chessbot && .venv/bin/python bench/generation_profile.py --device cuda --games 256 --concurrency 256 --sims 32 --considered 32 --steps 250 --precision bf16 --driver-threads 4' > $OUT/selfplay.txt 2>&1
grep -E 'generation total|inference throughput|GPU-bound' $OUT/selfplay.txt | tee -a $LOG
say "done"
