#!/usr/bin/env bash
# Stage 1: 1 hub container (Pi 5 stand-in) + 3 real nodes (Cubie A7Z 1 GB stand-ins), multicast, clean network.
#   hub : cpus 0,2,4,6 (4 physical cores), --memory $HUB_MEM (4g default), sim/hub_pi5.json, fleurs80 stream x LOOPS
#   n-sw: Piper sw, cpus 8,10, 2 threads, 600 MB      n-my: MMS fp32 my, cpus 12,14, 2 threads, 600 MB
#   n-ms: eSpeak ms, cpu 9 (SMT sibling of 8: shares a core with n-sw), 1 thread, 600 MB
# Usage: bash sim/run_stage1.sh TAG [LOOPS] [MAX_S]
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd -W 2>/dev/null || pwd)
TAG=${1:-stage1}; LOOPS=${2:-2}; MAXS=${3:-}; HUB_MEM=${HUB_MEM:-4g}
OUT=results/sim/$TAG; mkdir -p $OUT
others=$(docker ps --format '{{.Names}}' | grep -v '^s2s-' || true)
if [ -n "$others" ]; then echo "REFUSING: other containers are running: $others"; exit 2; fi
R() { MSYS_NO_PATHCONV=1 docker run -d --network s2stnet -v edge-s2st:/data -v "$ROOT:/work" -w /work "$@"; }
node() {  # name ip cpus mem lang voice threads
  R --name s2s-$1 --ip $2 --cpuset-cpus=$3 --memory=$4 --memory-swap=$4 --cap-add NET_ADMIN -e HUB_IP=172.30.0.10 \
    edge-s2st:sim python sim/node.py --lang $5 --voice $6 --threads $7 --log $OUT/node_$1.jsonl --node-id $1 \
    --duration ${NODE_DUR:-1900} --ui status >/dev/null
}
node sw 172.30.0.21 8,10 600m swh_Latn piper:sw_CD-lanfrica-medium 2
node my 172.30.0.22 12,14 600m mya_Mymr mms:mya 2
node ms 172.30.0.23 9 600m zsm_Latn espeak:ms 1
sleep 20
EXTRA=""; [ -n "$MAXS" ] && EXTRA="--max-s $MAXS"
R --name s2s-hub --ip 172.30.0.10 --cpuset-cpus=0,2,4,6 --memory=$HUB_MEM --memory-swap=$HUB_MEM -e HUB_IP=172.30.0.10 \
  edge-s2st:sim python -m s2st.hub --input wav:/data/eval/streams/fleurs80/stream.wav --loops $LOOPS $EXTRA \
  --config sim/hub_pi5.json --log $OUT/hub.events.jsonl >/dev/null
echo "[$(date -u +%H:%M:%S)] started $TAG (hub mem $HUB_MEM, loops $LOOPS, max_s ${MAXS:-all})"
docker wait s2s-hub >/dev/null
docker logs s2s-hub > $OUT/hub.stdout.txt 2>&1
docker inspect s2s-hub --format '{{.State.OOMKilled}} {{.State.ExitCode}}' > $OUT/hub.state.txt
docker rm s2s-hub >/dev/null
sleep 15
for n in sw my ms; do docker stop -t 20 s2s-$n >/dev/null; docker logs s2s-$n > $OUT/node_$n.stdout.txt 2>&1
  docker inspect s2s-$n --format '{{.State.OOMKilled}} {{.State.ExitCode}}' > $OUT/node_$n.state.txt; docker rm s2s-$n >/dev/null; done
echo "[$(date -u +%H:%M:%S)] done $TAG"
