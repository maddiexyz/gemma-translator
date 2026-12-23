#!/usr/bin/env bash
# Demo of the hub-and-node design with a web UI (simulated: containers on this PC, PC speeds).
#   hub : browser microphone (/speak) -> ASR -> NLLB (all 10 languages) -> UDP multicast text, cpus 0,2,4,6, 4 GB
#   receivers: N node containers, each like one listener's device (600 MB, 2 cores). A node joins ONE
#     language group and synthesizes it; its web page stands in for the device's screen, speaker and
#     language knob: picking a language there switches the node (new group + that voice; last pick wins).
#   open http://localhost:8080/demo (speaker + every receiver) or http://localhost:8080/speak (hub only);
#   other devices on the same network can open a receiver page (addresses printed at the end); each
#     page is only the stand-in screen/speaker of that node container, which does the synthesis.
# Usage: bash sim/run_demo.sh [start|stop|logs]
#   NODES="swh_Latn fra_Latn mya_Mymr"   starting language of each receiver (1-6 receivers)
#   INPUT=speak (default, your microphone) | INPUT=wav (a recorded English stream, no microphone)
#   SPEAKER_CODE=2468
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd -W 2>/dev/null || pwd)
CMD=${1:-start}
mine() { docker ps -a --format '{{.Names}}' | grep '^s2s-demo-' || true; }   # containers this script creates
if [ "$CMD" = stop ]; then
  for n in $(mine); do docker rm -f "$n" >/dev/null 2>&1 && echo "removed $n"; done; exit 0
fi
if [ "$CMD" = logs ]; then
  for n in $(mine); do echo "== $n"; docker logs --tail 8 "$n" 2>&1; done; exit 0
fi
INPUT=${INPUT:-speak}; CODE=${SPEAKER_CODE:-2468}
read -r -a LANGS <<< "${NODES:-swh_Latn fra_Latn mya_Mymr}"
N=${#LANGS[@]}
[ "$N" -ge 1 ] && [ "$N" -le 6 ] || { echo "NODES needs 1 to 6 languages"; exit 2; }
[ -z "$(mine)" ] || { echo "demo containers exist ($(mine | tr '\n' ' ')): run 'bash sim/run_demo.sh stop' first"; exit 2; }
docker network inspect s2stnet >/dev/null 2>&1 || docker network create --subnet 172.30.0.0/24 s2stnet >/dev/null
OUT=results/sim/demo; mkdir -p $OUT
rm -f $OUT/node_n*.jsonl                      # one run per log file (the hub log is rewritten anyway)
R() { MSYS_NO_PATHCONV=1 docker run -d --network s2stnet -v edge-s2st:/data -v "$ROOT:/work" -w /work "$@"; }
# 2 logical CPUs per receiver, outside the hub's 0,2,4,6. 9,11 / 13,15 are the SMT siblings of
# 8,10 / 12,14, and 1,3 / 5,7 of the hub's cores: receivers 3-6 share physical cores.
CPUS=("8,10" "12,14" "9,11" "13,15" "1,3" "5,7")
DEMO=""; URLS=""
for ((i = 0; i < N; i++)); do
  k=$((i + 1)); port=$((8081 + i)); lang=${LANGS[$i]}
  R --name s2s-demo-n$k --ip 172.30.0.6$k -p $port:$port --cpuset-cpus=${CPUS[$i]} --memory=600m --memory-swap=600m \
    -e HUB_IP=172.30.0.60 edge-s2st:sim python sim/node.py --lang $lang --threads 2 --ui none \
    --node-id n$k --web $port --log $OUT/node_n$k.jsonl >/dev/null || exit 1
  DEMO="$DEMO${DEMO:+,}$lang@$port"; URLS="$URLS http://localhost:$port/?lang=$lang"
done
if [ "$INPUT" = wav ]; then IN="wav:/data/eval/streams/fleurs80/stream.wav --loops 3"; else IN=speak; fi
R --name s2s-demo-hub --ip 172.30.0.60 -p 8080:8080 --cpuset-cpus=0,2,4,6 --memory=4g --memory-swap=4g \
  -e HUB_IP=172.30.0.60 -e S2ST_SPEAKER_CODE=$CODE edge-s2st:sim python -m s2st.hub --input $IN --web-port 8080 \
  --demo-nodes "$DEMO" --config sim/hub_pi5.json --log $OUT/hub.events.jsonl >/dev/null || exit 1
echo "starting $N receivers and the hub (models load in about a minute)..."
for _ in $(seq 1 90); do
  docker logs s2s-demo-hub 2>&1 | grep -q '^READY' && break
  docker ps --format '{{.Names}}' | grep -qx s2s-demo-hub || { echo "hub exited:"; docker logs --tail 30 s2s-demo-hub; exit 1; }
  sleep 2
done
docker logs s2s-demo-hub 2>&1 | grep -q '^READY' || { echo "hub not ready after the wait:"; docker logs --tail 30 s2s-demo-hub; exit 1; }
for ((k = 1; k <= N; k++)); do
  docker ps --format '{{.Names}}' | grep -qx s2s-demo-n$k || { echo "node n$k exited:"; docker logs --tail 30 s2s-demo-n$k; exit 1; }
done
echo "ready: http://localhost:8080/speak (hub; speaker code $CODE)   http://localhost:8080/demo (hub + all receivers)"
echo "receivers:$URLS"
IP=$(ipconfig 2>/dev/null | tr -d '\r' | grep -A6 -i 'wi-fi\|wireless\|ethernet adapter ethernet' | grep -m1 'IPv4' | sed 's/.*: //')
[ -n "$IP" ] && echo "phones on the same network:${URLS//localhost/$IP}"
echo "stop: bash sim/run_demo.sh stop"
