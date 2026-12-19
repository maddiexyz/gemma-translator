#!/usr/bin/env bash
# Scale and network-fault runs: a replay hub (sim/hub_replay.py republishing a recorded hub run) and N
# mock nodes (sim/node.py --mock: real receiver + reliability + player, synthesis replaced by PC timings).
#
#   bash sim/run_net.sh TAG N MODE [options]
#     N         number of mock nodes; languages assigned round-robin over the 10 targets
#     MODE      mcast | ucast
#   env options:
#     SRC=results/sim/stage1_hub4g/hub.events.jsonl  START_S=60  DUR_S=240   (replayed slice)
#     REPEATS=3 REPEAT_GAP=0.03 NACK=1                                       (reliability layer)
#     HUB_NETEM="delay 50ms 30ms"        tc netem on the hub's egress (shared medium: delay/jitter/rate/burst loss)
#     NODE_LOSS=0.05                     independent per-node receive loss (iptables statistic on INPUT udp)
# Every number from these runs is "simulated" (containers on the PC).
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd -W 2>/dev/null || pwd)
TAG=$1; N=$2; MODE=$3
SRC=${SRC:-results/sim/stage1_hub4g/hub.events.jsonl}; START_S=${START_S:-60}; DUR_S=${DUR_S:-240}
REPEATS=${REPEATS:-3}; REPEAT_GAP=${REPEAT_GAP:-0.03}; NACK=${NACK:-1}; HUB_NETEM=${HUB_NETEM:-}; NODE_LOSS=${NODE_LOSS:-0}
OUT=results/sim/$TAG; rm -rf $OUT; mkdir -p $OUT
others=$(docker ps --format '{{.Names}}' | grep -v '^s2s-' || true)
if [ -n "$others" ]; then echo "REFUSING: other containers are running: $others"; exit 2; fi
LANGS=(npi_Deva dzo_Tibt urd_Arab afr_Latn swh_Latn fra_Latn zsm_Latn mya_Mymr sin_Sinh vie_Latn)
VOICES=(piper:ne_NP-chitwan-medium mms:dzo piper:ur_PK-fasih-medium piper:af_ZA-google-medium piper:sw_CD-lanfrica-medium
        piper:fr_FR-siwis-medium mms:zlm mms:mya piper:si_LK-google-medium piper:vi_VN-vais1000-medium)
NODE_DUR=$(python -c "print(int($DUR_S + 40))")
NACKARG=""; [ "$NACK" = "0" ] && NACKARG="--no-nack"
UARG=""; [ "$MODE" = "ucast" ] && UARG="--net-mode ucast"
names=()
for ((i=0; i<N; i++)); do
  L=${LANGS[$((i % 10))]}; V=${VOICES[$((i % 10))]}; name=m$(printf %02d $i); names+=($name)
  cpu=$((2 + i % 14))
  pre="true"
  if [ "$NODE_LOSS" != "0" ]; then pre="iptables -A INPUT -p udp -m statistic --mode random --probability $NODE_LOSS -j DROP"; fi
  MSYS_NO_PATHCONV=1 docker run -d --name s2s-$name --network s2stnet --ip 172.30.0.$((100 + i)) --cpuset-cpus=$cpu \
    --memory=600m --memory-swap=600m --cap-add NET_ADMIN -e HUB_IP=172.30.0.10 -v "$ROOT:/work" -w /work edge-s2st:sim \
    sh -c "$pre && exec python sim/node.py --lang $L --voice $V --mock results/sim/mock_timings_2c.json --ui none \
           --log $OUT/node_$name.jsonl --node-id $name --duration $NODE_DUR $UARG $NACKARG" >/dev/null
done
sleep 3
NETEM="true"; [ -n "$HUB_NETEM" ] && NETEM="tc qdisc add dev eth0 root netem $HUB_NETEM"
MSYS_NO_PATHCONV=1 docker run -d --name s2s-hub --network s2stnet --ip 172.30.0.10 --cpuset-cpus=0 --memory=512m \
  --cap-add NET_ADMIN -e HUB_IP=172.30.0.10 -v "$ROOT:/work" -w /work edge-s2st:sim \
  sh -c "$NETEM && exec python sim/hub_replay.py $SRC --log $OUT/hub.events.jsonl --net-mode $MODE --repeats $REPEATS \
         --repeat-gap $REPEAT_GAP --start-s $START_S --dur-s $DUR_S" >/dev/null
echo "[$(date -u +%H:%M:%S)] $TAG: N=$N mode=$MODE repeats=$REPEATS nack=$NACK hub_netem='$HUB_NETEM' node_loss=$NODE_LOSS"
docker wait s2s-hub >/dev/null; docker logs s2s-hub > $OUT/hub.stdout.txt 2>&1; docker rm s2s-hub >/dev/null
sleep 8
for n in "${names[@]}"; do docker stop -t 15 s2s-$n >/dev/null; docker logs s2s-$n > $OUT/node_$n.stdout.txt 2>&1; docker rm s2s-$n >/dev/null; done
CFG=$(python -c "import json;print(json.dumps({'kind':'net','n_nodes':$N,'mode':'$MODE','repeats':$REPEATS,'repeat_gap':$REPEAT_GAP,'nack':bool($NACK),'hub_netem':'$HUB_NETEM','node_loss':float('$NODE_LOSS'),'replay_start_s':$START_S,'replay_dur_s':$DUR_S,'hub_container':'cpu 0, 512 MB','node_container':'1 cpu each, 600 MB, mock TTS (PC timings, 2 threads)'}))")
python sim/analyze_run.py $OUT --config "$CFG" > $OUT/analyze.txt 2>&1 || echo "analyze failed: see $OUT/analyze.txt"
echo "[$(date -u +%H:%M:%S)] $TAG done"
