#!/usr/bin/env bash
# Stream shortwords/stream.wav through one hub image + setting overrides; save the logs.
#   bash run_config.sh <name> <image tag> [-e KEY=VALUE ...]
# Same container flags as the README (hub.env, cpuset 0,2,4,6, 6 GB). Stops and removes
# only its own container.
set -euo pipefail
export MSYS_NO_PATHCONV=1
NAME="$1"; TAG="$2"; shift 2
T=D:/gemma-translator/hub_nemotron/test_svarah
OUT="/d/gemma-translator/hub_nemotron/test_svarah/shortwords/runs/$NAME"
rm -rf "$OUT"; mkdir -p "$OUT/logs"
docker network inspect hubnet >/dev/null 2>&1 || docker network create hubnet >/dev/null
CID=$(docker run -d --name "hub-sw-$NAME" --network hubnet --network-alias hub \
  --cpuset-cpus="0,2,4,6" --memory=6g --memory-swap=6g \
  --env-file D:/gemma-translator/hub_nemotron/hub.env "$@" \
  -v "D:/gemma-translator/hub_nemotron/models:/models:ro" -v "$T/shortwords/runs/$NAME/logs:/logs" \
  "hub-nemotron:$TAG")
trap 'docker stop -t 5 "$CID" >/dev/null 2>&1; docker rm "$CID" >/dev/null 2>&1' EXIT
for i in $(seq 1 900); do
  [ "$(docker inspect -f '{{.State.Health.Status}}' "$CID")" = healthy ] && break
  [ "$(docker inspect -f '{{.State.Running}}' "$CID")" = true ] || { docker logs "$CID" | tail; exit 1; }
  sleep 0.3
done
echo "[$NAME] healthy"
WAV="${WAV:-/t/shortwords/stream.wav}"
docker run --rm --network hubnet --cpuset-cpus=8-15 -v "$T:/t" -w /t "hub-nemotron:$TAG" \
  python /t/run_stream.py --host hub --wav "$WAV" --out "/t/shortwords/runs/$NAME"
docker logs "$CID" > "$OUT/container.log" 2>&1
echo "[$NAME] done"
