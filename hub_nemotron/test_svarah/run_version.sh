#!/usr/bin/env bash
# Run the 28-clip stream through one hub image version and collect outputs.
#   bash hub_nemotron/test_svarah/run_version.sh v1|v2
# Starts a fresh container (same flags as the README), waits for healthy,
# streams, saves logs, then stops and removes ONLY that container.
set -euo pipefail
export MSYS_NO_PATHCONV=1
V="$1"
T=D:/gemma-translator/hub_nemotron/test_svarah
OUT="/d/gemma-translator/hub_nemotron/test_svarah/runs/$V"
rm -rf "$OUT"; mkdir -p "$OUT/logs"
docker network inspect hubnet >/dev/null 2>&1 || docker network create hubnet >/dev/null
CID=$(docker run -d --name "hub-nemotron-$V" --network hubnet --network-alias hub \
  --cpuset-cpus="0,2,4,6" --memory=6g --memory-swap=6g \
  --env-file D:/gemma-translator/hub_nemotron/hub.env \
  -v "D:/gemma-translator/hub_nemotron/models:/models:ro" -v "$T/runs/$V/logs:/logs" \
  "hub-nemotron:$V")
trap 'docker stop -t 5 "$CID" >/dev/null 2>&1; docker rm "$CID" >/dev/null 2>&1' EXIT
for i in $(seq 1 600); do
  [ "$(docker inspect -f '{{.State.Health.Status}}' "$CID")" = healthy ] && break
  [ "$(docker inspect -f '{{.State.Running}}' "$CID")" = true ] || { docker logs "$CID" | tail; exit 1; }
  sleep 0.3
done
echo "[$V] healthy"
docker run --rm --network hubnet --cpuset-cpus=8-15 -v "$T:/t" -w /t "hub-nemotron:$V" \
  python /t/run_stream.py --host hub --wav /t/set30/stream.wav --out "/t/runs/$V"
docker logs "$CID" > "$OUT/container.log" 2>&1
echo "[$V] done"
