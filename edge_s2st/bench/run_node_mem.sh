#!/usr/bin/env bash
# Node memory-cap sweep (bench/node_mem.py) on the x86 proxy.
# Caps: 380 MB (Zero 2 W case), 600 MB (1 GB board), 1400 MB (2 GB board); swap off (memory-swap = memory).
# Cores: 1 (cpu 0) and 2 (cpus 0,2 = two physical cores; SMT siblings are 0-1, 2-3, ...).
# Runs that are killed are re-run with swap allowed (memory-swap = cap + 1024 MB) in a second pass.
# Numbers: x86 proxy, boost on, not clock-matched: faster than any candidate node.
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd -W 2>/dev/null || pwd)
OUT=results/node/runs.jsonl
mkdir -p results/node logs
others=$(docker ps --format '{{.Names}}' | grep -v '^es2-nodemem' || true)
if [ -n "$others" ]; then echo "REFUSING: other containers are running: $others"; exit 2; fi
stamp() { echo "[$(date -u +%H:%M:%S)] $*"; }

for cores in 1 2; do
  CPUS=$([ $cores = 1 ] && echo 0 || echo 0,2)
  for cap in 1400 600 380; do
    stamp "cap ${cap} MB, ${cores} core(s), swap off"
    MSYS_NO_PATHCONV=1 docker run --rm --name es2-nodemem-${cap}-${cores} --cpuset-cpus=$CPUS \
      --memory=${cap}m --memory-swap=${cap}m -v edge-s2st:/data -v "$ROOT:/work" -w /work edge-s2st:dev \
      python bench/node_mem.py sweep --threads $cores --tag cap${cap}_${cores}c --out $OUT
  done
done

# pass 2: killed runs again with swap allowed
python - "$OUT" > results/node/killed.txt <<'EOF'
import json, sys
seen = {}
for l in open(sys.argv[1], encoding="utf-8"):
    j = json.loads(l)
    if j["tag"].endswith("_swap"):
        continue
    seen[(j["tag"], j["voice"], j["text"], j["mode"])] = j["status"]
for (tag, v, t, m), s in seen.items():
    if s != "ok":
        print(tag, f"{v}/{t}/{m}")
EOF
stamp "killed/failed runs: $(wc -l < results/node/killed.txt)"
for tag in $(cut -d' ' -f1 results/node/killed.txt | sort -u); do
  cap=${tag#cap}; cap=${cap%%_*}; cores=${tag##*_}; cores=${cores%c}
  CPUS=$([ $cores = 1 ] && echo 0 || echo 0,2)
  only=$(grep "^$tag " results/node/killed.txt | cut -d' ' -f2 | paste -sd, -)
  stamp "swap pass: $tag ($only)"
  MSYS_NO_PATHCONV=1 docker run --rm --name es2-nodemem-${cap}-${cores}-swap --cpuset-cpus=$CPUS \
    --memory=${cap}m --memory-swap=$((cap + 1024))m -v edge-s2st:/data -v "$ROOT:/work" -w /work edge-s2st:dev \
    python bench/node_mem.py sweep --threads $cores --tag ${tag}_swap --only "$only" --out $OUT
done
stamp "done"
