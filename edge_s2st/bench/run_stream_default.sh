#!/usr/bin/env bash
# Streaming-default comparison (bench/node_mem.py): per voice and text, interleaved modes
#   whole    one-pass synthesis
#   s32      the old streaming setup: 32-frame windows
#   jump128  32-frame first window, then 128-frame windows
#   grow128  32-frame first window, then 64, then 128-frame windows (the new default, STREAM_* in s2st/tts.py)
# cap 1400 MB on 1 core (cpu 0) and 2 cores (cpus 0,2); then the two new setups at cap 380 MB, 1 core (fit check).
# x86 PC, boost on, not clock-matched: faster than any candidate node.
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd -W 2>/dev/null || pwd)
OUT=results/node/stream_default.jsonl
others=$(docker ps --format '{{.Names}}' | grep -v '^es2-nodemem' || true)
if [ -n "$others" ]; then echo "REFUSING: other containers are running: $others"; exit 2; fi
stamp() { echo "[$(date -u +%H:%M:%S)] $*"; }
run() {  # cap cores modes...
  cap=$1; cores=$2; shift 2
  CPUS=$([ $cores = 1 ] && echo 0 || echo 0,2)
  stamp "cap ${cap} MB, ${cores} core(s): $*"
  MSYS_NO_PATHCONV=1 docker run --rm --name es2-nodemem-sd-${cap}-${cores} --cpuset-cpus=$CPUS \
    --memory=${cap}m --memory-swap=${cap}m -v edge-s2st:/data -v "$ROOT:/work" -w /work edge-s2st:dev \
    python bench/node_mem.py sweep --threads $cores --tag sd_cap${cap}_${cores}c --modes "$@" --out $OUT
}
run 1400 1 whole s32 jump128 grow128
run 1400 2 whole s32 jump128 grow128
run 380 1 jump128 grow128
stamp done
