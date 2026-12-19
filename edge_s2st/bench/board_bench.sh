#!/usr/bin/env bash
# One command for any machine: per-voice tests, a trace-driven node run, a 30-minute thermal soak,
# and system info (CPU, cores, frequencies, governor, RAM, OS, temperatures before and after).
# Writes results/boards/<board-name>.json; re-running resumes (finished cases are skipped).
#
#   bash bench/board_bench.sh BOARD-NAME [extra args for bench/board_bench.py]
# Examples:
#   on a Raspberry Pi 5:     bash bench/board_bench.sh pi5-8gb --threads 1 2 4
#   on a Radxa Cubie A7Z:    bash bench/board_bench.sh cubie-a7z-1gb --cpus 6,7      # the two Cortex-A76 cores
#   on the PC (container):   bash bench/board_bench.sh --pc pc-container-2c          # see below
# Needs: python3 with numpy, onnxruntime, piper-tts, soundfile; espeak-ng; the models under
# $TTS_MODEL_DIR (default /data/models/tts); results/boards/bench_texts.json; results/sim/traces.json.
# The script never changes clocks, governors or power settings; it only reads them.
set -u
cd "$(dirname "$0")/.."
if [ "${1:-}" = "--pc" ]; then
  # PC stand-in for a 2-big-core node: 2 physical cores, 1 GB board budget (600 MB), labelled "simulated".
  shift; NAME=${1:-pc-container-2c}; shift || true
  ROOT=$(pwd -W 2>/dev/null || pwd)
  exec env MSYS_NO_PATHCONV=1 docker run --rm --name s2s-bench --cpuset-cpus=8,10 --memory=600m --memory-swap=600m \
    -v edge-s2st:/data -v "$ROOT:/work" -w /work edge-s2st:sim \
    python bench/board_bench.py --board "$NAME" --kind simulated \
    --note "x86 PC container: i7-11800H, 2 physical cores (cpus 8,10), 600 MB limit; boost on, not clock-matched" "$@"
fi
NAME=${1:?board name}; shift
exec python3 bench/board_bench.py --board "$NAME" --kind measured "$@"
