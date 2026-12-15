#!/usr/bin/env bash
# Every config streams the same 7-minute lecture-like stream (lecture/stream.wav) through the
# hub in real time. Overrides go on top of hub.env (v3 defaults: gated, flush 1.5 s, no reset,
# energy gate). v2 = the hub before the v3 fixes.
set -u
cd "$(dirname "$0")"
run() { echo "=== $1 $(date +%H:%M:%S)"; bash run_config.sh "$@" 2>&1 | grep -E "healthy|done|sent|Error|error" ; }
run c1_v2_baseline        v2 -e ASR_FLUSH_S=0.75 -e ASR_RESET_S=5
run c2_gated_reset_flush15 v3 -e ASR_RESET_S=5
run c3_gated_ctx_flush075 v3 -e ASR_FLUSH_S=0.75
run c4_gated_ctx_flush15  v3
run c5_continuous         v3 -e ASR_FEED_MODE=continuous
run c6_continuous_silero  v3 -e ASR_FEED_MODE=continuous -e GATE_MODE=silero
run c7_gated_ctx_silero   v3 -e GATE_MODE=silero
echo ALL_DONE $(date +%H:%M:%S)
