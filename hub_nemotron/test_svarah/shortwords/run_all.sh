#!/usr/bin/env bash
# v2 baseline vs v3 variants on the short-word stream, then v3 on the 28-clip set30 stream.
set -u
cd "$(dirname "$0")"
bash run_config.sh v2_old v2 -e ASR_FLUSH_S=0.75 -e ASR_RESET_S=5
bash run_config.sh v3_gated v3
bash run_config.sh v3_continuous v3 -e ASR_FEED_MODE=continuous
bash run_config.sh v3_silero v3 -e GATE_MODE=silero
WAV=/t/set30/stream.wav bash run_config.sh set30_v3_gated v3
WAV=/t/set30/stream.wav bash run_config.sh set30_v3_continuous v3 -e ASR_FEED_MODE=continuous
echo ALL_DONE
