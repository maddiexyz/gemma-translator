#!/usr/bin/env bash
# Functional (not timing) checks of the edge_s2st runtime: x86 reference in edge-s2st:asr
# (= edge-s2st:dev + moonshine-voice) and linux/arm64 in edge-s2st:arm64 under Docker Desktop's
# QEMU user-mode emulation with the Raspberry Pi 5 CPU model (QEMU_CPU=cortex-a76). The hub (Pi 5)
# and the Cortex-A76 node boards share this instruction set.
#
# usage (Git Bash): edge_s2st/arm/run_checks.sh build|x86|a76|a72|max|ort3|server|controls|compare|all
#   build    docker buildx build of docker/Dockerfile.arm64 -> edge-s2st:arm64
#   x86      all checks on x86 (reference for the token-by-token / waveform / transcript diffs)
#   a76      all checks on arm64, QEMU_CPU=cortex-a76 (Pi 5 feature set: ... asimddp, no SVE/i8mm/bf16)
#   a72      cpu + kernels on arm64, QEMU_CPU=cortex-a72 (ARMv8.0: no DotProd, no FP16 arithmetic)
#   max      cpu + kernels on arm64, QEMU_CPU=max = QEMU's default model (SVE2, i8mm, bf16, SME2 ...)
#   ort3     the hub's MT engine (NLLBMultiORT3) on nllb600m-v3t .int8 and .int4, x86 and arm64-a76
#            (v3t was the model at the time; the shipped one is now nllb600m-v3k3x, see arm/NOTES.md)
#   server   server unit/integration tests + import of the runtime modules of the earlier single-box
#            design (s2st.device, pipeline, MT, TTS, ASR, server.*), arm64-a76; s2st.hub, s2st.net
#            and sim/node.py are not included
#   controls same-platform int8 sensitivity controls on x86 (mt_numerics.py, ORT_ENABLE_BASIC MT run)
#   compare  arm/compare.py: x86 vs arm64-a76 (mt, tts, asr, ort3 mt) and the cross-CPU kernel diff
# Results: edge_s2st/arm/results/<tag>/*.json; arrays and WAVs: /data/arm_check/<tag>/ (volume).
# Every ASR model runs in its own python process (a crash in one model cannot hide the others).
# Run one at a time: every container is --cpus=6 --memory=6g. Timings under QEMU are meaningless.
set -euo pipefail
P="D:/gemma-translator/edge_s2st"
COMMON=(--rm --cpus=6 --memory=6g -v edge-s2st:/data -v gemma-data:/gd:ro -v "$P:/work" -w /work)
ARM=(--platform linux/arm64 -e QEMU_CPU=cortex-a76)
ASR_MODELS="nemotron-560 nemotron-160 parakeet-unified-560 parakeet-unified-240 fastconformer-80 \
fastconformer-480 fastconformer-ctc-80 zipformer-20m moonshine-tiny moonshine-small nemotron-int4"
ORT3=(--checks mt --mt-engine ort3 --mt-dir /data/models/nllb600m-v3t)

arm() {  # $1 QEMU cpu model, $2 tag, $3 checks, $4 "asr" to run the ASR loop
  local loop=""
  [ "${4:-}" = asr ] && loop="&& for m in $ASR_MODELS; do python arm/functional_check.py --tag $2 --checks asr --asr-models \$m; done"
  MSYS_NO_PATHCONV=1 docker run --name "es2-arm-$2" --platform linux/arm64 -e "QEMU_CPU=$1" "${COMMON[@]}" \
    edge-s2st:arm64 sh -c "grep -m1 Features /proc/cpuinfo && python arm/functional_check.py --tag $2 --checks $3 --espeak $loop"
}

case "${1:-all}" in
  build) cd "$P/.." && docker buildx build --platform linux/arm64 -f edge_s2st/docker/Dockerfile.arm64 \
           -t edge-s2st:arm64 --load edge_s2st/docker ;;
  x86) MSYS_NO_PATHCONV=1 docker run --name es2-arm-x86 "${COMMON[@]}" edge-s2st:asr \
         python arm/functional_check.py --tag x86 --checks cpu,mt,tts,kernels,asr --espeak ;;
  a76) arm cortex-a76 arm64-a76 cpu,mt,tts,kernels asr ;;
  a72) arm cortex-a72 arm64-a72 cpu,kernels ;;
  max) arm max arm64-max cpu,kernels ;;   # "max" = QEMU's default CPU model (the image sets cortex-a76)
  ort3)
    for v in .int8 .int4; do
      MSYS_NO_PATHCONV=1 docker run --name es2-arm-ort3-x86 "${COMMON[@]}" edge-s2st:dev \
        python arm/functional_check.py --tag x86 "${ORT3[@]}" --mt-variant "$v"
      MSYS_NO_PATHCONV=1 docker run --name es2-arm-ort3-a76 "${ARM[@]}" "${COMMON[@]}" edge-s2st:arm64 \
        python arm/functional_check.py --tag arm64-a76 "${ORT3[@]}" --mt-variant "$v"
    done ;;
  server)
    MSYS_NO_PATHCONV=1 docker run --name es2-arm-server "${ARM[@]}" "${COMMON[@]}" edge-s2st:arm64 sh -c '
      python -c "import platform, s2st.device, s2st.pipeline, s2st.mt_nllb_ort2, s2st.mt_nllb_ort3, s2st.tts, s2st.asr
import s2st.segmenter, s2st.postproc, server, server.demo_publisher, server.codecs, sounddevice
print(\"imports ok on\", platform.machine(), \"|\", server.codecs.opus_version(), \"|\", sounddevice.get_portaudio_version())" &&
      python -m unittest -v server.tests.test_units server.tests.test_integration' ;;
  controls)
    MSYS_NO_PATHCONV=1 docker run --name es2-arm-controls "${COMMON[@]}" edge-s2st:dev sh -c \
      "python arm/mt_numerics.py && python arm/mt_numerics.py --tts && \
       python arm/functional_check.py --tag x86-basic --checks mt --mt-opt-level basic" ;;
  compare)
    run() { MSYS_NO_PATHCONV=1 docker run --name es2-arm-compare "${COMMON[@]}" edge-s2st:dev python arm/compare.py "$@"; }
    run --a x86 --b arm64-a76
    run --a x86 --b x86-basic --checks mt
    for n in mt_ort3_nllb600m-v3t_int8 mt_ort3_nllb600m-v3t_int4; do run --a x86 --b arm64-a76 --mt-name "$n" --checks mt; done
    run --kernels arm64-a76,arm64-a72,arm64-max,x86 ;;
  all) for s in x86 a76 a72 max ort3 server controls compare; do "$0" "$s"; done ;;
  *) echo "usage: $0 build|x86|a76|a72|max|ort3|server|controls|compare|all" >&2; exit 2 ;;
esac
