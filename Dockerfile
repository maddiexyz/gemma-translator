# Headless backend: accepts streamed audio, transcribes, translates and
# synthesizes speech. No UI is built or served here; the React frontend runs
# separately (e.g. `npm run dev` in frontend/ on the desktop) and connects to
#   ws://<host>:3001  realtime streaming (backend/realtime.py)
#   http://<host>:3000  /api/stt, /api/tts, /proxy (batch fallback), /health
#
# Stage 1: build antirez/qwen-asr (pure C Qwen3-ASR engine, MIT) as a shared
# library for STT_ENGINE=qwen3. Pinned commit; built for a portable CPU
# baseline (not -march=native): x86-64-v3 (AVX2) or the Pi 5's Cortex-A76.
FROM python:3.12-slim-bookworm AS qwen-asr
ARG QWEN_ASR_COMMIT=924694251d9e
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev libopenblas-dev git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/antirez/qwen-asr /src \
    && cd /src && git checkout "$QWEN_ASR_COMMIT" \
    && case "$(uname -m)" in \
         x86_64) ARCH_FLAGS="-march=x86-64-v3" ;; \
         aarch64) ARCH_FLAGS="-mcpu=cortex-a76" ;; \
         *) ARCH_FLAGS="" ;; \
       esac \
    && gcc -O3 $ARCH_FLAGS -ffast-math -DUSE_BLAS -DUSE_OPENBLAS -I/usr/include/openblas -fPIC -shared \
         qwen_asr.c qwen_asr_kernels.c qwen_asr_kernels_generic.c qwen_asr_kernels_neon.c \
         qwen_asr_kernels_avx.c qwen_asr_audio.c qwen_asr_encoder.c qwen_asr_decoder.c \
         qwen_asr_tokenizer.c qwen_asr_safetensors.c \
         -o /libqwen_asr.so -lopenblas -lm -lpthread \
    && cp LICENSE /libqwen_asr.LICENSE

# Stage 2: minimal Pi-equivalent runtime (Debian 12 Bookworm + Python 3.12)
FROM python:3.12-slim-bookworm
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    HOME=/data \
    PIP_NO_CACHE_DIR=1 \
    MODEL_NAME=gemma4-e2b \
    HF_REPO=litert-community/gemma-4-E2B-it-litert-lm \
    MODEL_FILE=gemma-4-E2B-it.litertlm \
    CACTUS_TELEMETRY=0 \
    HF_HUB_DISABLE_TELEMETRY=1

# libvulkan1 is dynamically linked by litert-lm's liblitert-lm.so;
# libopenblas0 by the qwen-asr library (STT_ENGINE=qwen3)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libvulkan1 libopenblas0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data

COPY backend/requirements.txt backend/
RUN pip install -r backend/requirements.txt

COPY --from=qwen-asr /libqwen_asr.so /libqwen_asr.LICENSE /opt/qwen-asr/
COPY backend/server.py backend/realtime.py backend/qwen3_asr.py backend/

COPY <<'EOF' /usr/local/bin/entrypoint.sh
#!/bin/sh
set -eu

cleanup() {
    trap - INT TERM EXIT
    [ -n "${IMPORT_PID:-}" ] && kill "$IMPORT_PID" 2>/dev/null || true
    [ -n "${LITERT_PID:-}" ] && kill "$LITERT_PID" 2>/dev/null || true
    [ -n "${API_PID:-}" ] && kill "$API_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

if ! litert-lm list 2>/dev/null | awk -v m="$MODEL_NAME" '$1 == m { found = 1 } END { exit !found }'; then
    echo "[entrypoint] Model '$MODEL_NAME' not found. Downloading from $HF_REPO..."
    litert-lm import --from-huggingface-repo "$HF_REPO" "$MODEL_FILE" "$MODEL_NAME" &
    IMPORT_PID=$!
    wait "$IMPORT_PID"
    IMPORT_PID=""
fi

echo "[entrypoint] Starting litert-lm on port 9379..."
litert-lm serve &
LITERT_PID=$!

python - "$LITERT_PID" <<'PY'
import os, socket, sys, time
pid = int(sys.argv[1])
for i in range(60):
    try:
        with socket.create_connection(("127.0.0.1", 9379), timeout=1):
            print(f"[entrypoint] litert-lm ready after {i + 1}s.", flush=True)
            sys.exit(0)
    except OSError:
        try:
            os.kill(pid, 0)
        except OSError:
            print("[entrypoint] litert-lm process exited unexpectedly.", file=sys.stderr)
            sys.exit(1)
        time.sleep(1)
print("[entrypoint] Timed out waiting for litert-lm on port 9379.", file=sys.stderr)
sys.exit(1)
PY

echo "[entrypoint] Starting backend/server.py on port 3000..."
python backend/server.py &
API_PID=$!

# Exit if either process stops
while kill -0 "$LITERT_PID" 2>/dev/null && kill -0 "$API_PID" 2>/dev/null; do
    sleep 1
done
echo "[entrypoint] A child process exited. Shutting down."
exit 1
EOF

RUN chmod +x /usr/local/bin/entrypoint.sh

VOLUME ["/data"]
EXPOSE 3000 3001

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
