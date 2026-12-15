# syntax=docker/dockerfile:1
# Offline translation hub: English speech in on :9001 (Nemotron streaming ASR),
# French speech out on :9002, German speech out on :9003.
# Models are NOT baked in: run setup_models.sh, then mount the folder at /models.
#
#   docker build --platform linux/amd64 -t hub-nemotron:latest hub_nemotron
#
# arm64 (not built or tested here): every Python package used has a
# manylinux aarch64 wheel on PyPI (ctranslate2 4.9.2, piper-tts 1.9.1,
# onnxruntime 1.32.0, sentencepiece, numpy), so this should work:
#   docker buildx build --platform linux/arm64 -t hub-nemotron:arm64 hub_nemotron
# The Garnet-Owl export's README states "Any modern x86-64 CPU with AVX2";
# whether its INT4 graph runs on ARM onnxruntime is NOT verified (TODO).

FROM python:3.12-slim-bookworm
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    HUB_MODELS=/models HUB_RUN=/run/hub HUB_LOGS=/logs \
    HUB_ASR_CPUS=0,2 HUB_ASR_THREADS=2 \
    HUB_WORKER_CPUS=4,6 HUB_BROKER_CPUS=4,6 HUB_MT_THREADS=1 HUB_TTS_THREADS=1 \
    HUB_CHANNELS=fr:fr,de:de HUB_PORTS=fr=9002,de=9003 \
    ASR_CHUNK_MS=560 ASR_PAUSE_S=0.6 ASR_FLUSH_S=0.75 ASR_PREROLL_S=0.3 ASR_RESET_S=0 ASR_FEED_MODE=gated \
    ASR_WORD_TIMEOUT_S=1.2 ASR_ONSET_FRAMES=2 GATE_MIN_RMS=0.01 GATE_NOISE_MULT=3.0 \
    GATE_MODE=energy SILERO_THRESHOLD=0.5 \
    SEG_PUNCT=1 SEG_MIN_WORDS_SHORT_PAUSE=6 SEG_LONG_PAUSE_S=1.2 SEG_MAX_WORDS=12 SEG_MAX_AGE_S=4 \
    SEG_HARD_WORDS=20 SEG_HARD_AGE_S=8 SEG_STRIP_FILLERS=1 \
    MT_BEAM=4 TTS_MAX_BACKLOG_S=5 HUB_LEAD_S=0.1 \
    WEB_HTTP_PORT=8080 WEB_HTTPS_PORT=8443 WEB_CERT_DIR=/certs WEB_STATIC=/app/web
COPY requirements.txt /tmp/requirements.txt
# openssl: the web app creates a self-signed HTTPS certificate on first start
RUN apt-get update && apt-get install -y --no-install-recommends openssl \
    && rm -rf /var/lib/apt/lists/* \
    && pip install -r /tmp/requirements.txt && mkdir -p /run/hub /logs /models /certs
COPY hub /app/hub
COPY web /app/web
COPY supervisord.conf /etc/hub/supervisord.conf
WORKDIR /app
VOLUME ["/models", "/logs", "/certs"]
# 8080/8443: web app (browsers). 9001-9003: raw TCP for send_audio.py / listen.py.
EXPOSE 8080 8443 9001 9002 9003
# Healthy = all ports (hub + web app) accept connections; each opens only after its
# models are loaded and a warm-up inference has run.
HEALTHCHECK --interval=5s --start-period=180s --start-interval=1s --timeout=2s --retries=3 \
  CMD ["python", "-m", "hub.healthcheck"]
CMD ["supervisord", "-n", "-c", "/etc/hub/supervisord.conf"]
