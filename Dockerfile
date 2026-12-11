# Headless realtime translation backend: English speech in, German / Spanish /
# French text and speech out (Whisper small.en -> Mozilla translation ->
# Piper). No UI is built or served here; the React frontend runs separately
# (`npm run dev` in frontend/) and connects to
#   ws://<host>:3001    realtime streaming (backend/realtime.py)
#   http://<host>:3000  /health
#
# Stage 1: build the Bergamot translator (browsermt/bergamot-translator, the
# Marian-based engine behind Firefox Translations) as a Python 3.12 wheel for
# backend/mozilla_mt.py. PyPI only has wheels up to Python 3.10, so it is
# compiled here. Two fixes for this toolchain: GCC 12 trips Marian's -Werror
# on intgemm's AVX-512 intrinsics, and the bundled pybind11 predates Python
# 3.11 (swapped for v2.13.6; the build's own submodule refresh is turned off
# so it stays swapped).
FROM python:3.12-slim-bookworm AS bergamot
ARG BERGAMOT_COMMIT=9271618ebbdc5d21ac4dc4df9e72beb7ce644774
RUN apt-get update \
    && apt-get install -y --no-install-recommends git cmake g++ make libopenblas-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/browsermt/bergamot-translator /src \
    && cd /src && git checkout "$BERGAMOT_COMMIT" \
    && git submodule update --init --recursive \
    && sed -i 's/-Werror;//' 3rd_party/marian-dev/CMakeLists.txt \
    && rm -rf 3rd_party/pybind11 \
    && git clone -q --depth 1 --branch v2.13.6 https://github.com/pybind/pybind11 3rd_party/pybind11
WORKDIR /src
# Portable baseline; intgemm picks AVX2/AVX-512 kernels at runtime. OpenBLAS
# is required: Marian uses it for its float matrix products.
RUN pip install --no-cache-dir setuptools wheel \
    && case "$(uname -m)" in aarch64) ARCH=armv8-a ;; *) ARCH=x86-64-v2 ;; esac \
    && CMAKE_ARGS=-DGIT_SUBMODULE=OFF BUILD_ARCH=$ARCH CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) \
       pip wheel --no-build-isolation --no-deps -w /wheels .

# Stage 2: runtime (Debian 12 Bookworm + Python 3.12, as on a Raspberry Pi 5)
FROM python:3.12-slim-bookworm
WORKDIR /app

# Models (Whisper, translation packs, Piper voices) download on first use
# into HOME=/data; mount a volume there to keep them.
ENV PYTHONUNBUFFERED=1 \
    HOME=/data \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

# libopenblas0: runtime BLAS for the Bergamot translator
RUN apt-get update \
    && apt-get install -y --no-install-recommends libopenblas0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data

COPY backend/requirements.txt backend/
RUN pip install -r backend/requirements.txt
RUN --mount=type=bind,from=bergamot,source=/wheels,target=/wheels \
    pip install /wheels/bergamot-*.whl

COPY backend/server.py backend/realtime.py backend/mozilla_mt.py backend/

VOLUME ["/data"]
EXPOSE 3000 3001

CMD ["python", "backend/server.py"]
