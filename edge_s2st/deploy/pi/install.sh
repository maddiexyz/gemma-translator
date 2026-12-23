#!/usr/bin/env bash
# Install the edge S2ST hub software (s2st.hub: ASR + NLLB + text multicast to the node boards)
# on Raspberry Pi OS 64-bit (Bookworm 12 or Trixie 13), Raspberry Pi 5. Untested on hardware.
# Run on the Pi as root:   sudo ./install.sh [options]
#
#   1. apt packages (Python venv, libsndfile, libopus, espeak-ng, ALSA tools, NetworkManager bits)
#   2. system user "s2st" (in group "audio"), app copy in $PREFIX/app, venv in $PREFIX/venv
#   3. Python wheels from requirements-pi.txt, binary wheels only (nothing compiles on the Pi)
#   4. models into $DATA/models: copied from a directory / rsync source (--models-from) that was
#      built on the development machine, and/or fetched on the Pi with the project's fetch
#      scripts (--fetch asr,tts,eval; needs internet once). The hub needs no TTS voices.
#   5. /etc/default/s2st (settings) and the systemd unit s2st.service (enabled, started)
# The Wi-Fi access point is a separate step: sudo ./hotspot.sh --help
#
# Options
#   --prefix DIR        install root (default /opt/s2st)
#   --data DIR          data root holding models/ and hf/ (default /data; the project's scripts
#                       default to /data/models and HF_HOME=/data/hf, the same layout as the
#                       Docker volume used for development)
#   --models-from SRC   copy prebuilt models: a local directory (USB stick) or user@host:/path
#                       (rsync over ssh). Contents land in $DATA/models/
#   --fetch LIST        run project fetch scripts on the Pi, comma list of: asr, tts, eval
#                       (tools/fetch_asr.py, tools/fetch_tts.py, tools/fetch_eval_data.py)
#   --asr-args "ARGS"   extra arguments for tools/fetch_asr.py (default "--int4-from-hf": there
#                       is no gemma-data volume on the Pi; add e.g. "--only nemotron-int4,...")
#   --tts-args "ARGS"   extra arguments for tools/fetch_tts.py
#   --no-service        do not install / start the systemd unit
#   --no-apt            skip apt (offline re-install)
#   --wheelhouse DIR    install wheels from a local directory only (offline install; build it
#                       online with: pip download --only-binary=:all: --platform manylinux_2_28_aarch64
#                       --python-version 3.11 -r requirements-pi.txt -d DIR)
#   --dry-run           print what would be done
set -euo pipefail

PREFIX=/opt/s2st
DATA=/data
MODELS_FROM=""
FETCH=""
ASR_ARGS="--int4-from-hf"
TTS_ARGS=""
SERVICE=1
APT=1
WHEELHOUSE=""
DRY=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_SRC="$(cd "$HERE/../.." && pwd)"          # the edge_s2st project directory

usage() { sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --models-from) MODELS_FROM="$2"; shift 2 ;;
    --fetch) FETCH="$2"; shift 2 ;;
    --asr-args) ASR_ARGS="$2"; shift 2 ;;
    --tts-args) TTS_ARGS="$2"; shift 2 ;;
    --no-service) SERVICE=0; shift ;;
    --no-apt) APT=0; shift ;;
    --wheelhouse) WHEELHOUSE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done

run() { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
say() { printf '\n== %s\n' "$*"; }

# ----------------------------------------------------------------------------- checks
[ "$DRY" = 1 ] || [ "$(id -u)" = 0 ] || { echo "run as root: sudo $0 $*" >&2; exit 1; }
ARCH="$(uname -m)"
[ "$ARCH" = aarch64 ] || echo "WARNING: $ARCH is not aarch64; the pinned wheels target 64-bit Raspberry Pi OS." >&2
. /etc/os-release 2>/dev/null || true
case "${VERSION_CODENAME:-}" in
  bookworm|trixie) ;;
  *) echo "WARNING: tested for Raspberry Pi OS Bookworm/Trixie, found '${VERSION_CODENAME:-unknown}'." >&2 ;;
esac
MODEL="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)"
case "$MODEL" in
  *"Raspberry Pi 5"*) ;;
  *) echo "WARNING: board is '$MODEL', not a Raspberry Pi 5." >&2 ;;
esac
[ -f "$APP_SRC/server/app.py" ] || { echo "cannot find the project next to this script ($APP_SRC)" >&2; exit 1; }

# ----------------------------------------------------------------------------- 1. apt
if [ "$APT" = 1 ]; then
  say "apt packages"
  run apt-get update
  # libportaudio2: USB-microphone capture for s2st.hub --input alsa (run_alsa in s2st/device.py);
  # alsa-utils: arecord/alsamixer for the microphone; libsndfile1: soundfile; network-manager +
  # dnsmasq-base: the access point (hotspot.sh); iw/rfkill: radio checks; qrencode: join QR codes;
  # openssl: optional HTTPS for the demo speaker page. libopus0 (Opus for the web app,
  # server/codecs.py; the import check below also loads it) and espeak-ng (eSpeak voices) are needs
  # of the earlier single-box design; the hub sends text only and its voices run on the node boards.
  run env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip ca-certificates curl rsync jq \
    libopus0 libsndfile1 libgomp1 espeak-ng alsa-utils libportaudio2 \
    network-manager dnsmasq-base iw rfkill qrencode openssl
fi

# ----------------------------------------------------------------------------- 2. user + files
say "user, directories, application"
if ! id s2st >/dev/null 2>&1; then
  run useradd --system --home-dir "$PREFIX" --shell /usr/sbin/nologin --user-group s2st
fi
run usermod -a -G audio s2st
run mkdir -p "$PREFIX/app" "$DATA/models" "$DATA/hf" /var/lib/s2st
run rsync -a --delete --exclude '__pycache__' --exclude 'results/' --exclude '.git' \
  "$APP_SRC/" "$PREFIX/app/"
run chown -R s2st:s2st "$DATA" /var/lib/s2st
run chown -R root:root "$PREFIX/app"

# ----------------------------------------------------------------------------- 3. venv + wheels
say "Python virtual environment"
PY="$(command -v python3)"
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), sys.version' \
  || { echo "need Python >= 3.10" >&2; exit 1; }
run "$PY" -m venv "$PREFIX/venv"
PIP="$PREFIX/venv/bin/pip"
if [ -n "$WHEELHOUSE" ]; then
  run "$PIP" install --no-index --find-links "$WHEELHOUSE" --only-binary=:all: -r "$HERE/requirements-pi.txt"
else
  run "$PIP" install --upgrade pip
  run "$PIP" install --only-binary=:all: -r "$HERE/requirements-pi.txt"
fi
if [ -n "$FETCH" ]; then
  run "$PIP" install --only-binary=:all: huggingface_hub
fi
say "import check"
run env S2ST_APP="$PREFIX/app" "$PREFIX/venv/bin/python" - <<'EOF'
import importlib, os, sys
mods = ["onnxruntime", "sherpa_onnx", "sentencepiece", "numpy", "soundfile", "soxr", "aiohttp", "piper", "psutil"]
for m in mods:
    v = getattr(importlib.import_module(m), "__version__", "?")
    print(f"  {m:13s} {v}")
sys.path.insert(0, os.environ["S2ST_APP"])
from server.codecs import opus_version
print("  libopus      ", opus_version())
import onnxruntime as ort
print("  ORT providers", ort.get_available_providers())
EOF

# ----------------------------------------------------------------------------- 4. models
if [ -n "$MODELS_FROM" ]; then
  say "copy models from $MODELS_FROM"
  run rsync -a --info=progress2 "${MODELS_FROM%/}/" "$DATA/models/"
  run chown -R s2st:s2st "$DATA/models"
fi
if [ -n "$FETCH" ]; then
  say "fetch models on the device: $FETCH"
  IFS=',' read -r -a items <<< "$FETCH"
  for it in "${items[@]}"; do
    case "$it" in
      asr) script=tools/fetch_asr.py; extra="$ASR_ARGS" ;;
      tts) script=tools/fetch_tts.py; extra="$TTS_ARGS" ;;
      eval) script=tools/fetch_eval_data.py; extra="" ;;
      *) echo "unknown --fetch item '$it' (asr, tts, eval)" >&2; exit 2 ;;
    esac
    if [ -f "$PREFIX/app/$script" ]; then
      run runuser -u s2st -- env HF_HOME="$DATA/hf" ASR_MODELS="$DATA/models/asr" TTS_MODEL_DIR="$DATA/models/tts" \
        "$PREFIX/venv/bin/python" "$PREFIX/app/$script" $extra
    else
      echo "  $script not in this project version; skipped" >&2
    fi
  done
  echo "NOTE: the NLLB ONNX export (tools/fetch_nllb.py + export/quantize) needs torch and ~8 GB RAM;"
  echo "      build it on the development machine and use --models-from (see README.md)."
fi
if [ "$DATA" != /data ] && [ ! -e /data ]; then
  run ln -s "$DATA" /data        # the project's scripts default to /data/models
fi

# ----------------------------------------------------------------------------- 5. service
if [ "$SERVICE" = 1 ]; then
  say "systemd service"
  if [ ! -f /etc/default/s2st ]; then
    run install -m 0644 "$HERE/s2st.env" /etc/default/s2st
  else
    echo "  keeping existing /etc/default/s2st"
  fi
  run sh -c "sed -e 's#/opt/s2st#$PREFIX#g' -e 's#/data#$DATA#g' '$HERE/s2st.service' > /etc/systemd/system/s2st.service"
  run systemctl daemon-reload
  run systemctl enable s2st.service
  run systemctl restart s2st.service
  [ "$DRY" = 1 ] || { sleep 3; systemctl --no-pager --lines=5 status s2st.service || true; }
fi

say "done"
cat <<EOF
Next:
  sudo $HERE/hotspot.sh --country XX --ssid S2ST --password 'at-least-8-chars'   # the Wi-Fi network
  journalctl -u s2st -f                       # logs: READY {input, net, ip} once the models are loaded
Settings live in /etc/default/s2st (S2ST_MODULE=s2st.hub, HUB_IP=10.42.0.1).
Node boards join the access point and the hub's multicast groups (python sim/node.py --lang ...).
A web page exists only when the hub runs with --web-port (demo stand-in for the hardware).
EOF
