#!/usr/bin/env bash
# Download and prepare every model the hub needs into a host folder
# (default: hub_nemotron/models). Runs in a throwaway python:3.12 container,
# so the host needs only Docker. About 1 GB downloaded (plus ~200 MB of
# CPU-only PyTorch used once for the Opus-MT conversion).
#
#   bash hub_nemotron/setup_models.sh [models_dir]
#
# Optional: PIPER_FR / PIPER_DE pick another voice (path inside
# rhasspy/piper-voices without extension, see README "Voice alternatives").
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-$HERE/models}"
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"
# Git Bash on Windows: give Docker a Windows path and stop MSYS rewriting /paths
if command -v cygpath >/dev/null 2>&1; then
  export MSYS_NO_PATHCONV=1
  DEST_M="$(cygpath -m "$DEST")"; SCRIPTS_M="$(cygpath -m "$HERE/scripts")"
else
  DEST_M="$DEST"; SCRIPTS_M="$HERE/scripts"
fi

docker run --rm \
  -e PIPER_FR="${PIPER_FR:-fr/fr_FR/siwis/medium/fr_FR-siwis-medium}" \
  -e PIPER_DE="${PIPER_DE:-de/de_DE/thorsten/medium/de_DE-thorsten-medium}" \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  -v "$DEST_M:/models" -v "$SCRIPTS_M:/scripts:ro" \
  python:3.12-slim-bookworm bash -c '
    set -e
    pip install -q --root-user-action=ignore --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
    pip install -q --root-user-action=ignore huggingface_hub==0.36.2 ctranslate2==4.9.2 \
        transformers==4.57.6 sentencepiece==0.2.1
    python /scripts/fetch_models.py /models'

echo "Models are in $DEST (see manifest.json there)."
