#!/usr/bin/env bash
# Microphone check for the hub: lists ALSA capture devices, records a short test in the
# pipeline's input format (16 kHz, mono, signed 16-bit) and prints its level.
# The hub itself opens the microphone through PortAudio (sounddevice), by a substring of the
# PortAudio name or its index, not by the ALSA name used here.
# usage: ./audio_check.sh [ALSA_DEVICE] [SECONDS]
#        ./audio_check.sh plughw:CARD=Device,DEV=0 5
# "plughw:" lets ALSA convert rate/channels when the microphone cannot do 16 kHz mono natively.
set -euo pipefail
DEV="${1:-${S2ST_AUDIO_DEVICE:-default}}"
SECS="${2:-5}"
OUT="$(mktemp --suffix=.wav)"

echo "== capture hardware (arecord -l)"
arecord -l || true
echo
echo "== usable device names (arecord -L, plughw entries)"
arecord -L 2>/dev/null | grep -E '^plughw:' || true
echo
echo "== recording $SECS s from '$DEV' -> $OUT   (speak normally at your usual distance)"
arecord -q -D "$DEV" -f S16_LE -r 16000 -c 1 -d "$SECS" "$OUT"
python3 - "$OUT" <<'EOF'
import array, math, sys, wave
w = wave.open(sys.argv[1])
a = array.array("h", w.readframes(w.getnframes()))
if sys.byteorder != "little":
    a.byteswap()
peak = max((abs(x) for x in a), default=0)
rms = math.sqrt(sum(x * x for x in a) / len(a)) if a else 0.0
db = lambda v: 20 * math.log10(v / 32768) if v > 0 else -120.0
print(f"{len(a) / w.getframerate():.1f} s at {w.getframerate()} Hz: peak {db(peak):.1f} dBFS, RMS {db(rms):.1f} dBFS")
if peak >= 32767:
    print("CLIPPING: lower the capture gain (alsamixer -c <card>, F4 = capture controls)")
elif db(rms) < -45:
    print("very quiet: raise the capture gain or move the microphone closer")
else:
    print("level looks usable")
EOF
echo "Listen to it (needs an output device): aplay $OUT"
echo "For the hub, set S2ST_AUDIO_DEVICE in /etc/default/s2st to a substring of the PortAudio"
echo "input name (e.g. USB) or its index, as listed by: /opt/s2st/venv/bin/python -m sounddevice"
