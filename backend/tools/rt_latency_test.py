# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stream a WAV file to the realtime WebSocket at real-time pace and report latency.

Usage:
    python backend/tools/rt_latency_test.py [wav] [--src en --dst es] [--url ws://localhost:3001]

With no wav, uses Moonshine's bundled two_cities.wav (English). For each line it
prints the delay from the moment the speaker finished that line to the
translation being ready and to the first TTS audio for it being ready.
"""

import argparse
import base64
import io
import asyncio
import json
import os
import time
import wave

import numpy as np
from websockets.asyncio.client import connect

LANG_NAMES = {"en": "English", "es": "Spanish", "de": "German", "fr": "French", "ar": "Arabic", "ja": "Japanese", "zh": "Chinese", "ko": "Korean"}


def load_wav_16k(path):
    with wave.open(path, "rb") as wf:
        rate, ch, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    assert width == 2, "expects 16-bit PCM wav"
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != 16000:
        n = int(round(len(x) * 16000 / rate))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="?")
    ap.add_argument("--src", default="en")
    ap.add_argument("--dst", default="es")
    ap.add_argument("--url", default="ws://localhost:3001")
    ap.add_argument("--chunk-ms", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=0, help="only stream the first N seconds")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--mt", default="gemma", choices=["gemma", "mozilla"], help="translation engine")
    args = ap.parse_args()

    path = args.wav
    if not path:
        from moonshine_voice import get_assets_path
        path = os.path.join(get_assets_path(), "two_cities.wav")
    audio = load_wav_16k(path)
    if args.seconds:
        audio = audio[: int(args.seconds * 16000)]
    step = 16000 * args.chunk_ms // 1000

    async with connect(args.url, max_size=None) as ws:
        # Preload both languages, like the UI does when lanes are selected.
        await ws.send(json.dumps({"type": "prepare", "src": args.src, "dst": args.dst, "tts": not args.no_tts, "mt": args.mt}))
        while json.loads(await ws.recv()).get("type") != "prepared":
            pass
        t0 = time.monotonic()
        rel = lambda: time.monotonic() - t0
        await ws.send(json.dumps({
            "type": "start", "session": "test", "src": args.src, "dst": args.dst,
            "srcName": LANG_NAMES[args.src], "dstName": LANG_NAMES[args.dst],
            "tts": not args.no_tts, "mt": args.mt,
        }))

        send_start = {}

        async def sender():
            start = send_start["t"] = time.monotonic()
            for i in range(0, len(audio), step):
                await ws.send(audio[i:i + step].tobytes())
                # pace at real time
                target = start + (i + step) / 16000
                await asyncio.sleep(max(0, target - time.monotonic()))
            print(f"{rel():6.2f}s  [audio sent: {len(audio)/16000:.1f}s, stop]")
            await ws.send(json.dumps({"type": "stop", "session": "test"}))

        send_task = asyncio.create_task(sender())
        speech_end = {}   # line id -> wall time (rel) the speaker finished that line
        speech_start = {}  # line id -> wall time (rel) the speaker started that line
        seg_end = {}      # seg -> latest speech end of its lines (until first audio)
        seg_lines = {}    # seg -> its line ids
        done_tts = set()
        text_lat, audio_lat = [], []
        # Simulated browser playback: clips play back to back in arrival order,
        # so a clip can wait behind the previous one. This is what a listener
        # actually hears, unlike "first TTS audio" (arrival time).
        play_clock = 0.0
        play_after_end, play_after_start, first_clip_seen = [], [], set()
        async for raw in ws:
            m = json.loads(raw)
            t, kind = rel(), m["type"]
            if kind == "final":
                # audio is paced at real time, so audioEnd maps onto the wall clock
                speech_end[m["line"]] = send_start["t"] - t0 + m["audioEnd"]
                if "audioStart" in m:
                    speech_start[m["line"]] = send_start["t"] - t0 + m["audioStart"]
                print(f"{t:6.2f}s  FINAL  (+{t - speech_end[m['line']]:.2f}s) {m['text']}")
            elif kind == "mt_delta":
                seg_lines.setdefault(m["seg"], m["lines"])
                if m["seg"] not in seg_end and m["seg"] not in done_tts:
                    seg_end[m["seg"]] = max(speech_end.get(l, t) for l in m["lines"])
            elif kind == "translation":
                d = t - max(speech_end.get(l, t) for l in m["lines"])
                text_lat.append(d)
                n = len(m["lines"])
                print(f"{t:6.2f}s  MT     (+{d:.2f}s, {n} line{'s' if n > 1 else ''}) {m['text']}")
            elif kind == "tts":
                with wave.open(io.BytesIO(base64.b64decode(m["audio"]))) as wf:
                    clip_s = wf.getnframes() / wf.getframerate()
                play_start = max(t, play_clock)
                play_clock = play_start + clip_s
                lines = seg_lines.get(m["seg"], [])
                if m["seg"] not in first_clip_seen and lines:
                    first_clip_seen.add(m["seg"])
                    play_after_end.append(play_start - max(speech_end.get(l, t) for l in lines))
                    starts = [speech_start[l] for l in lines if l in speech_start]
                    if starts:
                        play_after_start.append(play_start - min(starts))
                if m["seg"] in seg_end:
                    done_tts.add(m["seg"])
                    d = t - seg_end.pop(m["seg"])  # first audio of the segment only
                    audio_lat.append(d)
                    print(f"{t:6.2f}s  TTS    (+{d:.2f}s) {len(m['audio']) * 3 // 4} bytes")
            elif kind in ("error", "ready", "done"):
                print(f"{t:6.2f}s  {kind.upper()} {m.get('message', '')}")
                if kind == "done":
                    break
        await send_task

    print("\nLatency measured from the moment the speaker finished each line (+Ns above):")
    if text_lat:
        print(f"  translated text  avg {np.mean(text_lat):.2f}s  p90 {np.percentile(text_lat, 90):.2f}s  max {np.max(text_lat):.2f}s  (n={len(text_lat)})")
    if audio_lat:
        print(f"  first TTS audio  avg {np.mean(audio_lat):.2f}s  p90 {np.percentile(audio_lat, 90):.2f}s  max {np.max(audio_lat):.2f}s")
    if play_after_end:
        print("Translated speech actually starting to PLAY (clips queued back to back):")
        print(f"  after the sentence ENDED    avg {np.mean(play_after_end):.2f}s  p90 {np.percentile(play_after_end, 90):.2f}s  max {np.max(play_after_end):.2f}s")
        x = np.array(play_after_end)
        print(f"  playing within 2.0s of sentence end: {100 * np.mean(x <= 2.0):.0f}%  "
              f"(within 2.5s: {100 * np.mean(x <= 2.5):.0f}%, 3.0s: {100 * np.mean(x <= 3.0):.0f}%)")
    if play_after_start:
        print(f"  after the sentence STARTED  avg {np.mean(play_after_start):.2f}s  p90 {np.percentile(play_after_start, 90):.2f}s")
    if play_clock:
        print(f"  last translated audio finished {play_clock - (send_start['t'] - t0 + len(audio) / 16000):.2f}s after the speaker stopped")


if __name__ == "__main__":
    asyncio.run(main())
