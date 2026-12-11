# Realtime English Speech Translator (prototype)

Speak English and hear it in German, Spanish or French while you are still
talking. Everything runs offline on CPU:

```
browser mic ──WebSocket──► cut at pauses ─► Whisper small.en ─► Mozilla translation ─► Piper voice ──► browser speaker
                           (0.45 s)          (+ vocabulary)       (Firefox models)        (per sentence)
```

On a 133 s recording of Indian-accented English (desktop CPU), translated text
arrives about 1.6–1.9 s after each sentence ends, and translated speech starts
playing about 2.8–3.2 s after. The container uses about 1.1–1.25 GB of memory.
How this stack was chosen, and everything tried before it, is in
[`initial protyping.md`](initial%20protyping.md).

Forked from Google Creative Lab's Gemma Translator. The Gemma LLM, Moonshine
speech recognition and the Raspberry Pi kiosk setup have been removed from
this prototype; they remain in git history.

## Run it

**1. Backend** (Docker, ports 3000 and 3001):

```bash
docker build -t gemma-translator:prototype .
docker run -d --name gemma-backend -p 3000:3000 -p 3001:3001 \
  -v gemma-data:/data gemma-translator:prototype
curl localhost:3000/health
```

The first build compiles the Bergamot translator (a few minutes). On first use
the backend downloads Whisper small.en, the English-to-target translation pack
(~37 MB each, SHA-256 checked) and the Piper voice, and caches them on the
`gemma-data` volume.

**2. Frontend** (Node 18+):

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
```

For a backend on another machine: `VITE_REALTIME_URL=ws://<host>:3001 npm run dev`.

## Use it

- **Hold Z, X or Space** and speak English. Release to finish.
- **← / →** (or − / +) picks German, Spanish or French. The choice is remembered.
- **⚙ Settings:**
  - **Vocabulary:** one name, place or term per line. It's sent with every
    session and passed to Whisper as hotwords, which roughly halved errors on
    those words in testing.
  - **Speech output** on or off.
  - Theme color and visualizer bars.

The header shows `LIVE` with the last latency, or `OFFLINE` when the backend
can't be reached.

## How it works

| Stage | What runs | Code |
|---|---|---|
| Capture | Browser mic → 16 kHz mono Float32, ~40 ms frames over a WebSocket | `frontend/src/hooks/useAudioRecorder.js`, `frontend/src/utils/realtimeClient.js` |
| Segmenting | Energy detector on 20 ms frames. 0.45 s of silence ends an utterance; 8 s of speech forces a cut at the quietest point of the last second | `backend/realtime.py` (`SpeechSegmenter`) |
| Speech recognition | Whisper small.en (faster-whisper, int8, greedy), once per utterance, vocabulary as hotwords; a partial pass about once a second for live text | `backend/server.py` (`transcribe`) |
| Translation | Firefox Translations models on the Bergamot engine, ~10 ms per utterance; one language pair loaded at a time | `backend/mozilla_mt.py` |
| Speech output | Piper voices: `de_DE-thorsten`, `es_MX-ald`, `fr_FR-siwis` (via moonshine-voice); one clip per sentence, played back to back | `backend/server.py` (`synthesize_wav`) |

The WebSocket protocol is documented at the top of `backend/realtime.py`.

### Settings (environment variables)

| Variable | Default | Effect |
|---|---|---|
| `RT_SEGMENT_PAUSE` | `0.45` | Seconds of silence that end an utterance |
| `RT_SEGMENT_MAX` | `8` | Longest utterance, in seconds, before a forced cut |
| `RT_SEGMENT_PARTIAL` | `1.0` | Seconds between live partial transcripts (`0` = off) |
| `WHISPER_THREADS` | `min(4, cores)` | CPU threads for Whisper |
| `STT_DICTIONARY` | empty | Default vocabulary, comma-separated, used when the app sends none |
| `STT_DICTIONARY_FILE` | unset | Same, one term per line (`#` comments) |
| `MOZILLA_MT_DIR` | `~/.cache/mozilla-mt` | Translation model cache |
| `REALTIME_PORT` | `3001` | WebSocket port |
| `RT_DEBUG` | unset | `1` logs per-utterance Whisper timings |

### Measuring latency

`backend/tools/rt_latency_test.py` streams an English WAV at real-time pace
and reports text, speech and actual playback latency per sentence:

```bash
python backend/tools/rt_latency_test.py speech.wav --dst es --url ws://localhost:3001
```

## Project structure

```
backend/
  server.py           Whisper, Piper, /health; starts the WebSocket server
  realtime.py         WebSocket pipeline: segmenting, STT, translation, TTS
  mozilla_mt.py       Firefox Translations model download + Bergamot translator
  requirements.txt
  tools/rt_latency_test.py
frontend/             React (Vite) UI for a 480×320 display
Dockerfile            Bergamot build stage + headless backend
initial protyping.md  Prototyping history and measurements
```

## Known limitations

- Only English input and German, Spanish and French output.
- Not yet measured on a Raspberry Pi 5.
- Pause detection is energy-based and untested in noisy rooms.
- Mid-sentence pauses split sentences, and each piece is translated on its own.
- Models download on first use; an offline device needs them fetched in advance.

## Credits

Based on Gemma Translator, made by a small team at
[Google Creative Lab](https://github.com/googlecreativelab):
- [Alan Yam](https://github.com/alanvww)
- [Shashwath Santosh](https://x.com/shashwth)
- [Dan Motzenbecker](https://github.com/dmotz)

Translation models: [Firefox Translations models](https://github.com/mozilla/firefox-translations-models)
(MPL-2.0), run with [bergamot-translator](https://github.com/browsermt/bergamot-translator).
Speech recognition: [faster-whisper](https://github.com/SYSTRAN/faster-whisper).

## Disclaimer

This is not an officially supported Google product. This project is not
eligible for the [Google Open Source Software Vulnerability Rewards
Program](https://bughunters.google.com/open-source-security).
