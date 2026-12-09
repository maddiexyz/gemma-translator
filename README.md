<img width="960" height="540" src="https://storage.googleapis.com/experiments-uploads/gemma-translator/gemma-translator.gif" />

# Gemma Translator

This repo was built with the assistance of [Google Antigravity](https://antigravity.google/) and includes code to run an on-device, fully offline voice translator powered by [Gemma 4](https://gemma.ai/models/gemma-4/) and [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-lm). This project features a web frontend optimized for small handheld displays (e.g., 480x320) and a Python API server (`http.server`) that communicates with Gemma. Text-to-speech is powered by [Moonshine](https://github.com/moonshine-ai/moonshine).

https://github.com/user-attachments/assets/343072ce-dc78-44a7-a783-99312845cabe

## Features

- **On-Device Inference**: Uses LiteRT-LM to run the `gemma4-e2b` model entirely locally. No internet required after setup.
- **Voice Interface**: Captures microphone audio, processes it, and sends it to the local model.
- **Optimized UI**: Retro-terminal styling custom-built for small hardware screens (like Raspberry Pi displays).
- **Unified Startup**: One script to launch the LLM server, the Python API, and the React frontend.

## Prerequisites

- Python 3.10+
- Node.js 18+ (20 LTS recommended) & npm — installed automatically by `deploy-pi.sh` on Raspberry Pi OS / Debian
- Linux or macOS

## Required Hardware

- **Compute**: Raspberry Pi 5 with 8GB RAM
- **Audio Input**: Microphone or USB audio capture interface
- **Audio Output**: Speaker or headphone output device
- **Display**: Display monitor or touchscreen (e.g., 480x320 kiosk display)

<img width="3024" height="1672" src="https://storage.googleapis.com/experiments-uploads/gemma-translator/gemma-translator-cad.gif" />

## Setup Instructions

1. **Make Scripts Executable**
   Ensure the setup, download, start, and deployment scripts have execute permissions:
   ```bash
   chmod +x setup.sh download_model.sh start.sh deploy-pi.sh
   ```

2. **Install Dependencies**
   Run the setup script to create a Python virtual environment (`venv`) and install all required packages:
   ```bash
   ./setup.sh
   ```

3. **Download the Model**
   Run the model downloader script to fetch the `gemma4-e2b` model from Hugging Face and import it into LiteRT-LM:
   ```bash
   ./download_model.sh
   ```

## Running the Application

Start all services (LiteRT-LM, the Python API server, and the Vite Web UI) in development mode:
```bash
./start.sh
```

To run in production mode (skipping Vite dev server and serving compiled UI assets from `frontend/dist/` via `backend/server.py` on port 3000):
```bash
./start.sh --prod
```

The application will be accessible at:
- **Web UI (Dev)**: `http://localhost:5173`
- **Web UI (Prod) / API server**: `http://localhost:3000`
- **LiteRT-LM**: `http://localhost:9379`
- **Realtime WebSocket**: `ws://localhost:3001` (started by `backend/server.py`; override with `REALTIME_PORT`)

### Headless backend in Docker + frontend on your desktop

The Docker image is **backend only**: it accepts streamed audio, transcribes,
translates and synthesizes speech. It contains no UI and no Node/npm. Run the
React frontend separately, e.g. on your desktop:

```bash
# 1. Backend (Gemma via LiteRT-LM, Moonshine STT, TTS): HTTP :3000, WebSocket :3001
docker build -t gemma-translator .
docker run -p 3000:3000 -p 3001:3001 -v gemma-data:/data gemma-translator
curl http://localhost:3000/health          # {"status": "ok", ...}

# 2. Frontend on the desktop (Node 18+)
cd frontend && npm install && npm run dev  # open http://localhost:5173
```

If the backend runs on another machine (e.g. the Pi), point the frontend at it:

```bash
BACKEND_URL=http://<backend-host>:3000 VITE_REALTIME_URL=ws://<backend-host>:3001 npm run dev
```

Open the UI at `http://localhost` on the desktop: browsers only allow the
microphone on `localhost` or HTTPS pages.

## Realtime Mode (WebSocket streaming)

With **Settings → Realtime Streaming (WebSocket)** enabled (the default), the
translator works while you talk instead of after you release the key:

1. While the push-to-talk key is held, mic audio is resampled to 16 kHz in the
   browser and streamed in ~40 ms frames over a WebSocket to `backend/realtime.py`.
2. Moonshine transcribes it as a stream and finalizes a *line* each time the
   speaker pauses; live partial text is shown before that.
3. Each finished line goes to Gemma with `stream: true`, and the translated tokens
   show up in the UI as they are generated.
4. Each finished clause of the translation goes to a fast Piper TTS voice, and
   the audio plays back to back while the speaker keeps talking.

If the WebSocket is not connected, the app falls back to the original
record → STT → translate → TTS flow. The message protocol is documented at the
top of `backend/realtime.py`.

**Measured latency** (desktop CPU in Docker, from the moment the speaker stops a
line to the translation being spoken), with `backend/tools/rt_latency_test.py`:

| Direction | Text ready (avg / p90) | Speech ready (avg / p90) |
|---|---|---|
| English → Spanish | 1.9 s / 2.4 s | 1.9 s / 2.0 s |
| English → Japanese | 2.0 s / 2.3 s | 11.7 s / 15.3 s (see below) |
| *Spanish → English (input now disabled)* | *2.6 s / 3.2 s* | *2.6 s / 3.0 s* |

Notes and limits:
- **Speech input is English only** (`STT_INPUT_LANGS=en`, enforced by both
  `/api/stt` and the WebSocket). English is the only language with a streaming
  Moonshine model. The others use non-streaming models that re-decode the whole
  line on each update (~1.3 s for a 3 s Spanish line). The code path for them
  (pause-triggered updates, `PauseDetector`) is kept: set
  `STT_INPUT_LANGS=en,es` and extend `SOURCE_LANGUAGE` in `TranslatorApp.jsx` to
  re-enable.
- **Japanese output has no Piper voice.** Kokoro synthesizes at ~0.8× real time,
  so spoken Japanese falls behind continuous speech (text stays real-time).
- **4 cores is not enough for medium.** With Docker limited to 4 cores and 8 GB
  (`--cpuset-cpus 0-3 --memory 8g`, desktop CPU), continuous English → Spanish:

  | `STT_EN_MODEL` | Text ready (avg) | Speech ready (avg) | Peak memory |
  |---|---|---|---|
  | medium | 10.7 s (STT falls behind) | 9.8 s | 5.1 GB |
  | small | 10.0 s (Gemma starved) | 7.5 s | 2.0 GB |
  | tiny | 4.4 s | 4.7 s | 1.7 GB |

  Memory is never the limit; CPU is. STT and Gemma compete for the same cores.
  A Raspberry Pi 5 has slower cores than this test machine, so expect worse.
- **Cactus Whistle (proof of concept, `STT_ENGINE=whistle`)** fixes that. It's a
  16.9 MB STT model ([Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle),
  Apache-2.0) via `cactus-compute`. Its own stream API slows as the stream grows,
  so the backend cuts utterances at pauses (`SpeechSegmenter`) and transcribes
  each in one batch call (~0.1x realtime), with occasional partial passes.
  Same 4-core / 8 GB limits:

  | Target | Text ready (avg) | Speech ready (avg) |
  |---|---|---|
  | Spanish | 1.7 s | 1.9 s |
  | Chinese | 1.4 s | 1.8 s |
  | Arabic | 1.6 s | 2.1 s |
  | Korean | 1.8 s | 2.1 s |
  | Japanese | 4.8 s | 8.2 s (Kokoro TTS) |

  Lines finalize ~0.5 s after the pause; peak memory was 3.2 GB. Accuracy is
  about Moonshine medium's (10.0% vs 9.5% WER, `tools/bench_stt.py`). Known
  issues: Whisper-style hallucinations on cut-off fragments or near-silence
  (e.g. "Thank you."). It also needs the network on first run to download its
  engine and weights. Tuning: `WHISTLE_THREADS` (default 4),
  `RT_WHISTLE_PAUSE` (0.45 s), `RT_WHISTLE_MAX_SEGMENT` (8 s),
  `RT_WHISTLE_PARTIAL` (1 s). Telemetry is disabled (`CACTUS_TELEMETRY=0`).
- Tuning (environment variables): `RT_STT_UPDATE_INTERVAL` (streaming STT,
  default 0.3 s), `RT_STT_PARTIAL_INTERVAL` (non-streaming partial text, default
  3 s), `STT_INPUT_LANGS` (accepted input languages, default `en`), `STT_EN_MODEL`
  (`tiny` / `small` / `medium` Moonshine English streaming model, default `medium`;
  `small` finalizes faster on a Pi 5), `RT_CONTEXT_LINES` (previous lines given to the LLM as context, default 0:
  gemma4-e2b tends to re-translate the context), `RT_DEBUG=1` (log STT updates).
- Measure on your own hardware while the app is running:
  `python backend/tools/rt_latency_test.py [speech.wav] --src en --dst es`

## Raspberry Pi Appliance Deployment

To deploy as a permanent systemd kiosk service on a Raspberry Pi 5 (8GB):
```bash
./deploy-pi.sh
```
This automated script installs Debian audio/venv packages, sets up the Python environment, builds production UI assets, downloads the LiteRT model, registers the systemd unit from `deploy/gemma-translator.service`, and configures LXDE GUI autostart (`~/.config/lxsession/rpd-x/autostart`) to launch Chromium in kiosk mode pointing to `http://localhost:3000`.

## Project Structure

- `frontend/` - React (Vite) web frontend (`index.html`, `src/`, styles, and Vite configuration).
- `backend/` - Python API server (`server.py` and `requirements.txt`) for Moonshine STT, moonshine-voice TTS, and model proxying; `realtime.py` is the streaming WebSocket pipeline, `tools/rt_latency_test.py` measures its latency, and `tools/bench_stt.py` compares English streaming STT engines.
- `deploy/` - Parameterizable systemd service unit template (`gemma-translator.service`).
- `stl/` - STL files for 3D printing the hardware case.
- `setup.sh` - Automates Python virtual environment creation and dependency installation.
- `download_model.sh` - Fetches the required LiteRT model (and the Piper voices used by realtime mode).
- `start.sh` - Multi-process launcher supporting `--prod` and development modes.
- `deploy-pi.sh` - One-command Raspberry Pi automated deployment script.

## Keyboard Shortcuts

The translator works in one direction: **English speech → one target language**
(Arabic, Spanish, Japanese, Chinese or Korean). The bottom row shows
**FROM English → TO *target***; the result area shows what was said and its
translation in two stacked panels, each pinned to the newest text.

| Key | Action |
| :--- | :--- |
| **Z** (or **X**, or **Space**) | Hold to talk; release to finish. In realtime mode, translation is shown and spoken while you are still talking. |
| **← / →** (or **− / +**) | Previous / next target language. The choice is remembered (`localStorage` key `targetLang`). |

Notes:
- **Input focus guard:** shortcuts are ignored while a settings field (`<input>`, `<textarea>`, `<select>`) has focus.
- **Recording lock:** the target language can't change while recording.
- **Why English only:** it is the only language with a streaming Moonshine STT model. The others use
  non-streaming models that are too slow for realtime. The backend enforces this
  (`STT_INPUT_LANGS`, default `en`); see [Realtime Mode](#realtime-mode-websocket-streaming).

## Credits
Made by a small team at [Google Creative Lab](https://github.com/googlecreativelab):
- [Alan Yam](https://github.com/alanvww)
- [Shashwath Santosh](https://x.com/shashwth)
- [Dan Motzenbecker](https://github.com/dmotz)

## Disclaimer

This is not an officially supported Google product. This project is not
eligible for the [Google Open Source Software Vulnerability Rewards
Program](https://bughunters.google.com/open-source-security).
