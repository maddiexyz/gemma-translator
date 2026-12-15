# hub_nemotron: English speech in, French and German speech out (Nemotron streaming)

> **Nothing in this folder has been run or tested.** No image was built, no container was started, no audio was sent and no model was loaded. The code was written and syntax-checked only (`python -m py_compile`). Expect to debug the first run.

One Docker container with three ports:

| Port | Direction | What |
|---|---|---|
| 9001 | in | Raw TCP: little-endian signed 16-bit PCM, 16 kHz, mono, no header. One connection is one speaker session; closing it flushes the last words. Only one speaker at a time (a second connection that sends audio is closed). A connection that sends nothing is ignored. |
| 9002 | out | French speech, framed (below), any number of listeners |
| 9003 | out | German speech, framed (below), any number of listeners |

## Run it, in order

Commands are for Git Bash on Windows, run from the repository root. On Linux or macOS, drop `MSYS_NO_PATHCONV=1` and use `$(pwd)` instead of `$(pwd -W)`.

```bash
# 1. Models -> hub_nemotron/models (about 1 GB; runs in a throwaway python container)
bash hub_nemotron/setup_models.sh

# 2. Image (linux/amd64)
docker build --platform linux/amd64 -t hub-nemotron:latest hub_nemotron

# 3. Container
mkdir -p hub_nemotron/logs
MSYS_NO_PATHCONV=1 docker run -d --name hub-nemotron \
  --cpuset-cpus="0,2,4,6" --memory=6g --memory-swap=6g \
  -p 9001:9001 -p 9002:9002 -p 9003:9003 \
  --env-file hub_nemotron/hub.env \
  -v "$(pwd -W)/hub_nemotron/models:/models:ro" \
  -v "$(pwd -W)/hub_nemotron/logs:/logs" \
  hub-nemotron:latest
docker logs -f hub-nemotron                     # wait for the three READY lines
docker inspect -f '{{.State.Health.Status}}' hub-nemotron   # -> healthy

# 4. Listeners (separate terminals; playback needs: pip install sounddevice numpy)
python hub_nemotron/listen.py --port 9002                   # French: play
python hub_nemotron/listen.py --port 9003 --out de.wav      # German: save to WAV

# 5. Speaker
python hub_nemotron/send_audio.py some_talk.wav             # file, at real-time pace
python hub_nemotron/send_audio.py --mic                     # or the microphone

# stop
docker stop hub-nemotron && docker rm hub-nemotron
```

**arm64 (not built or tested):**

```bash
docker buildx build --platform linux/arm64 -t hub-nemotron:arm64 hub_nemotron
```

All the Python packages used have aarch64 wheels on PyPI. Whether the INT4 Nemotron export runs on ARM is not verified: its README says "Any modern x86-64 CPU with AVX2".

## Web app on the local network (speaker + listeners in the browser)

Container process `hub/web.py` (pages in `web/`) serves two pages and bridges browser
WebSockets to the hub's TCP ports; the ASR, translation and speech stages are unchanged.
It has not been tested end to end yet.

- **Speaker** (`/speak`): enter the speaker code, press Start, and talk. The browser's
  microphone is resampled to 16 kHz in an AudioWorklet and streamed to the ASR. Press
  Stop (or close the page) to end the session; the last sentence is still translated.
  One speaker at a time. The page also shows what listeners on a chosen channel receive.
- **Listener** (`/listen`): pick a channel (French or German), press Start. Translated
  speech plays with a 0.35 s jitter buffer; captions show the translation (and,
  optionally, the English). It reconnects by itself, keeps the screen awake where the
  browser allows, and can run captions-only.

**Start it on the LAN** (Git Bash, from the repository root, after building the image):

```bash
docker build -t hub-nemotron:latest hub_nemotron
bash hub_nemotron/run_lan.sh            # or: bash hub_nemotron/run_lan.sh 192.168.1.20
docker logs -f hub-nemotron             # wait for "READY: web app ..." (it shows the speaker code)
```

Then, on any device on the same network:

| Who | Open | Notes |
|---|---|---|
| Listeners | `http://<hub-ip>:8080/listen` | No certificate warning; audio needs one tap on Start |
| Speaker | `https://<hub-ip>:8443/speak` | Browsers allow the microphone only over HTTPS. The certificate is self-signed: choose "Advanced" and continue, once per device |

**Windows host:** allow the two ports through Windows Firewall (PowerShell as administrator), once:

```powershell
New-NetFirewallRule -DisplayName "Translation hub web" -Direction Inbound -Protocol TCP -LocalPort 8080,8443 -Action Allow -Profile Private
```

The network must be set to *Private* in Windows, and Docker Desktop publishes `-p` ports
on all host interfaces. On a Linux board, no extra step is usually needed (open the ports
if a firewall such as ufw is active).

**Settings** (`hub.env`): `WEB_SPEAKER_CODE` (empty = random 6-digit code printed at
start), `WEB_LISTENER_CODE` (empty = open to anyone on the network), `WEB_CERT_HOSTS`
(the hub's IPs/hostnames for the certificate; `run_lan.sh` fills it), `WEB_HTTP_PORT` /
`WEB_HTTPS_PORT` (0 = off), `WEB_CHANNEL_LABELS`, `HUB_WEB_CPUS`. The certificate is kept
in `hub_nemotron/certs/`; delete it to make a new one (for example after the hub's IP changes).

**Limits:** audio travels as uncompressed 16-bit PCM over WebSockets (about 256 kbit/s up
from the speaker and 353 kbit/s down per listener), which suits a few dozen listeners on a
good Wi-Fi network, not large crowds. Codes are the only access control and traffic on
:8080 is unencrypted. Phones may pause audio when the screen locks; keep the page open.
Captions' "seconds after the speaker" compare the phone's clock with the hub's.

## What happens inside

```
:9001 ──► asr (CPUs 0,2)  energy gate ─► Nemotron INT4, ONE stream per session (caches kept)
                         ─► tokens ─► committed words ─► released segments
              │ unix sockets, one copy per channel
      ┌───────┴────────┐
      ▼                ▼
   fr worker        de worker     (CPUs 4,6 shared)  Opus-MT (CTranslate2 int8) ─► Piper
      └───────┬────────┘
              ▼
           broker (CPUs 4,6)  1x real-time playout per channel, copies to every listener
          :9002     :9003
```

The processes run under `supervisord` (`supervisord.conf`). Each process pins itself with `sched_setaffinity`, and `OMP_NUM_THREADS` is set per process. ONNX Runtime and CTranslate2 thread counts are set explicitly in code.

**Start order and readiness:**
1. The broker starts first.
2. Each worker loads Opus-MT and Piper and runs two warm-up translations and syntheses. It then tells the broker, which opens that channel's port (:9002 or :9003).
3. The ASR loads Nemotron and runs a warm-up stream (2.24 s of low noise plus a flush). It then connects to both workers and opens :9001.

The `HEALTHCHECK` (`hub/healthcheck.py`) passes only when all three ports accept connections. There is no other exposed port.

### ASR: true streaming

The engine (`hub/nemotron.py`) is your `backend/stt/engines/nemotron_onnx.py`, copied from the dropped stash `ea4bdc93` with `git show`. It keeps the same feature frontend, encoder caches and greedy RNN-T decoding. There are three changes:
- It loads from the mounted `/models` instead of downloading.
- It returns each new token with the stream position of the encoder frame that emitted it.
- It never cuts the audio into clips.

`hub/asr.py` does the rest:

- **Fixed-chunk feeding.** Audio is split into 20 ms frames. While the speaker talks, every frame goes to the model, including short pauses. The model runs an encoder step as soon as a 560 ms chunk is complete (`ASR_CHUNK_MS=560`). With `ASR_CHUNK_MS=1120`, two 560 ms steps run together, once per 1.12 s.
  - **Caveat:** the INT4 export is fixed at 560 ms (`genai_config.json`: `chunk_samples: 8960`; encoder input 9 + 56 mel frames, output 7 frames). The model card's 1.12 s mode (`att_context_size [70,13]`) would need a different export. So 1120 changes only how often the model is fed, not the model's context or accuracy. **TODO:** a 1.12 s export, if you want the card's 1.12 s accuracy.
- **Endpointing.** An energy gate marks voiced frames. It uses the same adaptive-noise-floor rule as `SpeechSegmenter` in `backend/realtime.py`: voiced if RMS > max(`GATE_MIN_RMS`, floor × `GATE_NOISE_MULT`).
  - After `ASR_PAUSE_S` (0.6 s) of silence, the hub feeds the buffered audio plus `ASR_FLUSH_S` (0.75 s) of digital silence. It rounds up so that the silence also completes an encoder chunk. Then it commits and releases everything.
  - After that, **nothing is fed** until speech returns (`ASR_ONSET_FRAMES` voiced frames in a row). The last `ASR_PREROLL_S` (0.3 s) of audio is then fed first, so word onsets aren't lost.
  - The encoder and decoder state survives pauses. It is reset only after a pause of `ASR_RESET_S` (5 s) or more.
  - The export also ships `silero_vad.onnx`. It isn't used, because its input/output format wasn't checked (**TODO**, optional).
- **Tokens and revisions.** Every emitted token goes to `logs/asr_tokens.jsonl` with its wall time, session time, id and text piece. Greedy RNN-T decoding only ever appends tokens, so revisions shouldn't happen. The ASR still compares the recent token history after each step, and logs `WARNING: earlier tokens were revised` (and a `revision` event) if it ever changes.
- **Word commit.** A word (SentencePiece pieces from one `▁` to the next) is final:
  - when the next word starts,
  - when it ends in `.`, `?` or `!`,
  - after `ASR_WORD_TIMEOUT_S` (1.2 s) with no new token (keep this above the chunk size), or
  - at a pause flush.

  If a continuation piece arrives after a timeout commit, it is appended to the word (logged as `late_continuation`). If the word was already released, the piece goes out as its own word, with a warning.
- **Segment release.** (See the `SEG_*` knobs below for the current rules: minimum words at a short pause, long-pause release, soft and hard caps, filler stripping.) The original rules released committed words at the first of:
  - a word ending in `.`, `?` or `!` (`SEG_PUNCT=1`),
  - a pause flush,
  - `SEG_MAX_WORDS` (12) words, or
  - `SEG_MAX_AGE_S` (4 s) since the segment's first word was emitted.

  **Punctuation is verified:** the [model card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) says it "transcribes speech into the English alphabet, spaces, and apostrophes, with full support for punctuation and capitalization", and your engine notes say the same.

### Translation, speech and the lateness policy

- **Translation:** Opus-MT runs through CTranslate2 int8. The text is split into tokens with the model's `source.spm` plus `</s>`, translated with `MT_BEAM` (4, the models' own `num_beams`), and joined back with `target.spm`. That is CTranslate2's documented recipe for Marian/Opus-MT. Unlike the Hugging Face tokenizer, it applies no Moses punctuation normalization.
- **Speech:** Piper (`piper-tts` 1.9.1) synthesizes each segment, and the audio is streamed out sentence by sentence.
- **Lateness policy (speech only).** Every segment is translated, and its text is always delivered. Before speaking a segment, the worker estimates the channel's backlog: `(now - end of the source speech)` plus the audio already sent but not yet played. If that is over `TTS_MAX_BACKLOG_S` (5 s), the segment is not spoken. Listeners still get its `S`/`E` frames with `"skipped": true` and the text. The skip is logged on the container output and in `logs/worker-<ch>.jsonl`.

### Live logs (`docker logs -f hub-nemotron`)

```
12:00:03 [   asr] SEG s1-4 [punct, 9w, audio 10.32-13.10s] release 0.91s after speech | enc 210ms/step | EN: ...
12:00:03 [    fr] s1-4 mt 95ms tts-first 320ms audio 3.1s queue 0 | ...
12:00:03 [    de] s1-4 mt 88ms tts-first 340ms audio 3.4s queue 0 | ...
12:00:04 [broker] fr s1-4 first audio out 1.42s after speech (asr 0.91s, queue 0.00s, mt 0.10s, tts-first 0.32s, playout-wait 0.00s) -> 1 listener(s)
```

The exact text above is illustrative; nothing has been run. JSONL logs are written to the mounted `logs/` folder: `asr_tokens.jsonl`, `segments.jsonl`, `worker-fr.jsonl`, `worker-de.jsonl`, `broker-fr.jsonl` and `broker-de.jsonl`.

### Output protocol (:9002 / :9003)

Every frame is `1 byte type | 4 byte big-endian length | payload`. The server only sends.

| Type | Payload |
|---|---|
| `H` | JSON `{"channel", "sample_rate": 22050, "format": "s16le", "channels": 1}`. Sent once, on connect. |
| `S` | JSON segment start (the boundary marker): `id`, `src_text` (English), `text` (translation), `skipped`, `reason` (`punct`, `pause`, `words`, `age` or `end`), `audio_start` / `audio_end` (seconds into the session), and `t_src_end` (container clock: when the source words ended). Also the per-stage timestamps `t_first_token`, `t_release`, `t_worker_recv`, `t_mt_start`, `t_mt_end`, `t_tts_first` and `t_broker_first_sent`. |
| `A` | s16le PCM, about 100 ms |
| `E` | JSON `{"id", "skipped", "audio_s", "t_tts_end", "t_broker_last_sent"}` |

Timestamps are Unix epoch seconds on the container's clock. Lateness on arrival is `now - t_src_end`. A new listener starts at the next `S`.

Each channel plays at 1× real time, with audio sent `HUB_LEAD_S` (0.1 s) before playout. A listener whose unsent buffer passes 4 MB is dropped.

## Models (verified 2026-12-12; downloaded by `setup_models.sh`, not by me)

| Stage | Files | Source (revision) | Size | License |
|---|---|---|---|---|
| ASR | Nemotron streaming 0.6B, INT4 ONNX: `encoder.onnx` 2,738,954 B + `.data` 687,187,753 B; `decoder.onnx` 4,414 B + `.data` 28,879,360 B; `joint.onnx` 1,917 B + `.data` 6,893,060 B; `vocab.txt` 4,939 B | [Garnet-Owl/nemo-voice-typing-asr](https://huggingface.co/Garnet-Owl/nemo-voice-typing-asr) (`c5d3f9b11ddaf05ccd4b93e376a4f3fe1d414a39`, also current `main`): an INT4 export of [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b), originally packaged by Microsoft (per the export's README) | 725.7 MB | Weights: NVIDIA Open Model License. Packaging: MIT (repo LICENSE/NOTICES). |
| MT en→fr | [Helsinki-NLP/opus-mt-en-fr](https://huggingface.co/Helsinki-NLP/opus-mt-en-fr) `pytorch_model.bin`, converted to CTranslate2 int8 | `dd7f6540a7a48a7f4db59e5c0b9c42c8eea67f18` | 300.8 MB download; about 79 MB after conversion | Apache-2.0 |
| MT en→de | [Helsinki-NLP/opus-mt-en-de](https://huggingface.co/Helsinki-NLP/opus-mt-en-de), same | `6183067f769a302e3861815543b9f312c71b0ca4` | 297.9 MB download; about 78.5 MB after conversion | CC-BY-4.0 |
| TTS fr | Piper `fr_FR-siwis-medium` (.onnx + .onnx.json), 22,050 Hz, 1 speaker | [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/fr/fr_FR/siwis/medium) (`a71e68ee0ba811eb9dccd018bcc7c824aaf3ac3e`) | 63,221,984 B + 6,369 B | Dataset CC-BY 4.0 (model card) |
| TTS de | Piper `de_DE-thorsten-medium`, 22,050 Hz, 1 speaker | same repo and revision | 63,221,984 B + 6,455 B | Dataset CC0 (model card) |

**Notes on the sizes and pins:**
- The converted Opus-MT sizes come from converting the same revisions with the same package pins (torch 2.15.0+cpu, transformers 4.57.6, ctranslate2 4.9.2, sentencepiece 0.2.1, huggingface_hub 0.36.2) in the earlier `hub_proto` build on 2026-12-12. `setup_models.sh` repeats that conversion; it has not been run for this folder.
- `setup_models.sh` writes `models/manifest.json` with the size and sha256 of every file.
- Runtime packages: onnxruntime 1.32.0, numpy 2.3.5, ctranslate2 4.9.2, sentencepiece 0.2.1, supervisor 4.3.0, and piper-tts 1.9.1 (OHF-Voice/piper1-gpl, **GPL-3.0-or-later**: check this before you redistribute the image).

### Voice alternatives

These are medium voices in `rhasspy/piper-voices` at the same revision, read from its `voices.json`. To switch, set `PIPER_FR=` or `PIPER_DE=` to the voice's path when running `setup_models.sh`, e.g. `PIPER_FR=fr/fr_FR/tom/medium/fr_FR-tom-medium`. Check each voice's `MODEL_CARD` for its license.

| Voice | Speakers | `.onnx` size |
|---|---|---|
| `fr_FR-tom-medium` | 1 | 63,511,038 B |
| `fr_FR-upmc-medium` | 2 | 76,753,841 B |
| `fr_FR-mls-medium` | 125 | 76,733,750 B |
| `de_DE-kerstin-medium` | 1 | 63,221,984 B |
| `de_DE-thorsten_emotional-medium` | 8 | 76,745,905 B |
| `de_DE-mls-medium` | 236 | 76,961,079 B |

The worker uses speaker 0 of multi-speaker voices.

## Knobs (`hub.env`, passed with `--env-file`; restart the container after a change)

| Setting | Default | What it does |
|---|---|---|
| `ASR_CHUNK_MS` | 560 | Feed cadence: 560 or 1120 (any multiple of 560). The model itself always runs 560 ms steps (see above). |
| `ASR_PAUSE_S` | 0.6 | Silence that counts as a pause: flush and release |
| `ASR_FLUSH_S` | 0.75 | Trailing silence fed at a pause (0.5–1.0 suggested) |
| `ASR_RESET_S` | 5 | Reset the model state only after a pause this long |
| `ASR_PREROLL_S`, `ASR_ONSET_FRAMES` | 0.3, 2 | Audio kept before a resume; voiced frames needed to resume |
| `ASR_WORD_TIMEOUT_S` | 1.2 | A word is final after this long with no new token |
| `GATE_MIN_RMS`, `GATE_NOISE_MULT` | 0.01, 3.0 | Energy gate sensitivity |
| `SEG_PUNCT` | 1 | Release at sentence punctuation |
| `SEG_MIN_WORDS_SHORT_PAUSE` | 6 | A short pause (`ASR_PAUSE_S`) releases only segments with at least this many words (fillers not counted); shorter ones wait |
| `SEG_LONG_PAUSE_S` | 1.2 | Silence that releases whatever is pending |
| `SEG_MAX_WORDS`, `SEG_MAX_AGE_S` | 12, 4 | Soft caps: once reached, release at the next comma, boundary word (`SEG_BOUNDARY_WORDS`) or pause |
| `SEG_HARD_WORDS`, `SEG_HARD_AGE_S` | 20, 8 | Hard caps: release immediately |
| `SEG_STRIP_FILLERS`, `SEG_FILLERS` | 1, `uh,um,er,ah,hmm,...` | Remove standalone fillers before translation (the raw text stays in the logs and in `raw_src_text`) |

Segments that contain no letter or digit are never sent, and punctuation that arrives after its sentence was already released is dropped. Before this rule, a lone "." was translated as "C'est vrai.".
| `HUB_ASR_CPUS`, `HUB_ASR_THREADS` | 0,2 and 2 | ASR cores and ONNX threads |
| `HUB_WORKER_CPUS`, `HUB_BROKER_CPUS` | 4,6 and 4,6 | FR/DE worker cores (shared) and broker cores |
| `HUB_MT_THREADS`, `HUB_TTS_THREADS` | 1, 1 | Threads per worker for CTranslate2 and Piper |
| `TTS_MAX_BACKLOG_S` | 5 | Skip speaking (not the text) when a channel is this far behind |
| `MT_BEAM` | 4 | Opus-MT beam size |
| `HUB_LEAD_S` | 0.1 | How far ahead of playout audio is sent |

The core settings must stay inside `--cpuset-cpus`; a process exits with a clear message if they don't.

**Core-split guidance (from your own notes, not measured here):** your engine notes measured about 1.45 cores busy and a median of 203 ms per encoder step at 4 threads. Two threads were never measured. If the log shows `WARNING: ASR is N s behind real time`, give the ASR three cores (`HUB_ASR_CPUS=0,2,4`, `HUB_ASR_THREADS=3`).

## What could not be verified

- **Nothing was run.** The ASR loop, gate thresholds, word and segment logic, flush rounding, broker pacing, the helper scripts and `setup_models.sh` have never been executed. Your `nemotron_onnx.py` (which `hub/nemotron.py` reuses) was tested by you; the streaming wrapper around it was not.
- **1,120 ms chunks:** not possible with this export as a true model setting (see above). **TODO:** find or make a `[70,13]` export.
- **arm64:** the build was not run, and whether the INT4 export runs on ARM is unknown.
- **Silero VAD** in the export: not used, I/O not checked. **TODO** if you'd rather use it than the energy gate.
- **Token timestamps** are the end of the 80 ms encoder frame that emitted the token. That is an approximation of when the word was spoken; the right-context lookahead means tokens can come slightly after the audio.
- **Feature frontend:** your notes say it wasn't checked against NeMo's own preprocessor output. That still holds.
- **Lateness in `listen.py`** compares the listener's clock with the container's clock. That is exact only if the two agree.
- **Quiet speech** below the energy gate is treated as silence and is not fed. Tune `GATE_MIN_RMS` if words go missing.
- **After a reset** (5 s pause), the model starts with empty caches, and your notes saw weaker first words after resets.

## Files

```
hub_nemotron/
  README.md            this file
  Dockerfile           runtime image (models mounted, not baked)
  requirements.txt     pinned runtime packages
  supervisord.conf     process layout
  hub.env              all knobs (docker run --env-file)
  setup_models.sh      downloads + converts models into hub_nemotron/models
  scripts/fetch_models.py   used by setup_models.sh
  hub/asr.py           gate, continuous Nemotron stream, endpointing, commit, release
  hub/nemotron.py      Nemotron INT4 engine (from backend/stt/engines/nemotron_onnx.py)
  hub/worker.py        Opus-MT + Piper + TTS lateness policy
  hub/broker.py        1x playout, fan-out to listeners, sentence markers
  hub/common.py        framing, pinning, logging
  hub/healthcheck.py   Docker HEALTHCHECK
  send_audio.py        WAV or microphone -> :9001 at real-time pace
  listen.py            :9002/:9003 -> speakers and/or WAV
```
