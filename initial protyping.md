# Initial Prototyping: Realtime Translation on Gemma Translator

What was tried, measured and decided while prototyping realtime speech
translation, from the original push-to-talk app to the current headless backend
with pluggable speech-to-text (STT) engines.

- **Branch:** `websocket-realtime` (7 commits on top of `main` @ `6bfcef6`; 22 files, +2,922 / −492)
- **Period:** 2026-12-09 → 2026-12-10

> **Reading the numbers.** "Latency" always means *time from the moment the
> speaker finishes a line until the translation is ready* (text, or first audio
> for speech), measured with `backend/tools/rt_latency_test.py`. It streams a
> recording at real-time pace over the WebSocket. "4 cores / 8 GB" means Docker
> pinned with `--cpuset-cpus 0-3 --memory 8g --memory-swap 8g` on a 16-core
> desktop CPU. Those cores are faster than a Raspberry Pi 5's, so real Pi
> numbers will be worse. Nothing has been measured on a Pi yet.

---

## 1. Starting point (branch `main`)

| Part | Implementation |
|---|---|
| Frontend | React (Vite) kiosk UI for a 480×320 screen; two "lanes" (two people, any language ↔ any language); keyboard push-to-talk |
| Backend | Python `http.server` on :3000: `/api/stt`, `/api/tts`, `/proxy` to the LLM, `/api/volume`, plus it served the built UI |
| Translation | Gemma 4 E2B via LiteRT-LM (`litert-lm serve`, OpenAI-compatible, :9379), strict-JSON prompt |
| STT | Moonshine via `moonshine-voice` 0.0.65 (`transcribe_without_streaming`) |
| TTS | `moonshine-voice` (Kokoro / Piper voices), ~180-char chunks |
| Flow | **Batch only.** Hold key → record → release → STT → LLM → TTS. Nothing started until the key was released. |
| Deployment | `start.sh` / `deploy-pi.sh` (Pi 5 kiosk, Chromium), plus a Dockerfile that served the UI |

**Question that started this work:** can it translate in real time?
**Target set:** 2–3 s from end of speech to translation.

---

## 2. Realtime WebSocket pipeline (commit `faf5eb1`)

### Design
- The browser streams mic audio (resampled to 16 kHz in the page, ~40 ms
  frames) over a WebSocket (`:3001`, `backend/realtime.py`) while the key is held.
- STT finalizes a *line* whenever the speaker pauses and shows partial text
  before that.
- Each finished line goes to Gemma with `stream: true`; translated tokens
  stream to the UI.
- Each finished clause goes to TTS while the LLM is still generating, and the
  audio clips play back to back.
- If the LLM falls behind, waiting lines are **merged** into one request so
  the delay doesn't snowball.
- The client sends a `prepare` message (preload STT/TTS, warm the LLM) so the
  first sentence doesn't wait for model loads.
- If the WebSocket is down, the app falls back to the original batch flow.

### What we measured and fixed along the way
| Problem found | Measurement | Fix |
|---|---|---|
| First version snowballed | 15–19 s average latency | the fixes below |
| Kokoro TTS too slow | 2.8 s to synthesize 3.2 s of speech (RTF ~0.83) | Fast **Piper** voices for realtime (RTF ~0.04, ~0.13 s per sentence); Japanese has no Piper voice |
| Chat history in the prompt slowed Gemma | +2.5 s time-to-first-token for 2 prior turns | Drop history; context, if any, goes in the system prompt |
| Context made Gemma re-translate the previous line | wrong output in 2 of 2 prompt variants | Context off by default (`RT_CONTEXT_LINES=0`) |
| Non-English Moonshine models aren't streaming | `base-es` RTF 1.22 with 0.3 s updates (falls behind) | Pause-triggered updates (energy `PauseDetector`), rare partial text |
| Cold starts | 9.5 s before first transcript | `prepare` message + LLM warm-up |
| Long translations delayed speech | 3.5–3.9 s for long lines | Clause-level TTS while the LLM streams |

### Results (desktop, unconstrained)
| Direction | Text ready (avg / p90) | Speech ready (avg / p90) |
|---|---|---|
| English → Spanish | 1.9 s / 2.4 s | 1.9 s / 2.0 s |
| Spanish → English | 2.4–2.6 s / 3.0 s | 2.6 s / 3.0 s |
| English → Japanese | 2.0 s / 2.3 s | 11.7 s / 15.3 s (Kokoro TTS bottleneck) |

Verified in a real browser (headless Edge with a fake microphone playing a
recording): streaming partials, token-by-token translation and queued playback
all work.

---

## 3. English-only input, English → N UI (commit `e33c62e`)

- **Input limited to English** (`STT_INPUT_LANGS`, default `en`, enforced by
  `/api/stt` and the WebSocket). English is the only language with a
  *streaming* Moonshine model. All six languages remain translation
  targets: Arabic, Spanish, Japanese, Chinese, Korean.
- **UI:** FROM English → TO *target*. Hold Z / X / Space to talk; ← → picks
  the target, which is remembered. The two-lane and keyboard-mode logic was
  removed.
- **Overlapping text fixed:** two stacked full-width panels with fixed height
  shares. Each scrolls on its own and stays pinned to the newest text, with a
  fade at the top. Partial text is dimmed.
- **Also fixed:**
  - Arabic now renders right-to-left with a joining font (it had been
    left-aligned with broken-apart letters).
  - The arrows are SVG icons (Roboto Mono has no arrow glyph).
  - Releasing the key while the mic was still opening could leave it
    recording (stale closure).
- **Latency after:** English → Spanish 1.7 s, English → Chinese 1.6 s average to speech.

---

## 4. English STT alternatives: first benchmark

Four pinned cores; 73 LibriSpeech utterances plus Moonshine's *Two Cities*
reading (read audiobook speech); audio fed the way the app drives each engine.

| Engine | LibriSpeech WER | Two Cities WER | RTF | Memory |
|---|---|---|---|---|
| Moonshine tiny streaming | 23.0% | 5.9% | 0.48 | 916 MB |
| Moonshine small streaming | 12.2% | 5.0% | 0.85 | 1.2 GB |
| Moonshine medium streaming | 9.5% | 2.5% | **1.25** | 1.5 GB |
| sherpa-onnx Zipformer 20M | 25.3% | 5.9% | 0.05 | 309 MB |
| sherpa-onnx Zipformer (2023-06) | 5.6% | 0.8% | 0.11 | 358 MB |
| sherpa-onnx NeMo FastConformer 80 ms | 5.6% | 1.7% | 0.50 | 746 MB |

**Findings:**
- **Moonshine medium can't keep up on 4 cores.** It still reached RTF 0.96
  with 1 s updates, so the cost is the model, not the update rate.
- Moonshine's own Pi 5 figures (end of phrase → final text): medium 802 ms,
  small 527 ms, tiny 237 ms.
- The sherpa-onnx Zipformer looked strongest, with the caveat that it's
  in-domain for read audiobook speech. It outputs no casing or punctuation.

---

## 5. Memory ideation (8 GB budget)

Measured per component:

| Component | Memory |
|---|---|
| Gemma E2B (`litert-lm`) | ~1.5 GB resident |
| Moonshine medium / small / tiny | 0.9 / 0.5 / 0.2 GB |
| TTS Arabic / Chinese (pronunciation assets) | **1.5 / 1.2 GB** |
| TTS Japanese / Spanish / Korean | 0.38 / 0.31 / 0.23 GB |
| Worst case then (STT medium + 2 heavy voices cached + OS/Chromium est.) | ~6.4 GB |

**Ideas:**
- Cache only one TTS voice (saves up to 1.5 GB).
- Use a smaller STT model.
- zram swap / a systemd `MemoryMax`.
- Lighter pronunciation front-ends for Arabic and Chinese.
- A slimmer kiosk browser.
- Cap the LLM context.

**Conclusion (confirmed later in §7):** memory is not the constraint, CPU is.

---

## 6. Headless backend split (commit `e9a3a4c`)

- The Docker image is **backend only**: no Node, no UI. It accepts streamed
  audio and returns transcripts, translations and speech.
  - `ws://<host>:3001`: realtime
  - `http://<host>:3000`: `/api/stt`, `/api/tts`, `/proxy`, `/health`
- The React app runs on the desktop (`npm run dev`, :5173).
  `BACKEND_URL` / `VITE_REALTIME_URL` point it at a backend on another machine.
- `server.py` still serves the built UI when one exists (Pi kiosk via
  `start.sh --prod`).

---

## 7. `moonshine-voice` 0.0.65 → 0.1.6, and the 4-core / 8 GB question (commit `1ead5d5`)

- **"Moonshine v2" clarified.**
  - The streaming tiny/small/medium models *are* Moonshine v2.
  - The GitHub repo `moonshine-ai/moonshine-v2` builds the same
    `moonshine-voice` package at an older version (0.0.45, Feb 2026, not on
    PyPI).
  - The real upgrade was PyPI `moonshine-voice` 0.0.65 → **0.1.6**.
- **Upgrade notes:**
  - STT API unchanged.
  - TTS moved to a builder API: `TextToSpeech().language().voice().load()`.
  - New dependency: `google-crc32c`.
  - Desktop latency unchanged (1.7 s).
- **4 cores / 8 GB, 45 s of continuous English:**

| Moonshine model | Text ready (avg) | Speech ready (avg) | Peak memory |
|---|---|---|---|
| medium | 10.7 s (STT falls behind, growing) | 9.8–22 s | 5.1 GB |
| small | 10.0 s (Gemma starved of CPU) | 7.5 s | 2.0 GB |
| tiny | 4.4 s | 4.7 s | 1.7 GB |

Memory never ran out; **STT and Gemma compete for the same cores.**

---

## 8. Cactus Whistle proof of concept (commit `0efbbcf`)

- **Model:** Whistle (Cactus Compute), a 16.9 MB STT model, Apache-2.0, via
  `cactus-compute`.
- **Its stream API slows as the stream grows** (~1–1.7 s per 1 s chunk on
  4 cores). Batch transcription is fast (RTF ~0.1).
- **New design:** a `SpeechSegmenter` cuts the stream at pauses, and each
  utterance is transcribed in one batch call, with occasional self-paced
  partial passes. Later reused for Whisper and Qwen3.
- **Read-speech results:**
  - Accuracy: 10.0% / 1.7% WER (close to Moonshine medium).
  - Memory: 303 MB.
  - **4 cores / 8 GB:** 1.8–2.1 s to speech for Spanish, Chinese, Arabic and
    Korean (Japanese 8.2 s); peak 3.2 GB.
- **Known issues:**
  - Whisper-style made-up text on silence or cut-off fragments ("Thank you.").
  - It needs the network on first run.
  - Telemetry disabled (`CACTUS_TELEMETRY=0`).

---

## 9. Indian-accented English and dictionary biasing (commit `e86035a`)

### Research
- **Svarah (AI4Bharat):** the classic Indian-English benchmark. Whisper and
  NVIDIA Conformer beat commercial systems there (Whisper base / medium / large
  13.6 / 8.3 / 7.2 WER).
- **Open ASR Leaderboard:** added **Monsoon en-IN** (conversational Indian
  English) in 2026; large models score ~4.8–5.0 WER there.
- **Biasing options:**
  - Whisper: `hotwords` / `initial_prompt`.
  - Qwen3-ASR: native context / system prompt.
  - Whistle: `keywords`.
  - NeMo: phrase boosting (heavy dependencies).
- **Weaker or unverified options:** small community Indian-accent Whisper
  fine-tunes; the sherpa-onnx Zipformer for Indian English (26.9% on Svarah).
- **Hinglish:** Qwen3-ASR handles Hindi; *Srota* is a Hinglish fine-tune of
  Qwen3-ASR-0.6B (author-reported 15.9% WER). Not tested here.

### Test set and protocol
- **Data:** Voice Arena **Monsoon en-IN** public test (CC-BY-4.0, ungated).
  Svarah needs a login.
- **Sample:** 100 clips, 2–15 s, stratified by native state; 2,311 words.
- **Scoring:** Whisper text normalizer on both sides.
- **Dictionary per clip:** that clip's rare words (wordfreq zipf < 4.0) plus
  30 distractors; 118 dictionary words in total.
- **Metrics:** WER, B-WER (errors on dictionary words) and U-WER (other words),
  plus speed on 4 pinned cores.
- **Tool:** `backend/tools/bench_indic.py`

### Accuracy results (4 cores)
| Engine | WER | B-WER | U-WER | RTF | Time per 3–8 s utterance | Memory |
|---|---|---|---|---|---|---|
| **Qwen3-ASR-0.6B (C) + dictionary** | **5.4%** | 30.5% | **3.1%** | 0.41 | 2.3 s | 2.7 GB |
| Qwen3-ASR (C), "Preserve spelling" wording | 5.5% | 30.5% | 3.0% | 0.40 | 2.1 s | 2.7 GB |
| Qwen3-ASR (C), no dictionary | 6.8% | 38.1% | 4.3% | 0.52* | 1.8 s | 3.1 GB |
| **Whisper small.en + hotwords** | 7.2% | **18.6%** | 5.5% | 0.17 | 1.3 s | ~0.6 GB |
| Whisper small.en | 7.6% | 33.9% | 5.2% | 0.17 | 1.3 s | 0.8 GB |
| Whisper small.en + prompt sentence | 8.0% | 23.7% | 6.0% | 0.18 | 1.3 s | 0.6 GB |
| **Whisper base.en + hotwords** | 9.2% | 28.8% | 6.7% | 0.07 | 0.54 s | 0.2 GB |
| Whisper base.en | 9.5% | 42.4% | 6.2% | 0.07 | 0.53 s | 0.2 GB |
| Moonshine medium | 12.0% | 33.1% | 7.0% | 0.39 | 1.8 s | 0.7 GB |
| Whistle + keywords | 12.2% | 28.0% | 9.4% | 0.10 | 0.11 s | ~0.3 GB |
| Whistle | 12.8% | 52.5% | 8.4% | 0.10 | 0.11 s | ~0.3 GB |

\*First run with a cold disk cache.

- Whisper large-v3-turbo produced no result and was dropped.
- Qwen3-ASR in PyTorch (fp32) gave similar accuracy but took ~5 GB of memory.
- The C engine is [antirez/qwen-asr](https://github.com/antirez/qwen-asr)
  (MIT): memory-mapped BF16 weights on OpenBLAS, called via ctypes.

### Realtime results: English → Spanish, 133 s of Indian-accented speech (12 speakers, 12 states)
| Setup | Text ready (avg / p90) | Speech ready (avg) |
|---|---|---|
| Moonshine medium, desktop | 1.6 s / 2.2 s | 1.6 s |
| **Whisper small.en + vocab, desktop** | **2.8 s / 3.5 s** | 2.8 s |
| Whisper small.en + vocab, 4 cores / 8 GB | 3.7 s / 5.1 s | 4.1 s |
| **Whisper base.en + vocab, 4 cores / 8 GB** | **2.2 s / 2.9 s** | 2.3 s (peak 1.2 GB) |
| Qwen3-ASR + vocab, desktop (4 threads) | 4.5 s / 6.4 s | 4.5 s |
| Qwen3-ASR + vocab, desktop (8 threads, no partials, 6 s cuts) | 5.0 s / 7.6 s | 5.0 s (worse, and words lost) |

- The dictionary visibly worked live: "Surat", "safeguarded", "bicycle" and
  "admirable" all came through.
- Errors remain, e.g. "when his husband is dead" → "when he has been
  destroyed".

### Conclusions
- **Most accurate:** Qwen3-ASR + dictionary (5.4%), but too slow for realtime on CPU.
- **Best realtime choices for Indian English:**
  - desktop: **Whisper small.en + vocab** (about 40% fewer errors than Moonshine);
  - 4 cores / 8 GB: **Whisper base.en + vocab**, the only setup measured
    inside 2–3 s that's more accurate than Moonshine.
- **small.en vs base.en:** small.en is more accurate (7.2% vs 9.2%;
  dictionary words 18.6% vs 28.8%) but 2.4× the CPU per sentence.

### Can small.en reach 2 s on 4 cores?
Latency budget after the speaker stops:

| Step | Time |
|---|---|
| Pause detection | 0.45 s |
| small.en transcription | ~1.3 s (more under contention) |
| Gemma, first words | ~0.35–0.4 s |
| Gemma, full sentence | ~0.7–1.0 s |
| Piper TTS, first clause | ~0.1 s |
| **Total** | **≥ 2.6 s; 3.7 s measured** |

**Full translated speech in 2 s is not realistic on 4 cores with small.en.**
"First translated words in ~2 s" may be reachable with:
- speculative transcription starting at ~0.2 s of silence;
- shrinking Whisper's fixed 30 s encoder window for short clips
  (whisper.cpp `audio_ctx`, or distil-small.en);
- a shorter pause threshold.

Proposed, not yet tested.

### Target: translated speech *playing* within 2 s of each sentence ending
For example, a 5 s sentence starting at 0 s should be playing by 7 s.
`rt_latency_test.py` now simulates the browser's back-to-back playback queue,
because arrival time isn't when the listener hears it. Whisper small.en +
vocab, the same 133 s Indian-English recording, English → Spanish:

| Config | Arrives (avg) | Starts playing (avg / p90) | Within 2 s | Within 3 s |
|---|---|---|---|---|
| Desktop, 4 threads | 2.7 s | 4.1 s / 5.8 s | – | – |
| Desktop, 8 threads | 2.7 s | 4.2 s / 5.6 s | 0% | 25% |
| Desktop, 8 threads, 0.3 s pause, no partials | 2.5 s | 4.8 s / 7.2 s | 0% | 22% |
| 4 cores / 8 GB, 0.3 s pause, no partials | 8.7 s | 9.7 s / 14.2 s | 0% | 4% |

**Not achievable with small.en.** Two delays stack:
1. **Processing:** ~2.5–2.7 s before any audio exists (pause wait,
   transcription ~1.2–1.7 s, Gemma, TTS). More threads barely help.
2. **Playback queueing:** +1.5–2 s, because the translated (Spanish) speech is
   longer than the source and these speakers barely pause. The last clip
   finished ~6.7 s after the speaker stopped. This affects every STT engine.

A shorter pause (0.3 s) made it worse: more segments meant more LLM calls, and
on 4 cores the delay snowballed.

**Levers toward ~2 s:**
- faster TTS speaking rate (~1.2×) plus a "translate concisely" prompt, to
  attack the queueing;
- a faster STT (Moonshine medium on desktop, Whisper base.en on 4 cores);
- speculative early transcription.

2.5–3 s to playback is the realistic goal on 4 cores.

### Dictionary ("Vocabulary") feature
- **In the app:** Settings → *Vocabulary* (one term per line, saved in the
  browser), sent with every realtime session and every `/api/stt` request.
- **On the backend:** defaults from `STT_DICTIONARY` (comma-separated) or
  `STT_DICTIONARY_FILE` (one per line).
- **Per engine:** Whisper gets `hotwords`, Qwen3 its system prompt (cached
  until it changes), Whistle `keywords`. Moonshine has no biasing.

---

## 10. Infrastructure incident: C: drive full → Docker moved to E:

- **Cause:** C: (200 GB) reached 0 bytes free. Docker's single virtual disk
  (`AppData\Local\Docker\wsl\disk\docker_data.vhdx`, 39.5 GB) held every
  image, container and volume, models included. Docker stopped responding and
  the running benchmark was lost.
- **Migration:**
  1. Stopped Docker Desktop and WSL.
  2. Copied the disk to `E:\DockerDesktop\wsl\` with robocopy and verified
     it by **SHA-256**.
  3. Set `CustomWslDistroDir: "E:\DockerDesktop\wsl"` in
     `%APPDATA%\Docker\settings-store.json` (backup at
     `E:\DockerDesktop\backup\`).
  4. Started Docker and confirmed it uses the E: disk with all images and
     volumes intact.
  5. Only then deleted the C: copy.
- **Result:** C: went from 0 to ~45 GB free.
- **Remaining on C::** Docker's 100 MB system disk (`wsl\main\ext4.vhdx`),
  which holds no user data.

---

## 11. Where we are now

### Architecture
```
Desktop                                   Docker container "gemma-backend" (headless, on E:)
───────────────────────────               ───────────────────────────────────────────────
Browser → localhost:5173                  :3001 WebSocket: audio in → text + speech out
  React app (Vite, frontend/)       ───►  :3000 HTTP: /api/stt /api/tts /proxy /health
  FROM English → TO target                 STT (pause-segmented or streaming)
  Settings → Vocabulary                    → Gemma 4 E2B (LiteRT-LM) → Piper/Kokoro TTS
```

### STT engines (`STT_ENGINE`)
| Value | Engine | Use |
|---|---|---|
| `moonshine` (default) | Moonshine v2 streaming via moonshine-voice 0.1.6 | Fastest on desktop; least accurate on Indian English; no dictionary |
| `whisper` | faster-whisper int8; `WHISPER_MODEL=small.en` (default) or `base.en` | **Recommended for Indian English**; dictionary via hotwords |
| `qwen3` | Qwen3-ASR-0.6B, C engine | Most accurate; too slow for realtime on CPU |
| `whistle` | Cactus Whistle | Cheapest CPU; less accurate; hallucinates on fragments |

### Main settings (environment variables)
- **Engine and models:**
  - `STT_ENGINE`, `STT_INPUT_LANGS` (`en`), `STT_EN_MODEL` (Moonshine size)
  - `WHISPER_MODEL`, `WHISPER_THREADS`, `QWEN3_THREADS`, `WHISTLE_THREADS`
- **Dictionary:** `STT_DICTIONARY`, `STT_DICTIONARY_FILE`
- **Segmenting:** `RT_SEGMENT_PAUSE` (0.45 s), `RT_SEGMENT_MAX` (8 s),
  `RT_SEGMENT_PARTIAL` (1 s; 0 = off)
- **Moonshine updates:** `RT_STT_UPDATE_INTERVAL`, `RT_STT_PARTIAL_INTERVAL`
- **Other:** `RT_CONTEXT_LINES` (0), `RT_DEBUG`, `REALTIME_PORT` (3001)

### Translation engines (chosen per session in the UI; see §13)
| Engine | Targets | Notes |
|---|---|---|
| Gemma 4 E2B (default) | ar, de, es, fr, ja, zh, ko | LLM via LiteRT-LM, streamed |
| Mozilla (Firefox Translations) | de, es, fr | Bergamot; ~10 ms per sentence; ~230 MB per loaded pair |

### Running right now
- `gemma-backend` (image `gemma-translator:mozilla-mt`) with
  `STT_ENGINE=whisper`, `WHISPER_MODEL=small.en`, no CPU limits.
- Vite frontend on :5173.

### Tools
| Script | Purpose |
|---|---|
| `backend/tools/rt_latency_test.py` | Streams a WAV at real-time pace; reports per-line latency |
| `backend/tools/bench_stt.py` | English STT engines on read speech (Moonshine, sherpa-onnx, Whistle) |
| `backend/tools/bench_indic.py` | Indian-English benchmark with dictionary biasing (WER / B-WER / U-WER, speed, memory) |

### Commits on `websocket-realtime`
| Commit | Summary |
|---|---|
| `faf5eb1` | Realtime WebSocket streaming translation mode |
| `e33c62e` | English-only input, English → N UI, non-overlapping panels |
| `e9a3a4c` | Headless Docker backend; frontend runs separately |
| `1ead5d5` | moonshine-voice 0.0.65 → 0.1.6 |
| `0efbbcf` | PoC: Cactus Whistle STT engine |
| `e86035a` | Indian-accented English: Whisper and Qwen3-ASR engines, dictionary |

---

## 12. Open issues and next steps

1. **Measure on a real Raspberry Pi 5.** All "4-core" numbers come from faster desktop cores.
2. **Hit "translated speech playing within 2 s of sentence end":**
   - The Mozilla engine (§13) got de/es/fr to 2.8 s average (41% within
     2 s) on desktop and 3.2 s at 4 cores. Remaining delay: Whisper small.en
     (~1.5 s to text) plus queueing.
   - Attack playback queueing next: faster Piper speaking rate and concise
     translations. It costs 1.5–2 s today, regardless of engine.
   - Then faster STT: Whisper base.en, Moonshine, speculative early
     transcription, or a smaller Whisper encoder window (whisper.cpp
     `audio_ctx` or distil-small.en).

   small.en measured 0% within 2 s (§9).
3. **Japanese speech output is slow** (Kokoro only, ~0.8× real time). It needs
   a faster Japanese voice.
4. **Pause detection is energy-based and crude.** Test with a real microphone
   in a noisy room; consider a proper voice-activity detector (Silero).
5. **Made-up text from Whisper and Whistle** on fragments or silence (e.g.
   "Thank you."). Consider filtering, or no-speech / log-probability
   thresholds.
6. **Hinglish:** evaluate Srota (Qwen3-ASR Hinglish fine-tune) and
   Hinglish-capable Whisper fine-tunes.
7. **Offline kiosk:** prefetch Whisper / Qwen3 / Whistle weights at
   deploy time. They currently download on first use.
8. **Possibly broken on `main`:** `setup.sh` uses `pip install --require-hashes`,
   but `requirements.txt` has no hashes. Never run here; likely fails as-is.
9. **Docker disk on E: holds prototyping leftovers that can be removed:**
   images `stt-bench-indic` (3.7 GB), `stt-bench-qwenc`,
   `gemma-translator:realtime / headless / headless-016 / headless-whistle`,
   and volume `stt-bench`.

---

## 13. Mozilla translation engine (Firefox Translations models)

**Question:** can a dedicated translation model replace the LLM for some
languages, freeing memory and CPU for speech recognition and TTS?

**Survey (no build).** Options considered:
- OPUS-MT / MarianMT (en→ja has only a Bible-trained model);
- Firefox Translations (Bergamot);
- TranslateGemma 4B;
- Tencent Hy-MT 1.5 / Hy-MT2 1.8B;
- Liquid LFM2-350M-ENJP-MT;
- Seed-X 7B;
- NLLB (CC-BY-NC);
- M2M100;
- Seamless / Hibiki / Canary for direct speech translation.

The user chose to try Mozilla's Firefox Translations models for **en→de,
en→es and en→fr**, selectable in the UI next to Gemma.

**What was built**
- **`backend/mozilla_mt.py`:**
  - Fetches the newest release-channel files for a pair from Firefox's
    public Remote Settings collection `translations-models`, verifies each
    file's SHA-256, and caches them under `~/.cache/mozilla-mt`.
  - Versions used: en-de 2.1, en-es 2.1, en-fr 2.0 (~32 MB int8 model, 4 MB
    shortlist, 0.8 MB vocab).
  - Runs them with Firefox's decoding settings (greedy, int8 shortlist).
- **Engine build:** browsermt/bergamot-translator, compiled in a Dockerfile
  stage. PyPI wheels stop at Python 3.10. Fixes needed:
  - Remove Marian's `-Werror`: GCC 12 flags intgemm's AVX-512 intrinsics.
  - Replace the bundled pybind11 with v2.13.6 (the old one fails on 3.12).
  - Disable the build's submodule refresh, which silently reverted pybind11.
  - Install `libopenblas-dev`: without BLAS, Marian aborts at the first
    translation.
- **Memory fix:** a Bergamot `Service` keeps every model it has run alive
  (+185 MB per language switch). The translator now replaces the Service on
  each switch, so memory stays at ~270–320 MB for the process.
- **Realtime:** `"mt": "mozilla"` per session. One call per finished line
  (~10 ms; ~0.2 s to switch pairs from cache). The whole translation goes to
  TTS at once.
- **Batch:** `POST /api/translate`.
- **Speech output:** German and French added
  (`piper_de_DE-thorsten-medium`, `piper_fr_FR-siwis-medium`).
- **UI:**
  - A GEMMA / MOZILLA button in the result header, the M key, and
    Settings → Translation Engine.
  - The target list follows the engine.
  - German and French added to the Gemma list too.

**Results.** Same 133 s Indian-English recording and playback-lag metric as
§9; Whisper small.en; target Spanish.

| Setup | Engine | Text after sentence end (avg) | Speech starts playing after sentence end (avg / p90) | Playing within 2 s | Within 3 s |
|---|---|---|---|---|---|
| Desktop | Gemma | 2.54 s | 4.12 s / 6.48 s | 0% | 38% |
| Desktop | **Mozilla** | **1.60 s** | **2.78 s / 4.44 s** | **41%** | **69%** |
| 4 cores / 8 GB | Gemma (§9) | – | 9.66 s | 0% | 4% |
| 4 cores / 8 GB | **Mozilla** | **1.74 s** | **3.19 s / 4.18 s** | 3% | 59% |

- **Remaining delay:** text now arrives ~1.6 s after each sentence ends,
  which is almost all Whisper small.en; translation itself is ~10 ms.
- **4 cores / 8 GB:**
  - The 9.7 s snowball is gone, because the translation no longer competes
    with Whisper for the 4 cores.
  - Container memory peaked at 1.25 GB.
  - litert-lm stayed at 100 MB: Gemma is only loaded when a Gemma request
    arrives.
- **German / French spot check** (first 50 s): text +1.3–1.7 s. French
  playback averaged 2.3 s after sentence end, with 69% within 2 s.
- **Quality, by inspection:** fluent and literal, and names pass through
  (Rajesh, Koramangala). Like Gemma, it translates Whisper's fragments
  literally ("Empezando con"). There is no prompt, so there is no vocabulary
  control or "be concise" instruction.

---

## 14. Consolidation into the base prototype (2026-12-11)

Everything except **Whisper small.en + vocabulary → Mozilla translation →
Piper** was removed from the working tree. It remains in git history up to
`9b799e0`.

- **Removed:**
  - Gemma / LiteRT-LM and `/proxy`
  - Moonshine, Qwen3-ASR and Whistle speech recognition
  - Batch mode: `/api/stt`, `/api/tts`, `/api/translate` and the realtime toggle
  - The GEMMA / MOZILLA engine switch
  - Arabic, Japanese, Chinese and Korean targets
  - Kokoro voices
  - The Raspberry Pi kiosk scripts and service, and `/api/volume`
  - The enclosure STL files
  - `bench_stt.py` and `bench_indic.py`
- **Smaller install:** 14 Python packages were dropped from
  `requirements.txt`; the remaining pins are unchanged. The Docker image no
  longer builds qwen-asr or starts litert-lm.
- **Check after the purge** (same 133 s Indian-English recording, Spanish,
  desktop), run in the same session as the pre-purge image for comparison:

| Image | Text after sentence end (avg / p90) | Speech playing after sentence end (avg / p90) | Within 2 s | Within 3 s |
|---|---|---|---|---|
| Before purge (`mozilla-mt`) | 1.71 s / 1.97 s | 2.86 s / 4.12 s | 31% | 66% |
| After purge, run 1 | 1.86 s / 2.36 s | 3.20 s / 4.96 s | 25% | 53% |
| After purge, run 2 | 1.81 s / 2.13 s | 3.03 s / 4.76 s | 25% | 62% |

  The speech-recognition, segmenting and translation code paths are unchanged.
  The 0.1–0.15 s gap is within run-to-run noise but was not confirmed with
  more runs. Container memory was 1.1 GB.

## Sources
- Svarah: Evaluating English ASR Systems on Indian Accents: https://arxiv.org/pdf/2305.15760
- Open ASR Leaderboard adds Indian English (Monsoon): https://huggingface.co/blog/open-asr-leaderboard-global-south
- Monsoon en-IN dataset: https://huggingface.co/datasets/VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN
- Qwen3-ASR technical report: https://arxiv.org/html/2601.21337, model: https://huggingface.co/Qwen/Qwen3-ASR-0.6B
- antirez/qwen-asr (C engine): https://github.com/antirez/qwen-asr
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- Moonshine v2 paper: https://arxiv.org/abs/2602.12241; benchmarks: https://moonshine-voice.readthedocs.io/en/latest/using/benchmarks/
- moonshine-ai/moonshine-v2 repo: https://github.com/moonshine-ai/moonshine-v2
- Cactus Whistle: https://huggingface.co/Cactus-Compute/whistle
- Srota (Hinglish Qwen3-ASR fine-tune): https://huggingface.co/Surajgameramp/srota
- TurboBias (NeMo context biasing): https://arxiv.org/pdf/2508.07014
- Firefox Translations models (MPL-2.0): https://github.com/mozilla/firefox-translations-models; registry: https://mozilla.github.io/translations/firefox-models/
- Bergamot translator: https://github.com/browsermt/bergamot-translator
- TranslateGemma: https://arxiv.org/abs/2601.09012
- Tencent Hy-MT2: https://github.com/Tencent-Hunyuan/Hy-MT2
- Liquid LFM2-350M-ENJP-MT: https://huggingface.co/LiquidAI/LFM2-350M-ENJP-MT
