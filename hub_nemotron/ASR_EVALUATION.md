# Speech recognition for the hub: evaluation and recommendation

*Status: 2026-12-15. All numbers were measured on this project. Hardware: i7-11800H, Docker on WSL2, turbo boost on. Treat absolute speeds as optimistic for a small single-board computer (see Limitations).*

## Recommendation

**Use NVIDIA Nemotron Speech Streaming 0.6B (INT4 ONNX) as one continuous, cache-aware stream, with gated feeding and the context kept across pauses.** This is the hub default, config **c3**:

```
ASR_FEED_MODE=gated   ASR_RESET_S=0 (never reset)   ASR_FLUSH_S=0.75   ASR_PAUSE_S=0.6   GATE_MODE=energy
```

On a 7-minute lecture-style stream, with the same 2-core ASR budget for every method:

- **Accuracy:** about 10 points lower WER than Whisper small.en's live path.
- **Latency:** text appears about 6× faster.
- **Load:** stays well inside real time.

It ties continuous feeding on accuracy, but has lower tail latency, uses less compute and skipped no speech.

## The three deployment methods

| | Method | How it runs |
|---|---|---|
| **A** (recommended) | **Nemotron, streaming, gated** (hub c3) | One Nemotron stream per session; the encoder caches and decoder state are never reset. The energy gate stops feeding during pauses. At each pause, 0.75 s of digital silence is fed straight away so the last word comes out; then the words are committed and released to translation. |
| **B** | **Nemotron, streaming, continuous** (hub c5b, `ASR_FEED_MODE=continuous`) | Same model and state, but every frame is fed, room tone included. The gate only decides when to release text, after 0.75 s of real audio past the end of speech has been decoded. |
| **C** | **Whisper small.en, utterance-based live path** (backend `realtime.py`) | `SpeechSegmenter` cuts the stream at pauses (or at 8 s), and each piece is decoded whole by faster-whisper (CTranslate2 int8, greedy). Live partial text comes from re-decoding about once a second. Best tuned version (wc): 0.7 s pause, the previous two lines as `initial_prompt`, and filters against made-up text. |

## Test setup (lecture stream)

- **Audio:** 7.0 minutes: 37 clips of one Svarah speaker (female, Bodo L1, the metadata group with the most extempore speech), 366 s of speech and 560 reference words.
  - Pauses: 70% are 0.3–0.8 s, 20% are 0.8–2 s and 10% are 3–8 s; four are longer than 5 s.
  - Pauses are filled with room tone at the speaker's own noise floor, not digital silence.
  - Built by `test_svarah/lecture/build.py`.
- **Real time:** the stream is played in real time.
  - A and B run through the whole hub container: ASR → Opus-MT → Piper, with French and German listeners.
  - C runs the backend's live code unchanged, with no translation or speech running alongside, which favours C.
- **CPU:**
  - Hub pinned to CPUs 0,2,4,6, with the ASR on 0,2 and 2 threads; translation and speech get 4,6.
  - Whisper pinned to CPUs 0,2 with 2 threads, the same ASR budget.
- **Scoring:**
  - **WER:** Whisper English normaliser on both sides. All reference text is joined and compared in one alignment with all emitted text. Errors are counted per clip for a 1,000-resample bootstrap 95% CI and paired differences.
  - **First text:** from the moment a clip starts playing to the first live text that covers it.
  - **To translation:** from the clip's end to its last text being handed to translation.
  - **Lag:** from the end of a segment's English speech to the first translated audio frame arriving at the listener.

## Results

| Metric | **A: Nemotron, gated (recommended)** | B: Nemotron, continuous | C: Whisper small.en live path (best tuned) |
|---|---|---|---|
| WER % (95% CI) | **12.86** (8.38–18.40) | 12.86 (8.26–18.02) | 22.14 (16.82–28.21) |
| Paired Δ vs A (95% CI) | – | 0.00 (same text, except fewer deletions and more insertions) | **+9.29 pt** (+4.17 to +14.71) |
| Substitutions / deletions / insertions | 33 / 13 / 26 | 33 / 10 / 29 | 59 / 22 / 43 |
| Text pieces sent to translation | 75 segments (median 8 words) | 84 segments (median 7 words) | 105 lines, many of 1–3 words ("the", "and…", "Um…") |
| First live text, p50 | **1.33 s** | not scored | 7.5 s (p90 13.9 s) |
| Clip end → text sent to translation, p50 / p90 | **1.33 s** / 5.95 s ¹ | — | 5.89 s / 11.79 s |
| ASR release after speech, p50 / p90 | **1.07 s / 1.68 s** | 1.18 s / 1.66 s | — |
| French translated audio lag, p50 / p90 / max | **1.58 / 2.40 / 3.29 s** | 1.69 / 3.08 / 4.66 s | not run (expected ≥ 6 s, since ASR alone takes 5.9 s) |
| German translated audio lag, p50 / p90 / max | **1.62 / 2.56 / 3.32 s** | 1.71 / 2.90 / 4.80 s | not run |
| Speech segments skipped for lateness | **0** | 2 | – |
| ASR compute (2 cores) | **≈ 0.42 s per audio s** (236 ms per 560 ms step; encoder runs only during speech) | ≈ 0.43 s per audio s (242 ms per step; encoder also runs through silence) | 0.75 s per audio s (about 3 s per call, whatever the line length) |
| Fell behind real time | never | never | barely kept up; the untuned live path (wa) fell 20.6 s behind |
| Words made up during pauses | 0 | 0 | 0 (the filter removed one "you") |
| Peak RAM, ASR | about 950 MB ² | about 950 MB ² | 1,251 MB |

¹ The p90 includes short segments the hub deliberately holds at a short pause until more words arrive (`SEG_MIN_WORDS_SHORT_PAUSE=6`).
² From the Nemotron engine measurements (943–959 MB). Peak RAM wasn't recorded per process inside the hub.

**This isn't about the model.** On the same 37 clips transcribed whole, with no segmenter and no live load, Whisper small.en scores **13.21%**, the same as Nemotron's 12.86%. The 9-point gap in C comes entirely from the live path:

1. **Cutting at pauses breaks sentences into fragments,** and Whisper guesses badly on fragments. Examples: "Adhesives from all over state" for "Artisans …", "Thank you for your thinking people", and "This is the best festival" invented twice.
2. **Whisper pads every call to a 30-second window,** so each call costs about 3 s on 2 cores, however short the line. Many short lines saturate the CPU, and live captions all but stop: 1–2 partials in 7 minutes.

Nemotron's state carries across pauses, so it never decodes fragments, and its compute per second of audio is constant.

**Why A over B:** the accuracy is identical. B feeds the encoder through every silence, which is more compute. It also has to wait for real silence before releasing text, adding up to about 0.7 s at p90, and it skipped 2 segments. B is worth revisiting with noisier real lecture audio, where the energy gate (which A relies on) may misjudge speech.

## How A's settings were chosen (ablation on the same stream)

| Config | Change from A | WER % | Paired Δ vs v2 (95% CI) | FR lag p50 / p90 | Notes |
|---|---|---|---|---|---|
| c1 (v2 hub) | reset after a 5 s pause | 13.75 | – | 1.64 / 2.38 s | 4 resets |
| **c3 = A** | – | **12.86** | **−0.89 (−1.89 to −0.18)** | **1.58 / 2.40 s** | the only significant improvement |
| c2 | reset after 5 s, 1.5 s flush | 14.82 | +1.07 (−0.58 to +2.87) | 1.93 / 2.63 s | ASR fell behind 10× |
| c4 | 1.5 s flush | 15.00 | +1.25 (−0.34 to +3.04) | 1.96 / 2.72 s | ASR fell behind 8× |
| c7 | Silero VAD gate | 15.89 | +2.14 (−1.43 to +5.68) | 2.19 / 2.81 s | more deletions; 3 skipped |
| c5b = B | continuous feeding | 12.86 | −0.89 (−2.55 to +0.38) | 1.69 / 3.08 s | 2 skipped |
| c5 | continuous, before the release fix | 12.86 | same as c5b | 2.33 / 3.08 s | segments cut by the 8 s cap; 9 skipped |

- **Never reset (c3 vs c1):** −0.89 points, the only difference with a CI that excludes zero.
  - Resets also make Nemotron drop isolated short words. On 122 one-word Svarah clips:
    - a fresh state per clip returned nothing for 99–122 of them;
    - one continuous state, with real silence fed after each word, returned nothing for 11 of them, at 27.0% WER;
    - Whisper on the same clips returned nothing for 5, at 50.0% WER.
- **0.75 s flush, not 1.5 s:**
  - In lecture flow the hub flushes about 75 times in 7 minutes. A 1.5 s flush adds 3–4 encoder steps each time, so the ASR falls behind, and the long stretches of digital silence fill the model's context.
  - The 1.5 s flush only helped isolated one-word replies after long silence. With 0.75 s, such a word can wait until the next speech.
- **Energy gate, not Silero:** gating with Silero cost accuracy; my guess is late speech onsets clip word starts, but that isn't confirmed. In continuous mode it changes only segmentation.

## Supporting evidence from other tests

| Test | Result |
|---|---|
| Svarah 1,000-clip sample, each clip whole (2026-12-11, older adapter, fresh state per clip) | Whisper small.en **9.41%** (8.43–10.56). Nemotron 11.69% (10.61–12.87), paired +2.28 (+1.52 to +3.04). The gap is almost all 122 very short clips (median 0.48 s, single words) for which Nemotron returned nothing. On clips longer than 2 s the two are within about 0.5–2 points. |
| 5-minute Svarah set, 55 clips, 4 cores | Whisper clip mode 9.39% (RTF 0.37). Nemotron as one stream 9.93% (RTF 0.37). Cactus Whistle clip mode 15.52% (RTF 0.16, 108 MB). Whistle stream mode 15.88% at **RTF 2.22**, so it can't run live. |
| Hub, 28-clip Svarah stream (v1 / v2 segmentation) | Nemotron 9.66%. French / German lag median 1.67–1.99 s. Encoder 239 ms per 560 ms step on 2 cores. No token revisions. |

## Limitations

- **Small sample.** One speaker, 560 words and one run per config, so the CIs are wide (about ±5 points). The A vs C gap and the reset effect are significant; most other differences are not.
- **Hard speaker.** WER here is 13–16% against about 9–12% on mixed Svarah, because Bodo L1 speakers had the highest error rates.
- **Not real lecture audio.** These are stitched read and extempore clips with synthetic room-tone pauses, not a real recorded lecture with corrected transcripts. Reverb, distance from the mic and audience noise are untested.
- **Hardware.** An x86 laptop with boost on. Speed on an ARM single-board computer (Orange Pi 5, Pi 5) is unmeasured. Whether the INT4 export runs on ARM is also unverified; its README says "x86-64 with AVX2".
- **Long runs.** Seven minutes is the longest test. Stability over 1–2 hours (latency drift, memory) is unverified.
- **Load difference.** C ran without translation and speech load, while A and B carried both. This favours C, so the comparison is conservative.

## Reproduce

All scripts are in `hub_nemotron/test_svarah/lecture/`:

```bash
docker build -t hub-nemotron:v3 hub_nemotron
docker run --rm -e HOME=/data -v gemma-data:/data -v "$PWD/hub_nemotron/test_svarah/lecture:/w" \
  --entrypoint python gemma-translator:stt-bench /w/build.py           # stream.wav + manifest.json
bash hub_nemotron/test_svarah/lecture/run_all.sh                     # hub configs c1-c7
bash hub_nemotron/test_svarah/lecture/run_config.sh c5b_continuous_fixed v3 -e ASR_FEED_MODE=continuous
# Whisper live path (C), same 2-core budget:
docker run --rm --cpuset-cpus=0,2 --memory=4g -e HOME=/data -v gemma-data:/data \
  -v "$PWD/hub_nemotron/test_svarah/lecture:/w" --entrypoint python gemma-translator:bench-edge \
  /w/whisper_live.py --name wc_pause07_context_filter --pause 0.7 --context --filter
# Scoring:
docker run --rm -v "$PWD/hub_nemotron/test_svarah/lecture:/w" -w /w --entrypoint python gemma-translator:stt-bench /w/score.py
docker run --rm -v "$PWD/hub_nemotron/test_svarah/lecture:/w" -w /w --entrypoint python gemma-translator:stt-bench /w/whisper_score.py
```

On Git Bash, prefix the `docker run` commands with `MSYS_NO_PATHCONV=1` and use `$(pwd -W)` in place of `$PWD`.

Results are in `summary.md` / `summary.json` (Nemotron configs), `whisper_vs_nemotron.md` / `.json` (A vs C), and `runs/` and `runs_whisper/` (raw logs and events).
