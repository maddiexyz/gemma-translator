# History: how the design got here

This file records earlier designs and what they taught us. It is not a description of the system.
The current design is the hub and nodes: the hub recognizes and translates, then sends only text, and
each listener's node board synthesizes the speech. It is described in the [README](../README.md) and in
[SIM_REPORT](SIM_REPORT.md).

The numbers below are copied from the write-ups of the time, with their original source tags:

| Tag | Meaning |
|---|---|
| **[proxy]** | Measured on an x86 stand-in: Intel i7-11800H, 4 pinned physical cores, Docker/WSL2, boost on. Optimistic compared with a Pi-class board. |
| **[projected]** | Scaled to a Raspberry Pi 5 with a CPU ratio of 2.36-3.88. No Pi was used. |
| **[research]** | From the fact-checked research notes in `research/` (`research/SYNTHESIS.md`). |
| **[derived]** | Arithmetic on the sources above. |

The scripts and raw data behind the single-box measurements were removed from the repository on
2026-12-19, so those numbers cannot be regenerated from this branch.

---

## Timeline

| Date | Design | What happened |
|---|---|---|
| 2026-12-10 to 12-11 | **Desktop web prototype.** Browser microphone → Whisper small.en → Mozilla (Firefox Translations) MT → Piper voice → browser speaker, for English → German, Spanish and French, on a desktop CPU. | It worked on a desktop. Its README recorded translated text about 1.6-1.9 s after each sentence ended, on a 133 s recording of Indian-accented English. It is in git history (commit `c7dae1e`, branch `whisper_small-mozilla_mt`). |
| 2026-12-15 | **Nemotron LAN hub.** Streaming Nemotron ASR, English → French and German, with a LAN web app for one speaker and listener channels. | Nemotron streaming ASR was first used here; the current hub keeps it. It is in git history (commits `d6693a5` and `7c2949b`, branch `hub-nemotron`). |
| 2026-12-16 to 12-17 | **Single-box Pi 5 translator.** One Pi 5 does ASR, MT into ten languages and all ten voices, then streams captions and audio to phones over its own Wi-Fi. | Studied and built in this folder. The verdict was **no**: speech for ten languages is far beyond one Pi's CPU (below). |
| 2026-12-18 | **Hub and nodes.** The hub keeps ASR and MT and sends only text by multicast. Each listener has a small node board that joins one language and synthesizes it. | Current design. It has a container simulation, a board benchmark and [SIM_REPORT](SIM_REPORT.md). |
| 2026-12-18 to 12-19 | **Web UI demo of the hub and nodes.** Web pages stand in for the missing hardware. A node's page acts as that device's screen and language knob. | `sim/run_demo.sh`. On 2026-12-19 the branch was cut down to this design. |

---

## The single-box design (2026-12-16 to 12-17)

```
mic / browser speaker ─► Nemotron streaming ASR ─► segmenter ─► NLLB-200-600M (all 10 languages, one batch)
   ─► TTS for languages with listeners (Piper x7, MMS x3) ─► Opus over WebSocket to phones on the Pi's own Wi-Fi
```

The question was whether one CPU-only Raspberry Pi 5 could translate live English into all ten
languages, as text and speech, in under 1 s. It was answered on the x86 proxy and projected to a Pi.

### Why it was abandoned

- **Speech for ten languages does not fit on one Pi.**
  - All 10 voices need about **3.0-3.5 proxy cores**, which is **7-14 Pi 5 cores**, against the Pi's 4 [derived/projected].
  - At the CPU's theoretical FP32 peak, the 10 primary voices need 77.8 GMAC/s of the 76.8 GMAC/s available [derived].
  - In the 10-voice real-time run, 9 languages had **80-95% of their segments skipped** [proxy].
  - The projection was that a Pi 5 could voice about **2-3 Piper-voiced languages at a time**, starting at least 3.4-6.9 s after the phrase ends [projected].
- **Audio over the Pi's Wi-Fi does not scale.** The onboard radio serves 8 phones [research], and every listener's audio stream costs airtime.
- **Text alone was also slow on a Pi**: a median of 2.5-4.1 s after the speaker stops [projected]. This problem carried over to the hub (below).

Moving speech synthesis to one small board per listener takes the voices off the hub's CPU, and only
text goes over the air. That is the hub-and-node design.

### Ideas from it that were dropped or moved

| Idea | What happened to it |
|---|---|
| Audio to phones: Opus encoded once per language, a WebSocket per phone, a WASM decoder, a captive portal | Replaced by node boards. The web app in `server/` now only serves the demo. |
| Demand-driven TTS: synthesize only languages someone listens to | Not needed: each node synthesizes its own language. |
| Lateness-based speed-up (1.25x) and skipping stale segments | Moved to the node (`sim/node.py`). |
| Phones speaking the captions with their own voices (Web Speech API) | Dropped; nodes speak. |
| CTranslate2 for MT | Rejected. The custom ONNX Runtime engine was 3.2-3.6x faster per segment on the same cores [proxy]. |
| int4 MT weights | Slower than int8 on x86 at batch 10 [proxy]. Untested on the A76. |
| 160 ms ASR chunks on a Pi | Too slow: the sibling Nemotron model runs at RTF ≈ 1.0 at 160 ms on a Pi 5 [research]. |
| Pi 5 VideoCore GPU, Hailo-10H, overclocking | No help: the GPU is 2.75-3.71x slower than the CPU, the Hailo-10H cannot compile NLLB, and overclocking gains about 0% for memory-bound decode [research]. |

---

## What carried over into the current hub

The hub runs the single-box design's ASR, segmenter and MT unchanged, without TTS. These results
still describe it.

### Speech recognition

The hub uses NVIDIA Nemotron Speech Streaming EN 0.6B (sherpa-onnx int8 export, 560 ms chunks), with
causal automatic gain control [proxy]:

| Test set | WER (95% CI) | CPU-s per audio-s |
|---|---|---|
| Svarah, 300 Indian-English clips | 13.4% (11.4-15.8) | 0.60 |
| FLEURS en_us test, 200 clips | 7.8% (6.5-9.1) | 0.61 |

- **Commit delay.** A phrase can be committed for translation **0.57 s (p50) / 0.92 s (p90)** after the speaker stops. This is measured on the audio clock, so no CPU makes it shorter.
- **160 ms chunks** bring the commit delay to 0.34 / 0.53 s, but a Pi CPU cannot run them [research].
- **Pi 5 cost.** A Pi needs at least 2 ASR threads. The sibling Nemotron 3.5 model measures RTF 0.34-0.36 at 560 ms with 4 threads on a Pi 5. No Pi data exists for the EN model [research].

### Segmentation

The defaults are a 1.2 s ASR endpoint plus a 0.3 s VAD release. They give 1.82 segments per sentence
and a commit 0.57 / 0.92 s (p50 / p90) after speech ends [proxy].

### Translation engine

The engine is NLLB-200-distilled-600M on a custom ONNX Runtime engine (`s2st/mt_nllb_ort3.py`). It
encodes once and decodes all 10 languages as one int8 batch. It uses a 67,796-token "near-miss"
vocabulary plus per-segment source-copy rows, and publishes each language as soon as its row finishes.

| Trick | Effect at the time | Kept |
|---|---|---|
| Encode once and share cross-attention K/V across the 10-row batch | 2.25 → 1.02 s per clause at 4 threads, compared with stock CTranslate2 [proxy] | yes |
| Fewer graph ops in one thread pool; a hand-built fused graph (494 → 195 ops) | 39.1-40.6 ms per decode step at full vocabulary [proxy] | yes |
| Near-miss vocabulary from the full model's top-8 candidates (67.8k tokens) plus source-copy rows | −31% ms per step against the full vocabulary, at −0.07 chrF++ [proxy] | yes (default) |
| Repetition guard | Stops loops in 7.6% of Dzongkha and 4% of Burmese sentences [proxy] | yes |
| Sinhala ZWJ restoration | +2.18 chrF++, and conjuncts render correctly [proxy] | yes |
| 2 MT threads instead of 4 | Only 9% slower, and it frees cores for ASR [proxy] | 2 on a Pi |
| Clause mode: commit at a comma, semicolon or colon once at least 8 words are open | Real-time text latency 1.60 → 1.48 s p50, −0.25 chrF++ [proxy] | yes on a Pi |

Speed per segment, all 10 languages at 4 threads: **0.61 / 0.82 s** for a 9-word clause and
**1.27 / 1.73 s** for a sentence (p50 / p90) [proxy].

Quality: FLORES-200 devtest, chrF++, 1,012 sentences × 10 languages, int8 greedy, the same batched decode [proxy]:

| Variant | npi | dzo | urd | afr | swh | fra | zsm | mya | sin | vie | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Meta published, NLLB-600M [research] | 49.0 | 30.1 | 46.6 | 62.4 | 58.0 | 67.0 | 63.5 | 29.3 | 42.4 | 56.4 | 50.47 |
| Full vocabulary | 47.3 | 29.9 | 45.0 | 61.1 | 56.1 | 65.3 | 62.6 | 28.3 | 39.6 | 55.0 | 49.03 |
| **Default** (67,796 near-miss + source rows) | 47.2 | 29.9 | 45.0 | 61.0 | 56.0 | 65.2 | 62.4 | 28.4 | 39.6 | 55.0 | **48.96** |
| Default + Sinhala ZWJ post-processor | | | | | | | | | **41.8** | | |

### Projected text latency of a Pi 5 hub

This projection came from the single-box study, which tested the same ASR, segmenter and MT; SIM_REPORT
cites it. The real-time proxy runs were replayed with Pi costs at a CPU ratio of 2.36-3.88 [projected]:

- The median translation appears **2.5-4.1 s** after the speaker stops (p90 3.7-6.6 s).
- All 10 languages are out by **2.7-4.6 s** at p50 (4.1-7.2 s at p90).
- Essentially none (≤ 1%) arrive within 1 s.

The floor for a perfect engine, with no software overhead, is about **0.84-1.1 s at p50 and 1.4-1.9 s
at p90** for a clause in all 10 languages, before Wi-Fi [derived]. It is set by the Pi's memory
bandwidth: decoding all 10 languages reads about 266 MB per step. The single-box projection also put
the hub's stages at ≤ 1.4 core-s/s for ASR and 0.7-1.1 core-s/s for MT, of the Pi's 4.0 [projected].

### Faster hub boards that were considered

These floors come from the single-box study; SIM_REPORT cites them [derived]:

- **Jetson Orin class:** 102 GB/s of memory bandwidth. Text floor about **0.42 s p50 and 0.69 s p90**, with 160 ms ASR chunks. It was later ruled out for the hub's size (a project decision).
- **RK3588:** 0.9-2.0 s per clause for MT alone [projected].

### Licences

- NLLB-200 is CC-BY-NC-4.0 (`research/mt_langs.md`).
- The MMS-TTS voices are CC-BY-NC-4.0 (`tts/MANIFEST.json`).
- Nemotron is under the NVIDIA Open Model License (`research/asr_edge.md`).
- Piper voices carry per-voice licences (`tts/MANIFEST.json`).

### Caveats that still apply

- **The Pi/proxy CPU ratio (2.36-3.88) is uncertain** until a real board is measured.
- **The Pi ASR figures are from a sibling model** (Nemotron 3.5), not the EN model.
- **int8 is not bit-identical across machines.** Only 13 of 30 NLLB outputs matched between x86 and arm64 under QEMU, so measure quality on the board.
- **Gain matters.** The FLEURS test stream is very quiet. With levels normalized, WER fell from 11.7% to 10.3%, so microphone gain matters for the hub's ASR.
