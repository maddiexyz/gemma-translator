# Offline live English → 10-language speech translator on a Pi-class board

> **Baseline for the earlier single-box design** (one device doing ASR, MT and all ten voices). It is kept because
> [SIM_REPORT](SIM_REPORT.md), the write-up of the current hub-and-node design, cites it. On 2026-12-19 the
> scripts used only for these single-box measurements were removed from this branch: `bench/run_all_timing.sh`,
> `bench/asr_eval.py`, `bench/mt_speed.py`, the `eval/` quality and end-to-end scorers, `eval/configs/` and
> `eval/run_*.sh`, the CTranslate2 and ORT v1 engines, and `docker/Dockerfile.tools`. The model build commands
> in §9 still apply; run step 4 by hand.

What is real, what is measured, what is projected, and where physics sets the floor.

Date: 2026-12-17. Work is in `edge_s2st/` on branch `edge-s2st`; nothing is committed.

**How to read the numbers.** Every number carries one of four sources:

| Tag | Meaning |
|---|---|
| **[proxy]** | Measured here on an x86 stand-in: Intel i7-11800H, 4 pinned physical cores, Docker/WSL2. **Boost on, not clock-matched: optimistic versus a Pi-class board.** |
| **[research]** | From the research synthesis (`research/SYNTHESIS.md`): nine research dimensions, each adversarially fact-checked (297 findings checked: every critical one plus a sample of the rest; 0 refuted). |
| **[derived]** | Arithmetic shown, from the two sources above. |
| **[projected]** | A Raspberry Pi 5 estimate made from [proxy] and [research] numbers. **No Raspberry Pi was available, so nothing here was measured on one.** |

Section 4 is [proxy] unless a line is tagged otherwise. `deploy/pi/BENCHMARK_ON_PI.md` turns every projection into a measurement once a Pi is available.

**Pi/proxy CPU ratio.** Projections divide the Pi's speed into the proxy's with a ratio of **2.36-3.88**:
- 3.88 is the top of the research's same-software ratio (faster-whisper/CTranslate2, Pi 5 vs an i7-8650U: 2.99-3.88) [research]. This proxy is faster than that chip, which would push the ratio up.
- 2.36 is what the Pi 5 speech-recognition measurement implies for ONNX Runtime int8. RTF 0.34-0.36 with 4 threads is at most 1.44 core-s per audio-s, against this proxy's 0.61 for the same architecture [research/derived].
- Every model here runs on ONNX Runtime, so which end applies is unknown until a Pi is measured.

---

## 1. Answer

| Question | Answer |
|---|---|
| Can a CPU-only Raspberry Pi 5 translate live English into all 10 languages, text **and** speech, in under 1 s? | **No.** Speech for all 10 languages is far beyond the CPU at any efficiency software has reached (Limit 1). For text, even a perfect engine with zero overhead would sit at about 1 s at p50 and well above it at p90 (Limits 2 and 3). Real kernels reach a fraction of the hardware's peak, so the projected median latency on a Pi 5 is 2.5-4.1 s. |
| Limit 1: speech output | At the efficiency measured in this pipeline, all 10 voices need about 3.0-3.5 proxy cores, which is **7-14 Pi 5 cores** against 4 [derived/projected]. At the CPU's theoretical FP32 peak, the 10 primary voices need 77.8 GMAC/s of the 76.8 GMAC/s available [derived]. Only a perfect engine with int8-decoder MMS voices would fit: about 1.9-2.6 cores for continuous speech, at peak rates [derived]. |
| Limit 2: speech recognition | With 560 ms chunks, a phrase can be committed for translation **0.57 s (p50) / 0.92 s (p90)** after the speaker stops. This is measured on the audio clock, so no CPU shortens it. 160 ms chunks bring it to **0.34 / 0.53 s** (measured), but a Pi cannot run them: the sibling Nemotron 3.5 model measures RTF ≈ 1.0 at 160 ms on a Pi 5, and no Pi data exists for the EN model [research]. Computing the last chunk adds 0.19-0.40 s on a Pi [research/derived]. |
| Limit 3: translation | Decoding all 10 languages as one batch reads about 266 MB per step. A 23-step clause therefore needs at least [derived]: 0.38 s at the Pi's datasheet bandwidth (17.07 GB/s); 0.45-0.48 s at the read bandwidths measured on a Pi 5 (13.8-14.9 GB/s); 0.57-0.63 s at the rates real int8 kernels reach. These figures include the bus share that recognition takes. |
| Floor for a perfect engine | **About 0.84-1.1 s at p50 and 1.4-1.9 s at p90** for a clause in all 10 languages, before Wi-Fi and audio [derived] (§5). At the rates real kernels reach it is 1.3-1.6 s at p50. |
| What a Pi 5 can do [projected] | **Text in all 10 languages.** The measured real-time runs, replayed with Pi costs (§6), give:<br>• median translation 2.5-4.1 s after the speaker stops (p90 3.7-6.6 s);<br>• all 10 languages published by 2.7-4.6 s (p50), 4.1-7.2 s at p90;<br>• essentially none (≤ 1%) under 1 s.<br>**Speech for about 2-3 Piper-voiced languages at a time**, starting at least 3.4-6.9 s after the phrase ends, and only for languages that have listeners. Dzongkha's MMS voice alone needs 1.4-3.0 cores. Phones that have a voice for the language can speak the text themselves. |
| Most promising, untested: Jetson Orin-class | 102 GB/s of memory bandwidth. Its floor would be about 0.42 s p50 and 0.69 s p90 [derived]:<br>• with 160 ms ASR chunks, commit at 0.34 / 0.53 s (measured on the audio clock);<br>• MT floor 0.08-0.09 s per clause, 0.15-0.16 s for a p90 segment.<br>That leaves room under 1 s for ASR compute, engine overhead and Wi-Fi. ASR and 10 voices on its GPU are unmeasured; the research calls it the best all-in-one candidate, pending benchmarks [research]. **RK3588** (A76 cores, up to about 2x the Pi's bandwidth, an NPU) sits in between: 0.9-2.0 s per clause projected for MT alone. |
| Hardware-independent limit | For the 5 verb-final languages (Nepali, Urdu, Sinhala, Burmese, Dzongkha), keeping lag under 1 s per **word** is impossible on any hardware. These languages put the verb after its object; English puts the object after the verb. So each translated verb has to wait until the English object and complements have been heard. Emitting earlier means guessing, and only 18.6-22.2% of anticipated words were correct in en→zh [research]. Professional interpreters run 2-4 s behind [research]. The achievable sub-second target is **commit latency**: the time from when a phrase ends to when its translation appears (§2). |

What exists now:
- **Code for the full pipeline**: microphone or browser speaker → streaming ASR → segmenter → 10-language NLLB → TTS → Wi-Fi web app.
- **Measured in real time on the x86 proxy**: ASR → segmenter → MT → TTS, fed from a WAV file with the web server off.
- **Server and web app**: tested separately with a synthetic publisher (50 listeners; headless Chromium). No full microphone-to-phone run has been recorded.
- **Pi 5 instruction set** (Cortex-A76 under QEMU): the components pass functional checks. These cover the shipped MT model, 25 voices, 11 ASR models and the server tests. The end-to-end pipeline was only import-checked there.
- **Pi deployment**: installer, hotspot setup and systemd service are written, untested on hardware.

Measured in real time on the x86 proxy (4 cores; a Pi 5 is projected 2.4-3.9x slower):
- From the moment the speaker stops until a translation is published: **1.60 s p50 / 2.18 s p90** in sentence mode, **1.48 / 1.91 s** in clause mode (median over sentence-language pairs). All 10 languages are out by 1.75 s and 1.61 s (p50).
- Even on this proxy, only 6-10% of sentence-language pairs arrive within 1 s (§4.5).
- Translating a 9-word clause into all 10 languages takes 0.61 s p50 in the offline 4-thread benchmark. In the real-time runs (3 MT threads), the last language is published 0.67 s (clause mode) or 0.76 s (sentence mode) after the commit.

---

## 2. What "under 1 second" can honestly mean

| Definition | Can it be under 1 s? | Why |
|---|---|---|
| Lag per word, verb-final targets (ne, ur, si, my, dz) | **No, on any hardware** | The object and verb must be heard before they can be translated. IWSLT's own "low latency" band for EN→JA is 2.5-3.5 s. Anticipation is right only 18.6-22.2% of the time (en→zh) [research]. |
| Lag per word, SVO targets (fr, vi, ms, sw; af partly) | Only at a large quality cost | Best published EN→DE: AL 0.92-0.95 s (0.95 s at −18.7% BLEU), not computation-aware [research]. |
| Per sentence, measured from the sentence start | No | Bounded by sentence length: a mean TED sentence is 6.3 s [research]. |
| **Commit latency**: end of an English phrase → its translation on the phone | **Yes, on faster hardware**: the Jetson-class floor is about 0.42 s p50 (untested). On a Pi 5 only a perfect engine reaches it at p50, and nothing does at p90 (§5) | Budget = commit decision + ASR compute of the last chunk + MT for the last segment + network. |
| Audio for all 10 languages kept at about 1x speed | Only with rate control or dropping | Translated speech runs 1.12-1.53x as long as the English (Swahili 1.53x, Burmese 1.47x) [research]. The pipeline speeds voices up and skips stale audio (§3). |

The pipeline is therefore measured on two things:
- **Text latency**: counted from the moment the speaker actually stops talking, as marked by the Silero VAD on the clean source audio.
- **Ear-voice span** (audio): counted from the end of the segment's last word, using the ASR word timestamp.

---

## 3. The system that was built

```
mic / browser speaker ─► AGC ─► Nemotron streaming ASR (560 ms chunks, punctuation) ─► segmenter
   (Silero VAD release + ASR endpoint + sentence/abbreviation rules + max-length cut)
─► NLLB-200-600M, custom ONNX Runtime engine: encode ONCE, decode all 10 languages as ONE batch
   (fused graph, int8, 67.8k-token near-miss vocabulary + per-segment source-copy rows,
    repetition guard, length caps, Sinhala ZWJ restoration, special-token filter)
   each language is published the moment its batch row finishes
─► TTS only for languages someone is listening to (Piper x7, MMS x3, eSpeak fallback),
   streamed in 32-frame windows; lateness-based speed-up (1.25x) and skip keep audio lag bounded
─► aiohttp broadcast: one WebSocket per phone, Opus encoded once per language,
   WASM decoder on the phone, bundled fonts for the 5 non-Latin scripts, captive portal
```

| Part | Files | Status |
|---|---|---|
| MT engine | `s2st/mt_nllb_ort3.py`, `tools/build_nllb_step_v3.py`, `tools/collect_topk_vocab.py` | Matches transformers' greedy decoding on 4 FLORES dev sentences × 10 languages (`results/quality/validate_ort_vs_hf.txt`). fp32 full-vocabulary graph: 39/40 identical. fp32 default model (67.8k vocabulary + source rows): 39/40. The fp32 differences are a Dzongkha repetition loop. The deployed int8 variant gives 17/40 identical: int8 quantization changes word choices, and its quality is measured directly in §4.2. |
| ASR | `s2st/asr.py` (11 configurations) | Nemotron int8 (sherpa) is the default. |
| TTS | `s2st/tts.py` (48 voice ids) | All 10 languages:<br>• MMS fp32 (dz, my, ms) matches PyTorch VitsModel (corr ≥ 0.9999999991);<br>• Piper voices are identical to their original ONNX graphs;<br>• MMS int8-decoder voices reach corr 0.989-0.998 against fp32. |
| Segmenter and pipeline | `s2st/segmenter.py`, `s2st/pipeline.py` | Real time and live input (`begin/feed/end`). |
| Device entry point | `s2st/device.py` | Microphone (`S2ST_AUDIO_DEVICE`), browser speaker, WAV. |
| Broadcast server and web app | `server/` | Tested with a synthetic publisher. 50 listeners: 0 gaps, 0 errors. Headless Chromium: all checks pass. |
| Raspberry Pi deployment | `deploy/pi/` (install.sh, hotspot.sh, s2st.service, pi5_config.json) | Written; untested on hardware. |
| arm64 image and A76 functional check | `docker/Dockerfile.arm64`, `arm/` | Pass under QEMU with `QEMU_CPU=cortex-a76`:<br>• the shipped MT model (`nllb600m-v3k3x`, source-copy rows) and two earlier ones. For the shipped model, 13 of 30 outputs are token-identical to x86, the same as for the earlier v2 model, where an x86-only control (a different ORT fusion level) gave 10 of 30;<br>• 25 voices, 11 ASR models, server tests.<br>The end-to-end pipeline was only import-checked. |
| Evaluation | `eval/`, `bench/`, `analysis/` | Every table in this report. |

---

## 4. Measured on the x86 proxy

Conditions for every table in this section:
- 4 pinned physical cores (`--cpuset-cpus=0,2,4,6`), int8, with nothing else running.
- **[proxy]: boost on, not clock-matched: optimistic versus a Pi-class board.**
- STREAM on these 4 cores: Triad 17.2-20.9 GB/s, Copy 21.5-28.1 GB/s. The two runs differed by 18% (Triad) to 23% (Copy): laptop variance.

### 4.1 Translating one English segment into all 10 languages (`results/mt_speed/`)

FLORES *dev* segments: 20 sentences (mean 21.5 words, 48 decode steps) and 20 clauses (9 words, 23 steps).

| Engine | Threads | ms per step | Clause p50 / p90 (s) | Sentence p50 / p90 (s) | Cores used |
|---|---|---|---|---|---|
| CTranslate2 4.9.3 stock (source repeated 10x) | 4 | 100.4 | 2.25 / 3.03 | 4.67 / 6.16 | 2.2 |
| CTranslate2 4.9.3 stock | 2 | 88.4 | 1.99 / 2.61 | 4.11 / 5.66 | 1.6 |
| ORT v1: 4 graphs, encode once, batch 10 (spinning off; 90.9 ms/step with it on; earlier session) | 4 | 50.2 | 1.02 / 1.54 | 2.41 / 3.14 | 2.4 |
| ORT v2: KV per layer, head+argmax in graph | 4 | 39.1 | 0.88 / 1.22 | 1.85 / 2.31 | 4.0 |
| ORT v3: hand-built graph, fused MultiHeadAttention + QKV (int8 step graph after ORT optimization: 195 ops, against 494 for v2) | 4 | 40.6 | 0.87 / 1.19 | 1.88 / 2.46 | 4.0 |
| v3 + vocabulary trimmed to 39,075 (greedy outputs, dev reference tokens, single characters) | 4 | 25.2 | 0.58 / 0.75 | 1.12 / 1.52 | 4.0 |
| v3 + 39,075 + source-copy rows | 4 | 26.6 | 0.62 / 0.77 | 1.22 / 1.59 | 4.0 |
| **v3 + 67,796-token near-miss vocabulary + source rows (device default)** | **4** | **28.1** | **0.61 / 0.82** | **1.27 / 1.73** | 4.0 |
| same | 3 | 28.6 | 0.61 / 0.85 | 1.29 / 1.67 | 3.0 |
| same | 2 | 30.9 | 0.68 / 0.86 | 1.43 / 1.82 | 2.0 |
| same, thread spinning off | 4 | 31.5 | 0.64 / 0.93 | 1.47 / 1.99 | 2.3 |
| v3 + 83,890 near-miss + source rows | 4 | 29.1 | 0.65 / 0.89 | 1.33 / 1.74 | 4.0 |
| v3 trim 39k, **int4** (MatMulNBits, accuracy level 4) | 4 | 29.1 | 0.68 / 0.81 | 1.26 / 1.82 | 4.0 |
| v3 trim 39k, int4 | 2 | 38.9 | 0.88 / 1.07 | 1.66 / 2.39 | 2.0 |
| v3 trim 39k, int8 | 1 | 37.3 | 0.76 / 1.05 | 1.75 / 2.47 | 1.0 |

Vocabulary sizes and graph op counts are recorded in `results/mt_speed/graph_facts.json`.

- **Encoder plus cross-attention K/V** (run once per segment, shared by all 10 languages): 29.9 ms p50 with spinning off, the device setting. It is 65.5 ms in the spinning-on runs above, where it shares the cores with the decoder's spinning threads.
- **The device engine is 3.2-3.6x faster per segment than stock CTranslate2 on the same cores**: 3.6x against CTranslate2 at 4 threads, 3.2x against its faster 2-thread setting.
  - CTranslate2's MKL/OpenMP threading scaled poorly in this pinned container: at 4 threads it ran 100.4 ms/step on 2.2 cores, slower than 88.4 at 2 threads. It was not tested elsewhere.
  - On ARM it uses different backends (Ruy, libgomp), so this ratio does not transfer to a Pi.
- **Going from 2 threads to 4 gains only 9%.**
  - At 28 ms per step, the engine moves about 9.5 GB/s and 175 GOPS. That is well under this proxy's STREAM bandwidth and its int8 GEMM rate (419-570 GOPS at batch 10). Most of the step is per-op overhead and synchronization, which more threads do not shorten.
  - On a Pi 5, single-stream llama.cpp decode has about 19% lower throughput at 4 threads than at 2 [research]. Batch-10 int8 MT is expected to be compute-bound there [research], so the §6 projection keeps 4 threads faster.
- **int4 is slower than int8 here at batch 10.**
  - ORT's int4 MatMulNBits kernel reaches 219-245 GOPS at M = 10, against 419-570 for int8, although it is up to 2x faster at M = 1 (`results/proxy/gemm_t4.json`).
  - On the A76, int4 runs through KleidiAI dot-product kernels and is unmeasured. `BENCHMARK_ON_PI.md` §2 tests it.

### 4.2 Translation quality: FLORES-200 devtest, chrF++, 1,012 sentences × 10 languages (`results/quality/`)

Every row uses the device's batched decode: one call translates a sentence into all 10 languages, greedy, int8, with the repetition guard on. These runs predate the special-token filter, so 1.2% of their outputs still contain "⁇" (negligible effect on chrF++).

| Variant | npi | dzo | urd | afr | swh | fra | zsm | mya | sin | vie | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Meta published, NLLB-600M [research] | 49.0 | 30.1 | 46.6 | 62.4 | 58.0 | 67.0 | 63.5 | 29.3 | 42.4 | 56.4 | 50.47 |
| Full vocabulary, 256,206 tokens | 47.3 | 29.9 | 45.0 | 61.1 | 56.1 | 65.3 | 62.6 | 28.3 | 39.6 | 55.0 | 49.03 |
| Trimmed to 39,075 (greedy outputs + dev reference tokens + single characters) | 47.0 | 30.3 | 44.6 | 58.8 | 54.2 | 62.5 | 60.1 | 28.1 | 39.6 | 53.6 | 47.88 |
| 39,075 + source-copy rows | 47.0 | 30.0 | 44.7 | 60.2 | 55.5 | 64.2 | 61.7 | 28.3 | 39.7 | 54.7 | 48.61 |
| **67,796 near-miss + source rows (default)** | 47.2 | 29.9 | 45.0 | 61.0 | 56.0 | 65.2 | 62.4 | 28.4 | 39.6 | 55.0 | **48.96** |
| 83,890 near-miss + source rows | 47.3 | 29.9 | 45.0 | 61.0 | 56.0 | 65.3 | 62.5 | 28.4 | 39.7 | 55.0 | 49.00 |
| Default + Sinhala ZWJ post-processor | | | | | | | | | **41.8** | | |

Paired bootstrap against the full vocabulary (1000 resamples, seed 0):
- Default vocabulary: mean **−0.07**. Worst language Malay, −0.26 [−0.36, −0.15].
- 39k set: mean −1.15 (French −2.85).
- 39k with source rows: mean −0.42.

**Vocabulary.**
- Adding the full model's top-8 candidates at every step to the 39k set, not only the tokens it chose, recovered almost all of the loss.
- The output projection shrinks 3.8x, from 262 MB to 69 MB per step.
- No FLORES devtest or FLEURS test sentence was used to build any vocabulary or lexicon; FLORES dev was.

**Sinhala ZWJ post-processor.**
- **+2.18 chrF++ [+2.0, +2.4]**, and conjuncts such as ප්‍ර now render correctly on phones.
- The cause: NLLB's training normalization turned the zero-width joiner into a space, and 67% of Sinhala devtest references (66% of dev) need it [research].

**Gap to Meta's published file.** The gap of about 1.4 chrF++ is not explained here, because no fp32 or beam-search run was made. An independent re-evaluation of the same model (the Helsinki leaderboard) is also 1-3 chrF++ below Meta's file [research]. Our int8 greedy scores match it within 0.15 or exceed it in all 9 shared languages: mean 47.5 against 47.3, with Meta at 49.0. For Sinhala, ZWJ handling is a likely factor: with the post-processor it reaches 41.8, against Meta's 42.4.

**Fertility** sets the number of decode steps, and therefore latency. It is computed from the rows as target tokens ÷ (source tokens − 2), which excludes the 2 tags. The stored `tgt_per_src_token` field still includes the tags.

| Language | Fertility |
|---|---|
| Sinhala | 1.46 |
| Dzongkha | 1.41 |
| Burmese | 1.27 |
| French | 1.23 |
| Urdu | 1.22 |
| Afrikaans | 1.14 |
| Nepali | 1.09 |
| Vietnamese | 1.09 |
| Swahili | 1.05 |
| Malay | 0.90 |

**Repetition guard.**
- With the guard on, it stopped loops in 7.6% of Dzongkha and 4% of Burmese sentences. No run without the guard was made.
- It only catches a unit of at most 8 tokens repeated 3 times. So another 0.6-0.7% of Dzongkha sentences still ran to the length cap: 4 × source tokens + 8, at most 256 tokens.
- The longest seen, 196 tokens, costs about 4-5 s on the proxy: finished languages leave the batch, and a lone row costs 16-21 ms per step.

### 4.3 Speech recognition (`results/asr/`)

NVIDIA Nemotron Speech Streaming EN 0.6B (sherpa-onnx int8 export, 560 ms chunks), with causal AGC and 1 thread. `bench/asr_eval.py` streams each clip in 100 ms pieces.

| Test set | WER (95% CI) | CPU-s per audio-s | Last word ready after it ends (audio clock), p50 / p90 | Same, including compute, p50 / p90 | Peak RAM |
|---|---|---|---|---|---|
| Svarah, 300 Indian-English clips | **13.4%** (11.4-15.8) | 0.60 | 0.36 / 0.94 s | 0.68 / 1.27 s | 1.4 GB |
| FLEURS en_us test, 200 clips | **7.8%** (6.5-9.1) | 0.61 | 0.23 / 0.59 s | 0.56 / 0.91 s | 1.0 GB |

Notes:
- **Sentence-final punctuation.** On isolated clips, 0% of hypotheses end with a sentence period, although 30% of Svarah references and 100% of FLEURS references do. Streaming Nemotron usually emits the period late, often only once the next sentence starts. In the real-time stream the sentence rule triggered 23 of 145 commits; 115 came from the VAD release or the ASR endpoint (§4.5).
- **Pi 5 cost.**
  - Each 560 ms chunk costs about 325 ms of one proxy core. At the 2.36-3.88 CPU ratio, that is about 0.8-1.3 s per chunk on one Pi core, which cannot keep up [derived/projected]. The Pi needs ≥ 2 ASR threads.
  - The research's Pi 5 measurement is of the sibling Nemotron 3.5 ASR Streaming 0.6B (same architecture, sherpa-onnx int8): RTF 0.34-0.36 at 560 ms with 4 threads. No Pi data exists for the EN model [research].
- **160 ms chunks** (compute-free run on the same stream, `results/e2e/fast_asr160.score.json`):
  - The commit delay drops from 0.57 / 0.92 s to **0.34 / 0.53 s** (p50 / p90).
  - English WER rises from 11.7% to 13.8%, and end-to-end chrF++ falls by 0.63 (44.84 → 44.21).
- **Other models.** In the 20-clip functional check (asr/NOTES.md, not a benchmark), with AGC, WER was:
  - Nemotron INT4: 5.3%
  - Moonshine-small: 6.6%
  - FastConformer-114M: 12.4%, about 30% on Svarah, so unusable for Indian English
  - Zipformer-20M: 38%

  The project's earlier 1000-clip Svarah benchmark: Nemotron INT4 11.69%, Whisper small.en 9.41% [research]. Whisper cannot stream on a Pi. Full timed runs of the other ASR models were cut to save time for the end-to-end runs.

### 4.4 TTS speed (`results/tts/tts_speed.json`)

10 FLORES sentences per voice, the same texts for every voice. RTF is synthesis time ÷ audio time; cost is CPU-seconds per second of audio.

| Voice | Languages | RTF, 1 thread | Cost, 4 threads | First audio, streamed (1 thread) |
|---|---|---|---|---|
| Piper medium (22.05 kHz) | ne, ur, af, sw, fr, si, vi | 0.135-0.144 | 0.165-0.180 | 0.39-0.72 s |
| Piper low / x_low (16 kHz) | fr, ne, vi (lower quality: §8) | 0.078-0.101 | 0.096-0.124 | 0.16-0.42 s |
| MMS VITS fp32 (16 kHz) | dz, ms, my | 0.65-0.74 | 0.75-0.84 | — |
| MMS, int8 HiFi-GAN | dz, ms, my | 0.52-0.59 | 0.64-0.72 | — |
| eSpeak-NG | 9 (no Dzongkha) | 0.003-0.004 | — | 0.03-0.04 s |

All 10 voices speaking at once cost about **2.6 CPU-s per second of each voice's audio on the proxy** when MMS uses its int8 decoder (7 × ≈0.14 + 3 × ≈0.55), or 3.1 with fp32 MMS (the primary voices) [derived].

### 4.5 End to end, real time (`results/e2e/`)

**The test.** 80 FLEURS sentences joined into one stream (`eval/build_fleurs_stream.py`):
- 15.7 min long, with 691 s of speech and pauses of 2.2-4.0 s between sentences (p10-p90).
- Played in real time through the device code path (`s2st.device --input wav:`, web server off).
- ASR runs 1 thread on its own core, MT on 2-3 cores, TTS 1 thread on the fourth core.

**Metrics.**
- *Text latency*: from the moment the speaker stops (Silero VAD on the clean source) until the translation of the sentence's last segment is published. Measured per sentence and per language.
- *Quality*: chrF++ on the same 80 sentences, compared with text-only MT of the reference English (default engine; Sinhala post-processed on both sides).
- English WER on this stream: 11.7%. The stream splits into 145 segments (167 in clause mode).

| Run | MT | Segmentation | Voices | Commit p50 / p90 | **Text latency, 10 languages, p50 / p90** | Fastest / slowest language, p50 | Under 1 s | chrF++ (text-only: 48.73) |
|---|---|---|---|---|---|---|---|---|
| `proxy_text_mt3` | 3 threads, spin | sentence | none | 0.90 / 1.24 s | **1.60 / 2.18 s** | 1.49 (ms) / 1.71 (si) | 8% | 44.84 (−3.89) |
| `proxy_text_mt2` | 2 threads, spin | sentence | none | 0.89 / 1.27 s | 1.67 / 2.33 s | 1.48 (ms) / 1.75 (my) | 7% | 44.84 |
| `proxy_clause_mt3` | 3 threads, spin | clause (≥ 8 words) | none | 0.89 / 1.24 s | **1.48 / 1.91 s** | 1.38 (ms) / 1.54 (si) | 10% | 44.59 (−4.14) |
| `proxy_audio3` | 2 threads, no spin | sentence | fr, sw, vi | 0.90 / 1.24 s | 1.71 / 2.50 s | 1.49 (ms) / 1.82 (si) | 6% | 44.84 |
| `proxy_audio10` | 2 threads, no spin | sentence | all 10 | 0.91 / 1.27 s | 1.76 / 2.48 s | 1.52 (ms) / 1.89 (si) | 6% | 44.84 |

All 10 languages are out by 1.75 s (sentence mode, 3 threads) and 1.61 s (clause mode), p50 (from the event logs; `results/projection/e2e_*.json`, "replay").

**Even on 4 x86 cores, only 6-10% of sentence-language pairs arrive within 1 s.** Per language, in the default run (`proxy_text_mt3`):

| | npi | dzo | urd | afr | swh | fra | zsm | mya | sin | vie |
|---|---|---|---|---|---|---|---|---|---|---|
| Text latency p50 (s) | 1.57 | 1.66 | 1.61 | 1.62 | 1.54 | 1.62 | 1.49 | 1.64 | 1.71 | 1.60 |
| Text latency p90 (s) | 2.10 | 2.35 | 2.25 | 2.21 | 2.02 | 2.18 | 1.90 | 2.19 | 2.41 | 2.10 |
| Under 1 s | 8.8% | 3.8% | 7.5% | 11.3% | 11.3% | 10.0% | 13.8% | 5.0% | 3.8% | 8.8% |
| chrF++, end to end | 43.53 | 30.78 | 39.68 | 57.41 | 49.67 | 59.30 | 56.35 | 27.19 | 35.27 | 49.24 |
| chrF++, text-only | 47.59 | 30.73 | 43.53 | 61.27 | 53.52 | 62.51 | 64.34 | 28.93 | 42.38 | 52.47 |

Where the 1.6 s goes in the default run (p50; from the `commit` and `mt_done` events):

| Part | Time | Depends on the CPU? |
|---|---|---|
| Commit decision, on the audio clock: 0.3 s of VAD silence, plus waiting for the 560 ms ASR chunk that covers the end of speech | 0.57 s | No |
| Computing that last chunk (ASR at 0.61 core-s per audio-s, 1 thread) | 0.32 s | Yes |
| NLLB, all 10 languages: 26 decode steps (p50) at 27.6 ms per step, the same speed as the offline benchmark. The first language is published after 0.46 s (Malay in 71 of 145 segments). Sinhala or Dzongkha is last in 100 of 145 | 0.76 s | Yes |
| Waiting behind the previous segment | 0 s at p50. 5% of segments wait, up to 0.96 s. MT is busy 13% of the time | Yes |

**Speech output** (`proxy_audio3`, `proxy_audio10`; TTS 1 thread on one proxy core). The *ear-voice span* runs from the end of a sentence's last word to the start of its audio playback.

| Run | TTS core busy | Segments voiced / skipped, per language | Ear-voice span, p50 / p90 |
|---|---|---|---|
| 3 Piper voices (fr, sw, vi) | 35% | 120-126 voiced, 19-25 skipped (13-17%) | fr 4.42 / 5.68 s, sw 2.85 / 4.72 s, vi 3.30 / 4.57 s |
| All 10 voices (7 Piper medium; dz, ms, my on MMS with the int8 decoder) | 77% | 9 languages: 7-29 voiced, **80-95% skipped**. Malay: 95 voiced, 50 skipped | Malay 3.11 / 4.73 s; the others have too few samples to rank |

- **With 3 voices**, the ear-voice span is made up of three parts (p50 over all segments):
  - The translation is published about 2.1 s after the segment's last word.
  - Waiting for the single TTS thread and the first audio chunk takes 0.3-1.5 s more. French waits longest: its translation finishes last in the batch, so it queues behind Swahili and Vietnamese.
  - Waiting for the previous segment's audio to finish adds nothing at p50 and 1.1-2.1 s at p90.
  - The rate control spoke 58-89% of segments 1.25x faster.
  - Every skipped segment was predicted to start more than 6 s late.
  - fr, sw and vi produced 0.45-0.63 s of audio per second of stream.
- **With 10 voices** the TTS is compute-bound. Malay is voiced most often only because its translation usually finishes first (lowest fertility), so it usually reaches the first-come-first-served queue first. A fair scheduler would spread the skips evenly.
  - Voicing every segment, at the measured share of 1.25x speech, would take 0.47-0.83 s of audio per second of stream per voice (Malay highest, Sinhala lowest). This is estimated from each language's measured audio per English word [derived].
  - Synthesis in the pipeline costs 0.22 CPU-s per audio-s (Piper) or 0.88-1.04 (MMS int8 decoder), about 1.6x (1.5-1.8x) the offline RTF of §4.4. The likely cause is streaming: each 32-frame window is decoded with 16 frames of context on each side, up to 2x the decoder work (not measured separately). The 1.25x speed-up changes the cost per audio-second by at most 3%.
  - So all 10 voices need about **3.0-3.5 proxy cores**: 3.0 from each language's audio per word, 3.5 from the offline audio-length ratios. That is **7-14 Pi 5 cores** [derived/projected]. The Pi has 4.

Segmentation, from compute-free runs on the audio clock (`results/e2e/fast_*`, 80 FLEURS sentences, 39k model):

| ASR endpoint | VAD release | Segments per sentence | Commit after speech end, p50 / p90 | Mean chrF++ vs text-only |
|---|---|---|---|---|
| 0.6 s | off | 2.27 | 0.65 / 0.95 s | −4.22 |
| 0.6 s | 0.3 s | 2.44 | 0.57 / 0.84 s | −4.20 |
| 0.9 s | 0.3 s | 2.12 | 0.57 / 0.92 s | −3.58 |
| **1.2 s** | **0.3 s (default)** | 1.82 | **0.57 / 0.92 s** | **−3.33** |
| 1.2 s | 0.5 s | 1.59 | 0.65 / 0.96 s | −3.10 |
| 1.2 s, input levels normalized to −6 dBFS peak | 0.3 s | 1.89 | 0.53 / 0.84 s | −2.63 |

These chrF++ deltas are on the earlier 39k model, with Sinhala post-processed on both sides. With the default engine the same segmentation loses −3.89. The default's text-only score on these 80 sentences is 1.33 higher (48.73 vs 47.40), but its end-to-end score is only 0.77 higher (44.84 vs 44.07).

What causes the drop from text-only to end-to-end quality:
- **ASR errors**: FLEURS English WER is 11.7% on this stream. FLEURS is extremely quiet (median clip peak −41 dBFS). Normalizing levels takes WER to 10.3% and narrows the quality gap from −3.33 to −2.63.
- **Sentences split into segments** at the speaker's pauses.
- **Late sentence-final punctuation**: the period usually arrives too late to trigger the commit. It ended only 10 of the 80 sentences promptly (0.2-0.6 s after the last word). The other 13 period commits came inside multi-sentence items; 12 of them came only after the next word had started.
- Per language, with the default engine: Malay (−8.0) and Sinhala (−7.1) lose the most; Dzongkha the least (+0.05).

---

## 5. Physics: what bounds a Pi 5

Pi 5 ceilings [research]:

| Item | Value |
|---|---|
| CPU | 4x Cortex-A76 at 2.4 GHz. ARMv8.2: DotProd and FP16; no i8mm, SVE or BF16, so the newest int8 kernels do not apply. |
| DRAM | One 32-bit LPDDR4X-4267 channel: 17.07 GB/s datasheet. Measured: 13.78 GB/s (1 thread), 10.5 GB/s (4 threads), 11.82 GB/s effective in llama.cpp decode. |
| int8 compute | 614 GOPS theoretical (4 cores × 2.4 GHz × 64 ops); about 180-235 GOPS effective (llama.cpp prefill, 29-38% of peak). |
| FP32 compute | 76.8 GMAC/s peak (4 cores × 19.2) [derived]. |
| GPU | 2.75-3.71x slower than the CPU for ML. Useless here. |
| Overclock to 3.0 GHz | About 0% for bandwidth-bound LLM decode, because the DRAM clock is fixed; +8-17% for compute-bound stages (ASR encoder, TTS) [research]. Untested for batch-10 NLLB, which is partly compute-bound. |

**The floor for a perfect engine** (no software overhead at all), for one clause translated into all 10 languages [derived]. Each stage is costed as follows:
- **ASR**: streams its 623 MB of int8 encoder weights [research] once per chunk, and takes that share of the shared memory bus.
- **MT**: reads 266 MB per decode step and does 4.91 GOP. The 266 MB is 245.6 MB of int8 weights plus about 20 MB of KV cache, an assumed clause-level value.
- **Segments**: a clause is 23 steps; the p90 segment of the clause-mode run is 43 steps.

| Part | Datasheet bandwidth (17.07 GB/s, 614 GOPS) | Measured read bandwidth (13.78 GB/s, llama roofline) | Rates real kernels reach (11.8 GB/s, 180-235 GOPS) |
|---|---|---|---|
| Commit decision, 560 ms chunks (audio clock, measured) | 0.57 s p50 / 0.92 s p90 | same | same |
| Last ASR chunk | 0.04 s | 0.05 s | 0.19-0.20 s measured at 4 threads on the sibling model [research], up to 0.40 s at 2 threads [derived] |
| ASR share of the memory bus | 6.5% | 8.1% | 9.4% |
| MT per step | 16.6 ms | 21.0 ms | 24.8-27.3 ms |
| MT, clause / p90 segment | 0.38 / 0.72 s | 0.48 / 0.90 s | 0.57-0.63 / 1.07-1.17 s |
| **Sum, p50 / p90** | **0.99 / 1.67 s** | **1.10 / 1.87 s** | **1.33-1.60 / 2.18-2.49 s** |
| Sum with 160 ms chunks (commit 0.34 / 0.53 s; ASR takes 23-28% of the bus) | 0.84 / 1.43 s | 1.01 / 1.73 s | not runnable: RTF ≈ 1.0 [research] |

The p90 sums add the p90 of each part, so they are approximate. A single-thread sbc-bench read scan on a Pi 5 reached 14.9 GB/s [research]: at that bandwidth the sums are 1.06 / 1.79 s with 560 ms chunks and 0.94 / 1.61 s with 160 ms chunks. None of this includes Wi-Fi delivery (about 0.05-0.15 s [research]) or audio.

**What this proves.**
- **At p90 no Pi 5 engine can reach 1 s** for all 10 languages: even with zero overhead it needs 1.4-1.9 s.
- **At p50 only a perfect engine gets near 1 s.**
  - The lowest figure, 0.84 s, needs the datasheet bandwidth, which no measurement on a Pi 5 has reached, plus 160 ms chunks.
  - At the read bandwidths measured on a Pi 5 (13.8-14.9 GB/s) it is 0.94-1.1 s.
- Kernels that exist today reach 29-38% of the int8 peak and about 70% of the datasheet bandwidth, which puts the floor at 1.3-1.6 s at p50. The MT engine built here is projected at 2.4-4.8x the per-step floor on a Pi (§6).
- **Recognition**: the 0.57 s is set by the model and the segmentation rules, not by the CPU. The commit needs 0.3 s of VAD silence to tell a phrase end from a breath, and the ASR has to decode past the end of speech, which can take up to one 560 ms chunk. A faster CPU helps only by allowing smaller chunks.
- **Translation**: the MT floor needs fewer bytes and fewer operations together. Fewer bytes alone (int4) or faster arithmetic alone cannot move it much. Only touching fewer parameters per token cuts both together: a smaller decoder, or a distilled student.
  - Example: a 12-1 deep-encoder, shallow-decoder student distilled from NLLB [research: 4.6x fewer decoder MACs].
  - Or one Bergamot-style student per language. These exist today for af, fr, ms, ur and vi, and score +3.6-6.0 chrF++ above NLLB-600M [research].
  - Training such a student for dz, my, si, ne and sw was not possible here: there was no training budget. Distilling from NLLB is a non-commercial licensing grey zone; a MADLAD-3B teacher (Apache-2.0) avoids it [research].

| Other limits | Value | Notes |
|---|---|---|
| TTS, 10 continuous voices | 77.8 GMAC/s for the primary voices: **> 100% of the whole CPU at FP32 peak** | MMS needs 19.3 GMAC/s per voice, Piper medium 2.7-3.0 [proxy-counted MACs, research peaks]. With int8 MMS decoders, a perfect engine would need about 1.9-2.6 cores at peak rates. Measured efficiency puts it at 7-14 Pi cores (§4.5). With eSpeak for Burmese and Malay, 7 Piper voices plus MMS Dzongkha still need about 1.5-1.7 proxy cores, which is 3.5-6.8 Pi cores, on top of ASR and MT [derived/projected]. |
| Wi-Fi, onboard CYW43455 | **8 phones** [research] | An AP-class USB radio (MT7612U) has 128 station slots, but 50 phones are untested [research]. The airtime model fits about 57 Opus listeners at MCS0 and 117-143 at MCS4-9. Raw PCM needs 25-59% airtime for 50 phones at MCS4-9 and 246% at MCS0, so always compress. Opus at 24 kbps in ≥ 100 ms messages needs 21-26% at MCS4-9 (52% at MCS0) [research]. |

---

## 6. Projections: Raspberry Pi 5, RK3588, Jetson [projected]

**MT per step**, two methods, both in `analysis/project.py` (`results/proxy/projection_*.json`):
- (A) The roofline floor, plus the proxy's measured overhead scaled by the CPU ratio.
- (B) The proxy time × the CPU ratio.

The per-step column gives the envelope of both methods. The clause and sentence columns multiply it by 23.1 and 47.95 steps.

| Board | MT per step | Clause, 10 languages | Sentence, 10 languages |
|---|---|---|---|
| Pi 5, 4 threads, default engine | 66-109 ms (floor 22.5-27.3) | **1.5-2.5 s** (floor 0.52-0.63) | **3.2-5.2 s** |
| Pi 5, 2 threads | 73-120 ms | 1.7-2.8 s | 3.5-5.7 s |
| Pi 5, perfect engine at the hardware ceilings (no bus sharing) | 15.6-19.3 ms | 0.36-0.45 s | 0.75-0.93 s |
| RK3588 (A76 cores, up to 2x bandwidth; ratio 1.45-3.15) | 41-88 ms | 0.9-2.0 s | 2.0-4.2 s |
| Jetson Orin Nano Super (GPU, 72-78 GB/s attained) | floor 3.4-3.7 ms | floor 0.08-0.09 s | floor 0.16-0.18 s |

**End-to-end text latency on a Pi 5, trace-driven** (`analysis/project_e2e.py`, `results/projection/`). Each real-time proxy run from §4.5 is replayed with Pi costs:
- Commit times on the audio clock are kept: they are compute-free.
- The last ASR chunk costs 0.20 s (RTF 0.35, 4 threads, sibling model [research]) to 0.40 s (RTF ≤ 0.72 at 2 threads, because halving the threads at most doubles the time [derived]).
- Every MT service time, and each language's publish time inside the batch, is multiplied by the CPU ratio, 2.36-3.88.
- Queueing behind the previous segment is simulated again with the slower times.
- Self-check: replaying with the proxy's own costs reproduces every measured p50 and p90 to within 0.01 s.

The Pi configuration (`deploy/pi/pi5_config.json`) is clause mode with 2 MT threads and spinning off. No proxy run used exactly that. Its row scales the clause-mode trace by the in-pipeline cost of each setting:
- 2 threads instead of 3: ×1.086 (total MT time, `proxy_text_mt2` vs `proxy_text_mt3`);
- spinning off: ×1.079 (`proxy_audio3` vs `proxy_text_mt2`).

| Replayed proxy run | Translation latency, p50 / p90 (all sentence-language pairs) | All 10 published, p50 / p90 (per sentence) | Under 1 s | Under 2 s | MT busy |
|---|---|---|---|---|---|
| **Pi configuration**: clause mode, 2 MT threads, spinning off (`proxy_clause_mt3` × 1.171) | **2.49-4.12 / 3.70-6.57 s** | **2.75-4.60 / 4.14-7.22 s** | 0-0.1% | 1-20% | 34-56% |
| Sentence mode, 2 MT threads, spinning on (`proxy_text_mt2`) | 2.66-4.35 / 4.37-7.49 s | 3.08-4.98 / 4.73-8.30 s | 0-0.3% | 1-18% | 33-54% |
| Clause mode, 3 MT threads, spinning on (`proxy_clause_mt3`) | 2.15-3.53 / 3.25-5.55 s | 2.43-3.98 / 3.64-6.28 s | 0-0.9% | 2-37% | 29-48% |
| Sentence mode, 2 MT threads, spinning off, 3 voices on another core (`proxy_audio3`) | 2.78-4.70 / 4.68-8.04 s | 3.32-5.44 / 5.52-9.06 s | 0-0.7% | 2-17% | 35-58% |

**On a Pi 5, the median translation appears about 2.5-4.1 s after the speaker stops (p90 3.7-6.6 s), and all 10 languages are out by 2.7-4.6 s (p50; 4.1-7.2 s at p90).** Essentially nothing arrives within 1 s.

- **Queueing** stretches the p90. On the Pi the MT is busy 34-56% of the time, so a segment that ends while the previous one is still translating has to wait: 0.6-2.4 s at p90, up to 4.2-7.2 s at worst.
- **Not modeled**, all of which add to these numbers:
  - Wi-Fi delivery (about 0.05-0.15 s [research]);
  - memory-bus contention between the stages;
  - the Pi configuration's TTS thread, which shares the two MT cores at nice 5. With voices running, text latency will be higher by an unmeasured amount.
- **Context.** The best published Pi 5 cascade reaches 3.53-7.12 s computation-aware LongYAAL, for **one** text-only target [research]. LongYAAL is a per-word lag measured from the source timeline, so it is not directly comparable with this commit latency. This pipeline's per-word lag would be larger.
- **Speech** on a Pi starts no earlier than this text latency plus the first streamed audio chunk. That chunk is 0.39-0.72 s on the proxy × 2.36-3.88 = 0.9-2.8 s, so the ear-voice span is **≥ 3.4-6.9 s** [derived/projected].

Per-stage CPU on a Pi 5 [projected; 4.0 core-s/s available]:

| Stage | Pi 5 cost |
|---|---|
| ASR (Nemotron 560 ms) | ≤ 1.4 core-s/s: the sibling model's Pi RTF of 0.34-0.36 at 4 threads bounds it; the research estimates 1.1-1.5 [research]. Scaling this proxy's 0.61 core-s/s by 3.88 would give 2.4, which exceeds that bound; the 2.36 low end of the ratio comes from exactly this comparison. Measure it. |
| MT (default engine, 2 threads) | 0.7-1.1 core-s/s: busy 34-56% of the time in the trace-driven projection. The roofline alone would be 0.43-0.57 [research]. |
| One Piper voice | 0.24-0.65 core-s/s: per-language demand × 0.22 CPU-s per audio-s × 2.36-3.88 |
| One MMS voice | 1.4-3.8 core-s/s; Dzongkha 1.4-3.0 |
| Reserve: OS, audio I/O, Opus, WebSocket fan-out | 0.3 core-s/s, unmeasured [research] |

How many Piper voices fit after text for all 10 languages and the reserve:
- With the research ASR figure (1.1-1.4), 1.2-1.9 cores remain: about 2-8 Piper voices.
- If ASR costs more than the sibling measurement suggests (for example 1.8 core-s/s), 0.8-1.2 cores remain: about 1-5 voices.

Plan for 2-3 voices and measure (`BENCHMARK_ON_PI.md`), including the server's CPU.

---

## 7. Every trick tried, and what it did

| Trick | Measured effect | Kept? |
|---|---|---|
| Encode once and share cross-attention K/V across the 10-row batch (custom ORT engine). Stock CTranslate2 also decodes the 10 languages as one batch, but re-encodes the source 10 times | 2.25 → 1.02 s per clause at 4 threads (CTranslate2 at its better 2-thread setting: 1.99 s; part of the gap is CTranslate2's threading in this container, §8; v1 measured in an earlier session) | yes |
| Fewer graph ops (KV per layer, head and argmax inside the graph) and one thread pool | 50.2 → 47.0 ms/step with spinning off on both (2.4-2.5 cores). The single pool also makes spinning usable: 39.1 ms/step at 4.0 cores (v1 with spinning: 90.9) | yes |
| Hand-built graph with fused MultiHeadAttention and QKV (int8 step graph after ORT optimization: 494 → 195 ops) | 39.1 → 40.6 ms/step: no gain at full vocabulary | yes (needed for source rows) |
| Vocabulary trim to 39k | −38% ms/step, but −1.15 chrF++ | no |
| + per-segment source-copy rows | Recovers 0.73 of that 1.15 chrF++ loss. Any source name or number can now be emitted. Not tested directly: compared with the full-vocabulary output, 0.9% of digit strings and 4.6% of capitalized words differ, against 4.8% and 17.9% without the rows | yes |
| + near-miss vocabulary from the full model's top-8 (67.8k) | −31% ms/step against the full vocabulary at −0.07 chrF++ | **yes (default)** |
| int4 weights (MatMulNBits, accuracy level 4) | slower than int8 on x86 at batch 10. A76 untested | no (test on a Pi) |
| Thread spinning | 31.5 → 28.1 ms/step at 4 threads, but burns about 1.7 more cores | off on the Pi (`pi5_config.json`) and in the TTS runs; on only in the text-only proxy runs |
| 2 vs 4 MT threads | only 9% slower with 2. Frees 2 cores for ASR and TTS | 2 on the Pi |
| 3 MT threads instead of 2, inside the live pipeline | 29.6 → 27.6 ms/step; text latency 1.67 → 1.60 s p50 | 2 on the Pi (cores are needed for ASR) |
| Clause mode (commit at a comma, semicolon or colon once ≥ 8 words are open; cut at 24) | real-time text latency 1.60 → 1.48 s p50 (p90 2.18 → 1.91 s), −0.25 chrF++ (§4.5) | yes on the Pi |
| 160 ms ASR chunks | commit 0.57 / 0.92 → 0.34 / 0.53 s; WER 11.7 → 13.8%; −0.63 chrF++. Too slow for a Pi CPU [research] | no on the Pi; yes on a GPU board |
| Repetition guard | stops loops in 7.6% of Dzongkha and 4% of Burmese sentences. 0.6-0.7% of Dzongkha sentences loop past it to the length cap (up to 196 tokens in devtest) | yes |
| Sinhala ZWJ restoration | +2.18 chrF++ and correct rendering | yes |
| Special-token filter | removes "⁇" from 1-2% of outputs | yes |
| AGC before ASR and VAD | Mitigates quiet input (FLEURS median clip peak −41 dBFS). With AGC, the quiet stream still gives 11.7% WER, against 10.3% for level-normalized input | yes |
| VAD release (commit once speech has ended *and* the ASR has decoded past it) | utterance-end commit 0.65 → 0.57 s p50 (p90 0.95 → 0.84 s) | yes |
| ASR endpoint 0.6 → 1.2 s | segments per sentence 2.44 → 1.82, quality +0.87 chrF++, same p50 (0.57 s), p90 0.84 → 0.92 s | yes |
| Streaming TTS (32-frame windows) | first audio 1.1-2.2 s → 0.4-0.7 s (Piper, 1 thread) | yes |
| Demand-driven TTS | synthesizes only languages with listeners | yes |
| Lateness-based TTS rate control (1.25x) and skip | keeps audio lag bounded when TTS is overloaded | yes |
| Opus encoded once per language, ≥ 100 ms messages, WASM decoder | 21-26% airtime for 50 phones at MCS4-9 [research]; the server test lost nothing | yes |
| Phone-side voices (Web Speech API) | costs the Pi nothing; available on iOS for fr, ms, ne, vi [research] | optional toggle |
| Pi 5 overclock | about 0% for LLM decode, +8-17% for ASR/TTS [research]; untested for NLLB | documented only |
| VideoCore GPU | 2.75-3.71x slower than the CPU [research] | no |
| Hailo-10H AI HAT+ 2 | cannot compile NLLB; decodes slower than the Pi CPU [research] | no |

---

## 8. Caveats

- **No Raspberry Pi was used.** Every Pi number is projected. The arm64 checks show functional correctness only, and for components only.
- **The Pi/proxy CPU ratio is uncertain.** It is 2.36-3.88, and which end applies to this ONNX Runtime pipeline is unknown until a Pi is measured.
- **The Pi recognition figures come from a sibling model.** The research's Pi 5 measurements are of Nemotron 3.5 ASR Streaming 0.6B, not the EN model shipped here (same architecture and export) [research].
- **int8 is not bit-identical across machines.** Only 13 of 30 NLLB outputs matched between x86 and arm64, for both the earlier v2 model and the shipped model. On x86 alone, a different fusion level gives 10 of 30 (v2). Pi quality must be measured, not assumed (`BENCHMARK_ON_PI.md` §2).
- **The proxy is noisy.** STREAM varied by 18% (Triad) to 23% (Copy) between two runs.
- **CTranslate2 is disadvantaged here.** Its MKL/OpenMP threading scaled poorly in this pinned container, and it was not tested elsewhere. On ARM it uses Ruy and libgomp, and a published Pi 5 anchor gives about 1.1 s per single-language translation with 2 threads [research].
- **Some "fast" voices are unusable.** vi 25hours-low has no tones, fr siwis-low no nasal vowels, ne x_low no aspiration. The defaults use the medium voices.
- **Dzongkha speech** has exactly one voice, MMS, which is non-commercial and trained on Bible-domain recordings. Latin-script names in dz and my are read by an English eSpeak voice.
- **Licences.** NLLB-200 and MMS-TTS are **CC-BY-NC-4.0**: non-commercial only. Nemotron uses the NVIDIA Open Model License. Piper voices have per-voice licences (`tts/MANIFEST.json`).
- **Wi-Fi.** The onboard radio serves 8 phones. Android may keep using mobile data on a network without internet, and iOS background audio is unreliable. Test with real phones.
- **This test stream is harder than a correctly gained microphone.** FLEURS audio is very quiet. The level-normalized stream gives 10.3% WER and better segmentation.

---

## 9. Reproduce

- **Build images**: `docker build -f docker/Dockerfile.dev -t edge-s2st:dev docker` and `docker build -f docker/Dockerfile.tools -t edge-s2st:tools docker`. `docker/Dockerfile.arm64` is for the device.
- **Fetch data and models**:
  - `tools/fetch_eval_data.py`, `tools/fetch_nllb.py`, `tools/fetch_asr.py`, `tools/fetch_tts.py`;
  - `tools/export_mms_onnx.py`, then `tts/prepare_piper.py`.
- **Build the MT engine.** HF_DIR is the NLLB-200-distilled-600M snapshot. Steps 1-3 were run by hand; `eval/run_topk_quality.sh` runs step 4 (for the min3 and min1 sets) and the quality comparison.
  1. `tools/export_nllb_onnx_v2.py HF_DIR V2_DIR`, then `tools/quantize_nllb_onnx.py V2_DIR int8 --graphs encode,step`.
  2. `tools/build_keep_ids.py HF_DIR V2_DIR keep_ids.json`.
  3. `tools/build_nllb_step_v3.py HF_DIR V2_DIR TOPK_DIR --topk 8` (full vocabulary), then `tools/quantize_nllb_onnx.py TOPK_DIR int8 --graphs step`, then `tools/collect_topk_vocab.py TOPK_DIR keep_ids.json keep_topk8`.
  4. `tools/build_nllb_step_v3.py HF_DIR V2_DIR nllb600m-v3k3x --keep keep_topk8_min3.json --extra_rows`, then `tools/quantize_nllb_onnx.py nllb600m-v3k3x int8 --graphs step`.
- **Measure**:
  - `bench/run_all_timing.sh` (serialized, pinned). It does not re-measure the ORT v1 rows, which come from an earlier session.
  - Quality: `eval/flores_multi.py` and `eval/compare_quality.py`.
  - The test stream: `eval/build_fleurs_stream.py`. It needs the gemma-data volume for Silero VAD.
  - End to end: `eval/e2e_score.py`.
  - The segmentation table: `eval/run_endpoint_sweep.sh` (endpoint 0.6 / 0.9 / 1.2 s) and `eval/run_seg_variants.sh` (VAD 0.5 s; level-normalized stream). Those runs used the 39k model. The no-VAD row has no script: it is `python -m s2st.device --input wav:… --fast --config eval/configs/proxy_text_mt3_novad.json` (0.6 s endpoint, no VAD release). The files in `eval/configs/` now point at the default model; each run's actual configuration is in the `start` event of its events file.
  - Correctness: `tools/validate_ort_vs_hf.py` (saved in `results/quality/validate_ort_vs_hf.txt`), `tools/graph_facts.py`, `arm/run_checks.sh`.
- **Project**:
  - `analysis/project.py results/mt_speed/ort3_k3x_int8_t4.json --kept 67796 --out …` (per-step roofline and ratio). `--kept` is required for near-miss vocabularies.
  - `analysis/project_e2e.py EVENTS STREAM_JSON [--mt_scale F]` (trace-driven replay of a real-time run with Pi costs).
- **Deploy**: `tools/package_models.py` → `deploy/pi/install.sh`, `hotspot.sh`, `s2st.service`, then `BENCHMARK_ON_PI.md`.
