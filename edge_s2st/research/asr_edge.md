# English ASR for a Raspberry Pi 5-class device (4x Cortex-A76) — research notes

Date of research: 2026-12-16. Scope: English ASR that must share a 4-core Cortex-A76 (Raspberry Pi 5, BCM2712 @ 2.4 GHz) with MT for 10 languages and TTS, for a speech-to-speech target of under 1 s.

## 0. Method, conventions, caveats

- **Sources.** Primary sources: model cards, papers, official docs, GitHub issue data and release assets. Every source is listed in section 10. The WebSearch budget ran out partway through. After that, research used only direct fetches of known URLs and the GitHub API. Some long-tail items may therefore be missing, and they are flagged "not found".
- **Units.** RTF = processing time / audio duration, so lower is faster. RTFx = 1/RTF. "core-s per audio-s" is CPU-seconds per second of audio, a thread-count-independent cost. Our local proxy figure "22.5 CPU-s/min" equals 0.375 core-s per audio-s.
- **Boards are not interchangeable:**
  - **Pi 5 and CM5:** BCM2712, 4x A76 @ 2.4 GHz, LPDDR4X.
  - **RK3588/RK3588S (Orange Pi 5, Rock 5B):** 4x A76 plus 4x A55, a different memory system. In the whisper.cpp memcpy bench, 1-thread memcpy is ~10.5–11.2 GB/s on RK3588S vs ~4.6–6.0 GB/s on Pi 5.
  - **Pi 4:** 4x A72 @ 1.5–1.8 GHz, which is much slower.
- **Derived numbers.** Anything marked **[DERIVED]** is my own arithmetic, and the formula is shown. Everything else is quoted from a source.
- **"Open ASR avg".** This is the HF Open ASR Leaderboard 8-set English average (AMI, Earnings22, GigaSpeech, LS-clean, LS-other, SPGI, TED-LIUM, VoxPopuli), as printed on each model card. Harness versions differ slightly between cards and papers.

---

## 1. Executive summary (design-relevant)

1. **No published Raspberry Pi or Cortex-A76 speed number exists for any cache-aware streaming 0.6B model** (Nemotron Speech Streaming EN 0.6B, Nemotron 3.5, parakeet-unified streaming). The closest proxies:
   - **Parakeet TDT 0.6B v2 int8, sherpa-onnx, RK3588 A76 cores:** RTF 0.220 on 1 thread, 0.088 on 4 threads (offline mode).
   - **Raspberry Pi 5, 4 threads (Open Home Foundation):** Parakeet TDT v2/v3 int8 transcribes a 2.6 s command in 0.30 s, so RTF ≈ 0.115 [DERIVED].
   - **Pi 5 vs RK3588S:** the Pi 5 is 1.23–1.63x slower on whisper.cpp encode at the same commit [DERIVED]. Applied to the RK3588 number, that gives Pi 5 RTF ≈ 0.11–0.14 for Parakeet 0.6B int8 [DERIVED], which matches the OHF measurement.
2. **Nemotron Speech Streaming EN 0.6B** is the best published accuracy-vs-latency trade-off with punctuation and casing built in.
   - **WER by chunk:** Open ASR avg 8.43 / 7.67 / 7.07 / 6.93 at 80 / 160 / 560 / 1120 ms chunks.
   - **Exports:** sherpa-onnx int8 streaming exports exist for every chunk size (2026-04-25; encoder.int8.onnx is 623 MB).
   - **int4:** k-quant ONNX is 0.67 GB at 8.20 WER vs 8.03 for FP32 ONNX (Microsoft paper, 0.56 s config).
3. **parakeet-unified-en-0.6b (NVIDIA, 2026-04-07)** beats Nemotron at mid latency: Open ASR avg 6.52 at 0.56 s and 7.35 at 0.24 s, but 8.44 at 0.16 s and 15.63 at 0.08 s. sherpa-onnx int8 streaming exports exist at 240, 560 and 1120 ms. Its "latency" is chunk + right context; for example 0.56 s = 0.16 s chunk + 0.40 s right context. Unless the right-context frames are cached, they are probably recomputed every chunk, which would cost ~3.5x more encoder compute than the 0.16 s chunk alone [DERIVED; unverified].
4. **Offline Parakeet/Whisper models collapse when chunked for low latency.**
   - **Parakeet TDT 0.6B v2:** 69.55% WER at 0.56 s chunked latency, and 22.83% at 1.12 s (parakeet-unified card).
   - **Parakeet v3:** 12.83% at a 2.4 s chunk delay (Microsoft paper).
   - **Use:** keep offline models only for VAD-segmented finalization or a second pass.
5. **Moonshine v2 streaming (MIT; Tiny/Small/Medium = 34M/123M/245M; Open ASR avg 12.00/7.84/6.65) is the only family with official Pi 5 latency.**
   - **Pi 5 latency, end-of-speech to final transcript:** Tiny 237 ms, Small 527 ms, Medium 802 ms. These were measured before an August 2026 build-optimization fix, so they are pessimistic.
   - **Weaknesses:** poor punctuation (PER 42–45% in Picovoice's harness), a high CPU cost in the only independent compute measurement (an old library version, single thread), and weak accented-speech results (Common Voice WER 18.7–42.4%).
6. **Whisper cannot meet sub-1 s updates on a Pi 5 CPU.**
   - **whisper.cpp, Pi 5, 4 threads:** each call encodes a 30 s window. Encode takes 1.11 s (tiny.en), 2.47 s (base.en) or 8.34 s (small.en), plus decode time.
   - **faster-whisper, Pi 5 phrase latency:** 5.9 s (Tiny) and 10.4 s (Small).
   - **Whisper small.en** has the best Svarah WER we measured locally (9.41%), so it is a quality reference only.
7. **Accent robustness matters more than leaderboard WER.**
   - A LibriSpeech-only streaming Zipformer (66M) scores **41.03% WER on Svarah**.
   - On Svarah (2023 paper), Whisper base scores 13.6% and NVIDIA Conformer-large 14.6%.
   - Locally (1000-clip sample), Nemotron scored 11.69% and Whisper small.en 9.41%.
   - No Svarah number was found for parakeet-unified, FastConformer hybrid streaming or Moonshine.
8. **Kernel trick with large measured impact on a Pi 5.** Setting ONNX Runtime `MatMulNBits` to `accuracy_level=4` (int8 compute) on a 0.6B FastConformer-TDT int8 model:
   - **Pi 5 latency:** a 3 s command went from 1.65 s to 0.38 s (4.3x faster [DERIVED]), and a 9 s sentence from 3.3 s to 1.09 s.
   - **Accuracy:** same weights, same WER.
   - **Action:** our INT4 Nemotron ONNX must be checked for this setting.
9. **The physics floor is DRAM weight streaming at batch 1 [DERIVED].** Every streaming chunk must read the whole encoder from DRAM; 623 MB of int8 does not fit in the 2 MB L3.
   - **Bandwidth needed for 623 MB per chunk:** 7.8 GB/s at 80 ms, 3.9 GB/s at 160 ms, 1.1 GB/s at 560 ms.
   - **Measured Pi 5 memcpy (tinymembench, 1 thread):** 4.8–6.1 GB/s.
   - **Consequence:** a 0.6B model at 80–160 ms chunks will be bandwidth-bound and will starve MT and TTS. A ~100M cache-aware model (FastConformer hybrid 114M) at 80 ms needs only ~1.3 GB/s.
   - **Kyutai STT:** the 1B model needs ~12.5 GB/s at int8 and 6.25 GB/s at int4 [DERIVED], so it is not viable on a Pi 5 CPU. The 2.6B model also has a 2.5 s delay by design.

---

## 2. Master comparison table

| Model | Params | Arch | Streaming / algorithmic latency | PnC | License | Edge exports | Open ASR avg WER | LS clean / other | Published ARM speed |
|---|---|---|---|---|---|---|---|---|---|
| Moonshine Tiny (v1) | 27.1M | Enc-dec transformer, raw-audio conv front-end, RoPE | Non-streaming, variable-length input | Yes (sherpa tokens include ".") | MIT | sherpa-onnx int8 (v1 and 2026-02-27 re-quant), moonshine-voice .ort | 12.66 | 4.52 / 11.71 | None found for Pi. sherpa-onnx RTF 0.032 on 1 thread, unnamed macOS host |
| Moonshine Base (v1) | 61.5M | same | Non-streaming | Yes | MIT | sherpa-onnx int8 | 10.07 | 3.23 / 8.18 | None found |
| Moonshine Tiny Streaming (v2) | 33.6M (card) | Sliding-window "ergodic" encoder, 50 Hz; autoregressive decoder | 80 ms lookahead (right window 4 frames); finalized states ≤320 ms; partials re-decoded every 0.5 s by default | Yes, but PER 42.2% (Picovoice) | MIT | moonshine-voice .ort int8 (ORT CPU), HF safetensors (transformers ≥5.13), transcribe.cpp GGUF | 12.01 (shipped int8 LS-clean 4.83) | 4.49 / 12.09 | **Pi 5: 237 ms** after end of speech (pre-fix build, threads unstated) |
| Moonshine Small Streaming (v2) | 123.4M | same | same | Yes, PER 45.1% | MIT | same | 7.84 (int8 LS-clean 2.61) | 2.49 / 6.78 | **Pi 5: 527 ms** after end of speech |
| Moonshine Medium Streaming (v2) | 244.9M | same | same | Yes, PER 44.6% | MIT | same | 6.65 (int8 LS-clean 2.17) | 2.08 / 5.00 | **Pi 5: 802 ms** after end of speech |
| Nemotron Speech Streaming EN 0.6B | 600M | Cache-aware FastConformer (24 layers) + RNNT | att_context [70,R], R = 0/1/6/13 → chunk 80/160/560/1120 ms (lookahead inside the chunk; each frame processed once) | Yes, built in | NVIDIA Open Model License | sherpa-onnx int8 per chunk (2026-04-25), NeMo-Speech.cpp GGUF q8_0, Microsoft int4 k-quant ONNX (0.67 GB) | 8.43 / 7.67 / 7.07 / 6.93 (80/160/560/1120 ms) | 2.32 / 4.84 at 1.12 s; 2.80 / 6.01 at 0.08 s | **None on ARM.** sherpa-onnx RTF 0.16 on 1 thread, unnamed host. x86 proxy: 0.375 core-s per audio-s (local) |
| Nemotron 3.5 ASR Streaming 0.6B | 600M | same + language-ID prompt (40 locales) | 80/160/320/560/1120 ms, left context 56 | Yes, PER 24.9% (Picovoice) | OpenMDW-1.1 | sherpa-onnx int8 per chunk (2026-06-11), NeMo-Speech.cpp GGUF | English FLEURS 9.43 → 7.91 (80 ms → 1.12 s) | Picovoice harness: 3.4 / 7.8 | None on ARM |
| parakeet-unified-en-0.6b | ~600M | Unified FastConformer (24 layers) + RNNT, offline and streaming | latency = chunk + right context, 0.16–2.08 s in 80 ms steps, left context 5.6 s | Yes | NVIDIA Open Model License | sherpa-onnx int8 non-streaming plus streaming 240/560/1120 ms (2026-05-12) | offline 5.91; 2.08 s 6.14; 1.12 s 6.29; 0.56 s 6.52; 0.40 s 6.70; 0.32 s 6.92; 0.24 s 7.35; 0.16 s 8.44; 0.08 s 15.63 | not given per set | None on ARM. sherpa-onnx offline RTF 0.032 on 2 threads, unnamed host |
| Parakeet TDT 0.6B v2 | 600M | FastConformer + TDT, full attention | Offline (≤24 min); chunked use degrades badly | Yes | CC-BY-4.0 | sherpa-onnx int8 (encoder 622 MB), fp16; parakeet.cpp GGUF; onnx-asr | 6.05 | 1.69 / 3.19 | **RK3588 A76: RTF 0.220 / 0.142 / 0.118 / 0.088 on 1/2/3/4 threads.** Pi 5: 0.30 s for a 2.6 s command (4 threads). CM5: RTF 0.21 |
| Parakeet TDT 0.6B v3 | 600M | same, 25 European languages | Offline | Yes | CC-BY-4.0 | sherpa-onnx int8, NeMo-Speech.cpp | 6.34 (card) / 6.32 (metadata) | 1.93 / 3.59 | Pi 5: 3–5 s command in 0.4–0.6 s (OHF) |
| parakeet-tdt_ctc-110m | ~114M | Hybrid FastConformer TDT + CTC | Offline (≤20 min) | Yes | CC-BY-4.0 | sherpa-onnx int8, CTC and TDT transducer (2026-05-03); parakeet.cpp | 7.49 | 2.4 / 5.2 | CM5 (Pi 5 SoC): RTF 0.12, threads unstated |
| FastConformer hybrid large streaming multi | ~114M | Cache-aware FastConformer, RNNT + CTC | lookahead 0/80/480/1040 ms (worst case; average is half) | Not stated; medium sibling card says lowercase, no punctuation | CC-BY-4.0 | sherpa-onnx int8 transducer and CTC for 80/480/1040 ms (2025-07-08, ~100 MB tarballs) | n/a; LS-other only | LS-other RNNT 7.0 / 6.4 / 5.7 / 5.4 (0/80/480/1040 ms); CTC 8.4 / 7.8 / 6.7 / 6.2 | None found |
| FastConformer hybrid medium streaming 80 ms | ~32M | Cache-aware hybrid | 80 ms | No (lowercase) | CC-BY-4.0 | NeMo | n/a | "LibriSpeech test" 4.59 | None found |
| parakeet_realtime_eou_120m-v1 | 120M | Cache-aware FastConformer (17 layers) + RNNT, emits `<EOU>` | att_context [70,1], ~80–160 ms | No | NVIDIA Open Model License | parakeet.cpp GGUF, community ONNX | 9.30 (160 ms) | 3.61 / 7.79 | None on ARM. parakeet.cpp streaming RTFx 3.80 on x86 (7.43 s clip) |
| Canary-180M-flash | 182M | FastConformer encoder (17 layers) + Transformer decoder (4 layers), AED | Offline (<40 s inputs) | Optional (`pnc`) | CC-BY-4.0 | sherpa-onnx int8 (153.7 MB tarball) | 7.12 | 1.87 / 3.83 | None found |
| sherpa-onnx streaming Zipformer EN 20M (2023-02-17) | ~20M | Zipformer transducer | chunked streaming | No (UPPERCASE, no punctuation) | not verified | sherpa-onnx int8 (encoder 41 MB), sherpa-ncnn | n/a | 3.88 test-clean (sherpa-ncnn page) | Docs: "suitable for Cortex A7". RTF 0.038 int8 on 1 thread, unnamed macOS host. No Pi table found |
| sherpa-onnx streaming Zipformer EN 2023-06-26 (~66–70M, LibriSpeech) | ~66M (base icefall 2023-05-17 is 66.1M) | Zipformer transducer | chunk-16, left-128 (frames) | No | not verified | sherpa-onnx int8 (encoder 68 MB), RKNN builds (2026-12-16) | n/a | n/a | RTF 0.062 int8 on 2 threads, unnamed host. **Svarah 41.03% (base model)** |
| Kroko streaming EN (2025-08-06) | not stated | Zipformer | streaming | not stated | Community models CC-BY-SA; commercial models separate | sherpa-onnx (57.3 MB tarball) | not found | not found | None found |
| VoxNexus-ASR-en-24M-v1 (Dec 2026) | 24M | Zipformer transducer + CTC auxiliary | 0.96 s chunk (0.32–1.28 s sweep), left context 3.84 s | not stated | VoxNexus Community License (non-commercial free; commercial needs registration) | ONNX INT8 26 MiB, MNN 8-bit | Own 7-set composite: 9.00 streaming / 8.03 offline (includes Monsoon en-IN 5.50 / 4.52) | n/a | Phones only: sherpa-onnx INT8 RTF 0.018 (iPhone 16 Pro) to 0.468 (2 GB Android Go) |
| Earlybird-29M (Nov 2026) | 29M | Moonshine Tiny Streaming fine-tune, predictive | 80 ms steps; predicts words before they end | not stated | MIT | custom 4-bit, 16.8 MB | 12.6 | n/a | "~2x real time on one CPU thread", hardware unnamed |
| Whisper tiny.en | 37.8M | Enc-dec, 30 s window | Non-streaming | Yes | MIT | whisper.cpp, faster-whisper, sherpa-onnx int8, OpenVINO | 12.81 | 5.66 / 15.45 (Moonshine harness) | **Pi 5 whisper.cpp, 4 threads: encode 1109.66 ms + decode 201.3 ms per 30 s window.** Pi 4 sherpa-onnx int8, 4 threads: RTF 0.386 |
| Whisper base.en | 72.6M | same | same | Yes | MIT | same | 10.32 | 4.25 / 10.35 | Pi 5 whisper.cpp: 2465.12 ms encode. CM5 sherpa-onnx base: RTF 0.36 |
| Whisper small.en | 244M | same | same | Yes | MIT | same | 8.59 (Microsoft harness; Moonshine docs label it "Whisper Small") | not found | Pi 5 whisper.cpp: 8342.25 ms encode + 1119.25 ms decode. faster-whisper phrase latency 10,397 ms (Moonshine docs) |
| distil-small.en | 166M | Whisper encoder + 4-layer decoder | Non-streaming | Yes | MIT | ONNX, ggml, Transformers.js | 8.57 | not given | None found |
| Kyutai STT 1B (en_fr) | ~1B | Decoder-only over Mimi tokens at 12.5 Hz | 0.5 s delay | Yes | CC-BY-4.0 (weights) | PyTorch, Rust (candle), MLX | not found | not found | None for CPU. "Works fine" on iPhone 16 Pro via MLX |
| Kyutai STT 2.6B (en) | ~2.6B | same | 2.5 s delay | Yes | CC-BY-4.0 | same | not found | not found | None |
| Vosk small en-us 0.15 / en-us 0.22 | 40 MB / 1.8 GB | Kaldi nnet3 | Frame-synchronous online decoding | not verified | Apache 2.0 | vosk-api | n/a | 9.85 / 5.69 LS-clean | No Pi 5 number found |
| Picovoice Cheetah | proprietary, 34 MB | proprietary | streaming, word emission 560 ms (x86) | Yes, PER 12.5% | Commercial, AccessKey required | SDK for Pi 3/4/5 | Picovoice 4-set avg 7.7 | 3.3 / 7.9 | No published Pi number. 0.087 core-s per audio-s on one Ryzen 9 5900X thread |

---

## 3. Per-model notes

### 3.1 Moonshine v1 (Useful Sensors, Oct 2024) — arXiv 2410.15608

**Model specs (Table 1)**
- **Tiny:** 27.1M params, dimension 288, 6/6 layers, 0.7x the FLOPs of tiny.en.
- **Base:** 61.5M params, dimension 416, 8/8 layers.
- **Front-end:** raw 16 kHz audio, 3 convs with strides 64/3/2 (384x compression), RoPE, variable-length input (no 30 s padding).
- **Training data:** ~200K h.

**WER (paper Tables 2–3)**

| Model | Open ASR avg | AMI | Earnings22 | GigaSpeech | LS clean / other | SPGI | TED-LIUM | VoxPopuli |
|---|---|---|---|---|---|---|---|---|
| Tiny | 12.66 | 22.77 | 21.25 | 14.41 | 4.52 / 11.71 | 7.70 | 5.64 | 13.27 |
| Base | 10.07 | 17.79 | 17.65 | 12.19 | 3.23 / 8.18 | 5.46 | 5.22 | 10.81 |
| Whisper tiny.en | 12.81 | — | — | — | 5.66 / 15.45 | — | — | — |
| Whisper base.en | 10.32 | — | — | — | 4.25 / 10.35 | — | — | — |

**Speed**
- The paper claims ~5x less compute than tiny.en for a 10 s segment.
- No Raspberry Pi numbers are given. Benchmarks were on an H100 plus an unnamed "low-cost ARM processor"; tiny.en had a ~500 ms latency floor there.
- sherpa-onnx int8 Tiny: RTF 0.032 on 1 thread, macOS host, 6.6 s clip. The output includes punctuation and casing (tokens end with ".").

### 3.2 Moonshine v2 streaming (Moonshine AI, Feb 2026) — arXiv 2602.12241, moonshine-voice library

**Architecture**
- 50 Hz features from 5 ms frames.
- Sliding-window self-attention with no positional embeddings ("ergodic"). Windows are (16 left, 4 right) in the first two and last two layers and (16, 0) elsewhere, so **algorithmic lookahead is 80 ms**. The conservative bound for finalized states is 320 ms.
- The adapter adds positions, then a **full-attention autoregressive decoder**.
- Training data: ~300K h.

**Sizes (Table 1)**

| Model | Params | Layers (enc/dec) | Dims (enc/dec) | Encoder | Decoder |
|---|---|---|---|---|---|
| Tiny | 33.57M | 6/6 | 320/320 | — | — |
| Small | 123.36M | 10/10 | 620/512 | 43.49M | 69.27M |
| Medium | 244.93M | 14/14 | 768/640 | 93.66M | 135.77M |

The docs and model cards round these to 34M / 123M / 245M.

**WER (Table 3, floating-point models in HF Transformers)**

| Model | Open ASR avg | AMI | Earnings22 | GigaSpeech | LS clean / other | SPGI | TED-LIUM | VoxPopuli |
|---|---|---|---|---|---|---|---|---|
| Tiny | 12.01 | 19.03 | 20.27 | 13.90 | 4.49 / 12.09 | 6.16 | 6.12 | 14.02 |
| Small | 7.84 | 12.54 | 13.53 | 10.41 | 2.49 / 6.78 | 3.19 | 3.77 | 9.98 |
| Medium | 6.65 | 10.68 | 11.90 | 9.46 | 2.08 / 5.00 | 2.58 | 2.99 | 8.54 |

- **Shipped int8 models (`.ort`, per-channel scales), LS-clean:** Tiny 4.83, Small 2.61, Medium 2.17. Before 2026-07-30, per-tensor quantization gave Tiny 7.57.
- **Quantization notes:**
  - The front-end convs must stay at ≥16-bit float.
  - Version 0.1.6 republished English streaming models (`quantized_26_11_02`) with an untied output projection, cutting Medium decode time by about 20%. LS-clean WER is unchanged (Tiny 5.45 → 5.40 and Medium 2.59 → 2.58 in that measurement).

**Latency, Apple MacBook M3 (paper Table 2; end of speech detected by VAD to transcript; threads not stated)**

| Model | Latency (ms) | Compute load (% of audio duration) |
|---|---|---|
| Moonshine v1 Tiny | 27 | 5.91 |
| Moonshine v1 Base | 44 | 7.34 |
| v2 Tiny | 50 | 8.03 |
| v2 Small | 148 | 17.97 |
| v2 Medium | 258 | 28.95 |
| Whisper Tiny | 289 | 8.46 |
| Whisper Base | 553 | 16.19 |
| Whisper Small | 1940 | 56.84 |
| Whisper Large v3 | 11286 | 330.65 |

**Official Raspberry Pi 5 numbers (docs "moonshine-vs-whisper")**
- **Metric:** time from end of speech to final transcript, using two_cities.wav. Whisper runs through faster-whisper on CPU with VAD segments.

| Model | WER | Params | MacBook Pro | Linux x86 | **R. Pi 5** | Pixel 10a | iPad A16 |
|---|---|---|---|---|---|---|---|
| Moonshine Medium Streaming | 6.65% | 245M | 59 ms | 269 ms | **802 ms** | 420 ms | 174 ms |
| Whisper Large v3 | 7.44% | 1.5B | 11,286 ms | 16,919 ms | N/A | — | — |
| Moonshine Small Streaming | 7.84% | 123M | 38 ms | 165 ms | **527 ms** | 234 ms | 95 ms |
| Whisper Small | 8.59% | 244M | 1,940 ms | 3,425 ms | **10,397 ms** | — | — |
| Moonshine Tiny Streaming | 12.00% | 34M | 18 ms | 69 ms | **237 ms** | 92 ms | 37 ms |
| Whisper Tiny | 12.81% | 39M | 277 ms | 1,141 ms | **5,863 ms** | — | — |

- **Caveat 1 (docs/using/benchmarks):** "The Linux x86 and Raspberry Pi 5 columns ... were last taken before the build-optimization fix described in the changelog, so they read pessimistically."
- **Caveat 2 (changelog):** the fix is 0.1.2 (2026-08-13), "wheels, archives ... are now optimized rather than debug builds (8-15% faster streaming on a Pixel 10a)". Speculative re-decoding arrived in 0.1.1 (2026-08-06): Medium Streaming on a MacBook went from ~103 ms to ~74 ms.
- **Not stated:** threads; Pi 5 compute share (%).

**Runtime facts**
- CPU-only ONNX Runtime, `.ort` flatbuffers.
- `transcription_interval` defaults to 0.5 s, which sets the partial-update cadence.
- `decode_incomplete_lines` defaults to true.
- CoreML/NNAPI are deliberately not shipped because fused ORT ops fragment the graph (docs/execution-providers).

**Independent measurement (Picovoice speech-to-text-benchmark, Ryzen 9 5900X)**
- **Harness:** `NUM_THREADS = 1` in engine.py, **moonshine-voice 0.0.49** (pre-0.1.x, before speculative decoding and optimized builds), 100 ms audio chunks.

| Model | WER: LS-clean / LS-other / TED / CV / avg | PER avg | Word emission latency | Core-hours per 100 h | Model size | Peak memory |
|---|---|---|---|---|---|---|
| Tiny | 11.8 / 28.7 / 12.5 / 42.4 / 23.9 | 42.2% | 780 ms | 103.0 | 49 MB | 295 MB |
| Small | 7.0 / 15.0 / 6.9 / 24.8 / 13.4 | 45.1% | 650 ms | 222.0 | 158 MB | 640 MB |
| Medium | 5.9 / 11.4 / 6.5 / 18.7 / 10.6 | 44.6% | 640 ms | 336.0 | 290 MB | 1085 MB |

  - [DERIVED] core-hours/100 = core-s per audio-s: Tiny 1.03, Small 2.22, Medium 3.36, all single-thread on Zen 3. That is far above the paper's M3 "compute load", which suggests the old library re-decoded heavily. Re-measure with ≥0.1.6.
- **VoxNexus "Open VN" English streaming WER:** Moonshine streaming medium 18.98, small 20.85, tiny 29.12. Offline: base 18.18, tiny 23.00.

**Availability**
- sherpa-onnx ships Moonshine v1 tiny/base int8 and re-quantized tiny/base 2026-02-27 builds ("Models v2"). These are **non-streaming**; sherpa-onnx has no Moonshine streaming tiny/small/medium.
- Streaming is available via moonshine-voice (C/C++/Python/Swift/Java/JS) and transcribe.cpp (ggml GGUF).
- "micro" is not full ASR: SpellingCNN command recognition (~1.3 MiB flash) on an RP2350.

**License:** MIT for English at all sizes; the code is MIT too.

### 3.3 Earlybird-29M (Nov 2026) — arXiv 2611.14421

- Fine-tuned from moonshine-streaming-tiny with the vocabulary cut to 19,007 tokens, giving 29M params. Custom 4-bit format, 16.8 MB. MIT.
- Trained on audio cut at random points. It outputs every word heard so far plus a guess of the next 2 words, with per-word confidence. Audio is fed in 80 ms steps.
- **Accuracy:** Open ASR mean 12.6.
- **Median word latency (its harness):** −46 to −90 ms, i.e. words appear before they end. Moonshine Tiny is +290 to +309 ms, Whistle +400 to +535, Whisper base +90 to +142.
- **Speed:** "~2x real time on one CPU thread", hardware unnamed.
- **Relevance:** speculative early emission is a research idea for shaving latency. Accuracy is Tiny-class.

### 3.4 NVIDIA Nemotron Speech Streaming EN 0.6B

- **Architecture:** cache-aware FastConformer (24 layers) + RNNT, 600M params, punctuation and casing built in.
- **Checkpoints:** the current one is dated 2026-03-12/13; the older 2026-01-05 checkpoint is on the `nemotron-speech-streaming-jan2026` branch.
- **License:** NVIDIA Open Model License (commercial use OK).
- **Streaming:** "Caches encoder self-attention and convolution layers ... each frame is processed once with no overlapping computation." att_context [70,R] with R = 0, 1, 6, 13 → chunk sizes 80, 160, 560, 1120 ms. Selected at inference time without retraining.

**WER by chunk (model card, Open ASR, no PnC)**

| Chunk | Avg | AMI | Earn22 | Giga | LS-c | LS-o | SPGI | TED | VoxP |
|---|---|---|---|---|---|---|---|---|---|
| 1.12 s | 6.93 | 11.73 | 12.52 | 9.66 | 2.32 | 4.84 | 2.97 | 3.50 | 7.91 |
| 0.56 s | 7.07 | 11.88 | 12.82 | 9.78 | 2.46 | 5.07 | 3.03 | 3.54 | 8.00 |
| 0.16 s | 7.67 | 14.71 | 13.01 | 10.34 | 2.56 | 5.57 | 3.25 | 3.77 | 8.18 |
| 0.08 s | 8.43 | 18.29 | 13.16 | 11.17 | 2.80 | 6.01 | 3.43 | 4.10 | 8.46 |

- **Other harnesses:**
  - parakeet-unified card's Nemotron column: offline 6.92; 1.12 s 6.92; 0.56 s 7.09; 0.40 s 9.52 (sic); 0.32 s 7.64; 0.24 s 8.01; 0.16 s 7.84; 0.08 s 8.70.
  - Microsoft paper (own eval, PyTorch): batch 7.07; 0.56 s with left context 5.6 s → 7.28; 0.56 s with left context 1.12 s → 8.51 (left context matters); 0.16 s → 8.04; 0.08 s → 8.91.

**Quantization (Microsoft paper arXiv 2604.14493, Table 6)**
- **Setup:** 0.56 s config (7,10,7), CPU, batch 1, AMD EPYC 7V12 pinned to 32 cores.

| Variant | Size | Avg WER | RTFx |
|---|---|---|---|
| PyTorch | 2.47 GB | 7.28 | — |
| ONNX FP32 | 2.47 GB | 8.03 | 6.73 |
| int8 k-quant | 1.28 GB | 8.01 | 7.25 |
| int4-mixed k-quant | 0.73 GB | 8.12 | 7.15 |
| **int4 k-quant** | **0.67 GB** | **8.20** | 7.20 |
| int4 k-quant with ConvInteger | 0.67 GB | 10.14 | 8.00 |
| int4 RTN | 0.66 GB | 8.46 | 7.30 |

- **Lessons:**
  - Int4 costs ~0.2 WER vs FP32 ONNX.
  - Quantizing convolutions costs ~2 WER, so keep the convs in higher precision.
  - The ONNX export itself costs ~0.75 WER vs PyTorch in their pipeline (8.03 vs 7.28).
- **Not measured there:** TTFT ("well under 0.7 s, dominated by audio accumulation") and finalization latency.

**Exports**
- **sherpa-onnx:** `sherpa-onnx-nemotron-speech-streaming-en-0.6b-{80,160,560,1120}ms-int8-2026-04-25` (463.9 MB tarballs each).
  - Files: encoder.int8.onnx 623 MB, decoder 6.9 MB, joiner 1.7 MB.
  - Docs RTF: "Number of threads: 1 ... RTF = 1.1/6.6 = 0.16", hardware not stated.
  - An earlier single export, `...-0.6b-int8-2026-01-14`, also exists.
- **NeMo-Speech.cpp:** NVIDIA's ggml runtime, GGUF q8_0, Apache-2.0. The NGC container is linux/amd64 and arm64, but the page lists an NVIDIA GPU as a requirement; no CPU-ARM figures.

**Speed on ARM:** none published.
- **Local x86 proxy:** INT4 ONNX at 560 ms chunks uses 22.5 CPU-s/min = 0.375 core-s per audio-s (i7-11800H, 4 cores pinned).
- **Picovoice:** Nemotron 3.5 run through NeMo PyTorch on CPU (1 thread, 560 ms) uses 243 core-hours per 100 h = 2.43 core-s per audio-s [DERIVED]. Peak memory 5.1 GB, model 2.2 GB. This shows PyTorch NeMo is the wrong runtime for the edge.

### 3.5 NVIDIA Nemotron 3.5 ASR Streaming 0.6B (2026-06-04)

- Multilingual successor: 40 locales, language-ID prompt or auto-detect. Same cache-aware 24-layer FastConformer-RNNT. PnC built in. License OpenMDW-1.1.
- **Chunks:** 80/160/320/560/1120 ms (att_context right = 0/1/3/6/13, left = 56).
- **English FLEURS WER (LangID / auto):** 80 ms 9.43/9.72; 160 ms 8.88/9.34; 320 ms 8.27/8.84; 560 ms 7.99/8.80; 1.12 s 7.91/8.84.
- **Picovoice streaming harness:**
  - WER: LS-clean 3.4, LS-other 7.8, TED 4.9, CV 15.0, avg 7.8.
  - Punctuation: PER 24.9%.
  - Latency: word emission 450 ms.
- **Exports:** sherpa-onnx int8 per chunk (`...nemotron-3.5-asr-streaming-0.6b-{80,160,320,560,1120}ms-int8-2026-06-11`; encoder.int8 627 MB). Also NeMo-Speech.cpp GGUF q8_0.
- **Relevance:** only if a single multilingual ASR is wanted later. For English, the EN 0.6B model card shows a better WER.

### 3.6 NVIDIA parakeet-unified-en-0.6b (2026-04-07)

- One RNNT model for offline and streaming: unified FastConformer (24 layers), ~600M params, PnC, NVIDIA Open Model License.
- **Training data:** mostly Granary English (~250k h).

**Latency settings (left context 5.6 s)**

| Latency | Chunk | Right context |
|---|---|---|
| 2.08 s | 1.04 s | 1.04 s |
| 1.12 s | 0.56 s | 0.56 s |
| 0.56 s | 0.16 s | 0.40 s |
| 0.32 s | 0.08 s | 0.24 s |
| 0.24 s | 0.08 s | 0.16 s |
| 0.16 s | 0.08 s | 0.08 s |

**WER (Open ASR, no PnC)**

| Model | Offline | 2.08 s | 1.12 s | 0.56 s | 0.40 s | 0.32 s | 0.24 s | 0.16 s | 0.08 s |
|---|---|---|---|---|---|---|---|---|---|
| parakeet-unified-en-0.6b | 5.91 | 6.14 | 6.29 | 6.52 | 6.70 | 6.92 | 7.35 | 8.44 | 15.63 |
| nemotron-speech-streaming-en-0.6b | 6.92 | 7.46 | 6.92 | 7.09 | 9.52 | 7.64 | 8.01 | 7.84 | 8.70 |
| parakeet-tdt-0.6b-v2 (offline, chunked) | 6.04 | 7.99 | 22.83 | **69.55** | 95.12 | — | — | — | — |

- NVIDIA recommends Nemotron for 80 ms.
- **sherpa-onnx:** `sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-{240,560,1120}ms` (2026-05-12, 501.4 MB tarballs) plus a non-streaming int8 export. Offline RTF 0.239/7.435 = 0.032 on 2 threads, unnamed host.
- **[DERIVED, unverified] compute overhead.** If right-context frames are recomputed every chunk, as in standard chunked-with-lookahead inference, encoder work per audio second scales as (chunk + right) / chunk. That is 3.5x at the 0.56 s setting, 3x at 0.24 s and 2x at 1.12 s. Nemotron has no such recompute (per its card). Check the sherpa-onnx export graph or measure before choosing it.

### 3.7 NVIDIA Parakeet TDT 0.6B v2 / v3 and derivatives

**v2 (2025-05-01)**
- English, 600M, FastConformer-TDT with full attention, ≤24 min per pass, PnC plus timestamps, CC-BY-4.0.
- WER: Open ASR avg 6.05 (AMI 11.16, Earn22 11.15, Giga 9.74, LS 1.69/3.19, SPGI 2.17, TED 3.38, VoxP 5.95).
- Noise: 0 dB SNR → 11.88; telephony μ-law → 6.32.

**v3 (2025-08-14)**
- 25 European languages, CC-BY-4.0. English avg 6.34 (LS 1.93/3.59).
- Streaming is chunked only (example chunk 2 s, right context 2 s, left 10 s). Microsoft paper: chunked v3 at 2.4 s delay gives 12.83% WER; the best chunked result is 9.22% at a 10.4 s delay.
- Parakeet ONNX on CUDA: int8 1.02 GB at 9.92 avg, int4 0.74 GB at 11.50.

**ARM and Pi measurements (offline / VAD-segmented)**
- **RK3588, 4x A76 (sherpa-onnx docs), int8 v2:** RTF 0.220 / 0.142 / 0.118 / 0.088 at 1/2/3/4 threads (taskset pinned to A76 cores).
- **Raspberry Pi 5, 4 threads, greedy (rhasspy/fluid-speech-pro-onnx-int8 card + OHF wyoming-faster-whisper README):**
  - Parakeet TDT v2/v3 int8 via sherpa-onnx: a 2.6 s English command takes **0.30 s** (RTF 0.115 [DERIVED]). Parakeet v3 answers a 3–5 s command in 0.4–0.6 s.
  - Peak memory is ~1 GB.
- **Raspberry Pi CM5 (same BCM2712, 8 GB, ≤10 W; Pamir AI blog, ~May 2025, threads unstated, 250 Common Voice clips):**
  - Sherpa-onnx Parakeet-TDT-v2 int8 0.6B: WER 3.51%, RTF 0.21, 1,760 MB RAM, 8 s load.
  - Native (NeMo) Parakeet-TDT-v2 0.6B: WER 2.69%, RTF 0.71, 5,384 MB, 97 s load.
- **Fluid Speech Pro** (0.6B FastConformer-TDT based on Parakeet v3, 25 languages; CC-BY-4.0; OHF int8 build):
  - Setting **`accuracy_level=4` on every MatMulNBits node** (same weights) took Pi 5 latency from **1.65 s to 0.38 s** for a 3 s command and from **3.3 s to 1.09 s** for a 9 s sentence (onnx-asr, 4 threads). That is 4.3x and 3.0x [DERIVED].
  - WER on 964 short commands in 13 languages: 4.7% before and after.
- **New sherpa-onnx assets, provenance not researched:** `parakeet-tdt-0.6b-ultra-int8` (2026-11-07) and `parakeet-tdt-0.6b-redux-int8` (2026-11-12, 327.7 MB, smaller). The Fluid card mentions "Moondream Parakeet Ultra".
- **Runtimes:**
  - **parakeet.cpp (ggml):** 1.11–1.69x faster than NeMo PyTorch on an x86 CPU (8 threads); q8_0 is 37% of the f32 size. No ARM numbers.
  - **NeMo-Speech.cpp** supports v3.

### 3.8 NVIDIA parakeet-tdt_ctc-110m

- Hybrid FastConformer TDT + CTC, ~114M params, PnC, CC-BY-4.0, ≤20 min per pass, 36K h of training data.
- **WER:** Open ASR mean 7.49 (AMI 15.88, Earn22 12.42, Giga 10.52, LS 2.4/5.2, SPGI 2.54, TED 4.16, VoxP 6.91). RTFx ~5,300 on A100.
- **sherpa-onnx:** `nemo-parakeet_tdt_ctc_110m-en-36000-int8` (CTC, 104.3 MB tarball) and `nemo-parakeet_tdt_transducer_110m-en-36000-int8` (2026-05-03, 108 MB).
- **CM5 (Pi 5 SoC):** sherpa-onnx "Parakeet-TDT 0.11B": WER 4.19%, **RTF 0.12**, 1,232 MB RAM, 9 s load. Threads unstated; Pamir blog.
- Offline only, so it cannot do sub-second streaming except as a VAD-segment finalizer.

### 3.9 NVIDIA FastConformer hybrid large streaming multi (stt_en_fastconformer_hybrid_large_streaming_multi)

- ~114M params, cache-aware, joint RNNT + CTC training, CC-BY-4.0.
- **Lookahead** via `att_context_size`: [70,13] = 1040 ms (default), [70,6] = 480 ms, [70,1] = 80 ms, [70,0] = 0 ms. These are worst-case latencies; the average is half.

**LS test-other WER (greedy)**

| Lookahead | RNNT | CTC |
|---|---|---|
| 1040 ms | 5.4 | 6.2 |
| 480 ms | 5.7 | 6.7 |
| 80 ms | 6.4 | 7.8 |
| 0 ms | 7.0 | 8.4 |

- Training data is "several thousand hours" (NeMo ASRSET 3.0), including the National Speech Corpus (Singapore-accented English), Fisher and others.
- The card does not state PnC. The sibling `..._hybrid_medium_streaming_80ms` (32M) card states lowercase with no punctuation; that model scores 4.59 on "LibriSpeech test" with RNNT.
- **sherpa-onnx exports:** `sherpa-onnx-nemo-streaming-fast-conformer-{transducer,ctc}-en-{80ms,480ms,1040ms}[-int8]` (2025-07-08; int8 tarballs ~100–106 MB, fp32 ~432–450 MB). The exact source checkpoint (multi vs single-latency `_80ms`/`_1040ms` NGC models) was not verified.
- **Pi or ARM speed:** not found.
- **Relevance:** about 5x fewer parameters than Nemotron, so it is the bandwidth-friendly option for 80 ms chunks (see section 6). It needs a separate punctuation model before MT segmentation.

### 3.10 NVIDIA parakeet_realtime_eou_120m-v1

- 120M params, cache-aware FastConformer (17 layers) + RNNT with an `<EOU>` token. att_context [70,1]; the card describes ~80–160 ms ASR latency. **No PnC.** NVIDIA Open Model License.
- **EOU latency** (TTS-generated DialogStudio audio, GPU): p50 160 ms, p90 280 ms, p95 320 ms.
- **WER at 160 ms:** avg 9.30 (AMI 15.62, Earn22 15.76, Giga 13.31, LS 3.61/7.79, SPGI 3.79, TED 5.48, VoxP 9.07).
- **CPU:** parakeet.cpp streaming RTFx 3.80 on a 7.43 s clip (x86, 8 threads). No ARM numbers.
- **Relevance:** fast endpointing or finalization signal. Its accuracy is below Nemotron.

### 3.11 NVIDIA Canary-180M-flash

- 182M params: FastConformer encoder (17 layers) + Transformer decoder (4 layers). ASR in en/de/fr/es, plus AST en↔de/fr/es. PnC optional. CC-BY-4.0.
- Input under 40 s; non-streaming.
- **English WER:** AMI 14.86, Giga 10.51, LS 1.87/3.83, Earn22 13.33, SPGI 2.26, TED 3.98, VoxP 6.35; mean 7.12.
- **sherpa-onnx:** int8 tarball 153.7 MB.
- No CPU or Pi numbers found. Autoregressive decoding over a 4-layer decoder.

### 3.12 Zipformer family (sherpa-onnx / icefall), Kroko, VoxNexus, X-ASR

- **sherpa-onnx streaming Zipformer EN:**

| Model | Training data | Files | Docs RTF (host unnamed) | Notes |
|---|---|---|---|---|
| 20M (2023-02-17) | LibriSpeech | fp32 encoder 85 MB; int8 encoder 41 MB | int8 0.038 / fp32 0.049 on 1 thread | "Suitable for Cortex A7 CPU". sherpa-ncnn 20M: 3.88% test-clean, RTF 0.071 on 2 threads |
| 2023-06-26 | LibriSpeech | int8 encoder 68 MB; chunk-16, left-128 | 0.062 int8 on 2 threads | — |
| 2023-06-21 | LibriSpeech | int8 encoder 179 MB | 0.062 int8 on 2 threads | — |
| 2023-02-21 | LibriSpeech | int8 encoder 180 MB | 0.096 int8 on 2 threads | — |

  - **Output:** UPPERCASE with no punctuation.
  - **Pi numbers:** no Pi 4 or Pi 5 RTF table found. The docs claim "all models ... real-time on Raspberry Pi 4", which is a claim, not a measurement.
  - **RKNN NPU builds:** for RK3588/3576/3568/3566/3562 (2026-12-16).
- **Accent failure:** the icefall LibriSpeech streaming Zipformer 2023-05-17 (66.1M) scores **41.03% WER on Svarah**. After fine-tuning on 277 h of NPTEL Indian-English lectures: 20.73% (icefall, chunk-64 = 640 ms, left context 2.56 s) and 27.96% (sherpa-onnx int8 greedy). RTF int8 0.035 on a Xeon with 4 threads (Akshatkasera007/STT-streaming-zipformer-indian-en, community card, Apache-2.0).
- **VoxNexus "Open VN" English streaming:** Zipformer-20M (LibriSpeech) 47.11%; Vosk small en-us 0.15 38.43%; Xiaomi Zipformer Small 22.59%.
- **Kroko** (Banafo):
  - Streaming Zipformer for en/fr/de/es/pt; the sherpa-onnx `streaming-zipformer-en-kroko-2025-08-06` tarball is 57.3 MB.
  - Licenses: community models CC-BY-SA; commercial/OEM models separate.
  - No WER or Pi numbers on the card.
  - The VoxNexus paper lists "Kroko-ASR-XL-EN-Offline (148M)" at 5.98 on its composite (offline, not the HF 8-set).
- **VoxNexus-ASR-en-24M-v1** (arXiv 2612.14803, 2026-12-09):

| Item | Value |
|---|---|
| Architecture | Zipformer transducer + CTC auxiliary, 756 tokens |
| Default chunk / left context | 0.96 s / 3.84 s |
| WER on paper's 7-set composite (streaming / offline) | AMI-Cleaned 11.53/10.96; Earnings22 12.59/9.76; Giga 8.76/8.46; SPGI 4.00/3.57; URGENT 2024 16.75/15.54; **Voice Arena Monsoon en-IN 5.50/4.52**; VoxPopuli 3.86/3.37; **avg 9.00/8.03** (a different set mix from the HF 8-set average) |
| Open VN English | streaming 13.09; offline 11.81 |
| Files | ONNX INT8 26.0 MiB |
| sherpa-onnx INT8 streaming RTF (7.744 s utterance) | iPhone 16 Pro 0.0182; S25 Ultra 0.0258; Pixel 8 0.1193; Moto G05 0.1581; TECNO POP 7 (2 GB, 32-bit) 0.4678 |
| First word, stock sherpa-onnx (iPhone 16 Pro) | 1.16 s |
| First word, proprietary 0.32 s build | 0.81–0.84 s |
| Finalize P50/P95 (zh-28M proprietary) | 4.9–96.6 ms / 9.3–180.6 ms across phones |
| License | VoxNexus ASR Community License 1.0: free for research and non-commercial use; commercial use needs free registration |

  - Its 0.96 s chunk alone consumes the whole budget; the proprietary 0.32 s engine is not open.
- **X-ASR zh-en** (sherpa-onnx): streaming chunks 160/480/960/1920 ms, with `punct` variants. Streaming 480 ms int8 RTF 0.036 on 1 thread, unnamed host. No WER on the page.

### 3.13 Whisper and Distil-Whisper

**whisper.cpp on Raspberry Pi 5** (GitHub issue #89, nickovs, 2023-11-03)
- **Setup:** BCM2712, official active cooler, Bookworm 12.2, NEON, **4 threads**, commit 54c978c. Encode times are for a full 30 s window.

| Model | Encode | Decode |
|---|---|---|
| tiny.en | 1109.66 ms | 201.3 ms |
| base.en | 2465.12 ms | 363.86 ms |
| small.en | 8342.25 ms | 1119.25 ms |
| medium.en | 26407.77 ms | 2893.55 ms |

- Encode is 4.74–6.54x faster than a Pi 4 when recompiled on the Pi 5; decode is ~2.8x faster.
- **Pi 5 4 GB vs Orange Pi 5 (RK3588S) 4 GB, same commits** (StuartIanNaylor, 2023-11-03/05):
  - Commit 8a2bee6, encode tiny/base/small: Pi 5 1206.23/2862.56/9630.88 ms vs Opi5 782.52/1754.69/6226.10 ms.
  - Commit f96e1c5, performance governor: Pi 5 1049.00/2362.92/8081.87 vs Opi5 853.56/1847.86/6289.17.
  - Commit 54c978c: Opi5 885.27/1888.93/6397.88.
- **ggml mul_mat on Pi 5, 4 threads:**
  - At 4096x4096: Q8_0 86.9–88.4 GFLOPS, F16 86.7–86.8, Q4_0 72.2–72.6, F32 38.4–39.7.
  - Peak around 2048x2048: F16 ~93, Q8_0 ~88.
  - memcpy, 1 thread: 4.64 / 5.32 / 6.03 GB/s in three runs.

**faster-whisper on Pi 5** (Moonshine docs; phrase-level latency from VAD segment to text)
- Tiny 5,863 ms; Small 10,397 ms; Large v3 N/A.
- **OHF README:** faster-whisper `tiny-int8` answers a 3–5 s command in 3.5 s on a Pi 5, vs 0.4–0.6 s for Parakeet v3.

**CM5 (Pamir blog, ~May 2025)**
- Thread count unstated; Whisper size unstated except where noted.

| Variant | WER | RTF | RAM |
|---|---|---|---|
| Vanilla Whisper | 11.48% | 1.48 | 761 MB |
| faster-whisper | 10.08% | 0.55 | 1,007 MB |
| sherpa-onnx Whisper base | 9.66% | 0.36 | 900 MB |
| sherpa-onnx Whisper base int8 | 10.99% | 0.34 | 819 MB |
| OpenVINO Whisper | 11.31% | 0.29 | 1,392 MB |

**Raspberry Pi 4 Model B, sherpa-onnx Whisper tiny.en** (16.715 s wav)

| Threads | fp32 RTF | int8 RTF |
|---|---|---|
| 1 | 0.685 | 0.547 |
| 2 | 0.559 | 0.431 |
| 3 | 0.526 | 0.398 |
| 4 | 0.520 | 0.386 |

**SEC '25 (Syracuse, Pi 4 and Pi 5 with Whisper and faster-whisper)**
- Conclusions: "Faster-Whisper performs faster ... tiny.en and base.en ... well-suited", "Active cooling is necessary", and Pi 5 4 GB has the best cost-performance.
- The numbers are only in slide images and could not be extracted.

**Open ASR averages**
- tiny.en 12.81 and base.en 10.32 (Moonshine paper).
- small.en: 8.59 in the Microsoft harness (the Moonshine docs label 8.59 as "Whisper Small"); the Earlybird paper reports "small.en (244M) reaches 8.0".
- distil-small.en: 166M, Open ASR mean 8.57, short-form 12.1 / long-form 12.8; MIT; ONNX and ggml available. No Pi numbers.
- Distil-Whisper large v3.5: 7.21 (Open ASR Leaderboard paper v4, 2026-03-27).

**Picovoice harness (whisper.cpp streaming, 3 s non-overlapping chunks, 1 thread)**

| Model | WER avg | PER | Word emission latency | Core-hours per 100 h |
|---|---|---|---|---|
| tiny | 22.4% | 53.7% | 1240 ms | 76.7 |
| base | 19.8% | 54.1% | 1240 ms | 166.8 |

**Svarah** (paper Table 1, 2023)
- Whisper base (74M, multilingual): 13.6
- Whisper medium (769M): 8.3
- Whisper large (1550M): 7.2
- Local (1000-clip sample): Whisper small.en 9.41

### 3.14 Kyutai STT 1B / 2.6B

- **stt-1b-en_fr:** ~1B params, decoder-only over Mimi tokens (12.5 Hz, 32 audio tokens per frame), 0.5 s delay, semantic VAD, PnC, CC-BY-4.0.
- **stt-2.6b-en:** English only, 2.5 s delay.
- **Runtimes:** PyTorch (moshi), Rust server (candle; the example uses `--features cuda`), MLX ("works fine on an iPhone 16 Pro"), transformers.
- **Throughput:** H100 serves 400 streams; L40S serves 64 streams at 3x real time.
- **Not found:** CPU or ARM numbers; WER (the kyutai.org page did not render text).
- **CPU feasibility [DERIVED]:** see section 6.4. At batch 1, every 80 ms frame needs a full weight read. Conclusion: not feasible on a Pi 5 CPU next to MT and TTS, and the 2.6B model's delay exceeds the budget by itself.

### 3.15 Vosk (Kaldi)

**Models** (alphacephei.com/vosk/models; Apache 2.0)

| Model | Size | WER |
|---|---|---|
| vosk-model-small-en-us-0.15 ("for Android and RPi") | 40 MB | 9.85 LS-clean, 10.38 TED |
| en-us-0.22 | 1.8 GB | 5.69 LS-clean, 6.05 TED, 29.78 callcenter |
| en-us-0.22-lgraph | 128 MB | 7.82, 8.20 |
| en-us-0.42-gigaspeech | 2.3 GB | 5.64, 6.24, 30.17 |
| **Indian English: vosk-model-en-in-0.5** | 1 GB | 36.12 NPTEL Pure |
| **Indian English: small-en-in-0.4** | 36 MB | 49.05 NPTEL Pure |

- Small models need ~300 MB RAM at runtime.

**Picovoice harness (1 thread)**

| Model | WER avg | CV WER | Word emission latency | Core-hours per 100 h |
|---|---|---|---|---|
| Small | 18.4% | 32.1% | 920 ms | 11.7 |
| Large | 11.5% | — | 2000 ms | 33.6 |

- No Pi 5 RTF published.
- Not competitive on accuracy, accent or punctuation.

### 3.16 Picovoice Cheetah

- **Platforms:** Pi 3, 4 and 5, among others. English plus 8 other languages. Proprietary; **AccessKey required for all use**. The docs do not state whether activation needs connectivity, so offline-device licensing must be confirmed with the vendor.
- **Picovoice's own benchmark** (Ryzen 9 5900X, `device="cpu:1"`):

| Metric | Value |
|---|---|
| WER: LS-clean / LS-other / TED / CV / avg | 3.3% / 7.9% / 5.1% / 14.4% / 7.7% |
| PER | 12.5% (best of all engines incl. cloud) |
| Word emission latency | 560 ms |
| Core-hours per 100 h | 8.7 = 0.087 core-s per audio-s [DERIVED] |
| Model size | 34 MB |

- No published Pi numbers.
- Treat this as a vendor benchmark that also measured competitors: 1 thread for all engines, PyTorch NeMo for Nemotron, 3 s chunks for whisper.cpp, and an old Moonshine version.

### 3.17 Other data points

- **SenseVoice-Small (non-streaming, zh/en/ja/ko/yue), sherpa-onnx int8 on RK3588:**

| Cores | 1 thread | 2 | 3 | 4 |
|---|---|---|---|---|
| A76 RTF | 0.099 | 0.065 | 0.049 | 0.049 |
| A55 RTF | 0.436 | 0.260 | 0.208 | 0.175 |

  - The 2025-09-09 model has no punctuation.
  - Axera AX8850 NPU card on a Pi 5 (M5Stack LLM-8850): SenseVoice RTF 0.015 (0.105 s for a 7.15 s clip). This is an NPU, not the CPU.
- **Pi 5 command latencies (OHF wyoming-faster-whisper):**
  - Canary-1b-v2 (onnx-asr): 0.65 s for a 3 s command.
  - Qwen3-ASR 0.6B (4 threads): 1.10–2.2 s for a ~3 s command with a 50-name prompt; peak RSS 1.55–2.25 GB.
- **transcribe.cpp** (ggml; F16/Q8_0/Q6_K/Q5_K_M/Q4_K_M) supports Moonshine streaming, Nemotron EN / 3.5 / unified, and Parakeet. No ARM benchmarks.

---

## 4. Published first-token / word-emission / finalization latency on CPU

| System | Metric | Value | Hardware / threads | Source |
|---|---|---|---|---|
| Moonshine Tiny / Small / Medium Streaming | end of speech → final transcript | 237 / 527 / 802 ms | **Raspberry Pi 5**, threads unstated, pre-0.1.2 build | Moonshine docs |
| same | same | 18 / 38 / 59 ms (MacBook Pro); 69 / 165 / 269 ms (Linux x86) | — | Moonshine docs |
| Moonshine v2 Tiny / Small / Medium | end of speech → transcript | 50 / 148 / 258 ms | Apple M3 | arXiv 2602.12241 |
| Whisper Tiny / Small (faster-whisper) | VAD segment → text | 5,863 / 10,397 ms | **Raspberry Pi 5** | Moonshine docs |
| Parakeet TDT v2/v3 int8 (sherpa-onnx) | offline, whole command | 0.30 s for 2.6 s; 0.4–0.6 s for 3–5 s | **Raspberry Pi 5**, 4 threads | OHF |
| faster-whisper tiny-int8 | whole command | 3.5 s for 3–5 s | **Raspberry Pi 5** | OHF |
| Nemotron 3.5 (NeMo PyTorch, 560 ms) | word emission (word end → emitted) | 450 ms | x86 (Picovoice), 1 thread | Picovoice |
| Cheetah | word emission | 560 ms | x86 | Picovoice |
| Moonshine streaming tiny / small / medium (v0.0.49) | word emission | 780 / 650 / 640 ms | x86, 1 thread | Picovoice |
| Vosk small / large | word emission | 920 / 2000 ms | x86, 1 thread | Picovoice |
| whisper.cpp streaming tiny / base (3 s chunks) | word emission | 1240 / 1240 ms | x86, 1 thread | Picovoice |
| VoxNexus en-24M (0.96 s, stock sherpa-onnx INT8) | first word | 1.16 s | iPhone 16 Pro | arXiv 2612.14803 |
| VoxNexus proprietary 0.32 s build | first word (tentative = stable) | 0.81–0.84 s | 6 phones | arXiv 2612.14803 |
| Whistle 1 s re-decoding | first tentative / first stable word | 1.02–1.33 s / 3.03–3.86 s | phones | arXiv 2612.14803 |
| parakeet_realtime_eou_120m | EOU detection after speech end | p50 160 / p90 280 / p95 320 ms | GPU harness | NVIDIA card |
| Earlybird-29M | median word latency | −46 to −90 ms (Moonshine Tiny +290 to +309; Whisper base +90 to +142) | unnamed CPU | HF card |
| Nemotron 0.6B (Microsoft) | TTFT | "well under 0.7 s" (not measured) | — | arXiv 2604.14493 |

**sherpa-onnx endpointing defaults** (printed configs): rule1 2.4 s trailing silence, rule2 1.2 s trailing silence after speech, rule3 a 20 s maximum utterance. With these defaults, "final" results arrive more than 1 s after speech. A sub-1 s design must drive MT from partial results or tune the endpoint rules or an EOU model.

---

## 5. Indian-accented English evidence (Svarah and proxies)

| System | Set | WER | Note |
|---|---|---|---|
| Whisper base / medium / large | Svarah (9.6 h, 117 speakers) | 13.6 / 8.3 / 7.2 | Javed et al. 2023 |
| NVIDIA Conformer-large CTC (120M) | Svarah | 14.6 | same paper |
| wav2vec2-large / HuBERT-large / WavLM-large / Data2Vec-large | Svarah | 24.9 / 25.6 / 33.7 / 24.5 | same paper |
| Azure US/IN, Google US/IN | Svarah | 20.9 / 21.3 / 30.0 / 20.7 | same paper (2023 APIs) |
| Whisper small.en | Svarah 1000-clip sample | 9.41 | local project measurement |
| Nemotron Speech Streaming EN 0.6B | Svarah 1000-clip sample | 11.69 | local project measurement |
| icefall LibriSpeech streaming Zipformer 66.1M | Svarah | **41.03** | community card |
| same, NPTEL fine-tune (277 h) | Svarah | 20.73 (icefall) / 27.96 (sherpa-onnx int8) | community card |
| VoxNexus en-24M | Voice Arena Monsoon en-IN | 5.50 streaming / 4.52 offline | Monsoon is a different set from Svarah; not comparable |
| Moonshine streaming tiny / small / medium | Common Voice (accent-diverse; proxy only) | 42.4 / 24.8 / 18.7 | Picovoice, old library |
| Nemotron 3.5 / Cheetah / Vosk large | Common Voice | 15.0 / 14.4 / 21.4 | Picovoice |
| Vosk small-en-in / en-in | NPTEL Pure | 49.05 / 36.12 | alphacephei |

**Not found:** Svarah WER for Parakeet v2/v3, parakeet-unified, FastConformer hybrid streaming, Moonshine (any) or Canary-180M-flash.

---

## 6. Hardware and physics floor arithmetic (all [DERIVED] unless quoted)

### 6.1 Measured Pi 5 ceilings (quoted)

- **ggml mul_mat, 4 threads (Nov 2023 kernels):** ~86–88 GFLOPS Q8_0 and ~87–94 GFLOPS F16 at large sizes; ~38–51 GFLOPS F32.
- **Memory bandwidth (tinymembench, 1 thread; geerlingguy sbc-reviews #21):** memcpy 4,805–6,108 MB/s and memset 9,360–13,944 MB/s, depending on firmware and SDRAM tweaks. Random read latency at 64 MiB: 103–119 ns.
- **HPL:** 30.2–37.9 GFLOPS FP64 at 12–13.8 W.
- **Multi-thread STREAM-style read bandwidth:** not found in my sources; the hardware dimension should supply it.

### 6.2 Compute per audio-second for a 0.6B FastConformer

- An 8x-subsampled encoder runs at 12.5 frames/s, so linear-layer work ≈ 2 × 0.6e9 × 12.5 = **15 GOP per audio-second**. This ignores attention scores, depthwise conv and the higher-rate subsampling front-end.
- **Implied effective int8 throughput:**
  - RK3588 4x A76 at RTF 0.088: 15 / 0.088 ≈ 170 GOPS.
  - Pi 5 at RTF 0.115 (OHF): 15 / 0.115 ≈ 130 GOPS.
  - Both exceed the 2023 ggml Q8_0 bench (~88), consistent with ORT's int8 (SDOT) GEMMs being more efficient.
- **RK3588 → Pi 5 scaling** from whisper.cpp encode at the same commit:
  - 8a2bee6: 1206.23/782.52 = 1.54, 2862.56/1754.69 = 1.63, 9630.88/6226.10 = 1.55.
  - f96e1c5: 1049.00/853.56 = 1.23, 2362.92/1847.86 = 1.28, 8081.87/6289.17 = 1.29.
  - 54c978c: 1106.11/885.27 = 1.25, 2465.12/1888.93 = 1.31, 8342.25/6397.88 = 1.30.
  - So Pi 5 ≈ **1.23–1.63x** slower than RK3588S.
  - Parakeet v2 int8, 4 threads: 0.088 × 1.23 ≈ 0.108 up to 0.088 × 1.63 ≈ 0.143, which brackets the measured 0.115.
- **Pi 5 core vs x86 proxy core** (sherpa-onnx int8 Parakeet):
  - Pi 5 single thread ≈ 0.220 × (1.23–1.63) = 0.27–0.36 core-s per audio-s.
  - x86 proxy: 8.8–11.8 CPU-s/min = 0.147–0.197 core-s per audio-s.
  - Ratio: 0.27/0.197 = 1.37 to 0.36/0.147 = 2.45, so **a Pi 5 core is ~1.4–2.4x slower** (different audio; rough).

### 6.3 Estimate for Nemotron EN 0.6B on Pi 5 at 560 ms (low confidence; validate)

- **Cost:** x86 proxy INT4 ONNX = 0.375 core-s per audio-s. Times 1.37–2.45 gives **≈0.51–0.92 core-s per audio-s**, i.e. 13–23% of 4 cores.
- **Per 560 ms chunk:** 0.56 × (0.51–0.92) = 0.29–0.52 core-s. On 4 threads at an assumed 70% parallel efficiency (2.8 effective cores), wall time is 0.29/2.8 ≈ 0.10 s to 0.52/2.8 ≈ 0.19 s.
- **Word emission:** average ≈ half a chunk (0.28 s) + 0.10–0.19 s ≈ **0.38–0.47 s**. Worst case (word at chunk start) ≈ 0.56 + 0.10–0.19 ≈ **0.66–0.75 s**.
  - Cross-check: Picovoice measured 450 ms average word emission for Nemotron 3.5 at 560 ms on x86.
- **Caveats:**
  - INT4 `MatMulNBits` speed on ARM depends heavily on `accuracy_level`: 3–4.3x on a Pi 5 per the Fluid card.
  - The Cortex-A76 has dotprod but not i8mm, so the fastest ARM int8 paths for newer cores do not apply.
  - Streaming GEMMs with 7 rows are less efficient than offline GEMMs.

### 6.4 DRAM weight-streaming floor at batch 1 (the physics limit for small chunks)

- Each streaming step must read every encoder weight once. A 600M model does not fit in L2 (512 KB/core) or the 2 MB shared L3. Required read bandwidth = weight bytes / chunk duration:

| Weights | 80 ms | 160 ms | 320 ms | 560 ms | 1120 ms |
|---|---|---|---|---|---|
| Nemotron int8 encoder, 623 MB (sherpa-onnx) | 7.79 GB/s | 3.89 GB/s | 1.95 GB/s | 1.11 GB/s | 0.56 GB/s |
| Nemotron int4 k-quant, 0.67 GB total | 8.4 GB/s | 4.2 GB/s | — | 1.2 GB/s | — |
| ~114M FastConformer int8, ~0.1 GB (tarball-size proxy) | ~1.3 GB/s | — | — | — | — |
| Kyutai 1B, int8 (1 GB per 80 ms frame) | 12.5 GB/s | | | | |
| Kyutai 1B, int4 | 6.25 GB/s | | | | |
| Kyutai 2.6B, int4 | 16.25 GB/s | | | | |

- At 480 ms, the ~114M FastConformer needs ~0.21 GB/s.
- Kyutai also needs ~25 GOP/s of compute (2 × 1e9 × 12.5).
- **Compare:** Pi 5 measured memcpy is ~4.8–6.1 GB/s (1 thread), and MT (10 targets) plus TTS share the same DRAM. So:
  - A 0.6B encoder at 80 ms is bandwidth-infeasible.
  - At 160 ms it would take a large share of DRAM continuously.
  - At 560 ms it is comfortable.
  - For lower latency, shrink the model (~100M cache-aware) rather than the chunk.
- These conclusions depend on Pi 5 multi-thread read bandwidth, which is not in my sources.

### 6.5 Whisper's fixed-window cost

- Encode cost per call is fixed by the 30 s window (whisper.cpp, Pi 5, 4 threads): tiny.en 1.11 s, base.en 2.47 s, small.en 8.34 s.
- Any update policy that runs the encoder at least once per update therefore has a floor above 1.1 s even for tiny.en, before decode and before any LocalAgreement confirmation passes.
- Reduced-`audio_ctx` Whisper on a Pi 5: no published numbers found.

### 6.6 Thermal

- SEC '25 slides: "Active cooling is necessary for Raspberry Pi 5 to maintain high performance."
- The whisper.cpp Pi 5 run used the official active cooler.
- Sustained 4-core ASR + MT + TTS will need active cooling (design requirement).

---

## 7. Ranking for the device (English ASR stage)

1. **Primary: Nemotron Speech Streaming EN 0.6B at 560 ms**, sherpa-onnx int8 or INT4 ONNX with `accuracy_level=4`.
   - **For:** PnC, Open ASR 7.07, cache-aware (no recompute), local Svarah 11.69, and the highest-confidence export path.
   - **Expected (estimated) Pi 5 cost:** ~13–23% of the CPU, with average word emission ~0.4–0.5 s.
   - **Try 320 ms** (via Nemotron 3.5) or 160 ms only if bandwidth measurements allow.
2. **Challenger: parakeet-unified-en-0.6b streaming at 560 ms (6.52) or 240 ms (7.35).**
   - **For:** better WER at the same latency.
   - **Risk:** right-context recompute cost, and no Svarah data.
   - **Action:** A/B test against Nemotron on Svarah and on Pi 5 CPU cost.
3. **Low-compute / low-latency fallback: FastConformer hybrid large streaming 114M**, sherpa-onnx int8, 80 or 480 ms.
   - **For:** ~5x lighter, so the bandwidth floor is no longer an issue.
   - **Needs:** a punctuation and casing restoration model for MT segmentation.
   - **Unknown:** Indian-accent WER. NVIDIA Conformer-large CTC (120M) scored 14.6 on Svarah, which is an indicative sibling.
4. **Finalization / second pass: Parakeet TDT 0.6B v2 int8 offline on VAD segments** (0.30 s per 2.6 s on Pi 5), or parakeet-tdt_ctc-110m (RTF 0.12 on CM5). Never chunk them for streaming.
5. **Endpointing helper: parakeet_realtime_eou_120m** (EOU p50 160 ms on GPU harness), if sherpa-onnx's silence rules (1.2–2.4 s) are too slow.
6. **MIT alternative: Moonshine Small Streaming** (Pi 5 527 ms end-of-speech latency, pessimistic).
   - **Against:** weak punctuation (PER 45% in the old harness), possibly high re-decode CPU cost, and weak accented-speech (Common Voice) results.
   - **Action:** re-measure with moonshine-voice ≥0.1.6 before ruling it in or out.
7. **Reject for real time on Pi 5:** Whisper (all sizes; keep small.en as the offline quality reference), Kyutai STT (bandwidth, delay), Vosk (accuracy, accent), LibriSpeech-only Zipformers (41% WER on Svarah).
8. **Watch:** VoxNexus-ASR-en-24M (license; 0.96 s chunk), Kroko, Earlybird (predictive emission), and Picovoice Cheetah (commercial reference: 0.087 core-s per audio-s on Zen 3, PER 12.5%, AccessKey).

---

## 8. Open questions / what must be measured on real arm64 hardware

1. Pi 5 (or RK3588 A76-pinned) RTF and per-chunk latency for the sherpa-onnx Nemotron int8 exports (80/160/560/1120 ms), parakeet-unified streaming exports (240/560/1120 ms) and FastConformer 80/480 ms exports at 1/2/3/4 threads. None are published.
2. Pi 5 multi-thread DRAM read bandwidth while MT and TTS run, which sets the minimum chunk for a 0.6B model.
3. Whether our local INT4 Nemotron ONNX uses `MatMulNBits` with `accuracy_level=4`, and its speed on ARM vs the sherpa-onnx int8 export.
4. Which Nemotron checkpoint (Jan vs Mar 2026) is in our local ONNX vs the sherpa-onnx 2026-04-25 exports.
5. Svarah WER for parakeet-unified (streaming), FastConformer hybrid streaming, Moonshine streaming and Parakeet v2. Svarah is test-only; an NPTEL or other Indian-English fine-tune of a cache-aware model may be needed. A Zipformer fine-tune went from 41% to 21%.
6. Punctuation quality of Nemotron EN 0.6B for MT segmentation. Nemotron 3.5 PER is 24.9% vs Cheetah 12.5% (Picovoice), so a separate punctuator or pause-based segmentation may be needed.
7. Whether parakeet-unified's sherpa-onnx streaming graph recomputes right-context frames.
8. Moonshine streaming on Pi 5 after 0.1.2 / 0.1.6 (latency and CPU %).
9. Licensing: whether Picovoice AccessKey works offline, and terms for VoxNexus and Kroko (CC-BY-SA).
10. Provenance and quality of the sherpa-onnx `parakeet-tdt-0.6b-ultra` / `-redux` int8 exports (Nov 2026).

---

## 9. Items searched for and not found

- Raspberry Pi 4/5 RTF tables for sherpa-onnx streaming Zipformer EN 20M or 70M (only "real-time on Pi 4" claims and unnamed-host RTFs).
- Any Pi or A76 number for Nemotron (EN or 3.5), parakeet-unified, FastConformer hybrid streaming, Canary-180M-flash, Distil-Whisper, Kyutai STT, Vosk (Pi 5) or Cheetah (Pi).
- Kyutai STT WER values.
- Moonshine v1 Pi numbers.
- faster-whisper Pi 5 per-model RTF for tiny.en/base.en/small.en specifically (only phrase latencies, plus a CM5 table whose model size is unstated).
- A primary Open ASR Leaderboard per-dataset entry for Whisper small.en.

---

## 10. Sources (fetched 2026-12-16)

**Moonshine / Earlybird**
- Moonshine v1 paper: https://arxiv.org/abs/2410.15608 , https://arxiv.org/html/2410.15608v2
- Moonshine v2 paper: https://arxiv.org/abs/2602.12241 , https://arxiv.org/html/2602.12241v1
- Repo: https://github.com/moonshine-ai/moonshine
- Pi 5 table: https://moonshine-voice.readthedocs.io/en/latest/moonshine-vs-whisper/
- Benchmark methodology: https://moonshine-voice.readthedocs.io/en/latest/using/benchmarks/
- Changelog: https://raw.githubusercontent.com/moonshine-ai/moonshine/main/CHANGELOGS.md
- Docs:
  - https://raw.githubusercontent.com/moonshine-ai/moonshine/main/docs/models/accuracy.md
  - https://raw.githubusercontent.com/moonshine-ai/moonshine/main/docs/models/available-models.md
  - https://raw.githubusercontent.com/moonshine-ai/moonshine/main/docs/models/quantization.md
  - https://raw.githubusercontent.com/moonshine-ai/moonshine/main/docs/execution-providers.md
- micro: https://github.com/moonshine-ai/moonshine/blob/main/micro/README.md
- moonshine-v2 repo (placeholder table only): https://github.com/moonshine-ai/moonshine-v2
- Model card: https://huggingface.co/UsefulSensors/moonshine-streaming-tiny
- sherpa-onnx Moonshine:
  - https://k2-fsa.github.io/sherpa/onnx/moonshine/index.html
  - https://k2-fsa.github.io/sherpa/onnx/moonshine/models.html
  - https://k2-fsa.github.io/sherpa/onnx/moonshine/models-v2.html
- Earlybird: https://arxiv.org/abs/2611.14421 , https://huggingface.co/sahilmahendrakar/Earlybird-29M

**NVIDIA models and runtimes**
- https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
- https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
- https://huggingface.co/nvidia/parakeet-unified-en-0.6b
- https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2
- https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
- https://huggingface.co/nvidia/parakeet-tdt_ctc-110m
- https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi
- https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms
- https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1
- https://huggingface.co/nvidia/canary-180m-flash
- Microsoft on-device streaming paper (Nemotron quantization and CPU): https://arxiv.org/html/2604.14493v2
- NeMo-Speech.cpp: https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo-speech.cpp
- parakeet.cpp CPU benchmark: https://localai.io/blog/parakeet-cpp-asr-on-cpu/
- transcribe.cpp: https://github.com/handy-computer/transcribe.cpp

**sherpa-onnx**
- Nemotron streaming: https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html
- NeMo transducers incl. RK3588 Parakeet RTF: https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html
- Streaming Zipformer: https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html
- Small models: https://k2-fsa.github.io/sherpa/onnx/pretrained_models/small-online-models.html
- Whisper tiny.en Pi 4 RTF: https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html
- SenseVoice RK3588: https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html
- X-ASR: https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html
- RKNN: https://k2-fsa.github.io/sherpa/onnx/rknn/index.html
- sherpa-ncnn Zipformer: https://k2-fsa.github.io/sherpa/ncnn/pretrained_models/zipformer-transucer-models.html
- Release asset list: https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models (via https://api.github.com/repos/k2-fsa/sherpa-onnx/releases/tags/asr-models)

**Pi / ARM measurements**
- whisper.cpp benchmarks:
  - Pi 5: https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1791848356
  - Pi 5 vs Orange Pi 5: https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1792461133 , https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1793314281 , https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1793674257
  - Pi 4 vs Pi 5: https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1793517539
- CM5 Whisper/Parakeet: https://pamir-ai.hashnode.dev/benchmarking-whispers-speed-on-raspberry-pi-5-how-fast-can-it-get-on-a-cpu
- OHF Pi 5 command latencies: https://github.com/OHF-Voice/wyoming-faster-whisper
- MatMulNBits accuracy_level on Pi 5: https://huggingface.co/rhasspy/fluid-speech-pro-onnx-int8
- SEC '25 Whisper-on-Pi slides: https://botyue.github.io/docs_25/paper_slides/SEC25_RaspPi_slides.pdf
- Pi 5 tinymembench / HPL / power: https://github.com/geerlingguy/sbc-reviews/issues/21
- M5Stack AX8850 NPU on Pi 5 (SenseVoice): https://docs.m5stack.com/en/guide/ai_accelerator/llm-8850/m5_llm_8850_sherpa-onnx

**Picovoice**
- Benchmark repo: https://github.com/Picovoice/speech-to-text-benchmark
- Harness code: https://raw.githubusercontent.com/Picovoice/speech-to-text-benchmark/master/engine.py
- Requirements: https://raw.githubusercontent.com/Picovoice/speech-to-text-benchmark/master/requirements.txt
- https://picovoice.ai/docs/benchmark/real-time-transcription/
- https://picovoice.ai/docs/cheetah/

**Others**
- Kyutai: https://huggingface.co/kyutai/stt-1b-en_fr , https://github.com/kyutai-labs/delayed-streams-modeling
- Vosk: https://alphacephei.com/vosk/models
- Svarah: https://arxiv.org/abs/2305.15760
- Indian-English Zipformer (Svarah 41% → 21%): https://huggingface.co/Akshatkasera007/STT-streaming-zipformer-indian-en
- VoxNexus-ASR: https://arxiv.org/abs/2612.14803 , https://arxiv.org/html/2612.14803v1
- Kroko: https://huggingface.co/Banafo/Kroko-ASR
- Distil-Whisper small.en: https://huggingface.co/distil-whisper/distil-small.en
- Open ASR Leaderboard paper v4: https://arxiv.org/html/2510.06961v4
