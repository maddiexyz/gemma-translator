# asr_edge: adversarial fact-check

Verifier pass on the `asr_edge` research findings. Date of check: 2026-12-16.
Method: for each finding I went back to the primary source myself, using a fresh fetch of the model card, docs page, paper, GitHub README/source file, or release asset list. I did not rely on the researcher's notes for evidence. Numbers I computed myself are marked **(derived)** and show the arithmetic.

Status key: **verified** = independent primary support for the number/claim. **corrected** = the true value or meaning differs (see "Correction"). **refuted** = false. **unverifiable** = no independent support found.

Constraint hit during the check: the session-wide WebSearch budget ran out partway through. The GitHub REST API was also rate-limited from this IP for about 25 minutes. Every check below that needed a source was done with direct fetches of known URLs (WebFetch / curl of raw files).

---

## Summary table

| id | critical | status | one-line reason |
|---|---|---|---|
| nemotron-chunk-wer | yes | verified | All WER cells, att_context values, dates, licence and the "non-overlapping" sentence match the card. |
| nemotron-sherpa-int8-exports | yes | verified | Assets and file sizes match. The 320 ms Nemotron 3.5 export exists in the release, though the docs page omits it. GitHub shows "442 MB", which is MiB (about 463.5 MB decimal). |
| nemotron-int4-quant-wer | yes | corrected | Table exact. But the PyTorch 7.28 baseline is a **CUDA** run, and the authors say the 0.75 gap is likely **not** caused by the export (kernel differences). |
| parakeet-v2-rk3588-rtf | yes | verified | 0.220/0.142/0.118/0.088 with taskset on A76; encoder 622 MB. |
| pi5-parakeet-ohf-latency | yes | corrected | v2 = 0.30 s but v3 = 0.34 s. The README calls it a "3 s command" while the Fluid card says 2.6 s. Everything else matches. |
| ort-matmulnbits-accuracy-level4 | yes | verified | Card states every number. 267 encoder nodes; this is for 8-bit MatMulNBits. |
| pamir-cm5-table | yes | verified | All table cells match. Page metadata dates it 2025-05-15. Thread count is not stated, so 0.21 RTF is not a 4-thread number. |
| whispercpp-pi5-encode | yes | verified | Comment 1791848356 (nickovs, 2023-11-03) and the Pi4-vs-Pi5 table in 1793517539 match exactly. The source itself swaps base/base.en and small/small.en labels between its two comments. |
| moonshine-v2-pi5-latency | yes | verified | Table and measurement caveat match the docs. |
| moonshine-v2-specs-wer | yes | verified | Paper and docs match (Tiny avg 12.01 in the paper, 12.00 in the docs). |
| moonshine-cpu-cost-picovoice | yes | verified (caveat) | Values match. The harness computes "core-hours" from per-worker **wall-clock** time (10 workers in parallel), not measured CPU time. |
| punctuation-error-rates | yes | verified | Exact. |
| word-emission-latency | yes | corrected | Values exact, but for local engines the harness measures latency on the **audio clock**, so compute time is excluded. These are algorithmic latencies, not CPU latencies. |
| parakeet-unified-wer-latency | yes | verified | Values exact. The card adds a critical caveat: the streaming pipeline **recomputes the 5.6 s left context for every chunk** (see missed facts). |
| offline-models-chunked-collapse | yes | verified | Card row and paper Table 9 match. |
| fastconformer-hybrid-114m | yes | verified | Card and release assets match. |
| eou-120m | yes | verified | Card matches. The hardware for the EOU-latency test is not stated. The parakeet.cpp 3.80 RTFx figure is not explicitly tied to a model. |
| svarah-baselines | yes | verified | Exact (Table 1). |
| zipformer-librispeech-svarah-41 | yes | verified (caveat) | Card exact. The "Open VN" numbers are a macro over all Open VN English sets, **not Svarah**. |
| dram-weight-streaming-floor | yes | corrected | Arithmetic right, but the wrong denominator: memcpy is not read bandwidth. The Pi 5 sustained read is 13.78 GB/s (1T) and 10.5-10.7 GB/s (4T); official peak is 17 GB/s. |
| kyutai-infeasible | yes | corrected | Facts right, arithmetic right, comparison basis wrong. int8 1B is still excluded by bandwidth; int4 1B is not excluded by bandwidth alone. |
| nemotron-pi5-estimate | yes | corrected | A direct Pi 5 measurement now exists: RTF 0.34-0.36 at 560 ms (4 threads). That is about 0.19-0.20 s per chunk, at or above the top of the estimate. |
| sherpa-endpoint-defaults | no | verified | rule1 2.4 s, rule2 1.2 s, rule3 20 s. |
| sherpa-whisper-tiny-pi4 | no | verified | Pi 4 RTFs exact. |
| sensevoice-rk3588 | no | verified | A76/A55 RTFs exact. AX8850 0.105/7.152 = 0.015 (2 threads, axcl). |
| nemotron-3-5 | no | verified | Card and Picovoice values match. |
| parakeet-tdt-ctc-110m | no | verified | Card mean 7.49 (metadata); CM5 0.12 / 1,232 MB; tarball 99.5 MiB. |
| canary-180m-flash | no | verified | 182M, 17+4 layers, CC-BY-4.0, mean 7.12. |
| voxnexus-en-24m | no | verified | Paper matches. |
| moonshine-quantization-lessons | no | verified | Docs and changelog match. |
| faster-whisper-pi5 | no | verified | Moonshine table and OHF README match. |
| pi5-ggml-throughput-membw | no | corrected (minor) | tinymembench, HPL and memcpy verified. The ggml range leaves out a lower run in the cited comment 1792461133 (8a2bee6: Q8_0 62.7, F16 61.5 at 4096). |
| pi5-rk3588-scaling | no | verified | All encode times and ratios match. Caveat: different people, governors and commits. |

---

## Critical findings, detail

### nemotron-chunk-wer: VERIFIED
Source: https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
- 600M params, 24 encoder layers, "FastConformer-CacheAware-RNNT". NVIDIA Open Model License; the card says "This model is ready for commercial/non-commercial use."
- att_context [70,0]/[70,1]/[70,6]/[70,13] = 0.08/0.16/0.56/1.12 s.
- Card quote: "there are no overlapping computations; each processed frame is strictly non-overlapping."
- The WER table sits under the "ASR Performance (w/o PnC)" heading; both texts are normalized with whisper-normalizer 0.1.12. Avg WER is 8.43 (0.08 s) / 7.67 (0.16) / 7.07 (0.56) / 6.93 (1.12). LS clean/other: 2.80/6.01, 2.46/5.07, 2.32/4.84. AMI: 18.29 at 0.08 s, 11.73 at 1.12 s.
- Dates: updated checkpoint 2026-03-12 (HF release listed as 03/13/2026). The older 01/05/2026 checkpoint is on branch `nemotron-speech-streaming-jan2026`.
- Minor: the card metadata says VoxPopuli 7.970 at 1.12 s; the table says 7.91.
- Supported hardware on the card is NVIDIA GPUs only. The card makes no CPU or edge speed claim.

### nemotron-sherpa-int8-exports: VERIFIED
Sources: https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html ; https://github.com/k2-fsa/sherpa-onnx/releases/expanded_assets/asr-models
- Docs list the four EN tarballs `sherpa-onnx-nemotron-speech-streaming-en-0.6b-{80,160,560,1120}ms-int8-2026-04-25`. `ls -lh`: encoder.int8.onnx 623M, decoder 6.9M, joiner 1.7M. Nemotron 3.5 encoder.int8.onnx 627M, decoder 14M, joiner 9.1M.
- The docs list Nemotron 3.5 at 80/160/560/1120 only. The **release asset list does include** `sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11.tar.bz2` (uploaded 2026-07-09T03:38Z), so the 320 ms claim holds.
- Release sizes are shown as 442 MB for each EN tarball (uploaded 2026-04-25) and 453 MB for 3.5. GitHub uses binary units, so 442 MiB ≈ 463.5 MB decimal, consistent with "463.9 MB" **(derived: 442 × 1.048576 = 463.5)**.
- An older single export `...-en-0.6b-int8-2026-01-14` (447 MiB) also exists.
- RTF line: "Number of threads: 1, Elapsed seconds: 1.1, Audio duration (s): 6.6, RTF = 1.1/6.6 = 0.16". Hardware is not named. The `ls` output (owner "fangjun staff", '@' xattr flag) looks like macOS, but that is only an inference.

### nemotron-int4-quant-wer: CORRECTED
Source: https://arxiv.org/html/2604.14493v2 ("Pushing the Limits of On-Device Streaming ASR...", CoreAI, Microsoft, April 2026)
- Hardware: "AMD EPYC 7V12 64-Core Processor (AVX2, 2.45 GHz)", inference pinned to 32 cores, batch 1. Config (7,10,7) = 0.56 s.
- Table, exact: PyTorch 2.47 GB / 7.28 (**CUDA baseline**, no RTFx). ONNX FP32 2.47 / 8.03 / 6.73. int8 k-quant 1.28 / 8.01 / 7.25. int4-mixed 0.73 / 8.12 / 7.15. int4 k-quant 0.67 / 8.20 / 7.20. int4 w/ ConvInteger 0.67 / 10.14 / 8.00. int4 RTN 0.66 / 8.46 / 7.30.
- **Correction 1:** the 7.28 baseline is PyTorch on CUDA, not CPU.
- **Correction 2:** the paper reports the 0.75 absolute gap (8.03 vs 7.28), but the authors "suspect this discrepancy is not caused by the ONNX export itself" and attribute it to kernel implementation differences. The finding says "the ONNX export itself added about 0.75 WER", which reverses their attribution.
- ConvInteger: 10.14 vs 8.20 = +1.94 WER **(derived)**, so "about 2 WER" is right.
- Side observation, relevant to edge: on 32 EPYC cores at batch 1, every ONNX variant runs at only RTFx 6.7-8.0. Batch-1 streaming does not scale well with cores.

### parakeet-v2-rk3588-rtf: VERIFIED
Source: https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html
- "We use `taskset` below to test the RTF on Cortex A76." RTF 0.220 (1 thread, mask 0x80), 0.142 (2, 0xc0), 0.118 (3, 0xe0), 0.088 (4, 0xf0). 1-thread line: 1.639/7.435 = 0.220. Greedy search.
- encoder.int8.onnx 622M. The page gives no year (file timestamps say "May 6").
- Note: it is no longer "the closest published A76 data point". A direct Pi 5 streaming Nemotron measurement now exists (see missed facts).

### pi5-parakeet-ohf-latency: CORRECTED (minor)
Sources: https://github.com/OHF-Voice/wyoming-faster-whisper (raw README) ; https://huggingface.co/rhasspy/fluid-speech-pro-onnx-int8
- README table row "Raspberry Pi 5, 3 s command | 0.30 s → 0.33 s | 0.34 s → 0.35 s". The first pair is Parakeet **v2** → Fluid (English); the second is Parakeet **v3** → Fluid (13 languages).
- The Fluid card says "0.33 s against 0.30 s for a **2.6 s** English command" (sherpa-onnx), with "~1 GB peak".
- **Correction:** "Parakeet TDT v2/v3 int8: 0.30 s" should read **v2 0.30 s, v3 0.34 s**. The README calls the command 3 s and the card calls it 2.6 s, so RTF is about 0.10-0.115 **(derived: 0.30/3.0 = 0.10; 0.30/2.6 = 0.115)**.
- Verified as stated:
  - Parakeet v3 "answered a 3–5 s command in 0.4–0.6 s, against 3.5 s for tiny-int8".
  - Canary-1b-v2: "0.65 s rather than 0.36 s for a 3 s command", 1.8 GB memory vs 1.0 GB.
  - Qwen3-ASR 0.6B on Pi 5 (4 threads): 1.09-1.10 s for a 3.1 s command with no prompt or a cached prompt; 2.20 s for a 3.2 s command with a 50-name cached prompt (3.42 s uncached).
  - Fluid card: "4 threads, greedy decoding".

### ort-matmulnbits-accuracy-level4: VERIFIED
Source: https://huggingface.co/rhasspy/fluid-speech-pro-onnx-int8 (raw README)
- "Upstream's int8 files store weights as 8-bit `MatMulNBits` nodes without an `accuracy_level` attribute. ONNX Runtime then dequantizes the weights and multiplies in fp32 on every call. This repository sets `accuracy_level=4` on every `MatMulNBits` node (267 in the encoder, 3 in the joiner and in the combined decoder/joiner)". Every `.onnx.data` file is byte-identical.
- Measured "with wyoming-faster-whisper's benchmark set, 4 threads, greedy decoding":
  - Pi 5 onnx-asr, 3 s command: 1.65 s → 0.38 s.
  - Pi 5 onnx-asr, 9 s sentence: 3.3 → 1.09 s.
  - **x86 Ryzen 9 5950X sherpa-onnx, 2.6 s command: 0.51 → 0.15 s.**
  - WER 4.7% → 4.7% (964 commands, 13 languages); 12.2% → 12.3% at 0 dB noise.
- Ratios **(derived)**: 1.65/0.38 = 4.34x; 3.3/1.09 = 3.03x; x86 0.51/0.15 = 3.4x.
- Version requirement: "Requires ONNX Runtime 1.23 or newer for onnx-asr (1.22.0 fails on 8-bit MatMulNBits), or sherpa-onnx 1.13.5 or newer".
- Caveat: shown for **8-bit** MatMulNBits. The 4-bit (int4) case is plausible but was not measured here.

### pamir-cm5-table: VERIFIED (with caveats)
Source: https://pamir-ai.hashnode.dev/benchmarking-whispers-speed-on-raspberry-pi-5-how-fast-can-it-get-on-a-cpu (page JSON-LD: datePublished 2025-05-15, dateModified 2025-05-16)
- Hardware: "Distiller CM5 (Raspberry Pi CM5 compute module: 4 × Cortex-A76 @ 2.4 GHz, 8 GB LPDDR4, ≤ 10 W)". BCM2712 is not named on the page, though CM5 does use it. Dataset: "250 clips from Common Voice Delta 20.0 (validated split)".
- Rows, exact (WER / RTF / RAM / load):
  - sherpa-onnx Parakeet-TDT 0.11B: 4.19% / 0.12 / 1,232 MB / 9 s.
  - sherpa-onnx Parakeet-TDT-v2 int8 0.6B: 3.51% / 0.21 / 1,760 MB / 8 s.
  - Native NeMo Parakeet v2: 2.69% / 0.71 / 5,384 MB / 97 s.
  - sherpa-onnx Whisper base: 9.66% / 0.36 / 900 MB.
  - Whisper base-int8: 10.99% / 0.34 / 819 MB.
  - faster-whisper: 10.08% / 0.55 / 1,007 MB.
  - OpenVINO Whisper: 11.31% / 0.29 / 1,392 MB.
  - Vanilla Whisper: 11.48% / 1.48 / 761 MB.
- Caveat: the thread count is not stated. The 0.6B int8 RTF of 0.21 is about 2x the OHF 4-thread Pi 5 figure and almost equal to the RK3588 1-thread RTF (0.220). It should not be read as a 4-thread number. (This is an observation, not a sourced fact.)

### whispercpp-pi5-encode: VERIFIED
Sources: GitHub API copies of https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1791848356 and #issuecomment-1793517539 (both by `nickovs`).
- 1791848356 (created 2023-11-03T03:22Z): "Results for the new Raspberry Pi 5. Tests performed on a board with the active cooler." Kernel `6.1.0-rpi4-rpi-2712`. BCM2712 / Bookworm 12.2 / NEON / 4 threads / commit 54c978c. Encode / decode (ms):
  - tiny.en 1109.66 / 201.3 (tiny 1106.11 / 183.67).
  - base.en 2465.12 / 363.86.
  - small.en 8342.25 / 1119.25.
  - medium.en 26407.77 / 2893.55.

  All exact. Same comment: "memcpy: 4.64 GB/s (1 thread)". ggml 4096²: Q4_0 72.2, Q8_0 86.9, F16 86.8, F32 38.4 GFLOPS; F16 92.9 at 1024² and 93.1 at 2048².
- 1793517539 (2023-11-04): same commit, Pi 4 vs Pi 5. Quote: "Recompiling on the Pi5 raises the encode performance to between 4.74 and 6.54 times faster that on the Pi4, but the decode performance remains only about 2.8 times faster". Running the Pi 4 binary on the Pi 5 gives about 1.9-2.2x on encode.
- Source inconsistency (not the researcher's error): the second comment swaps labels relative to the first. It lists base.en as 2479.82/346.65 and small.en as 8308.3/963.24, which are the multilingual rows in the first comment. Encode differs by <0.6%; small decode differs by 963 vs 1119 ms.
- "Full 30 s window per call" is not stated in the comment. It is consistent with Moonshine's official docs: "Whisper always operates on a 30-second input window" (https://raw.githubusercontent.com/moonshine-ai/moonshine/main/docs/moonshine-vs-whisper.md).
- Age caveat: these are 2023 builds (commit 54c978c). Newer whisper.cpp ARM kernels may be faster. No newer Pi 5 bench was checked.

### moonshine-v2-pi5-latency: VERIFIED
Sources: https://raw.githubusercontent.com/moonshine-ai/moonshine/main/docs/moonshine-vs-whisper.md ; https://raw.githubusercontent.com/moonshine-ai/moonshine/main/docs/using/benchmarks.md ; https://raw.githubusercontent.com/moonshine-ai/moonshine/main/CHANGELOGS.md
- Table:

  | Model | MacBook Pro | Linux x86 | Pi 5 |
  |---|---|---|---|
  | Tiny Streaming | 18 | 69 | 237 ms |
  | Small Streaming | 38 | 165 | 527 ms |
  | Medium Streaming | 59 | 269 | 802 ms |
  | Whisper Tiny | – | – | 5,863 ms |
  | Whisper Small | – | – | 10,397 ms |
  | Whisper Large v3 | – | – | N/A |

  The table also has Pixel 10a (92/234/420) and iPad A16 (37/95/174) columns.
- Definition: "average time between when the library determines the user has stopped talking and the delivery of the final transcript". The test uses two_cities.wav, the Moonshine VAD segmenter, and "We're using faster-whisper for Whisper ... sticking with the CPU". Threads are not stated.
- Caveat quote: "The Linux x86 and Raspberry Pi 5 columns ... were last taken before the build-optimization fix described in the changelog". The changelog puts that fix in 0.1.2 (August 13th, 2026).
- Nuance: speculative decoding shipped in 0.1.1 (2026-08-06), **before** 0.1.2. Whether the Pi 5 column reflects it is unknown, not "likely not". The medium-decode fix (0.1.6) is certainly not reflected.

### moonshine-v2-specs-wer: VERIFIED
Sources: https://arxiv.org/html/2602.12241v1 ; https://raw.githubusercontent.com/moonshine-ai/moonshine/main/docs/models/accuracy.md ; https://raw.githubusercontent.com/moonshine-ai/moonshine/main/docs/models/available-models.md
- Paper (12 Feb 2026):
  - Window (16,4) for the first two and last two layers, (16,0) in between, 50 Hz.
  - Lookahead "4×20 ms = 80 ms". Conservative bound "16×20 ms = 320 ms".
  - Autoregressive RoPE decoder.
  - Params 33.57 / 123.36 / 244.93 M.
  - Open ASR avg 12.01 / 7.84 / 6.65. LS clean/other 4.49/12.09, 2.49/6.78, 2.08/5.00.
  - M3 latency 50 / 148 / 258 ms; compute load 8.03 / 17.97 / 28.95 %.
- Docs:
  - "Moonshine models are MIT by default, in every language and at every size".
  - Shipped 8-bit `.ort` LS-clean 4.83 / 2.61 / 2.17; the paper floats were measured in HF Transformers.
  - Docs round the Tiny average to 12.00.
- Inconsistency to note: changelog 0.1.6 quotes LS-clean "tiny 5.45→5.40, medium 2.59→2.58" for the republished models, which does not match accuracy.md (4.83/2.17). The two evaluation setups probably differ.
- Re-decode every 0.5 s: benchmarks.md says "`--transcription-interval` ... defaults to 0.5 seconds".

### moonshine-cpu-cost-picovoice: VERIFIED (caveat on method)
Sources: https://raw.githubusercontent.com/Picovoice/speech-to-text-benchmark/master/README.md ; .../engine.py ; .../requirements.txt ; .../benchmark.py
- README: "Core-Hour ... number of CPU hours required to process one hundred hours of audio". Measured "on an Ubuntu 22.04 machine with AMD CPU (AMD Ryzen 9 5900X (12) @ 3.70GHz), 64 GB of RAM ... using 10 cores simultaneously", over all of LibriSpeech test-clean.
- engine.py: `NUM_THREADS = 1` (OMP/MKL/ORT env vars, torch threads). `MoonshineStreamingEngine.DEFAULT_CHUNK_SIZE_MS = 100`. Cheetah uses `device="cpu:1"`. requirements.txt pins `moonshine-voice==0.0.49`. PyPI shows 0.0.49 was uploaded 2026-02-23, before 0.1.0 (2026-07-27), 0.1.1 speculative decoding, 0.1.2 build fix, and the per-channel model republish (models "published before 2026-07-30" were per-tensor).
- Values exact (core-hours / model size MB):
  - Moonshine streaming tiny 103.0 / 49, small 222.0 / 158, medium 336.0 / 290.
  - Nemotron 3.5 243.0 / 2210. Cheetah 8.7 / 34. Vosk small 11.7 / 68.
  - Peak memory: Moonshine 295 / 640 / 1085 MB; Nemotron 3.5 5060 MB.
- **Method caveat:** benchmark.py computes `rtf = sum(process_sec)/sum(audio_sec)`, where each engine's `process_sec` is **wall-clock** time inside the worker. This runs in 10 parallel worker processes. It is not measured CPU time. The moonshine-voice C++ library creates its own ORT session, so the env-var thread limit is not guaranteed to apply. If Moonshine used more than one thread, its real CPU cost is **higher** than stated.

### punctuation-error-rates: VERIFIED
Source: Picovoice README (as above). PER is for "." and "?" only.

| Engine | CV | FLEURS | VoxPopuli | Avg |
|---|---|---|---|---|
| Cheetah | 4.8 | 14.8 | 17.9 | 12.5 |
| Nemotron 3.5 | 20.5 | 26.7 | 27.6 | 24.9 |
| Moonshine Tiny | | | | 42.2 |
| Moonshine Small | | | | 45.1 |
| Moonshine Medium | | | | 44.6 |
| whisper.cpp tiny | | | | 53.7 |
| whisper.cpp base | | | | 54.1 |

### word-emission-latency: CORRECTED (meaning of the number)
Sources: Picovoice README ; engine.py
- Values exact. The test used "100 randomly selected files from the LibriSpeech test-clean dataset". Results (ms):
  - Amazon 290, Nemotron 3.5 450, Azure 520, Cheetah 560.
  - Moonshine medium 640, small 650, tiny 780.
  - Google 830, Vosk small 920, whisper.cpp tiny/base 1240, Vosk large 2000.
- Nemotron 3.5 runs via NeMo `EncDecRNNTBPEModelWithPrompt` on CPU at `DEFAULT_CHUNK_SIZE_MS = 560`, `LEFT_CONTEXT = 56`. whisper.cpp uses `DEFAULT_CHUNK_SIZE_MS = 3000`.
- **Correction:** for the local engines, `_measure_word_latency` stamps each emitted word with the **audio position**, not wall-clock time:
  - Nemotron: `input_end_samples / SAMPLE_RATE`.
  - Moonshine: `current_time += len(chunk)/sample_rate`.
  - Cheetah: `(i+1)*frame_length/SAMPLE_RATE`.
  - Audio is fed as fast as possible, with no real-time sleep.

  So these numbers are **algorithmic** latencies that **exclude compute time**, and "x86, 1 thread" does not affect them. Proof by contradiction: the same Nemotron 3.5 setup costs 243 core-hours/100 h, i.e. RTF 2.43 on one thread (slower than real time), so it could not achieve 450 ms in wall-clock time. Cloud engines are fed with `asyncio.sleep(chunk)`, so their numbers include network and compute.
- Effect on the design: on a Pi 5, per-chunk compute must be **added**. EdgeDecision measured RTF 0.34-0.36 at 560 ms on a Pi 5, about 0.19-0.20 s per chunk. Expected average emission for Nemotron 3.5 at 560 ms on a Pi 5 ≈ 0.45 + 0.19-0.20 ≈ **0.64-0.65 s** **(derived)**, not "0.45 s, leaving ~0.5 s".

### parakeet-unified-wer-latency: VERIFIED (values) + critical caveat
Sources: https://huggingface.co/nvidia/parakeet-unified-en-0.6b ; release assets list
- Card: release 04/07/2026, NVIDIA Open Model License, PnC. "Latency is defined as the sum of the chunk size (middle part) and the right context". Left context 5.6 s.
- Config rows (Left / Chunk / Right / Latency, s): 5.6/1.04/1.04/2.08; 5.6/0.56/0.56/1.12; 5.6/0.16/0.40/0.56; 5.6/0.08/0.24/0.32; 5.6/0.08/0.16/0.24; 5.6/0.08/0.08/0.16. The card has no config rows for 0.40 s and 0.08 s, although the WER table has those columns.
- "ASR Performance (w/o PnC)" table: offline 5.91, 2.08 s 6.14, 1.12 s 6.29, 0.56 s 6.52, 0.40 s 6.70, 0.32 s 6.92, 0.24 s 7.35, 0.16 s 8.44, 0.08 s 15.63.
- Nemotron row in the same table: offline 6.92, 2.08 s 7.46, 1.12 s 6.92, 0.56 s 7.09, 0.40 s 9.52, 0.32 s 7.64, 0.24 s 8.01, 0.16 s 7.84, 0.08 s 8.70. The 0.40 s value (9.52) is an odd outlier.
- Release assets `sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-{240,560,1120}ms` were uploaded 2026-05-12, 478 MiB each. The sherpa docs page only documents the non-streaming export.
- **Critical caveat the finding understates:** the card says "The current inference pipeline supports only buffered streaming (**left context is recomputed for each chunk**)", which "can be longer than cache-aware streaming". Encoder input per hop **(derived)**:
  - At 0.56 s latency: (5.6+0.16+0.40)/0.16 = **38.5x** the audio duration.
  - At 1.12 s latency: (5.6+0.56+0.56)/0.56 = **12x**.

  Compare the researcher's "up to 3.5x". Unless sherpa-onnx's streaming export implements true caching (not documented), parakeet-unified streaming is far more expensive than cache-aware Nemotron on a Pi 5.

### offline-models-chunked-collapse: VERIFIED
- parakeet-unified card row `nvidia/parakeet-tdt-0.6b-v2`: offline 6.04, 2.08 s 7.99, 1.12 s 22.83, 0.56 s 69.55, 0.40 s 95.12. The row is not explicitly labelled "chunked".
- Microsoft paper Table 9: Parakeet TDT-0.6B-v3, "12.83%" at 2.4 s (bf16, config 9.6-0.8-1.6), best "9.22%" at 10.4 s, offline 6.32%. The paper is internally inconsistent about the delay held fixed during its search.

### fastconformer-hybrid-114m: VERIFIED
Sources: https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi ; release assets
- About 114M params, CC-BY-4.0, cache-aware hybrid with RNNT and CTC heads (switchable).
- Table headers [70,13]-1040 ms, [70,6]-480 ms, [70,1]-80 ms, [70,0]-0. The card's inline note is inconsistent ([70,16]=480, [70,33]=1040). Latencies are worst case; "average latency ... would be half".
- LS-other greedy: RNNT 5.4/5.7/6.4/7.0; CTC 6.2/6.7/7.8/8.4. PnC is not stated.
- Release assets uploaded 2025-07-08:
  - transducer int8 98.1/101/99.1 MiB (80/480/1040 ms).
  - CTC int8 94.9/97.9/95.7 MiB.
  - fp32 412 (CTC) / 429 (transducer) MiB.
  - In decimal: about 99.5-105.9 MB int8 and about 432-450 MB fp32 **(derived, ×1.048576)**. Consistent with the finding.
- No Pi speed published (not found).

### eou-120m: VERIFIED (minor caveats)
Sources: https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1 ; https://localai.io/blog/parakeet-cpp-asr-on-cpu/
- 120M params, 17 layers, cache-aware FastConformer-RNNT, NVIDIA Open Model License, [70,1], "80ms~160 ms". The card says it "does not output punctuation or capitalization" and emits `<EOU>`.
- EOU latency p50 160 / p90 280 / p95 320 ms, on TTS DialogStudio audio with 3 s of silence appended. **The hardware for this test is not stated**; "on GPU" is inferred from the card's general test hardware list (V100/A100/A6000).
- WER at 160 ms: avg 9.30, LS 3.61/7.79, AMI 15.62.
- LocalAI (5 June 2026, "20-core x86 host with 8 threads"): "The streaming path measures at RTFx 3.80 on a 7.43 second clip." The article does not name the model for this figure; it appears in the rt-eou section. Offline rt-eou-120m RTFx f32 70.6.

### svarah-baselines: VERIFIED
Source: https://arxiv.org/html/2305.15760v1 (Table 1)
- WER: Whisper base (74M) 13.6, medium (769M) 8.3, large (1550M) 7.2; Conformer-large CTC (120M) 14.6; wav2vec2-large 24.9; HuBERT-large 25.6; WavLM-large 33.7; Data2Vec-large 24.5; Azure US/IN 20.9/21.3; Google US/IN 30.0/20.7.
- 9.6 h, 117 speakers, "65 districts" (19 states in the Intro/Fig. 1, 17 in Sec. 3; the abstract says "65 geographic locations"). Submitted 25 May 2023.

### zipformer-librispeech-svarah-41: VERIFIED (caveat)
Sources: https://huggingface.co/Akshatkasera007/STT-streaming-zipformer-indian-en ; https://arxiv.org/html/2612.14803v1
- Card:
  - Base Zipformer-2023-05-17 (66M) 41.03%.
  - icefall greedy chunk-64 20.73% (chunk-32 24.01%, averaged 21.70%).
  - sherpa-onnx int8 greedy 27.96%; fp32 modified_beam 26.90%.
  - RTF int8 0.035 / fp32 0.183 on an "Intel Xeon CPU, 4 threads".
  - 277.4 h NPTEL. Chunk 64 frames (640 ms), left 256 frames (2.56 s).
- **Caveat:** VoxNexus Table 6 numbers (Zipformer-20M 47.11% at 0.32 s chunk; Vosk small en-us 0.15 38.43% at 0.20 s) are **Open VN English macro WER over all components**, not Svarah. The paper gives Svarah only inside a group-level accent score.

### dram-weight-streaming-floor: CORRECTED
- Arithmetic re-checked **(derived)**: 623 MB / 0.08 s = 7.79 GB/s; /0.16 = 3.89; /0.32 = 1.95; /0.56 = 1.11; /1.12 = 0.556. int4 0.67 GB / 0.08 = 8.38; /0.56 = 1.20. 0.1 GB / 0.08 = 1.25. All correct.
- Cache premise verified: Raspberry Pi docs say "512 kB L2 per core, 2 MB shared L3" (https://www.raspberrypi.com/documentation/computers/processors.html).
- **Wrong comparison basis.** tinymembench "memcpy" (4.8-6.1 GB/s, single-thread, https://github.com/geerlingguy/sbc-reviews/issues/21) counts the bytes copied, so DRAM traffic is about 2x that. It is not the read bandwidth that weight streaming needs. Measured Pi 5 **read** bandwidth (Arm Learning Path, `llama-roofline membw`, "Raspberry Pi 5 Model B Rev 1.0 (4 logical cores, 2.1 GB RAM)", capture dir dated 20261003; https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/):

  | Threads | sum | max | dot | copy |
  |---|---|---|---|---|
  | 1 | 13.7 | 13.8 | 12.2 | 10.3 GB/s |
  | 4 | 10.5 | 10.7 | 8.8 | 6.5 GB/s |

  "sustained read ceiling: 13.78 GB/s (max kernel @ 1 threads, 263 MB working set)". Official: "A 32-bit LPDDR4X memory interface ... up to 17 GB/s of memory bandwidth".
- Corrected floor: 80 ms int8 (7.79 GB/s) uses about 57% (1T) to 74% (4T) of the measured read ceiling **(derived: 7.79/13.78 = 0.57; 7.79/10.5 = 0.74)**. That is **not** physically impossible by DRAM bandwidth alone. 560 ms (1.11 GB/s) uses about 8-11%.
- The real floor is measured, not physical. EdgeDecision on a Pi 5 (Nemotron 3.5 int8, sherpa-onnx, 4 threads) measured RTF about 1.8 at 80 ms, 0.9-1.0 at 160 ms, 0.34-0.36 at 560 ms and 0.18-0.22 at 1120 ms. That is a near-constant per-call cost **(derived)**: 1.8×0.08 = 0.144 s; 0.9-1.0×0.16 = 0.144-0.16 s; 0.34-0.36×0.56 = 0.19-0.20 s; 0.18-0.22×1.12 = 0.20-0.25 s. The implied effective weight streaming is about 623 MB/0.144 s ≈ 4.3 GB/s, roughly 1/3 of the read ceiling.
- The conclusion ("smaller chunks of a 0.6B model are infeasible; use a smaller model") stands, but the limit is today's kernel efficiency (about 2-3x off DRAM), not DRAM physics.

### kyutai-infeasible: CORRECTED (comparison basis)
Sources: https://huggingface.co/kyutai/stt-1b-en_fr ; https://github.com/kyutai-labs/delayed-streams-modeling
- Facts verified:
  - About 1B params, Transformer over Mimi tokens at 12.5 Hz, 32 tokens per frame.
  - 0.5 s delay plus semantic VAD, PnC, CC-BY-4.0. stt-2.6b-en has a 2.5 s delay.
  - Runtimes: PyTorch (moshi ≥0.2.6), Rust server (CUDA; "L40S ... batch size of 64 ... 3x real-time"), stt-rs (CUDA), MLX ("tested to work fine on an iPhone 16 Pro").
  - No CPU speed or WER on the card or repo (not found).
- Arithmetic correct **(derived)**: 1 GB × 12.5 = 12.5 GB/s; int4 6.25 GB/s; 2 × 1e9 × 12.5 = 25 GOP/s; 2.6B int4 1.3 GB × 12.5 = 16.25 GB/s.
- **Correction:** compare against the Pi 5 read ceiling (10.5-13.8 GB/s), not memcpy:
  - int8 1B (12.5 GB/s) exceeds the 4-thread ceiling, so it is excluded.
  - **int4 1B (6.25 GB/s) is about 45-60% of the ceiling, so bandwidth alone does not exclude it.** It is still impractical: no int4 CPU/ARM runtime was found, it would starve MT/TTS, and EdgeDecision shows real kernels reach only about 1/3 of the ceiling.
  - 2.6B is excluded by the 2.5 s delay regardless.
  - Embedding tables are looked up, not streamed, so per-step bytes are somewhat below the full parameter count.

### nemotron-pi5-estimate: CORRECTED (superseded by measurement)
- Arithmetic re-checked **(derived)**: 0.220×1.23 = 0.271, ×1.63 = 0.359; 0.271/0.197 = 1.38, 0.359/0.147 = 2.44; 0.375×1.37 = 0.514, ×2.45 = 0.919; ×0.56 s = 0.29-0.51 core-s per chunk; /(4×0.7) = 0.10-0.18 s. All correct.
- **Direct Pi 5 measurement:** EdgeDecision technical report 1.0 (Oct 2026), https://github.com/lucapgt/edgedecision , https://raw.githubusercontent.com/lucapgt/edgedecision/main/docs/PAPER.md
  - Setup: Nemotron 3.5 ASR Streaming 0.6B, "ONNX INT8 (sherpa-onnx 1.13.8), greedy decoding on CPU".
  - "With 560 ms blocks the real-time factor (RTF) on the Pi 5 is about 0.34–0.36". Per chunk that is about 0.19-0.20 s **(derived: 0.34×0.56 = 0.19; 0.36×0.56 = 0.20)**, at or just above the top of the estimate's 0.10-0.19 s.
  - Finalisation over 50 real commands (560 ms, 4 threads): median 276 ms, 90% under 519 ms. Memory 1.40 GB.
  - Session date 4 Oct 2026, Pi 5 16 GB.
- Emission estimate: use the measured 0.45 s algorithmic emission (Picovoice, audio clock, same model at 560 ms) rather than 0.28 s for half a chunk. Expected average emission on a Pi 5 ≈ 0.64-0.65 s **(derived)**, not 0.38-0.47 s.
- CPU headroom: "75-85% of CPU left" is unconfirmed. RTF 0.34-0.36 with 4 threads is wall time. If all 4 threads were busy, CPU use could reach about 1.4 core-s per audio-s **(derived)**. The report's 12-minute average (0.22 of 4 cores) includes idle time, so it does not bound load during continuous speech.
- Caveat: the measurement is Nemotron 3.5 (multilingual, prompt-conditioned; decoder 14M + joiner 9.1M), not the EN model. Encoder sizes are nearly identical (627 vs 623 MB) and the "encoder takes about 90% of the time", so the numbers should transfer to EN within a few percent (inference).

---

## Non-critical findings checked
- **sherpa-endpoint-defaults: VERIFIED.** nemotron-streaming docs: rule1 min_trailing_silence=2.4, rule2 (must_contain_nonsilence=True) 1.2, rule3 min_utterance_length=20.
- **sherpa-whisper-tiny-pi4: VERIFIED.** https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html : Pi 4 Model B; fp32 0.685/0.559/0.526/0.520; int8 0.547/0.431/0.398/0.386; 1.wav = 16.715 s.
- **sensevoice-rk3588: VERIFIED.** https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html : int8 2024-07-17; A76 0.099/0.065/0.049/0.049; A55 0.436/0.260/0.208/0.175. https://docs.m5stack.com/en/guide/ai_accelerator/llm-8850/m5_llm_8850_sherpa-onnx : provider axcl, 2 threads, "0.105 / 7.152 = 0.015"; Obama.wav with VAD 0.018.
- **nemotron-3-5: VERIFIED.** https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b : 06/04/2026, OpenMDW-1.1, 40 locales, 24 layers, PnC, chunks 80/160/320/560/1120, left 56. FLEURS EN LangID/auto: 9.43/9.72, 8.88/9.34, 8.27/8.84, 7.99/8.80, 7.91/8.84. Picovoice: LS 3.4/7.8, CV 15.0, PER 24.9, emission 450, model 2210 MB, peak 5060 MB.
- **parakeet-tdt-ctc-110m: VERIFIED.** https://huggingface.co/nvidia/parakeet-tdt_ctc-110m : "around 114M", CC-BY-4.0, PnC, 20 min. AMI 15.88 (15.89 in metadata), E22 12.42, Giga 10.52, LS 2.4/5.2, SPGI 2.54, TED 4.16, VoxP 6.91, mean 7.49 (metadata). int8 tarball 99.5 MiB ≈ 104.3 MB, uploaded 2025-07-08.
- **canary-180m-flash: VERIFIED.** https://huggingface.co/nvidia/canary-180m-flash : 182M, 17 encoder + 4 decoder layers, CC-BY-4.0, <40 s, PnC optional. WER 14.86/13.33/10.51/1.87/3.83/2.26/3.98/6.35, mean 7.12. int8 tarball 147 MiB ≈ 154 MB.
- **voxnexus-en-24m: VERIFIED.** arXiv 2612.14803 (09 Dec 2026):
  - 24M, Zipformer + stateless predictor + RNN-T; 0.96 s chunk with 3.84 s left context (sweep 0.32-1.28 s); INT8 26.0 MiB.
  - Community License 1.0 (free research/non-commercial; free commercial registration).
  - 9.00 streaming / 8.03 offline; Monsoon en-IN 5.50 / 4.52.
  - RTF iPhone 16 Pro 0.0182, Pixel 8 0.1193, TECNO POP 7 (2 GB) 0.4678; first word 1.16 s on iPhone 16 Pro.
- **moonshine-quantization-lessons: VERIFIED.**
  - quantization.md: per-tensor to per-channel 7.57→4.83, 3.03→2.61, 2.37→2.17, +0.5% size; front-end convolutions kept "in at least B16 float".
  - CHANGELOGS 0.1.6: untie the decoder output projection, "Cuts medium decode time by about 20%".
  - execution-providers.md: "Moonshine runs its models on ONNX Runtime's CPU execution provider on every platform"; CoreML partitioning measured at <7 nodes per partition.
- **faster-whisper-pi5: VERIFIED.** Moonshine table: Tiny 5,863 / Small 10,397 / Large v3 N/A. OHF: tiny-int8 3.5 s for 3-5 s commands. Additional: EdgeDecision measured faster-whisper small (INT8) at about 4.8-5.0 s for a short command on a Pi 5.
- **pi5-ggml-throughput-membw: tinymembench/HPL VERIFIED.** geerlingguy issue #21: memcpy 4805.4 (8 GB, 2023-09-28), 6108.1 (2024-12-02), 6139.6 (edit), 5719.3-6047.7 (16 GB, Jan 2025) MB/s; memset 9359.8-13943.8 MB/s; 64 MiB latency 103.5-118.7 ns; HPL 30.249 Gflops at 13.8 W, 37.888 at 13.8 W, 36.737 at 12.0 W. tinymembench is single-threaded; the issue has no multi-threaded bandwidth result.
  - ggml (whisper.cpp #89), 4 threads:
    - nickovs 54c978c: Q8_0 86.9, F16 86.8, Q4_0 72.2, F32 38.4 GFLOPS at 4096²; memcpy 4.64 GB/s.
    - StuartIanNaylor f96e1c5, performance governor, Pi 5 4 GB: Q8_0 88.4, F16 86.7, Q4_0 72.6, F32 39.7; memcpy 6.03 GB/s.
  - **Minor correction:** the same researcher-cited comment 1792461133 also has a Pi 5 "5gb" run at commit 8a2bee6 with Q8_0 62.7, F16 61.5, Q4_0 66.8, F32 29.1 at 4096² and memcpy 5.32 GB/s. The full range across the cited comments is therefore Q8_0 62.7-88.4 GFLOPS.
- **pi5-rk3588-scaling: VERIFIED.** Comments 1792461133, 1793314281, 1793674257 (StuartIanNaylor, 2023-11-03..05), all 4 threads. Encode tiny/base/small (ms):

  | Commit | Pi 5 | Orange Pi 5 (RK3588S) |
  |---|---|---|
  | 8a2bee6 | 1206.23 / 2862.56 / 9630.88 | 782.52 / 1754.69 / 6226.10 |
  | f96e1c5 (perf governor) | 1049.00 / 2362.92 / 8081.87 | 853.56 / 1847.86 / 6289.17 |
  | 54c978c | (nickovs) 1106.11 / 2465-2480 / 8308-8342 | 885.27 / 1888.93 / 6397.88 |

  Ratios **(derived)**: 1.54/1.63/1.55; 1.23/1.28/1.29; 1.25/1.31/1.30. Opi5 memcpy 10.50-11.18 GB/s vs Pi 5 4.64-6.03 GB/s (1 thread), i.e. about 2x. 0.088 × 1.23-1.63 = 0.108-0.143 **(derived)**. Caveat: the boards, governors and builders differ between rows, so the scaling factor is approximate.

---

## Decision-critical facts the researcher missed

1. **A direct Raspberry Pi 5 measurement of the 0.6B cache-aware model exists.** EdgeDecision / EdgeSTT, technical report 1.0, Oct 2026.
   - Setup: Nemotron 3.5 ASR Streaming 0.6B, ONNX INT8 via sherpa-onnx 1.13.8, greedy, CPU, 4 threads.
   - RTF by chunk: about **1.8 at 80 ms**, **0.9-1.0 at 160 ms**, **0.34-0.36 at 560 ms**, 0.18-0.22 at 1120 ms.
   - So 80 ms cannot run in real time on a Pi 5, and 160 ms leaves no headroom.
   - The per-call cost is roughly constant at about 0.14-0.25 s **(derived)**.
   - Sources: https://raw.githubusercontent.com/lucapgt/edgedecision/main/docs/PAPER.md (section 6.1, Table 3) ; https://github.com/lucapgt/edgedecision
2. **Measured Pi 5 finalisation latency and memory.** Same report, Table 18: a Pi 5 16 GB session on 4 Oct 2026 with 50 real commands, 560 ms blocks, 4 threads.
   - End of speech → final text: median **276 ms**, 90% under **519 ms**. There are two modes, about 250 and about 510 ms, depending on whether 1 or 2 blocks remain.
   - EdgeSTT memory **1.40 GB**. The 12-minute average CPU was 0.22 of 4 cores, but that includes idle time.
   - The server pads silence until the processed blocks cover all audio + 0.3 s + about 0.1 s of right context ("deterministic flush"); without it the last word was lost in 2 of 18 cases.
3. **parakeet-unified streaming recomputes its 5.6 s left context on every chunk.** Card quote: "The current inference pipeline supports only buffered streaming (left context is recomputed for each chunk)".
   - Encoder input per hop **(derived)**: (5.6+0.16+0.40)/0.16 = 38.5x the audio at 0.56 s latency; (5.6+0.56+0.56)/0.56 = 12x at 1.12 s.
   - Compare the researcher's "up to 3.5x". On a Pi 5 this makes it far costlier than cache-aware Nemotron at the same latency, unless sherpa-onnx's streaming export caches state (undocumented).
   - Source: https://huggingface.co/nvidia/parakeet-unified-en-0.6b
4. **Pi 5 sustained read bandwidth (the right denominator for weight streaming).**
   - 13.78 GB/s at 1 thread (max kernel, 263 MB working set); 10.5-10.7 GB/s at 4 threads (sum/max); copy 6.5-10.3 GB/s. Measured on a "Raspberry Pi 5 Model B Rev 1.0 (4 logical cores, 2.1 GB RAM)", capture dated 2026-10-03.
   - Official BCM2712 spec: "A 32-bit LPDDR4X memory interface ... up to 17 GB/s".
   - Sources: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/ ; https://www.raspberrypi.com/documentation/computers/processors.html
5. **Picovoice word-emission latencies for local engines are on the audio clock.**
   - The harness stamps words with the audio position (`input_end_samples/SAMPLE_RATE`, `current_time += len(chunk)/sr`, Cheetah frame end) and feeds audio as fast as possible.
   - So Nemotron 450 ms, Moonshine 640-780 ms and Cheetah 560 ms are algorithmic latencies, with compute **excluded**.
   - On a Pi 5, add per-chunk compute: about 0.19-0.20 s for Nemotron at 560 ms, giving an average emission of about 0.64-0.65 s **(derived)**.
   - Source: https://raw.githubusercontent.com/Picovoice/speech-to-text-benchmark/master/engine.py
6. **The Pi 5 CPU exposes dot-product but not i8mm/BF16/SVE.**
   - `/proc/cpuinfo` Features: "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp" (CPU part 0xd0b = Cortex-A76).
   - Int8/int4 GEMM kernels on the Pi are limited to SDOT/UDOT paths. i8mm (SMMLA) kernels, e.g. some KleidiAI/llama.cpp repacks, do not apply.
   - Source: https://www.t2linux.com/hardware/board/Raspberry/Pi5/
7. **ORT `accuracy_level=4` prerequisites and x86 effect.**
   - Fluid card: "Requires ONNX Runtime 1.23 or newer for onnx-asr (1.22.0 fails on 8-bit MatMulNBits), or sherpa-onnx 1.13.5 or newer".
   - The same change sped up x86 sherpa-onnx (Ryzen 9 5950X, 2.6 s command) from 0.51 to 0.15 s. Our x86 proxy CPU-s numbers may therefore also depend on this attribute.
   - Source: https://huggingface.co/rhasspy/fluid-speech-pro-onnx-int8
8. **Profiling and alternatives on the Pi 5 (same EdgeDecision report).**
   - "the encoder takes about 90% of the time: replacing the RNN-T decoder with a CTC head would save only 4–6%".
   - Omnilingual ASR 300M (CTC) ran at RTF about 0.23 on the Pi but was rejected for accuracy.
   - faster-whisper small (INT8) took about 4.8-5.0 s per short command.
   - Source: https://raw.githubusercontent.com/lucapgt/edgedecision/main/docs/PAPER.md

Not found (search budget exhausted before these could be pursued): any published Pi 5 speech-to-text latency on the Raspberry Pi AI HAT+ 2. The launch post (2026-01-15, $130, Hailo-10H "40 TOPS (INT4)" vendor peak, 8 GB on-board RAM) gives no ASR numbers: https://www.raspberrypi.com/news/introducing-the-raspberry-pi-ai-hat-plus-2-generative-ai-on-raspberry-pi-5/

---

## All sources consulted (fetched directly)
- https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
- https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
- https://huggingface.co/nvidia/parakeet-unified-en-0.6b
- https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi
- https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1
- https://huggingface.co/nvidia/parakeet-tdt_ctc-110m
- https://huggingface.co/nvidia/canary-180m-flash
- https://huggingface.co/kyutai/stt-1b-en_fr
- https://github.com/kyutai-labs/delayed-streams-modeling
- https://huggingface.co/rhasspy/fluid-speech-pro-onnx-int8 (raw README)
- https://raw.githubusercontent.com/OHF-Voice/wyoming-faster-whisper/master/README.md
- https://huggingface.co/Akshatkasera007/STT-streaming-zipformer-indian-en
- https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html
- https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html
- https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html
- https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html
- https://github.com/k2-fsa/sherpa-onnx/releases/expanded_assets/asr-models (HTML parsed for names, sizes and upload dates)
- https://arxiv.org/html/2604.14493v2
- https://arxiv.org/html/2602.12241v1
- https://arxiv.org/abs/2305.15760 and https://arxiv.org/html/2305.15760v1
- https://arxiv.org/html/2612.14803v1
- https://raw.githubusercontent.com/moonshine-ai/moonshine/main/{CHANGELOGS.md, docs/moonshine-vs-whisper.md, docs/using/benchmarks.md, docs/models/accuracy.md, docs/models/available-models.md, docs/models/quantization.md, docs/execution-providers.md}
- https://moonshine-voice.readthedocs.io/en/latest/moonshine-vs-whisper/ ; https://moonshine-voice.readthedocs.io/en/latest/using/benchmarks/
- https://pypi.org/pypi/moonshine-voice/json (release dates: 0.0.49 = 2026-02-23; 0.1.0 = 2026-07-27; 0.1.1 = 2026-08-07; 0.1.2 = 2026-08-13; 0.1.6 = 2026-11-06)
- https://raw.githubusercontent.com/Picovoice/speech-to-text-benchmark/master/{README.md, engine.py, benchmark.py, requirements.txt}
- https://pamir-ai.hashnode.dev/benchmarking-whispers-speed-on-raspberry-pi-5-how-fast-can-it-get-on-a-cpu (JSON-LD datePublished 2025-05-15)
- GitHub API: whisper.cpp issue #89 comments 1791848356, 1793517539, 1792461133, 1793314281, 1793674257
- https://github.com/geerlingguy/sbc-reviews/issues/21
- https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/
- https://www.raspberrypi.com/documentation/computers/processors.html
- https://www.t2linux.com/hardware/board/Raspberry/Pi5/
- https://localai.io/blog/parakeet-cpp-asr-on-cpu/
- https://docs.m5stack.com/en/guide/ai_accelerator/llm-8850/m5_llm_8850_sherpa-onnx
- https://github.com/lucapgt/edgedecision ; https://raw.githubusercontent.com/lucapgt/edgedecision/main/docs/PAPER.md
- https://www.raspberrypi.com/news/introducing-the-raspberry-pi-ai-hat-plus-2-generative-ai-on-raspberry-pi-5/
