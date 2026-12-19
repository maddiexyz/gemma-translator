# Inference-speed tricks for 4x Cortex-A76 (Raspberry Pi 5): streaming ASR + 10-target MT + 10 VITS voices

Research date: 2026-12-16. Scope: kernels/runtimes, model-level MT tricks, systems tuning, roofline physics.
Every speed number below states board, threads, model variant and source date where the source gives them.
Numbers computed here are marked **[derived]** and show the arithmetic. "Not found" means the agent did not
find a primary source. The shared web-search budget ran out partway through, so some "not found" items may exist.

---

## 0. TL;DR (the physics in five lines)

1. **Pi 5 decode is bandwidth-bound, and the ceiling is measured.** On a Pi 5, sustained single-thread read
   bandwidth is **13.78 GB/s**. With 4 threads it **drops to 10.5 GB/s**. llama.cpp decode speed fits
   `tok/s = 11.82 GB/s / bytes-per-token` with R^2 = 0.9996, and decode is fastest at **2 threads**
   (Arm Learning Path, Pi 5 2 GB, updated 17 Nov 2026).
2. **[derived] Each NLLB-200-distilled-600M decoder step reads 438.5 M weights.** That is 176.2 M of decoder
   layers plus **262.4 M of output projection (60 %)**. At int8 that is **≥ 37.1 ms per step** at 11.82 GB/s,
   so a 20-token output takes **≥ 0.74 s** for decode alone. No kernel trick can beat this floor. Only fewer
   bytes per step helps: a trimmed vocabulary, int4 weights, a smaller or shallower decoder, or a distilled student.
3. **[derived] Ten target languages cost about the same as one if they share a step.** Batch them as 10 rows of
   one decoder pass (NLLB's encoder does not depend on the target language). At batch 10 the int8 compute is
   8.77 GOP per step, which is 14.3 ms at the 614 GOPS int8 peak. That is below the 37 ms bandwidth floor, so
   the extra rows are almost free. Encode once: running the same source 10 times (what a plain
   CTranslate2 `translate_batch` does) costs 10x the encoder FLOPs.
4. **Only DotProd kernels apply on A76.** The A76 has DotProd and FP16 but **no i8mm, SVE, BF16 or SME**.
   Every SMMLA/i8mm, SVE and SME2 "speedup" in recent release notes (KleidiAI-in-ORT, SVE i8mm QGEMM,
   ExecuTorch +20 %) does nothing on a Pi 5. What does apply: SDOT QGEMM (ORT MLAS, Ruy in CTranslate2,
   XNNPACK neondot), llama.cpp Q4_0→4x4 repacking, and KleidiAI `*_neon_dotprod` micro-kernels.
5. **[derived] Distilled tiny students take MT off the critical path.** A Bergamot-style student (15.7 M params,
   17 MB int8) reads about 1.1 MB per decoder step with a lexical shortlist, so it can stay in cache. Ten such
   students together come to about 1 ms per step. The trade-off is quality and language coverage, not speed.
   TTS (10 VITS voices, compute-bound, no cross-model batching) then becomes the next bottleneck.

---

## 1. Hardware facts: Pi 5 / BCM2712 / Cortex-A76

| Fact | Value | Source |
|---|---|---|
| CPU | Broadcom BCM2712, 4x Cortex-A76 @ 2.4 GHz, 512 KB L2 per core, 2 MB shared L3 | RPi product page |
| RAM | LPDDR4X-4267, sizes 1/2/4/8/16 GB, on a 32-bit interface | RPi product page; Arm LP "how decode uses memory" |
| ISA flags (`/proc/cpuinfo`) | `fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp`. `asimddp` = DotProd, `fphp/asimdhp` = FP16 arithmetic. "The Pi 5 doesn't have i8mm or sve" | Arm LP setup page |
| llama.cpp auto flags on Pi 5 | `-mcpu=cortex-a76+crypto+dotprod+noi8mm+nosve` | Arm LP setup page |
| Per-instruction throughput (Neoverse N1 SOG, Issue 4.0; N1 is listed as the A76 variant) | SDOT/UDOT: latency 2, **throughput 2/cycle**. FMLA (ASIMD FP multiply-accumulate): latency 4(2), **throughput 2/cycle** | Arm Neoverse N1 Software Optimization Guide; Wikipedia A76 infobox lists N1 as a variant. The A76 SOG PDF (PJDOC-466751330-7215) could not be retrieved (404) |
| Default governor | `ondemand` | RPi docs, frequency management |
| Thermal | progressive Arm throttling between 80 °C and 85 °C. Overclock is disabled at runtime at `temp_limit` (85 °C default). Active Cooler fan: 30 % at 50 °C … 100 % at 75 °C | RPi docs |
| Kernel | `kernel_2712.img` (bcm2712_defconfig) uses **16K pages** and is loaded in preference to `kernel8.img` (4K pages) | RPi kernel docs |

### 1.1 Peak compute **[derived]**
- int8 (SDOT, 128-bit, 16 MAC per instruction, 2 per cycle): 2 × 16 × 2 ops × 2.4 GHz = **153.6 GOPS/core, 614.4 GOPS for 4 cores**.
- fp32 (FMLA 4 lanes, 2 per cycle): 2 × 4 × 2 × 2.4 GHz = **38.4 GFLOPS/core, 153.6 for 4 cores**.
- fp16 (FMLA 8 lanes, 2 per cycle): **76.8 GFLOPS/core, 307.2 for 4 cores**.
- These are theoretical peaks. Real GEMM efficiency is lower and was not found for A76.

### 1.2 Memory bandwidth (the floor)
- Theoretical **[derived]**: 4267 MT/s × 32 bit / 8 = **17.07 GB/s**.
- Measured (Arm LP `llama-roofline`, Pi 5 Model B Rev 1.0, 2 GB, ondemand governor, threads not pinned):

| Threads | sum | max | dot | copy |
|---|---|---|---|---|
| 1 | 13.7 | 13.8 | 12.2 | 10.3 |
| 2 | 12.7 | 12.6 | 11.4 | 8.7 |
| 4 | 10.5 | 10.7 | 8.8 | 6.5 |

  The sustained read ceiling is 13.78 GB/s (max kernel, 1 thread, 263 MB working set; three runs gave
  13.78/13.78/13.77). That is 81 % of theoretical **[derived]**. **More threads mean less total bandwidth.**
  This matters for running ASR, MT and TTS at the same time.
- Vendor claim, not independently reproduced: setting `SDRAM_BANKLOW=1` in the bootloader raised read
  bandwidth from **8.3 to 12.5 GB/s** per 16 GB Pi 5 board. Hellomatik also reports about 11.4 GB/s of sustained
  DRAM traffic per node from PMU counters during distributed-llama inference (LinuxGizmos, 6 Oct 2026).
- Geerling (2 Dec 2024), Geekbench 6 with SDRAM tuning (refresh timing, `SDRAM_BANKLOW=1`) plus NUMA
  emulation at 2.4 GHz: single-core 833→899, multi-core 1805→2169. **[derived]** That is +7.9 % / +20.2 %.
  At a 3.2 GHz overclock: 1153 / 2468. The post's own percentages disagree with its table, so use the raw scores.
  NUMA emulation is now in Pi OS. Check with `dmesg | grep NUMA` (expect "interleave:0-7").

---

## 2. Roofline: why decode is bandwidth-bound and how to compute the minimum time per step

### 2.1 Formula
- Memory side: `t_step ≥ bytes_read_per_step / BW_eff`. For decoder-only LLMs, bytes per step is about all
  weights. For an encoder-decoder MT model it is decoder layers (minus cross-attention K/V, which is cached)
  plus the output projection, plus the KV cache.
- Compute side: `t_step ≥ 2 × params_per_step × batch_rows / OPS_peak_eff`.
- Use the larger of the two. Arm LP: "decode tokens/s = effective memory bandwidth / bytes read per token …
  Halving bytes per token roughly doubles decode speed … Adding threads past the point where memory is
  saturated doesn't help decode."

### 2.2 Published Pi 5 proof (Arm LP, llama.cpp commit 836d571, GCC 12.2.0, Pi 5 2 GB, ondemand, unpinned)

| Model | Bytes read per token | Best decode | Achieved BW |
|---|---|---|---|
| qwen2.5-0.5B Q4_0 (429 MB file) | 346 MB | 34.22 tok/s @ 2 threads | 11.8 GB/s (86 % of ceiling) |
| qwen2.5-0.5B Q8_0 (676 MB) | 525 MB | 22.59 tok/s @ 1 thread | 11.9 GB/s (86 %) |
| qwen2.5-1.5B Q4_0 (1066 MB) | 929 MB | 12.43 tok/s @ 2 threads | 11.6 GB/s (84 %) |

- Fitted effective bandwidth is **11.82 GB/s, R^2 = 0.9996**. "A model reading 2 GB per token should decode at about 6 tokens/s."
- Thread sweep (0.5B Q4_0, 5 runs): decode tg128 32.42 / **33.84** / 29.37 / 27.28 tok/s at 1/2/3/4 threads.
  Four threads are **19.4 % slower than two**. Prefill pp512 93.49 / 173.68 / 233.22 / 289.92, so 4 threads give 3.10x over 1.
  The LP recommends `-t 2` for decode-heavy work and all 4 cores for prefill-heavy work.
- Cross-check: Geerling's ai-benchmarks repo lists Llama 3.2 3B on Pi 5 CPU at 4.61 tok/s (8 GB) and 4.88 tok/s (16 GB).
  The quantization is not stated, so no bytes-per-token check is possible.

### 2.3 Encoder-decoder MT per-step bytes **[derived]** (from HF config.json files)
NLLB-200-distilled-600M: 12 encoder + 12 decoder layers, d_model 1024, FFN 4096, 16 heads, vocab 256,206,
`scale_embedding: true`, fp32 weights. NLLB-200-distilled-1.3B: 24+24 layers, FFN 8192.
Per decoder layer per step: self-attention 4d², cross-attention Q and O 2d² (K/V computed once per sentence), FFN 2·d·ffn.

| Model | Per-step params | Output-projection share | int8 floor @11.82 GB/s | int4 floor (no scales) | fp16 floor | Batch-10 compute @614 GOPS peak |
|---|---|---|---|---|---|---|
| NLLB-600M, full vocab | 176.2 M + 262.4 M = **438.5 M** | **60 %** | **37.1 ms** (41.8 ms at 10.5 GB/s) | 18.5 ms | 74.2 ms | 8.77 GOP → 14.3 ms |
| NLLB-600M, vocab → 64k | 241.7 M | | 20.4 ms | 10.2 ms | | 7.9 ms |
| NLLB-600M, vocab → 32k | 208.9 M | | **17.7 ms** | **8.8 ms** | | 6.8 ms |
| NLLB-600M, vocab → 16k | 192.5 M | | 16.3 ms | 8.1 ms | | 6.3 ms |
| NLLB-1.3B, full vocab | 553.6 M + 262.4 M = 816.0 M | 32 % | 69.0 ms | 34.5 ms | 138 ms | 16.3 GOP → 26.6 ms |
| Bergamot "tiny" student (256-d, FFN 1536, 2 tied SSRU decoder layers, 32k vocab) | 1.05 M decoder + 8.19 M output = 9.24 M | 89 % | 0.78 ms | | | trivial |
| tiny + ~300-word lexical shortlist | ≈ 1.13 M (≈ 1.1 MB int8; fits in L2 0.5 MB/core + L3 2 MB) | | cache-resident | | | trivial |

Also **[derived]**:
- NLLB-600M encoder for a 20-token source: 2 × 151.0 M × 20 = 6.04 GOP, which is 9.8 ms at peak.
  **Replicating the source 10 times costs 60.4 GOP, 98 ms at peak.**
- Cross-attention K/V precompute: 1.0 GOP.
- Beam search multiplies rows, not bytes. Batch 10 × beam 4 = 40 rows is 35.1 GOP per step, 57 ms at peak.
  That is compute-bound and slower than the 37 ms bandwidth floor. **Use greedy decoding for 10-language batches.**
- Self-attention KV cache for 10 rows × 20 steps × 12 layers × 2 × 1024 is about 4.9 M values
  (≈ 20 MB in fp32, ≈ 10 MB in fp16) at the last step. That is small next to 439 MB but not zero.
- Model sanity check: 151.0 M encoder + 201.3 M decoder + 262.4 M embeddings = 614.7 M, which matches "600M".

### 2.4 What this means for a sub-1-second budget **[derived]**
- Example: with 560 ms ASR chunks (our Nemotron configuration), at most 440 ms remain for MT and the first TTS audio.
- NLLB-600M int8 at the full-vocabulary floor of 37.1 ms per step allows ≤ 11 decode steps in 440 ms, before
  ASR compute, TTS, or memory contention are counted. A 20-token sentence cannot finish in the budget.
- A trimmed vocabulary (32k) plus int4 brings the bandwidth floor to 8.8 ms per step. The batch-10 compute
  floor is then 6.8 ms at peak, so achieved time is set by kernel efficiency. 20 steps come to about
  0.2–0.4 s if 30–50 % of peak is reached (the efficiency is an assumption, not measured).
- During a decode burst, untrimmed int8 NLLB-600M uses all measured DRAM bandwidth by itself.
  A 0.6B-parameter ASR encoder reading its int8 weights once per 560 ms chunk adds about 0.6 GB / 0.56 s ≈ 1.07 GB/s.

---

## 3. Kernels and runtimes on A76

### 3.1 ISA gating: what actually runs on a Pi 5

| Path | ISA required | Runs on A76? |
|---|---|---|
| ORT MLAS QGEMM UDOT/SDOT kernels | DotProd | **Yes** |
| ORT MLAS SMMLA/UMMLA QGEMM (up to 1.33x over UDOT on Graviton3) | i8mm | No |
| ORT 1.30 "Arm SVE i8mm INT8 QGEMM" | SVE + i8mm | No |
| ORT KleidiAI `MlasConv`, `MlasGemmBatch`, `MlasDynamicQGemmBatch` | SME2 (runtime check) | No |
| KleidiAI `*_neon_dotprod` (int8 activations × int4/int8 weights, 1xN and MxN) | DotProd | **Yes** |
| KleidiAI `*_neon_i8mm`, `*_sve_*`, `*_sme*` | i8mm/SVE/SME | No |
| KleidiAI f16×f16 `*_neon_mla` | FP16 arithmetic | **Yes** |
| llama.cpp repack Q4_0→`q4_0_4x4_q8_0` | NEON + DotProd | **Yes** |
| llama.cpp repack Q4_0→`q4_0_4x8` (i8mm) / `8x8` (SVE256) | i8mm / SVE | No |
| llama.cpp KleidiAI entries for Q4_0 and Q8_0 | `CPU_FEATURE_DOTPROD` only | **Yes** |
| llama.cpp KleidiAI entries for Q4_K, F16, F32 | SME/SME2 | No |
| Ruy (CTranslate2 int8) `Kernel8bitNeonDotprod` | DotProd (`kDefaultArchPaths = kNeon / kNeonDotprod`) | **Yes** |
| XNNPACK `qd8-f32-qc4w` and `qs8-qc8w` `*-aarch64-neondot-*` GEMMs | DotProd | **Yes** |
| XNNPACK `*-neoni8mm` | i8mm | No |
| XNNPACK f16 GEMM `*-aarch64-neonfp16arith-*` (including A55/A75-tuned) | FP16 | **Yes** |

### 3.2 ONNX Runtime (MLAS)
- ARM64 int8 QGEMM: a UDOT kernel since 2021. A later change routed S8U8 to UDOT instead of a scalar fallback.
  An S8S8 SDOT kernel exists. SMMLA (i8mm) kernels from 2023 report up to 1.33x over UDOT on Graviton3
  (BERT/RoBERTa/GPT-2), but **not on A76**. (Sources: commit mirrors on semanticdiff/DeepWiki, so treat the
  details with moderate confidence.)
- 4-bit: ORT 1.17 (Jan 2024) "Added initial support for 4bit quantization on ARM64" (MatMulNBits).
  Later commits add an fp16 MatMulNBits path that routes to the int8 CompInt8 path (`accuracy_level=4`),
  SDOT-based 2-bit kernels, and 8-bit-weight kernels using `vdotq`/`vusdotq`. Note: `vusdotq` (USDOT) is an
  i8mm instruction, so check that a DotProd fallback exists.
- KleidiAI: ORT 1.22 release notes say "Integrated KleidiAI into ONNX Runtime/MLAS". The ORT KleidiAI page
  (updated 2026-09-24) lists ORT 1.30.0 pinned to KleidiAI v1.20.0. Per the Arm LP, the KleidiAI Conv/Gemm/
  DynamicQGemm routes activate "When SME2 is detected", so they give **no gain on Pi 5**. PR #27751 routes
  asymmetric int4 MatMulNBits through KleidiAI's symmetric `qai8dxp_qsi4c32p` kernels; its motivation says
  asymmetric models were "23–72 % slower on ARM64" than symmetric ones. **Quantize int4 symmetric.**
- **Measured on Pi 5:** ResNet-50 INT8 QDQ, ORT **1.28.0**, MLAS CPU EP, batch 1, single-run p50:
  **FP32 144.95 ms → INT8 79.08 ms (1.83x)**. A Cortex-A53 without DotProd was 1.65x *slower* in INT8
  (arXiv 2609.16085, Sept 2026). This is a CNN, not a transformer.
- Threading (official docs): the default intra-op thread count equals the number of physical cores, and
  threads are affinitized. `session.intra_op.allow_spinning` defaults to 1, which "Provides faster inference
  but consumes more CPU cycles". For parallel sessions, put "intra-op thread pools … on separate cores", or use
  a global intra-op pool. The affinity syntax is `session.intra_op_thread_affinities`, e.g. `'1;2'`.

### 3.3 XNNPACK
- Supports "ARM64 on Android, iOS, macOS, Linux, and Windows". Used by TFLite/LiteRT, TF.js, PyTorch,
  ONNX Runtime, ExecuTorch and MediaPipe.
- Has DotProd kernels (`qd8-f32-qc4w-gemm-1x16-minmax-asm-aarch64-neondot-ld128.S`,
  `qs8-qc8w-gemm-1x16c4-...-neondot...`) and FP16 kernels (`f16-gemm 6x16-aarch64-neonfp16arith-cortex-a75`, ...).
- Published Pi number (Pi 4, Cortex-A72, no DotProd, 8 Feb 2022): MobileNet v1 FP32 72 ms vs INT8 29 ms, multi-threaded.

### 3.4 Arm KleidiAI
- Micro-kernel families with **NEON DotProd** variants: f32/f16/bf16 output × dynamic int8 activations ×
  int4 weights (`qai8dxp × qsi4c32p` / `qsi4cxp`); int8 × int8 (`qai8dxp × qsi8cxp`); int8 × u2;
  int8-output kernels (1x16, 4x16).
  Examples: `kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8_neon_dotprod` and
  `kai_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod`. There are f16×f16 `neon_mla` kernels.
  There are no f32×f32 DotProd kernels (not applicable).
- The latest changelog entry is v1.35.0 (upcoming section present). It lists 1xN (GEMV/decode) and MxN
  "optimized for FEAT_DotProd".
- Where it is integrated:
  - ORT/MLAS: SME2-gated, see above.
  - llama.cpp: `GGML_CPU_KLEIDIAI=ON`; "Older or lower-feature CPUs fall back automatically". Q4_0 and Q8_0
    have DotProd-only entries.
  - XNNPACK → ExecuTorch, MediaPipe, LiteRT: ExecuTorch reports "average of >20 % better prefill on S24+"
    and "up to 20 % faster on Arm Cortex-A v9 CPUs with the i8mm ISA extension". The Arm blog (10 Jul 2025)
    reports up to 6x Gemma 3 with SME2.
  - **No published KleidiAI speedup for DotProd-only cores (A76) was found.**

### 3.5 CTranslate2 on aarch64 (what our current MT stack uses)
- The official build script for the aarch64 wheels builds **OpenBLAS 0.3.26 with `TARGET=ARMV8`** (generic
  ARMv8, not a Cortex-A76/Neoverse-N1 target, `USE_OPENMP=1`). CMake uses `-DWITH_OPENBLAS=ON -DWITH_RUY=ON
  -DOPENMP_RUNTIME=COMP` and sets no `-march`.
- Supported compute type on an ARM64 CPU: **int8 (Ruy backend)** plus float32. Fallbacks on prebuilt ARM
  binaries: `int8_float16 → int8_float32`, `float16 → float32`, `bfloat16 → float32`, `int16 → int8_float32`.
  **There is no FP16 compute in CTranslate2 on a Pi 5.**
- int8 quantization is symmetric, one scale per row: `scale[i] = 127 / max(abs(W[i,:]))`.
- Ruy chooses `Kernel8bitNeonDotprod` (8x8 blocks) at runtime on DotProd cores.
- The "prebuilt aarch64 wheels on PyPI are CPU-only". Python wheels for AArch64 have existed since 2.11 (Jan 2022).
- API: `translate_batch(source, target_prefix=…, beam_size=2 default, use_vmap=False, max_batch_size, batch_type, …)`.
  Translator options: `inter_threads`, `intra_threads` (OpenMP), `compute_type`. `generate_tokens` streams
  tokens but is incompatible with beam search. **No documented way to reuse encoder outputs across
  target_prefix rows** (**[derived]**: 10 copies of a source mean 10 encoder passes). `use_vmap` supports a
  vocabulary-mapping file, which is CTranslate2's shortlist mechanism.
- Published CTranslate2 speed on Raspberry Pi: **not found**. The OpenNMT forum thread has no numbers.

### 3.6 llama.cpp / ggml (relevant if MT or ASR runs on ggml, e.g. whisper.cpp)
- Online repacking replaced the file formats Q4_0_4_4/4_8/8_8 (refactor llama/10446: "allow only with dynamic repack").
- The selector `ggml_repack_get_optimal_repack_type` (master as of 2026-12-14) chooses on A76:
  Q4_0 → `q4_0_4x4_q8_0`, Q4_K → `q4_K_8x4_q8_K`, Q5_K/Q6_K → `8x4`, IQ4_NL → `4x4`, MXFP4 → `4x4`,
  Q8_0 → `q8_0_4x4_q8_0`, Q1_0 → `4x4`. Each needs `ne[1] % 4` (or `% 8`) == 0.
- llama.cpp's build docs do not mention encoder-decoder support for NLLB/M2M100. Whether NLLB can run on ggml is open.

### 3.7 Others
- **MNN** README (vendor claims, no device given): "Twice speed increase for … ARM v8.2 with FP16" and
  "2.5 faster to use sdot for ARM v8.2". MNN-LLM supports INT4 (W4A16).
- **ncnn**: "fp16 storage/arithmetic paths, int8 quantized inference". No A76 numbers on the README.
- **Arm Compute Library**: Cortex-A with NEON, FP32/FP16/INT8/UINT8/BF16, GEMM/Winograd/FFT convolutions.
  No transformer decode numbers found.
- **IREE**: AArch64 is an in-tree target; use `--iree-llvmcpu-target-cpu=host` and `--iree-opt-data-tiling`.
  No A76 transformer numbers found. **TVM**: not researched (search budget).
- **Bergamot/Marian on ARM**: intgemm is x86-only. The ARM int8 path is **Ruy via the MozIntGemm shim**
  ("short-term", tested for correctness on x86 only). **slimt** (a Marian inference slice for tiny11 models)
  uses intgemm (x86_64), ruy (aarch64) or xsimd via gemmology, and speed parity is "work in progress".

---

## 4. Model-level tricks for 10-target MT

### 4.1 Encode once, decode 10 languages in one batch (highest-leverage engineering trick) **[derived]**
- NLLB puts the source-language tag on the encoder side and forces the target-language token as the first
  decoder token. So **the encoder output and the cross-attention K/V projections are identical for all
  10 targets**: compute them once and share them across 10 decoder rows.
- Bandwidth: one weight read per step serves 10 rows. At 8.77 GOP per step for batch 10 (14.3 ms at peak)
  versus the 37.1 ms floor, the extra rows are close to free while DRAM-bound.
- CTranslate2 does not expose encoder-output reuse. Options:
  (a) ONNX encoder plus decoder-with-past graphs (Optimum-style export) with tiled encoder states and one
      shared cross-attention K/V;
  (b) a custom ggml/KleidiAI decoder;
  (c) patch CTranslate2.
- Option (a) can also use int4 MatMulNBits with symmetric blocks (CompInt8 SDOT path).
- Risk: rows finish at different lengths, because tokenizer fertility differs by script (Tibetan, Myanmar,
  Sinhala vs Latin). The batch runs until the longest row ends unless finished rows are dropped. Fertility per
  language: **not found** (measure on FLORES).

### 4.2 Vocabulary shortlists and trimming
- Marian (WNMT 2018, Xeon Platinum 8175M, Transformer-base-AAN, 32k vocab): the shortlist (union of the
  100 most frequent words plus the top-100 translations per source word, from fast_align) cut newstest2014
  time from **1018.8 to 758.1 s** at batch 1 sentence (1.34x) and from **397.5 to 293.7 s** at ~384-word
  batches (1.35x), with **BLEU unchanged at 27.5**.
- Kim et al. 2019: a batch-level shortlist (75 most common plus up to 75 translations per word) gives "a
  couple of hundred words instead of 32,000 … with no loss in quality".
- **[derived]** The output projection is 60 % of NLLB-600M's per-step bytes versus about 10–20 % in a
  32k-vocab base model, so shortlisting or trimming pays off far more for NLLB.
  - Trimming to the union of tokens actually used by the 10 target languages plus English (e.g. 32k) gives an int8 floor of 37.1 → 17.7 ms per step.
  - Per-language dynamic shortlists inside one batch need a per-row column gather, or the union of 10 shortlists.
- Quality evidence for trimming NLLB-class models: the abstract of arXiv 2608.03480 (Aug 2026) reports an
  M2M100 vocabulary cut "from over 128,000 to approximately 10,000 tokens" with "a 60 % memory saving without
  any loss in performance" after fine-tuning. NLLB-specific trimming BLEU was seen only in a search snippet
  (trim without fine-tuning: 26.43 vs 26.82). Not verified, so treat as low confidence.
- General LM vocabulary trimming: Ushio et al. 2023 (`vocabtrimmer`). A 2025 follow-up says keeping the top
  40k tokens per language showed no measurable loss (search snippet, not verified).
- Cautionary data point: `slone/nllb-pruned-6L-512d-finetuned` (175 M params, 131 M of them embeddings) self-describes as "really bad at translation".

### 4.3 int8 vs int4 weights
- Bandwidth-bound decode: int4 halves bytes **[derived]**.
- Quality evidence from MT students (WNGT 2020, Edinburgh, Xeon 8275CL):
  - Base fp32 42.6 vs 8-bit-untuned 42.5 vs **log-4bit 42.3** (WMT19).
  - Tiny fp32 41.5 vs 8-bit 41.6 vs **log-4bit 40.0**.
  - Tiny.8k log-4bit 37.5, which "degrades significantly".
  - "Small models appear to be more sensitive to quantization"; 8-bit needed 5000–7000 batches of continued training.
- Kim et al. 2019: per-column int8 with ±7σ clipping loses ≤ 0.3 BLEU (0.1 for SSRU-Tied). Min-max per column loses **up to 4.0 BLEU**.
- int4 quality for NLLB on our 10 languages: **not found**.

### 4.4 Greedy vs beam
- **[derived]** Beam k multiplies decoder rows: 10 languages × beam 4 = 40 rows, 57 ms per step at int8 peak,
  so it becomes compute-bound. Greedy is the default choice. CTranslate2's default `beam_size` is 2, so set it to 1 explicitly.
- Marian skips the softmax when beam = 1 (WNMT 2018).

### 4.5 Speculative decoding (seq2seq)
- Leviathan et al. (ICML 2023): T5-XXL (11B) target with a T5-small (77M) drafter on WMT EnDe gives
  **3.4x at temp 0 (γ=7, α=0.75)** and 2.6x at temp 1. Batch 1 on TPU-v4.
- **[derived]** With 10 rows already sharing each weight read, verifying γ+1 tokens × 10 rows (80 rows at
  γ=7) is compute-bound on A76 (≈ 70 GOP per verify for NLLB-600M). The gain is small or negative, and each
  target language would need a drafter. **Low priority.**

### 4.6 Distillation into tiny students (Bergamot / Firefox Translations)
- Architecture (Edinburgh WNGT 2020, Table 1; slimt README):

| Student | Emb | FFN | Enc/Dec | Vocab | Params | fp32 size | 8-bit size |
|---|---|---|---|---|---|---|---|
| Base | 512 | 2048 | 6/2, tied | 32k | 39.0 M | 149 MB | 38 MB |
| Tiny | 256 | 1536 | 6/2, tied | 32k | 15.7 M | 61–65 MB | 17 MB |
| Tiny.8k | 256 | 1536 | 6/2, tied | 8k | 9.6 M | 37 MB | 9 MB |
| Micro.8k | 256 | 1024 | 4/2, tied | 8k | 7.0 M | 27 MB | 7 MB |

  The decoder uses SSRU instead of self-attention (Kim et al. 2019). Tying decoder layers gave **1.39x on CPU
  for −0.2 BLEU**, because the parameters stay in L2.
- Speed (WNGT 2020, **one core of a Xeon Platinum 8275CL**, AVX-512, intgemm, with lexical shortlist,
  1M-sentence / 15.05M-word input, words/s):

| Model | WPS | BLEU WMT19 |
|---|---|---|
| Base fp32 | 843 | 42.6 |
| Base 8-bit | 1648 | 42.5 |
| Tiny fp32 | 2220 | 41.5 |
| **Tiny 8-bit** | **3135** | **41.6** |
| Micro.8k 8-bit | 3229 | 37.5 |

  The teacher (4x transformer-big ensemble) scores 42.5 on WMT19 and 36.4 on WMT1*; Tiny 8-bit scores 32.89 on WMT1* (**[derived] −3.5**).
- Multi-core track: 24 processes × 2 threads on 48 cores, "performance was limited by memory bandwidth" (VTune), hyperthreads unused.
- TranslateLocally (EMNLP 2021 demo, tiny11 en-de, all cores, 8-bit): 1066 WPS (i5-2430M, 2 cores),
  3146 (i7-3770, 4 cores), 6548 (i7-6700, 4 cores), 1250 WPS single-threaded (i9-9800H in Parallels).
  WMT19 en-de BLEU 41.8 with a 15 MB download.
- Mozilla Hacks (7 Jun 2022): student **15.7 M params / 17 MB** vs teacher **192.75 M / 798 MB**. Flores
  en-pt BLEU **50.7 vs 52.5 (−1.8)**. Decoding on one CPU core took **17.9 s vs 631 s**.
- **[derived]** Per-step decoder bytes are ≈ 1.1 MB with a shortlist, so the student is effectively
  cache-resident. Ten students (one per language) cost ≈ 1 ms per step even if streamed from DRAM.
  Speed stops mattering; **quality and coverage for dz/my/si/ne are the risk**. Coverage is not in this
  dimension. Low-resource student quality is not found.
- Variant to consider: a single **one-to-many student** (English → 10, target-language tag) keeps the
  encode-once and batch-10 benefits with one small model. No published A76 or low-resource numbers.

### 4.7 Deep encoder, shallow decoder (Kasai et al., ICLR 2021)
- AR 12-1 vs 6-6 (fairseq, **V100 GPU**, distilled data):
  - WMT14 EN-DE: BLEU 28.3 vs 28.3, S1 (batch 1) **2.5x**, Smax 1.4x.
  - WMT14 EN-FR: 42.04 vs 41.98, S1 **2.8x**, Smax 1.9x.
  - AR 6-1: EN-DE 27.4, S1 2.7x.
- **[derived]** On a bandwidth-bound CPU decoder, per-step bytes scale with decoder depth. A 1–2 layer
  decoder makes the output projection dominant, so combine it with vocabulary trimming.

### 4.8 Pruning
- Encoder-head pruning (WNGT 2020): removing 36 of 48 encoder heads gives about **10 % CPU speedup** and
  about 0.4 BLEU average loss (15 % on GPU, −0.1 BLEU).
- NLLB layer pruning: the only artifact found (6L-512d truncation) is poor without heavy retraining.

---

## 5. ASR and TTS notes for this dimension

- **ASR (Nemotron/Parakeet FastConformer)**: no A76 measurements found. The local x86 CPU-seconds do not
  transfer (different ISA, clock and bandwidth). The encoder is compute-heavy, so it benefits from SDOT int8
  (ORT MLAS) and from 3–4 threads, as prefill does on Pi 5 (3.10x at 4 threads in the llama.cpp sweep).
  It also needs DRAM bandwidth: about 1.07 GB/s at int8 if the 0.6B weights are read once per 560 ms chunk **[derived]**.
- **TTS (VITS/Piper)**: sherpa-onnx RTF on a **Raspberry Pi 4 Model B Rev 1.5 (Cortex-A72)**:

| Voice | 1 thread | 2 threads | 3 threads | 4 threads | Size |
|---|---|---|---|---|---|
| vits-piper-en_US-lessac-medium | 0.774 | 0.482 | 0.390 | 0.357 | 61 MB |
| vits-piper-en_US-libritts_r-medium | 0.790 | 0.493 | 0.392 | 0.357 | 75 MB |
| vits-piper-en_US-glados | 0.812 | 0.480 | 0.391 | 0.349 | 61 MB |
| vits-ljs (non-Piper VITS) | 6.057 | 3.517 | 2.535 | 2.206 | 109 MB |

  **No Pi 5 Piper RTF from a primary source was found.** VITS is compute-bound (HiFi-GAN upsampling convs).
  Ten different voice models cannot share a weight read the way batched MT rows can, so compute scales about
  10x if all languages speak at the same time. This needs Pi 5 measurement first. Options:
  - low/x_low voices;
  - synthesize per phrase;
  - int8 VITS (quality not found);
  - one multilingual VITS model so the 10 utterances can share a batch (still 10x the FLOPs, better utilization).

---

## 6. Systems tricks

1. **Thread budget, no oversubscription.**
   - Decode is fastest at 2 threads on Pi 5. Bandwidth falls from 13.7 GB/s (1 thread) to 10.5 GB/s (4 threads).
   - **[derived] plan**: MT decode on 2 cores; ASR encoder on 1–2 cores (compute-bound, chunked);
     TTS on the remaining core(s), time-shared.
   - ORT: set `intra_op_num_threads` per session, `session.intra_op.allow_spinning=0` (spinning burns the
     cores other sessions need), `session.intra_op_thread_affinities` for disjoint cores, or a global thread pool.
   - CTranslate2: `intra_threads`, `inter_threads=1`, and `OMP_WAIT_POLICY=PASSIVE` (an OpenMP standard env
     var; effect not quantified here).
2. **Memory-bandwidth contention.**
   - The total read bandwidth of all running models is capped near 10.5–13.8 GB/s (Arm LP).
     Edinburgh found multi-core MT bandwidth-limited even on a 48-core Xeon.
   - **[derived]** Keep the MT step bytes small: trimmed vocabulary, int4, or a student. Otherwise MT
     bursts starve ASR and TTS.
3. **Governor and clocks.**
   - The default `ondemand` governor ramps clocks on demand. Use `performance` for the latency-critical
     service (ramp-latency cost not quantified, not found).
   - Overclocking helps compute-bound stages (ASR encoder, TTS, batch-10 MT compute) but **not
     DRAM-bound decode** **[derived from roofline]**.
   - Overclock yield (Geerling, about 20 boards): most reach 2.6 or 2.8 GHz, about half 3.0 GHz, very few ≥ 3.1.
   - `over_voltage_delta` (µV offset to DVFS); `force_turbo=1` combined with over_voltage sets the warranty bit.
   - Throttling between 80 and 85 °C, so the Active Cooler is mandatory for sustained 4-core load.
4. **SDRAM tuning and NUMA.** Current firmware SDRAM settings plus NUMA interleave (`numa=fake`, default in
   Pi OS) give GB6 +7.9 % single / +20.2 % multi at 2.4 GHz. Vendor claim: read bandwidth 8.3 → 12.5 GB/s
   with `SDRAM_BANKLOW=1`. Because decode is bandwidth-bound, **this is the most valuable "free" knob for MT**.
5. **Real-time audio path.** PREEMPT_RT is in mainline since Linux 6.12 (released 17 Nov 2024). Run the
   audio capture/playback threads at SCHED_FIFO, optionally isolated (`isolcpus`/cgroups) from the inference
   pools. Quantified gain: not found. It protects deadlines but adds no throughput.
6. **Pages.** The Pi 5 kernel uses 16K base pages. arm64 huge pages with a 16K granule are 2 MB contiguous-PTE,
   32 MB PMD and 1 GB contiguous-PMD (kernel docs); mTHP has per-size sysfs controls. Gain for streamed
   weights: not found, and likely small next to DRAM bandwidth **[derived reasoning, low confidence]**.
7. **Build flags.** llama.cpp auto-selects `-mcpu=cortex-a76+dotprod+noi8mm+nosve`. CTranslate2 wheels use
   generic OpenBLAS ARMV8. **[derived]** A source build with `TARGET=CORTEXA76` (or `NEOVERSEN1`) OpenBLAS may
   help the fp32 paths. The int8 path (Ruy) already dispatches DotProd at runtime. Gain: not measured.

---

## 7. Ranked candidates (what to build and test first)

1. **Encode-once + 10-row greedy batched decode with shared cross-attention K/V** (ONNX/ORT or ggml custom
   runtime). Prerequisite for everything else.
2. **Vocabulary trimming of NLLB (and/or per-language shortlists)**: 60 % of per-step bytes are in the
   256k × 1024 projection. Floor 37.1 → 17.7 ms per step at int8 (32k vocab) **[derived]**.
3. **int4 symmetric block weights with int8 dynamic activations on SDOT** (ORT MatMulNBits CompInt8,
   KleidiAI `qai8dxp_qsi4c32p` neon_dotprod, ggml Q4_0 → 4x4). Halves bytes again (8.8 ms per step floor
   with a 32k vocab) **[derived]**. Watch quality for low-resource targets.
4. **Distilled students** (Bergamot tiny/base recipe, or a one-to-many 12-1/12-2 deep-shallow student from an
   NLLB teacher). Per-step DRAM traffic drops about 400x (439 MB → ~1.1 MB) **[derived]**. Proven speed;
   quality costs −0.9 to −1.8 BLEU in high-resource pairs, unknown for dz/my/si.
5. **System knobs**: firmware SDRAM/NUMA, active cooling, `performance` governor, 2.6–2.8 GHz overclock,
   disjoint thread pools with spinning off, PREEMPT_RT audio threads.
6. **TTS reduction**: measure Piper/MMS on Pi 5 first. If 10 concurrent medium voices exceed the remaining
   cores, use low/x_low voices or phrase-level scheduling.
7. Speculative decoding: deprioritized for batched multi-target decode on A76.

## 8. Open questions / measure first on real hardware
- Pi 5 8/16 GB read bandwidth at 1/2/4 threads with current firmware (SDRAM_BANKLOW plus NUMA interleave).
  The Arm LP used a 2 GB board with unpinned threads and ondemand.
- Measured CTranslate2-int8 / ORT-int8 / ORT-int4 NLLB-600M step time on Pi 5 at batch 1 vs 10, and the
  achieved fraction of the 37.1 ms / 18.5 ms floors.
- NLLB SentencePiece fertility for `dzo_Tibt`, `mya_Mymr`, `sin_Sinh`, `npi_Deva`, `urd_Arab` vs Latin
  targets, which sets the number of decode steps.
- Does any KleidiAI DotProd kernel beat Ruy (CTranslate2) or MLAS UDOT on A76 for M=10 GEMM? No published numbers found.
- Piper/MMS VITS RTF on Pi 5 (1–4 threads), int8 VITS quality, and the cost of 10 concurrent voices.
- Quality impact of vocabulary trimming and int4 on NLLB for the 10 targets (chrF++/COMET on FLORES-200 devtest).
- Can NLLB/M2M100 run on ggml (repack paths)? The llama.cpp build docs do not mention it.
- Thermal headroom at 3.0 GHz under a sustained mixed ASR+MT+TTS load in an enclosure.

---

## 9. Sources (all fetched 2026-12-16 unless noted)

Hardware / roofline
- Raspberry Pi 5 product page (BCM2712, caches, LPDDR4X-4267): https://www.raspberrypi.com/products/raspberry-pi-5/
- Arm Learning Path "Measure LLM decode bandwidth limits on Arm with llama-roofline" (updated 17 Nov 2026):
  - intro: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/
  - theory: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/how-decode-uses-memory/
  - setup / cpuinfo: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/setup/
  - bandwidth: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/
  - diagnose: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/diagnose/
  - threads: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/
- Arm Neoverse N1 Software Optimization Guide (Issue 4.0; SDOT/UDOT and FMLA throughput 2):
  https://documentation-service.arm.com/static/6687d73a69e89f01e39c4507
- Cortex-A76 (Wikipedia; ARMv8.2-A, BCM2712, N1 listed as variant): https://en.wikipedia.org/wiki/ARM_Cortex-A76
- Geerling, "Raspberry Pi boosts Pi 5 performance with SDRAM tuning" (2 Dec 2024):
  https://www.jeffgeerling.com/blog/2024/raspberry-pi-boosts-pi-5-performance-sdram-tuning/
- Geerling, "NUMA Emulation speeds up Pi 5" (12 Jul 2024): https://www.jeffgeerling.com/blog/2024/numa-emulation-speeds-pi-5-and-other-improvements/
- Geerling ai-benchmarks (Pi 5 CPU Llama 3.2 3B 4.61/4.88 tok/s): https://github.com/geerlingguy/ai-benchmarks
- LinuxGizmos, Pi 5 cluster / SDRAM_BANKLOW bandwidth claim (6 Oct 2026): https://linuxgizmos.com/raspberry-pi-5-cluster-runs-qwen3-30b-a3b-at-15-tokens-s-on-cpu/
- RPi docs config.txt (arm_freq 2400, sdram_freq 4267, over_voltage_delta, force_turbo, temp_limit): https://www.raspberrypi.com/documentation/computers/config_txt.html
- RPi docs, frequency management and thermal control (ondemand, 80/85 °C, fan curve): https://www.raspberrypi.com/documentation/computers/raspberry-pi.html
- RPi kernel docs (kernel_2712 16K pages): https://www.raspberrypi.com/documentation/linux/kernel/index.html
- Linux arm64 HugeTLB sizes: https://docs.kernel.org/arch/arm64/hugetlbpage.html
- Linux THP/mTHP: https://docs.kernel.org/admin-guide/mm/transhuge.html
- Linux 6.12 (PREEMPT_RT merged, 17 Nov 2024): https://kernelnewbies.org/Linux_6.12

Runtimes / kernels
- KleidiAI repo: https://github.com/ARM-software/kleidiai
- KleidiAI micro-kernel tables: https://raw.githubusercontent.com/ARM-software/kleidiai/main/docs/microkernel_tables.md
- KleidiAI CHANGELOG: https://raw.githubusercontent.com/ARM-software/kleidiai/main/CHANGELOG.md
- ORT KleidiAI page (updated 2026-09-24): https://onnxruntime.ai/docs/performance/kleidiai/
- Arm LP "Integration of KleidiAI to ORT MLAS" (SME2 gating): https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_onnxruntime_kleidiai_sme2/kleidiai_integration/
- ORT thread management: https://onnxruntime.ai/docs/performance/tune-performance/threading.html
- ORT v1.17.0 release (initial 4-bit ARM64): https://github.com/microsoft/onnxruntime/releases/tag/v1.17.0
- ORT v1.22.0 release (KleidiAI in MLAS): https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0
- MLAS commit mirrors (UDOT S8U8 routing, SDOT 2-bit, SMMLA 1.33x):
  - https://app.semanticdiff.com/gh/microsoft/onnxruntime/commit/429d91c1d32e774ffd67e2dc35f1b9da5206f7d1
  - https://app.semanticdiff.com/gh/microsoft/onnxruntime/commit/5f4538acaaf4b54a2b8043b214a7741f32edb6fa
  - https://deepwiki.com/microsoft/MLAS/4.4-gemm-kernels
- "Is INT8 Portable?" (arXiv 2609.16085, Sept 2026; Pi 5 A76 ORT 1.28.0 ResNet-50 1.83x): https://arxiv.org/abs/2609.16085
- ExecuTorch + KleidiAI (PyTorch blog): https://pytorch.org/blog/unleashing-ai-mobile/
- Arm KleidiAI in XNNPACK (10 Jul 2025): https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/arm-kleidiai-in-xnnpack
- XNNPACK: https://github.com/google/XNNPACK
  - kernel dirs: https://github.com/google/XNNPACK/tree/master/src/qd8-f32-qc4w-gemm/gen
  - https://github.com/google/XNNPACK/tree/master/src/qs8-qc8w-gemm/gen
  - https://github.com/google/XNNPACK/tree/master/src/f16-gemm
- llama.cpp repack selector: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/repack.cpp
- llama.cpp KleidiAI table: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/kleidiai/kernels.cpp
- llama.cpp build docs (KleidiAI): https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- HF post on Q4_0_4_4 removal / online repack: https://huggingface.co/posts/bartowski/807894839859408
- CTranslate2:
  - build script: https://raw.githubusercontent.com/OpenNMT/CTranslate2/master/python/tools/prepare_build_environment_linux.sh
  - quantization: https://opennmt.net/CTranslate2/quantization.html
  - hardware: https://opennmt.net/CTranslate2/hardware_support.html
  - Translator API: https://opennmt.net/CTranslate2/python/ctranslate2.Translator.html
  - Pi forum thread: https://forum.opennmt.net/t/ctranslate2-on-raspberrypi-4/4221
- Ruy path.h / kernel_arm64.cc (Kernel8bitNeonDotprod):
  - https://raw.githubusercontent.com/google/ruy/master/ruy/kernel_arm64.cc
  - https://raw.githubusercontent.com/google/ruy/master/ruy/path.h
- MNN: https://github.com/alibaba/MNN · ncnn: https://github.com/Tencent/ncnn · ACL: https://github.com/ARM-software/ComputeLibrary · IREE CPU: https://iree.dev/guides/deployment-configurations/cpu/
- MozIntGemm (ruy shim for Bergamot on ARM): https://github.com/jerinphilip/MozIntGemm · slimt: https://github.com/jerinphilip/slimt

MT model-level
- NLLB-200-distilled-600M config: https://huggingface.co/facebook/nllb-200-distilled-600M/raw/main/config.json
- NLLB-200-distilled-1.3B config: https://huggingface.co/facebook/nllb-200-distilled-1.3B/raw/main/config.json
- Junczys-Dowmunt et al. 2018, Marian WNMT (shortlist timing): https://aclanthology.org/W18-2716.pdf
- Kim et al. 2019, "From Research to Production and Back" (SSRU, tied decoder, int8 clipping): https://aclanthology.org/D19-5632.pdf
- Bogoychev et al. 2020, Edinburgh WNGT 2020 efficiency (student tables, WPS): https://www.kheafield.com/papers/edinburgh/wngt20.pdf
- Bogoychev et al. 2021, TranslateLocally (WPS on consumer CPUs): https://arxiv.org/abs/2109.10194
- Mozilla Hacks 2022, Firefox Translations students: https://hacks.mozilla.org/2022/06/training-efficient-neural-network-models-for-firefox-translations/
- Mozilla translations training guide: https://mozilla.github.io/translations/docs/training
- Kasai et al. ICLR 2021, Deep Encoder Shallow Decoder: https://arxiv.org/abs/2006.10369
- Leviathan et al. ICML 2023, speculative decoding: https://arxiv.org/abs/2211.17192
- Vocabulary pruning NMT case study (arXiv 2608.03480, Aug 2026): https://arxiv.org/abs/2608.03480
- Ushio et al. 2023 vocabulary trimming: https://aclanthology.org/2023.findings-emnlp.981 · tool https://github.com/asahi417/lm-vocab-trimmer
- Pruned NLLB 6L-512d card: https://huggingface.co/slone/nllb-pruned-6L-512d-finetuned

TTS
- sherpa-onnx VITS models + Pi 4 RTF tables: https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html
