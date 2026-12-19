# Verification notes: optim_tricks

- Verifier: adversarial fact-check pass, 2026-12-16.
- Scope: all 23 critical findings, plus 10 non-critical findings.
- Method: I re-fetched every primary source myself. Where WebFetch could not parse a PDF (the Neoverse N1 SWOG, W18-2716, WNGT 2020, D19-5632, Kasai et al.), I extracted the text locally with `pdftotext` and read the exact table rows.
- Search limit: the shared WebSearch budget ran out partway through. Everything after that point was checked by fetching known primary URLs directly (GitHub raw files, release pages, docs).
- Arithmetic: every derived number below was recomputed by hand. Where I add a number of my own, it is marked [derived] and shows the arithmetic.

## Summary of verdicts

| id | verdict | note |
|---|---|---|
| pi5-a76-isa | verified | The decision-relevance remark "KleidiAI-in-ORT gives nothing" is wrong for MatMulNBits (see ort-kleidiai-sme2-gated). |
| pi5-bw-measured | verified | "Threads unpinned" is not stated on the page. |
| pi5-decode-roofline-fit | verified | "GCC 12.2.0" is not on the pages I fetched. The page shows tok/s to 1 decimal place. |
| pi5-decode-thread-knee | verified | |
| a76-peak-compute | verified (derived) | N1 SWOG Issue 4.0 rows confirmed. This is a theoretical peak. |
| nllb-arch | verified | `scale_embedding` means sqrt(d) scaling, not weight sharing. |
| nllb600-step-floor | verified (derived) | The strict physics floor is 25.7 ms at 17.07 GB/s. |
| batch10-near-free | verified (derived) | Caveats: it compares a theoretical compute peak against achieved bandwidth, and decode length is set by the longest target. |
| encode-once | verified | |
| vocab-trim-floor | verified (derived) | The 32k union size is an assumption, not a measurement. |
| marian-shortlist | **corrected** | The vocabulary was 36,000 joint BPE, not 32k. Times and BLEU are exact. |
| bergamot-tiny | verified | |
| firefox-student | verified | |
| tiny-student-step-bytes | **corrected** | "About 400x" holds only per single-model step. Against a batch-10 NLLB step the ratio is about 39x. |
| kasai-deep-shallow | verified | Measured on a V100 with fp16 and beam 5. |
| quant-quality-small | verified | |
| kleidiai-dotprod-kernels | verified | |
| ort-kleidiai-sme2-gated | **corrected** | ORT MatMulNBits int4 uses KleidiAI **neon_dotprod** kernels on A76 (v1.30.0 and v1.32.0). |
| ct2-arm-backend | verified | CT2 does have built-in vocabulary restriction (vmap), which the finding missed. |
| ort-threading-defaults | verified | |
| pi5-sdram-banklow-bw | **corrected** | banklow=1 has been the Pi 5 bootloader default since 2024-12-07. |
| piper-rtf-pi4 | verified | |
| latency-budget | verified (derived) | Caveat: Sinhala, Burmese and Dzongkha outputs are 1.5-1.7x English token length. |

---

## Critical findings

### pi5-a76-isa — VERIFIED
- Source: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/setup/
- The cpuinfo Features line on the page matches the claim exactly: "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp".
- The page also says "The Pi 5 doesn't have `i8mm` or `sve`, which some newer Arm cores provide", and gives the flags `-mcpu=cortex-a76+crypto+dotprod+noi8mm+nosve`.
- BF16 and SME are not mentioned on the page. They are also absent from the flags line.
- Problem with the decision relevance: it lists "KleidiAI-in-ORT" among paths that give nothing on A76. That is wrong for MatMulNBits int4, which runs KleidiAI neon_dotprod micro-kernels on A76 (see ort-kleidiai-sme2-gated).

### pi5-bw-measured — VERIFIED
- Source: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/
- Machine: "Raspberry Pi 5 Model B Rev 1.0 (4 logical cores, 2.1 GB RAM)".
- Results by thread count (GB/s):

| Threads | sum | max | dot | copy |
|---|---|---|---|---|
| 1 | 13.7 | 13.8 | 12.2 | 10.3 |
| 2 | 12.7 | 12.6 | 11.4 | 8.7 |
| 4 | 10.5 | 10.7 | 8.8 | 6.5 |

- Ceiling line on the page: "sustained read ceiling: 13.78 GB/s (max kernel @ 1 threads, 263 MB working set)". Three repeats gave 13.78, 13.78 and 13.77 GB/s.
- Governor: `ondemand`, the Raspberry Pi OS default.
- Thread pinning is **not mentioned** on the page. "Threads unpinned" is the researcher's inference.
- The overview page shows "Last updated 17 Nov 2026" and author Manu Nicholas Jacob: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/
- Caveat: this was measured on a **2 GB** board. A board large enough for the full ASR + MT + 10 TTS stack (4-16 GB) has a different DRAM configuration. I found no Arm-LP-equivalent measurement for 8 GB or 16 GB boards.

### pi5-decode-roofline-fit — VERIFIED
- Source: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/diagnose/
- The page states "decode tok/s = 11.82 GB/s / bytes per token" and "fitted across 3 models, R^2 = 0.9996".
- Results by model:

| Model | Bytes read per token | Decode | Threads | Achieved | Share of ceiling |
|---|---|---|---|---|---|
| 0.5B Q4_0 | 346 MB | 34.2 tok/s | 2 | 11.8 GB/s | 86% |
| 0.5B Q8_0 | 525 MB | 22.6 tok/s | 1 | 11.9 GB/s | 86% |
| 1.5B Q4_0 | 929 MB | 12.4 tok/s | 2 | 11.6 GB/s | 84% |

- llama.cpp build is "836d571". The per-token byte figures exclude the token-embedding table.
- The researcher's 2-decimal values (34.22, 22.59, 12.43) agree with the rounded values shown.
- OS is "64-bit Raspberry Pi OS (Debian 12), kernel 6.12", from https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/how-decode-uses-memory/
- **"GCC 12.2.0" was not found** on the setup, diagnose or how-decode pages. It is plausible for Debian 12 but unverified. It does not affect any decision.

### pi5-decode-thread-knee — VERIFIED
- Source: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/
- Model `qwen2.5-0.5b-instruct-q4_0.gguf`, `-r 5`:

| Threads | tg128 (decode) tok/s | pp512 (prefill) tok/s |
|---|---|---|
| 1 | 32.42 ±0.14 | 93.49 |
| 2 | 33.84 ±0.05 | 173.68 |
| 3 | 29.37 ±0.05 | 233.22 |
| 4 | 27.28 ±0.02 | 289.92 |

- [derived] Four threads decode slower than two: (33.84 − 27.28) / 33.84 = 19.4%.
- [derived] Prefill scaling at 4 threads: 289.92 / 93.49 = 3.10x.
- The page recommends setting `-t` to the decode knee for short-prompt, long-answer workloads, and says "Always set `-t` explicitly."

### a76-peak-compute — VERIFIED (derived, theoretical)
- Source PDF: https://documentation-service.arm.com/static/6687d73a69e89f01e39c4507. It is the "Arm Neoverse N1 Software Optimization Guide", Issue 4.0, PJDOC-466751330-9707. I extracted the text locally.
- "ASIMD dot product SDOT, UDOT": exec latency 2, throughput 2, pipelines V.
- "ASIMD FP multiply accumulate FMLA, FMLS": latency 4 (2), throughput 2, pipelines V. FMLAL(2) also has throughput 2.
- Per-core peak at 2.4 GHz [derived]:
  - int8: 2 × 16 MAC × 2 × 2.4e9 = 153.6 GOPS
  - fp32: 2 × 4 × 2 × 2.4e9 = 38.4 GFLOPS
  - fp16: 76.8 GFLOPS
- Four cores: 614.4 GOPS int8, 153.6 GFLOPS fp32, 307.2 GFLOPS fp16. All arithmetic checks.
- The 2.4 GHz clock is confirmed by https://www.raspberrypi.com/products/raspberry-pi-5/ and by the config.txt docs (default arm_freq 2400).
- Caveat: this is an issue-rate peak. Load bandwidth, packing and activation quantization lower what kernels actually achieve. I found no published achieved-GOPS figure for an A76 int8 GEMM.

### nllb-arch — VERIFIED
- Sources:
  - https://huggingface.co/facebook/nllb-200-distilled-600M/raw/main/config.json
  - https://huggingface.co/facebook/nllb-200-distilled-1.3B/raw/main/config.json
- 600M config: d_model 1024, encoder and decoder layers 12/12, FFN 4096/4096, 16 heads, vocab_size 256206, `scale_embedding: true`, torch_dtype float32, activation relu.
- 1.3B config: 24/24 layers, FFN 8192, d_model 1024.
- Wording issue: `scale_embedding` multiplies embeddings by sqrt(d_model). It does **not** mean the embeddings are shared. Sharing comes from M2M100's shared embedding, which is tied to the LM head. The byte counts that follow still correctly charge the full 256k × 1024 output projection on every step.

### nllb600-step-floor — VERIFIED (derived)
I recomputed every figure:
- Per decoder layer: 4d² + 2d² + 2·d·4096 = 4,194,304 + 2,097,152 + 8,388,608 = 14,680,064. Times 12 layers = 176.16M.
- Output projection: 256,206 × 1024 = 262.35M. Total per step: 438.5M, of which the projection is 59.8%.
- int8 time per step: 438.5 MB / 11.82 GB/s = 37.1 ms. At 13.78 GB/s it is 31.8 ms; at 10.5 GB/s it is 41.8 ms.
- 20 steps × 37.1 ms = 0.74 s. fp16 takes 74.2 ms per step. int4 without scales takes 18.55 ms.
- 1.3B: 24 × (4d² + 2d² + 2·d·8192) = 553.6M, plus 262.4M = 816.0M, so 69.0 ms per step at int8.
- Correct "at least" framing:
  - 37.1 ms is the typical *achieved* rate from llama.cpp.
  - The hard floor at the measured ceiling is 31.8 ms.
  - The physics floor at theoretical LPDDR4X-4267 × 32-bit (17.07 GB/s) is [derived] 438.5 MB / 17.07 GB/s = **25.7 ms**.
- Effect of target length: for the longest target (Sinhala, about 1.68x English token count; see missed facts), a 20-token English sentence needs about 34 steps. That is [derived] about 1.25 s at 37.1 ms per step.

### batch10-near-free — VERIFIED (derived), with caveats
- Compute check: 2 × 438.5M × 10 = 8.77 GOP, and 8.77 / 614.4 = 14.3 ms.
- Beam 4: 40 rows give 35.1 GOP, which is 57 ms.
- Caveat 1: the comparison sets a *theoretical* compute peak against an *achieved* bandwidth (86% of the ceiling). "Near free" holds only if int8 GEMM efficiency at M=10 exceeds about 14.3 / 37.1 = 39% of peak [derived]. No A76 measurement was found.
- Caveat 2: a shared batch runs until the longest target finishes. On FLORES-200, NLLB-tokenizer output length relative to English is 1.68x for Sinhala, 1.59x for Burmese and 1.48x for Dzongkha. Shorter rows waste compute, and the number of steps is set by Sinhala.

### encode-once — VERIFIED
- 151.0M encoder parameters: 12 × (4d² + 2·d·4096) = 150.99M.
- Compute: 2 × 151.0M × 20 = 6.04 GOP (9.8 ms at peak). Replicated 10 times, it is 60.4 GOP (98 ms).
- NLLB's source sequence carries only the *source* language code. The HF docs say: "Prefix=[src_lang_code], suffix=[eos]" in default mode. The target language is chosen through `forced_bos_token_id`. So the encoder output and the cross-attention K/V do not depend on the target. Source: https://huggingface.co/docs/transformers/model_doc/nllb
- The CTranslate2 Translator API takes `source` plus `target_prefix` per example. Its methods are generate_tokens, score_*, translate_*, load_model and unload_model. None of them runs the encoder alone or reuses encoder outputs. Source: https://opennmt.net/CTranslate2/python/ctranslate2.Translator.html

### vocab-trim-floor — VERIFIED (derived arithmetic). The union size is an assumption.
- 32,000 × 1024 = 32.8M, and 176.2M + 32.8M = 208.9M.
  - int8: 17.7 ms per step. int4: 8.8 ms.
- 64k: 241.7M gives 20.4 ms (int8) and 10.2 ms (int4).
- 16k: 192.6M gives 16.3 ms and 8.1 ms.
- Batch-10 compute at 32k: 4.18 GOP, which is 6.8 ms.
- All of these check.
- The claim that "32k = union used by 10 targets + English" (six scripts) is **not measured**. It is a design assumption.
- After trimming, the 12 decoder layers (176 MB int8, 14.9 ms) dominate each step.
- Stock CTranslate2 already supports dynamic target-vocabulary reduction (`--vocab_mapping` with `use_vmap`); see missed facts.

### marian-shortlist — CORRECTED (vocabulary size)
- Source: https://aclanthology.org/W18-2716.pdf (text extracted locally).
- Shortlist definition, verbatim: "the union of the 100 most frequent target words and the 100 most probable translations for every source word in a batch", created with fast_align.
- Table 2 ("Time to translate newstest2014"; 1s = batch of 1 sentence, 384w = about 384 words):

| Model | 1s (s) | 384w (s) | BLEU |
|---|---|---|---|
| Transf.-base-AAN | 1018.8 | 397.5 | 27.5 |
| +shortlist | 758.1 | 293.7 | 27.5 |

- Test CPU: Xeon Platinum 8175M.
- [derived] Speedups: 1018.8 / 758.1 = 1.344x and 397.5 / 293.7 = 1.353x.
- **Correction:** the paper says "We use 36,000 BPE joint subwords ... a joint vocabulary with tied source, target, and output embeddings". So the vocabulary was **36k, not 32k**.
- Kim et al. 2019 (D19-5632) used a 75 + 75 shortlist over 32,000 words and reported "no loss in quality".

### bergamot-tiny — VERIFIED
- Source: https://www.kheafield.com/papers/edinburgh/wngt20.pdf (Bogoychev et al., WNGT 2020; text extracted).
- Table 1, Tiny: Emb 256, FFN 1536, depth 6/2 tied, vocabulary 32k, 15.7M parameters, 61 MB.
- Teacher (4-model ensemble): WMT19 42.5, WMT1* 36.4.
- Table 3 rows:

| Model | Size | WMT19 | WMT1* | 1-core WPS (fixed) |
|---|---|---|---|---|
| Tiny + 8bit | 17 MB | 41.6 | 32.89 | 3135 |
| Base + 8bit-untuned | 38 MB | 42.5 | 34.29 | 1648 |

- The CPU tracks used a Xeon Platinum 8275CL. The 8-bit backend was intgemm, with the lexical shortlist.
- Caveat: these are throughput figures over a 15M-word batch file on x86 AVX-512. They are not batch-1 latency on ARM.

### firefox-student — VERIFIED
- Source: https://hacks.mozilla.org/2022/06/training-efficient-neural-network-models-for-firefox-translations/ (Evgeny Pavlov, 7 Jun 2022).
- en-pt on Flores:

| Model | Size | Parameters | 1-core decode time | BLEU |
|---|---|---|---|---|
| Teacher | 798 MB | 192.75M | 631 s | 52.5 |
| Student, quantized | 17 MB | 15.7M | 17.9 s | 50.7 |

- [derived] 631 / 17.9 = 35.3x faster.

### tiny-student-step-bytes — CORRECTED (ratio)
- Decoder parameters at d = 256 [derived]:
  - SSRU 2d² = 131,072
  - cross-attention Q/O 2d² = 131,072
  - FFN 2 × 256 × 1536 = 786,432
  - Total 1,048,576
- Adding the output projection: 1.05M + 8.19M = 9.24M, which takes 0.78 ms at 11.82 GB/s.
- With a 300-word shortlist the step reads 1.13 MB. Ten students read 11.3 MB, which takes 0.96 ms.
- Pi 5 cache: 512 KB L2 per core plus 2 MB shared L3, per https://www.raspberrypi.com/products/raspberry-pi-5/
- **Correction:** "about 400x less traffic than NLLB-600M" compares *one* student step (1.13 MB) with one NLLB step (438.5 MB), giving 388x. In the 10-language design, one batch-10 NLLB step serves all 10 targets. The fair comparison is 11.3 MB vs 438.5 MB, which is [derived] **about 39x**.
- Also: if a production student's two decoder layers are untied, the decoder weights double to about 2.1M. Firefox model configs were not checked.

### kasai-deep-shallow — VERIFIED
- Source: https://arxiv.org/abs/2006.10369 (v4, ICLR 2021); text extracted from https://arxiv.org/pdf/2006.10369v4
- Appendix Table 5, WMT14 EN-DE:

| Configuration | BLEU | S1 speedup | Smax speedup |
|---|---|---|---|
| AR 6-6 | 28.3 | 1.0x | 1.0x |
| AR 6-1 | 27.4 | 2.7x | 1.4x |
| AR 12-1 | 28.3 | 2.5x | 1.4x |

- Table 2, WMT14 EN-FR: 12-1 scores 42.04 (S1 2.8x, Smax 1.9x) against 41.98 for 6-6.
- The paper text gives 6-1 as "28.34 vs. 27.39 for ENDE", a loss of 0.95 BLEU.
- Setup: "evaluated on the same single Nvidia V100 GPU", half precision, beam 5, distillation applied to both model families. These are GPU numbers, not CPU.

### quant-quality-small — VERIFIED
- Source: WNGT 2020 Table 3, WMT19 BLEU:

| Model | fp32 | 8-bit | log-4bit |
|---|---|---|---|
| Base | 42.6 | 42.5 (untuned) | 42.3 |
| Tiny | 41.5 | 41.6 | 40.0 |
| Tiny.8k | 40.6 | 39.5 | 37.5 |

- Quoted from the paper: "Small models appear to be more sensitive to quantization than large models".
- Continued training "ran for 5000–7000 mini-batches".
- Kim et al. 2019 (https://aclanthology.org/D19-5632.pdf, text extracted): per-column (mean ± 7σ) quantization: "lose no more than 0.3 BLEU ... only 0.1 BLEU for SSRU-Tied in a base configuration"; min-max per column: "up to 4.0 BLEU".

### kleidiai-dotprod-kernels — VERIFIED
- Source: https://raw.githubusercontent.com/ARM-software/kleidiai/main/docs/microkernel_tables.md
- The tables list neon_dotprod variants for qai8dxp × qsi4c32p, qai8dxp × qsi4cxp and qai8dxp × qsi8cxp, in both 1xN and MxN forms.
- Both example names exist verbatim:
  - `kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8_neon_dotprod`
  - `kai_matmul_clamp_f32_qai8dxp4x4_qsi8cxp4x4_16x4_neon_dotprod`
- f16 × f16 neon_mla kernels exist.
- The CHANGELOG's latest numbered release is v1.35.0: https://raw.githubusercontent.com/ARM-software/kleidiai/main/CHANGELOG.md

### ort-kleidiai-sme2-gated — CORRECTED (the main conclusion is wrong for MatMulNBits)
What checks out:
- ORT v1.22.0 (10 May) release notes: "Integrated KleidiAI into ONNX Runtime/MLAS for enhanced performance on Arm architectures". Source: https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0
- The Arm LP says "When SME2 is detected, MLAS replaces its default kernels with KleidiAI micro-kernels", and lists MlasConv, MlasGemmBatch and MlasDynamicQGemmBatch. Source: https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_onnxruntime_kleidiai_sme2/kleidiai_integration/
- ORT v1.30.0 `cmake/deps.txt` pins `kleidiai ... v1.20.0`. True. Source: https://raw.githubusercontent.com/microsoft/onnxruntime/v1.30.0/cmake/deps.txt

What is wrong:
- **MatMulNBits gets KleidiAI on A76.** ORT's KleidiAI QNBitGemm backend, `onnxruntime/core/mlas/lib/kleidiai/qnbitgemm_kleidiai.cpp`, is selected by `cpuid.HasArm_SME2() || cpuid.HasArmNeon_I8MM() || cpuid.HasArmNeonDot()`. It applies to 4-bit weights, `SQNBIT_CompInt8` (`accuracy_level=4`), BlkLen 32/64/128/256 and K % BlkLen == 0. The file exists in both release tags:
  - https://raw.githubusercontent.com/microsoft/onnxruntime/v1.30.0/onnxruntime/core/mlas/lib/kleidiai/qnbitgemm_kleidiai.cpp
  - https://raw.githubusercontent.com/microsoft/onnxruntime/v1.32.0/onnxruntime/core/mlas/lib/kleidiai/qnbitgemm_kleidiai.cpp
- **A DotProd-only core gets the neon_dotprod kernels.** In `kai_ukernel_interface.cpp` at v1.30.0, a core with neither SME2 nor I8MM (the A76) falls through to:
  - GEMM: `kai_matmul_clamp_f32_qai8dxp4x4_qsi4c32p4x4_16x4_neon_dotprod`
  - GEMV: `kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4x4_1x4_neon_dotprod`
  - Asymmetric int4 (main branch): the qsi8d32p × qai4c32p dotprod variants.
  - Source: https://raw.githubusercontent.com/microsoft/onnxruntime/v1.30.0/onnxruntime/core/mlas/lib/kleidiai/kai_ukernel_interface.cpp
- **Standard builds include KleidiAI.** The CMake option defaults OFF, but `tools/ci_build/build.py` adds `-Donnxruntime_USE_KLEIDIAI=ON` unless `--no_kleidiai` is passed. Source: https://raw.githubusercontent.com/microsoft/onnxruntime/v1.30.0/tools/ci_build/build.py
- **The version facts are outdated.** ORT v1.31.0 (09 Oct 2026) "Updated KleidiAI to 1.30.0", and ORT **v1.32.0 (13 Nov 2026)** is current. Its deps.txt pins KleidiAI v1.30.0.
  - https://github.com/microsoft/onnxruntime/releases/tag/v1.31.0
  - https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0
  - https://raw.githubusercontent.com/microsoft/onnxruntime/v1.32.0/cmake/deps.txt
- **Unverified:** "SMMLA up to 1.33x over UDOT on Graviton3" comes only from DeepWiki or semanticdiff mirrors. DeepWiki returned HTTP 429 when I tried to fetch it.
- **Not found:** any A76 measurement comparing the KleidiAI dotprod path with MLAS's native NEON SQNBit kernels.
- Corrected conclusion: on Pi 5, int4 MatMulNBits (symmetric, accuracy_level=4) *does* run KleidiAI DotProd micro-kernels in stock ORT 1.30-1.32. Only the SGEMM, Conv, dynamic-QGEMM and HGEMM KleidiAI paths are gated on SME/SME2.

### ct2-arm-backend — VERIFIED
- Build script: https://raw.githubusercontent.com/OpenNMT/CTranslate2/master/python/tools/prepare_build_environment_linux.sh
  - aarch64 branch: OpenBLAS 0.3.26 built with `TARGET=ARMV8`, `USE_OPENMP=1`; CMake flags `WITH_OPENBLAS=ON`, `WITH_RUY=ON`, `OPENMP_RUNTIME=COMP`, `WITH_MKL=OFF`.
  - The aarch64 branch sets no `-march`. The only CPU flag in the script is `-msse4.1`, on x86.
- Quantization docs: https://opennmt.net/CTranslate2/quantization.html
  - On ARM64, int8, int8_float16 and int8_bfloat16 all map to int8_float32. float16 and bfloat16 map to float32.
  - The scheme is symmetric with a per-row scale of 127 / max|row|.
  - 4-bit AWQ is supported only on NVIDIA GPUs (compute capability ≥ 7.5).
- Ruy dispatch: https://raw.githubusercontent.com/google/ruy/master/ruy/path.h has `kDefaultArchPaths = Path::kNeon | Path::kNeonDotprod` on NEON64, and the path is chosen at runtime.
- What the finding missed: CT2 *can* restrict the output vocabulary, via `--vocab_mapping` at conversion and `use_vmap` at translation (see missed facts).

### ort-threading-defaults — VERIFIED
- Source: https://onnxruntime.ai/docs/performance/tune-performance/threading.html
- Default intra-op threads: "INTRA Threads Total = Number of physical CPU Cores". The main thread is not affinitized; the extra threads are.
- Spinning: "Default: 1 (Enabled)", described as "Provides faster inference but consumes more CPU cycles, resources, and power". The page shows `session.intra_op.allow_spinning` / `session.inter_op.allow_spinning` set to "0" to turn it off.
- Parallel sessions: the page suggests intra-op pools "run on separate cores to avoid contention", or a global intra-op pool. Affinity example: `session.intra_op_thread_affinities` = '1;2'.

### pi5-sdram-banklow-bw — CORRECTED
- The report is quoted accurately. LinuxGizmos (Giorgio Mendoza, Oct 6, 2026) reports Hellomatik's claim that SDRAM_BANKLOW=1 raised read bandwidth "from 8.3GB/s to 12.5GB/s per board" on 16 GB Pi 5 boards. No tool is named. PMU counters showed about 11.4 GB/s of sustained DRAM traffic per node. The work is not independently reproduced. Source: https://linuxgizmos.com/raspberry-pi-5-cluster-runs-qwen3-30b-a3b-at-15-tokens-s-on-cpu/
- Geerling (Dec 2, 2024) recommended `SDRAM_BANKLOW=1` for Pi 5 (3 for Pi 4) via `rpi-eeprom-config`. Source: https://www.jeffgeerling.com/blog/2024/raspberry-pi-boosts-pi-5-performance-sdram-tuning/
- **Correction:** the official rpi-eeprom firmware-2712 release notes include "**2024-12-07: Enable banklow (and so NUMA) by default** ... banklow=1 (2712) and banklow=3 (2711) give the best performance". Source: https://raw.githubusercontent.com/raspberrypi/rpi-eeprom/master/firmware-2712/release-notes.md
- Later SDRAM-related entries in the same notes:
  - 2025-01-13: "Improved SDRAM refresh timings for Pi5 - 16GB"
  - 2025-10-17: background refresh enabled on 2712d0, "minor performance benefit"
  - 2026-09-24: SDRAM initialisation starts with worst-case (high-temperature) refresh settings
- What this means: a Pi 5 with a bootloader from Dec 2024 or later is already in the "after" state. The Arm LP's 13.78 GB/s ceiling was measured on stock settings (Nov 2026). The +51% applies only to stale EEPROMs or overridden settings. The action is to keep the EEPROM updated and verify that dmesg shows `interleave:0-7`. No extra tuning headroom should be budgeted.
- Hellomatik's 8.3 GB/s "before" figure on 16 GB boards that shipped with 2025 bootloaders is itself unexplained.

### piper-rtf-pi4 — VERIFIED
- Source: https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html
- Real-time factor on a Raspberry Pi 4 Model B Rev 1.5:

| Model | 1 thread | 2 threads | 3 threads | 4 threads | Size |
|---|---|---|---|---|---|
| lessac-medium | 0.774 | 0.482 | 0.390 | 0.357 | 61 MB |
| libritts_r-medium | 0.790 | 0.493 | 0.392 | 0.357 | 75 MB |
| vits-ljs | 6.057 | 3.517 | 2.535 | 2.206 | 109 MB |

- The page has **no Pi 5 numbers**. I could not run a further search for Pi 5 Piper RTF because the budget was exhausted.

### latency-budget — VERIFIED (derived), with a caveat
- Arithmetic: 1000 − 560 = 440 ms, and 440 / 37.1 = 11.86, so at most 11 full steps. 20 × 37.1 = 742 ms > 440 ms. 20 × 8.8 = 176 ms.
- **Caveat:** "20-token output" understates the work for the longest targets. Using the FLORES-200 NLLB-tokenizer ratios, a 20-token English source means about 34 output tokens for Sinhala [derived: 20 × 1.684].
  - At the 37.1 ms int8 full-vocabulary rate, that is 1.25 s.
  - At 17.7 ms (32k-vocabulary int8), 0.60 s.
  - At 8.8 ms (32k-vocabulary int4), 0.30 s.
  - With students (about 1 ms per step), about 34 ms.
- The conclusion (trim + int4, or students, plus streaming) still holds. The int4 + trim margin is thinner than stated once ASR and TTS share the memory bus.

---

## Non-critical findings checked (10)

| id | verdict | evidence |
|---|---|---|
| pi5-mem-theoretical | verified | The product page says "LPDDR4X-4267 SDRAM". The Arm LP says "LPDDR4X, 32-bit interface". [derived] 4267e6 × 4 B = 17.07 GB/s; 13.78 / 17.07 = 81%. |
| llamacpp-repack-a76 | verified (repack part) | In repack.cpp (master, fetched 2026-12-16), Q4_0 on NEON + dotprod gives `q4_0_4x4_q8_0`, Q4_K on NEON + dotprod gives `q4_K_8x4_q8_K`, and the i8mm paths give 4x8/8x8. I did not re-check the KleidiAI table in kernels.cpp. |
| ort-int8-vs-fp32-pi5 | verified | arXiv 2609.16085 (Shin, 14 Sep 2026), Table 2: "Cortex-A76 (Raspberry Pi 5) / SDOT / 144.95→79.08 ms / 1.83× faster" on ORT 1.28.0; A53 (i.MX8M-Nano, ORT 1.17.1) went 680.20→1123.02 ms, 1.65× slower. These are single-run p50 values. |
| pi5-sdram-numa-gb6 | verified | Geerling table: 833/1805 default, 899/2169 with SDRAM + NUMA, 1153/2468 at 3.2 GHz. The post's own percentages are inconsistent. The interleave:0-7 dmesg check is in the post. |
| pi5-oc-thermal-governor | verified | config.txt docs: Pi 5 default arm_freq 2400 and sdram_freq 4267; temp_limit default 85 °C; "between 80°C and 85°C, the Arm cores will be throttled back"; force_turbo + over_voltage "might set the warranty bit"; powersave governor at boot, switched to ondemand. Geerling: about 20 boards, about half reached 3.0 GHz. |
| ssru-tied-decoder | verified | Kim 2019: SSRU "does not affect BLEU much (within 0.2 per cent)" and gives faster CPU decoding; SSRU-Tied "1.39x speed up and a small drop of 0.2 BLEU"; Table 2 "8-bit FBGEMM 1.89 (1.36)" at batch 1 vs a float32 MKL baseline. |
| head-pruning | verified | WNGT 2020: "pruned 36 of the 48 heads"; "speed-up is about 10% on CPU with 75% encoder heads removed"; "average 0.4 BLEU loss"; GPU "15% speed-up ... losing 0.1 BLEU". |
| wngt-multicore-bw | verified | WNGT 2020 §5.3: "24 processes with 2 threads each"; mini-batch 32; "The code profile under VTune revealed that the performance was limited by memory bandwidth, hence, the Hyperthreads ... were not put into use". |
| specdec-seq2seq | verified | Leviathan et al. (https://ar5iv.labs.arxiv.org/html/2211.17192) Table 2, EnDe with T5-small drafter: T=0, γ=7, α=0.75 gives 3.4X; T=1, γ=7, α=0.62 gives 2.6X; batch 1 on a single TPU-v4. [derived] (7+1) × 10 rows × 2 × 438.5M = 70.2 GOP, which checks. |
| vocab-trim-quality | verified (abstract level) | arXiv 2608.03480 (Aliane et al., 4 Aug 2026): models M2M100, **NLLB-200** and mBART-50; EN-AR; vocabulary cut from more than 128k to about 10k; about 60% memory saving "without any loss in performance" in a framework that includes fine-tuning. The pruned + fine-tuned M2M100 scores BLEU 42.04 vs 44.59 for the bilingual OPUS-MT (COMET 0.8730 vs 0.7911). The NLLB snippet (26.43 vs 26.82) is still unverified. |

---

## Decision-critical facts the researcher missed

1. **ORT int4 MatMulNBits uses KleidiAI DotProd micro-kernels on A76** (ORT 1.30.0 through 1.32.0, KleidiAI enabled by default through build.py). Exporting the int4 ASR and MT ONNX models as *symmetric*, `accuracy_level=4`, BlkLen 32-256 lands on `kai_matmul_clamp_f32_qai8dxp{1x4,4x4}_qsi4c32p4x4_*_neon_dotprod`. Sources: the v1.30.0 and v1.32.0 qnbitgemm_kleidiai.cpp, the v1.30.0 kai_ukernel_interface.cpp and build.py, all linked above.
2. **ORT v1.32.0 (13 Nov 2026) is current and pins KleidiAI v1.30.0.** v1.31.0 (09 Oct 2026) "Updated KleidiAI to 1.30.0". "ORT 1.30.0 / KleidiAI v1.20.0" is stale.
3. **Pi 5 bootloader enables banklow=1 and NUMA by default since 2024-12-07**, with further SDRAM refresh improvements for 16 GB boards in 2025-01-13 and 2025-10-17. Firmware tuning headroom is about zero on current EEPROMs. Source: rpi-eeprom firmware-2712 release-notes.md.
4. **NLLB output length differs by target language.** Total NLLB-200 (distilled-600M tokenizer) token counts over the same FLORES-200 sentences, relative to English (59,548 tokens), from https://raw.githubusercontent.com/AleksandarPetrov/tokenization-fairness/main/assets/tokenization_lengths_validated.csv. The tokenizer is defined in compute/tokenizer_interface.py as `FacebookAI_NLLB` = facebook/nllb-200-distilled-600M. [derived] ratios:

| Language | Tokens | Ratio to English |
|---|---|---|
| Sinhala | 100,270 | **1.684** |
| Burmese | 94,542 | **1.588** |
| Dzongkha | 88,039 | **1.478** |
| French | 80,419 | 1.350 |
| Urdu | 77,541 | 1.302 |
| Afrikaans | 72,721 | 1.221 |
| Vietnamese | 70,310 | 1.181 |
| Nepali | 70,172 | 1.178 |
| Swahili | 67,337 | 1.131 |
| Standard Malay | 57,306 | 0.962 |

   A batched 10-target decode runs about 1.7x as many steps as the English token count.
5. **Stock CTranslate2 already supports dynamic output-vocabulary reduction (vmap).** "The target vocabulary can be dynamically reduced to increase the translation speed". It works through a source-n-gram-to-target-token mapping file passed with `--vocab_mapping` at conversion and enabled with `use_vmap` at translation. Source: https://opennmt.net/CTranslate2/translation.html. No NLLB vmap is published. An OpenNMT forum thread on building one for M2M100 ends without a working recipe: https://forum.opennmt.net/t/ctranslate2-generate-a-vocabulary-mapping-file-of-m2m100/4824
6. **NLLB-200 is licensed CC-BY-NC-4.0** and is "a research model and is not released for production deployment". It was trained on inputs of at most 512 tokens. This affects a shipped device, and any student distilled from NLLB outputs needs a licensing review. Source: https://huggingface.co/facebook/nllb-200-distilled-600M
7. **The GNU OpenMP spin-wait default matters for CT2.** CT2's aarch64 wheels use `OPENMP_RUNTIME=COMP` (libgomp). With `OMP_WAIT_POLICY` unset, libgomp threads busy-wait for 300,000 spins: 30 billion if the policy is ACTIVE, 0 if PASSIVE, and 100 when threads outnumber CPUs. When MT shares 4 cores with ASR and TTS, set `OMP_WAIT_POLICY=PASSIVE` or a small `GOMP_SPINCOUNT`, alongside ORT `allow_spinning=0`. Source: https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html

## Not found / not checked
- Pi 5 Piper or VITS RTF, and Pi 5 NLLB/CT2 latency: searches could not be run because the budget was exhausted.
- An A76 benchmark comparing KleidiAI dotprod MatMulNBits with MLAS native SQNBit kernels: not found.
- The ORT SMMLA "up to 1.33x on Graviton3" figure: not confirmed from a primary source.
- Non-critical findings I did not check: pi5-pages-rt, asr-bandwidth-share, xnnpack-neondot, kleidiai-gains-not-a76 (only the Arm blog's ">20% prefill on Galaxy S24+" part was seen, at https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/bringing-generative-ai-to-the-masses-with-executorch-and-kleidiai; Aug 13, 2025, no Pi 5 numbers), and geerling-llama32-3b.
