# accel_sbc: adversarial fact-check (2026-12-16)

Scope: every critical finding (22) plus 13 non-critical findings. For each one I went back to a primary source on my own, and checked the number, units, board, model variant and date.

Method notes:
- The session-wide WebSearch budget ran out partway through. Everything after that point was checked by fetching known primary URLs directly with WebFetch.
- sbc-bench raw result files were piped through `curl | grep` without saving anything to disk.
- Nothing was run locally beyond those text greps.
- "derived" means I redid the arithmetic myself; the inputs are listed next to it.

## Summary

| id | status | one-line reason |
|---|---|---|
| hailo10h-llm-decode | verified | MODELS.rst and the Hailo blog match exactly |
| hailo10h-whisper | verified | Tiny 47.4 / Base 25.2 / Small 10.44 / Medium 4.44 TPS; TTFT listed as 0.0 (encoder time not given) |
| hailo10h-vs-pi-cpu | verified | CNX table and Geerling quote match; ratio 1.27-1.92x (derived) |
| upton-bandwidth | verified | CNX wording confirmed. The raspberrypi.com post was written by Hailo, so it is a vendor claim |
| hailo-no-custom-llm | **corrected** | "No custom LLM; LoRA only" holds (reply dated 2026-06-25), but users can and do compile encoder-decoder Whisper with DFC (hailo-whisper) |
| ai-hat2-spec-price | verified | $130 → $200, 40/20 TOPS, 8 GB LPDDR4X, Gen3 x1, NVMe needs a PCIe switch, 7.2-7.6 W vs 10.2-10.6 W |
| pi5-bandwidth | verified | "32-bit LPDDR4X ... up to 17 GB/s"; memcpy 5,270-6,025 MB/s |
| nllb-bytes-per-step | verified | Configs and arithmetic re-done: 438.5M / 816.0M / 209.7M |
| mt-decode-floors | verified (derived, lower bounds) | Every input and quotient re-checked. Caveats below: RK3588 LPDDR5 gives no gain in practice; achieved bandwidth is below peak |
| cpu-compute-bound-batch10 | **unverifiable** | Arithmetic is correct. The 64 int8 ops/cycle/core figure for A76 (2x SDOT per cycle) could not be confirmed from an Arm document |
| orin-nano-super-spec-price | **corrected** | Specs and $399 price verified (NVIDIA FAQ). The sbc-bench 6,730/20,240 row is the pre-Super Orin Nano (2023, 1.51 GHz, kernel 5.10) |
| orin-nano-super-llm | **corrected** | NVIDIA table verified. The forum reproduction is wrong: Qwen2.5-7B reached 15.42 → 16.26, not 19.23, and staff suggested only jetson_clocks |
| riva-orin-status | verified (with nuance) | The 9 GB NMT figure is at batch 8 (2.19.0). On Thor, batch 1 needs 4.7 GB |
| nemo-speech-cpp | verified | NGC tag 26.10, 2026-11-20, amd64+arm64, ggml; staff said "verified on Jetpack 7.2+Orin" |
| ctranslate2-nllb-jetson | verified | Architecture list and AArch64 support confirmed. There is no official CUDA arm64 wheel on PyPI (a build is required) |
| orin-nx-16 | verified | 157 TOPS sparse, 16 GB 128-bit 102.4 GB/s, 10-40 W, $999 (1KU+) |
| rk3588-rkllm | **corrected** | All speed rows exact. "Context 2048" is one article's conversion setting; RKLLM v1.2.0 raised the maximum to 16K |
| rk-model-zoo-speech | verified | All four RTFs exact; NPU noise input [1,192,400] with fixed seed 42 |
| rk3588-bandwidth | verified | 4x16-bit bus; STREAM ~21-22, Triad 21.53 → 11.75 under contention; sbc-bench memcpy 9.17-13.63 GB/s |
| rk-nmt-npu | verified | lite_transformer README timings exact (the README does not name the platform) |
| dx-m1 | verified (with notes) | All LLM and STT numbers exact. Memory is "up to 8GB" (4 GB in the benchmark); LLM SW v0.4.3 alpha |
| memryx-mx3-capacity | verified | 10.5 MB weights / 10.5M INT8 params per chip; M.2 has 4 chips, Gen3 x2, 12.97 W |
| orin-nano-2 (nc) | verified | 78 TOPS, 8 GB, 8-core, H1 2027; STH: LPDDR5X-7500 at 120 GB/s, 15-40 W |
| whisper-trt-orin (nc) | verified | tiny.en 0.64 s, base.en 0.86 s / 439 MB, faster-whisper 0.85 s |
| rk3588-whisper-radxa (nc) | verified | rknn-toolkit2 2.3.2, [1,80,2000], 1,372.85 ms / 5.855 s |
| coral-limits (nc) | verified | "4 TOPS, using only 2 watts"; TFLite only; static 1-3D tensors |
| qcs6490-whisper-llm (nc) | verified | Current card: QCS6490 enc 239.2 ms / dec 23.58 ms; Q6A Qwen2.5-0.5B 24.33 tok/s |
| dragon-q8b (nc) | verified | memcpy 14.1-17.0, memset 37.6-42.1 GB/s; idle 5.9-6.0 W, stress 27.7-29.1 W; 16 GB $329 |
| genio-720 (nc) | verified | x32 LP4X-4266 / x32 LP5(X)-6400; Llama3.2-1B 400.57/24.92 tok/s ("representative") |
| n100 (nc) | verified | Intel ARK: 1 channel, DDR4-3200/DDR5-4800/LPDDR5-4800, 6 W; memcpy 10,920 / 8,140 |
| cix-p1-orion-o6 (nc) | verified | 128-bit LPDDR5-5500, 30 TOPS, Mini-ITX, ≥65 W PSU; sbc-bench 16,880/48,030 |
| thor (nc) | verified | T4000: 1,536-core, 12x V3AE, 64 GB 256-bit 273 GB/s, 40-70 W, $2,999 (1KU+). See missed #1 (languages) |
| hailo10h-m2 (nc) | verified | Hailo: 40/20 TOPS, 2.5 W, 4/8 GB LPDDR4/4X, Gen3 x4. UP Board lists 2 GB/8 GB LPDDR4 at 4266 MT/s |
| rk3576-bandwidth (nc) | verified | ROCK 4D 5,210/15,450; Luckfox 4,680/15,770; Flipper One 5,110/15,710 |
| rk182x (nc) | verified | 20 TOPS, 2.5/5 GB, SO-DIMM, $889/$1,029 kits, 59-180 tok/s; RK3668 "up to 90GB/s usable" with LPDDR6 |

---

## Critical findings: details

### hailo10h-llm-decode: VERIFIED
- Source: https://raw.githubusercontent.com/hailo-ai/hailo_model_zoo_genai/main/docs/MODELS.rst
- Rows (context 2048, Hailo-10H), TTFT s / TPS:
  - Llama3.2-1B-Instruct: 0.35 / 9.82, A8W4
  - Qwen2-1.5B-Instruct: 0.32 / 8.02
  - Qwen2.5-1.5B-Instruct: 0.37 / 7.32
  - Qwen3-1.7B: 0.62 / 4.72
  - Qwen3-4B-Instruct-2507: 1.53 / 2.07, A16W4
  - Gemma4-E2B-Instruct: 0.55 / 5.47, A16W4
- Version: the repo README carries a "HailoRT-5.5.0" badge (https://github.com/hailo-ai/hailo_model_zoo_genai). MODELS.rst says "Some of the precompiled models are compatible only with v5.5.0."
- Gap: no host, prompt length or measurement method is given for TTFT or TPS.
- Hailo blog, "July 29th, 2025": Qwen2-1.5B-Instruct "289ms for 96 input tokens", TPS "9.45", "2.1W".
  - Weights "Static, 4-bit symmetric, group-wise"; activations and KV cache "Static, 8-bit asymmetric, per-tensor".
  - https://hailo.ai/blog/bringing-generative-ai-to-the-edge-llm-on-hailo-10h/
- Derived (as in the claim): 300 tokens / 9.82 tok/s = 30.5 s at batch 1.

### hailo10h-whisper: VERIFIED
- Same MODELS.rst. TPS: Whisper-Tiny 47.4, Base 25.2, Small 10.44, Medium 4.44.
- TTFT is listed as "0.0" for all of them, so encoder latency really is not given.
- Whisper-Medium needs HailoRT >5.4.0 and does not fit in 2 GB DRAM.
- Derived: 15/10.44 = 1.437 s and 15/25.2 = 0.595 s. Arithmetic correct.

### hailo10h-vs-pi-cpu: VERIFIED
- Source: CNX, 2026-01-20. https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/
- Setup:
  - Hailo side: Pi 5 **2 GB**, "Firmware Version: 5.1.1", hailo-ollama 5.1.1.
  - CPU side: **CM5 dev kit (BCM2712, 4 GB)** running Ollama 0.14.2.
- Hailo vs CPU tok/s:
  - DeepSeek-R1 1.5B: 6.72 vs 9.04
  - Qwen2 1.5B: 5.89 vs 11.29
  - Llama3.2 3B: 2.60 vs 4.78
  - Qwen2.5 1.5B: 6.74 vs 11.73
  - Qwen2.5-Coder 1.5B: 8.06 vs 10.26
- Derived ratios CPU/Hailo: 1.35, 1.92, 1.84, 1.74, 1.27 (range 1.27-1.92x).
- Caveat from CNX: "results on the Hailo-10H might include the prompt evaluation time", so Hailo's real decode may be slightly higher.
- Also note: CNX measured Qwen2-1.5B at 5.89 tok/s vs 8.02 in Hailo's zoo and 9.45 in Hailo's blog. Vendor numbers run ahead of independent ones; the firmware differs (5.1.1 vs 5.5.0).
- Geerling, Jan 15 2026, "8 gig Pi 5": "The Pi's built-in CPU trounces the Hailo 10H." https://jeffgeerling.com/blog/2026/raspberry-pi-ai-hat-2

### upton-bandwidth: VERIFIED (attribution note)
- CNX text: Upton "explained that it's not surprising that the tokens-per-second figure is similar ... as this is memory-bandwidth limited, and Raspberry Pi 5 and Hailo-10 have similar memory subsystems (LPDDR4X-4267)." This is CNX reporting what Upton told them.
- raspberrypi.com post (datePublished 2026-02-25): https://www.raspberrypi.com/news/when-and-why-you-might-need-the-raspberry-pi-ai-hat-plus-2/
  - It opens "Our friends at Hailo wrote this article", so the TBT sentence and the benchmark are a **Hailo-authored vendor claim**, not a Raspberry Pi measurement.
  - Footnote: "Example benchmark figures for 96 prefill tokens, measured on the CPU using llama.cpp". QWEN2.5-1.5B-4int: Pi 5 CPU 2039 ms vs Hailo-10H 320 ms.

### hailo-no-custom-llm: CORRECTED
- Confirmed:
  - https://community.hailo.ai/t/is-there-a-documented-flow-for-compiling-a-custom-fine-tuned-llm-to-the-hailo-10h-llm-pipeline/19497: Klaus_Koschinsky, **2026-06-25** (not undated): "At the moment, it is not possible to compile your own LLM for Hailo. However, we do support LoRA". The page shows no staff badge.
  - Community compiler: Leo_Nonnenmacher, 2026-08-24, a "25M-parameter LLaMA2-style model". It drives Hailo's own DFC LLM flow (the compiler is "not redistributed"). "Multi-token generation through the KV-cache path still degrades." https://community.hailo.ai/t/i-compiled-an-llm-for-the-hailo-10h/19685
  - DFC is x86-only: pierrem, 2025-06-26: "the SDK (i.e. the DataFlow Compiler) can run only on an x86 machine, not on the Pi." https://community.hailo.ai/t/automatic-speech-recognition-pipeline-with-whisper-model/13127
  - Transformer decoder parse failure (2025-02-08/11): GatherElements, TopK, ReduceMax unsupported. The post says Hailo-8L and the reply says Hailo-8. https://community.hailo.ai/t/parse-transformer-decoder/11480
  - Hailo-8/8L use host memory: Raspberry Pi docs, AI HAT+: "Uses the memory on a Raspberry Pi 5". https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html
- Wrong or overstated: "no custom encoder-decoder compile".
  - Hailo publishes user-side scripts to "export, convert and evaluate" Whisper tiny/base, an **encoder-decoder**, for Hailo-8/8L/10H: "Use DFC v3.x for Hailo-8/8L, or DFC 5.x for Hailo-10H". https://github.com/hailocs/hailo-whisper
  - Constraints, from https://raw.githubusercontent.com/hailocs/hailo-whisper/main/docs/Conversion.md:
    - for base, "the script decreases the input size to 5 seconds, otherwise the model will not compile";
    - the decoder ONNX is fixed-length ("...decoder-10s-seq-32.onnx");
    - embedding operators "must run on the host CPU";
    - `--hw-arch hailo8|hailo8l|hailo10h`.
- Corrected statement: custom **LLMs** cannot go through the GenAI flow (LoRA only, per a non-badged community reply on 2026-06-25). Small encoder-decoder transformers (Whisper-base, ~74M params) can be compiled by users with tight fixed-shape limits. So a Marian/Opus-MT-class (~75M) MT on Hailo is **unproven, not impossible**. NLLB-600M has no shown path.

### ai-hat2-spec-price: VERIFIED
- Price:
  - "Available now for $200": https://www.raspberrypi.com/products/ai-hat-plus-2/ (the page also says "40 TOPS (INT4)" and "8GB of on-board RAM").
  - heise, 2026-01-15: "The list price of the AI HAT+ 2 is initially $130 due to high RAM prices."
  - heise also gives Int8 20 TOPS, Int4 40 TOPS, 8 GB LPDDR4X and 2.5 W. https://heise.de/-11136612
- Link: CNX launch article: "PCIe Gen3 x1 FPC connector", "$130". https://www.cnx-software.com/2026/01/15/raspberry-pi-ai-hat-2-targets-generative-ai-llm-vlm-with-hailo-10h-accelerator/
- NVMe: CNX review: "we can't use an NVMe SSD with the AI HAT+ 2 unless you add another HAT with a PCIe switch".
- Power:
  - Geerling: "The chip runs at a maximum of 3W".
  - CNX system power on DeepSeek-R1 1.5B: Pi 5 2 GB + HAT 7.2-7.6 W vs CM5 devkit CPU 10.2-10.6 W.
- Earlier products:
  - AI Kit: "no longer in production ... purchase the Raspberry Pi AI HAT+"; Hailo-8L, 13 TOPS. https://www.raspberrypi.com/products/ai-kit/
  - AI Kit at $70 in June 2024: TechCrunch and RPi news (search results).
  - AI HAT+: $70 / $110 for 13 / 26 TOPS (TechCrunch, 2024-10-24). RPi docs list LLM support as "Not supported".

### pi5-bandwidth: VERIFIED
- RPi docs: "quad-core Arm Cortex-A76 ... up to 2.4 GHz"; "A 32-bit LPDDR4X memory interface provides up to 17 GB/s of memory bandwidth". https://www.raspberrypi.com/documentation/computers/processors.html
  - Derived check: 4267 MT/s x 4 B = 17.07 GB/s.
- sbc-bench Results.md, Pi 5 B at 2400 MHz: memcpy 5,270 / 6,025 and memset 14,060 / 9,985 MB/s. Matches.
- Extra, not in the finding: single-thread read scan ("libc memchr scan") is **13,792 MB/s** (2024-01-27, results/Au3jaA.txt) and **14,859 MB/s** (2025-01-09, results/8-NK.txt).
  - That is 81-87% of the 17.07 GB/s peak (derived).
  - memcpy is a poor proxy for weight streaming, which is read-only. See missed #2.

### nllb-bytes-per-step: VERIFIED (derived)
- Configs:
  - nllb-200-distilled-600M: d_model 1024, 12+12 layers, FFN 4096, vocab 256,206. https://huggingface.co/facebook/nllb-200-distilled-600M/raw/main/config.json
  - nllb-200-distilled-1.3B: d_model 1024, 24+24 layers, FFN 8192, vocab 256,206. https://huggingface.co/facebook/nllb-200-distilled-1.3B/raw/main/config.json
- Arithmetic re-done:
  - 600M per decoder layer: 4,194,304 + 2,097,152 + 8,388,608 = 14,680,064. Times 12 = 176,160,768. Plus 262,354,944 (256,206 x 1024) = **438,515,712**.
  - 1.3B per layer: 23,068,672. Times 24 = 553,648,128. Plus 262,354,944 = **816,003,072**.
  - 32,768-row shortlist on 600M: 33,554,432 + 176,160,768 = **209,715,200**.
- Treating cross-attention K/V as cached per sequence is correct.
- Caveat: the step count is set by the longest target in the batch, and that length depends on the language. Not verified here.

### mt-decode-floors: VERIFIED as derived lower bounds
Every quotient re-computed: 0.4385 GB / BW x 50.

| Platform | Peak bandwidth | Floor |
|---|---|---|
| Pi 5 | 17 | 1.290 s |
| RK3588 LPDDR4X | 33.79 | 0.649 s |
| RK3588 LPDDR5 | 43.78 | 0.501 s |
| RK3588, measured STREAM | 21.5 | 1.020 s |
| Genio 720 | 25.6 | 0.856 s |
| N100 | 38.4 | 0.571 s |
| CIX P1 | 88 | 0.249 s |
| Orin | 102 | 0.215 s |
| Orin, effective | 80 | 0.274 s |
| Orin Nano 2 | 120 | 0.183 s |
| Thor | 273 | 0.080 s |

Inputs checked:
- Pi 5: RPi docs.
- RK3588 rates: Radxa forum. "on 5B it's 4224 MT/s" (https://forum.radxa.com/t/rock-5a-lpddr4x-memory-bandwidth/19293); tkaiser: "RK3588 with LPDDR5 at just 5472 MT/s" (https://forum.radxa.com/t/rock-5-in-itx-form-factor/20005?page=3). Bus is 4x16-bit.
- Genio 720: "x32 LP5(X)-6400". https://www.mediatek.com/products/iot/genio-iot/genio-720
- N100: ARK, 1 channel, DDR5-4800.
- CIX P1: Radxa "128-bit", "5500 MT/s". https://docs.radxa.com/en/orion/o6
- Orin: NVIDIA blog, 102 GB/s.
- Orin Nano 2: STH, 120 GB/s.
- Thor: NVIDIA, 273 GB/s.

Caveats:
1. tkaiser: "LPDDR5 @ 2736 MHz is not significantly faster than LPDDR4X @ 2112 MHz". The 0.50 s RK3588 LPDDR5 floor is not realized in practice.
2. Achieved bandwidth sits well below peak:
   - Orin independent reproduction implies 72-78 GB/s, so 0.28-0.30 s (derived; see orin-nano-super-llm).
   - Pi 5 single-thread read 14.86 GB/s gives 1.475 s (derived).
3. The 50-step assumption has no source.

### cpu-compute-bound-batch10: UNVERIFIABLE (arithmetic correct; one assumption unconfirmed)
- Arithmetic:
  - 2 x 438.5M x 300 = 263.1 GOP; with shortlist 125.8 GOP.
  - 4 x 2.4 GHz x 64 = 614.4 GOPS, so 0.428 s.
  - 845 GOPS gives 0.311 s.
  - 263.1 GOP / 17 TFLOPS = 15.5 ms.
- Orin 17 TFLOPS is the dense FP16 Tensor figure: NVIDIA lists "GPU Tensor Core FP16 33 sparse / 17 dense" for Orin Nano Super. https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/
- The 64 int8 ops/cycle/core figure (2x 128-bit SDOT per cycle) is still unconfirmed:
  - The Arm Cortex-A76 SOG could not be fetched (404).
  - The LLVM Neoverse N1 model (an A76 derivative) confirms two FP/ASIMD pipes (N1UnitV0/V1) but has no SDOT entry. https://raw.githubusercontent.com/llvm/llvm-project/main/llvm/lib/Target/AArch64/AArch64SchedNeoverseN1.td
- RK3588 A76 clocks measured by sbc-bench are 2,250-2,400 MHz (PVTM), so 845 GOPS is an upper bound.

### orin-nano-super-spec-price: CORRECTED (one sub-claim)
- NVIDIA blog, Dec 17 2024 (https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/):
  - 1,024 CUDA / 32 Tensor cores at 1,020 MHz;
  - 67 sparse / 33 dense INT8 TOPS; 17 TFLOPS FP16;
  - 6x A78AE at 1.7 GHz; 8 GB 128-bit LPDDR5 at 102 GB/s;
  - 7/15/25 W; "$249".
  - Mode: "Mode 2 is MAXN mode, which brings the super performance", via `sudo nvpmodel -m 2`.
  - The blog bullets say 65 GB/s for the original kit, while its Table 1 says 68 GB/s.
- Price:
  - NVIDIA Jetson FAQ, live 2026-12-16: "Jetson Orin Nano Super Developer Kit | $399". https://developer.nvidia.com/embedded/faq
  - Notebookcheck, 2026-07-22: https://www.notebookcheck.net/Nvidia-quietly-increases-Jetson-prices-by-up-to-101.1348323.0.html
  - hwbusters, 2026-07-21: https://hwbusters.com/news/nvidia-jetson-prices-jump-up-to-101-the-249-orin-nano-super-is-now-399/
- **Correction:**
  - The sbc-bench row with 6,730/20,240 MB/s is "Jetson Orin Nano", sbc-bench v0.9.41, **2023-05-09**, CPU **1510 MHz**, kernel 5.10 / Focal. That is JetPack 5 on the pre-Super, 68 GB/s configuration, not Super.
  - Single-core sbc-bench figures also don't measure SoC DRAM bandwidth. Orin NX (AAEON, 2025-08-03) shows memcpy 6,920 MB/s and memchr ~10,046 MB/s against a 102.4 GB/s spec (~10%, derived).
  - The conclusion "MT must run on the GPU" is still sensible, but this row doesn't prove it.

### orin-nano-super-llm: CORRECTED (forum sub-claim)
- NVIDIA Table 2 is verified: 19.14 / 43.07 / 21.75 / 34.97 / 9.21 (Gemma 2 9B) / 38.1 / 64.5, "INT4 quantization with the MLC API". Same numbers on https://jetson-ai-lab.com/archive/benchmarks.html
- **Forum thread** https://forums.developer.nvidia.com/t/jetson-orin-nano-super-dev-kit-performance/318719
  - Setup: JetPack 6.1.1, L4T 36.4.2, MAXN, dustynv/mlc:0.1.4-r36.4.2.
  - Qwen2.5-7B: **15.42** (2025-01-03), then **16.26** after jetson_clocks (2025-01-07). 19.23 appears nowhere in the thread.
  - Other models after jetson_clocks: Llama-3.2-3B 39.94, Llama-3.1-8B 18.42, gemma-2-2b 34.91, SmolLM2-1.7B 64.27.
  - Staff (dusty_nv): "you may want to try running `sudo jetson_clocks`". `nvpmodel -m 2` is never mentioned.
- Derived effective bandwidth:
  - From vendor numbers: 7.5B x 0.5625 x 19.14 = 80.7 GB/s; 3.21B x 0.5625 x 43.07 = 77.8 GB/s. Arithmetic correct.
  - From the forum reproduction: 3.21 x 0.5625 x 39.94 = 72.1 GB/s (71%); 7.5 x 0.5625 x 18.42 = 77.7 GB/s (76%).

### riva-orin-status: VERIFIED (nuance)
- Support matrix (https://docs.nvidia.com/deeplearning/riva/user-guide/docs/support-matrix/support-matrix.html) lists only 2.26.0, 2.24.0 and 2.19.0.
  - 2.19.0 is the last to list Jetson Orin (JetPack 6.0).
  - 2.19 embedded models: parakeet-0-6b-ctc streaming 4 GB; parakeet-1-1b-ctc streaming 5 GB; megatron-1b NMT 9 GB **at batch size 8**; fastpitch-hifigan 2 GB. Magpie is not supported on embedded.
- Release notes (https://docs.nvidia.com/deeplearning/riva/user-guide/docs/release-notes.html):
  - 2.24.0: "Deprecated the NVIDIA Jetson Orin platform. Supported Jetson platform is now NVIDIA Jetson Thor."
  - 2.26.0: "Added the NMT Megatron 1B Any-to-Any model on Jetson Thor"; "Nemotron-ASR English (en-US) cache-aware Parakeet-RNNT 0.6B streaming model"; Magpie 8.5 GB.
- Nuance: 2.26 lists megatron-1b at **4.7 GB unified at batch 1**. So "needs 9 GB" is a batch-8 figure. The real blockers on Orin are deprecation and language coverage (missed #1).

### nemo-speech-cpp: VERIFIED
- NGC (https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo-speech.cpp): "A lightweight native C++ runtime for NVIDIA Nemotron Speech models built on ggml".
  - Latest tag 26.10, "Updated November 20, 2026"; linux/amd64 + linux/arm64.
  - ASR: Nemotron 3.5 ASR Streaming 0.6B, Nemotron-Speech Streaming EN 0.6B, Parakeet TDT 0.6B v3, Parakeet CTC 1.1B, and also Nemotron 3.5 Transcribe 30B-A4B.
  - Silero VAD; MagpieTTS Multilingual 357M + NanoCodec; GGUF q8_0 / f16.
  - Interfaces: "an HTTP API with OpenAI-compatible endpoints and Riva-compatible gRPC APIs".
  - No performance numbers and no mention of Jetson.
- Forum (https://forums.developer.nvidia.com/t/nvidia-riva-support-for-jetson-orin-nano-with-jetpack-7-2/378939): AastaLLL (NVIDIA), 2026-08-07: "We have a new inference solution now, which has been verified on Jetpack 7.2+Orin." The post links nemo-speech.cpp.

### ctranslate2-nllb-jetson: VERIFIED (+ build caveat)
- README (https://github.com/opennmt/ctranslate2):
  - "Encoder-decoder models: Transformer base/big, M2M-100, NLLB, BART ... T5, UMT5, Whisper, T5Gemma, T5Gemma2, MADLAD-400".
  - "supports x86-64 and AArch64/ARM64 processors"; FP16/BF16/INT16/INT8/AWQ INT4.
  - No mention of Jetson.
- whisper_trt table (Orin Nano, 20 s): faster_whisper tiny.en 0.85 s. https://github.com/NVIDIA-AI-IOT/whisper_trt
- Caveat: "No official `ctranslate2[cuda]` wheel exists for `linux/arm64` on PyPI".
  - Source: https://github.com/speaches-ai/speaches/issues/620, 2026-03-11, DGX Spark; fix is to build from source.
  - jetson-containers lists CTranslate2 and is "Only Tested and supported Jetpack 6.2 (Cuda 12.6) and JetPack 7 (CUDA 13.x)". https://github.com/dusty-nv/jetson-containers
- I could not find any NLLB-on-Jetson benchmark either (search, before the budget ran out).

### orin-nx-16: VERIFIED
- https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/: 157 TOPS sparse (Super); "16GB, 128-bit LPDDR5, 102.4GB/s"; 10-15-25-40 W.
- The page lists "1024-core NVIDIA Ampere architecture GPU with 32 Tensor Cores", but does not map GPU or CPU rows to each module clearly.
- FAQ prices (1KU+): NX 16 GB $999, NX 8 GB $649, Orin Nano 8 GB $399. Notebookcheck gives the old prices as $599 / $399 / $299.

### rk3588-rkllm: CORRECTED (context sub-claim)
- https://raw.githubusercontent.com/airockchip/rknn-llm/main/benchmark.md: seqlen 128, 64 new tokens, max CPU and NPU frequencies.
- RK3588 w8a8, tok/s:
  - Qwen2 0.5B: 41.58
  - Qwen3 0.6B: 32.91
  - TinyLLaMA 1.1B: 24.43
  - Qwen2.5 1.5B: 16.69 (TTFT 378.31 ms, 1,689 MB)
  - Gemma4 E2B: 11.12
- RK3576 w4a16, tok/s: Qwen2 0.5B 32.56; Gemma4 E2B 9.23.
- README: latest v1.3.1. The model-family list has no Whisper, T5 or other encoder-decoder.
- **Correction:**
  - tinycomputers (2025-11-07) does say "Max context length: 2048 tokens", but its log shows that was its conversion setting ("max_context_limit: 2048").
  - RKLLM CHANGELOG v1.2.0: "Expands maximum context length to 16K" (https://github.com/airockchip/rknn-llm/blob/main/CHANGELOG.md). The README examples use max_context_len 4096.
  - "W8A8 only on RK3588" matches the benchmark and tinycomputers, though the README example filename `gemma-4-E2B-it_fp16_rk3588.rkllm` hints that fp16 exists for some models.
  - Not decision-relevant for short MT contexts.

### rk-model-zoo-speech: VERIFIED
- rknn_model_zoo 2.5.0, FP16, @single_core, max NPU frequency, model inference time only.
- RTF RK3588 / RK3576:
  - zipformer-bilingual-zh-en-t: 0.059 / 0.072
  - wav2vec2_base_960h_20s: 0.095 / 0.076
  - whisper_base_20s: 0.196 / 0.224
  - mms_tts_eng_200: 0.108 / 0.069
- Source: https://github.com/airockchip/rknn_model_zoo
- MMS README: decoder input "780", "shape `[1, 192, 400]`"; "The NPU runtime cannot generate random data"; "fixed seed (42)". https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main/examples/mms_tts/README.md
- Derived: 10 x 0.108 = 1.08 core-equivalents.

### rk3588-bandwidth: VERIFIED
- Turing Pi, 2026-08-15 (https://turingpi.com/?p=722245):
  - "four-channel LPDDR interface, with each channel 16 bits wide"
  - "approximately 21-22 GB/s in STREAM", "17-19 GB/s in the mbw block-copy test", "8-9 GB/s for memcpy"
  - Triad 21.53 → 11.75 GB/s median with llama.cpp on the other cluster; llama-bench 5.462 → 2.939 tok/s (-46.2%)
- Theoretical bandwidth, derived from the Radxa forum rates: 4x2x4224 = 33.8 GB/s ("4x2x4224 = 33792 MB/s"); 5472 x 8 = 43.8 GB/s.
- sbc-bench single-thread memcpy for RK3588/RK3588S2 boards: 9,170 (ROCK 5A) to 13,630 (ODROID-M2). Matches "9.2-13.6".
- Caveat on mbw: the Radxa forum notes the Debian mbw MCBLOCK test "doesn't advance its source pointer", which inflates results. The fixed mbw gives "around 8.8GB/s". Turing Pi's 17-19 GB/s mbw figure may be affected; its STREAM figure is not.

### rk-nmt-npu: VERIFIED
- https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main/examples/lite_transformer/README.md:
  - "Currently not support `i8`/`u8` lite transformer model in this version"
  - encoder "2.037000 ms", "decoder once run use: 6.686000 ms", "inference time use: 33.730999 ms", "thank you" → "感谢你"
- The README does not name the platform for these timings.
- I could not search for NLLB/Marian on RKNN (budget exhausted). Note that RKNN does run fixed-shape encoder-decoder Whisper.

### dx-m1: VERIFIED (notes)
- https://deepx.ai/products/dx-m1/: "25 TOPS (INT8)"; "rated at 5W maximum"; "Memory Capacity : Up to 8GB", "LPDDR4x or LPDDR5"; "PCIe Gen3 x4 (Supports Gen 1/2/3 & x1/x2/x4)".
- Benchmark setup: "DX-M1 4 GB"; Pi 5 16 GB at Gen3 x1; PC is a Core Ultra 7 265K at Gen3 x4; 128 in / 128 out tokens; median of 10 runs; "**DX-M1 LLM Software v0.4.3 (alpha)**".
- Pi 5 numbers:
  - Qwen2.5-0.5B 52.8, Llama-3.2-1B 28.4 (TTFT 261 ms), Qwen2.5-1.5B 22.2, Qwen3-0.6B 40.7, Gemma-4-E2B 14.4 tok/s.
  - whisper-small.en 1.16 s (RTF 0.106, encoder 0.54 s, 719 MB); base.en 0.43 s (0.040); sensevoice-small 0.19 s (0.019).
- Derived PC/Pi ratios: 1.07-1.12x.
- The shop page (https://deepx.ai/shop_now/) says "25 TOPS / 5W (Typical)", which is inconsistent with "maximum", and "now officially shipping on Digi-Key". No price found (search budget exhausted).
- No NLLB or TTS results.

### memryx-mx3-capacity: VERIFIED
- https://developer.memryx.com/specs/mx3_datasheet.html: "Up to 6 TFLOPS per chip (1GHz)"; "Total Weight memory: 10.5MB"; "Up to 10.5M (INT8) or 21M (INT4)"; "Group-BF16"; "approximately 0.5W - 3W per chip"; "vision-based".
- https://developer.memryx.com/specs/M.2_datasheet.html: "MemryX MX3 (x4)", "PCIe Gen 3, 2-lanes", Total Max Load Power 12.97 W.
- Derived: 42M INT8 params per module; 615M / 42M = 14.6, so about 15 modules.

---

## Non-critical findings checked
- **orin-nano-2**:
  - NVIDIA, 2026-08-25: "78 trillion operations per second", "8GB", "8-core Arm CPU", "2x the inference performance of Jetson Orin Nano Super", "In 15-watt mode ... 40% less power", "first half of 2027", no price. https://nvidianews.nvidia.com/news/nvidia-announces-jetson-orin-nano-2-robotics-computer-to-redefine-entry-level-edge-ai
  - STH, 2026-08-30: "LPDDR5X-7500", "120GB/sec", 8x A78, 15-40 W. https://www.servethehome.com/nvidia-announces-jetson-orin-nano-2-entry-level-edge-board-gets-new-ampere-silicon/
  - VERIFIED.
- **whisper-trt-orin**: tiny.en 1.74 / 0.85 / 0.64 s; base.en 2.55 / n.a. / 0.86 s; base.en whisper_trt uses 439 MB. JetPack is not stated. VERIFIED.
- **rk3588-whisper-radxa**: rknn-toolkit2 2.3.2; dims [1,80,2000]; FP16; 1372.85 ms for 5.855 s (EN), 1656.61 ms for 5.611 s (ZH). https://docs.radxa.com/en/rock5/rock5b/app-development/ai/whisper VERIFIED.
- **coral-limits**: "4 trillion (fixed-point) operations per second (4 TOPS), using only 2 watts"; "TensorFlow Lite only"; "Tensor sizes are constant at compile-time"; 1-3D tensors; CNN-type feed-forward networks. VERIFIED.
- **qcs6490-whisper-llm**:
  - Current card values (w8a16): QCS6490 encoder 239.214 ms / decoder 23.58 ms; QCS8550 60.644 / 7.901; IQ-9075 59.285 / 8.559. Slight drift from the claimed 7.84 / 8.4, from card updates. https://huggingface.co/qualcomm/Whisper-Small-Quantized
  - Q6A: libGenie 1.13.0, CTX 1024, 24.33 tok/s, TTFT 93.8 ms. Q8B: 44.25 tok/s.
  - Forum: Llama 3.2 1B "~12-13 tokens/sec" (2026-07-07, Armbian, Genie).
  - OpusMT-Zh-En: QCS8550 w8a16 decoder 1.531 ms; QCS6490 not listed.
  - VERIFIED.
- **dragon-q8b**: CNX, 2026-11-30: memcpy 14,119.7 / 17,038.6, memset 37,618.5 / 42,083.4; idle 5.9-6.0 W; stress 35.0-35.7 W briefly, then 27.7-29.1 W; 16 GB $329 at Arace; NPU "Failed on the Armbian image"; "29+ TOPS". Launch prices for 4 and 8 GB were not checked. VERIFIED.
- **genio-720**: MediaTek: 2x A78 at 2.4-2.6 GHz + 6x A55 at 2.0 GHz, 6 nm, "9 TOPS" / "10 TOPS (system)", x32 LP4X-4266 / x32 LP5(X)-6400. AI Hub ("representative"): Llama3.2-1B 400.57 / 24.92, Qwen3-0.6B 535.94 / 22.93, gemma3-1B 583.01 / 26.44, Whisper-base 160.6 ms / 174.8 tok/s, no translation models. VERIFIED.
- **n100**: ARK: "1" channel, DDR4 3200 / DDR5 4800 / LPDDR5 4800, 6 W, 16 GB max. sbc-bench: 10,920 / 11,231 and Radxa X4 8,140 / 7,970. sbc-bench notes the X4 has "just a 32-bit memory bus". The ~30 W forum report was not checked. VERIFIED (core numbers).
- **cix-p1-orion-o6**: Radxa docs and sbc-bench 16,880 / 48,030. Note: a Minisforum MS-R1 with the same SoC shows 17,950 / 48,830, so "highest Arm SBC" holds only if mini-PCs are excluded. VERIFIED.
- **thor**: NVIDIA specs (T4000 1,536-core Blackwell, 12-core V3AE, 64 GB, 256-bit, 273 GB/s, 40-70 W; T5000 128 GB, 40-130 W). FAQ prices $2,999 / $4,999 (1KU+). VERIFIED. Language coverage undercuts its "official stack" advantage (missed #1).
- **hailo10h-m2**: Hailo: "40|20 TOPS (INT4|8)", "2.5W (typical)", "4|8GB LPDDR4/4X", "PCIe Gen-3.0, 4-lanes", M.2 2242/2280, -40 to 85 °C, x86 or ARM. UP Board: "LPDDR4 2GB/ 8GB", "4266 MT/s". VERIFIED.
- **rk3576-bandwidth**: sbc-bench rows match exactly. VERIFIED.
- **rk182x**: CNX, 2025-12-30: "20TOPS (INT8)", 2.5 / 5 GB, up to 3B / 7B, SO-DIMM ("M.2 modules are coming soon"), $889 / $1,029 kits with an RK3588 SoM, "59 to 180 tokens/s" (W4A16 on RK1828). CNX, 2026-11-17: RK3668 has 6x A725 + 2x A520, 44 TOPS sparse, 64-bit LPDDR5x-8533 or 96-bit LPDDR6-10667, "Up to 90GB/s usable bandwidth" of 128 theoretical, ES in Q1 2027. VERIFIED.

---

## Missed decision-critical facts

1. **NVIDIA's speech stack covers only French and Vietnamese of the 10 targets.**
   - Riva Megatron NMT: "In addition to English, Megatron models support 36 other languages". The list includes French, Vietnamese and Hindi, but not ne, dz, ur, af, sw, ms, my or si. (Docs last updated 2026-06-30.) https://docs.nvidia.com/deeplearning/riva/user-guide/docs/translation/translation-overview.html
   - Magpie TTS on Jetson (2.24.0): "English, Spanish, French, Italian, German, Vietnamese, and Mandarin"; 2.26.0 adds Hindi and Japanese. https://docs.nvidia.com/deeplearning/riva/user-guide/docs/release-notes.html
   - So even Thor or NeMo-Speech.cpp's MagpieTTS cannot serve 8 of the 10 languages. MT and TTS for those must come from NLLB-class MT and MMS/Piper-class TTS whatever the board.
2. **Single-thread read bandwidth (sbc-bench "libc memchr scan") is the right proxy for weight streaming, and the memcpy numbers understate it.**
   - Pi 5: 13,792 (2024-01) and 14,859 MB/s (2025-01), i.e. 81-87% of 17.07 GB/s.
   - Others:
     - RK3588 A76: 15,575 (OPi 5 Max) and 18,492 (OPi 5)
     - Orin Nano, pre-Super: 9,572
     - Orin NX: ~10,046
     - Orion O6: 22.9-26.8 GB/s
     - Dragon Q8B: 23.1-25.0 GB/s
     - Dragon Q6A: 20.6 GB/s
     - N100: 17,571
     - Radxa X4: 13,253
     - ROCK 4D, A72: 8,093
   - Source: raw files under https://github.com/ThomasKaiser/sbc-bench/tree/master/results (8-NK, Au3jaA, XyIw, 4D0a, 4vy7, 87lq, 88LE, hwhVPt7v, KBw_, uHzXI7, XObB, 8g-p).
   - Derived: Pi 5 NLLB-600M int8 floor at 14.86 GB/s = 29.5 ms/step, so 1.48 s for 50 steps.
   - Single-core Orin numbers are core-limited; they do not measure the SoC's DRAM bandwidth.
3. **CTranslate2 with CUDA on arm64 needs a source build.** There is no official CUDA wheel for linux/arm64 on PyPI (speaches #620, 2026-03-11). jetson-containers includes CTranslate2, tested only on JP 6.2 (CUDA 12.6) and JP 7. Orin on JP 7 "requires JetPack 7.2 with CUDA driver R595 minimum". https://github.com/speaches-ai/speaches/issues/620 ; https://github.com/dusty-nv/jetson-containers
4. **Hailo does have a user-compilable encoder-decoder path (Whisper), with tight limits.**
   - Base input is cut to 5 s "otherwise the model will not compile"; the decoder is fixed at seq-32; embeddings run on the host.
   - Hailo-8/8L/10H, DFC 3.x / 5.x.
   - So a Marian/Opus-MT-sized (~75M) MT on Hailo is an unproven option, while NLLB-600M has no shown path.
   - https://github.com/hailocs/hailo-whisper ; https://raw.githubusercontent.com/hailocs/hailo-whisper/main/docs/Conversion.md
5. **RK3588 boards gain nothing measurable from LPDDR5.** tkaiser (ROCK 5 ITX at LPDDR5 2736 MHz vs ROCK 5B at LPDDR4X 2112 MHz): "not significantly faster", "Basically same performance at the moment". Paying extra for LPDDR5 RK3588 boards will not move the MT floor. https://forum.radxa.com/t/rock-5-in-itx-form-factor/20005?page=3
6. **Orin Nano 2's "2x inference" will not carry over to bandwidth-bound MT decode.** Bandwidth rises only from 102 to 120 GB/s, i.e. 1.18x (derived), so batched NLLB decode improves at most ~18% at the same efficiency. Sources: NVIDIA news (2026-08-25), STH (2026-08-30), NVIDIA blog (102 GB/s).
7. **Concurrent stages share the bandwidth.** On RK3588, llama.cpp decode dropped 46.2% (5.462 → 2.939 tok/s) while STREAM ran on the A55 cluster. ASR and TTS running beside MT on one LPDDR bus will lengthen MT decode in proportion. The researcher's notes mention this but no finding carries it into the floors. https://turingpi.com/?p=722245
8. **Pi 5 benchmarks depend on firmware date.** SDRAM tuning (Dec 2024) gives a "10-20% speed boost at the default 2.4 GHz clock". Geekbench 6 multi-core went 1805 → 2169 (+20% per the raw scores). sbc-bench says "RPi 5B got faster over time due to RAM access improvements in closed source firmware". Pi 5 numbers from before late 2024 understate the board. https://www.jeffgeerling.com/blog/2024/raspberry-pi-boosts-pi-5-performance-sdram-tuning ; https://raw.githubusercontent.com/ThomasKaiser/sbc-bench/master/Results.md

## Other source URLs used
- https://www.raspberrypi.com/products/ai-kit/
- https://techcrunch.com/2024/10/24/raspberry-pi-releases-more-ai-focused-add-ons
- https://community.hailo.ai/t/i-compiled-an-llm-for-the-hailo-10h/19685
- https://up-board.org/hailo-10h-m2-ai-acceleration-module/
- https://hailo.ai/products/ai-accelerators/hailo-10h-m-2-generative-ai-acceleration-module/
- https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main/examples/whisper/README.md
- https://docs.nvidia.com/deeplearning/riva/user-guide/docs/tts/tts-overview.html
- https://www.intel.com/content/www/us/en/products/sku/231803/intel-processor-n100-6m-cache-up-to-3-40-ghz/specifications.html
- https://genio.mediatek.com/doc/iot-aihub/ai_hub/model_zoo/litert_gai/performance.html
- https://docs.radxa.com/en/dragon/q6a/app-dev/npu-dev/LLM/qwen2-5-0-5b-qairt-v68
- https://huggingface.co/qualcomm/OpusMT-Zh-En
- https://forum.radxa.com/t/finally-got-llama-3-2-1b-running-on-the-dragon-q6a-npu-armbian-ubuntu-24-04/31144
- https://www.cnx-software.com/2025/12/30/rockchip-rk1820-rk1828-so-dimm-and-m-2-llm-vlm-ai-accelerator-modules-devkits-and-benchmarks/
- https://www.cnx-software.com/2026/11/17/rockchip-rk3668-switches-to-cortex-a725-and-cortex-a520-cores-engineering-samples-planned-for-q1-2027/
- https://www.thundercomm.com/rubik-pi-3/en/docs/about-rubikpi/
- https://www.cnx-software.com/2026/11/30/radxa-dragon-q8b-review-a-qualcomm-snapdragon-8cx-gen-3-sbc-tested-with-armbian-ubuntu-26-04/
- https://tinycomputers.io/posts/rockchip-rk3588-npu-benchmarks.html
