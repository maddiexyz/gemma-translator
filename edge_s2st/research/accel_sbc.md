# Accelerators and alternative boards for an offline 10-language speech-to-speech translator

Research date: 2026-12-16. Dimension: which SBC / accelerator can run **streaming ASR (0.6B-class conformer/transducer)**,
**autoregressive encoder-decoder MT (NLLB-like, 0.6-1.3B, 10 target languages)** and **VITS-style TTS (10 voices)**
offline, in real time, under ~1 s end-to-end.

Conventions
- Every number has a source URL. `kind` tags: **spec** (official datasheet/product page), **vendor** (vendor-run benchmark),
  **measured** (independent third-party measurement), **anecdotal** (forum/one-off), **derived** (my arithmetic, shown inline).
- Board, threads/precision, model variant and date are given for each speed number where the source states them.
  "Not stated" means the source does not say.
- Search budget note: the session's shared WebSearch quota ran out late in this pass. Items I could not verify are
  listed as "not found" in section 10; nothing was filled in by estimation.

---------------------------------------------------------------------------------------------------------------------

## 0. Verdict (short)

1. **Autoregressive decode is limited by memory bandwidth, not TOPS.** Every accelerator's published LLM decode speed
   follows its DRAM bandwidth, not its TOPS. Hailo-10H (40 INT4 TOPS, LPDDR4X): Llama-3.2-1B **9.82 tok/s**.
   Jetson Orin Nano Super (67 sparse INT8 TOPS, 102 GB/s): Llama-3.2-3B **43.07 tok/s**. Bytes moved per second differ by
   about 12x (derived in section 1). Raspberry Pi says the Hailo-10H is "not its strength" for token-by-token generation.
   Eben Upton told CNX that the Pi 5 and Hailo-10 share "similar LPDDR4X-4267 memory subsystems".
2. **The 10-language MT stage decides the hardware.** Batch the 10 target languages into one decoder pass: each weight
   read then serves all 10 sequences. NLLB-600M reads about 0.44 GB of int8 weights per decode step (derived from its
   config). With ~50 steps for the longest target, the bandwidth floor is:
   - Pi 5: ~1.3 s
   - RK3588: ~0.5-1.0 s
   - Jetson Orin Nano Super: ~0.21-0.27 s

   All derived, section 1. On 4x Cortex-A76 the batched decode is also close to compute-bound (~263 GOP per utterance).
3. **Only the Jetson Orin family (Orin Nano Super 8 GB, Orin NX 16 GB, Orin Nano 2 in H1 2027) plausibly runs all three
   stages for 10 languages under 1 s.** Each stage has a GPU-accelerated toolchain (TensorRT/CUDA ONNX Runtime,
   CTranslate2, NeMo-Speech.cpp, VITS ONNX). The risks:
   - 8 GB of unified RAM on the Orin Nano.
   - Riva dropped Orin after 2.19 (Thor only from 2.24).
   - No published NLLB-on-Jetson numbers exist; it must be measured.
   - The price rose from $249 to $399 in July 2026.
4. **RK3588 (16 GB LPDDR5 boards) is the best non-NVIDIA option but marginal.** Official NPU examples cover
   streaming zipformer ASR (RTF 0.059) and MMS-TTS/VITS (RTF 0.108 per NPU core). MT would have to run on the 4x A76 CPU,
   because RKLLM is decoder-only and the only RKNN NMT example is an fp16 lite_transformer demo. MT alone uses ~0.5-1.0 s
   of a 1 s budget (derived).
5. **Pi 5 add-ons do not fix MT.**
   - AI HAT+ 2 (Hailo-10H): slower than the Pi's own CPU at decode (CNX, Geerling). Hailo staff say custom LLMs cannot
     be compiled (LoRA only), so there is no NLLB path. It can still offload Whisper ASR.
   - DeepX DX-M1: the strongest Pi-attachable numbers. On a Pi 5 host the vendor reports whisper-small RTF 0.108 and
     Llama-3.2-1B 28.4 tok/s. It has no published NLLB or TTS results and no price was found.
   - MemryX MX3: weights must fit on-chip (42M INT8 parameters per M.2). Rules it out.
   - Coral: CNN-only, int8 TFLite, static shapes. Rules it out.
6. **Thor T4000/T5000 is the only platform with official vendor support for the whole stack.** Riva 2.26 on Thor runs
   Nemotron/Parakeet streaming ASR, Megatron-1B NMT and Magpie TTS, with 273 GB/s of bandwidth. It costs $2,999+ (1KU)
   and draws 40-70/130 W, so it is not an SBC-class portable device.

---------------------------------------------------------------------------------------------------------------------

## 1. Physics: what bounds the MT decode step (derived)

### 1.1 NLLB weight bytes per decode step (from the HF configs)
- nllb-200-distilled-600M config: d_model 1024, 12 encoder + 12 decoder layers, FFN 4096, 16 heads, vocab 256,206
  (https://huggingface.co/facebook/nllb-200-distilled-600M/raw/main/config.json).
- nllb-200-distilled-1.3B: d_model 1024, 24 + 24 layers, FFN 8192, vocab 256,206
  (https://huggingface.co/facebook/nllb-200-distilled-1.3B/raw/main/config.json).
- Per decoder layer per step (derived): self-attention Q, K, V, O = 4·d²; cross-attention Q, O = 2·d², since the
  encoder K/V are computed once per utterance and cached; FFN = 2·d·ffn.
  - 600M: 6·1,048,576 + 2·1024·4096 = 14,680,064 params/layer × 12 = 176.2M.
    Output projection 256,206 × 1024 = 262.4M. **Total ≈ 438.5M params/step ≈ 0.44 GB at int8.**
  - 1.3B: (6·1,048,576 + 2·1024·8192) × 24 = 553.6M, plus 262.4M = **816M params/step ≈ 0.82 GB at int8.**
  - With a 32,768-row output vocabulary shortlist for the 10 target scripts (the shortlist size is an assumption; the
    true number of NLLB tokens these 10 languages use was not found), 600M drops to 176.2 + 33.6 = **209.7M ≈ 0.21 GB/step**.
- **Key trick:** decode all 10 target languages as one batch (one source, 10 forced target-language BOS tokens). Weights
  are read once per step for the whole batch, so the bandwidth cost is about one language's, not ten. Cached KV for
  10 sequences of about 30 source tokens is about 15 MB in fp16 (derived: 2·30·1024 values × 12 layers × 10 seqs × 2 B),
  which is negligible next to 0.44 GB.

### 1.2 Bandwidth floor per step, and per utterance at T_max = 50 steps (assumption: longest target ≈ 50 tokens)

| Device | DRAM peak (how obtained) | 600M floor per step | ×50 steps | Shortlist ×50 |
|---|---|---|---|---|
| Raspberry Pi 5 | 17 GB/s (RPi docs: 32-bit LPDDR4X "up to 17 GB/s") | 0.4385/17 = 25.8 ms | 1.29 s | 0.62 s |
| RK3588, LPDDR4X-4224 (Rock 5B) | 64-bit × 4224 MT/s = 33.8 GB/s (derived) | 13.0 ms | 0.65 s | 0.31 s |
| RK3588, LPDDR5-5472 (Rock 5 ITX) | 64-bit × 5472 MT/s = 43.8 GB/s (derived) | 10.0 ms | 0.50 s | 0.24 s |
| RK3588 at measured STREAM | ~21.5 GB/s (Turing RK1 STREAM 21-22 GB/s) | 20.4 ms | 1.02 s | 0.49 s |
| Genio 720 (x32 LPDDR5X-6400) | 32-bit × 6400 = 25.6 GB/s (derived) | 17.1 ms | 0.86 s | 0.41 s |
| Intel N100, 1× DDR5-4800 | 38.4 GB/s (single 64-bit channel) | 11.4 ms | 0.57 s | 0.27 s |
| Intel N100, 1× DDR4-3200 | 25.6 GB/s | 17.1 ms | 0.86 s | 0.41 s |
| CIX P1 (Orion O6), LPDDR5-5500 128-bit | 128-bit × 5500 = 88 GB/s (derived) | 5.0 ms | 0.25 s | 0.12 s |
| Jetson Orin Nano Super / Orin NX | 102 / 102.4 GB/s (NVIDIA spec) | 4.3 ms | 0.21 s | 0.10 s |
| Jetson Orin Nano Super at ~80 GB/s effective (1.4) | | 5.5 ms | 0.27 s | 0.13 s |
| Jetson Orin Nano 2 (H1 2027) | 120 GB/s (STH: LPDDR5X-7500) | 3.7 ms | 0.18 s | 0.09 s |
| Jetson T4000/T5000 | 273 GB/s (NVIDIA spec) | 1.6 ms | 0.08 s | 0.04 s |
| Hailo-10H | not applicable: custom models cannot be compiled (3.4) | | | |

Read this as a lower bound. Real kernels reach a fraction of peak (1.4 gives measured fractions), and the ASR and TTS
stages compete for the same DRAM.

### 1.3 Compute check for batched 10-language decode on CPUs (derived)
- Assume ΣT = 300 token-steps per utterance (10 languages × ~30 tokens). FLOPs ≈ 2 × params/step × ΣT:
  - full vocabulary: 2 × 438.5M × 300 = **263 GOP**
  - with the shortlist: 2 × 209.7M × 300 = **126 GOP**
- 4× Cortex-A76 @ 2.4 GHz (Pi 5 and RK3588 big cluster). Assumption: 2 × 128-bit SDOT per cycle per core = 64 int8
  ops/cycle, per Arm's A76 optimization guide, not re-verified in this pass. Peak = 4 × 2.4e9 × 64 = **614 GOPS**, so
  263 GOP takes ≥ 0.43 s at 100% of peak. Real small-M int8 GEMM efficiency is lower; I found no measurement.
  **Conclusion: on Pi 5/RK3588 CPUs, batched 10-language NLLB-600M is close to compute-bound as well as
  bandwidth-bound.**
- RK3588 adds 4× A55 @ 1.8 GHz. Assuming 32 ops/cycle: 230 GOPS, for a total of about 845 GOPS peak, so ≥ 0.31 s.
- Jetson Orin Nano Super: 17 TFLOPS FP16 / 33 TOPS dense INT8 (NVIDIA). 263 GOP takes about 15 ms in FP16, so it is
  bandwidth-bound (~5 ms/step).

### 1.4 Effective decode bandwidth implied by published LLM numbers (derived; model sizes are approximate public figures)

| Device / source | Published decode | Bytes per token (assumption) | Effective GB/s |
|---|---|---|---|
| Jetson Orin Nano Super, MLC INT4, Llama 3.1 8B (NVIDIA, Dec 2024) | 19.14 tok/s | ~7.5B params read (8.03B minus the 0.525B input embedding, row lookup only) × 0.5625 B (4-bit + fp16 group-32 scales) ≈ 4.22 GB | **≈ 81 GB/s (~79% of 102)** |
| Same, Llama 3.2 3B (tied embeddings) | 43.07 tok/s | 3.21B × 0.5625 ≈ 1.81 GB | **≈ 78 GB/s (~76%)** |
| RK3588 RKLLM w8a8, Qwen2.5-1.5B (Rockchip benchmark.md) | 16.69 tok/s | 1.54B × 1 B ≈ 1.54 GB | **≈ 25.7 GB/s** (more than the measured STREAM on LPDDR4X RK1, so the benchmark board was probably LPDDR5; the board is not stated) |
| Hailo-10H, Llama3.2-1B (Hailo GenAI zoo v5.5.0) | 9.82 tok/s | 1.24B × 0.5-0.5625 B (4-bit group-wise) ≈ 0.62-0.70 GB | **≈ 6.1-6.9 GB/s** |
| CM5 CPU (BCM2712, same LPDDR4X as the Pi 5), Ollama Qwen2.5-1.5B (CNX, Jan 2026) | 11.73 tok/s | Q4_K_M ≈ 4.85 bits/param (assumption) × 1.54B ≈ 0.93 GB | **≈ 10.9 GB/s (~64% of 17)** |
| DeepX DX-M1 on a Pi 5 host, Llama-3.2-1B | 28.4 tok/s | quantization not stated | about 35 GB/s if 8-bit, about 18-20 GB/s if 4-bit (cannot be pinned down) |
| Genio 720, Llama3.2-1B | 24.92 tok/s | quantization not stated; if 4-bit, 0.62-0.70 GB | about 15.5-17.4 GB/s (61-68% of 25.6) if 4-bit |

Effective bytes per second: Orin vs Hailo-10H ≈ 78 / 6.5 ≈ **12x**. TOPS ratio: 67/40 or 33/20 ≈ **1.7x**. Decode
follows bandwidth.

---------------------------------------------------------------------------------------------------------------------

## 2. Raspberry Pi 5 baseline (for comparison only)
- BCM2712: 4× Cortex-A76 up to 2.4 GHz, 512 KB L2 per core, 2 MB shared L3. **"A 32-bit LPDDR4X memory interface provides
  up to 17 GB/s of memory bandwidth."** ×1 and ×4 PCIe interfaces exist, but only one ×1 link is exposed on the Pi 5 FPC
  (https://www.raspberrypi.com/documentation/computers/processors.html).
- Measured single-thread CPU copy bandwidth (tinymembench via sbc-bench Results.md):
  - Pi 5 @ 2.4 GHz: memcpy 5,270-6,025 MB/s, memset 9,985-14,060 MB/s.
  - For comparison: RK3588 boards memcpy 9,170-13,630 / memset 27,080-29,900; CIX P1 16,880 / 48,030
    (https://raw.githubusercontent.com/ThomasKaiser/sbc-bench/master/Results.md).
- Jeff Geerling (2026-01-15): the Pi 5 SoC has a 10 W power limit (https://jeffgeerling.com/blog/2026/raspberry-pi-ai-hat-2).
- The Pi 5 has one PCIe ×1 lane on the FPC. AI HAT+ 2 and NVMe cannot be used together without a PCIe-switch HAT (CNX review).

---------------------------------------------------------------------------------------------------------------------

## 3. (a) Hailo on Raspberry Pi: AI Kit, AI HAT+, AI HAT+ 2, and the Hailo-10H M.2

### 3.1 Products, dates, prices
| Product | Date | Price | Accelerator | Memory | Notes |
|---|---|---|---|---|---|
| Raspberry Pi AI Kit | 2024-06-04 | $70 | Hailo-8L 13 TOPS (M.2 on M.2 HAT+) | none on accelerator | Discontinued ("no longer in production"). TechCrunch https://techcrunch.com/2024/06/04/raspberry-pi-partners-with-hailo-for-its-ai-extension-kit ; https://raspberrypi.com/products/ai-kit |
| AI HAT+ 13 TOPS / 26 TOPS | 2024-10-24 | $70 / $110 | Hailo-8L (13 TOPS INT8) / Hailo-8 (26 TOPS INT8) | "Uses the memory on a Raspberry Pi 5" | RPi docs list LLM/VLM as "Not supported". https://techcrunch.com/2024/10/24/raspberry-pi-releases-more-ai-focused-add-ons ; https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html |
| AI HAT+ 2 | 2026-01-15 | **$130 at launch** (CNX, RPi news, Geerling, heise "due to high RAM prices"); **$200 on raspberrypi.com today** ("Available now for $200") | Hailo-10H: 40 TOPS INT4 / 20 TOPS INT8 (heise) | 8 GB LPDDR4X on board (heise; Elektor says LPDDR4X-4267) | PCIe Gen3 x1 FPC; 0-50 °C; in production until at least Jan 2036; "LLMs and VLMs up to ~6 billion parameters" (RPi docs). https://www.raspberrypi.com/products/ai-hat-plus-2/ ; https://www.cnx-software.com/2026/01/15/raspberry-pi-ai-hat-2-targets-generative-ai-llm-vlm-with-hailo-10h-accelerator/ ; https://heise.de/-11136612 |
| Hailo-10H M.2 module | in production (Microchip lists it) | price **not found** | 40/20 TOPS INT4/INT8 | 4 or 8 GB LPDDR4/4X (4266 MT/s per UP Board listing) | PCIe Gen3 x4, M.2 Key M 2242/2280, -40 to 85 °C, x86 or ARM hosts, Linux/Windows/Android. https://hailo.ai/products/ai-accelerators/hailo-10h-m-2-generative-ai-acceleration-module/ ; https://up-board.org/hailo-10h-m2-ai-acceleration-module/ |

Power
- Hailo product pages: Hailo-10H "Consumes 2.5W (typical)". heise quotes Hailo saying Hailo-8 and Hailo-10H draw 2.5 W
  each. The Hailo-10H M.2 datasheet, as quoted by a search summary, says "up to 8.25W", "<2.5W typical".
- Geerling: Hailo-10H "maximum 3W".
- CNX measured whole-system power: Pi 5 2 GB + AI HAT+ 2 running DeepSeek-R1-1.5B on hailo-ollama drew **7.2-7.6 W**;
  CM5 running it on the CPU (Ollama) drew **10.2-10.6 W**.

### 3.2 Published throughput on Hailo-10H (vendor: Hailo GenAI Model Zoo, HailoRT v5.5.0; context 2048 for all LLM/VLMs)
Source: https://raw.githubusercontent.com/hailo-ai/hailo_model_zoo_genai/main/docs/MODELS.rst (repo: https://github.com/hailo-ai/hailo_model_zoo_genai)

| Model | TTFT (s) | Decode TPS | Min DRAM |
|---|---|---|---|
| Llama3.2-1B-Instruct | 0.35 | **9.82** | 2 GB* |
| Qwen2-1.5B-Instruct | 0.32 | 8.02 | 4 GB |
| Qwen2.5-1.5B-Instruct | 0.37 | **7.32** | 4 GB |
| Qwen2.5-Coder-1.5B | 0.32 | 8.13 | 4 GB |
| DeepSeek-R1-Distill-Qwen-1.5B | 1.45 | 7.59 | 4 GB |
| Qwen3-1.7B | 0.62 | 4.72 | 4 GB |
| Gemma4-E2B-Instruct | 0.55 | **5.47** | 4 GB* |
| Qwen3-4B-Instruct-2507 | 1.53 | 2.07 | 8 GB |
| Qwen2-VL-2B / Qwen3-VL-2B / Qwen3-VL-4B | 1.01 / 1.47 / 3.59 | 7.13 / 4.89 / 2.29 | 4 / 4 / 8 GB |
| **Whisper-Tiny / Base / Small / Medium** | "0.0" (not given) | **47.4 / 25.2 / 10.44 / 4.44** | 2 / 2 / 2 / 4 GB |

(* = needs `optimize_memory_on_device`.) TPS for Whisper is decoder tokens per second; encoder latency is not given.
- Derived: a 15-token English utterance costs Whisper-Small 15/10.44 = 1.44 s of decode alone, and Whisper-Base
  15/25.2 = 0.60 s, both before encoder time. Whisper-Small on Hailo-10H therefore misses a 1 s budget.
- Hailo blog (2025-07-29), Qwen2-1.5B-Instruct on Hailo-10H: TTFT **289 ms for 96 input tokens**, **9.45 TPS**,
  memory 1.2 GB, **average power 2.1 W**. Quantization: weights static 4-bit symmetric group-wise; activations and KV
  cache static 8-bit asymmetric per-tensor; KV context 2048 tokens. "The entire pipeline is offloaded to the Hailo-10H"
  (https://hailo.ai/blog/bringing-generative-ai-to-the-edge-llm-on-hailo-10h/).

### 3.3 Independent measurements: Hailo-10H vs the Pi's own CPU
- **CNX review (2026-01-20)**. Hailo: Pi 5 2 GB + AI HAT+ 2, hailo-ollama, firmware/zoo 5.1.1. CPU: CM5, Ollama 0.14.2.
  | Model | Hailo-10H tok/s | CM5 CPU tok/s |
  |---|---|---|
  | DeepSeek-R1 1.5B | 6.72 | 9.04 |
  | Qwen2 1.5B | 5.89 | 11.29 |
  | Llama 3.2 3B | 2.60 | 4.78 |
  | Qwen2.5-Instruct 1.5B | 6.74 | 11.73 |
  | Qwen2.5-Coder 1.5B | 8.06 | 10.26 |
  The author notes the Hailo numbers may include prompt evaluation. Quote: "feels more like an AI decelerator than an
  AI accelerator". **Eben Upton: LLM speed is "memory-bandwidth limited" and the Pi 5 and Hailo-10 share "similar
  LPDDR4X-4267 memory subsystems".** Other limitations: NVMe is unusable alongside the HAT without a PCIe switch, and
  the Hailo SDK does not work with Trixie's Python.
  (https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/)
- **Jeff Geerling (2026-01-15)**: "The Pi's built-in CPU trounces the Hailo 10H". The Hailo is close only on
  Qwen2.5-Coder-1.5B and is "slightly more efficient in most cases". Running vision and LLM at the same time gave
  segfaults and "device not ready". The board is "a solution in search of a problem".
  (https://jeffgeerling.com/blog/2026/raspberry-pi-ai-hat-2)
- **Raspberry Pi's own post (2026-02-25)**: prefill of 96 tokens with Qwen2.5-1.5B-4int took **2039 ms on the Pi 5 CPU
  (llama.cpp) vs 320 ms on Hailo-10H**. It says workloads "dominated by token-by-token (TBT) generation" are not the
  HAT's strength; prefill-heavy and multi-stage pipelines are
  (https://www.raspberrypi.com/news/when-and-why-you-might-need-the-raspberry-pi-ai-hat-plus-2/).

### 3.4 Toolchain access and limits
- The Dataflow Compiler (DFC) **runs only on x86**, not on the Pi (Hailo staff in the Whisper thread). DFC v3.x is for
  Hailo-8/8L and DFC 5.x for Hailo-10H (https://github.com/hailocs/hailo-whisper).
- **Custom LLMs cannot be compiled for Hailo-10H.** A Hailo responder: "not possible to compile your own LLM for Hailo.
  However, we do support LoRA" (undated:
  https://community.hailo.ai/t/is-there-a-documented-flow-for-compiling-a-custom-fine-tuned-llm-to-the-hailo-10h-llm-pipeline/19497).
  An experimental community compiler is validated only on a 25M-parameter model
  (https://community.hailo.ai/t/i-compiled-an-llm-for-the-hailo-10h/19685). One LoRA compile failed after ~15 h with a
  context-partition error (https://community.hailo.ai/t/har-cannot-be-recompiled-with-dfc-5-2-0-due-to-context-partition-topology-error-which-blocks-lora-deployment/18892).
  **Consequence: there is no supported path to run NLLB/Marian (encoder-decoder MT) on Hailo-10H.** Only zoo LLMs are
  available as translators, at the decode rates in 3.2.
- **Hailo-8/8L**:
  - No external DRAM. Networks too large for the chip are split into contexts that HailoRT loads over PCIe (forum).
    On the Pi 5 that link is Gen3 ×1.
  - Hailo's CTO: "when we designed Hailo-8 transformers were not a consideration" (eeNews).
  - A user's PyTorch transformer decoder failed to parse on Hailo-8 (GatherElements, TopK)
    (https://community.hailo.ai/t/parse-transformer-decoder/11480 ; https://community.hailo.ai/t/text-decoder-on-hailo8/6734).
  - Hailo staff: Hailo-8/8L are suitable for real-time Whisper tiny/base; larger ASR models "may be more challenging"
    (search summary of https://community.hailo.ai/t/whisper-small-for-hailo-10h/19473).
- **Hailo Whisper**: the hailo-whisper repo covers tiny/tiny.en/base/base.en on Hailo-8 and Hailo-10H, with conversion
  scripts published 2025-09-12 and English calibration (https://community.hailo.ai/t/automatic-speech-recognition-pipeline-with-whisper-model/13127).
  Whisper-Small and Whisper-Medium HEFs ship in the GenAI zoo for 10H. A user report (whisper-base on Hailo-10H, 8 kHz
  telephone audio) gives WER 15.7% and ~424 ms average latency (anecdotal).
- **TTS on Hailo**: no supported TTS/VITS model found.

### 3.5 Assessment for this project
- Hailo-10H can at most take Whisper-Base/Small (or another encoder) off the Pi CPU.
- It cannot host NLLB.
- Its LLM decode is slower than the Pi CPU's, and its memory bandwidth is in the same LPDDR4X-4267 class.
- It does not change the MT roofline.

---------------------------------------------------------------------------------------------------------------------

## 4. (b) Rockchip RK3588 / RK3588S / RK3576 (plus RK182X and RK3668)

### 4.1 SoC specs
- **RK3588**: quad Cortex-A76 + quad Cortex-A55, 8 nm. "6TOPS NPU, triple core, support int4/int8/int16/FP16/BF16/TF32"
  (https://www.rock-chips.com/a/en/products/RK35_Series/2022/0926/1660.html). Memory: four 16-bit channels (64-bit) of
  LPDDR4/4X/LPDDR5 (Turing Pi deep-dive, Radxa forum citing the datasheet). The CPU cluster has 2 MB L2 + 3 MB L3.
  - Theoretical bandwidth (derived): LPDDR4X-4224 (Rock 5B, 2112 MHz) = 33.8 GB/s; LPDDR5-5472 (Rock 5 ITX, 2736 MHz)
    = 43.8 GB/s. A Radxa forum post says the LPDDR5 clock "does not result in a significantly faster system in most
    tests" (https://forum.radxa.com/t/rock-5-in-itx-form-factor/20005?page=3).
  - Measured (Turing RK1, 32 GB LPDDR, article 2026-08-15): **STREAM ~21-22 GB/s**, mbw 17-19 GB/s, memcpy 8-9 GB/s.
    Under contention, Triad fell from 21.53 to 11.75 GB/s. llama.cpp Qwen2.5-7B Q4_K_M tg256 on 4× A76 = 5.462 t/s,
    dropping 46% with STREAM running on the A55s (https://turingpi.com/?p=722245).
  - sbc-bench single-thread copy: memcpy Orange Pi 5 12,800, Orange Pi 5 Max 12,140, ROCK 5B 10,830, ROCK 5C 12,280,
    ODROID-M2 13,630 MB/s.
- **RK3576**: 4× A72 @ 2.2 GHz + 4× A53 @ 2.0 GHz, Mali-G52, 6 TOPS NPU (2 cores), LPDDR5 on ROCK 4D
  (https://docs.radxa.com/en/rock4/rock4d). Memory bus width not confirmed. Measured copy bandwidth is Pi 5-class:
  memcpy 4,680-5,210 MB/s, memset 15,450-15,770 MB/s (sbc-bench).

### 4.2 Boards and prices (launch-era list prices; current 2026 prices not verified)
- Orange Pi 5 Max (RK3588, LPDDR5, 2.5GbE, Wi-Fi 6E), mid-2024: $75 (4 GB) / $95 (8 GB) / **$125 (16 GB)**
  (https://www.cnx-software.com/2024/08/01/rockchip-rk3588-powered-orange-pi-5-max-sbc-features-up-to-16gb-lpddr5-2-5gbe-onboard-wifi-6e-and-bluetooth-5-3/).
- Orange Pi 5 Ultra (RK3588, LPDDR5, HDMI in), late 2024: **$125 (16 GB)**. It has four lanes of PCIe Gen3
  (https://linuxgizmos.com/orangepi-5-ultra-with-16gb-ram-rk3588-soc-and-2-5gbe-port-for-125/ ;
  https://hackster.io/news/the-orange-pi-5-ultra-packs-four-lanes-of-pcie-gen-3-eight-cores-a-six-tops-npu-and-more-71a2615c888b).
- Orange Pi 5 Plus (2023): 16 GB at $129 on AliExpress, $119+ on Amazon (2024 comparison table, via CNX/search summary).
- Radxa ROCK 5B+ (LPDDR5, 4-32 GB), July 2024: **16 GB $119, 24 GB $159**
  (https://www.cnx-software.com/2024/07/27/radxa-rock-5b-plus-sbc-lpddr5-memory-emmc-flash-wifi-6-two-m-2-m-key-sockets-4g-lte-5g/).
- Radxa ROCK 5C (RK3588S2, LPDDR4x 2-32 GB): $49.9 (2 GB) to $199.9 (32 GB) (https://radxa.com/blog/ROCK-5C-Official-Announcement ;
  https://www.notebookcheck.net/Radxa-releases-Rock-5C-and-Rock-5C-Lite-to-take-on-Raspberry-Pi-5.822579.0.html).
- Radxa ROCK 4D (RK3576, LPDDR5), May 2025: $30 (2 GB) / $40 (4 GB) / $60 (8 GB) / **$100 (16 GB)**
  (https://linuxgizmos.com/radxa-rock-4d-with-rk3576-soc-pcie-gen2-x1-gigabit-ethernet-and-poe-support/).
- Caveat: DRAM prices rose sharply in 2026. AI HAT+ 2 went from $130 to $200, and Jetson prices rose 33-101% in
  July 2026. RK3588 16 GB board prices today are probably higher, but I did not verify them.

### 4.3 Software: RKNN-Toolkit2 and RKLLM
- **RKLLM v1.3.1** (https://github.com/airockchip/rknn-llm). Platforms: RK3588, RK3576, RK3562, RV1126B. Families:
  LLaMA, TinyLLaMA, Qwen2/2.5/3/3.5, Phi2/3, ChatGLM3, Gemma2/3/3n/4, InternLM2, MiniCPM3/4, TeleChat2, Qwen2-VL/3-VL,
  MiniCPM-V, DeepSeek-R1-Distill, Janus-Pro, InternVL, SmolVLM/SmolLM3, RWKV7, DeepSeekOCR.
  **No encoder-decoder models (T5/NLLB/Marian/Whisper) are listed.**
- **RKLLM benchmark** (vendor; seqlen 128, 64 new tokens, max CPU/NPU clocks;
  https://raw.githubusercontent.com/airockchip/rknn-llm/main/benchmark.md):
  | RK3588 (w8a8) | TTFT ms | tok/s | Mem MB |
  |---|---|---|---|
  | Qwen2 0.5B | 145.90 | 41.58 | 670 |
  | MiniCPM4 0.5B | 135.29 | 45.34 | 535 |
  | Qwen3 0.6B | 199.09 | 32.91 | 791 |
  | Qwen3.5 0.8B | 587.74 | 27.05 | 1040 |
  | TinyLLaMA 1.1B | 243.93 | 24.43 | 1094 |
  | **Qwen2.5 1.5B** | 378.31 | **16.69** | 1689 |
  | Qwen3.5 2B | 776.95 | 13.59 | 2122 |
  | Gemma2 2B | 598.41 | 10.37 | 2779 |
  | **Gemma4 E2B** | 599.06 | **11.12** | 2499 |

  RK3576 (w4a16 / w8a8 tok/s): Qwen2 0.5B 32.56 / 21.73; Qwen3 0.6B 24.85 / 17.17; TinyLLaMA 1.1B 19.71 / 12.18;
  Gemma4 E2B 9.23 / 5.56; Qwen3.5 2B 11.03 / 6.73.
- Limits (tinycomputers, 2025-11-07, Orange Pi 5 Max 16 GB LPDDR5, RKLLM runtime 1.2.2, RKNN runtime 1.6.0):
  "The RK3588 only supports W8A8 quantization for LLM inference, not W4A16". Max context 2048. "Limited dynamic shape
  support". "Some operators may fall back to CPU" (https://tinycomputers.io/posts/rockchip-rk3588-npu-benchmarks.html).
  The benchmark table is consistent: RK3588 rows are w8a8 only.
- **rknn_model_zoo 2.5.0** speech models (https://github.com/airockchip/rknn_model_zoo). All FP16. RTF per single NPU
  core at max NPU clock, model execution only:
  | Model | RK3588 RTF | RK3576 RTF |
  |---|---|---|
  | **zipformer-bilingual-zh-en-t (streaming)** | **0.059** | 0.072 |
  | wav2vec2_base_960h_20s | 0.095 | 0.076 |
  | whisper_base_20s | 0.196 | 0.224 |
  | **mms_tts_eng_200 (VITS, 200 tokens)** | **0.108** | 0.069 |
  | yamnet_3s | 0.003 | 0.004 |
- **Whisper on RK3588** (Radxa docs, ROCK 5B, rknn-toolkit2 2.3.2, whisper base 20 s, encoder input [1,80,2000], FP16):
  English clip **1,372.9 ms for ~5.855 s of audio (RTF 0.234)**; Chinese 1,656.6 ms / 5.611 s (RTF 0.295). The fixed
  20 s window means the cost per call is roughly constant (https://docs.radxa.com/en/rock5/rock5b/app-development/ai/whisper).
- **MT on the RK NPU**: the only NMT example is `lite_transformer` (fp only: "Currently not support i8/u8"). Timings:
  encoder 2.037 ms, one decoder run 6.686 ms, 33.7 ms total for "thank you" → Chinese
  (https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main/examples/lite_transformer/README.md).
  No NLLB/Marian/OPUS-MT on RKNN was found.
- **MMS-TTS on the RK NPU**: the decoder's RandomNormalLike op cannot run on the NPU, so the noise is fed as an explicit
  input of shape [1,192,400] with a fixed seed. Files are built for 200 tokens, so shapes are fixed
  (https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main/examples/mms_tts/README.md). Derived, assuming
  MMS-TTS at 16 kHz with VITS hop 256 (not verified here): 400 frames × 256 / 16000 = 6.4 s of audio per call at most.

### 4.4 New Rockchip parts
- **RK1820 / RK1828 LLM co-processors** (CNX 2025-12-30): RISC-V CPU, 20 TOPS INT8 NPU, **2.5 GB / 5 GB of on-chip
  (3D-stacked) DRAM**, targeting up to 3B / 7B models. SO-DIMM form factor (Jetson-compatible); M.2 "coming soon".
  Firefly kits with an RK3588 SoM cost **$889 (RK1820) / $1,029 (RK1828)**; chips are not sold directly. Vendor reports
  **59-180 tok/s** for 3B and 7B models (chart; W4A16 on RK1828). Radxa found no benefit for vision CNNs. RK1860 was
  expected Q2/Q3 2026
  (https://www.cnx-software.com/2025/12/30/rockchip-rk1820-rk1828-so-dimm-and-m-2-llm-vlm-ai-accelerator-modules-devkits-and-benchmarks/).
- **RK3668** (CNX 2026-11-17): 6× A725 @ 2.5 + 2× A520 @ 2.2 GHz, 44 TOPS sparse NPU, 6 nm. Memory up to 64 GB as
  64-bit LPDDR5x-8533 or 96-bit LPDDR6-10667, "up to 90GB/s usable bandwidth with LPDDR6 (out of 128 GB/s theoretical)".
  Engineering samples Q1 2027; SBC prototypes H1 2027
  (https://www.cnx-software.com/2026/11/17/rockchip-rk3668-switches-to-cortex-a725-and-cortex-a520-cores-engineering-samples-planned-for-q1-2027/).

### 4.5 Assessment for this project
- RK3588 is the cheapest board whose NPU officially runs streaming ASR (zipformer) and VITS TTS (MMS-TTS).
- TTS throughput (derived): 10 voices at about 1 s of audio per voice per 1 s of speech (assumption) need
  10 × 0.108 ≈ 1.08 NPU-core-equivalents of the 3 cores. Zipformer ASR needs about 0.06 core. That fits.
- MT must run on the A76 cores. The floor is ~0.5-1.0 s for 50 steps, plus compute-bound pressure (section 1). That is
  marginal for a <1 s total and leaves no CPU headroom.
- Converting NLLB for the NPU is unproven: fixed shapes, int8 attention accuracy, and RKLLM is decoder-only.

---------------------------------------------------------------------------------------------------------------------

## 5. (c) NVIDIA Jetson

### 5.1 Jetson Orin Nano Super Developer Kit (8 GB)
- Announced 2024-12-17 at **$249** (was $499). Spec table (https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/):
  - GPU: Ampere, 1,024 CUDA cores, 32 Tensor Cores, 1,020 MHz (was 635).
  - AI: **67 TOPS INT8 sparse, 33 dense, 17 TFLOPS FP16**.
  - CPU: 6× Cortex-A78AE @ 1.7 GHz.
  - Memory: **8 GB 128-bit LPDDR5, 102 GB/s** (was 68).
  - Power: **7 / 15 / 25 W** (MAXN SUPER: `nvpmodel -m 2`, JetPack 6.1+).
- **Price rose to $399 in July 2026** (+60%). Notebookcheck 2026-07-22, updated 2026-10-05, from NVIDIA's pricing page:
  https://www.notebookcheck.net/Nvidia-quietly-increases-Jetson-prices-by-up-to-101.1348323.0.html ;
  https://hwbusters.com/news/nvidia-jetson-prices-jump-up-to-101-the-249-orin-nano-super-is-now-399/ .
  Kits were reported out of stock (magica.com report, via search summary).
- **LLM decode** (NVIDIA, MLC API, INT4, Super mode; also on https://jetson-ai-lab.com/archive/benchmarks.html, now
  archived/"deprecated"), original → Super tok/s:
  | Model | Original | Super |
  |---|---|---|
  | Llama 3.1 8B | 14 | 19.14 |
  | **Llama 3.2 3B** | 27.7 | **43.07** |
  | Qwen2.5 7B | 14.2 | 21.75 |
  | Gemma 2 2B | 21.5 | 34.97 |
  | Gemma 2 9B | 7.2 | 9.21 |
  | Phi 3.5 3B | 24.7 | 38.1 |
  | SmolLM2 | 41 | 64.5 |

  A forum user reproduced Qwen2.5-7B at 19.23 vs 21.75 published; NVIDIA said `nvpmodel -m 2` plus `jetson_clocks` are
  required (https://forums.developer.nvidia.com/t/jetson-orin-nano-super-dev-kit-performance/318719).
- **Whisper** (https://github.com/NVIDIA-AI-IOT/whisper_trt; Orin Nano, JetPack not stated, likely pre-Super) on 20 s
  of speech: tiny.en 1.74 s (PyTorch) / 0.85 s (faster-whisper) / **0.64 s (whisper_trt)**; base.en 2.55 s / n/a /
  **0.86 s**. Memory for base.en with whisper_trt: 439 MB. The faster-whisper row shows that CTranslate2 runs with CUDA on
  Orin Nano.
- **CPU-side bandwidth is low.** sbc-bench on Jetson Orin Nano @ 1.51 GHz: memcpy 6,730 / memset 20,240 MB/s, similar
  to a Pi 5. The 102 GB/s is only reachable from the GPU, so MT must run on the GPU (CUDA), not on the A78AE cores.

### 5.2 NVIDIA speech stack on Orin: status in Dec 2026
- **Riva 2.19.0 is the last release listing Orin** (JetPack 6.0). Embedded models (https://docs.nvidia.com/deeplearning/riva/user-guide/docs/support-matrix/support-matrix.html):
  - ASR: conformer-ctc; **parakeet-0-6b-ctc (offline 5.8 GB, streaming 4 GB, streaming-throughput 5 GB GPU)**;
    parakeet-1-1b-ctc (6.7 / 5 / 5.9 GB).
  - TTS: fastpitch-hifigan, 2 GB.
  - NMT: **megatron-1b, 9 GB GPU**, which exceeds the 8 GB Orin Nano.
  - Not supported on embedded in 2.19: parakeet-1-1b-rnnt, canary-1b, canary-0.6b-turbo, whisper-large-v3(-turbo),
    Magpie TTS.
- **Riva 2.24.0: "Deprecated the NVIDIA Jetson Orin platform. Supported Jetson platform is now NVIDIA Jetson Thor."**
  Riva 2.26.0 added NMT on Jetson Thor (Megatron 1B Any-to-Any, 4.7 GB unified) and Nemotron-ASR en-US (cache-aware
  Parakeet-RNNT 0.6B streaming) on Thor. Magpie TTS on Thor needs 8.5 GB unified
  (https://docs.nvidia.com/deeplearning/riva/user-guide/docs/release-notes.html).
- **NeMo-Speech.cpp** is NVIDIA's ggml-based C++ runtime (NGC tag 26.10, 2026-11-20; linux/amd64 + linux/arm64).
  Models: Nemotron 3.5 ASR Streaming 0.6B, **Nemotron-Speech Streaming English 0.6B (GGUF q8_0)**, Parakeet TDT 0.6B v3,
  Parakeet CTC 1.1B, Nemotron 3 Diarization, Silero VAD, **MagpieTTS Multilingual 357M (f16)**. It runs a gRPC
  `riva_server`. No performance numbers are published
  (https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo-speech.cpp). NVIDIA staff on 2026-08-07: "We have a new
  inference solution now, which has been verified on Jetpack 7.2+Orin" (https://forums.developer.nvidia.com/t/nvidia-riva-support-for-jetson-orin-nano-with-jetpack-7-2/378939).
  **This is the NVIDIA-sanctioned path for the project's current ASR model (Nemotron streaming 0.6B) on Orin.**
- **TensorRT-Edge-LLM** (v0.4-0.12) lists Jetson Orin Nano 8 GB and Orin NX 16 GB, with INT4 and batch 1 on Orin. It has
  ASR/TTS/Omni pages, including Nemotron-3.5-ASR. I could not extract numbers because the table is dynamic
  (https://nvidia.github.io/TensorRT-Edge-LLM/user_guide/performance/performance-benchmarks.html).
- **CTranslate2** supports NLLB, M2M-100, Whisper, T5, MADLAD-400 etc. on x86-64 and AArch64 CPUs plus CUDA. Jetson is
  not named in the README (https://github.com/opennmt/ctranslate2). **No published NLLB/CTranslate2 numbers on Jetson
  were found.**
- **Piper TTS**: a forum user on an AGX Orin 64 GB (not an Orin Nano) running on the CPU through ONNX Runtime got
  RTF 0.2217 (lessac high) and 0.0481 (medium). Anecdotal
  (https://forums.developer.nvidia.com/t/jetson-ai-lab-home-assistant-integration/288225/41). No Orin Nano Piper number
  was found.

### 5.3 Jetson Orin NX 16 GB
- Specs (NVIDIA Jetson Orin page): **157 TOPS** (INT8 sparse, Super), 1,024-core Ampere GPU with 32 Tensor Cores,
  8× A78AE, **16 GB 128-bit LPDDR5, 102.4 GB/s**, **10-40 W** (MAXN SUPER 40 W)
  (https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/).
- Price (1KU module): **$599 → $999** (July 2026). Orin NX 8 GB: $399 → $649. Orin Nano 8 GB module: $299 → $399.
  Orin Nano 4 GB: $199 → $349 (Notebookcheck). A carrier board is extra.
- Same bandwidth as the Orin Nano Super, so the MT floor does not improve. The extra 8 GB and 2 CPU cores remove the
  memory-budget risk (ASR + NLLB + 10 voices + OS).

### 5.4 Coming / larger
- **Jetson Orin Nano 2** (announced 2026-08-25): 78 TOPS, 8 GB, 8-core Arm CPU, "2x the inference performance of Jetson
  Orin Nano Super"; same performance at 40% less power in 15 W mode; module and dev kit in **H1 2027**; price not
  disclosed (https://nvidianews.nvidia.com/news/nvidia-announces-jetson-orin-nano-2-robotics-computer-to-redefine-entry-level-edge-ai).
  ServeTheHome: **LPDDR5X-7500, 120 GB/s**, 8× Cortex-A78, 32 Tensor Cores, 78 INT8 sparse TOPS, 15-40 W
  (https://www.servethehome.com/nvidia-announces-jetson-orin-nano-2-entry-level-edge-board-gets-new-ampere-silicon/).
- **Jetson Thor**: T5000 (2070 FP4-sparse TFLOPS, 2,560-core Blackwell, 14× Neoverse-V3AE, 128 GB 256-bit LPDDR5X,
  **273 GB/s**, 40-130 W). T4000 (1200 TFLOPS, 1,536 cores, 12× V3AE, 64 GB, **273 GB/s**, **40-70 W**)
  (https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/). Prices after July 2026: T4000 module
  $2,999 (1KU), T5000 $4,999, AGX Thor dev kit $5,499 (Notebookcheck).

---------------------------------------------------------------------------------------------------------------------

## 6. (d) Qualcomm, MediaTek, Intel N100/N150, CIX P1

### 6.1 Qualcomm QCS6490 boards
- **Thundercomm Rubik Pi 3**: QCS6490, "12 TOPS", 8 GB LPDDR4x, 128 GB UFS 2.2, 12 V 3 A USB-C PD; supports Edge Impulse
  and AI Hub (https://www.thundercomm.com/rubik-pi-3/en/docs/about-rubikpi/). Price **$179** at the Jan 2025 global
  launch (beta $159) (https://www.hackster.io/news/thundercomm-s-rubik-pi-3-edge-ai-board-developed-with-qualcomm-goes-on-sale-for-179-529c9a8384c2).
  An Arrow listing at $99 was seen (current price unverified).
- **Radxa Dragon Q6A**: QCS6490, 1× 2.7 + 3× 2.4 + 4× 1.9 GHz Kryo, "up to 12 TOPS" combined, LPDDR5 4/6/8/12/16 GB,
  85×56 mm, 12 V USB-C (https://docs.radxa.com/en/dragon/q6a). Price: Radxa cited **$59.50 (4 GB)**; AliExpress ~$62
  (4 GB) / $72 (6 GB) in Oct 2025 (https://www.cnx-software.com/2025/10/27/radxa-dragon-q6a-a-qualcomm-qcs6490-edge-ai-sbc-with-gbe-wifi-6-three-camera-connectors/).
- Measured copy bandwidth (sbc-bench): Dragon Q6A memcpy 8,404 / memset 19,660 MB/s; Rubik Pi 3 7,020 / 17,230 MB/s.
  The QCS6490 bus width was not found.
- **LLM** (Radxa docs, Genie libGenie 1.13.0, QAIRT ~2.40.1, context 1024): **Qwen2.5-0.5B on Q6A decodes at
  24.33 tok/s** (prefill 309 tok/s, TTFT 93.8 ms). Dragon Q8B: 44.25 tok/s
  (https://docs.radxa.com/en/dragon/q6a/app-dev/npu-dev/LLM/qwen2-5-0-5b-qairt-v68).
  Community report: Llama 3.2 1B on the Q6A NPU at ~12-13 tok/s, context fixed at 1024, output ~250 tokens; some users
  could not access AI Hub LLMs (anecdotal; Radxa forum threads 31144, 29847).
- **Whisper (Qualcomm AI Hub, Whisper-Small-Quantized w8a16, NPU, 30 s window, max 200 tokens)**
  (https://huggingface.co/qualcomm/Whisper-Small-Quantized):
  - QCS6490: **encoder ≈ 238 ms, decoder ≈ 23.5 ms/token**.
  - QCS8550 (proxy): 60.6 ms / 7.84 ms.
  - Dragonwing IQ-9075: 59.3 ms / 8.4 ms.
  - Derived for 15 tokens: QCS6490 ≈ 0.238 + 15 × 0.0235 = 0.59 s; QCS8550 ≈ 0.18 s.
  - AI Hub's Whisper-Base page says "currently not supported on any IoT chipset" while also listing IQ-9075/QCS8550, so
    it contradicts itself (https://aihub.qualcomm.com/iot/models/whisper_base).
- **MT on Qualcomm**: AI Hub publishes **OpusMT** models (Zh-En, Es-En).
  - OpusMT-Zh-En w8a16: decoder 1.53 ms/step on QCS8550 and 1.95 ms on IQ-9075; encoder ~4.2-4.5 ms; max sequence
    256/256; QCS6490 not listed (https://huggingface.co/qualcomm/OpusMT-Zh-En).
  - No NLLB on AI Hub was found, and none of the 10 target language pairs.
- TTS on Qualcomm: not found in this pass.

### 6.2 Radxa Dragon Q8B (Snapdragon 8cx Gen 3 / SC8280XP), alternative Qualcomm SBC
- 4× 3.0 + 4× 2.4 GHz, "29+ TOPS" (appears to be the whole system), up to 32 GB LPDDR4X-4266, PCIe 3.0 ×1 FPC, 100×75 mm.
  Launch price $149 (4 GB) / $209 (8 GB) (https://liliputing.com/radxa-dragon-q8b-is-a-single-board-pc-with-snapdragon-8cx-gen-3-pcie-3-0-and-dual-2-5-gbe-lan/).
- CNX review (2026-11-30), 16 GB unit at $329 on Arace:
  - sbc-bench memcpy 14.1-17.0 GB/s, memset 37.6-42.1 GB/s.
  - Power: idle 5.9-6.0 W; stress 35.0-35.7 W at first, 27.7-29.1 W sustained.
  - NPU failed under Armbian and needs Radxa OS packages.
  (https://www.cnx-software.com/2026/11/30/radxa-dragon-q8b-review-a-qualcomm-snapdragon-8cx-gen-3-sbc-tested-with-armbian-ubuntu-26-04/)

### 6.3 MediaTek Genio 720 / 520 (/1200)
- Genio 720: 2× A78 @ 2.4-2.6 + 6× A55 @ 2.0 GHz. NPU listed as both "8th Gen NPU 9 TOPS" and "10 TOPS (system)".
  **x32 LPDDR4X-4266 (≤8 GB) or x32 LPDDR5(X)-6400 (≤16 GB)**, 6 nm
  (https://www.mediatek.com/products/iot/genio-iot/genio-720). Derived peak: 6400 × 4 B = 25.6 GB/s.
- Genio AI Hub numbers (vendor; "representative only"), Genio 720, prompt / generative tok/s
  (https://genio.mediatek.com/doc/iot-aihub/ai_hub/model_zoo/litert_gai/performance.html):
  - Llama3.2-1B 400.57 / **24.92**
  - Qwen3-0.6B 535.94 / 22.93
  - Qwen3-1.7B 262.73 / 13.84
  - gemma3-1B 583.01 / 26.44
  - Llama3.2-3B 153.56 / 10.36
  - **Whisper-base (8w16a) 160.6 ms / 174.8 tok/s**
  - Qwen3-ASR-0.6B 127.6 / 7.1 tok/s
  - Moonshine-Tiny supported
  - No translation entries. Genio 520 LLM numbers are nearly the same.
- Genio 1200 (MT8395) sbc-bench: memcpy 14,200 / memset 19,000 MB/s.
- Board prices and availability: not found.

### 6.4 Intel N100 / N150 (portable x86)
- N100: max **1 memory channel**; DDR5-4800 supported; 6 W TDP (Intel ARK
  https://www.intel.com/content/www/us/en/products/sku/231803/intel-processor-n100-6m-cache-up-to-3-40-ghz/specifications.html ;
  N-series brief). Theoretical 38.4 GB/s (DDR5-4800) / 25.6 GB/s (DDR4-3200) (CPU-Monkey; derived: 64-bit × MT/s).
- Measured single-thread copy (sbc-bench): generic N100 memcpy 10,920 / memset 11,231 MB/s; **Radxa X4 (N100)
  8,140 / 7,970 MB/s**.
- Power: "N100 at around 30W full load" (secondhand forum anecdote, https://forum.radxa.com/t/i-tested-how-the-5bs-rk3588-fares-against-an-intel-n100/18932).
- No NPU. N150 measured bandwidth was not found (search budget exhausted).

### 6.5 CIX P1 (Radxa Orion O6) — best Arm CPU-side bandwidth measured
- 4× A720 @ 2.6 + 4× A720 @ 2.4 + 4× A520 @ 1.8 GHz, 12 MB L3, Immortalis-G720 MC10, NPU "30 TOPS"
  (INT4/INT8/INT16/FP16/TF32). **LPDDR5 128-bit, 5500 MT/s**, 8-64 GB, Mini-ITX 170×170 mm, "Recommended PSU ≥ 65W"
  (https://docs.radxa.com/en/orion/o6). Derived peak: 5500 × 16 B = 88 GB/s.
- sbc-bench: **memcpy 16,880 / memset 48,030 MB/s**, 7-zip 32,690, the highest of any Arm SBC in the table.
- Price, NPU SDK maturity and LLM/transformer support: not found. Bigger and hungrier than a Pi-class portable.

---------------------------------------------------------------------------------------------------------------------

## 7. (e) M.2 / USB accelerators usable on the Pi 5 PCIe (Gen2/Gen3 ×1)

### 7.1 Hailo-10H M.2
See section 3. 4/8 GB LPDDR4/4X on module, PCIe Gen3 ×4 electrical (×1 on Pi 5), 2.5 W typical, price not found. Its
generative-AI behaviour matches the AI HAT+ 2.

### 7.2 DeepX DX-M1
- Spec (https://deepx.ai/products/dx-m1/): **25 TOPS INT8**; M.2 module "rated at 5W maximum". Chip supports LPDDR4x or
  LPDDR5 up to 8 GB; the shipping M.2 module has **4 GB LPDDR5** (https://deepx.ai/shop_now/). PCIe Gen3 ×4 (supports
  ×1/×2). x86 and ARM hosts. **Shipping on Digi-Key.** USD price not found.
- **Vendor benchmarks on a Raspberry Pi 5 (16 GB) host** (128 in / 128 out tokens; quantization stated only for "W6"
  models):
  - Qwen2.5-0.5B: 52.8 tok/s, TTFT 154 ms
  - **Llama-3.2-1B: 28.4 tok/s**, TTFT 261 ms
  - Qwen2.5-1.5B: 22.2 tok/s
  - Qwen3-0.6B: 40.7 tok/s
  - Qwen3-1.7B: 19.8 tok/s
  - LFM2.5-1.2B: 30.7 tok/s
  - Gemma-4-E2B: 14.4 tok/s
  - Qwen3.5-0.8B: 36.0 tok/s
  - Qwen3-4B W6: 11.1 tok/s
  - The x86 host (Core Ultra 7 265K) is only ~5-10% faster, so the PCIe ×1 link on the Pi is not the bottleneck.
- **Speech on a Pi 5 host** (11 s English clip, median of 10 runs):
  | Model | NPU mem | Encoder | Transcribe | RTF |
  |---|---|---|---|---|
  | whisper-base.en | 306 MB | 0.18 s | 0.43 s | 0.040 |
  | **whisper-small.en** | 719 MB | 0.54 s | **1.16 s** | **0.106** |
  | whisper-medium.en | 1.8 GB | 1.53 s | 2.96 s | 0.270 |
  | whisper-large-v3-turbo | 1.45 GB | 2.77 s | 3.19 s | 0.292 |
  | **sensevoice-small** | 447 MB | 0.19 s | **0.19 s** | **0.019** |
- Whisper's encoder-decoder runs on the device, so the toolchain handles autoregressive decoders with cross-attention.
  NLLB is plausible but **not demonstrated**, and TTS is not listed. All numbers are vendor claims.

### 7.3 MemryX MX3
- Chip (https://developer.memryx.com/specs/mx3_datasheet.html): "Up to 6 TFLOPS per chip"; **"Total Weight memory:
  10.5MB"; "Up to 10.5M (INT8) or 21M (INT4) AI model parameters"**; activations "Group-BF16"; 0.5-3 W per chip; PCIe
  Gen3 ×2 or USB3; "optimized for a wide range of vision-based AI inference models".
- M.2 module: 4× MX3, PCIe Gen3 2-lane, max load 12.97 W, worst-case TDP 9.27 W, ARM/x86/RISC-V hosts
  (https://developer.memryx.com/specs/M.2_datasheet.html). A Pi 5 HAT+ exists (Cascade 100R). MX3+ (SLMs) is in design;
  MX4 (LLMs) is planned (https://memryx.ai/).
- Derived: 4 × 10.5M = 42M INT8 parameters per M.2. NLLB-600M (~615M parameters) would need about 15 modules.
  **Not viable for MT. Probably not for 0.6B ASR either** (600M / 42M ≈ 14 modules).

### 7.4 Axelera Metis
- Metis AIPU: "Up to 214 TOPs @ INT8", "Typical power consumption of 10W"
  (https://axelera.ai/ai-accelerators/aipu/metis). The homepage says "Typical application power 3.5-9 W", "Memory up to
  16 GB per chip", "LLM capacity up to 8B parameters" (https://axelera.ai/).
- M.2 cards 110m/113m are M.2 2280 M-key. Their memory, power and price could not be retrieved (store returned HTTP 429).
- Raspberry Pi 5 is not mentioned. The embedded board (111c) uses an RK3588 host.
- No encoder-decoder MT, Whisper or TTS evidence was found.

### 7.5 Google Coral Edge TPU
- "4 TOPS, using only 2 watts" (2 TOPS/W). TensorFlow Lite only; tensors must be quantized, "constant at compile-time",
  and 1-3-dimensional. The first generation executes feed-forward networks such as CNNs
  (https://gweb-coral-full.uc.r.appspot.com/docs/edgetpu/faq/ ; https://gweb-coral-full.uc.r.appspot.com/docs/edgetpu/models-intro/).
- Google now presents "Coral" as an open-source RISC-V NPU platform (https://developers.google.com/coral).
- **Not viable** for transformer ASR, autoregressive MT or VITS.

---------------------------------------------------------------------------------------------------------------------

## 8. Comparison table

DRAM bandwidth is the theoretical peak with a measured value in brackets. "Copy" = sbc-bench single-thread memcpy/memset
(CPU side). Maturity: ++ official, maintained examples; + community/partial; - none or unproven; x architecturally
excluded.

| Option | Price USD (date) | Power | DRAM BW | INT8 TOPS | ASR | MT (enc-dec, 10 langs) | TTS (VITS) | Key published number |
|---|---|---|---|---|---|---|---|---|
| Pi 5 (baseline) | n/r | SoC ~10 W limit | 17 GB/s [copy 5.3-6.0 / 10-14 GB/s] | — | + (CPU) | + (CPU) | + (CPU) | CM5 CPU Qwen2.5-1.5B 11.73 tok/s (CNX) |
| + AI HAT+ (Hailo-8L/8) | $70 / $110 (Oct 2024) | ~2.5 W | uses host RAM over PCIe | 13 / 26 | + Whisper tiny/base | x (decoders do not parse) | - | none for speech |
| + AI HAT+ 2 (Hailo-10H 8 GB) | $130 (Jan 2026) → **$200** (Dec 2026) | 2.5 W typ / 3 W max | LPDDR4X-4267 ("similar" to Pi 5) [≈6-7 GB/s effective, derived] | 20 (40 INT4) | + Whisper tiny-medium (zoo) | x (custom compile not possible; zoo LLMs 7-10 tok/s) | - | Llama3.2-1B 9.82 tok/s; Whisper-Small 10.44 tok/s |
| Hailo-10H M.2 | not found | 2.5 W typ | 4/8 GB LPDDR4/4X @4266 | 20 | same as above | x | - | same |
| DeepX DX-M1 M.2 (4 GB LPDDR5) | not found | ≤5 W | not stated | 25 | ++ (vendor) Whisper/SenseVoice | - (LLMs only, NLLB unproven) | - | Pi 5 host: Llama-3.2-1B 28.4 tok/s; whisper-small RTF 0.106 |
| MemryX MX3 M.2 | not found | ≤12.97 W | on-chip only (4×10.5 MB) | 6 TFLOPS/chip | x | x (42M params max) | x | — |
| Axelera Metis M.2 | not retrieved | chip 10 W typ | not retrieved for M.2 | 214 | - | - | - | — |
| Coral Edge TPU | n/r | 2 W | on-chip | 4 | x | x | x | — |
| RK3588 16 GB (OPi 5 Max/Ultra, ROCK 5B+) | $119-129 (2024 launch) | not gathered | 33.8-43.8 [STREAM ~21.5; copy 9-14 / 27-30] | 6 | ++ zipformer RTF 0.059 (NPU) | + CPU only (NPU: fp16 demo) | ++ MMS-TTS RTF 0.108/core | RKLLM Qwen2.5-1.5B 16.69 tok/s |
| RK3576 (ROCK 4D 16 GB) | $100 (May 2025) | not gathered | not confirmed [copy 4.7-5.2 / 15.5] | 6 | ++ zipformer 0.072 | + CPU (weaker A72) | ++ MMS-TTS 0.069 | RKLLM Qwen2 0.5B w4a16 32.56 tok/s |
| **Jetson Orin Nano Super 8 GB** | $249 (Dec 2024) → **$399** (Jul 2026) | 7/15/25 W | **102** [~78-81 effective, derived] | 33 dense / 67 sparse | ++ (NeMo-Speech.cpp on Orin; whisper_trt; Riva ≤2.19) | + (CTranslate2 CUDA; numbers not published) | + (Riva 2.19 FastPitch; VITS ONNX) | Llama 3.2 3B 43.07 tok/s; whisper_trt base.en 0.86 s per 20 s |
| Jetson Orin NX 16 GB | $599 → **$999** module (1KU) | 10-40 W | 102.4 | 157 sparse | ++ | + | + | — |
| Jetson Orin Nano 2 | not disclosed (H1 2027) | 15-40 W | 120 | 78 sparse | (TBD) | (TBD) | (TBD) | "2x Orin Nano Super" |
| Jetson T4000 | $2,999 module (1KU) | 40-70 W | 273 | 1200 FP4 sparse TFLOPS | ++ Riva 2.26 | ++ Riva Megatron-1B NMT | ++ Magpie | — |
| QCS6490 (Rubik Pi 3 / Dragon Q6A) | $179 (Jan 2025) / $59.50+ (Oct 2025) | 12 V input | bus not found [copy 7.0-8.4 / 17-20] | 12 | + Whisper-small 238 ms + 23.5 ms/token | - (OpusMT only on other chips, other pairs) | - | Qwen2.5-0.5B 24.33 tok/s (Genie) |
| Dragon Q8B (SC8280XP) | $149-209 (2026), 16 GB $329 | idle 6 W, load 28-36 W | LPDDR4X-4266 [copy 14-17 / 38-42] | "29+" system | + | - | - | Qwen2.5-0.5B 44.25 tok/s |
| Genio 720 | board price not found | not found | 25.6 (x32 LP5X-6400) | 9-10 | + Whisper-base 160.6 ms | - | - | Llama3.2-1B 24.92 tok/s |
| Intel N100 mini PC | n/r | 6 W TDP, ~30 W load (anecdotal) | 25.6-38.4 [copy 8.1-10.9] | — | + (CPU/OpenVINO; not researched) | + CPU | + CPU | — |
| Radxa Orion O6 (CIX P1) | not found | ≥65 W PSU recommended | 88 [copy 16.9 / 48.0] | 30 | + CPU | + CPU (highest Arm CPU bandwidth) | + CPU | — |
| RK1820/RK1828 + RK3588 kit | $889 / $1,029 (Dec 2025) | not stated | on-chip 2.5/5 GB DRAM (BW not stated) | 20 | - | - (decoder-only LLMs) | - | 59-180 tok/s (3B/7B, vendor chart) |

---------------------------------------------------------------------------------------------------------------------

## 9. Which options could plausibly run all three stages for 10 languages in real time?

Budget model (assumption): ASR finalization + MT + first TTS audio ≤ 1 s after the end of each segment, sustained for
continuous speech. With 10 voices, TTS throughput must be ≥ 10× real time in aggregate.

1. **Jetson Orin Nano Super 8 GB: plausible (best value), must be measured.**
   - MT: batched NLLB-600M int8 on the GPU, floor ≈ 4.3-5.5 ms/step, so about 0.21-0.27 s for 50 steps (derived;
     ≈0.10-0.13 s with a vocabulary shortlist).
   - ASR: Nemotron/Parakeet 0.6B streaming through NeMo-Speech.cpp, which NVIDIA says is verified on JP 7.2 + Orin, or
     ONNX Runtime CUDA / TensorRT.
   - TTS: VITS/Piper ONNX on the GPU or the 6 A78AE cores.
   - Risks:
     - 8 GB unified memory. Riva's Orin footprints were 4 GB (parakeet-0.6b streaming) and 9 GB (megatron-1b NMT);
       leaner runtimes are needed.
     - The CPU-side bandwidth is only Pi-class.
     - Riva dropped Orin.
     - The price is now $399.
     - Kits were reported out of stock (Jul 2026).
     - No NLLB-on-Jetson benchmark has been published.
2. **Jetson Orin NX 16 GB: plausible, more headroom** (same 102.4 GB/s; RAM is no longer the risk). $999 module + carrier,
   10-40 W.
3. **Jetson Orin Nano 2: likely the best fit once available (H1 2027)**: 120 GB/s, 8 cores, 15-40 W, price unknown.
4. **RK3588 16 GB LPDDR5: marginal.**
   - ASR (zipformer streaming) and TTS (MMS-TTS) on the NPU fit with official examples.
   - MT on 4× A76 has a 0.5-1.0 s bandwidth floor at 50 steps and is near compute-bound at batch 10 (derived). A <1 s
     total is unlikely without a smaller MT model or a vocabulary shortlist plus aggressive engineering.
   - Running NLLB on the NPU is unproven.
5. **Pi 5 + DX-M1: unproven.**
   - It is the only Pi add-on with credible on-paper ASR numbers (whisper-small RTF 0.106, SenseVoice RTF 0.019 on a Pi 5
     host) and decent LLM decode.
   - NLLB and TTS on DX-M1 are not shown, so MT stays on the Pi 5 CPU at ~1.3 s per 50 steps (derived).
   - Price unknown.
6. **Pi 5 + AI HAT+ 2 (Hailo-10H): no.**
   - Decode is slower than the Pi CPU (CNX, Geerling).
   - No custom model compile, so no NLLB.
   - Whisper-Small decode alone is ~1.44 s for 15 tokens (derived).
   - It adds no DRAM bandwidth (Upton).
7. **QCS6490, Genio 720, N100, RK3576: no for the full stack.**
   - Bandwidth is ≤ ~25-38 GB/s theoretical, with Pi-class measured CPU copy for QCS6490 and RK3576.
   - There is no maintained encoder-decoder MT path on their NPUs for these language pairs.
   - Batch-1 LLM-as-translator decode is 12-25 tok/s at 1B, which means seconds for 10 languages.
8. **MemryX MX3, Coral: architecturally excluded.** **Axelera Metis M.2: unknown** (no M.2 memory/price/Pi data found).
9. **Thor T4000/T5000: certainly feasible with the official Riva ASR+NMT+TTS stack (2.26) and 273 GB/s**, but $2,999+
   and 40-70/130 W put it outside "SBC portable".

Why more TOPS on a Pi add-on cannot fix MT (physics summary):
- Autoregressive decode streams all decoder and output-projection weights once per generated step (~0.44 GB for
  NLLB-600M int8).
- The step time floor is bytes ÷ DRAM bandwidth.
- Accelerators that carry their own LPDDR4X-4267 (Hailo-10H) sit at the same roofline as the Pi 5's 17 GB/s or below it.
- Accelerators without DRAM (Hailo-8, MX3, Coral) must re-stream weights over the Pi's PCIe ×1 link (~0.5-1 GB/s), which
  is worse still.
- Only boards with a wider DRAM bus actually lower the floor: 128-bit LPDDR5 (Jetson, CIX P1), 64-bit LPDDR5 (RK3588),
  or 256-bit LPDDR5X (Thor).

---------------------------------------------------------------------------------------------------------------------

## 10. Not found / open questions (search budget exhausted late in the pass)
- Published NLLB / CTranslate2 / Marian decode numbers on any Jetson Orin; measured GPU memory bandwidth on Orin Nano Super.
- DeepX DX-M1 M.2 price and module length (the Pi M.2 HAT+ takes 2230/2242); whether its compiler handles NLLB (shared
  256k-vocabulary projection, cross-attention KV cache); any TTS support.
- Hailo-10H DRAM bus width; whether HailoRT GenAI supports batched decode; encoder latency for zoo Whisper models.
- Axelera Metis M.2 memory, power, price and Pi 5 support.
- Current (Dec 2026) street prices of RK3588/RK3576/QCS6490 boards after the 2026 DRAM price increases.
- QCS6490 memory bus width; Genio 720 board availability and prices; N150 measured bandwidth; measured N100 system power.
- CIX P1 NPU SDK maturity for transformers; Orion O6 price and measured power.
- The Raspberry Pi AI HAT+ 2 product brief PDF (CID-font encoded, not text-extractable here) may hold official power
  figures.
- RKNN conversion feasibility for NLLB (fixed shapes, int8 attention accuracy); sherpa-onnx RKNN support status (not verified).

## 11. Sources (all accessed 2026-12-16)
Raspberry Pi / Hailo
- https://www.raspberrypi.com/products/ai-hat-plus-2/
- https://www.raspberrypi.com/news/introducing-the-raspberry-pi-ai-hat-plus-2-generative-ai-on-raspberry-pi/
- https://www.raspberrypi.com/news/when-and-why-you-might-need-the-raspberry-pi-ai-hat-plus-2/
- https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html
- https://www.raspberrypi.com/documentation/computers/processors.html
- https://raspberrypi.com/products/ai-kit
- https://techcrunch.com/2024/06/04/raspberry-pi-partners-with-hailo-for-its-ai-extension-kit
- https://techcrunch.com/2024/10/24/raspberry-pi-releases-more-ai-focused-add-ons
- https://www.cnx-software.com/2026/01/15/raspberry-pi-ai-hat-2-targets-generative-ai-llm-vlm-with-hailo-10h-accelerator/
- https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/
- https://jeffgeerling.com/blog/2026/raspberry-pi-ai-hat-2
- https://heise.de/-11136612
- https://www.elektormagazine.com/news/raspberry-pi-ai-hat-2 (LPDDR4X-4267; via search result)
- https://www.tomshardware.com/uk/raspberry-pi/raspberry-pi-ai-hat-plus-2-review (body not readable)
- https://github.com/hailo-ai/hailo_model_zoo_genai
- https://raw.githubusercontent.com/hailo-ai/hailo_model_zoo_genai/main/docs/MODELS.rst
- https://hailo.ai/blog/bringing-generative-ai-to-the-edge-llm-on-hailo-10h/
- https://hailo.ai/products/ai-accelerators/hailo-10h-ai-accelerator/
- https://hailo.ai/products/ai-accelerators/hailo-10h-m-2-generative-ai-acceleration-module/
- https://hailo.ai/hailo-files/hailo-10h-m-2-key-m-et-datasheet-en/ (8.25 W max; via search result)
- https://up-board.org/hailo-10h-m2-ai-acceleration-module/ (4266 MT/s; via search result)
- https://github.com/hailocs/hailo-whisper
- https://community.hailo.ai/t/automatic-speech-recognition-pipeline-with-whisper-model/13127
- https://community.hailo.ai/t/whisper-small-for-hailo-10h/19473
- https://community.hailo.ai/t/is-there-a-documented-flow-for-compiling-a-custom-fine-tuned-llm-to-the-hailo-10h-llm-pipeline/19497
- https://community.hailo.ai/t/i-compiled-an-llm-for-the-hailo-10h/19685
- https://community.hailo.ai/t/har-cannot-be-recompiled-with-dfc-5-2-0-due-to-context-partition-topology-error-which-blocks-lora-deployment/18892
- https://community.hailo.ai/t/parse-transformer-decoder/11480
- https://community.hailo.ai/t/text-decoder-on-hailo8/6734
- https://www.eenewseurope.com/en/how-transformers-impact-edge-ai-chip-design/

Rockchip
- https://www.rock-chips.com/a/en/products/RK35_Series/2022/0926/1660.html
- https://github.com/airockchip/rknn-llm
- https://raw.githubusercontent.com/airockchip/rknn-llm/main/benchmark.md
- https://github.com/airockchip/rknn_model_zoo
- https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main/examples/lite_transformer/README.md
- https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main/examples/mms_tts/README.md
- https://docs.radxa.com/en/rock5/rock5b/app-development/ai/whisper
- https://tinycomputers.io/posts/rockchip-rk3588-npu-benchmarks.html
- https://turingpi.com/?p=722245
- https://forum.radxa.com/t/rock-5-in-itx-form-factor/20005?page=3
- https://www.cnx-software.com/2024/08/01/rockchip-rk3588-powered-orange-pi-5-max-sbc-features-up-to-16gb-lpddr5-2-5gbe-onboard-wifi-6e-and-bluetooth-5-3/
- https://linuxgizmos.com/orangepi-5-ultra-with-16gb-ram-rk3588-soc-and-2-5gbe-port-for-125/
- https://hackster.io/news/the-orange-pi-5-ultra-packs-four-lanes-of-pcie-gen-3-eight-cores-a-six-tops-npu-and-more-71a2615c888b
- https://www.cnx-software.com/2024/07/27/radxa-rock-5b-plus-sbc-lpddr5-memory-emmc-flash-wifi-6-two-m-2-m-key-sockets-4g-lte-5g/
- https://radxa.com/blog/ROCK-5C-Official-Announcement
- https://www.notebookcheck.net/Radxa-releases-Rock-5C-and-Rock-5C-Lite-to-take-on-Raspberry-Pi-5.822579.0.html
- https://linuxgizmos.com/radxa-rock-4d-with-rk3576-soc-pcie-gen2-x1-gigabit-ethernet-and-poe-support/
- https://docs.radxa.com/en/rock4/rock4d
- https://www.cnx-software.com/2025/12/30/rockchip-rk1820-rk1828-so-dimm-and-m-2-llm-vlm-ai-accelerator-modules-devkits-and-benchmarks/
- https://www.cnx-software.com/2026/11/17/rockchip-rk3668-switches-to-cortex-a725-and-cortex-a520-cores-engineering-samples-planned-for-q1-2027/
- https://raw.githubusercontent.com/ThomasKaiser/sbc-bench/master/Results.md

NVIDIA
- https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/
- https://jetson-ai-lab.com/archive/benchmarks.html
- https://forums.developer.nvidia.com/t/jetson-orin-nano-super-dev-kit-performance/318719
- https://github.com/NVIDIA-AI-IOT/whisper_trt
- https://docs.nvidia.com/deeplearning/riva/user-guide/docs/support-matrix/support-matrix.html
- https://docs.nvidia.com/deeplearning/riva/user-guide/docs/release-notes.html
- https://forums.developer.nvidia.com/t/nvidia-riva-support-for-jetson-orin-nano-with-jetpack-7-2/378939
- https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo-speech.cpp
- https://nvidia.github.io/TensorRT-Edge-LLM/user_guide/performance/performance-benchmarks.html
- https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/
- https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/
- https://www.notebookcheck.net/Nvidia-quietly-increases-Jetson-prices-by-up-to-101.1348323.0.html
- https://hwbusters.com/news/nvidia-jetson-prices-jump-up-to-101-the-249-orin-nano-super-is-now-399/
- https://www.cnx-software.com/2026/07/22/nvidia-increases-the-price-of-jetson-modules-and-devkits-by-up-to-101/ (timed out; content via the two above)
- https://nvidianews.nvidia.com/news/nvidia-announces-jetson-orin-nano-2-robotics-computer-to-redefine-entry-level-edge-ai
- https://www.servethehome.com/nvidia-announces-jetson-orin-nano-2-entry-level-edge-board-gets-new-ampere-silicon/
- https://www.storagereview.com/news/nvidia-jetson-orin-nano-2-78-tops-and-2x-the-inference-of-its-predecessor-arriving-first-half-of-2027
- https://forums.developer.nvidia.com/t/jetson-ai-lab-home-assistant-integration/288225/41
- https://github.com/opennmt/ctranslate2

Qualcomm / MediaTek / Intel / CIX
- https://www.thundercomm.com/rubik-pi-3/en/docs/about-rubikpi/
- https://www.hackster.io/news/thundercomm-s-rubik-pi-3-edge-ai-board-developed-with-qualcomm-goes-on-sale-for-179-529c9a8384c2
- https://docs.radxa.com/en/dragon/q6a
- https://www.cnx-software.com/2025/10/27/radxa-dragon-q6a-a-qualcomm-qcs6490-edge-ai-sbc-with-gbe-wifi-6-three-camera-connectors/
- https://docs.radxa.com/en/dragon/q6a/app-dev/npu-dev/LLM/qwen2-5-0-5b-qairt-v68
- https://forum.radxa.com/t/finally-got-llama-3-2-1b-running-on-the-dragon-q6a-npu-armbian-ubuntu-24-04/31144
- https://forum.radxa.com/t/running-llms-on-dragon-q6a-npu-setup-guide-questions/29847
- https://huggingface.co/qualcomm/Whisper-Small-Quantized
- https://aihub.qualcomm.com/iot/models/whisper_base
- https://huggingface.co/qualcomm/OpusMT-Zh-En
- https://liliputing.com/radxa-dragon-q8b-is-a-single-board-pc-with-snapdragon-8cx-gen-3-pcie-3-0-and-dual-2-5-gbe-lan/
- https://www.cnx-software.com/2026/11/30/radxa-dragon-q8b-review-a-qualcomm-snapdragon-8cx-gen-3-sbc-tested-with-armbian-ubuntu-26-04/
- https://www.mediatek.com/products/iot/genio-iot/genio-720
- https://genio.mediatek.com/doc/iot-aihub/ai_hub/model_zoo/litert_gai/performance.html
- https://www.intel.com/content/www/us/en/products/sku/231803/intel-processor-n100-6m-cache-up-to-3-40-ghz/specifications.html
- https://www.cpu-monkey.com/en/cpu-intel_processor_n100
- https://forum.radxa.com/t/i-tested-how-the-5bs-rk3588-fares-against-an-intel-n100/18932
- https://docs.radxa.com/en/orion/o6

M.2 / USB accelerators
- https://deepx.ai/products/dx-m1/
- https://deepx.ai/shop_now/
- https://developer.memryx.com/specs/mx3_datasheet.html
- https://developer.memryx.com/specs/M.2_datasheet.html
- https://developer.memryx.com/specs/operators/operators.html
- https://memryx.ai/
- https://axelera.ai/
- https://axelera.ai/ai-accelerators/aipu/metis
- https://gweb-coral-full.uc.r.appspot.com/docs/edgetpu/faq/
- https://gweb-coral-full.uc.r.appspot.com/docs/edgetpu/models-intro/
- https://developers.google.com/coral

Model configs (for the derived byte counts)
- https://huggingface.co/facebook/nllb-200-distilled-600M/raw/main/config.json
- https://huggingface.co/facebook/nllb-200-distilled-1.3B/raw/main/config.json
