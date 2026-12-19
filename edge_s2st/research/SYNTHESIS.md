# Edge S2ST on Raspberry Pi 5: consolidated research synthesis

Date: 2026-12-16. Inputs: 9 research dimensions with an adversarial fact-check. Target: live English → ne, dz, ur, af, sw, fr, ms, my, si, vi, fully offline, with the device hosting its own Wi-Fi.

**Status tags:**
- [V] verified
- [C] corrected (the corrected value is used)
- [U] unverifiable
- [NC] not checked
- [D] derived here, with the arithmetic shown
- "vendor": verified as quoted, but the vendor ran it

Roofline tables use only [V], [C] and [D]-from-[V/C] inputs. No finding had status "refuted". Claims that were overturned appear as corrections in §9.

## 0. Decision summary

1. **Per-word lag under 1 s is not physically reachable** for the 5 verb-final targets (ne, ur, si, my, dz). For any target it would be 2-4x faster than professional interpreters, whose ear-voice span is 2-4 s [V].
   - The spec we can honestly meet: **commit latency ≤ 1 s**. This runs from the end of an English phrase or clause to committed translated text on the phones and the first audio of that segment.
   - Add computation-aware StreamLAAL/ATD targets of about 2 s for the SVO group and 3-3.5 s for the SOV group (§4).
2. **Pi 5, CPU only:**
   - ASR fits. Nemotron-class 0.6B streaming at 560 ms chunks has a measured Pi 5 RTF of 0.34-0.36 [C].
   - 10-target MT fits only with a custom runtime: encode once, batched greedy decode with 10 rows, trimmed vocabulary, int8/int4, or distilled students (§6, §8).
   - **10 simultaneous neural voices do not fit on 4 A76 cores.** Ten Piper-class voices need 2.6-3.9 cores; the current voice mix needs 6.2-9.3 [D]. TTS must move to listener phones where voices exist, be generated on demand, or use cheaper voices.
3. **DRAM read bandwidth caps every autoregressive decoder** (13.78 GB/s at 1 thread, 10.5 GB/s at 4 threads, measured [V]). Once the vocabulary is trimmed, batched 10-language NLLB decode becomes compute-bound at about 18-23 ms per step [D]. From there the lever is fewer MACs (students, shallow decoder), not fewer bits.
4. **The onboard Wi-Fi accepts only 8 clients** (measured on Pi 5 [C]). Use an MT7612U USB adapter or an MT7915/MT7981-class AP. Give each listener one WebSocket and bundle Opus into messages of 100 ms or more (21-26% airtime for 50 listeners [V]).
5. **Only Jetson Orin-class boards (102 GB/s) clearly have headroom** for all three stages across 10 languages. Hailo-10H does not speed up MT decode: the Pi CPU decodes 1.3-1.9x faster [V].
6. **No prior art shows under-1 s speech-to-speech on a Pi-class board, even for one language pair.** The best measured Pi 5 cascade has a computation-aware LongYAAL of 3.53-7.12 s, for one text-only target [V].

## 1. Roofline sheet

### 1.1 Pi 5 (BCM2712): specs and measured ceilings

| Item | Value | Status |
|---|---|---|
| CPU | 4x Cortex-A76 r4p1 @ 2.4 GHz, 16 nm; L1 64+64 KB; L2 512 KB/core; L3 2 MB shared | V |
| ISA | ARMv8.2-A + FP16 (fphp/asimdhp) + DotProd (asimddp). **No i8mm, BF16, SVE/SVE2 or FP16FML** | V |
| FP32 peak | 4 x 2.4e9 x 2 pipes x 4 lanes x 2 = **153.6 GFLOPS** (38.4 per core) | V/D |
| FP16 peak | **307.2 GFLOPS**; requires FP16 accumulation, since there is no FMLAL | V/D |
| INT8 SDOT peak | 4 x 2.4e9 x 2 x 32 = **614.4 GOPS**. SDOT throughput of 2 per cycle is taken from the Neoverse N1 SWOG (N1 is derived from A76); the A76 SWOG returns 404 | V/D |
| RPi/Google "~2.0 TOPS INT8" | Impossible: it would need 6.5 SDOT per cycle per core | D |
| FP32 GEMM, 1 core | 36.2 GFLOPS (94% of peak) | V |
| ggml mul_mat, 4 threads (2023 builds) | F16 93, Q8_0 88, Q4_0 71, F32 44 GFLOPS at 2048². Older commit 8a2bee6 gave 61.5 / 62.7 / 66.8 / 29.1 at 4096² | V/C |
| Effective INT8 (llama.cpp prefill, 4 threads) | Q4_0: **209 GOPS** (pp512 289.92 t/s x 2 x 0.36e9) to 235 GOPS (pp128). Q8_0: **180 GOPS**. That is 34-38% of peak | C |
| HPL FP64 | 35.2-37.9 GFLOPS at 12.7-13.8 W | V |
| DRAM | LPDDR4X-4267, 32-bit: 4267e6 x 4 B = **17.07 GB/s**. Clock is fixed | V/D |
| Measured read (llama-roofline, 2 GB board) | **13.78 GB/s at 1 thread, 12.7 at 2, 10.5 at 4**. Copy falls from 10.3 to 6.5 GB/s | V |
| sbc-bench memchr, 1-thread read | 13.8-14.9 GB/s (81-87% of theoretical) | V |
| memcpy (tinymembench, 1 thread) | 4.8-6.0 GB/s. This counts bytes copied, so it is not a proxy for weight streaming | V |
| llama.cpp decode | tok/s = **11.82 GB/s ÷ bytes per token** (R² = 0.9996) | V |
| Ridge point | 36 ops/B theoretical. Effective: about 15 (INT8: 180 ÷ 11.8) to about 18-20 (Q4_0) | C |
| Decode-step floor | ≥ 8.5 ms per 100 MB of weights at 11.8 GB/s; 5.9 ms at 17.07 GB/s | V/D |
| Decode thread knee | **2 threads is best**: 33.84 t/s vs 27.28 at 4 threads (-19.4%). At 4 threads energy per token is +61% (24.02 t/s at 5.12 W vs 31.94 t/s at 4.23 W on 1 thread, PMIC) | V |
| Clock scaling | 1.5 → 2.4 GHz gives 4-thread decode +9%. A 3.0 GHz overclock gives GB6 multi-core +2% | V |
| Overclock | Firmware cap 3.0 GHz. About half of roughly 20 boards reach 3.0 GHz. Core power goes from 5.44 W to 11.03 W at 3.0 GHz / 1.10 V | V/C |
| Firmware memory tuning | banklow=1 + NUMA interleave are default since rpi-eeprom 2024-12-07; versus pre-tuning, GB6 is +7.9% single / +20.2% multi at stock clock. PassMark write regressed from 11.5 to about 8 GB/s | C/V |
| 16 KB-page kernel | Already the default (kernel_2712.img) | V |
| GPU (VideoCore VII) | 76.8-92.2 GFLOPS theoretical. LiteRT GPU is 2.75-3.71x slower than CPU; QPU INT GEMM about 20 GOPS. **Exclude** | V |
| Thermal | Bare board soft-throttles within 30 s (2256 MHz at 83.4 °C). Active Cooler + case holds 2.4 GHz, max 71.4 °C over 120 s of stress. Throttling 80-85 °C; at 85 °C the CPU drops to 1.5 GHz | V |
| Power (wall) | Idle 2.4-3.3 W; stress 8.8-9.8 W; HPL 12.7-13.8 W; LLM peak 10.5-13.9 W. PMIC: idle 1.72 W, 4-thread decode 5.1-5.3 W | V |
| PSU / battery | A 5 V/5 A PD supply allows 1.6 A to USB (otherwise capped at 600 mA). Battery: 74 Wh ÷ 12 W = 6.2 h before conversion losses | V / D |
| PCIe | Gen2 x1 = 500 MB/s. Gen3 ≈ 985 MB/s, not certified | V/D |
| Wi-Fi | CYW43455, 1x1 802.11ac (433.3 Mb/s link). Client iperf 186-268 Mb/s | V |
| Price | 8 GB $175, 16 GB $385 (Nov 2026). Every SKU has the same 17.07 GB/s | V |

### 1.2 Measured speed anchors on Pi-class hardware

| Workload | Result | Board, threads, date | Status |
|---|---|---|---|
| whisper.cpp encode, per 30 s window | tiny 1.05-1.11 s; base 2.36-2.48 s; small 8.08-8.34 s; medium 26.4 s | Pi 5, 4 threads, Nov 2023 builds | V |
| Nemotron 3.5 ASR streaming, int8, sherpa-onnx 1.13.8 | RTF ≈ 1.8 at 80 ms chunks, 0.9-1.0 at 160 ms, **0.34-0.36 at 560 ms**, 0.18-0.22 at 1120 ms. Finalization median **276 ms**, p90 519 ms. RAM 1.40 GB | Pi 5 16 GB, 4 threads, Oct 2026 (EdgeDecision) | C |
| Parakeet TDT 0.6B v2 int8 (sherpa-onnx) | 0.30 s for a 2.6-3 s command (RTF ≈ 0.10-0.115). v3: 0.34 s | Pi 5, 4 threads (OHF) | C |
| Parakeet TDT v2 int8 | RTF 0.21 | CM5, threads not stated, May 2025 | V (threads unknown) |
| Parakeet TDT v2 int8 | RTF 0.088 at 4 threads, 0.220 at 1 thread | RK3588 A76 cores | V |
| Moonshine streaming Tiny / Small / Medium | 237 / 527 / 802 ms from end of speech to final transcript | Pi 5, threads not stated, vendor, pre-fix build | V vendor |
| llama.cpp Qwen2.5-0.5B Q4_0 | tg 34.22 t/s (2 threads); pp512 289.92 t/s (4 threads) | Pi 5 2 GB, commit 836d571, ~Oct 2026 | V/C |
| llama.cpp Qwen2.5-1.5B Q4_0 | tg 12.43 t/s (2 threads) | same | V |
| Gemma-4-E2B Q4_K_M | 7.5 t/s decode; first response 2.0 s | Pi 5 16 GB | V |
| Piper | RTF 0.148 (one forum run, 22.05 kHz voice, threads unknown). Turkish medium voice: RTF 0.53 with background load | Pi 5 | V |
| Piper medium (sherpa-onnx) | RTF 0.774 at 1 thread, 0.357 at 4 threads | **Pi 4** (A72) | V |
| NLLB-600M int8, CTranslate2 | About 1.1 s per translation (2 threads, target-script vocab restriction, full app running) | Pi 5 8 GB, Nov 2026 | V |

### 1.3 Alternative boards and accelerators

| Platform | Memory bandwidth | Compute | Power, price | Speech/LLM evidence | Notes |
|---|---|---|---|---|---|
| Pi 5 + AI HAT+ 2 (Hailo-10H) | Own 8 GB LPDDR4X-4267 (same class as the Pi); PCIe x1 | 40 TOPS INT4 / 20 INT8 | 2.5-3 W; $130 at launch, now $200 | Whisper Base 25.2 tok/s and Small 10.44 tok/s decode [V vendor]. LLM decode is slower than the Pi CPU, e.g. Qwen2.5-1.5B 6.74 vs 11.73 t/s [V]. Prefill of 96 tokens: 320 ms vs 2039 ms on CPU [V vendor] | Custom LLM compile is not supported (LoRA only). Users can compile Whisper tiny/base with a 5 s input and decoder seq-32 [C]. No NLLB path. Blocks NVMe |
| Pi 5 + DeepX DX-M1 (M.2) | 4 GB LPDDR5 on module | 25 TOPS INT8 | ≤ 5 W; price not found | With a Pi 5 host: whisper-small.en RTF 0.106, SenseVoice RTF 0.019, Llama-3.2-1B 28.4 t/s [V vendor] | No NLLB or TTS results published |
| RK3588, 16 GB | 64-bit; 33.8 GB/s theoretical (LPDDR4X-4224) to 43.8 GB/s (LPDDR5-5472). STREAM ~21.5 GB/s. Under contention triad drops from 21.53 to 11.75 GB/s and decode falls 46% | 4x A76 + 4x A55; NPU 6 TOPS | HPL 53.3 GFLOPS at 11.5 W; $119-129 (2024 prices [NC]) | NPU: zipformer RTF 0.059, MMS-TTS RTF 0.108 per core, Whisper-base RTF 0.234 [V vendor]. Pi 5 is 1.23-1.63x slower on identical whisper.cpp commits [V] | RKLLM is decoder-only; no NLLB on the NPU; LPDDR5 boards are not faster in practice [V] |
| Jetson Orin Nano Super 8 GB | 128-bit LPDDR5, 102 GB/s. GPU achieves about 72-78 GB/s (MLC decode) [C] | 33 dense / 67 sparse INT8 TOPS; 17 TFLOPS FP16 dense | 7-25 W; **$399** (since Jul 2026, was $249) | Llama-3.2-3B INT4: 43.07 t/s vendor, 39.94 independent [C]. whisper_trt base.en: 0.86 s per 20 s of audio [V vendor] | Riva dropped Orin in 2.24. NeMo-Speech.cpp is "verified on JP7.2+Orin" (vendor). CTranslate2 CUDA on arm64 needs a source build |
| Jetson Orin NX 16 GB | 102.4 GB/s | 157 TOPS sparse | 10-40 W; $999 module | Versus Pi 5: ASR (94M) 65x faster (partly fp16 vs fp32), LLM 3.8x, at 21-37 W [V] | Same floors as Nano Super, but 16 GB |
| Jetson Orin Nano 2 | 120 GB/s | 78 TOPS | 15-40 W; H1 2027 | none | MT gain over Super ≤ 120/102 = 1.18x [D] |
| Radxa Orion O6 (CIX P1) | 128-bit LPDDR5-5500 = 88 GB/s; memcpy 16.9 / memset 48.0 GB/s | 12 cores; 30 TOPS NPU | PSU ≥ 65 W | none | Not portable |
| Radxa Dragon Q8B (SC8280XP) | memcpy 14.1-17.0 GB/s | 8 cores | 27.7-29.1 W under stress | NPU failed under Armbian | V |
| Jetson T4000 (Thor) | 273 GB/s | Blackwell | 40-70 W; $2,999 | Official Riva ASR + NMT + TTS, but NMT and Magpie cover only fr and vi of the 10 targets | V |
| Excluded | MemryX MX3 (42M INT8 params per M.2); Coral (CNN only); Hailo-8/8L (no LLM support, shares Pi RAM); RK3576, QCS6490, Genio 720, N100 (Pi-class bandwidth) | | | | V/NC |

### 1.4 Converting i7-11800H 4-core proxy numbers to Pi 5

**Same-software ratios:**
- faster-whisper + CTranslate2 int8_float32, 4 threads on both: Pi 5 is 2.99-3.88x slower than an i7-8650U [V].
- Moonshine on ORT: Pi 5 is 2.98-3.43x slower; the x86 CPU is unknown [V].
- whisper.cpp small encode: Pi 5 8308 ms vs i7-11800H 6021 ms and i7-11850H 4344 ms, i.e. 1.38-1.91x [V]. The builds differ, so this understates the gap.

**Bandwidth:**
- i7-11800H theoretical is 51.2 GB/s, 3.0x the Pi 5 [D: 51.2/17.07].
- The proxy's mixed 8+16 GB DIMMs are unmeasured.

**Projections [D]:**
- Nemotron: 22.5 CPU-s/min x 2.99-3.88 = 67-87 CPU-s/min. That is 1.12-1.46 core-s per audio-s, or 28-36% of 4 cores.
- Parakeet v2: 8.8-11.8 x 2.99-3.88 = 26-46 CPU-s/min (11-19%).
- Cross-check: the measured Pi 5 Nemotron 3.5 RTF of 0.34-0.36 at 4 threads bounds CPU use to 0.35-1.4 core-s/s [D: RTF x 1 to RTF x 4].

**Caveats:**
- The proxy's AVX-512 VNNI kernels have no A76 equivalent (no i8mm), so INT8/INT4 code may scale worse than 3x.
- ORT MatMulNBits accuracy_level alone changes Pi 5 latency by 3-4.3x [V]. Compare only like-for-like builds and flags.

**Key sources for §1:**
- https://www.raspberrypi.com/documentation/computers/processors.html
- https://documentation-service.arm.com/static/6687d73a69e89f01e39c4507 (N1 SWOG)
- https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/
- https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/diagnose/
- https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/
- https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/clock-and-threads/
- https://github.com/ggml-org/whisper.cpp/issues/89
- https://raw.githubusercontent.com/raspberrypi/rpi-eeprom/master/firmware-2712/release-notes.md
- https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-010139-WP-1-Use-case-specific%20thermal%20performance%20of%20Raspberry%20Pi%20SBCs.pdf
- https://raw.githubusercontent.com/lucapgt/edgedecision/main/docs/PAPER.md
- https://github.com/OHF-Voice/wyoming-faster-whisper
- https://raw.githubusercontent.com/hailo-ai/hailo_model_zoo_genai/main/docs/MODELS.rst
- https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/
- https://deepx.ai/products/dx-m1/
- https://turingpi.com/?p=722245
- https://github.com/airockchip/rknn_model_zoo
- https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/
- https://forums.developer.nvidia.com/t/jetson-orin-nano-super-dev-kit-performance/318719
- https://arxiv.org/html/2610.07026
- https://raw.githubusercontent.com/fboglind/compute-aware-edge-StreamST/main/reports/report.pdf

## 2. Language coverage matrix

### 2.1 MT options (eng → X; higher is better unless noted)

| Target | NLLB 600M / 1.3B-dist / 3.3B chrF++ (Meta, FLORES-200 devtest) [V] | NLLB-600M chrF++ (Helsinki re-eval) [V] | MADLAD-3B **chrF** (not ++) [V] | Bergamot/Firefox student: FLORES+ chrF++ vs NLLB-600M [V] | Best Opus-MT chrF [NC] | HPLT v2 [V] | TranslateGemma eval [V] | NLLB tokens ÷ EN [V] | Word order [V] |
|---|---|---|---|---|---|---|---|---|---|
| ne (npi_Deva) | 49.0 / 47.9 / 46.3 | 47.2 | 41.8 | **none** | 21.2 (unusable) | yes | training data only | 1.18 | SOV, postpositions |
| dz (dzo_Tibt) | **30.1 / 32.4 / 32.6** | 28.8 | 42.5 (NLLB-54B: 45.4) | **none** | 24.4 | **none** | training data only | 1.48 | verb-final, RelN |
| ur (urd_Arab) | 46.6 / 47.9 / 48.3 | 45.0 | 44.0 | **50.68 vs 44.68** (base-memory) | 48.4 | yes | MetricX 4B 5.67 / 27B 3.12 | 1.30 | SOV, postpositions |
| af (afr_Latn) | 62.4 / 64.0 / 64.7 | 61.0 | 66.1 | **67.00 vs 61.21** | 68.4 | yes | training data only | 1.22 | V2 + SOV subclauses |
| sw (swh_Latn) | 58.0 / 58.8 / 60.0 | 56.1 | 57.6 | **none** | 53.1 | yes (v1 + v2) | MetricX sw_KE 4B 10.65 / 27B 4.45 | 1.13 | SVO |
| fr | 67.0 / 68.8 / 69.6 | 65.2 | 72.1 | **68.82 vs 65.24** | 72.5 | no | MetricX 4B 2.97 / 27B 2.19 | 1.35 | SVO |
| ms (zsm_Latn) | 63.5 / 65.5 / 66.3 | n/a | 64.8 | **66.81 vs 62.86** (tiny; MetricX favours NLLB 2.63 vs 2.74) | 53.0 | yes | training data only | 0.96 | SVO |
| my (mya_Mymr) | **29.3 / 31.3 / 30.9** | 27.9 | 40.5 | **none** | 32.6 | **none** | training data only | 1.59 | SOV, RelN |
| si (sin_Sinh) | 42.4 / 43.7 / 43.9 | 39.0 | 46.0 | **none** | 46.4 (240M tc-bible) | yes | training data only | **1.68** | SOV (RelN coding disputed) |
| vi | 56.4 / 58.4 / 59.3 | 55.1 | 57.2 | **60.49 vs 55.13** | 60.0 | yes | MetricX 4B 2.87 / 27B 1.97 | 1.18 | SVO |
| **Mean** | 50.47 / 51.87 / 52.19 | | | | | | | | |

**Coverage** [C]:
- Only three families with usable quality cover all 10 targets: NLLB-200, MADLAD-400 MT (3B/7.2B/10.7B) and TranslateGemma (4B+).
- NLLB-200-distilled-600M is the only sub-1B model with usable quality on all 10.
- opus-mt-tc-bible-big-…-mul (241M) nominally covers all 10, but its chrF is dzo 4.6, npi 1.0, sin 12.7 and mya 15.0, so it is unusable.

**Families that miss targets:**
- M2M-100 / SMaLL-100: no Dzongkha. M2M-100's tokenizer maps 96.1% of Dzongkha characters to UNK.
- SeamlessM4T v2: no si or dz. Speech output only for fr, sw, ur and vi.
- Firefox/Bergamot: 5 of 10 (af, fr, ms, ur, vi). Its registry has no runs for ne, dz, sw, my or si.
- HPLT v2: 7 of 10 (no dz, my or fr).
- VoxNexus-MT and HY-MT1.5: 5 of 10 each.

**Scaling NLLB buys little:**
- Mean chrF++ gains over 600M: 1.3B-distilled +1.4, 3.3B +1.7, 54B MoE +1.9 [D].
- Nepali gets worse with size: 49.0 → 45.5.

**Licences** [V]:
- NLLB and Seamless: CC-BY-NC-4.0. The NLLB card says it is "not released for production deployment".
- MADLAD: Apache-2.0. Official GGUF Q4_K is 1.65 GB, but it is too slow for the edge (per-token MACs ≈ 3.7x NLLB-600M [D]). Best use: a teacher for clean students.
- Bergamot weights: MPL-2.0.
- HPLT: CC-BY-4.0.
- TranslateGemma / Gemma 3: Gemma Terms (a distilled student counts as a derivative).
- Gemma 4: Apache-2.0.
- HY-MT1.5: licence excludes the EU, UK and KR.

**Gotchas:**
- NLLB normalizes ZWJ (U+200D) to a space and cannot output it. 67% of Sinhala FLORES devtest sentences need it (local measurement in the MT dimension [NC by checker]). Sinhala text and TTS input need a ZWJ re-insertion post-processor.
- CTranslate2 cannot run Bergamot students: their SSRU decoder is rejected by CT2's Marian converter. They need bergamot-translator/Marian on ruy, or slimt (tiny models only).

**Evaluation data** [V]:
- FLEURS en_us test has 350 unique sentences, all exact FLORES devtest lines (350/350). That gives English audio with references in all 10 targets, Dzongkha included.
- Map FLEURS to FLORES by text, not by id. Exclude FLEURS train, which overlaps devtest by 501 sentences.
- NTREX-128 covers all 10, but its Burmese references are anomalous (chrF++ ≈ 14.4 for every NLLB size).

### 2.2 TTS options and phone voices

| Target | Piper voices (piper-voices, Dec 2026) [V] | MMS-TTS (CC-BY-NC, 16 kHz, 36.3M) [V] | sherpa-onnx prebuilt [C] | eSpeak-NG [V] | iOS system voice [V] | Android Google TTS: listed / offline verified [V] | Commercially clean voice [C] | FLEURS speech duration ÷ EN [V] |
|---|---|---|---|---|---|---|---|---|
| ne | chitwan-medium, google-medium, google-x_low (16 kHz) | **none** | yes (3 Piper voices, pre-retrain) + Mimic3 low | yes | yes | yes / yes (2018 dump) | yes (chitwan CC0, google) | 1.19 |
| dz | **none** | mms-tts-dzo (Bible domain) | no (export with vits-mms.py) | **none** | **none** | **none** | **none** | not in FLEURS |
| ur | fasih-medium (v2, 3.3/5, single reviewer), aegis_female-medium | urd-script_arabic | fasih v1 only | yes | no | yes / unverified | **none** (fasih chain via IIT-Madras rohan) | 1.14 |
| af | google-medium (added 2026-11-28) | **none** | Mimic3 af_ZA-google-nwu_low | yes | no | yes / unverified | yes (current copy) | 0.98 (bimodal, unreliable) |
| sw | sw_CD-lanfrica-medium | swh | yes (lanfrica) | yes | no | yes (sw-KE) / unverified | **none** (lanfrica dataset is non-commercial) | **1.53** |
| fr | 7 voices (siwis, upmc, mls, tom = AGPLv3 at 44.1 kHz, …) | fra | yes, many, + vits-mms-fra | yes | yes | yes / yes | yes (siwis-medium, upmc, mls) | 1.15 |
| ms | **none** | zlm | no | yes | yes | yes / unverified | **none** | 1.25 |
| my | **none** | mya | no (community ONNX ports, NC) | yes | no | yes / unverified | **none** (OpenSLR-80 CC-BY-SA data could train one) | **1.47** |
| si | google-medium (added 2026-11-28) | **none** | no | yes | no | yes / yes | yes | not in FLEURS |
| vi | vais1000-medium, 25hours_single-low, vivos-x_low (NC) | vie | yes (3 voices) | yes | yes | yes / yes | yes (vais1000) | 1.12-1.13 |

**Gaps that change the design:**
1. **Dzongkha** has exactly one neural voice: MMS. It is non-commercial, Bible-domain, and its full VITS decoder costs about 5.7x a Piper-medium voice [D: Pi 4 vits-ljs 6.057 x 16000/22050 = 4.39, ÷ 0.774]. There is no phone voice and no eSpeak voice.
   - piper1-gpl v1.9.0 adds a rules phonemizer, which makes a Piper-architecture dz voice possible.
   - The only corpus found (about 10 h, DCDD/GovTech) is government-held and not openly licensed [NC].
2. **ms and my** have no Piper voice. Both have eSpeak phonemizers, so Piper voices could be trained (Burmese on OpenSLR-80).
3. **Packaging:** every prebuilt sherpa-onnx Piper package predates the late-2026 retrain. COMMERCIAL_USE.md says copies made before the retrain do not qualify.

Other engines:
- Kokoro: fr only (RTF 3.19 at 4 threads on a Pi 4).
- Moonshine TTS: fr and vi only.
- KittenTTS-2 mini: sw and fr (about 9x Piper's CPU).
- Chatterbox-ML: fr, ms and sw, but heavy.
- **Rejection rationale for Pi x10** [V]: each of these costs several times Piper.

**Key sources for §2:**
- https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_distill_600m/metrics.csv
- https://github.com/Helsinki-NLP/External-MT-leaderboard
- https://arxiv.org/abs/2309.04662
- https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/db.sqlite
- https://firefox.settings.services.mozilla.com/v1/buckets/main/collections/translations-models-v2/records
- https://arxiv.org/abs/2601.09012
- https://huggingface.co/rhasspy/piper-voices/raw/main/voices.json
- https://dl.fbaipublicfiles.com/mms/tts/all-tts-languages.html
- https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md
- https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models
- https://www.apple.com/ios/feature-availability/
- https://huggingface.co/datasets/google/fleurs
- https://raw.githubusercontent.com/AleksandarPetrov/tokenization-fairness/main/assets/tokenization_lengths.csv

## 3. ASR shortlist for Pi 5

| Model | Params, type | Latency knob | PnC | WER | Svarah | Pi-class speed | Licence | Verdict |
|---|---|---|---|---|---|---|---|---|
| **Nemotron Speech Streaming EN 0.6B** | 600M; cache-aware FastConformer-RNNT; each frame processed once | 80 / 160 / 560 / 1120 ms chunks | yes | Open ASR avg 8.43 / 7.67 / **7.07** / 6.93 [V] | 11.69 (local sample) | No EN-model Pi data. Sibling Nemotron 3.5 int8 on Pi 5: RTF 0.34-0.36 at 560 ms, ≈1.0 at 160 ms, ≈1.8 at 80 ms (cannot keep up) [C]. int8 encoder 623 MB. int4 k-quant 0.67 GB at WER 8.20 vs 8.01 for int8 [V] | NVIDIA Open Model (commercial OK) | **Primary, at 560 ms** |
| Nemotron 3.5 ASR Streaming 0.6B | 600M; multilingual | adds a 320 ms option | yes (PER 24.9%) | FLEURS-EN 8.27 at 320 ms [V] | n/a | measured above [C] | OpenMDW-1.1 | Fallback; gives 320 ms chunks |
| parakeet-unified-en-0.6b | 600M RNNT | latency 0.24-1.12 s | yes | **7.35 at 0.24 s, 6.52 at 0.56 s** [V] | n/a | Buffered streaming recomputes 5.6 s of left context every chunk, so encoder work is 12-38.5x the audio [D: (5.6+0.56+0.56)/0.56 = 12; (5.6+0.16+0.40)/0.16 = 38.5] | NVIDIA Open Model | Avoid unless the export caches |
| FastConformer hybrid large streaming | 114M; cache-aware RNNT+CTC | 0 / 80 / 480 / 1040 ms | not stated | LS-other RNNT 7.0 / 6.4 / 5.7 / 5.4 [V] | sibling 120M Conformer-CTC: 14.6 | not measured. Params 114/600 = 0.19 of Nemotron [D] | CC-BY-4.0 | Low-compute fallback; needs a punctuator |
| Moonshine v2 Small Streaming | 123M; sliding-window encoder + autoregressive decoder | 80 ms lookahead (320 ms bound) | weak (PER 45.1%) | Open ASR 7.84 [V] | n/a | **527 ms** Pi 5 end of speech to final (vendor, pre-fix, only mildly pessimistic). CPU: 2.22 core-s/audio-s on x86 with the old v0.0.49 [V, method caveats] | MIT | Alternative; re-measure ≥ v0.1.6 |
| Moonshine Tiny / Medium Streaming | 34M / 245M | same | weak | 12.00 / 6.65 [V] | n/a | 237 / 802 ms on Pi 5 [V vendor] | MIT | Tiny too inaccurate; Medium too slow |
| Parakeet TDT 0.6B v2 (offline) | 600M TDT | segment-level only | yes | 6.05 [NC] | n/a | Pi 5: 0.30 s per 2.6-3 s command [C]. Chunked mode collapses: 69.55% WER at 0.56 s latency [V] | CC-BY-4.0 | Second pass or finalizer only |
| parakeet-tdt_ctc-110m (offline) | 114M | segment | yes | 7.49 [V] | n/a | CM5 RTF 0.12 (threads unknown) [V] | CC-BY-4.0 | Light finalizer |
| parakeet_realtime_eou_120m | 120M cache-aware | ~160 ms | no | 9.30 [V] | n/a | EOU p50 / p90 / p95 = 160 / 280 / 320 ms (TTS audio) [V] | NVIDIA Open Model | End-of-utterance helper |
| Whisper small.en | 244M, 30 s window | none | yes | Open ASR 8.59 [NC] | **9.41** (local, best) | Pi 5 encode 8.1-8.3 s per window; faster-whisper Small 10.4 s per phrase [V] | MIT | Reject for real time; keep as quality reference |
| Rejected | Kyutai STT 1B/2.6B (no int4 ARM runtime; 2.6B has a 2.5 s delay) [C]; LibriSpeech Zipformer (Svarah 41.03%) [V]; Vosk [NC]; Cheetah (proprietary, needs an AccessKey) [NC] | | | | | | | |

**Measured or derived facts that drive the ASR choice:**
- **Per-call cost on Pi 5 is nearly constant.** RTF x chunk = 1.8 x 0.08 = 0.144 s; 0.95 x 0.16 = 0.152 s; 0.35 x 0.56 = 0.196 s; 0.20 x 1.12 = 0.224 s [D from C]. Use chunks of 560 ms or more on Pi 5. Reaching lower latency needs a smaller model, not smaller chunks.
- **ORT MatMulNBits accuracy_level=4** (int8 compute) made identical 8-bit weights 3.0-4.3x faster on Pi 5 (1.65 → 0.38 s for a 3 s command) with WER unchanged [V].
  - It requires ORT ≥ 1.23 or sherpa-onnx ≥ 1.13.5.
  - The int4 case was not measured.
  - Our local INT4 Nemotron ONNX must be checked for this attribute.
- **Picovoice word-emission latency is on the audio clock** and excludes compute. Nemotron 3.5 at 560 ms emits at 450 ms on the audio clock; adding Pi 5 compute gives about 0.65 s on average [C].
- **Default sherpa-onnx endpoint rules** use 2.4 s or 1.2 s of trailing silence [V]. They must be replaced by EOU-token or short-VAD finalization.
- **Accent:** weakly supervised Whisper ranks best on Svarah (base 13.6, medium 8.3) [V]. An NPTEL fine-tune halved a Zipformer's WER (41 → 21%) [V], which is a route for any cache-aware model.

**Key sources for §3:**
- https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
- https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html
- https://arxiv.org/html/2604.14493v2
- https://huggingface.co/rhasspy/fluid-speech-pro-onnx-int8
- https://huggingface.co/nvidia/parakeet-unified-en-0.6b
- https://github.com/Picovoice/speech-to-text-benchmark
- https://moonshine-voice.readthedocs.io/en/latest/moonshine-vs-whisper/
- https://arxiv.org/abs/2305.15760
- https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1

## 4. Latency theory: what "under 1 s" can honestly mean

### 4.1 Hardware-independent floors

| Quantity | Value | Status |
|---|---|---|
| English speech rate | TED 175.7 wpm = 0.341 s/word [D: 4.3e6 words / (408 h x 60)]; conversation 164-236 wpm; mean word duration 271 ms | V/D |
| AL < 1 s means a lag of… | ≤ 2.9 words at TED pace [D: 1 / 0.341] | D |
| Clause / pause group | about 10 words ≈ 3.1 s [D: 10 x 60/193] | D |
| Sentence | 6.28 s / 18.4 words [D: MuST-C 408 h x 3600 / 234k segments]. Waiting for whole sentences gives AL ≈ 5.1-5.8 s | V/D |
| Human simultaneous interpreters | Ear-voice span 2-4 s (EN→KO 3 s; EN→JA 2.95-3.57 s). Professional StreamLAAL 4.16 s (CS→EN) | V |
| Close shadowing (same language) | 250-300 ms, but only for a minority of exceptional shadowers; most people take > 500 ms | C |
| Machine, SVO pair (EN-DE, not computation-aware) | AL 0.945 s at -18.7% BLEU; AL 1.906 s at -4.6% | V |
| Best long-form EN-DE (IWSLT 2025) | StreamLAAL 1.47 s; 1.81 s computation-aware on an H200 | V |
| Computation-aware overhead | +0.34 to +1.39 s on an H200 (cascaded baseline up to +4.1 s); +0.93 s for a 70M model on an RTX 3090 | V |
| SOV reorder lag | IWSLT low-latency bands: EN-JA ≤ 2.5 s (2022) / ≤ 3.5 s (2025) vs EN-DE ≤ 1 s / ≤ 2 s. IWSLT 2025 EN-JA low regime 2.21-2.83 s. CUNI EN-JA 2.45 s is the *lowest reported* point, not a measured floor (chunk chosen to fit the band; character units) | V/C |
| Anticipation (guessing the verb) | en→zh anticipated words correct only 18.6-22.2% of the time | V |
| Targets that are verb-final | ne, ur, si, my, dz (5 of 10). af is V2 with SOV subordinate clauses | V |
| ASR algorithmic latency (cache-aware) | about half the look-ahead: 0 / 40 / 240 / 520 ms for 80 / 160 / 560 / 1120 ms chunks [D]. Transducer emission adds 0-0.2 s (FastEmit) | V/D |
| End-of-utterance detection | EOU token p50 160 ms; production endpointers 370-540 ms median; VAD defaults 100-500 ms | V |
| Target speech expansion | FLEURS median duration ratios: sw 1.53, my 1.47, ms 1.25, ne 1.19, fr 1.15, ur 1.14, vi 1.13 | V |
| TTS keep-up speed-up | s = r x S/(S+P), with S = 4.5 s and P = 0.7 s, gives 0.865 r: **sw 1.32x, my 1.27x**, ms 1.08x, ne 1.03x. Without it, sw drifts +19.4 s per minute and my +16.3 s per minute. Comfortable comprehension holds up to about 1.33-1.67x | C/V |
| Transport | Opus algorithmic delay 5-65.2 ms. HLS adds ≥ 3 target durations | V |
| Direct S2ST state of the art (GPU) | Seamless eng→X speech end offset 4.59-4.73 s; Hibiki LAAL 3.4 s short-form (v2); Hibiki-Zero 2.8-3.1 s; Seed LiveInterpret AL 4.75-5.18 s; Google about 2 s (vendor); Meta glasses 2.7 s (first-party claim) | V/C |

### 4.2 Proposed acceptance spec

1. **Commit latency ≤ 1.0 s at p50 and ≤ 1.5 s at p90** (p90 is our proposal).
   - Measured from the end of the English segment (EOU token, or ASR punctuation) to committed text on the phone, and separately to the first audio sample.
   - Segments are phrases for SVO targets and clauses for SOV targets.
2. **Computation-aware StreamLAAL plus ATD per language class**, our proposal informed by the IWSLT bands: SVO (fr, vi, ms, sw, af) about 2 s; SOV (ne, ur, si, my, dz) about 3-3.5 s.
   - Use SentencePiece or character units, because my and dz have no word spaces.
3. **Audio is commit-only.** Re-translation (normalized erasure ≤ 0.2 [V]) is allowed for on-screen text only.
4. **TTS rate control** per language, plus a maximum-lag drop or condense rule (needed for sw and my).

### 4.3 Commit-latency budget on Pi 5, CPU only [D]

| Step | Text path | Audio path |
|---|---|---|
| End of speech → final ASR text (Nemotron 3.5, 560 ms, measured) | 0.276 s p50 / 0.519 s p90 [C] | same |
| MT for a 20-token English clause; longest row is Sinhala ≈ 34 tokens [D: 20 x 1.684] | trimmed int4 or int8 batch-10: 34 x 17.8-23.2 ms = 0.61-0.79 s (compute-bound, §6). Hybrid students + NLLB-5: same tail (si stays on NLLB) | same |
| TTS first audio | — | Piper 1.9 split-decoder streaming: about 0.2 s (Apple M3, vendor [C]). Pi 4 full-sentence TTFA is 0.8-1.2 s [V] |
| Network and client buffer | about 0.05-0.15 s (design choice) | about 0.1-0.15 s |
| **Total p50** | **≈ 0.94-1.22 s** | **≈ 1.2-1.4 s** |

**Conclusions:**
- Meeting ≤ 1 s for the longest SOV rows needs at least one of:
  - streaming MT that emits per clause before the whole row is finished;
  - fewer MAC per step (a students or 12-1 shallow decoder: 4.6x fewer decoder MACs, §8E);
  - an accelerator.
- SVO rows are shorter (fr 41, vi 36, ms 29 tokens per FLORES sentence [V]) and fit sooner.

**Key sources for §4:**
- https://aclanthology.org/2025.iwslt-1.44/
- https://arxiv.org/abs/2204.06028
- https://iwslt.org/2025/simultaneous
- https://www.erudit.org/fr/revue/meta/2002/v47/n4/008039ar.pdf
- https://ar5iv.labs.arxiv.org/html/1810.08398
- https://arxiv.org/abs/2312.17279
- https://arxiv.org/abs/2004.11544
- https://arxiv.org/html/2312.05187v1
- https://arxiv.org/html/2502.03382
- https://arxiv.org/html/2602.11072

## 5. Networking and audio delivery

**Recommendation:**
- Serve a plain-HTTP page with **one WebSocket per listener**.
- Encode **Opus once per language** at 24-32 kbps and fan the same encoded messages out to every listener of that language.
- Send **≥ 100 ms of audio per message**, or whole TTS chunks. TTS produces audio faster than real time, so this adds no latency.
- Carry text as JSON on the same socket.
- On the phone, decode with a WASM Opus decoder (85.5 KiB) in a Worker and schedule AudioBufferSourceNodes with an adaptive 100-150 ms margin (a design choice, not a measurement).
- Use an AP-class radio.

| Topic | Number | Status |
|---|---|---|
| Onboard CYW43455 as AP | **8 clients** with standard firmware (measured on Pi 5). "Up to 19" with minimal firmware is RaspAP's expectation, not measured on Pi 5. hostapd max_num_sta has no effect | C |
| brcmfmac multicast-to-unicast | not implemented (no set_multicast_to_unicast op in mainline or rpi-6.12) | V |
| Pi 5 STA+AP | same channel only; firmware crashes reported on Trixie (raspberrypi/linux #7092) | V |
| AP-class radios | MT7612U USB (mt76x2u): 128 station entries, "very solid" 5 GHz AP, 400+ Mb/s. MT7915 / MT7916 / MT7981 / MT7986: about 266 / 522 stations | V/C |
| Radios to avoid | MT7921AU / MT7925U: ≤ 13 stations. Intel AX210 / BE200: client-only | C/V |
| Multicast | Phone browsers cannot receive it. Native iOS apps need Apple's entitlement. Wi-Fi multicast commonly loses ≥ 5%, goes out at the lowest basic rate, and can wait up to 204.8 ms for DTIM (2 x 100 x 1.024 ms) | V/C/D |
| Airtime, 50 listeners, Opus 24 kbps (5 GHz model, one TCP ACK per message) | 20 ms messages: 103-188% (**infeasible**). 100 ms bundles: 21-26% at MCS4-9, 52% at MCS0. 200 ms bundles: 11-14%. Within a 60% budget, 100 ms bundles serve 57 listeners at MCS0 and 117-143 at MCS4-9 | V (derived model, recomputed) |
| Raw PCM, 256 kbps, 100 ms messages | 25-59% at MCS4-9, **246% at MCS0** → always compress | V |
| Secure context | http://10.42.0.1 is not secure. Unavailable: AudioWorklet, WebCodecs (Chromium/Gecko), Screen Wake Lock, Service Worker, WebTransport. Available: WebSocket, AudioContext, AudioBufferSourceNode, WASM, RTCPeerConnection | V |
| iOS silent switch | `navigator.audioSession.type='playback'` is required on iOS 17+. WebKit's IDL has no SecureContext on it, so it works over http | V |
| iOS lock and background audio | Regressed across 16.x, 17.x and the 26 betas. Design for screen-on listening plus an auto-resume UI | C |
| TCP stalls | Minimum RTO is 200 ms; the tail-loss probe fires at 2·SRTT + rto_min. Set `ip route … rto_min 20ms` on the AP subnet (the Pi's 6.12 kernel lacks the TCP_RTO_MIN_US socket option) | V |
| Android + offline Wi-Fi | An unvalidated Wi-Fi stays non-default while mobile data is on. Browser traffic to 10.42.0.1 likely fails until the user taps "stay connected" or turns mobile data off. Android 17 adds a local-network permission. Test on real devices | V (code inference, medium confidence) |
| Phone power save | Up to about 102 ms of extra per-burst jitter (beacon interval) | V (literature; phone timeouts unknown) |
| Rejected transports | LL-HLS (PART-HOLD-BACK ≥ 2-3 parts, plain HLS ≥ 3 s); MSE (not on iPhone); aiortc (one Opus encode per peer) | V |
| Plan B | Janus or MediaMTX WebRTC forwarding pre-encoded Opus at ptime 60-120 ms. Pi 5 per-peer DTLS/SRTP cost is unmeasured | V/NC |
| HTTPS upgrade | A real domain plus a public certificate unlocks AudioWorklet, WebCodecs and Wake Lock. Certificate lifetime limits fall to 200 days in 2026, 100 in 2027 and 47 in 2029, so the device needs periodic internet | V |
| Phone-side TTS | Web Speech API is Baseline (since 2018). iOS has voices for fr, ms, ne, vi. Android lists 9 of 10 (no dz) with offline status verified only for fr, ne, si, vi. In-browser WASM Piper runs at RTF about 1.1 on an Android phone; native sherpa-onnx Piper-low runs at RTF 0.077 on a Galaxy S10 | V/C |

**Key sources for §5:**
- https://qiita.com/tsuzuki_takaaki/items/dd91d9cd7606e1c9181e
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/broadcom/brcm80211/brcmfmac/cfg80211.c
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt76x02.h
- https://github.com/morrownr/USB-WiFi
- https://www.rfc-editor.org/rfc/rfc9119.html
- https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts
- https://bugs.webkit.org/show_bug.cgi?id=237322
- https://github.com/eshaz/wasm-audio-decoders
- https://raw.githubusercontent.com/torvalds/linux/master/include/net/tcp.h
- https://android.googlesource.com/platform/packages/modules/Connectivity/+/refs/heads/main/service/src/com/android/server/connectivity/NetworkRanker.java
- https://datatracker.ietf.org/doc/html/draft-pantos-hls-rfc8216bis

## 6. Optimization tricks ranked by expected gain on Cortex-A76

Basis for the NLLB-600M numbers [V]: config 12+12 layers, d = 1024, FFN 4096, vocabulary 256,206 (tied).
- One decoder step reads **438.5M params**, 60% of them in the output projection [D: 12 x 14 x 1024² = 176.2M; 256,206 x 1024 = 262.4M].
- The encoder costs 151.0M MACs per source token.

| # | Trick | Stage | Expected gain on Pi 5 | Evidence | Status |
|---|---|---|---|---|---|
| 1 | **Encode once, then a 10-row greedy lockstep batch** sharing weight reads and cross-attention K/V; custom ORT/ggml loop, since stock CT2 cannot reuse encoder output | MT | 10 languages for about 1.0-1.3x the cost of one. Full vocab int8: bandwidth floor 37.1 ms/step vs batch-10 compute 8.77 GOP = 14.3 ms at peak, but **48.7 ms at the 180 GOPS effective rate**. Avoids 48 GMAC of replicated encoder work per sentence | Config arithmetic; Arm LP rates | D |
| 2 | **Vocabulary trim** to the union of the 10 targets + EN (≥ 39,253 ids on FLORES; plan 32-64k) or per-row shortlists | MT | Per-step params 438.5M → 208.9M at 32k (2.1x fewer bytes and MACs). Marian shortlist: 1.34x at ±0 BLEU even on a 36k vocabulary [C]. CT2 vmap: +31% on a small vocabulary [V]. Needs fine-tuning to stay quality-safe (M2M100 at 10k vocab: no loss after fine-tuning [V]) | | D/C/V |
| 3 | **Distilled students** (Bergamot): af, fr, ms, ur, vi exist today | MT | 15.7-31.2M params. With a shortlist the decoder needs about 56-61x fewer MACs per token than NLLB-600M; about 23x without [C]. They are also **better**: +3.6 to +6.0 chrF++ over NLLB-600M | Mozilla registry | V/C |
| 4 | **ORT MatMulNBits accuracy_level=4**, symmetric int4/int8 blocks | ASR, MT | 3.0-4.3x on Pi 5 for 8-bit weights [V]. On A76 (ORT 1.30-1.32) int4 MatMulNBits uses KleidiAI neon_dotprod kernels [C]. Current ORT is v1.32.0 with KleidiAI 1.30.0 | | V/C |
| 5 | **Core partitioning + thread knee**: MT decode on 2 cores, ASR and TTS on the rest; turn spinning off (ORT allow_spinning=0, OMP_WAIT_POLICY=PASSIVE for CT2/libgomp) | System | Decode at 2 threads is 24% faster than at 4 (33.84 vs 27.28 t/s); 4 threads cost +61% J/token. Avoids spin-steal; libgomp spins 300k iterations by default | Arm LP; ORT docs; GCC docs | V |
| 6 | **Drop finished rows** | MT | Lockstep needs 55.74 steps x 10 = 557 row-steps against 413.6 actual: 1.35x fewer MACs [D, FLORES means] | Official tokenizer counts | D/C |
| 7 | **12-1 deep-encoder, shallow-decoder student** | MT | Kasai: 2.5-2.8x at batch 1 with equal BLEU (GPU, distilled data) [V]. At NLLB width: 14.68M + 32.8M = 47.5M MACs per token vs 216.4M trimmed 12-layer = **4.6x** [D] | | V/D |
| 8 | **int8 rather than fp32/fp16** | all | ResNet-50 ORT on A76: 1.83x [V]. CT2 on ARM has no FP16 compute (falls back to fp32) [V] | | V |
| 9 | **int4 rather than int8** after trimming | MT | Small for batch-10, which becomes compute-bound: max(17.7, 23.2) = 23.2 ms vs max(8.8, 17.8-20.0) = 17.8-20.0 ms → 1.16-1.30x [D]. A larger gain for single-row tails and ASR bandwidth. Asymmetric int4 is reportedly 23-72% slower on ARM64 ORT [NC] | | D |
| 10 | **Active cooler + current EEPROM** (banklow/NUMA default) | Platform | Prevents up to -37.5% clock (2.4 → 1.5 GHz at 85 °C). The memory tuning is already in current firmware [C] | | V/C |
| 11 | **Overclock to 2.6-3.0 GHz** | ASR encoder, TTS | +7.7% (AI Benchmark at 2.9 GHz) to +17% (GB6 single at 3.0 GHz); about 0% for decode; core power 5.44 → 7.58-11.03 W | | V |
| 12 | **TTS: fp32 first; 16 kHz / x_low voices; one single-thread session per voice; Piper 1.9 split-decoder streaming** | TTS | x_low/low cost 0.62-0.77x of medium [V]. int8 VITS was 1.9-3x *slower* on x86, and A76 is unmeasured [V]. Streaming first audio about 0.2 s (M3, vendor) [C] | | V/C |
| 13 | **Repetition and length guards** | ASR, MT | Prevents 8.85 s stalls from hallucination loops seen on a Pi 5 [V] | | V |
| 14 | ASR chunk ≥ 560 ms on Pi 5 | ASR | Per-call cost is nearly constant at 0.14-0.22 s, so 80/160 ms chunks cannot keep up [D from C] | | D |
| — | **No gain on A76:** i8mm/SME2 kernels (llama.cpp 4x8/8x8, ORT SMMLA/SVE, KleidiAI SME2 paths), VideoCore GPU (2.75-3.71x slower), speculative decoding (batch-10 verification is compute-bound: (7+1) x 10 x 2 x 438.5M = 70 GOP), fixed-delay direct S2ST | | | | V/D |

**Key sources for §6:**
- https://huggingface.co/facebook/nllb-200-distilled-600M/raw/main/config.json
- https://aclanthology.org/W18-2716.pdf
- https://www.kheafield.com/papers/edinburgh/wngt20.pdf
- https://arxiv.org/abs/2006.10369
- https://raw.githubusercontent.com/microsoft/onnxruntime/v1.32.0/onnxruntime/core/mlas/lib/kleidiai/qnbitgemm_kleidiai.cpp
- https://opennmt.net/CTranslate2/quantization.html
- https://onnxruntime.ai/docs/performance/tune-performance/threading.html
- https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/rtf.html
- https://arxiv.org/abs/2609.16085

## 7. Prior art anchors

| System | Hardware | Pipeline | Languages | Measured result | Status |
|---|---|---|---|---|---|
| StreamST course report (Tiny ML, autumn 2026) | Pi 5 8 GB, 4 threads, active cooling | faster-whisper tiny.en/base.en + CT2 opus-mt-en-de, fixed 4/8 s chunks | EN→DE text only | Computation-aware LongYAAL **3.53-7.12 s**; RTF 0.23-0.52; 8.85 s stall from a hallucination loop; Pi **2.99-3.88x** slower than i7-8650U | V |
| arm_ps2 | Pi 5 8 GB | Moonshine STT + NLLB-600M int8 (CT2) | hi/ta ↔ en | NLLB 9.2 → **1.1 s** per translation (2 threads, script-restricted vocab); STT 0.48 s | V |
| Google Gemma Translator | Pi 5 8 GB | Moonshine + Gemma 4 E2B (LiteRT-LM) + moonshine-voice TTS | one lane at a time; covers fr (output only) and vi | "a few seconds" per utterance (hands-on report) | V |
| LUMO assistant | Pi 5 8 GB | Vosk + TinyLlama + Piper | EN | 0.7 + 1.8 + 0.7 = 3.2 s end to end; 4.2-9.0 W | V |
| LLM MT on Pi 5 | Pi 5 16 GB | Gemma-4-E2B Q4_K_M | — | 7.5 tok/s, 2.0 s first response, which is 0.75 tokens per language per second for 10 targets [D] | V |
| RTranslator v2 | flagship Android | Whisper-small + NLLB-600M (ORT, KV cache, split weights) | 3 of our 10 in its main list | Whisper 1.6 s per 11 s of audio; NLLB 2 s per 75 tokens (4x faster than naive). v3 switched to Bergamot / MADLAD-3B / HY-MT | V |
| SimulTron | Pixel 7 Pro, TFLite int8 | Direct streaming S2ST | es↔en only | 8-18 ms per frame; a fixed ~1 s delay costs 9.6 BLEU (47.8 vs 57.4) | V |
| Hibiki-M / Hibiki-Zero | iPhone 16 Pro / M2 Max INT4 | Decoder-only codec-LM S2ST | X→EN only | LAAL 3.5 s / 2.8-3.1 s; M2 Max takes about 75 ms per 80 ms step. On Pi 5 it would need about 33.75 GB/s of weight reads [D: 2.7 GB x 12.5 Hz] against 17.07 GB/s theoretical | V/D |
| SeamlessStreaming | GPU (2.5B params) | Direct multilingual | speech output fr/sw/ur/vi; no si/dz | eng→X speech end offset about 4.6 s | V |
| Commercial: Pixel, Apple, Samsung, Meta, Timekettle | Phone NPUs / undisclosed SoCs | on-device | at most **2 of 10** targets (fr; Samsung adds vi) | Meta 2.7 s (first-party claim); Timekettle 0.2 s (vendor, unverifiable); no others published | C/V |
| Jetson Orin NX vs Pi 5 (same paper) | — | ASR 94M; Gemma-4-E2B | — | 65x (ASR; partly fp16 vs fp32) and 3.8x (LLM) at 21-37 W vs about 10 W | V |
| Thibaut-Fontaine/translater | Pi 5 design | whisper.cpp + NLLB + Piper | fr/en | Never booted on a Pi; a 1.6 s target "unproven" | V |

**Conclusion:** no published system reaches under-1 s speech-to-speech on Pi-class hardware even for one pair, and none translates into 10 low-resource targets at once.

**Key sources for §7:**
- https://github.com/fboglind/compute-aware-edge-StreamST
- https://github.com/dharshan188/arm_ps2
- https://github.com/google-gemma/gemma-translator
- https://arxiv.org/html/2609.30692
- https://github.com/niedev/RTranslator
- https://arxiv.org/html/2406.02133v1
- https://soniqo.audio/guides/audio-translate
- https://github.com/facebookresearch/seamless_communication/blob/main/docs/m4t/README.md

## 8. Candidate architectures and first-cut compute budgets

**Units:** core-seconds per second of English speech (cs/s). Pi 5 has 4.0 cs/s.

**Reference workload:** one FLORES sentence = 30.28 NLLB source tokens = 21.64 words ≈ 7.39 s at 175.7 wpm [D: 21.64/175.7 x 60]. Total target tokens across all 10 languages, including tags and EOS: 413.6 decoder token-steps. Lockstep needs 55.74 steps [C].

**Effective Pi 5 rate:** 180-235 GOPS on 4 cores [C]. M ≤ 10 decode GEMMs are likely less efficient than prefill, so treat MT figures as lower bounds.

### 8.1 Per-stage costs on Pi 5 [D unless noted]

| Stage | Option | Arithmetic | cs/s |
|---|---|---|---|
| ASR | Nemotron int8, 560 ms | Proxy 0.375 x 2.99-3.88 = 1.12-1.46. Measured RTF 0.34-0.36 at 4 threads bounds it to ≤ 1.4 | **1.1-1.5** |
| ASR | FastConformer 114M | 0.19 x Nemotron, assuming cost scales with parameters (unmeasured) | ~0.2-0.3 |
| MT | NLLB-600M, all 10, vocab trimmed to 39k, encode once, finished rows dropped | Decoder 413.6 x 216.36M x 2 = 179.0 GOP + encoder 30.28 x 151.0M x 2 = 9.1 GOP = 188.1 GOP ÷ 7.39 s = 25.5 GOP/s; ÷ 180-235 GOPS x 4 cores | **0.43-0.57** |
| MT | Same, full vocabulary | 413.6 x 438.5M x 2 + 9.1 = 371.9 GOP → 50.3 GOP/s | 0.86-1.12 |
| MT | Hybrid: NLLB (trimmed) for ne, dz, sw, my, si + Bergamot students for af, fr, ms, ur, vi | NLLB: (212.1 + 10) x 216.36M x 2 + 9.1 = 105.2 GOP → 0.24-0.32. Students: about 6 GOP per sentence → ≤ 0.18 even at 10% efficiency | **0.24-0.50** |
| MT | One English→10 student, 12-1 layers, d = 1024, 32k vocab (to be trained) | 413.6 x 47.5M x 2 + 9.1 = 48.4 GOP → 6.6 GOP/s | ~0.11-0.15 |
| TTS | Piper medium, per voice | Pi 4 1-thread RTF 0.774 ÷ (2-3), assuming a Pi 5 core is 2-3x a Pi 4 core (vendor "2-3x"; one Pi 5 data point ≈ 2.2x) | 0.26-0.39 per voice |
| TTS | MMS (full VITS), per voice | 0.774 x 5.7 ÷ (2-3) | 1.47-2.20 per voice |
| TTS | 10 Piper-class voices / current mix (7 Piper + 3 MMS: dz, my, ms) | 10 x 0.26-0.39 / 7 x 0.26-0.39 + 3 x 1.47-2.20 | **2.6-3.9 / 6.2-9.3** |
| DRAM | ASR + MT bandwidth | 623 MB / 0.56 s = 1.11 GB/s; trimmed int8 MT 216 MB x 55.74 / 7.39 s = 1.63 GB/s; total 2.74 GB/s ≈ 23% of 11.82 | n/a |
| Reserve | OS, audio, Opus x10, WebSocket fan-out | unmeasured; assumed 0.3 | 0.3 (assumption) |

### 8.2 Architectures

**A. Pi 5, CPU only, everything on the device**
- Stages: Nemotron 560 ms + NLLB batch-10 (trimmed) + 10 Pi-side voices.
- Budget: 1.1-1.5 + 0.43-0.57 + 2.6-3.9 + 0.3 = **4.4-6.3 cs/s**, which exceeds 4.0. With today's voices it is 8.0-11.7 cs/s.
- Verdict: **infeasible** with audio for all 10 languages. **Text for all 10** costs 1.8-2.4 cs/s (45-60% of the CPU) and is feasible.

**B. Pi 5, CPU only, text-first with selective audio** (recommended Pi-only build)
- Stages: ASR 1.1-1.5 + hybrid MT 0.24-0.50 + reserve 0.3, leaving **1.7-2.4 cs/s for TTS**.
- That supports about **4-9 concurrent Piper-medium voices** [D: 1.7/0.39 to 2.36/0.26]. Synthesize on the Pi only for languages that have listeners and whose phones lack a voice; phones speak the rest.
- Dzongkha audio would need either MMS (1.47-2.20 cs/s alone) or a newly trained Piper-architecture voice.
- Risks:
  - TTS contention and its first-audio latency.
  - Commit latency for SOV rows is about 0.94-1.22 s (§4.3).
  - The hybrid needs two MT runtimes (Marian/ruy and a custom ORT loop).
  - NLLB is non-commercial.

**C. Pi 5 + accelerator**
- **C1: DX-M1 for ASR.**
  - Gain: frees 1.1-1.5 cs/s, so TTS gets 3.2-3.5 cs/s, about **8-13 voices** [D].
  - Evidence: whisper-small.en RTF 0.106 and SenseVoice 0.019 with a Pi 5 host (vendor).
  - Risks: no streaming ASR has been demonstrated; price unknown; uses the single PCIe lane; no MT or TTS support.
- **C2: AI HAT+ 2 (Hailo-10H).**
  - Can run Whisper-Base only. A 15-token segment takes 0.60 s to decode [D: 15/25.2], and base WER on Svarah is 13.6 [V].
  - MT cannot be compiled for it, and its LLM decode is slower than the Pi CPU. $200.
  - Verdict: **weak**.

**D. Alternative SBC**
- **D1: Jetson Orin Nano Super 8 GB** ($399, 7-25 W).
  - Batch-10 NLLB-600M int8 bandwidth floor: 438.5 MB ÷ 72-78 GB/s = 5.6-6.1 ms/step, or 0.31-0.34 s per sentence. With a trimmed vocabulary: 2.7-2.9 ms/step, or 0.15-0.16 s. Compute: 188 GOP ÷ 17 TFLOPS ≈ 11 ms, so the step is bandwidth-bound [D].
  - The longest clause row (34 steps) takes 0.09-0.21 s [D].
  - ASR (NeMo-Speech.cpp) and 10 VITS voices on the GPU plus 6 CPU cores are unmeasured.
  - Risks: 8 GB of unified memory; CT2 CUDA arm64 needs a source build; Riva no longer supports Orin; no NLLB benchmark on Jetson; stock and price uncertain.
  - Verdict: **best all-in-one candidate for commit latency well under 1 s across 10 languages**, pending benchmarks.
- **D2: Orin NX 16 GB.** Same floors, double the RAM; $999 plus a carrier board.
- **D3: RK3588 16 GB.**
  - ASR on the A76 cores: about 0.7-1.2 cs/s [D: (1.1-1.5) ÷ (1.23-1.63)].
  - TTS on the NPU: VITS/MMS for 10 voices ≈ 10 x 0.108 = 1.08 of 3 NPU cores [D]. This needs fixed shapes and an explicit noise input, and MMS is non-commercial; Piper on the NPU has not been shown.
  - MT runs on the CPU at about 2x the Pi's bandwidth, but co-running load cut decode by 46%.
  - Verdict: **middle option**; its NPU TTS is the unique advantage.
- **D4: Orion O6** (88 GB/s, but needs a PSU of 65 W or more). Not portable.

**E. Radical or collapsed designs**
- **E1: Direct multilingual S2ST. Reject.** Hibiki-class models exceed Pi 5 bandwidth (33.75 vs 17.07 GB/s [D]). No model or data exists for en→these 10 targets. SimulTron loses 9.6 BLEU at 1 s, for one pair only.
- **E2: One English→10 deep-encoder, shallow-decoder student** (12-1 layers, 32k joint vocabulary). Teacher: MADLAD-3B (Apache, clean) or NLLB-3.3B (non-commercial grey zone).
  - MT cost 0.11-0.15 cs/s.
  - Per-step cost for the 10-row batch: 0.95 GOP ≈ 4.0-5.3 ms (compute) vs 47.5 MB ÷ 11.82 GB/s = 4.0 ms (bandwidth). A 34-step clause takes about 0.14-0.18 s [D].
  - Text commit then comes to about 0.276 + 0.18 + 0.1 ≈ 0.55 s, which makes the 1 s audio commit reachable on a CPU-only Pi 5.
  - Risks: GPU training cost; little dz/my data; quality must be proven on FLORES/FLEURS.
- **E3: Move TTS to phones.** Phone voices exist for fr, ms, ne, vi (iOS) and fr, ne, si, vi (Android, verified offline). The Pi synthesizes only the gaps. In-browser WASM synthesis is not safe for real time (RTF ≈ 1.1).
- **E4: Early-emission ASR** (Earlybird-29M; median word latency -46 to -90 ms) [NC]. Research watch only; Tiny-class accuracy.

**Recommended path:** prototype B now, combined with E2 and E3. Benchmark D1 in parallel as the fallback that removes the CPU wall.

**Key sources for §8:**
- https://huggingface.co/facebook/nllb-200-distilled-600M/resolve/main/tokenizer.json
- https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
- https://arxiv.org/abs/2006.10369
- https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo-speech.cpp
- https://raw.githubusercontent.com/airockchip/rknn_model_zoo/main/examples/mms_tts/README.md

## 9. Contradictions, corrections, unknowns and benchmark plan

### 9.1 Corrected or overturned claims (do not reuse the original values)

1. **Prefill anchors were pp128, not pp512.** "pp512 326.5 t/s" was actually pp128; the real pp512 at 4 threads is 289.92 t/s. Effective INT8 is therefore **209-235 GOPS (Q4_0) and 180 GOPS (Q8_0)**.
2. **Effective ridge** is about 15 ops/B for INT8 and 18-20 for Q4_0, not 20. INT8 batches become compute-bound at about 8 rows.
3. **RPi/Google "~2.0 TOPS INT8"** is arithmetically impossible. The peak is 614.4 GOPS. The A76 SDOT rate is taken from the N1 SWOG, because the A76 SWOG returns 404. One checker therefore marked the batch-10 compute claim [U]; another resolved it via N1.
4. **Overclocking:** "Stable on 1 of 10 boards at 3.14 GHz" is unsupported. The source says most boards will not reach 3.0 GHz.
5. **SDRAM_BANKLOW "+51% bandwidth"** (vendor) is already the default since rpi-eeprom 2024-12-07. There is no extra gain on current firmware.
6. **Nemotron on Pi 5:**
   - The estimate (13-23% CPU, 0.38-0.47 s emission) is superseded by the measured RTF of 0.34-0.36 at 560 ms and finalization at median 276 ms / p90 519 ms.
   - Picovoice's 450 ms emission figure uses the audio clock and excludes compute.
7. **DRAM floor:** the earlier analysis divided by memcpy (4.8-6.1 GB/s). The correct divisor is read bandwidth (10.5-13.8 GB/s). Consequently Kyutai 1B int4 is not ruled out by bandwidth alone, though it is still impractical.
8. **parakeet-unified** recomputes 5.6 s of left context per chunk: 12-38.5x the encoder work, not "≤ 3.5x".
9. **Parakeet on Pi 5:**
   - RTF 0.21 (Pamir CM5, threads not stated) conflicts with OHF's 0.30 s per 2.6-3 s at 4 threads (RTF 0.10-0.115).
   - The hashnode-hub copy returns 404 [U].
   - OHF's v3 figure is 0.34 s, not 0.30 s.
10. **Orin Nano Super:**
    - The cited sbc-bench CPU numbers are from the pre-Super Orin Nano.
    - The independent Llama-3.2-3B reproduction gave 39.94 t/s (not 43.07), about 72 GB/s.
    - Qwen2.5-7B "19.23 t/s" does not appear in the thread; the measured values are 15.42-16.26.
11. **Hailo:** "No custom compile" was overstated. Whisper tiny/base compile with a 5 s input and seq-32. A Marian-size MT is unproven rather than impossible. NLLB has no path.
12. **ORT KleidiAI is not SME2-only.** int4 MatMulNBits uses neon_dotprod kernels on A76 (ORT 1.30-1.32). The latest ORT is 1.32.0 with KleidiAI 1.30.0.
13. **NLLB decode steps** with the official tokenizer:
    - Lockstep needs 55.74 steps (not 56.7); total 413.6 decoder steps.
    - Sinhala averages 50.40 tokens per sentence (not 52.1); the gap was a ZWJ normalization bug.
    - 39,253 distinct ids are used.
14. **Bergamot bytes per step** assume a lexical shortlist; without one, the tied output layer adds 12.3 MB per step. The "400x" figure against NLLB becomes about 39x for the 10-target batch.
15. **sherpa-onnx prebuilt Piper:** covers 6 of 10 languages (Afrikaans via Mimic3). All packages pre-date the retrain, so none qualifies commercially.
16. **Commercial Piper licences:** sw_CD-lanfrica is non-commercial, and **Urdu has no clean voice**.
17. **In-browser Piper RTF 1.1** was a Piper medium voice, not full VITS. MMS in the browser works out to about 6.3 RTF [D].
18. **Chatterbox's 0.37x real-time figure** was measured on the original Chatterbox, not the Multilingual model.
19. **Hibiki v2:** LAAL 3.4 s short-form and 5.0 s long-form. The v1 figures were 3.8 and 5.6 s.
20. **CUNI EN-JA 2.45 s** is the lowest reported point, not a floor, and the units differ (characters vs words).
21. **TTS keep-up factor** is 0.865 (S = 4.5 s): sw 1.32x, my 1.27x.
22. **Interpreter syllable ratio** of 1.18-1.35x is a cross-language ratio, not an 18-35% speed-up by the interpreter.
23. **Shadowing in 250-300 ms** applies only to a minority of people.
24. **AlignAtt's LAAL** is computation-aware (measured on a K80).
25. **Pi 5 onboard AP:**
    - "19 clients" was never measured on a Pi 5.
    - MT792x supports ≤ 13 stations (not 14); MT7915 about 266 (not 268).
26. **Multicast loss:** RFC 9119's wording is "more than 3 orders of magnitude".
27. **iOS 26 PWA audio** report: the source was corrected to WebKit bug 291892.
28. **Meta's 2.7 s** is a first-party figure, not merely relayed.
29. **Moonshine's "pessimistic" Pi 5 numbers** are only mildly so; the build fix did not touch the ORT path.
30. **The 16 KB-page kernel** is already the default.
31. **Pi 5 GPU clock:** the RPi docs say 960 MHz while the product brief says 800 MHz. This is unresolved and irrelevant, since the GPU is excluded.
32. **Opus-MT mul model** nominally covers all 10 targets but is unusable for dz, ne, si and my.

**Unverifiable [U]:**
- The Pamir hashnode-hub Pi 5 Parakeet page (404).
- The A76 SWOG itself (404). The Neoverse N1 SWOG is used as a proxy.

**Not checked [NC] but used only as context:** Opus-MT chrF values, Vosk, Cheetah, Earlybird, RK3588 prices, Pi 5 audio-input spec, and the asymmetric-int4 slowdown.

### 9.2 Most important unknowns

Ranked by how much each could change the design:

1. **Batched NLLB decode on A76:** step time at M = 1/5/10, full vs trimmed vocabulary, int8 vs int4 with accuracy_level=4. Is GEMM efficiency at M = 10 close to the 180-235 GOPS prefill rate?
2. **Real CPU-seconds for Nemotron EN on Pi 5**, not only RTF. Compare the int8 sherpa export with our INT4 ONNX at accuracy_level 0 vs 4.
3. **Pi 5 TTS:** per-voice RTF and time to first audio for Piper medium, x_low and MMS (fp32/fp16/int8). How many concurrent single-thread voices fit before DRAM or L3 contention?
4. **Interference:** MT step time while ASR and TTS run concurrently. RK3588 shows a -46% analogue.
5. **Quality:**
   - chrF++/COMET on FLORES devtest for trimmed and int4 NLLB, the hybrid, and a 12-1 student.
   - Sinhala ZWJ repair.
   - Svarah WER for Nemotron EN vs 3.5 vs Moonshine vs FastConformer.
6. **Phones:** client count on an MT7612U, Android routing with mobile data on, iOS lock-screen audio, real p95 delivery latency.
7. **Thermal:** sustained mixed load inside the enclosure.
8. **Licensing:** NLLB is non-commercial, there are no clean commercial voices for dz/my/ms/sw/ur, and MMS is non-commercial.

### 9.3 Benchmark plan for the x86 proxy

**Setup:**
- Docker on WSL2, `--cpuset-cpus` set to 4 physical cores (one hyperthread each).
- Record runs with boost on and with boost off where possible.
- Log CPU-seconds (getrusage), wall time, and peak RSS.
- Convert to Pi 5 with x 2.99-3.88 and treat the result as a lower bound.
- Validate the conversion with anchors: Parakeet v2 int8 RTF ≈ 0.10-0.115 at 4 threads on Pi 5; RK3588 A76 0.088 (4 threads) / 0.220 (1 thread).

| ID | Benchmark | Measure | Pass criterion (projected to Pi 5) |
|---|---|---|---|
| B0 | Memory bandwidth (llama-roofline membw or STREAM) at 1/2/4 threads | GB/s | Gives the proxy ÷ Pi ratio (Pi: 13.78/12.7/10.5) |
| B1 | ASR: sherpa-onnx Nemotron EN int8 at 160/560/1120 ms; our INT4 ONNX at accuracy_level 0 and 4; 1/2/4 threads; plus EOU-120m | CPU-s per audio-s, chunk p50/p95, finalization latency, WER on the 1000-clip Svarah sample | ≤ 1.5 cs/s projected; WER ≤ 12% |
| B2 | MT: custom ORT loop (encoder.onnx + decoder_with_past.onnx), encode once, M = 1/5/10, drop finished rows, vocab 256k vs ~39-64k, MatMulNBits int8/int4 with accuracy_level=4. Baselines: CT2 int8 with the source replicated 10x, and bergamot-translator for af/fr/ms/ur/vi | ms per step, achieved GOPS, total GOP per FLORES sentence; chrF++ (sacrebleu) and COMET on FLORES devtest for all 10 | ≤ 0.6 cs/s projected; chrF++ loss ≤ 1 vs NLLB-600M |
| B3 | TTS: Piper ne/ur/af/sw/fr/si/vi plus MMS dzo/mya/zlm ONNX; 1 thread; fp32/fp16/int8; 10 concurrent sessions | RTF, time to first audio, scaling efficiency | Per-voice cost ≤ 0.39 cs/s projected |
| B4 | End to end: FLEURS en_us test (350 sentences / 647 utterances) as input, FLORES devtest references; all stages running concurrently on 4 pinned cores | Commit latency (text and first audio) per language; computation-aware StreamLAAL/ATD (SentencePiece or character units for my/dz); cs/s per stage | Text commit p50 ≤ 1 s for SVO targets; report SOV targets |
| B5 | Delivery: WebSocket fan-out of 10 Opus streams to synthetic clients over loopback (CPU only); real phones later on an MT7612U AP | Server CPU per listener; with phones: p95 latency, drops | — |

### 9.4 ARM functional check (QEMU `QEMU_CPU=cortex-a76`; correctness only, timings meaningless)

1. `/proc/cpuinfo` in the container shows asimddp and asimdhp and does **not** show i8mm. Confirms that the kernel path matches the Pi.
2. **ORT aarch64 ≥ 1.23:** MatMulNBits accuracy_level=4 models load and run. Outputs match x86 within tolerance on 20 Svarah clips (ASR) and 50 FLORES sentences (MT). Verbose logs show the KleidiAI neon_dotprod (not i8mm) kernel being selected.
3. **sherpa-onnx aarch64:** Nemotron int8 transcripts equal the x86 transcripts. The EOU model works.
4. **MT runtimes:** bergamot-translator or slimt builds on aarch64 with ruy, since intgemm is x86-only. The custom NLLB ORT loop gives the same tokens as on x86.
5. **piper-tts ≥ 1.9.1 aarch64 wheel** (includes the leak fix) and the MMS ONNX exports synthesize audio comparable to x86.
6. **16 KB pages:** QEMU user mode uses the host page size, so this needs either a QEMU system-mode boot with a 16 KB-page arm64 kernel or the real Pi. Mark it **Pi-only** if not done.
7. **Packaging:** check every wheel and binary for glibc and aarch64 compatibility with Raspberry Pi OS (Debian 12/13).

### 9.5 Where physics sets the floor (summary) [D from V/C inputs]

- **DRAM:**
  - One full-vocab int8 NLLB-600M step is ≥ 438.5 MB ÷ 17.07 GB/s = 25.7 ms (physical), 31.8 ms at the measured 13.78 GB/s, and 37.1 ms typical.
  - A 34-token Sinhala row therefore takes ≥ 0.87 s even at the physical limit. Only reading fewer bytes helps: trimming, students, a shallow decoder.
- **Compute:**
  - A trimmed batch-10 step is ≥ 4.18 GOP ÷ 614.4 GOPS = 6.8 ms at peak, and 17.8-23.2 ms at measured effective rates.
  - Going below that needs fewer MACs (12-1 student: 0.95 GOP/step) or a faster chip.
- **Language:** SOV targets need the English verb.
  - Interpreters run at 2-4 s.
  - Machine EN-JA reaches 2.2-2.8 s StreamLAAL even on an H200.
  - Guessing the verb is wrong about 80% of the time.
- **Acoustics:**
  - A word cannot be finalized before it ends.
  - Cache-aware ASR adds about half its look-ahead.
  - EOU detection takes ≥ 160 ms at p50.
- **TTS:**
  - Target audio is 1.12-1.53x the length of the English. Unless sw and my are sped up by about 1.3x or condensed, lag grows without bound.
  - 10 voices cost 2.6-3.9 Pi 5 cores even with the cheapest neural architecture that covers 7 of the languages.
- **Radio:** fixed per-frame overhead (preamble, contention, ACK) makes 20 ms packets to 50 listeners exceed 100% airtime. Bundling to ≥ 100 ms is mandatory.
