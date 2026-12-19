# Adversarial fact-check: `pi5_hw` (Raspberry Pi 5 hardware findings)

Checked 2026-12-16 against primary sources, independently re-fetched. The researcher's notes (`pi5_hw.md`) were read only for context and were not modified.

Method and limits:
- Every critical finding (21) and 15 non-critical findings were re-checked. Pages were fetched directly (WebFetch, or curl for raw GitHub/Arm/RPi files, which were then grepped).
- The shared WebSearch budget ran out part-way through the session. After that, only known primary URLs were fetched; no further searching was possible.
- The unauthenticated GitHub REST API was rate-limited for most of the session. The whisper.cpp issue #89 comments were fetched after the limit reset (see the final section).
- Arithmetic marked [derived] is mine. Every derived figure in the findings was recomputed; all match unless a correction is noted.

## Verdict summary

| id | status | one-line reason |
|---|---|---|
| pi5-cpu-spec | verified | RPi processors doc + Nov 2026 product brief + cpuinfo MIDR (0x41/0x4/0xd0b/1 → r4p1) |
| pi5-isa-features | verified | cpuinfo Features (t2linux, CNX) + GCC `aarch64-cores.def` + LLVM `AArch64Processors.td` all match |
| pi5-simd-pipes | verified | jia.je SVG ("Based on data from ARM") + LLVM N1 model + **Arm Neoverse N1 SWOG Issue 4.0** + Uni-Jena 36.2 GFLOPS |
| pi5-peak-float | verified | Arithmetic correct; RPi/Google article quotes "~153.6 GFLOPS (FP32)"; N1 SWOG FMLA throughput 2/cycle |
| pi5-peak-int8-sdot | verified (ambiguity resolved) | **Neoverse N1 SWOG (A76-derived core): SDOT/UDOT latency 2, throughput 2, pipes V** → 614.4 GOPS is the documented peak |
| pi5-effective-int8-prefill | **corrected** | The 326.5/250/82.6 t/s figures are from a **128-token prompt (pp128), not pp512**. The real pp512 at 4 threads is 289.92 t/s → ~209 GOPS |
| pi5-mem-spec | verified | Processors doc "32-bit LPDDR4X … up to 17 GB/s"; launch post "running at 4267MT/s"; SkatterBencher "no way to set the memory frequency" |
| pi5-mem-measured | verified | Arm LP measure-bandwidth page values match exactly; the page gives achieved decode bandwidth as 11.6-11.9 GB/s |
| pi5-sdram-numa-tuning | verified | Geerling table, forum posts by dom, and ollama-benchmark #7 all match (the source's own % labels are inconsistent) |
| pi5-llm-decode-anchors | verified | All numbers match their sources. Note: a Pi 500+ (same SoC) does 5.55 t/s on the same Ollama test |
| pi5-decode-thread-knee | verified | Arm LP clock-and-threads table and quotes match exactly |
| pi5-clock-scaling | verified | Arm LP, RPi blog (20 Oct 2023) and SkatterBencher figures match |
| pi5-whispercpp-bench | verified (label nits) | Comments 1791848356 / 1793314281 / 1793517539 fetched via API after the rate-limit reset; all numbers match. "medium 26408" is actually medium.en |
| pi5-moonshine-ort-latency | verified (+ nuance) | Raw docs match. ORT confirmed via `core/CMakeLists.txt`. The "pessimistic" caveat concerns only non-ORT code |
| pi5-gpu-slower-than-cpu | verified | RPi/Google table matches (Pi 5 8 GB, CPU 4 threads); ratios 2.75-3.71x |
| pi5-thermal | verified | Whitepaper RP-010139 (Release 1, 1 Jun 2026), RPi doc, RPi blog and product brief all match |
| pi5-power | verified (nit) | All figures match; the 8.5 W lower bound for stress-ng is the **CM5** (sbc-reviews #58), not a Pi 5 |
| pi5-pcie-aihat | verified (+ refinement) | RPi docs quoted exactly. Hailo's official apps also run **Whisper-Base on Hailo-10H** (no latency data) |
| pi5-wifi | verified (upgraded) | **The chip is now confirmed from a primary source**: RPi launch post says "Infineon CYW43455". AP client limit still not found |
| pi5-vs-x86-scaling | verified as derived (low confidence) | Intel ARK 51.2 GB/s; Moonshine ratios recomputed; i7-11800H whisper.cpp row 6021.41 ms confirmed |
| pi5-roofline-derived | **corrected** (minor) | Arithmetic correct, but for INT8 weights the measured Q8_0 rate (180 GOPS) gives a ridge of ~15 ops/B, so batch ≥ ~8 (not ~10) |

Non-critical findings checked:

| id | status |
|---|---|
| pi5-llamacpp-repack-path | verified (repack.cpp master, 2026-12-16) |
| pi5-hpl | verified (top500 README) |
| pi5-d0-stepping | verified |
| pi5-psu | verified |
| pi5-price | verified (product brief, Nov 2026) |
| pi5-geekbench6 | verified |
| pi5-mem-ranks-16gb | verified |
| pi5-numa-igalia-patch | verified |
| pi5-gpu-spec-qpu | verified |
| pi5-tinymembench | verified |
| pi5-overclock | corrected ("1 of 10 boards" is not in the cited post) |
| pi5-16k-pages | verified, but the decision note is outdated: the 16K-page kernel is already the Pi 5 default |
| pi5-llm-prefill-anchors | corrected (pp128, not pp512) |
| pi5-parakeet-rtf-unverified | unverifiable |
| pi5-ggml-mulmat-2023 | verified |

---

## Critical findings: detail

### pi5-cpu-spec: verified
- RPi processors doc (https://www.raspberrypi.com/documentation/computers/processors.html):
  - "Broadcom BCM2712 is the 16nm application processor used in Raspberry Pi 5, 500, 500+, and Compute Module 5"
  - "quad-core Arm Cortex-A76 CPU cluster, clocked at up to 2.4 GHz"
  - "64 kByte I and D caches"
  - "512 kB per-core L2 caches and a 2 MB shared L3 cache"
- Product brief, "Published November 2026" (https://pip-assets.raspberrypi.com/categories/892-raspberry-pi-5/documents/RP-008348-DS-10-raspberry-pi-5-product-brief.pdf, text extracted with pdftotext): "Broadcom BCM2712 2.4GHz quad-core 64-bit Arm Cortex-A76 CPU, with Cryptographic Extension, 512KB per-core L2 caches, and a 2MB shared L3 cache". The brief does not state L1 size or process node; those come from the processors doc.
- t2linux /proc/cpuinfo (https://www.t2linux.com/hardware/board/Raspberry/Pi5/): implementer 0x41, architecture 8, variant 0x4, part 0xd0b, revision 1. That decodes to Cortex-A76 r4p1.

### pi5-isa-features: verified
- Features line, identical in t2linux and CNX (https://www.cnx-software.com/2023/11/05/raspberry-pi-5-review-raspberry-pi-os-bookworm-benchmarks-power-consumption/): `fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp`. It has no i8mm, bf16, sve, sve2 or asimdfhm.
- GCC master, `gcc/config/aarch64/aarch64-cores.def` line 111: `AARCH64_CORE("cortex-a76",  cortexa76, cortexa57, V8_2A,  (F16, RCPC, DOTPROD), neoversen1, 0x41, 0xd0b, -1)`. Note: the third field means GCC uses the cortexa57 *scheduler*, with neoversen1 *cost tuning*.
- LLVM main, `AArch64Processors.td`:
  - Line 872: `A76 = [HasV8_2aOps, FeatureSHA2, FeatureAES, FeatureFPARMv8, FeatureNEON, FeatureFullFP16, FeatureDotProd, FeatureRCPC, FeatureSSBS, FeaturePerfMon, FeatureCRC, FeatureLSE, FeatureRAS, FeatureRDM]`
  - Line 1382: `def : ProcessorModel<"cortex-a76", NeoverseN1Model, ...>`
- Consequence for kernels: FP16 work uses FP16 accumulation (FMLA .8H). There is no FMLAL (FP16→FP32 widening) on this core, so accuracy-sensitive mixed-precision GEMMs cannot use the FP16 rate with FP32 accumulators.

### pi5-simd-pipes: verified
- jia.je A76 diagram, SVG text labels (curl https://jia.je/cpu/cortex_a76.svg): "Based on data from ARM". The FP/ASIMD pipes are labelled [FMUL, FADD, FDIV, ALU, IMAC] and [FMUL, FADD, ALU]. That is two FMUL/FADD pipes and one IMAC pipe. The same diagram gives "64KB 4-way L1DC" and "128-entry 5-way L2 TLB".
- LLVM `AArch64SchedNeoverseN1.td`:
  - `N1UnitV : ProcResGroup<[N1UnitV0, N1UnitV1]>`
  - `def : InstRW<[N1Wr_VFMA, N1Rd_VFMA], (instregex "^FML[AS]v")>` with `N1Wr_VFMA : SchedWriteRes<[N1UnitV]>`, Latency 4
  - `N1Wr_VMAQ : SchedWriteRes<[N1UnitV0, N1UnitV0]>`, Latency 5, NumMicroOps 2, used for `^ML[AS](v8i16|v4i32)$`
  - The file has no DOT entry.
- **Independent primary source the researcher could not get:** *Arm Neoverse N1 Software Optimization Guide*, Issue 4.0, PJDOC-466751330-9707 (https://documentation-service.arm.com/static/6687d73a69e89f01e39c4507). Neoverse N1 is the infrastructure derivative of Cortex-A76, which is why both LLVM and GCC tune A76 as N1.
  - "ASIMD FP multiply accumulate FMLA, FMLS: 4 (2), throughput 2, V"
  - "ASIMD multiply accumulate, Q-form MLA, MLS: 5(2), throughput 1/2, V0"
  - FP/ASIMD-0 hosts "ASIMD integer multiply"
- Uni-Jena Hall of Fame (https://scalable.uni-jena.de/opt/ce/chapters/hall_of_fame.html): top Pi 5 entry 36.2 GFLOPS ("Steife Hörnchen"), FP32 Neon GEMM, one Cortex-A76 core, M=8, N=4, K=64, Winter 25/26. 36.2 / 38.4 = 94% [derived].
- The Cortex-A76 SWOG itself was still unreachable: documentation-service.arm.com/static/61c1f57d2183326f217720de returns HTTP 404.

### pi5-peak-float: verified
- Arithmetic re-done: 4 × 2.4e9 × 2 × 4 × 2 = 153.6 GFLOPS FP32; ×2 = 307.2 GFLOPS FP16; ÷2 = 76.8 GFLOPS FP64.
- The RPi/Google article (11 Aug 2026, https://raspberrypi.com/news/mastering-edge-ai-on-raspberry-pi-with-litert-and-gemma) says "delivering ~153.6 GFLOPS (FP32) and up to ~2.0 TOPS (INT8)".
- The N1 SWOG has a single ASIMD FMLA row (throughput 2/cycle) with no separate FP16 penalty row. That supports the 8-lane FP16 peak.
- Measured reality is far lower: ggml F16 GEMM is about 93 GFLOPS (2023).

### pi5-peak-int8-sdot: verified (the 2-SDOT/cycle case is supported)
- Neoverse N1 SWOG Issue 4.0, raw text: "ASIMD dot product SDOT, UDOT 2 2 V". That is latency 2, throughput 2, either V pipe. For the A76-derived core this gives 4 × 2.4e9 × 2 × 32 = **614.4 GOPS** [derived].
- Cortex-A77 SWOG Issue 4.0 (https://documentation-service.arm.com/static/64adbc3e38511951cb79e6d4) also reads "ASIMD dot product SDOT, UDOT 2 2 V". The researcher's citation is accurate.
- The RPi/Google figure of "up to ~2.0 TOPS (INT8)" is confirmed as quoted. Reaching it would take 2.0e12 / (4 × 2.4e9 × 32) = 6.5 SDOT per cycle per core [derived], more than three times what the core can issue. Treat it as an error.

### pi5-effective-int8-prefill: CORRECTED
- Arm LP "diagnose" page (https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/diagnose/): "It uses a 128-token prompt and 128 generated tokens, and repeats each setting three times."
  - So 326.5 (0.5B Q4_0), 250.0 (0.5B Q8_0) and 82.6 t/s (1.5B Q4_0) at 4 threads are **pp128, not pp512**.
  - That page states neither a governor nor a date. "ondemand" and the path stamp "20261003_2358" appear on the separate measure-bandwidth page.
  - Commit 836d571 is confirmed.
- The real pp512 sweep is on the threads-and-size page (https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/), same board, commit 836d571, GCC 12.2.0:
  - pp512 = 93.49 / 173.68 / 233.22 / **289.92** t/s at 1 / 2 / 3 / 4 threads; tg128 = 32.42 / 33.84 / 29.37 / 27.28 t/s.
  - The page says prefill reaches "3.10 times" the 1-thread rate and the decode knee is at 2 threads.
- Qwen model cards confirm the non-embedding counts: 0.36B (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and 1.31B (https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
- Corrected derived effective throughput:
  - 0.5B Q4_0 pp512: 289.92 × 2 × 0.36e9 = **208.7 GOPS** (34% of 614.4).
  - 0.5B Q4_0 pp128: 235.1 GOPS.
  - 1.5B Q4_0 pp128: 216.4 GOPS.
  - 0.5B Q8_0 pp128: 180 GOPS.
- **Corrected range: ~209-235 GOPS for Q4_0 kernels; 180 GOPS for Q8_0.**

### pi5-mem-spec: verified
- Processors doc: "A 32-bit LPDDR4X memory interface provides up to 17 GB/s of memory bandwidth".
- RPi launch post (28 Sep 2023, https://www.raspberrypi.com/news/introducing-raspberry-pi-5/): "a 32-bit LPDDR4X SDRAM subsystem, running at 4267MT/s, up from an effective 2000MT/s on Raspberry Pi 4".
- Product brief (Nov 2026): "LPDDR4X-4267 SDRAM (options for 1GB, 2GB, 4GB, 8GB and 16GB)".
- SkatterBencher #77: SDRAM "4267 MHz (LPDDR4X-4267)"; "there's no way to set the memory frequency".
- 4267 × 4 B = 17.07 GB/s [derived].

### pi5-mem-measured: verified
- Measure-bandwidth page (https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/): "Raspberry Pi 5 Model B Rev 1.0 (4 logical cores, 2.1 GB RAM)", ondemand governor.

  | Threads | sum | max | dot | copy (GB/s) |
  |---|---|---|---|---|
  | 1 | 13.7 | 13.8 | 12.2 | 10.3 |
  | 2 | 12.7 | 12.6 | 11.4 | 8.7 |
  | 4 | 10.5 | 10.7 | 8.8 | 6.5 |

  - "sustained read ceiling: 13.78 GB/s (max kernel @ 1 threads, 263 MB working set)"; repeat runs gave 13.78 / 13.78 / 13.77.
- Diagnose page:
  - "decode tok/s = 11.82 GB/s / bytes per token"
  - Achieved 11.8 / 11.9 / 11.6 GB/s (84-86% of the ceiling). The researcher's 11.5 is their own recomputation (12.43 × 0.929); the page says 11.6.
- 13.78 / 17.07 = 81%; 11.82 / 17.07 = 69% [derived].
- Caveat: these are single-rank 2 GB board results.

### pi5-sdram-numa-tuning: verified
- Jeff Geerling, 2 Dec 2024 (https://www.jeffgeerling.com/blog/2024/raspberry-pi-boosts-pi-5-performance-sdram-tuning/):
  - Table "Single 833 | 899 (+8%) | 1153 (+32%)", "Multi 1805 | 2169 (+32%) | 2468 (+31%)".
  - Text: "+8% single, +18% multi".
  - The source's multi-core labels are internally inconsistent. The true change is 2169 / 1805 = **+20.2%**, so the researcher's [derived] figure is right.
  - NUMA check: "mempolicy: NUMA default policy overridden to 'interleave:0-7'".
- RPi forum t=378276 (https://forums.raspberrypi.com/viewtopic.php?t=378276):
  - dom, 22 Oct 2024: Micron "test their 8GB sdram with the 4GB refresh rate timing"; `SDRAM_BANKLOW=1` (Pi 5) / `3` (Pi 4).
  - dom, 23 Oct: 1 GB/2 GB are "single rank (so get 4 numa regions…)"; 4 GB/8 GB "dual rank (so get 8)".
  - fguerraz, 22 Oct: 807/1648 → 902/2184.
  - Mikael, 23 Oct: PassMark "Memory Write" dropped "from ~11500 MB/s to 8000 something". dom, 24 Oct: "Yes I can reproduce."
- ollama-benchmark #7 (opened and closed 9 Jan 2025): Pi 5 16 GB llama3.2:3b 4.59 t/s (SDRAM_BANKLOW=1, 6 Jan firmware) → 4.88 t/s (8 Jan firmware); NUMA interleave only, no tweaks: 4.51 t/s.
- Extra supporting evidence: sbc-reviews #21 has a 2 Dec 2024 tinymembench retest. memset fell from 13676.9 to 9359.8 MB/s while memcpy rose from 4805.4 to 6108.1 MB/s. The issue does not state which board this retest used. It is consistent with the write regression.

### pi5-llm-decode-anchors: verified
- Diagnose page: 0.5B Q4_0 34.22 t/s at t=2 ("346 MB read (82% of the file)"); 0.5B Q8_0 22.59 at t=1; 1.5B Q4_0 12.43 at t=2. The page gives no date.
- RPi/Google appendix: llama.cpp `gemma-3-270m-it-Q8_0.gguf` prefill 462, decode 39 t/s; LiteRT-LM 433.17 / 22.58. The appendix rows do not restate threads or RAM; the article's benchmark setup is "Raspberry Pi 5 (8 GB RAM variant)" with four CPU threads.
- geerlingguy/ai-benchmarks: "Pi 5 - 8GB | CPU | 4.61 Tokens/s | 13.9W" and "Pi 5 - 16GB | CPU | 4.88 Tokens/s | 11.9W".
- ollama-benchmark #47 (7 Jan 2026): Qwen3-30B-A3B-Instruct-2507 Q3_K_S 2.70 bpw, 9.58 GiB, 4 threads, pp512 10.91, tg128 7.99 t/s.
- Not mentioned in the finding: the same README lists "Pi 500+ - 16GB | CPU | 5.55 Tokens/s | 13W" for llama3.2:3b. Same BCM2712 and LPDDR4X-4267, later software. So 4.6-4.9 t/s is not a ceiling for this SoC.

### pi5-decode-thread-knee: verified
- clock-and-threads page (https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/clock-and-threads/), 2.4 GHz cap: 1 thread 31.94 t/s at 4.23 W (0.1323 J/token); 2 threads 31.51 at 4.82 W; 4 threads 24.02 at 5.12 W (0.2131 J/token).
- Quotes: "Four threads is the worst setting at every clock cap"; "At 2.4 GHz, it costs 61% more energy per token than one thread while running 25% slower."
- Energy-per-token page: "idle total_W: 1.720 W"; the run is on a 2 GB board, with power from the PMIC rails.

### pi5-clock-scaling: verified
- Arm LP, 4 threads: 21.98 t/s (1.5 GHz) vs 24.02 t/s (2.4 GHz), +9.3%. 1 thread: 21.69 vs 31.94 t/s, +47.3% [derived].
- RPi blog (20 Oct 2023, https://www.raspberrypi.com/news/benchmarking-raspberry-pi-5/): 774 → 906 single and 1604 → 1634 multi. The 2.4 GHz baseline mixes the 16 KB-page single-core score (774) with the 4 KB-page multi-core score (1604). Quote: "This discrepancy is probably down to constraints on memory bandwidth, but it's hard to tell for sure."
- SkatterBencher #77 (https://skatterbencher.com/2024/07/18/skatterbencher-77-raspberry-pi-5-overclocked-to-3000-mhz/):
  - Stock: 5.44 W Arm core at 0.896 V; V3D 960 MHz.
  - 2.9 GHz: AI Benchmark +7.74%, 7.58 W, 83.2 °C.
  - 3.0 GHz: 11.03 W at 1.10 V, and the AI Benchmark fails.

### pi5-whispercpp-bench: verified. Details are in the final section.

### pi5-moonshine-ort-latency: verified, with a nuance
- Raw `docs/moonshine-vs-whisper.md` (https://github.com/moonshine-ai/moonshine/blob/main/docs/moonshine-vs-whisper.md), R. Pi 5 column:

  | Model | WER | Pi 5 latency |
  |---|---|---|
  | Moonshine Medium Streaming | 6.65% | 802 ms |
  | Moonshine Small Streaming | 7.84% | 527 ms |
  | Moonshine Tiny Streaming | 12.00% | 237 ms |
  | Whisper Small | 8.59% | 10,397 ms |
  | Whisper Tiny | 12.81% | 5,863 ms |

  The matching Linux x86 values are 269 / 165 / 69 / 3,425 / 1,141 ms.
- Raw `docs/using/benchmarks.md`: "The Linux x86 and Raspberry Pi 5 columns are measured separately and were last taken before the build-optimization fix described in the changelog, so they read pessimistically". Latency is "the average time between when the library determines the user has stopped talking and the delivery of the final transcript". Thread count is not stated anywhere.
- ONNX Runtime is confirmed: `core/CMakeLists.txt` vendors onnxruntime.
- **Nuance the researcher missed:** the "build-optimization fix" was CMake defaulting to no optimisation flags. The comment says "Nothing in the ONNX Runtime inference path is affected (it arrives prebuilt) … only our own code around it — the tokenizer, decoding loop and contextual biasing — pays." So the Pi 5 numbers are pessimistic only in the glue code, not in the neural-network compute. Do not expect large improvements after a refresh.

### pi5-gpu-slower-than-cpu: verified
- RPi/Google (11 Aug 2026), Pi 5 8 GB, "LiteRT CPU runs with four threads", CPU vs GPU ms:
  - Moonshine-tiny 5 s: 148.67 vs 409.03
  - EfficientNet-Lite0: 29.15 vs 87.85
  - YOLO26n: 101.26 vs 375.73
  - Selfie Segmenter: 7.88 vs 26.36
  - GPU/CPU = 2.75, 3.01, 3.71, 3.35x [derived].
- llamafile #226 (https://github.com/Mozilla-Ocho/llamafile/issues/226):
  - 2 Feb 2024: "no GPUs were found; falling back to CPU inference"; 5.63 vs 5.65 t/s.
  - 3 Sep 2024, jart: GPU support not possible.
  - 24 Jul 2026: a commenter notes Vulkan support was added in Feb 2026 (PR #892). It is untested on Pi 5 in the thread.
- So "no credible speedup found" holds, but the post-Feb-2026 llamafile/llama.cpp Vulkan status on V3D is unmeasured.

### pi5-thermal: verified
- Whitepaper RP-010139-WP-1 (Release 1, 1 Jun 2026; build date 12/06/2026; pdftotext):
  - Fig. 6, Pi 5 + M.2 HAT+ and SSD + Active Cooler + case with top removed: 120 s, 4 stress-ng workers, "Freq: 2400MHz", min / avg / max 58.7 / 68.8 / 71.4 °C, "Throttling : none".
  - Fig. 7, Pi 5 in Bumper, no heatsink: 30 s, "Temp: 83.4°C … Freq: 2256MHz Throttle: soft-temp-limit freq-cap-occurred".
  - The whitepaper also says hard throttling at 85 °C "can result in a 30–50% reduction in performance".
- RPi doc (https://www.raspberrypi.com/documentation/computers/raspberry-pi.html):
  - "between 80°C and 85°C, the Arm cores will be progressively throttled back"; "If the temperature reaches 85°C, both the Arm cores and the GPU will be throttled back".
  - Fan curve: 30% at 50 °C, 50% at 60 °C, 70% at 67.5 °C, 100% at 75 °C, with 5 °C hysteresis.
- RPi blog, 4 Oct 2023 (https://www.raspberrypi.com/news/heating-and-cooling-raspberry-pi-5/): the Active Cooler fan spins "to stabilise the CPU temperature at 60°C". In the comments, staff (Alasdair Allan) say the firmware "will throttle the CPU down from 2.4GHz to 1.5GHz" above 85 °C.
- Product brief (Nov 2026): operating temperature "0°C to 70°C".

### pi5-power: verified, with a nit
- Jeff Geerling, 29 Aug 2024: idle 2.4 W (2 GB D0) / 3.3 W (4 GB C1) / 3.2 W (8 GB C1); stress-ng 8.9 / 9.8 / 9.8 W.
- sbc-reviews #21 (Pi 5 8 GB): idle 2.8 W; `stress-ng --matrix 0` 9.7 W; GB6 multi 7.9 W; HPL 13.8 W.
- top500 README: HPL at 12.7 W (8 GB) and 13.8 W (16 GB).
- ai-benchmarks: 13.9 W peak (8 GB, llama3.2:3b). ollama-benchmark #47: about 10.5 W sustained.
- CNX: "3.0 Watts (headless, WiFi only)", "stress -c 4 – 8.8 Watts", 1.7 W powered off, 16.8 W peak with USB and SSD load.
- Arm LP PMIC: 1.720 W idle; 5.12-5.34 W during 4-thread decode.
- **Nit:** no Pi 5 source gives 8.5 W for stress-ng. 8.5 W is the **Compute Module 5** figure (sbc-reviews #58: "Maximum simulated power draw (stress-ng --matrix 0): 8.5 W"). The Pi 5 range is 8.8-9.8 W.
- Battery: 74 / 12 = 6.17 h [derived], correct.

### pi5-pcie-aihat: verified, with a refinement
- RPi doc:
  - "This connector breaks out a PCIe Gen 2.0 ×1 interface for fast peripherals."
  - "By default, Raspberry Pi 5 uses Gen 2.0 speeds (5 GT/s)."
  - `dtparam=pciex1_gen=3`
  - "The Raspberry Pi 5 isn’t certified for Gen 3.0 speeds. PCIe Gen 3.0 connections might be unstable."
- Bandwidth [derived]: 5e9 × 0.8 / 8 = 500 MB/s; 8e9 × 128/130 / 8 = 984.6 MB/s.
- AI HAT+ doc (https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html):
  - 13 TOPS Hailo-8L and 26 TOPS Hailo-8 (INT8); "Uses the memory on a Raspberry Pi 5".
  - AI HAT+ 2: "Hailo-10H (40 TOPS, INT4)"; "Has its own 8 GB onboard memory, allowing it to run LLMs and VLMs up to ~6 billion parameters".
  - Custom models "such as speech-to-text, translation". The doc gives no power, tokens/s or FPS figures.
- **Refinement:** Hailo's official `hailo-apps` repo (https://github.com/hailo-ai/hailo-apps) ships GenAI apps for Hailo-10H: "LLM, VLM, and speech applications on Hailo-10H".
  - `v2a_demo/README.md`: "Stage 1 — STT: Whisper-Base (HEF, Hailo)", with Raspberry Pi 5 + AI HAT+ 2 install instructions.
  - `simple_whisper_chat` uses `WHISPER_MODEL_NAME_H10`.
  - So on-accelerator ASR exists officially. No latency or WER figures were found, and no MT or TTS models were listed.

### pi5-wifi: verified, and upgraded
- **Chip confirmed from a primary source.** The RPi launch post (28 Sep 2023) says: "The Infineon CYW43455 combo chip provides dual-band 802.11ac Wi-Fi and Bluetooth 5.0 with Bluetooth Low-Energy (BLE); while the chip itself is unchanged, it is provided with a dedicated switched power supply rail … connected to BCM2712 by an upgraded SDIO interface which supports DDR50 mode".
- Product brief: "Dual-band 802.11ac Wi-Fi", "Bluetooth 5.0/Bluetooth Low Energy (BLE)".
- iperf3 results:
  - sbc-reviews #21 (Pi 5): 186 Mb/s (`-c`) / 207 Mb/s (`--reverse`); `--bidir` 2.15 up, 206 down.
  - CNX: "Bit Rate=433.3 Mb/s"; 224 and 259 Mb/s. CNX labels the two directions ambiguously.
  - #58 CM5: 249 Mb/s (250 with external antenna).
  - #60 Pi 500: 268 / 235.
  - #81 Pi 500+: 258 / 228.
- The 433.3 Mb/s link rate is the single-stream VHT80 MCS9 short-GI PHY rate. That suggests a 1x1 radio [inference, not sourced].
- Maximum AP-mode clients: still not found. The search budget was exhausted, and Infineon's product page did not render its spec section.

### pi5-vs-x86-scaling: verified as a derived estimate (keep low confidence)
- Intel ARK i7-11800H: 8 cores, 16 threads, 4.60 GHz max turbo, "Up to 3200 MT/s", 2 channels, "51.2 GB/s", AVX-512, Q2'21. 51.2 / 17.07 = 3.0x [derived].
- Ratios recomputed from the raw Moonshine table: 237/69 = 3.43, 527/165 = 3.19, 802/269 = 2.98; faster-whisper 10397/3425 = 3.04 and 5863/1141 = 5.14.
- whisper.cpp #89:
  - i7-11800H (ArtyomZemlyak, 26 Oct 2022): small, 4 threads, 6021.41 ms encode, no commit given.
  - i7-11850H (rgerganov, 5 Nov 2022): small, 4 threads, 4343.57 ms.
  - Pi 5 (nickovs, 3 Nov 2023): small, 8308.3 ms.
  - All three were confirmed through the GitHub API; see the final section.
- Projection arithmetic is correct: 22.5 × 3.0-3.4 = 67.5-76.5 CPU-s/min, 28-32% of 240; Parakeet 26.4-40.1 [derived].
- Caveats:
  - The Moonshine "Linux x86" CPU is unspecified.
  - The proxy's AVX-512 (VNNI) INT8 paths have no counterpart on the A76 (no i8mm), so INT8/INT4-heavy kernels could scale worse than 3.0-3.4x. This is qualitative; no source quantifies it.
  - The Moonshine pre-fix caveat affects both columns, and only non-ORT code.

### pi5-roofline-derived: CORRECTED (minor)
- Arithmetic is correct: 614.4/17.07 = 36.0; 235/11.8 = 19.9; Q4_0 2/0.5625 = 3.56 ops/B; 0.1 GB/11.8 GB/s = 8.5 ms; 0.1/17.07 = 5.9 ms.
- The 36 ops/B theoretical ridge is now better supported (N1 SWOG, 2 SDOT/cycle).
- The effective ridge depends on which measured compute rate is used:
  - Q4_0 pp512 (209 GOPS): 17.7 ops/B → Q4_0 compute-bound at batch ≥ ~5.0.
  - Q4_0 pp128 (235 GOPS): 19.9 ops/B → batch ≥ ~5.6.
  - **For INT8 weights the matching measured rate is Q8_0, 180 GOPS (pp128): ridge 15.3 ops/B → compute-bound at batch ≥ ~7.6, not ~10.**
- At batch 10, an INT8 decoder step would therefore be slightly compute-bound: (20/180e9) / (1/11.8e9) ≈ 1.31 × the memory-only step [derived]. That is still a large win over 10 separate streams.
- Small-batch decode GEMMs are less efficient than prefill GEMMs, so the true batch-10 compute rate is likely below 180-235 GOPS. That would make batching somewhat less free than "about the same wall time per step".

---

## Non-critical findings: detail

- **pi5-llamacpp-repack-path: verified.** `repack.cpp` master (curl 2026-12-16), selection code around lines 4979-5032:
  - Q4_0: `ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()` → `q4_0_4x8_q8_0`; `… && ggml_cpu_has_dotprod()` → `q4_0_4x4_q8_0`.
  - Q4_K: i8mm → `q4_K_8x8_q8_K`; dotprod → `q4_K_8x4_q8_K`.
  - The same file also gives Pi 5 dotprod repacks for Q8_0 (`q8_0_4x4_q8_0`), Q5_K/Q6_K (8x4), IQ4_NL (4x4) and MXFP4 (4x4).
- **pi5-hpl: verified.** top500-benchmark README states FP64 and lists:
  - "Raspberry Pi 5 8 GB … 35.169 Gflops | 12.7W"
  - "Raspberry Pi 5 16 GB … 37.888 Gflops | 13.8W"
  - "Raspberry Pi CM5 … 32.152 Gflops | 9.2W"
  - "Raspberry Pi 500 … 35.586 Gflops | 11W"
  - Note: sbc-reviews #21 (the 8 GB issue) also quotes 37.888 GFLOPS at 13.8 W "with Dec 9, 2024 Pi OS updates". The README assigns that figure to the 16 GB board (issue #51).
- **pi5-d0-stepping: verified.**
  - RPi news (19 Aug 2024): "functionally identical to its predecessor"; "This ‘dark silicon’ is permanently disabled".
  - Geerling (29 Aug 2024): D0 37.674 mm² vs C1 55.836 mm².
- **pi5-psu: verified.**
  - RPi doc: "3A at +5V (15W) in order to boot"; "5A at +5V (25W)"; "1.6 A … downstream"; "600 mA" otherwise.
  - Typical bare-board active current: 800 mA.
  - Powered off: "around 1 W to 1.4 W"; "around 0.01 W" with `POWER_OFF_ON_HALT=1`.
  - Whitepaper: undervoltage "below ~4.63V".
  - "Shared with the fan" was not checked.
- **pi5-price: verified.** Product brief, "Published November 2026": 1GB $45, 2GB $77.50, 4GB $110, 8GB $175, 16GB $385; "will remain in production until at least January 2036".
- **pi5-geekbench6: verified.**
  - RPi blog: 764±6 / 1,604±22 (4 KB pages) and 774±6 / 1588±63 (16 KB), GB 6.2, more than 100 runs.
  - sbc-reviews: #21 833/1805 → 904/2164; #58 CM5 892/2128; #60 Pi 500 892/2112; #81 Pi 500+ 883/2111.
- **pi5-mem-ranks-16gb: verified.**
  - Forum post by dom, 23 Oct 2024.
  - RPi news, 9 Jan 2025: "a single package containing eight of their 16Gbit LPDDR4X die"; D0 stepping "supports memory larger than 8GB".
- **pi5-numa-igalia-patch: verified.** LKML "[PATCH 0/2] NUMA emulation for arm64", Tvrtko Ursulin, 25 Jun 2024: four emulated nodes, about +6% single and +18% multi; `numa=fake=<N>`; `numactl --interleave=all`.
- **pi5-gpu-spec-qpu: verified.**
  - Processors doc: "960 MHz", "Vulkan 1.3". Product brief (Nov 2026): "800MHz", "Vulkan 1.2". The discrepancy is real.
  - py-videocore7 README: "800 [MHz] x 3 [slice] x 4 [qpu/slice] x 4 [physical core/qpu] x 2 [op/cycle] = 76.8 [Gflop/s]"; "the GPU clock frequency seems to be 950 MHz?.. This would result in 91.2 [Gflop/s]". The disclaimer reads "challenging enough to just beat a single core of the CPU using the whole GPU".
  - RPi/Google article: the GPU path is "LiteRT GPU running with WebGPU (Vulkan) on updated Mesa V3DV Vulkan drivers".
  - SkatterBencher: "V3D: 960 MHz".
  - RPi/Google: about 76.8 GFLOPS FP32 and about 0.24 TOPS INT8.
  - arXiv 2606.09905 (MLSys 2026 YPS): INT32 GEMM 20.49 GOPS; packed INT16 21.67 GOPS; NumPy FP32 attention 82.35 GOPS vs QPU 12.74/14.31. The paper states no clock.
- **pi5-tinymembench: verified.**
  - #21: 4805.4 / 13676.9 MB/s, 118.7 ns.
  - CNX: 5158.3 / 11671.4 MB/s.
  - #58 CM5: 6012.7 / 12646.0 MB/s, 110.0 ns.
  - #60 Pi 500: 5557.5 / 14013.8 MB/s, 114.5 ns.
  - #81 Pi 500+: 5865.0 / 9738.5 MB/s, 108.6 ns.
- **pi5-overclock: corrected.**
  - Verified: 3.0 GHz cap "apparently recommended by Broadcom"; GB6 748/1507 (2.4 GHz), 907/1662 (3.0), 967/1793 (3.14), Argon THRML 60 mm cooler, 14 Mar 2024; SkatterBencher 11.03 W at 3.0 GHz / 1.10 V.
  - "stable on only 1 of 10 boards" does **not** appear in the cited post. What the post does say is: "most Pi 5's won't even reach a 3.0 GHz overclock because of the silicon lottery". Do not plan on 3.0 GHz for a production unit.
- **pi5-16k-pages: verified, but the decision note is outdated.** The RPi blog staff comment confirms "JetStream 2 saw a 7% boost, while a random memory access benchmark got a 14% uplift". However, the RPi config.txt doc (https://www.raspberrypi.com/documentation/computers/config_txt.html) says Pi 5 firmware "defaults to loading `kernel_2712.img` … (for example, 16K page-size)". The 16 KB-page kernel is already the default. The real question is whether any runtime breaks on it; the fallback is `kernel8.img`.
- **pi5-llm-prefill-anchors: corrected.** 326.5 / 250 / 82.6 t/s are pp128 (see pi5-effective-int8-prefill). The pp512 for 0.5B Q4_0 at 4 threads is 289.92 t/s. The Gemma figures match the RPi/Google article: E2B LiteRT-LM QAT 99/9; llama.cpp 24/4 (main table) vs 58/7 (appendix). The "1024-token prefill" detail is not supported for Gemma 3 270M. The article's "1024 prefill tokens and 256 decode tokens; the CPU runs with four threads" note belongs to the Gemma 4 E2B setup, and the 270M appendix states no prompt length.
- **pi5-parakeet-rtf-unverified: unverifiable.** No primary source could be reached, and the search budget was exhausted.

---

## Decision-critical facts the researcher missed (with sources)

1. **The SDOT peak is documented (2/cycle), not assumed.** Arm Neoverse N1 SWOG Issue 4.0 (PJDOC-466751330-9707): "SDOT, UDOT 2 2 V"; "FMLA, FMLS 4 (2) 2 V"; integer "MLA, MLS [Q-form] 5(2) 1/2 V0". This fixes the INT8 peak at 614.4 GOPS (4 cores, 2.4 GHz) and confirms the 36 ops/B theoretical ridge. https://documentation-service.arm.com/static/6687d73a69e89f01e39c4507
2. **The Wi-Fi chip is officially the Infineon CYW43455**, unchanged from the Pi 4, on SDIO DDR50 (RPi launch post, 28 Sep 2023). The AP-mode listener limit therefore comes from the same brcmfmac/CYW43455 firmware as the Pi 4. The measured link was 433.3 Mb/s (single-stream VHT80 rate). https://www.raspberrypi.com/news/introducing-raspberry-pi-5/
3. **The 16K-page kernel is already the default on Pi 5** (`kernel_2712.img`). Any prebuilt ARM64 inference binary (ORT, sherpa-onnx, CTranslate2, Piper) must be checked for 16K-page compatibility; the fallback is `kernel8.img`. https://www.raspberrypi.com/documentation/computers/config_txt.html
4. **Moonshine's "pessimistic" Pi 5 numbers are pessimistic only in glue code.** The build fix did not touch the ONNX Runtime inference path ("Nothing in the ONNX Runtime inference path is affected … only … the tokenizer, decoding loop and contextual biasing"). Expect the 237/527/802 ms Pi 5 latencies to improve only modestly. https://raw.githubusercontent.com/moonshine-ai/moonshine/main/core/CMakeLists.txt
5. **The llama.cpp prefill anchors are pp128.** The only Pi 5 pp512 figure in the Arm LP is 289.92 t/s (0.5B Q4_0, 4 threads), which gives ~209 GOPS effective, about 34% of peak. Compute-bound budgets (ASR encoders, MT encoders, prefill) should use about 180-210 GOPS, not 235. https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/
6. **The Hailo-10H (AI HAT+ 2) officially runs Whisper-Base on the accelerator**, via Hailo's hailo-apps GenAI suite with Pi 5 + AI HAT+ 2 install docs. It is a real ASR offload path; latency, WER, MT and TTS figures were not found. https://raw.githubusercontent.com/hailo-ai/hailo-apps/main/hailo_apps/python/gen_ai_apps/README.md and https://raw.githubusercontent.com/hailo-ai/hailo-apps/main/hailo_apps/python/gen_ai_apps/v2a_demo/README.md
7. **CM5 (same BCM2712) is the more power-efficient embedded option, and RK3588 boards beat the Pi 5 on the same HPL test.** top500 README:
   - CM5: 32.152 GFLOPS at 9.2 W (3.49 GFLOPS/W).
   - Pi 5 8 GB: 35.169 GFLOPS at 12.7 W (2.77 GFLOPS/W).
   - Orange Pi 5 (RK3588S, 8-core): 53.333 GFLOPS at 11.5 W (4.64 GFLOPS/W).
   - CM5 idle is 2.4 W and stress-ng 8.5 W (sbc-reviews #58).
   - https://github.com/geerlingguy/top500-benchmark and https://github.com/geerlingguy/sbc-reviews/issues/58
8. **The same SoC already runs the Ollama 3B decode faster than the researcher's anchors.** ai-benchmarks lists "Pi 500+ - 16GB | CPU | 5.55 Tokens/s | 13W" for llama3.2:3b, against 4.61-4.88 for the Pi 5. Software and firmware updates are still moving decode rates by more than 10%. https://github.com/geerlingguy/ai-benchmarks

---

## whisper.cpp #89 (pi5-whispercpp-bench, pi5-ggml-mulmat-2023, part of pi5-vs-x86-scaling)

The comment bodies were fetched with the GitHub REST API after the rate limit reset (`/repos/ggml-org/whisper.cpp/issues/comments/<id>`).

### pi5-whispercpp-bench: verified (minor label nits)
- **Comment 1791848356** (nickovs, 2023-11-03): "Results for the new Raspberry Pi 5. Tests performed on a board with the active cooler." Kernel 6.1.0-rpi4-rpi-2712, Bookworm 12.2, NEON, 4 threads, commit 54c978c. The table header swaps the Model and Threads columns, but the content is unambiguous.

  | Model | Encode (ms) | Decode (ms) |
  |---|---|---|
  | tiny | 1106.11 | 183.67 |
  | tiny.en | 1109.66 | 201.3 |
  | base | 2479.82 | 346.65 |
  | base.en | 2465.12 | 363.86 |
  | small | 8308.3 | 963.24 |
  | small.en | 8342.25 | 1119.25 |
  | medium.en | 26407.77 | 2893.55 |
  | medium | 26468.86 | 2919.43 |

  - Nit 1: the finding's "medium 26408 ms" is actually the **medium.en** row; medium is 26468.86 ms.
  - Nit 2: in nickovs' follow-up comparison the small/small.en and base/base.en labels are swapped relative to this table. Either way, small encode is about 8.3 s.
- **Comment 1793314281** (StuartIanNaylor, 2023-11-04): "Rpi5 4GB performance governor", commit f96e1c5. Encode: tiny 1049.00, base 2362.92, small 8081.87 ms.
- **Comment 1793517539** (nickovs, 2023-11-04), same commit on Pi 4 vs Pi 5: "Recompiling on the Pi5 raises the encode performance to between 4.74 and 6.54 times faster that on the Pi4, but the decode performance remains only about 2.8 times faster". The first comment had said "4.5 to 6.2 times".
- All of these are 2023 ggml builds. Current whisper.cpp should be faster, so treat them as upper bounds on time. The conclusion still holds: re-encoding a padded 30 s window with small costs about 8 s, which is incompatible with a sub-1 s update loop.

### pi5-ggml-mulmat-2023: verified
ggml_mul_mat at 2048x2048, 4 threads (GFLOPS):

| Run | F16 | Q8_0 | Q4_0 | F32 | memcpy (1 thread) |
|---|---|---|---|---|---|
| nickovs, 54c978c, Active Cooler | 93.1 | 87.6 | 71.0 | 43.9 | 4.64 GB/s |
| StuartIanNaylor, Pi 5 4 GB, performance governor, f96e1c5 | 93.7 | 88.1 | 70.8 | 44.4 | 6.03 GB/s |

- At 4096x4096, nickovs measured F16 86.8, Q8_0 86.9, Q4_0 72.2, F32 38.4 GFLOPS.
- OpenBLAS (comment 1793035202, nickovs, 2023-11-03): F32 4096 = 60.4 GFLOPS. "Whisper.cpp's native NEON code outperforms OpenBLAS on the Pi5 for everything *except* FP32."
- The Q4_0 upper value of 71.4 comes from StuartIanNaylor's commit 8a2bee6 run (comment 1792461133, memcpy 5.32 GB/s). In that run F16 was only 68.6 and Q8_0 63.5, so results vary between builds.
- 93.1 / 307.2 = 30% of the FP16 peak [derived].

### pi5-vs-x86-scaling: whisper.cpp rows verified
- Comment 1292234152 (ArtyomZemlyak, 2022-10-26): "i7-11800H | WSL2 Ubuntu | AVX2 | small| 4 | 394.32 | 6021.41". At 8 threads: 4828.84 ms.
- Comment 1304423767 (rgerganov, 2022-11-05, Dell Precision 5560): "i7-11850H | Ubuntu | AVX2 | small | 4 | 299.30 | 4343.57". At 8 threads: 2854.86 ms.
- Ratios vs Pi 5 8308.3 ms: 1.38x and 1.91x [derived], confirmed.
- Both x86 runs are 2022 AVX2 builds with no AVX-512 path, so they understate the x86 lead, as the researcher says. With these rows confirmed, `pi5-vs-x86-scaling` is verified as a low-confidence derived estimate.
