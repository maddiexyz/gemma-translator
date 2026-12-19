# Raspberry Pi 5 (BCM2712) as an inference platform: research notes

Compiled 2026-12-16 for the edge S2ST device (English speech in, 10 target languages out, under 1 s, fully offline, device hosts its own Wi-Fi).
Scope: the hardware itself. That covers CPU, ISA, memory, measured compute anchors, thermals and power, GPU, I/O, and how to scale x86-proxy numbers to a Pi 5.

Conventions:
- **[derived]** means I computed the number myself. The arithmetic is shown next to it.
- "not found" means I searched and could not find a primary source. In that case no number is given.
- Every speed number lists the board/RAM, threads, software build and date where the source gives them.
- The web-search budget ran out late in the session. A few items were then checked by fetching known primary URLs (Raspberry Pi docs, GitHub API, Arm PDFs) instead of searching. Gaps are listed in section 9.

---

## 0. Key points for the design

1. **The memory wall is the hard ceiling.** The only DRAM path is one 32-bit LPDDR4X-4267 interface, at most 17.07 GB/s theoretical. Measured sustained read is 13.78 GB/s at 1 thread and only 10.5 GB/s at 4 threads. llama.cpp decode reaches 11.5-11.9 GB/s. Any autoregressive decoder on the Pi 5 has a minimum step time of about weight-bytes / 11.8 GB/s, about 8.5 ms per 100 MB of weights read per step [derived: 0.1 GB / 11.8 GB/s]. Overclocking the CPU does not move this. The DRAM clock is fixed, and 4-thread decode is only about 9% faster at 2.4 GHz than at 1.5 GHz.
2. **Compute is modest but usable when batched.** Theoretical peaks for 4 cores at 2.4 GHz [derived]: FP32 153.6 GFLOPS, FP16 307.2 GFLOPS, INT8 SDOT 614.4 GOPS (assumes 2 SDOT/cycle; see 1.4). The best measured effective INT8 rate is about 216-235 GOPS, inferred from llama.cpp Q4_0 prefill [derived]. The ridge point (compute ÷ bandwidth) is about 20 ops per byte effective. An INT8-weight decoder becomes compute-bound only at a batch of about 10. That fits "10 target languages decoded in lockstep" well: weight reads are shared across the batch.
3. **The ISA is the ARMv8.2-A baseline.** It has FP16 arithmetic and DotProd. It has **no i8mm (SMMLA), no BF16, no SVE/SVE2, and no FP16-FML (FMLAL)**. Kernels built around i8mm or SVE (the best KleidiAI/llama.cpp paths) do not apply. llama.cpp picks the `q4_0_4x4` and `q4_K_8x4` dotprod repacks on this core.
4. **Thread placement matters.** Bandwidth-bound decode is fastest at 1-2 threads. Four threads are 15-25% slower and use about 61% more energy per token (Arm measurement on a Pi 5). Compute-bound work (encoders, prefill, TTS vocoders) scales with threads: prefill at 4 threads is 3.1x the 1-thread rate.
5. **Do not plan on the GPU.** The VideoCore VII is 12 QPUs at 800-960 MHz, about 77-92 GFLOPS theoretical FP32 [derived]. Measured results: QPU integer GEMM peaks at about 20-22 GOPS, and LiteRT's GPU delegate is 2.8-3.7x slower than the CPU on every model tested, including Moonshine-tiny.
6. **The Active Cooler (or equivalent) is mandatory.** Bare boards soft-throttle within 30 s of a 4-core stress test (2256 MHz at 83.4 °C). With the Active Cooler, 2400 MHz holds at 60-71 °C.
7. **Power envelope.** Wall power is 2.4-3.3 W idle, 8.5-9.8 W on `stress-ng --matrix`, and 10.5-13.9 W during LLM or HPL inference. The board needs a 5 V/5 A USB-PD supply; otherwise USB peripherals are capped at 600 mA.
8. **Accelerator escape hatch.** PCIe 2.0 x1 (5 GT/s) is the default. Gen 3 (8 GT/s) can be switched on but is "not certified". The AI HAT+ 2 (Hailo-10H, 40 TOPS INT4, 8 GB on-board RAM) is the only official accelerator with its own DRAM, so it escapes the Pi's 17 GB/s wall. No ASR/MT/TTS benchmarks were found for it.
9. **Scaling from the x86 proxy.** Same-software ratios are about 3.0-3.4x slower on the Pi 5 than an unspecified "Linux x86" machine (Moonshine's benchmark of streaming ONNX models). The theoretical DRAM bandwidth ratio of the i7-11800H to the Pi 5 is 3.0x [derived: 51.2 / 17.07]. Projected Pi 5 cost of the proxy-measured ASR models: Nemotron at about 68-77 CPU-s per minute of audio, Parakeet at about 26-40 [derived, low confidence].

---

## 1. CPU: Broadcom BCM2712, 4x Arm Cortex-A76

### 1.1 Official specification
| Item | Value | Source |
|---|---|---|
| Process | 16 nm | RPi processors doc: "Broadcom BCM2712 is the 16nm application processor used in Raspberry Pi 5, 500, 500+, and Compute Module 5" |
| Cores, clock | Quad-core Cortex-A76 @ 2.4 GHz | RPi processors doc; Pi 5 product brief (published Nov 2026) |
| L1 | 64 KB I + 64 KB D per core | RPi processors doc ("64 kByte I and D caches") |
| L2 | 512 KB private per core | RPi processors doc; product brief |
| L3 | 2 MB shared | RPi processors doc; product brief |
| Crypto | Arm Cryptographic Extension | product brief |
| Core revision | MIDR part 0xd0b, variant 0x4, revision 1, so Cortex-A76 r4p1 | /proc/cpuinfo dump (t2linux) |
| DVFS governor steps | 1500, 1000, 750, 600 MHz (plus 2400 max); DVFS "effectively always mode 3" on 5-series | RPi raspberry-pi.html doc |

URLs:
- https://www.raspberrypi.com/documentation/computers/processors.html
- https://pip-assets.raspberrypi.com/categories/892-raspberry-pi-5/documents/RP-008348-DS-10-raspberry-pi-5-product-brief.pdf (redirect target of https://datasheets.raspberrypi.com/rpi5/raspberry-pi-5-product-brief.pdf)
- https://www.t2linux.com/hardware/board/Raspberry/Pi5/

### 1.2 ISA extensions present and absent
`/proc/cpuinfo` Features on a Pi 5 (identical in the t2linux dump, CNX Software's Nov 2023 review, and a whisper.cpp issue comment):

```
fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp
```

- **Present:** `fphp`/`asimdhp` (FP16 scalar and vector arithmetic, ARMv8.2 FP16), `asimddp` (SDOT/UDOT DotProd), `asimdrdm` (RDM), `atomics` (LSE), `lrcpc` (LDAPR, an ARMv8.3 feature), `dcpop`, and the AES/SHA1/SHA2/PMULL crypto set.
- **Absent:** `i8mm` (no SMMLA/UMMLA/USDOT), `bf16` (no BFDOT/BFMMLA), `sve`/`sve2`, `asimdfhm` (no FMLAL/FMLSL FP16-to-FP32 widening multiply-accumulate), `sha3`, `sm3`/`sm4`, `flagm`, `dcpodp`, `rng`, `bti`, `mte`. None of these flags appear.
- **Toolchain confirmation:**
  - GCC `aarch64-cores.def`: `AARCH64_CORE("cortex-a76", cortexa76, cortexa57, V8_2A, (F16, RCPC, DOTPROD), neoversen1, 0x41, 0xd0b, -1)`. That is the v8.2-A base plus F16, RCPC and DOTPROD only, tuned as Neoverse N1.
  - LLVM `AArch64Processors.td` A76 feature list: `HasV8_2aOps, SHA2, AES, FPARMv8, NEON, FullFP16, DotProd, RCPC, SSBS, PerfMon, CRC, LSE, RAS, RDM`. It contains no I8MM, BF16, SVE or FP16FML. `def : ProcessorModel<"cortex-a76", NeoverseN1Model, ...>` means LLVM schedules the A76 with the Neoverse N1 model.
- **Consequence for kernels:** llama.cpp `ggml-cpu/repack.cpp` (master, fetched 2026-12-16) picks Q4_0 repacks in this order: `q4_0_8x8` (AVX2 or SVE+i8mm), `q4_0_4x8` (NEON+i8mm), `q4_0_4x4` (NEON+**dotprod**). The Pi 5 therefore gets `q4_0_4x4_q8_0`. For Q4_K it gets `q4_K_8x4_q8_K` (dotprod), not the i8mm `8x8` path.

URLs:
- https://www.cnx-software.com/2023/11/05/raspberry-pi-5-review-raspberry-pi-os-bookworm-benchmarks-power-consumption/
- https://raw.githubusercontent.com/gcc-mirror/gcc/master/gcc/config/aarch64/aarch64-cores.def
- https://raw.githubusercontent.com/llvm/llvm-project/main/llvm/lib/Target/AArch64/AArch64Processors.td
- https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/repack.cpp

### 1.3 SIMD pipes per core
- The Cortex-A76 has **two 128-bit FP/ASIMD pipes (V0, V1), and both have FMUL+FADD (FMA)**. Integer MAC (IMAC) sits on one pipe only. Source: Jiajie Chen's A76 block diagram, "based on data from ARM" (jia.je/cpu/cortex_a76.svg). Its labels include two FMUL/FADD units and one IMAC. The same diagram gives the L1D as 64 KB 4-way and the L2 TLB as 128-entry 5-way.
- LLVM's NeoverseN1 scheduling model, which LLVM uses for `cortex-a76`, gives:
  - `FMLA` vector: latency 4 on `N1UnitV` = {V0, V1}, so 2 per cycle.
  - Integer `MLA` Q-form: 2 µops on V0 only (`N1Wr_VMAQ`, latency 5).
  - The model has no SDOT entry.
- Measurement that confirms the dual-FMA layout: University of Jena "Hall of Fame", Winter 2025/26. Student FP32 NEON GEMM kernels reached **36.2 GFLOPS on one Raspberry Pi 5 core** (M=8, N=4, K=64). That is 94% of the 38.4 GFLOPS single-core peak computed below [derived: 36.2 / 38.4]. One pipe would cap a core at 19.2 GFLOPS.

URLs:
- https://jia.je/cpu/cortex_a76.html and https://jia.je/cpu/cortex_a76.svg
- https://raw.githubusercontent.com/llvm/llvm-project/main/llvm/lib/Target/AArch64/AArch64SchedNeoverseN1.td
- https://scalable.uni-jena.de/opt/ce/chapters/hall_of_fame.html

### 1.4 SDOT throughput, and why it matters
- I could **not retrieve** the Cortex-A76 Software Optimization Guide. Every documentation-service.arm.com link for it returned 404, and support.arm.com returned 404 too.
- The nearest sibling with an official table is the **Cortex-A77 SWOG (Issue 4.0, r1p1)**. It lists "ASIMD dot product SDOT, UDOT: exec latency 2, throughput 2, pipeline V", and "ASIMD FP multiply accumulate FMLA, FMLS: 4(2), throughput 2, V". The A77 also has two FP/ASIMD pipes (V0/V1). URL: https://documentation-service.arm.com/static/64adbc3e38511951cb79e6d4
- Indirect evidence that the A76 sustains about 2 SDOT per cycle: llama.cpp Q4_0 prefill on a Pi 5 implies about 216-235 GOPS effective (see 3.2). That is 35-38% of a 614 GOPS peak, but 70-77% of a 307 GOPS peak (the 1 SDOT/cycle case). Dequantisation and repack overhead make 70-77% of peak implausible for Q4_0 kernels, so the 2/cycle assumption is more consistent [derived, inference only].
- A Raspberry Pi/Google article (Aug 2026) quotes the Pi 5 CPU peak as "~2.0 TOPS (INT8)" and "~153.6 GFLOPS (FP32)". The FP32 figure matches my arithmetic. The INT8 figure cannot be reproduced from the core's documented resources; the maximum is 614.4 GOPS (see 1.5). Treat 2.0 TOPS as an error.

### 1.5 Theoretical 4-core peaks [derived]
Assumptions: 4 cores, 2.4 GHz, 2 SIMD pipes, 128-bit each, 1 FMA or SDOT per pipe per cycle.
| Precision | Per-instruction work | Per core per cycle | 4-core peak |
|---|---|---|---|
| FP32 FMA | 4 lanes × 2 FLOP = 8 | 2 × 8 = 16 FLOP | 4 × 2.4e9 × 16 = **153.6 GFLOPS** (38.4 per core) |
| FP16 FMA (`asimdhp`) | 8 lanes × 2 = 16 | 32 FLOP | 4 × 2.4e9 × 32 = **307.2 GFLOPS** |
| FP64 FMA | 2 lanes × 2 = 4 | 8 FLOP | **76.8 GFLOPS** |
| INT8 SDOT (16 MAC = 32 ops) | 32 ops | 64 ops (if 2 SDOT/cycle) | 4 × 2.4e9 × 64 = **614.4 GOPS** (307.2 if 1/cycle) |

Measured fractions of these peaks:
- FP32 GEMM, 1 core: 36.2 GFLOPS = 94% of the per-core peak (Uni-Jena, above).
- HPL (FP64, OpenBLAS, 4 cores, geerlingguy/top500-benchmark):

  | Board | GFLOPS | Power | Fraction of 76.8 GFLOPS FP64 peak [derived] |
  |---|---|---|---|
  | Pi 5 8 GB | 35.169 | 12.7 W | 46% |
  | Pi 5 16 GB | 37.888 | 13.8 W | 49% |
  | CM5 | 32.152 | 9.2 W | not computed |
  | Pi 500 | 35.586 | 11 W | not computed |

  The README states that HPL is FP64.
- ggml `mul_mat` benchmark (whisper.cpp bench, Pi 5, 4 threads, active cooler, commit 54c978c, 2023-11-03), 2048×2048 / 4096×4096:

  | Type | 2048 | 4096 |
  |---|---|---|
  | F16 | 93.1 | 86.8 |
  | Q8_0 | 87.6 | 86.9 |
  | Q4_0 | 71.0 | 72.2 |
  | F32 | 43.9 | 38.4 |

  The F16 result is 30% of the 307.2 GFLOPS FP16 peak [derived: 93.1 / 307.2]. A second Pi 5 4 GB (performance governor, commit f96e1c5, 2023-11-04) gave nearly identical figures: F16 93.7, Q8_0 88.4, F32 44.4 GFLOPS. Packaged OpenBLAS F32 reached 60.4 GFLOPS at 4096 (2023-11-03).
- These ggml figures are from 2023. llama.cpp gained dotprod repack kernels later, which is why 2026 prefill implies 200+ GOPS (section 3.2).

URLs:
- https://github.com/geerlingguy/top500-benchmark
- https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1791848356
- https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1793314281
- https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1793035202

---

## 2. Memory

### 2.1 Specification
- **Interface:** "A 32-bit LPDDR4X memory interface provides up to 17 GB/s of memory bandwidth" (RPi processors doc).
- **Speed:** LPDDR4X-4267 for every SKU. The product brief lists "LPDDR4X-4267 SDRAM (options for 1GB, 2GB, 4GB, 8GB and 16GB)". SkatterBencher read the stock SDRAM clock as "4267 MHz (LPDDR4X-4267)" and found that the memory frequency cannot be changed ("there's no way to set the memory frequency").
- **Theoretical bandwidth** [derived]: 4267 MT/s × 4 bytes = **17.07 GB/s** (the official doc says "up to 17 GB/s").
- **Ranks per SKU** (Raspberry Pi engineer "dom", forum, Oct 2024): the 1 GB and 2 GB parts are single-rank, so they get 4 NUMA regions. The 4 GB and 8 GB parts are dual-rank, so they get 8 regions. "We basically want the log2 of number of numa nodes to match the number of high bank bits."
- **16 GB:** Micron supplied "a single package containing eight of their 16Gbit LPDDR4X die". It needs the D0 stepping, which "includes support for memories larger than 8GB" (RPi news, 9 Jan 2025). Rank and NUMA node count for 16 GB: not found.
- **Bus width per SKU:** the SoC has one 32-bit interface (official), and nothing suggests any SKU differs. No per-SKU bandwidth difference is documented. Before the Oct 2024 refresh fix, 8 GB parts used JEDEC refresh timings for larger densities (see 2.3).
- **D0 stepping** (2 GB SKU from Aug 2024, 16 GB from Jan 2025): "functionally identical", with "dark silicon" removed (RPi news, 19 Aug 2024). Jeff Geerling measured the die at 37.674 mm² for D0 versus 55.836 mm² for C1 (29 Aug 2024).
- **List prices** (product brief, Nov 2026): 1 GB $45, 2 GB $77.50, 4 GB $110, 8 GB $175, 16 GB $385.

### 2.2 Measured bandwidth
| Test | Board / date / settings | Threads | Result | Source |
|---|---|---|---|---|
| llama-roofline `membw`, read "max" kernel | Pi 5 2 GB (2.1 GB visible), RPi OS, `ondemand`, Arm Learning Path (run dated ~2026-10-03) | 1 | **13.78 GB/s** sustained read ceiling (3 runs: 13.78/13.78/13.77) | learn.arm.com llm-decode-roofline |
| same, sum / max / dot / copy | same | 1 | 13.7 / 13.8 / 12.2 / 10.3 GB/s | same |
| same | same | 2 | 12.7 / 12.6 / 11.4 / 8.7 GB/s | same |
| same | same | 4 | **10.5** / 10.7 / 8.8 / 6.5 GB/s | same |
| llama.cpp decode, achieved | Pi 5 2 GB, commit 836d571 | 1-2 | 11.6-11.9 GB/s (84-86% of the 13.8 ceiling); fitted 11.82 GB/s | learn.arm.com diagnose / threads-and-size |
| tinymembench v0.4.10 | Pi 5 8 GB pre-release, kernel 6.1.32, Sep 2023 (Jeff Geerling) | 1 | memcpy 4805 MB/s; memset 13677 MB/s; C copy 4870; NEON LDP/STP copy 4794; latency 118.7 ns (64 MiB, single random read) | github.com/geerlingguy/sbc-reviews/issues/21 |
| sbc-bench v0.9.50 | Pi 5 8 GB, Active Cooler, Nov 2023 (CNX) | 1 | memcpy 5158 MB/s; memset 11671 MB/s; 128M latency about 141 ns | CNX review |
| tinymembench | CM5, Nov 2024 | 1 | memcpy 6013 MB/s; memset 12646 MB/s; 110.0 ns | sbc-reviews #58 |
| tinymembench | Pi 500 8 GB, Dec 2024 | 1 | memcpy 5558 MB/s; memset 14014 MB/s; 114.5 ns | sbc-reviews #60 |
| tinymembench | Pi 500+ 16 GB, Sep 2025 | 1 | memcpy 5865 MB/s; memset 9739 MB/s; 108.6 ns | sbc-reviews #81 |
| ggml `memcpy` (whisper.cpp bench) | Pi 5, Nov 2023 | 1 | 4.64 / 5.32 / 6.03 GB/s (three users) | whisper.cpp #89 |
| CacheBench (PTS) | Pi 5 4 GB, kernel 6.6.31, Jul 2024 | ? | Read 9150 MB/s. Write 30601 and RMW 35926 MB/s exceed DRAM peak, so they are cache-inflated and must not be used. | https://mail.openbenchmarking.org/result/2407246-NE-RPI5MEM2149 |
| RAMspeed (Core Electronics via RPi blog) | Pi 5, Oct 2023 | ? | Write 29355 / Read 27931 MB/s. These exceed 17 GB/s, so they are cache-inflated and unusable. | RPi benchmarking blog |
| **STREAM triad, all-core** | n/a | 4 | **not found** in a primary source | n/a |

Fractions [derived]:
- 13.78 / 17.07 = 81% of theoretical (best single-thread read).
- 11.8 / 17.07 = 69% (achieved during llama.cpp decode).
- 10.5 / 17.07 = 62% (4-thread read sum).
- The 4-thread read being **lower** than the 1-thread read is unusual. It was measured on a 2 GB single-rank board with the `ondemand` governor. Design implication: do not assume more threads give more DRAM bandwidth on the Pi 5. Measure on the target SKU.

URLs:
- https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/
- https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/
- https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/diagnose/
- https://github.com/geerlingguy/sbc-reviews/issues/21 , /58 , /60 , /81
- https://www.raspberrypi.com/news/benchmarking-raspberry-pi-5/

### 2.3 Late-2024 SDRAM tuning (refresh, bank bits, NUMA)
Source: the Raspberry Pi forum thread "Pi 5 SDRAM tweaks", posts by RPi engineer dom, 22-25 Oct 2024. https://forums.raspberrypi.com/viewtopic.php?t=378276

What changed:
- **Refresh:** "The sdram refresh interval is currently using the default data sheet settings". The SDRAM temperature can show whether refresh "at half or quarter the rate can be done". Micron told RPi that its 8 GB parts are tested with "the 4GB refresh rate timing", so 8 GB boards may use the faster rate.
- **Bank addressing:** `SDRAM_BANKLOW` changes "the address bits used for segmenting the banks". Use `SDRAM_BANKLOW=1` on Pi 5 and `=3` on Pi 4, set in the bootloader EEPROM config.
- **NUMA emulation:** "We can split our sdram, into, say, 8 NUMA regions", with the kernel interleaving allocations across them. Single-rank boards get 4 regions, dual-rank boards get 8.
- **Other tweaks:** "dozens of sdram and arm (largely cache and prefetch) related settings", each worth "Typically 1% here and there". "There are no explicit memory timing changes in latest rpi-update version" (25 Oct 2024).

Measured gains:
| Who / date | Config | GB6 single | GB6 multi |
|---|---|---|---|
| Jeff Geerling, 2 Dec 2024 | defaults → SDRAM+NUMA, 2.4 GHz | 833 → 899 (+7.9% [derived]) | 1805 → 2169 (+20.2% [derived]) |
| Jeff Geerling, 2 Dec 2024 | + 3.2 GHz OC (pi-overvolt) | 1153 (+38% vs default [derived]) | 2468 (+37% [derived]) |
| fguerraz (forum user), Oct 2024 | test firmware 2024-10-21 | 807 → 902 (+11.8%) | 1648 → 2184 (+32.5%) |
| Jeff Geerling sbc-reviews #21 | Pi 5 8 GB, Dec 9 2024 Pi OS update | 904 | 2164 |

Notes on these results:
- The article text quotes "+8% single, +18% multi". The table numbers give +20% multi.
- **Regression:** a forum user saw PassMark "Memory Write" drop from about 11500 MB/s to about 8000 MB/s. dom: "Yes I can reproduce."
- **LLM impact** (Pi 5 16 GB D0, Ollama, Jeff Geerling, ollama-benchmark #7, Jan 2025): llama3.2:3b ran at 4.59 tok/s on the 6 Jan firmware and 4.88 tok/s on the 8 Jan firmware, both with SDRAM_BANKLOW=1 and NUMA [derived: +6%].
- **Default status:** the NUMA patches are in the Raspberry Pi OS kernel. `dmesg | grep NUMA` should show "interleave:0-7" (Jeff Geerling, Dec 2024). Check that the deployed image has this.

### 2.4 Earlier upstream NUMA-emulation patch (Igalia)
- "[PATCH 0/2] NUMA emulation for arm64", Tvrtko Ursulin (Igalia), 25 Jun 2024. Code by Maíra Canal.
- Geekbench 6 on a Pi 5 with four emulated nodes and an interleave policy: about +6% single-core and about +18% multi-core. Enabled with `numa=fake=<N>` plus `numactl --interleave=all` or a systemd-wide policy.
- Greg Kroah-Hartman questioned the approach. A CNX commenter (tkaiser) argued that part of the single-core gain is an uptime effect.
- https://lkml.iu.edu/2406.3/02295.html
- https://www.cnx-software.com/2024/06/27/numa-emulation-patch-boosts-geekbench-6-benchmark-results-by-up-to-18-on-raspberry-pi-5-and-other-arm64-platforms/

### 2.5 Roofline for the S2ST design [derived]
- **Ridge point, theoretical:** 614.4 GOPS / 17.07 GB/s = **36 ops/byte**.
- **Ridge point, effective:** about 235 GOPS (measured prefill-derived) / 11.8 GB/s (measured decode) = **about 20 ops/byte**.
- **INT8-weight GEMV/decoder:** 2 ops per weight byte per sequence. A batch of b sequences gives 2b ops/byte, so the step becomes compute-bound at b ≥ about 10.
- **Q4_0 weights:** 18 bytes per 32 weights = 0.5625 B/param, giving 3.56 ops/byte per sequence. Compute-bound at b ≥ about 5.6.
- **Minimum decode step time** = weight bytes read / bandwidth:
  - 100 MB / 11.8 GB/s = 8.5 ms (measured-bandwidth floor).
  - 100 MB / 17.07 GB/s = 5.9 ms (absolute physical floor of the interface).
- **Bytes and ops available in 1 s of wall time:** at most 17.07 GB of DRAM traffic (realistically about 11.8-13.8 GB), and at most 614 G INT8 ops (realistically about 220-235 G in llama.cpp-class kernels).

---

## 3. Measured compute anchors

### 3.1 Geekbench 6
| Source / date | Board & condition | Single | Multi |
|---|---|---|---|
| RPi Ltd, 20 Oct 2023 (GB 6.2, >100 runs, Active Cooler) | Pi 5, 4 KB pages | 764 ± 6 | 1604 ± 22 |
| same | Pi 5, 16 KB pages | 774 ± 6 | 1588 ± 63 |
| same | 3.0 GHz CPU + 1 GHz GPU | 906 | 1634 |
| Jeff Geerling, 14 Mar 2024 (Argon THRML cooler) | 2.4 / 3.0 / 3.14 GHz | 748 / 907 / 967 | 1507 / 1662 / 1793 |
| Jeff Geerling sbc-reviews #21 | Pi 5 8 GB defaults; then after the Dec 9 2024 update | 833; 904 | 1805; 2164 |
| Jeff Geerling sbc-reviews #58 / #60 / #81 | CM5 after Dec 2024 / Pi 500 after Dec 2024 / Pi 500+ (Sep 2025) | 892 / 892 / 883 | 2128 / 2112 / 2111 |
| SkatterBencher, Jul 2024 | stock | 768 | 1569 (the page labels this second entry "Single" too, apparently mislabelled) |

URLs:
- https://www.raspberrypi.com/news/benchmarking-raspberry-pi-5/
- https://www.jeffgeerling.com/blog/2024/raspberry-pi-5-can-overclock-314-ghz/
- https://skatterbencher.com/2024/07/18/skatterbencher-77-raspberry-pi-5-overclocked-to-3000-mhz/

### 3.2 llama.cpp / Ollama on Pi 5 (memory-bandwidth anchors)
**Arm Learning Path "LLM decode roofline"** (Pi 5 2 GB, llama.cpp commit 836d571, GCC 12.2, `ondemand` governor, `throttled=0x0`, `llama-bench -p 512 -n 128 -r 5`, threads not pinned, run dated about Oct 2026):

| Model (GGUF) | File | Bytes read/token | Threads | pp512 t/s | tg128 t/s |
|---|---|---|---|---|---|
| qwen2.5-0.5b-instruct Q4_0 | 429 MB | 346 MB | 1 / 2 / 3 / 4 | 105.9 / 197.0 / 265.3 / **326.5** | 32.30 / **34.22** / 30.15 / 28.92 |
| qwen2.5-0.5b-instruct Q8_0 | 676 MB | 525 MB | 1 / 2 / 3 / 4 | 76.5 / 101.0 / 197.0 / **250.0** | **22.59** / 22.12 / 19.72 / 18.55 |
| qwen2.5-1.5b-instruct Q4_0 | 1066 MB | 929 MB | 1 / 2 / 3 / 4 | 29.0 / 51.5 / 72.5 / **82.6** | 10.48 / **12.43** / 11.23 / 9.91 |

- A second sweep on the same page gave Q4_0 0.5B pp512 = 289.9 t/s and tg128 = 27.28 t/s at 4 threads.
- **Effective compute from prefill** [derived; non-embedding parameter counts from the Qwen model cards are 0.36B and 1.31B]:
  - 0.5B Q4_0: 326.5 t/s × 2 × 0.36e9 = **235 GOPS**.
  - 1.5B Q4_0: 82.6 × 2 × 1.31e9 = **216 GOPS**.
  - 0.5B Q8_0: 250 × 2 × 0.36e9 = 180 GOPS.
- **Achieved decode bandwidth** [derived]:
  - 34.22 × 0.346 GB = 11.8 GB/s.
  - 12.43 × 0.929 = 11.5 GB/s.
  - 22.59 × 0.525 = 11.9 GB/s.

**Other llama.cpp / LiteRT anchors:**
| Model | Runtime / quant | Board / threads / date | pp t/s | tg t/s | Source |
|---|---|---|---|---|---|
| Gemma 3 270M | llama.cpp Q8_0 | Pi 5 8 GB, 4 threads, Aug 2026 | 462 (1024-token prefill) | 39 | RPi/Google LiteRT article |
| Gemma 3 270M | LiteRT-LM | same | 433.17 | 22.58 | same |
| Gemma 4 E2B | llama.cpp Q4_0 | same | 24 (main table) or 58 (appendix) | 4 or 7 | same (the article is internally inconsistent) |
| Gemma 4 E2B | LiteRT-LM QAT | same | 99 | 9 | same |
| open_llama 3B | llama.cpp Q4_0 (1.84 GiB), build c41ea36 | Pi 5, 4 threads, Nov 2023 (old build) | 9.77 | 5.42 | whisper.cpp #89 comment 1793674257 |
| Qwen3-30B-A3B Instruct-2507 | llama.cpp Q3_K_S 2.70 bpw (9.58 GiB) | Pi 5 16 GB, 4 threads, Jan 2026 | 10.91 (pp512) | 7.99 | geerlingguy/ollama-benchmark #47 |
| llama3.2:3b | Ollama (Q4_K_M default) | Pi 5 8 GB | n/a | 4.61 (13.9 W peak) | geerlingguy/ai-benchmarks; ollama-benchmark #7 |
| llama3.2:3b | Ollama | Pi 5 16 GB D0, firmware 6 Jan / 8 Jan 2025 | n/a | 4.59 / 4.88 | ollama-benchmark #7 |
| llama3.1:8b | Ollama | Pi 5 16 GB | n/a | 1.87-2.17 | ollama-benchmark #7 |
| llama3.2:1b Q4_K_M; gemma3:1b Q4_K_M; qwen2.5:1.5b Q4_K_M; qwen2.5:3b Q4_K_M | Ollama | Pi 5 (RAM not stated), undated | n/a | 11.22; 11.53; 9.97; 5.2 | Stratosphere docs |
| tinyllama:1.1b; qwen:0.5b | "single-threaded CPU inference", quant not stated | Pi 5, undated | n/a | 12.3; 17.0 | Arm LP smart-home |

- Qwen3-30B-A3B power: idle 2.7-3 W, about 10.5 W sustained while benchmarking.
- TinyLlama 1.1B with a named Q4_0/Q8_0 quant on a Pi 5: not found. The only named-quant TinyLlama result is from a Pi 4 (LlamaPi, Q4_K_M, 2.09 t/s CPU), so it is not a Pi 5 number.

URLs:
- https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/
- https://raspberrypi.com/news/mastering-edge-ai-on-raspberry-pi-with-litert-and-gemma
- https://github.com/geerlingguy/ai-benchmarks
- https://github.com/geerlingguy/ollama-benchmark/issues/7
- https://github.com/geerlingguy/ollama-benchmark/issues/47
- https://stratospherelinuxips.readthedocs.io/en/develop/immune/research_rpi_llm_performance.html
- https://learn.arm.com/learning-paths/embedded-and-microcontrollers/raspberry-pi-smart-home/1-overview/
- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

### 3.3 whisper.cpp `bench` on Pi 5
whisper.cpp `bench` encodes a full 30 s window: 1500 encoder frames.

| Model | Pi 5 (Active Cooler, commit 54c978c, 2023-11-03), encode ms | decode ms | Pi 5 4 GB (performance governor, commit f96e1c5, 2023-11-04), encode ms |
|---|---|---|---|
| tiny | 1106 | 184 | 1049 |
| tiny.en | 1110 | 201 | n/a |
| base | 2480 | 347 | 2363 |
| small | **8308** | 963 | 8082 |
| small.en | 8342 | 1119 | n/a |
| medium | 26408 | 2894 | n/a (prompt processing 4361 ms) |

- The same user found the Pi 5 4.74-6.54x faster than a Pi 4 on encode after recompiling, but only about 2.8x faster on decode.
- **Implication** [derived]: re-encoding a padded 30 s window costs 8.3 s for Whisper small. That is about 8x a 1 s budget for every update. Streaming with Whisper on a Pi 5 needs a shortened `audio_ctx`, or a streaming encoder such as Moonshine, Nemotron or Zipformer.
- URL: https://github.com/ggml-org/whisper.cpp/issues/89 (comments 1791848356, 1792461133, 1793314281, 1793517539)

### 3.4 ONNX Runtime / LiteRT / sherpa-onnx speech on Pi 5
**Moonshine Voice** (vendor benchmark, ONNX Runtime CPU, docs fetched 2026-12-16, last updated Aug 2026). "Latency" means the time from end of phrase (VAD) to the final transcript. RPi Ltd notes that the Pi 5 column "was last taken before the build-optimization fix ... so they read pessimistically". Thread count is not stated. Whisper runs via faster-whisper.

| Model | WER (Open ASR avg) | Params | Linux x86 | **Pi 5** |
|---|---|---|---|---|
| Moonshine Tiny Streaming | 12.00% | 34 M | 69 ms | **237 ms** |
| Moonshine Small Streaming | 7.84% | 123 M | 165 ms | **527 ms** |
| Moonshine Medium Streaming | 6.65% | 245 M | 269 ms | **802 ms** |
| Whisper Tiny (faster-whisper) | 12.81% | 39 M | 1,141 ms | 5,863 ms |
| Whisper Small (faster-whisper) | 8.59% | 244 M | 3,425 ms | 10,397 ms |
| Whisper Large v3 | 7.44% | 1.5 B | 16,919 ms | N/A |

Sources:
- https://github.com/moonshine-ai/moonshine/blob/main/docs/moonshine-vs-whisper.md
- https://github.com/moonshine-ai/moonshine/blob/main/docs/using/benchmarks.md

**LiteRT (XNNPACK) CPU vs GPU on Pi 5**, latency in ms (RPi/Google, Aug 2026):
| Model | CPU | GPU (WebGPU/Vulkan) |
|---|---|---|
| Moonshine-tiny, 5 s audio | 148.67 | 409.03 |
| EfficientNet-Lite0 | 29.15 | 87.85 |
| YOLO26n | 101.26 | 375.73 |
| Selfie Segmenter | 7.88 | 26.36 |

**sherpa-onnx RTF on Pi 5:**
- Not found in a primary source. The sherpa docs give Pi 3B/Pi 4 RTFs, which are not Pi 5 numbers.
- A search snippet attributed to a Pamir AI blog (hashnode, May 2025) reported "Sherpa-onnx Parakeet-TDT-v2-int8 0.6B RTF 0.21, WER 3.51%, about 1.76 GB RAM" and "Parakeet-TDT 0.11B RTF 0.12" on a Pi 5. The page returned HTTP 404 when fetched, so this is **unverified**: thread count and audio are unknown.

**Papers checked that have no Pi 5 data:**
- Moonshine v2 (arXiv 2602.12241): Apple M3 only.
- Microsoft "Pushing the Limits of On-Device Streaming ASR" (arXiv 2604.14493, Nemotron-0.6B quantization): AMD EPYC 7V12 with 32 cores pinned only. Their Nemotron int4 k-quant result was 0.67 GB at RTFx 7.20 on CPU.

---

## 4. Thermals, power, PSU, overclocking

### 4.1 Throttling and cooling
- **Limits** (RPi raspberry-pi.html doc): the SoC limit is "85°C on all models". Arm cores are progressively throttled between 80 and 85 °C. At 85 °C both the Arm cores and the GPU are throttled. RPi staff (blog comment, Oct 2023): the Pi 5 drops from 2.4 GHz to 1.5 GHz once 85 °C is exceeded. The whitepaper says hard throttling can cost 30-50% performance.
- **Default fan curve** (Active Cooler and case fan): off below 50 °C, then 30% at 50 °C, 50% at 60 °C, 70% at 67.5 °C, and 100% at 75 °C, with 5 °C hysteresis. Tunable with `fan_tempN`, `fan_tempN_hyst` and `fan_tempN_speed`.
- **RPi blog "Heating and cooling Raspberry Pi 5"** (4 Oct 2023), 4-core stress test, open bench:

  | Configuration | Idle | Under sustained load |
  |---|---|---|
  | No cooling | about 65 °C | sits just above 85 °C, sustained throttling |
  | Active Cooler | about 45 °C | stabilises at 60 °C (max 62-63) |
  | Active Cooler, fan disconnected | n/a | throttles at about T0 + 200 s |
  | Active Cooler + M.2 HAT | n/a | about 64 °C |
  | Fan case | n/a | max about 72-74 °C, no throttling |

- **RPi whitepaper RP-010139-WP-1** ("Use-case-specific thermal performance", Release 1, 1 Jun 2026), stress-ng with 4 workers:

  | Configuration | Duration | Result |
  |---|---|---|
  | Pi 5 + M.2 HAT+ and SSD + Active Cooler + case with top removed | 120 s | **2400 MHz throughout**, temperature min/avg/max 58.7 / 68.8 / 71.4 °C, no throttling |
  | Pi 5 in the Bumper, **no heatsink** | 30 s | soft-temp-limit and freq-cap reached at **2256 MHz, 83.4 °C** |

  Typical-temperature table, idle / load: no cooling 50-60 / 80-85 °C; heatsink 45-55 / 70-75 °C; fan 35-45 / 55-65 °C.
- **CNX Software review** (Nov 2023, 8 GB):

  | Configuration | Result |
  |---|---|
  | Heatsink only, fan off | throttled to 1.5 GHz at about 85 °C |
  | Official case, fan on | max about 75 °C, no throttling |
  | Case, fan disconnected | throttles; 7-zip falls from 10,930 to about 7,500 MIPS |

- **Operating ambient** (product brief): 0-70 °C.

URLs:
- https://www.raspberrypi.com/news/heating-and-cooling-raspberry-pi-5/
- https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-010139-WP-1-Use-case-specific%20thermal%20performance%20of%20Raspberry%20Pi%20SBCs.pdf
- https://www.raspberrypi.com/documentation/computers/raspberry-pi.html

### 4.2 Power (wall unless stated)
| Source / date | Board | Idle | Load |
|---|---|---|---|
| Jeff Geerling sbc-reviews #21 | Pi 5 8 GB (pre-release) | 2.8 W | stress-ng --matrix 9.7 W; GB6 multi 7.9 W; HPL 13.8 W |
| Jeff Geerling, 29 Aug 2024 | 2 GB D0 / 4 GB C1 / 8 GB C1 | 2.4 / 3.3 / 3.2 W | stress-ng 8.9 / 9.8 / 9.8 W; stress temps 59 / 63 / 64 °C |
| CNX, Nov 2023 | 8 GB, Active Cooler | 3.0 W headless Wi-Fi; 3.6 W with Ethernet+Wi-Fi+USB+HDMI; 1.7 W powered off | stress 4 cores 8.8 W; worst-case mixed I/O 16.8 W peak |
| geerlingguy/ai-benchmarks | Pi 5 8 GB / 16 GB | n/a | Ollama llama3.2:3b peak 13.9 W / 11.9 W |
| top500-benchmark | Pi 5 8 GB / 16 GB | n/a | HPL 12.7 W / 13.8 W |
| Arm LP "energy per token" (PMIC rail sum, not wall) | Pi 5 2 GB | **1.72 W** | llama.cpp Qwen2.5-0.5B Q4_0 decode, 4 threads: 5.26-5.34 W at 24.2-24.3 t/s = 0.216-0.220 J/token |
| RPi whitepaper, Jun 2026 | Pi 5 | "Minimum power consumption" 4-5 W (this table header differs from the measured idle figures above) | n/a |
| RPi doc | Pi 5 | powered off: about 1-1.4 W by default; about 0.01 W with `POWER_OFF_ON_HALT=1` | n/a |

**Clock/thread sweep** (Arm LP "clock-and-threads", Pi 5 2 GB, Qwen2.5-0.5B Q4_0 decode, five-pass means):

| Cap | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| 1.5 GHz | 21.69 t/s @ 2.83 W | 26.09 t/s @ 4.11 W | 21.98 t/s @ 4.04 W |
| 2.0 GHz | 26.93 t/s @ 3.46 W | 28.43 t/s @ 4.03 W | 23.38 t/s @ 4.29 W |
| 2.4 GHz | 31.94 t/s @ 4.23 W (0.132 J/token) | 31.51 t/s @ 4.82 W | 24.02 t/s @ 5.12 W (0.213 J/token) |

Four threads are the worst setting at every clock: at 2.4 GHz, 61% more energy per token than one thread and 25% slower.

URLs:
- https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/energy-per-token/
- https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/clock-and-threads/
- https://www.jeffgeerling.com/blog/2024/new-2gb-pi-5-has-33-smaller-die-30-idle-power-savings

**Battery example** [derived]: 20,000 mAh × 3.7 V = 74 Wh. At 12 W average that is about 6.2 h before conversion losses. At 8 W it is about 9.2 h.

### 4.3 PSU
- "requires a good quality USB-C power supply capable of delivering 3A at +5V (15W) in order to boot".
- For full peripheral current, "a USB-PD enabled power supply capable of supplying a 5A at +5V (25W)". With it, the downstream USB limit rises to 1.6 A. Otherwise "Raspberry Pi 5 restricts downstream USB devices to 600 mA". The fan shares the USB budget.
- Typical bare-board active consumption: 800 mA.
- `usb_max_current_enable=1` overrides the limit. `PSU_MAX_CURRENT=3000/5000` skips PD negotiation.
- Undervoltage throttling starts below about 4.63 V (whitepaper).
- The official PSU is the 27 W USB-C unit. For a portable device: a USB-PD power bank that offers a 5 V/5 A profile is uncommon. Otherwise, set `usb_max_current_enable` and keep USB devices low-power (for example a USB microphone).

### 4.4 Overclocking and clock scaling
- **Configuration:** `arm_freq=3000` with `over_voltage_delta`. The firmware caps at 3.0 GHz, "reportedly recommended by Broadcom". A test firmware without the cap allowed 3.14 GHz on 1 of 10 boards (Jeff Geerling, Mar 2024). Records reached 3.3-3.4 GHz with Peltier cooling.
- **RPi official test** (Oct 2023): 3.0 GHz (+25% clock) gave GB6 single-core **+17%** (774 → 906) but multi-core only **+2%** (1604 → 1634). RPi suggested "possible memory bandwidth limits".
- **Jeff Geerling** (Mar 2024, Argon THRML): 3.14 GHz (+31% clock) gave +29% single and +19% multi [derived: 967/748, 1793/1507]. He found 3.0 GHz "about 20% more power for 10% speedup" and less efficient than 2.4 GHz.
- **SkatterBencher #77** (Jul 2024):

  | Setting | Result vs stock |
  |---|---|
  | Stock | V3D 960 MHz, core 910 MHz, SDRAM 4267 fixed; Arm core power 5.44 W average, 0.896 V |
  | 2.9 GHz, +25 mV (strategy 1) | AI Benchmark +7.74%, 7-Zip +9.7%, Sysbench 4-thread +20.9%, PassMark Memory +12.8%; 7.58 W, 83.2 °C |
  | 3.0 GHz, 1.10 V | 11.03 W Arm core power; PassMark Memory +17.8%; AI Benchmark unstable |

  The NEON sub-test peaked above 18 W and 15 A on VDD_core.
- **Memory bandwidth vs CPU clock:** the DRAM clock is fixed (SkatterBencher). Single-thread achieved bandwidth rises with core clock: 1-thread decode is 47% faster at 2.4 GHz than at 1.5 GHz. All-core bandwidth-bound work barely moves: 4-thread decode +9% for +60% clock (Arm LP). **Conclusion:** overclocking helps compute-bound stages (encoders, vocoders) by about 10-17% at 2.9-3.0 GHz, at roughly 1.5-2x the core power. It does not help decode.

URLs:
- https://www.jeffgeerling.com/blog/2023/overclocking-and-underclocking-raspberry-pi-5
- https://www.jeffgeerling.com/blog/2024/raspberry-pi-5-can-overclock-314-ghz/
- https://skatterbencher.com/2024/07/18/skatterbencher-77-raspberry-pi-5-overclocked-to-3000-mhz/

---

## 5. VideoCore VII GPU
- **Hardware:**
  - RPi processors doc: "an improved 12-core VideoCore VII GPU", "960 MHz versus 500 MHz on Raspberry Pi 4", "OpenGL ES 3.1, Vulkan 1.3".
  - Product brief (Nov 2026): "800MHz VideoCore VII GPU" and "OpenGL ES 3.1, Vulkan 1.2". The two official documents disagree.
  - SkatterBencher read V3D at 960 MHz stock.
  - Mesa 24.3 (Igalia) exposed and conformed Vulkan 1.3 on Pi 4 and Pi 5. I only saw this in secondary reports (Phoronix, LinuxToday); the Khronos listing was not checked.
- **Theoretical FP32:**
  - py-videocore7 README: "3 slices, 4 QPUs per slice, 4 physical cores per QPU", giving 76.8 GFLOP/s at 800 MHz.
  - RPi/Google article: about 76.8 GFLOPS FP32 and about 0.24 TOPS INT8.
  - [derived] 12 × 4 × 2 × 0.96 GHz = **92.2 GFLOPS** at 960 MHz.
- **Measured:**
  - **QPU integer GEMM peaks at 20.49 GOPS** (INT32) and 21.67 GOPS (packed INT16→INT32). Source: Hadjiyianni et al., "Toward a Small ML Runtime Stack for Raspberry Pi 5 QPUs", arXiv 2606.09905, MLSys 2026 YPS. The same paper's CPU NumPy FP32 attention baseline is 82.35 GOPS, versus 12.7-14.3 on the QPU.
  - The py-videocore7 author stopped work because "there doesn't seem to be any performance to be gained over the CPU", and says it is "challenging enough to just beat a single core of the CPU using the whole GPU".
  - LiteRT GPU delegate: 2.8-3.7x slower than the CPU (section 3.4).
  - llama.cpp Vulkan on the internal GPU: no credible speedup found. In llamafile issue #226, "GPU" runs had silently fallen back to CPU. A Pi 4 VideoCore VI test was slower than the CPU (LlamaPi, Nov 2024).
  - ncnn Vulkan (Phoronix PTS, Apr 2024, NCNN 20230517, Mesa 23.2.1): mobilenet 43.89 ms, shufflenet-v2 3.34 ms, blazeface 1.6 ms. No same-run CPU comparison was available.
  - vkpeak/clpeak measured GFLOPS: **not found**. OpenCL is not provided by Mesa V3D, as far as I could find; not verified.
- **Verdict:** the GPU offers about 92 GFLOPS theoretical FP32 against the CPU's 153.6, shares the same 17 GB/s DRAM, and every measured comparison is slower than the CPU. The only role left for it is display or video work.

URLs:
- https://github.com/Towdo/py-videocore7
- https://arxiv.org/html/2606.09905v1
- https://zhoupingjay.github.io/notes/20241116_llamapi_update_rpi_videocore/
- https://github.com/Mozilla-Ocho/llamafile/issues/226
- https://www.phoronix.com/news/Mesa-24.3-V3DV-Vulkan-1.3 (fetch blocked; known from search snippet)

---

## 6. Device I/O

### 6.1 PCIe and accelerators
- **PCIe link:** an FPC connector "breaks out a PCIe Gen 2.0 ×1 interface", default 5 GT/s. Enable it with `dtparam=pciex1`; it is automatic with HAT+ devices. Gen 3 (8 GT/s) is available via `dtparam=pciex1_gen=3` or raspi-config, but "The Raspberry Pi 5 isn't certified for Gen 3.0 speeds. PCIe Gen 3.0 connections might be unstable." (RPi doc)
- **Usable bandwidth** [derived, per direction, before protocol overhead]:
  - Gen 2 x1: 5 GT/s × 8/10 = 500 MB/s.
  - Gen 3 x1: 8 GT/s × 128/130 = about 985 MB/s.
- **RP1 southbridge:** hangs off the SoC's x4 PCIe; the x1 connector is separate (RPi processors doc).
- **Official AI HATs** (RPi doc):

  | HAT | Accelerator | Rating | Memory | LLM/VLM |
  |---|---|---|---|---|
  | AI HAT+ | Hailo-8L | 13 TOPS | uses Pi RAM | not supported |
  | AI HAT+ | Hailo-8 | 26 TOPS | uses Pi RAM | not supported |
  | **AI HAT+ 2** | Hailo-10H | **40 TOPS INT4** | **own 8 GB on-board** | "LLMs and VLMs up to ~6 billion parameters" |

  Custom models are mentioned for "speech-to-text, translation". No published ASR/MT/TTS latency or power figures were found for any of them.
- **eGPU over PCIe:** works for llama.cpp Vulkan with AMD/Intel/Nvidia cards (Jeff Geerling). It is not portable at 50-400 W.

URL: https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html

### 6.2 Wi-Fi (for the self-hosted network)
- **Spec:** "Dual-band 802.11ac Wi-Fi®", Bluetooth 5.0/BLE (product brief).
- **Chip:** widely reported as Infineon/Cypress CYW43455. I did **not** confirm this from a primary source this session. Infineon's page title confirms only that the CYW43455 is Wi-Fi 5 (802.11ac).
- **Measured throughput, client mode:**
  - Pi 5 pre-release (Jeff Geerling): iperf3 186 Mb/s up, 207 Mb/s down.
  - CNX Pi 5 on a 433.3 Mb/s 5 GHz link: 224-259 Mb/s.
  - Same-family BCM2712 boards: CM5 249/240, Pi 500 268/235, Pi 500+ 258/228 Mb/s.
  - Bidirectional runs collapse badly, for example 2.15 Mb/s up with 206 down on the pre-release Pi 5.
- **AP/hotspot:**
  - Raspberry Pi OS (Bookworm onward) networking is managed by NetworkManager (`nmcli` appears in the docs for client connections).
  - The current RPi configuration doc no longer has a "host a wireless network" section. I searched all 311 k characters.
  - **Maximum associated clients in AP mode: not found.** This is a key open question and should be measured on hardware.
  - Plan for an external USB Wi-Fi 6 adapter or a separate AP if more than about 10-20 listeners are needed. That threshold is my judgement, not a sourced figure.

### 6.3 Audio input
- The Pi 5 spec lists no analogue audio jack. Audio paths are HDMI out, USB audio class devices (2x USB 3.0, 2x USB 2.0), I2S HATs on the 40-pin header, and Bluetooth (product brief connector list).
- For speech capture, a USB microphone or USB audio interface is the lowest-effort choice. Mind the 600 mA USB cap without a 5 A PD supply. I2S MEMS microphone HATs (Raspberry Pi Codec Zero) are the alternative; product specs not fetched this session.

---

## 7. Scaling the x86 proxy (i7-11800H) to the Pi 5

### 7.1 Specifications
**i7-11800H** (Intel ARK):
- 8 cores, 16 threads.
- 4.6 GHz max turbo; 2.3 GHz base at 45 W (1.9 GHz at 35 W).
- 24 MB cache.
- AVX2 and AVX-512.
- DDR4-3200, 2 channels, **51.2 GB/s max memory bandwidth**.
- Launched Q2'21.
- https://www.intel.com/content/www/us/en/products/sku/213803/intel-core-i711800h-processor-24m-cache-up-to-4-60-ghz/specifications.html

Theoretical DRAM bandwidth ratio [derived]: 51.2 / 17.07 = **3.0x** in the laptop's favour. Caveat: the proxy has mixed 8 + 16 GB DIMMs, so part of its address space may run single-channel. Its real bandwidth should be measured rather than assumed. I found no source for that laptop's effective figure.

### 7.2 Same-software comparisons
| Comparison | Pi 5 | x86 | Ratio [derived] | Caveats |
|---|---|---|---|---|
| Moonshine Tiny / Small / Medium Streaming latency (ORT CPU) | 237 / 527 / 802 ms | 69 / 165 / 269 ms ("Linux x86", CPU unspecified) | 3.43x / 3.19x / 2.98x | Pi 5 column predates a build fix |
| faster-whisper Small / Tiny | 10,397 / 5,863 ms | 3,425 / 1,141 ms | 3.04x / 5.14x | same benchmark |
| whisper.cpp small encode, 4 threads | 8,308 ms (Nov 2023, commit 54c978c) | i7-11800H 6,021 ms (WSL2, AVX2, Oct 2022 build); i7-11850H 4,344 ms (Nov 2022) | 1.38x / 1.91x | different whisper.cpp versions. x86 builds predate later ggml optimisations, so these ratios **understate** the x86 lead. Low confidence. |
| Geekbench 6, i7-11800H | n/a | not retrieved (Geekbench Browser and aggregators returned HTTP 403) | n/a | n/a |

URLs:
- https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1292234152 (i7-11800H)
- https://github.com/ggml-org/whisper.cpp/issues/89#issuecomment-1304423767 (i7-11850H)

### 7.3 Projection of proxy measurements [derived, low confidence]
- The proxy measured Nemotron Streaming 0.6B INT4 at 22.5 CPU-s per minute of audio and Parakeet TDT 0.6B v2 int8 at 8.8-11.8 CPU-s/min (4 pinned cores, boost on).
- Applying the 3.0-3.4x same-software ratio:
  - Nemotron: about 67.5-76.5 CPU-s/min, which is **28-32% of the Pi 5's 240 core-seconds per minute**.
  - Parakeet: about 26-40 CPU-s/min, which is 11-17%.
- These are throughput projections only. Per-chunk latency also depends on the thread count per chunk, and on contention with MT/TTS for the shared 11-14 GB/s DRAM.

---

## 8. Hard limits of the hardware [derived]

| Quantity | Absolute bound | Realistically achievable |
|---|---|---|
| DRAM bandwidth | 17.07 GB/s (32-bit × 4267 MT/s) | 11.8-13.8 GB/s |
| INT8 MACs | 614.4 GOPS (4 cores × 2.4 GHz × 2 pipes × 32 ops) | about 216-235 GOPS (llama.cpp Q4_0 prefill) |
| FP16 | 307.2 GFLOPS | about 93 GFLOPS (ggml F16 GEMM, 2023) |
| FP32 | 153.6 GFLOPS | about 36 GFLOPS per core GEMM (94% single-core) |
| Decode step | ≥ bytes-read / 17.07 GB/s, physically | about bytes-read / 11.8 GB/s, i.e. 8.5 ms per 100 MB of weights |
| Thermal | without active cooling, throttles within 30 s; with it, 2.4 GHz is sustainable | n/a |
| Clock headroom | 3.0 GHz without voltage hacks | does not raise the DRAM ceiling |
| GPU | about 92 GFLOPS theoretical | measured slower than the CPU; contributes nothing useful to inference |

Translating 10 languages "simultaneously" means amortising each decoder weight read over 10 streams per step: batch about 10 sits right at the effective ridge point of about 20 ops/byte. Also budget the encoder side, which is compute-bound and scales with threads. The two kinds of work compete for the same 4 cores and the same DRAM.

---

## 9. Open questions (not found / unverified)
1. Cortex-A76 SWOG SDOT throughput (expected 2/cycle by analogy with the A77 SWOG). Verify with a microbenchmark on real hardware. This sets the INT8 peak at 614 or 307 GOPS.
2. All-core STREAM (copy/triad) on a Pi 5 with current firmware (SDRAM_BANKLOW + NUMA) on the 8 GB and 16 GB SKUs. Not found. The only multi-thread data is the Arm llama-roofline sweep on a 2 GB board.
3. Rank and NUMA-node count of the 16 GB package, and whether single-rank 1/2 GB parts reach lower bandwidth.
4. Maximum AP-mode clients for the Pi 5's built-in Wi-Fi (brcmfmac firmware limit), concurrent AP+STA, and multicast behaviour. Wi-Fi chip identity not verified from a primary source.
5. Verified sherpa-onnx/ORT RTF for Parakeet/Nemotron/Zipformer on a Pi 5. Only an unverified snippet exists (Parakeet TDT v2 int8 RTF 0.21).
6. A Geekbench 6 reference for the i7-11800H, and any same-version (whisper.cpp/llama.cpp/ORT) Pi 5 versus Tiger Lake comparison.
7. Measured vkpeak/clpeak for VideoCore VII, and the true current default V3D clock (800 versus 960 MHz; the official documents disagree).
8. Hailo-10H (AI HAT+ 2) results for ASR encoders, MT decoders or TTS, and whether the Gen 2 x1 link limits it.
9. 16 KB versus 4 KB kernel page size: RPi reported +7% JetStream and +14% random memory access with 16 KB pages (staff comment, Oct 2023). Its effect on ORT/llama.cpp was not found.

---

## 10. Source list (all fetched 2026-12-16 unless noted)
- RPi processors doc: https://www.raspberrypi.com/documentation/computers/processors.html
- RPi computer hardware doc (power, PCIe, thermal, fan): https://www.raspberrypi.com/documentation/computers/raspberry-pi.html
- Pi 5 product brief (Nov 2026): https://pip-assets.raspberrypi.com/categories/892-raspberry-pi-5/documents/RP-008348-DS-10-raspberry-pi-5-product-brief.pdf
- RPi thermal whitepaper (Jun 2026): https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-010139-WP-1-Use-case-specific%20thermal%20performance%20of%20Raspberry%20Pi%20SBCs.pdf
- RPi blog, heating and cooling (Oct 2023): https://www.raspberrypi.com/news/heating-and-cooling-raspberry-pi-5/
- RPi blog, benchmarking (Oct 2023): https://www.raspberrypi.com/news/benchmarking-raspberry-pi-5/
- RPi blog, 16 GB (Jan 2025): https://www.raspberrypi.com/news/16gb-raspberry-pi-5-on-sale-now-at-120/
- RPi blog, 2 GB D0 (Aug 2024): https://www.raspberrypi.com/news/2gb-raspberry-pi-5-on-sale-now-at-50/
- RPi AI HAT+ doc: https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html
- RPi/Google LiteRT + Gemma (Aug 2026): https://raspberrypi.com/news/mastering-edge-ai-on-raspberry-pi-with-litert-and-gemma
- RPi forum, SDRAM tweaks (Oct 2024): https://forums.raspberrypi.com/viewtopic.php?t=378276
- Jeff Geerling, SDRAM tuning (Dec 2024): https://www.jeffgeerling.com/blog/2024/raspberry-pi-boosts-pi-5-performance-sdram-tuning/
- Jeff Geerling, D0 2 GB (Aug 2024): https://www.jeffgeerling.com/blog/2024/new-2gb-pi-5-has-33-smaller-die-30-idle-power-savings
- Jeff Geerling, overclock (Oct 2023 / Mar 2024): https://www.jeffgeerling.com/blog/2023/overclocking-and-underclocking-raspberry-pi-5 , https://www.jeffgeerling.com/blog/2024/raspberry-pi-5-can-overclock-314-ghz/
- Jeff Geerling sbc-reviews: https://github.com/geerlingguy/sbc-reviews/issues/21 , /58 , /60 , /81
- Jeff Geerling ai-benchmarks and ollama-benchmark: https://github.com/geerlingguy/ai-benchmarks , https://github.com/geerlingguy/ollama-benchmark/issues/7 , https://github.com/geerlingguy/ollama-benchmark/issues/47
- top500 HPL: https://github.com/geerlingguy/top500-benchmark
- SkatterBencher #77: https://skatterbencher.com/2024/07/18/skatterbencher-77-raspberry-pi-5-overclocked-to-3000-mhz/
- Igalia NUMA patch: https://lkml.iu.edu/2406.3/02295.html ; CNX coverage: https://www.cnx-software.com/2024/06/27/numa-emulation-patch-boosts-geekbench-6-benchmark-results-by-up-to-18-on-raspberry-pi-5-and-other-arm64-platforms/
- CNX Pi 5 review: https://www.cnx-software.com/2023/11/05/raspberry-pi-5-review-raspberry-pi-os-bookworm-benchmarks-power-consumption/
- cpuinfo dump: https://www.t2linux.com/hardware/board/Raspberry/Pi5/
- GCC cores: https://raw.githubusercontent.com/gcc-mirror/gcc/master/gcc/config/aarch64/aarch64-cores.def
- LLVM processors / N1 scheduling model: https://raw.githubusercontent.com/llvm/llvm-project/main/llvm/lib/Target/AArch64/AArch64Processors.td , https://raw.githubusercontent.com/llvm/llvm-project/main/llvm/lib/Target/AArch64/AArch64SchedNeoverseN1.td
- Arm Cortex-A77 SWOG (sibling reference): https://documentation-service.arm.com/static/64adbc3e38511951cb79e6d4
- A76 diagram: https://jia.je/cpu/cortex_a76.html
- Uni-Jena Hall of Fame: https://scalable.uni-jena.de/opt/ce/chapters/hall_of_fame.html
- llama.cpp repack source: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/repack.cpp
- Arm Learning Paths: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/ (measure-bandwidth, threads-and-size, diagnose) ; https://learn.arm.com/learning-paths/cross-platform/rpi5-energy-per-token/ (energy-per-token, clock-and-threads) ; https://learn.arm.com/learning-paths/embedded-and-microcontrollers/raspberry-pi-smart-home/1-overview/
- whisper.cpp bench thread: https://github.com/ggml-org/whisper.cpp/issues/89
- Moonshine docs: https://github.com/moonshine-ai/moonshine/blob/main/docs/moonshine-vs-whisper.md , https://github.com/moonshine-ai/moonshine/blob/main/docs/using/benchmarks.md
- Moonshine v2 paper: https://arxiv.org/html/2602.12241v1 ; Microsoft Nemotron quant paper: https://arxiv.org/html/2604.14493v2
- QPU runtime paper: https://arxiv.org/html/2606.09905v1 ; py-videocore7: https://github.com/Towdo/py-videocore7 ; LlamaPi VideoCore notes: https://zhoupingjay.github.io/notes/20241116_llamapi_update_rpi_videocore/ ; llamafile #226: https://github.com/Mozilla-Ocho/llamafile/issues/226
- Stratosphere LLM-on-Pi-5 notes: https://stratospherelinuxips.readthedocs.io/en/develop/immune/research_rpi_llm_performance.html
- Qwen model cards: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct , https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Intel ARK i7-11800H: https://www.intel.com/content/www/us/en/products/sku/213803/intel-core-i711800h-processor-24m-cache-up-to-4-60-ghz/specifications.html
- OpenBenchmarking CacheBench (cache-inflated, not used): https://mail.openbenchmarking.org/result/2407246-NE-RPI5MEM2149
