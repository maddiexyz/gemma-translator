# arm: the edge_s2st runtime on the Raspberry Pi 5 instruction set (functional only)

Everything below ran in Docker Desktop's QEMU user-mode emulation (qemu-aarch64 10.2.3 on an
i7-11800H host, WSL2 kernel 6.6.87.2) with `QEMU_CPU=cortex-a76`. These are functional results:
does it load, does it run, and does it produce the same output as x86? **No timings.** Wall
times under QEMU say nothing about a Pi 5.

These checks were run for the earlier single-box design, where one Pi ran ASR, MT and every voice
(see HISTORY.md). The results still hold for the hub-and-node design: the hub (Pi 5) runs ASR and
MT, and the nodes, also Cortex-A76 boards (for example the Cubie A7Z), run the voices.

## Verdict

| check | result |
|---|---|
| `edge-s2st:arm64` builds for linux/arm64 from wheels only (`--only-binary=:all:`, `pip check` clean) | PASS. 35 Python packages and 0 missing aarch64 wheels |
| The emulated CPU has the Pi 5 ISA | PASS. Same `Features` line as a Pi 5 except `evtstrm` (a kernel timer feature, not an instruction). MIDR 0x41/0xd0b r4p1 = Cortex-A76 r4p1, the Pi 5 core. No SVE, i8mm, bf16 or SME |
| (a) NLLB int8 MT: 3 FLORES dev sentences x 10 languages | PASS. All 30 outputs produced. **13/30 token-identical to x86, 17 differ.** A same-platform x86 control differs just as much (10/30 identical), so the differences come from dynamic int8 quantization, not from the port. Extra: the engine the hub uses (NLLBMultiORT3; nllb600m-v3t at the time of this check, since replaced by v3k3x, section 5) runs on arm64 in both `.int8` and `.int4`, and on arm64 its int8 output is token-identical to the ORT2 run (30/30) |
| (b) TTS: all 16 PRIMARY/FAST voices, plus the 9 espeak-ng voices | PASS, 25/25. Every voice gives the same sample count as x86. fp32 voices match x86 at SNR 88.7–98.8 dB. int8-decoder MMS voices match at 37.3–44.4 dB, the same as an x86 1e-7 perturbation control. espeak-ng output is bit-identical. In the hub-and-node design the voices run on the node boards (also Cortex-A76 with DotProd), so this check applies to the nodes, not the Pi hub |
| (c) ASR: all 11 models decode one FLEURS clip | PASS, 11/11. **All 11 transcripts are character-identical to x86.** 5 word emission times moved by one or two 80 ms encoder frames, in 3 models |
| (d) What the runtimes detect | ONNX Runtime 1.32.0: vendor "ARM", DotProd yes, i8mm/SVE/SME no, cpuinfo initialised without warnings. By the v1.32.0 source this selects the UDOT/SDOT int8 GEMMs and KleidiAI `neon_dotprod` int4 kernels. Switching QEMU to cortex-a72 (no DotProd) changes the int4 output but leaves the int8 output bit-identical. sherpa-onnx bundles its own ORT 1.28.2, and moonshine-voice its own 1.23.2 |
| Extra: server tests and runtime imports on arm64 | PASS. 16 tests OK, 3 skipped (uvloop is optional). Every module checked imports (`s2st.device`, pipeline, MT, TTS, ASR, `server.*`). The hub and node entry points (`s2st.hub`, `s2st.net`, `sim/node.py`) were added later and are not in this check. libopus 1.5.2 and PortAudio V19.6.0 load |

## 1. The image

`docker/Dockerfile.arm64` contains only the runtime: no torch, transformers, onnx or ctranslate2.
Models are exported and quantized on x86 and only run here.

| item | value |
|---|---|
| base | `python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34` (index), linux/arm64/v8 manifest `sha256:0c62af2243181e03e0725d7e69b09e5509fdf843d7d84d88b53b4617945ab02a` = 3.11.18-slim-trixie (Debian 13.8) |
| result | `edge-s2st:arm64`, image index `sha256:f23afb0656ed0722515da3be14ab01184cb8be4281e3c51a4dd27b337d04b6a9`, arm64 manifest `sha256:7dcb0a3316f084849a1d41d482f5e7dbba2b0cba9bde7518ba58a2c6fa0e1fa1`. Content 203 MB, unpacked 756 MB |
| apt | espeak-ng 1.52.0+dfsg-5, libespeak-ng1, libsndfile1 1.2.2-2+deb13u1, libopus0 1.5.2-2, libportaudio2 19.6.0-1.2+b3, libgomp1 14.2.0-19, openssl 3.5.10-1~deb13u1, procps |
| pip (all aarch64 wheels from PyPI) | onnxruntime 1.32.0, sherpa-onnx 2.0.4 (+ sherpa-onnx-core 2.0.4), sentencepiece 0.2.3, numpy 2.4.6, soundfile 0.14.0, soxr 1.2.0, aiohttp 3.14.5, piper-tts 1.9.2, psutil 7.2.2, moonshine-voice 0.1.6, sounddevice 0.5.6 and their dependencies. Full freeze: `results/arm64_image_versions.txt`. Build log: `results/build.log` |

The versions are pinned to those in `edge-s2st:dev` and `edge-s2st:asr`. A `pip freeze` diff
shows all 35 arm64 packages at the same version as in `edge-s2st:asr`, so the x86 and arm64 runs
differ only in CPU kernels. The x86 reference runs used `edge-s2st:asr`, which is
`edge-s2st:dev` plus moonshine-voice. The same NLLB int8 encoder run in `edge-s2st:dev` was
bit-identical to it (`mt_numerics.py`). The image sets `QEMU_CPU=cortex-a76` as its default (a real
arm64 host ignores it) and records `pip freeze` and the system package versions in
`/opt/edge-s2st/`.

**Missing aarch64 wheels: none.** PyPI was checked on 2026-12-16 for every pinned version, and the
build installs with `--only-binary=:all:`. Not in the image, but they also have cp311 aarch64
wheels: ctranslate2 4.9.3 (only for `s2st/mt_nllb_ct2.py`, unused and since removed) and uvloop 0.24.0
(optional for the server).

**Gap in deploy/pi** (at the time of this check; partly fixed since): `requirements-pi.txt` and
`install.sh` lacked `sounddevice` and apt `libportaudio2`. Both have since been added. They are
needed by `run_alsa` in `s2st/device.py`, which `s2st.hub --input alsa` also uses. `moonshine-voice`
is still absent (only needed for the moonshine-* ASR models). The arm64 image has all three.

## 2. The emulated CPU (`results/arm64-a76/cpu.json`)

| | QEMU `cortex-a76` (this run) | Raspberry Pi 5 (research/pi5_hw.md) |
|---|---|---|
| Features | `fp asimd aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp` | the same + `evtstrm` |
| MIDR | implementer 0x41, part 0xd0b, variant 0x4, revision 1 | identical (Cortex-A76 r4p1) |
| AT_HWCAP / AT_HWCAP2 | 0x119ffb / 0x0; decoded bit names equal the Features line | |

QEMU's default CPU (`max`, used when `QEMU_CPU` is unset) advertises sve, sve2, i8mm, bf16, sme,
sme2 and many more (AT_HWCAP=0x1effffffb, AT_HWCAP2=0xbff47fc77fff). ONNX Runtime would then use
SVE, i8mm and SME2 kernels that a Pi 5 never runs. Section 4 measures how much this changes the
output. **Always run emulated checks with `-e QEMU_CPU=cortex-a76`.** The image sets it by default.

## 3. What ONNX Runtime and sherpa-onnx detect (check d)

ONNX Runtime 1.32.0 (Python wheel, build info `git-commit-id=fab30a4` = tag v1.32.0
fab30a46491a40f5e4c968b80e8a59acbbb91b53):
- **cpuinfo:** `ort.get_ep_devices()` reports CPUExecutionProvider on a CPU device with vendor
  **"ARM"**, vendor_id 5045 = 0x13B5 (`pci_vendor_ids::kArm`). On x86 it reports "Intel", 32902
  = 0x8086.
  - ORT takes the vendor from pytorch/cpuinfo's processor-0 core
    (`CPUIDInfo::VendorInfoInit`, cpuid_info_vendor.cc). So cpuinfo initialised under QEMU and
    parsed implementer 0x41 from QEMU's emulated /proc/cpuinfo. Had it failed, ORT would report
    "unknown" and log a warning.
  - A session created at VERBOSE log level (201 lines) has no warning or error lines, including
    no "Failed to initialize PyTorch cpuinfo library".
  - `CPUIDInfo::ArmLinuxInit` therefore used cpuinfo's feature answers, which come from the same
    HWCAPs as above: DotProd yes; FP16 arithmetic yes; i8mm, SVE, SME and SME2 no.
  - Session creation logs no CPU feature list and no kernel choice, even at VERBOSE. KleidiAI's
    own per-call kernel trace (`KLEIDIAI_KERNEL_LOGGING` in `kleidiai/mlasi_kleidiai.h`) is a
    compile-time switch. Running the INT4 encoder printed no `[KLEIDIAI ...]` line, so the
    switch is off in the wheel.
- **Kernel choice, from the v1.32.0 source** (`onnxruntime/core/mlas/lib/platform.cpp`, ARM64
  block) given those flags:
  - `HasArmNeonDot()` true. U8U8, U8S8 and S8U8 GEMM use `MlasGemmU8X8DispatchUdot`, S8S8 uses
    `MlasGemmS8S8DispatchSdot`, and symmetric QGEMM and ConvSym use the Sdot/Dot dispatches. This
    covers the NLLB int8 `DynamicQuantizeMatMul` / `MatMulIntegerToFloat` and the sherpa int8
    `MatMulInteger` / `ConvInteger`.
  - No i8mm, so none of the SMMLA/UMMLA overrides apply and `ArmNeonIsQuantActivationsUnsigned = true`.
  - No SME, so none of the KleidiAI SGEMM, DynamicQGemm or Conv overrides apply. fp32 GEMM and
    convolution stay on the MLAS NEON kernels.
  - MatMulNBits (the Nemotron INT4: 217 nodes, 4-bit, block 32, accuracy_level 4, all with
    zero points, K ∈ {1024, 4096, 4352}) goes through
    `ArmKleidiAI::MlasQNBitGemmIsSupported`. That uses KleidiAI's asymmetric backend when
    DotProd, i8mm or SME2 is present (`kleidiai/qnbitgemm_kleidiai.cpp`). With DotProd only,
    `kai_ukernel_interface.cpp` picks
    `kai_matmul_clamp_f32_qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod` (GEMM) and
    `..._qsi8d32p1x4_qai4c32p4x4_1x4_neon_dotprod` (GEMV).
- **Compiled in?** A byte-string scan of the aarch64 wheel's `libonnxruntime.so.1.32.0` finds
  both micro-kernel names above (`results/arm64-a76/cpu.json`, `ort_binary_kernel_strings`). So
  the PyPI aarch64 build contains KleidiAI. The x86 wheel has none of them.
- The kernel choice is not visible in any log, so section 4 tests it from outside, by diffing
  outputs across QEMU CPU models.

sherpa-onnx 2.0.4 runs on **its own bundled ONNX Runtime 1.28.2**
(`sherpa_onnx/lib/libonnxruntime.so`, version string read via `OrtGetApiBase()->GetVersionString()`),
not the 1.32.0 wheel. This is true on both arm64 and x86. On arm64 that library contains the KleidiAI symmetric
kernel name `qai8dxp4x4_qsi4c32p4x4_16x4_neon_dotprod` (16 times), but not the asymmetric
`qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod`. With `debug=True`,
sherpa prints model metadata and config only (`/data/arm_check/arm64-a76/sherpa_debug.log`): no
CPU information and no cpuinfo warning. moonshine-voice 0.1.6 bundles ONNX Runtime **1.23.2**
(`moonshine_voice.libs/libonnxruntime-*.so.1`). That library contains none of the strings
"kleidiai", "neon_dotprod", "neon_i8mm" or "sme2".
So the three ORT builds in the arm64 image are 1.32.0, 1.28.2 and 1.23.2, each with its own
kernels.

## 4. Kernel paths under different QEMU CPU models (`results/kernels_compare.json`)

`functional_check.py --checks kernels` saves the raw outputs of three graphs, and they are
compared across emulated CPU models:
- the NLLB `encode.int8` cross K/V (24 arrays);
- the logit of the first NLLB decoder step;
- three 560 ms chunks of the Nemotron INT4 encoder.

The three arm64 runs use the same image, wheels, model files and input. Only `QEMU_CPU` changes:
- `cortex-a72`: ARMv8.0. Features `fp asimd aes pmull sha1 sha2 crc32 cpuid`, so no DotProd and
  no FP16 arithmetic.
- `max`: adds SVE/SVE2, i8mm, bf16 and SME/SME2.

The optimized graphs have identical op histograms in all runs. The "rel RMS" column is the
largest per-array relative RMS difference.

| vs arm64 cortex-a76 | NLLB int8 encoder | NLLB step 0 | Nemotron INT4 encoder (MatMulNBits) |
|---|---|---|---|
| arm64 cortex-a72 (no DotProd) | **bit-identical** | bit-identical | **differs**: rel RMS ≤ 1.82%, corr ≥ 0.99984 |
| arm64 max (SVE, i8mm, SME2) | differs: ≤ 4.79% | logit differs by 0.017, same argmax | differs: ≤ 1.54% |
| x86 (AVX-512 VNNI) | differs: ≤ 4.88% | logit differs by 0.072, same argmax | differs: ≤ 1.73% |

What this shows:
- **int8 GEMM:** A76 uses the UDOT/SDOT dispatch and A72 the plain NEON dispatch. Both are exact
  integer GEMMs, so the outputs are bit-identical. That the A76 run took the DotProd kernels is
  therefore inferred from its HWCAPs and the ORT source, not seen in the output. The float
  kernels on this path also gave identical results on both CPU models.
- **int4 MatMulNBits:** going from A76 to A72 changes the output. So ORT detected the CPU
  features under QEMU and switched kernels on them. In the v1.32.0 source, the only A76 feature
  that this fp32-activation path checks is DotProd. On A76 the source routes these nodes to
  KleidiAI's asymmetric `neon_dotprod` micro-kernels (section 3). Without DotProd,
  `SelectKleidiAIQ4Backend` returns None and the non-KleidiAI path computes the result instead.
- **`max` changes everything.** ORT reports vendor "unknown" (QEMU's `max` has implementer 0x00)
  and goes down SVE/i8mm/SME code paths. Emulating with QEMU's default CPU would test kernels a
  Pi 5 never runs.

## 5. (a) MT, token by token (`results/compare_x86_vs_arm64-a76.json`)

NLLBMultiORT2(`/data/models/nllb600m-v2`, variant `.int8`, threads 4), FLORES-200 dev lines 0–2
into the 10 targets, greedy. Source token ids are identical on both platforms. ORT applies the same
graph fusions on both: the optimized `encode.int8` / `step.int8` graphs have identical op-type
histograms (`results/*/kernels.json`). Notation: `=` means identical token sequence (length);
`@k` means the first different token is k (x86 length / arm64 length).

| sentence | npi | dzo | urd | afr | swh | fra | zsm | mya | sin | vie |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | = (65) | @18 (101/82) | @24 (81/81) | @55 (66/67) | = (70) | @83 (88/85) | @50 (52/53) | @36 (75/77) | @24 (64/55) | = (61) |
| 1 | @13 (58/61) | @7 (100/83) | = (60) | = (64) | @4 (61/59) | @62 (67/65) | @43 (51/50) | @32 (71/43) | @45 (53/52) | = (61) |
| 2 | = (55) | = (51) | = (52) | = (49) | @26 (38/37) | = (45) | = (35) | = (52) | @24 (71/69) | @26 (38/39) |

**13/30 identical, 17/30 different.** Most differences are a single word choice, after which the
two greedy continuations go their own ways. Examples:

| sentence, language | x86 | arm64 |
|---|---|---|
| s0 urd | ...آلہ **کی** ایجاد... | ...آلہ **کے** ایجاد... |
| s0 afr | ...standaard **inkjetdrukker**... een sent **elk**... | ...standaard **inkjetdrukke**... een sent **per stuk**... |
| s0 fra | ...pour environ un centime de centime **de l'un**. | ...pour environ un centime de centime **chacun**. |
| s1 fra | ...ceux des pays **les plus riches**. | ...ceux des pays **riches**. |
| s2 vie | ...và **nổ**, đóng cửa... | ...và **nổ tung**, đóng cửa... |

Two outputs differ more:
- s0 dzo: on arm64 the decoder stopped through `loop_cut` (the repetition guard) at 82 tokens.
  On x86 it ended with `</s>` at 101 tokens.
- s1 mya: arm64 stopped early with `</s>` at 43 tokens and dropped the second clause. x86 gave
  71 tokens.

Per decode step on the common prefix, the |difference| of the winning logit has median 0.092,
p99 0.447 and max 1.15 over 1322 steps.

**Why, and why this is not a porting bug** (`mt_numerics.py`, `results/mt_numerics.json`, x86 only):
- The int8 encoder quantizes every activation tensor dynamically, per tensor, to uint8. A
  float32 rounding-level change upstream either is absorbed or moves one value across a uint8
  rounding boundary. A flip then propagates through 12 re-quantized layers.
- In every comparison below, the encoder outputs (24 cross K/V arrays per sentence) were either
  ≤ 2.5e-7 apart (relative RMS: no flip) or 3.0–3.7% apart (a flip). Nothing fell in between.
- **Control 1 (same x86, same graph and weights, `ORT_ENABLE_BASIC` instead of `ALL`):** the only
  change is float operation order. Encoder outputs differ by 3.63%, 3.17% and 2.5e-7 for
  sentences 0, 1 and 2. Translation: **10/30 token-identical** to x86 ALL
  (`results/x86-basic/mt.json`). Logit |difference| has median 0.088 and max 1.06.
- **Control 2 (same x86 session, inputs multiplied by 1 + 1e-7·N(0,1)):** 3.63%, 3.17% and
  bit-identical for sentences 0, 1 and 2.
- x86 vs arm64: 3.72%, 3.67% and 3.03% (corr ≥ 0.99931). arm64 vs x86 BASIC: 11/30
  token-identical.
- **Distance to the fp32 encoder** (the numerical reference): x86 int8 3.92%, arm64 int8 3.92%.
  The port is not less accurate. The int8 graph is only defined to within its own quantization
  noise, and different kernels pick a different point inside it.
- Thread count makes no difference: x86 at 2 threads is bit-identical to x86 at 4.

Consequence for the project: int8 NLLB output cannot be token-identical across x86 and the Pi.
Even on one machine, a change of ORT fusion level breaks it. Quality has to be compared
statistically (chrF over many sentences), not token by token. Repetition-guard stops and early
`</s>` stops happen in individual sentences on either platform.

**Update, 2026-12-17: the shipped default is now `nllb600m-v3k3x`**: 67,796-token near-miss vocabulary
plus per-segment source-copy rows, an extra `xw` step input and a Concat. It was packaged as
`/data/models/nllb` for the single-box `deploy/pi/pi5_config.json` of the time; the hub configs
(`sim/hub_pi5.json`, `deploy/pi/pi5_config.json`) now load `/data/models/nllb600m-v3k3x`. It was checked the same way, int8 only:
`results/*/mt_ort3_nllb600m-v3k3x_int8.json` and
`results/compare_x86_vs_arm64-a76_mt_ort3_nllb600m-v3k3x_int8.json`.
- Run on arm64-a76: all 30 outputs produced, the `xw` path works, and source ids are identical.
- 13/30 token-identical to x86, the same as v3t below.
- Best-logit abs diff on the common prefix: median 0.098, max 0.79.
- Log: `logs/arm_ort3_v3k3x.log`.

**The MT engine before that change** (`NLLBMultiORT3` from `s2st/device.py` `factories()`, which
the hub also uses; `deploy/pi/pi5_config.json` → `nllb600m-v3t` at the time) was checked the same way. It uses the format-3
step graph with fused MultiHeadAttention and a 39,075-token output set. The encoder graph is the
same as v2. Runs: `--mt-engine ort3 --mt-dir /data/models/nllb600m-v3t`, results
`results/*/mt_ort3_nllb600m-v3t_int{8,4}.json` and `results/compare_x86_vs_arm64-a76_mt_ort3_*.json`.

| run (3 sentences x 10 languages) | token-identical |
|---|---|
| v3t `.int8`: x86 vs arm64 | 13/30 |
| v3t `.int4` (MatMulNBits, 4-bit symmetric, block 32, accuracy_level 4): x86 vs arm64 | 8/30 |
| arm64: ort2 v2 `.int8` vs ort3 v3t `.int8` | **30/30** |
| x86: ort2 v2 `.int8` vs ort3 v3t `.int8` | 15/30 |
| arm64: v3t `.int8` vs `.int4` | 1/30 (different quantization) |

- Both v3t variants run on arm64. All 73 MatMulNBits nodes of the int4 step graph are symmetric
  (no zero points; K divisible by 32). By the v1.32.0 source (section 3) they therefore take
  KleidiAI's symmetric backend on A76:
  - `qai8dxp4x4_qsi4c32p4x4_16x4_neon_dotprod` for the multi-language batch;
  - `qai8dxp1x4_qsi4c32p4x4_1x4_neon_dotprod` once a single row is left (M=1).

  That is a different path from the asymmetric Nemotron INT4.
- On arm64 the fused-attention v3t graph reproduces the v2 graph token for token. On x86 the two
  graphs agree on only half the outputs.
- Stopped by the repetition guard (`loop`) instead of `</s>`:
  - x86: v2 int8 none; v3t int8 s0 dzo; v3t int4 s0 dzo and s0 sin.
  - arm64: v2 int8 s0 dzo; v3t int8 s0 dzo; v3t int4 s0 sin and s2 sin.

## 6. (b) TTS (`results/arm64-a76/tts.json`, `results/compare_x86_vs_arm64-a76.json`)

Text: the cached x86 NLLB translation of "Good morning, and welcome to the conference."
(`/data/tts_samples/translations.json`), so both platforms get identical input. Voice(lang,
voice=..., threads=4), seed 0, `synth()`. Columns: duration on arm64, whether the sample count
equals x86, correlation and SNR against the x86 WAV, and the max |difference| in int16 LSB.

| voice | table | arm64 | s | same length | corr vs x86 | SNR dB | max diff |
|---|---|---|---|---|---|---|---|
| piper:ne_NP-chitwan-medium | primary | OK | 2.322 | yes | 0.9999999999 | 98.84 | 1 |
| mms:dzo | primary | OK | 3.568 | yes | 0.9999999996 | 90.62 | 2 |
| piper:ur_PK-fasih-medium | primary/fast | OK | 2.148 | yes | 0.9999999999 | 96.19 | 1 |
| piper:af_ZA-google-medium | primary/fast | OK | 2.763 | yes | 0.9999999998 | 94.42 | 1 |
| piper:sw_CD-lanfrica-medium | primary/fast | OK | 3.204 | yes | 0.9999999996 | 91.00 | 4 |
| piper:fr_FR-siwis-medium | primary | OK | 2.670 | yes | 0.9999999999 | 95.82 | 1 |
| mms:zlm | primary | OK | 3.456 | yes | 0.9999999996 | 91.06 | 1 |
| mms:mya | primary | OK | 4.272 | yes | 0.9999999993 | 88.68 | 3 |
| piper:si_LK-google-medium | primary/fast | OK | 3.657 | yes | 0.9999999999 | 96.37 | 1 |
| piper:vi_VN-vais1000-medium | primary | OK | 1.881 | yes | 0.9999999996 | 91.20 | 2 |
| piper:ne_NP-google-x_low | fast | OK | 2.176 | yes | 0.9999999998 | 93.90 | 1 |
| mms:dzo-int8dec | fast | OK | 3.568 | yes | 0.9999817945 | 44.39 | 537 |
| piper:fr_FR-siwis-low | fast | OK | 2.432 | yes | 0.9999999998 | 93.16 | 1 |
| mms:zlm-int8dec | fast | OK | 3.456 | yes | 0.9999156836 | 37.73 | 1128 |
| mms:mya-int8dec | fast | OK | 4.272 | yes | 0.9999073274 | 37.31 | 783 |
| piper:vi_VN-25hours_single-low | fast | OK | 2.576 | yes | 0.9999999997 | 92.13 | 1 |
| espeak:ne, ur, af, sw, fr-fr, ms, my, si, vi | espeak (extra) | 9/9 OK | 2.14–4.20 | yes | 1.0 | bit-identical | 0 |

- Same sample count everywhere means the duration predictors made the same decisions on both
  platforms.
- MMS dzo and mya split Latin-script runs out to espeak-ng English. The text used here has none,
  so that path was not exercised.
- Missing-symbol counts are the same as on x86 and come from the voices themselves (tts/NOTES.md):
  ʰ for ne x_low, the nasal mark for fr low, tone digits for vi 25hours, and MMS punctuation.
- **int8 HiFi-GAN control** (`mt_numerics.py --tts`, `results/tts_numerics.json`): on x86, multiply
  the latent z by 1 + 1e-7·N(0,1) before the int8 decoder.
  - dzo-int8dec: 44.39 dB (arm64 vs x86: 44.39 dB)
  - zlm-int8dec: 37.68 dB (37.73)
  - mya-int8dec: bit-identical, because the perturbation was absorbed (37.31)
  - fp32 decoders under the same perturbation: 103.6 and 104.5 dB

  So the int8-decoder differences are the same dynamic-quantization effect as in MT.

## 7. (c) ASR (`results/arm64-a76/asr.json`)

Clip: FLEURS en_us test `17824557748066874904.wav` (11.9 s, peak 0.80). On x86 every model had 0–1
word errors on it in the sanity run. Reference: "Remember that even though music on the main
stages may have finished, there may be sections of the festival that will keep playing music
until late into the night." (29 words).

Feeding is as in bench/asr_eval.py (since removed): 0.5 s zeros, then the clip, then 1.0 s zeros, in 100 ms
pieces, then `finish()`. `StreamingASR(name, threads=4)`, no AGC. Each model ran in its own
process.

| model | runtime | arm64 | word errors vs ref (x86 / arm64) | text identical to x86 | word times identical | partials (x86 / arm64) |
|---|---|---|---|---|---|---|
| nemotron-560 | sherpa (ORT 1.28.2) | OK | 0 / 0 | yes | yes | 16 / 16 |
| nemotron-160 | sherpa | OK | 0 / 0 | yes | 3 of 29 words shifted | 33 / 32 |
| parakeet-unified-560 | sherpa | OK | 0 / 0 | yes | yes | 29 / 29 |
| parakeet-unified-240 | sherpa | OK | 1 / 1 | yes | 1 of 29 shifted | 37 / 38 |
| fastconformer-80 | sherpa | OK | 0 / 0 | yes | yes | 34 / 34 |
| fastconformer-480 | sherpa | OK | 0 / 0 | yes | yes | 18 / 18 |
| fastconformer-ctc-80 | sherpa | OK | 0 / 0 | yes | yes | 40 / 40 |
| zipformer-20m | sherpa | OK | 1 / 1 | yes | yes | 26 / 26 |
| moonshine-tiny | moonshine-voice (ORT 1.23.2) | OK | 0 / 0 | yes | n/a (no word times) | 19 / 18 |
| moonshine-small | moonshine-voice | OK | 0 / 0 | yes | n/a | 19 / 19 |
| nemotron-int4 | ORT 1.32.0 MatMulNBits | OK | 0 / 0 | yes | 1 of 30 shifted | 16 / 16 |

**11/11 OK. All 11 final transcripts are character-identical to x86.** Texts on arm64:

- nemotron-560 / nemotron-160: "Remember that even though music on the main stages may have
  finished There may be sections of the festival that will keep playing music until late into
  the night"
- parakeet-unified-560: the same words, with "there" in lower case.
- parakeet-unified-240: "...on the main stage may have finished there may be...". The one
  error ("stage") is the same on x86.
- fastconformer-80 / -480 / -ctc-80: lower case, no punctuation, all 29 words correct.
- zipformer-20m: "ER THAT EVEN THOUGH ... INTO THE NIGHT". It drops "Remember", as on x86;
  asr/NOTES.md describes this first-word loss.
- moonshine-tiny / -small: "Remember that even though music on the main stages may have
  finished, There may be sections of the festival that will keep playing music until late into
  the night."
- nemotron-int4: "Remember that even though music on the main stages may have finished , there
  may be sections of the festival that will keep playing music until late into the night"

What differs is timing on the audio clock, not wall time:
- 5 word emission times moved by one or two encoder frames: nemotron-160 "even" −80 ms, "will"
  −160 ms, "keep" +80 ms; parakeet-unified-240 "have" +80 ms; nemotron-int4 "finished" −80 ms.
- Partial counts differ by one in three models.
- Final events come at the same audio times on both platforms.

This is the same int8/int4 numerics effect as in MT, at a level that changes when a token is
emitted but not which token.

No ORT warnings or errors appeared in any of the arm64 runs, including those through
moonshine-voice's bundled ORT 1.23.2 and sherpa's 1.28.2 (`results/run_a76.log`). The one
exception is expected: ORT's "Serializing optimized model ... NchwcTransformer" notice when the
kernels check saves optimized graphs to count their op types.

### Extra: server tests and runtime imports on arm64 (`results/server_tests_arm64.log`)

In edge-s2st:arm64 with QEMU_CPU=cortex-a76, every runtime module of the time imports (the hub and
node entry points `s2st.hub`, `s2st.net` and `sim/node.py` came later and are not in this list):
`s2st.device`, `s2st.pipeline`, `s2st.mt_nllb_ort2`, `s2st.mt_nllb_ort3`, `s2st.tts`,
`s2st.asr`, `s2st.segmenter`, `s2st.postproc`, `server`, `server.demo_publisher`,
`server.codecs` and `sounddevice`. Versions found:
- libopus through ctypes: "libopus 1.5.2"
- PortAudio: "PortAudio V19.6.0-devel, revision 396fe4b6..."

`python -m unittest server.tests.test_units server.tests.test_integration` ran 19 tests:
- **16 OK**, covering mu-law vs audioop, the Opus round trip, frame alignment across codecs,
  protocol headers, HTTP routes, captive portal, and the `BroadcastServer` publisher API as the
  earlier single-box pipeline drove it (the demo web pages now use the same server). The hub's
  multicast transport (`s2st.net`) is not tested here.
- 3 skipped, because uvloop is optional and not installed.

## 8. Rebuild and rerun

```bash
# Git Bash, repo root. Build (about 6 min under QEMU, pip wheels only):
docker buildx build --platform linux/arm64 -f edge_s2st/docker/Dockerfile.arm64 -t edge-s2st:arm64 --load edge_s2st/docker
# All functional checks (each step is one container, --cpus=6 --memory=6g, named es2-arm-*):
edge_s2st/arm/run_checks.sh x86       # reference on x86 (edge-s2st:asr)
edge_s2st/arm/run_checks.sh a76       # arm64, QEMU_CPU=cortex-a76: cpu, mt, tts, kernels, asr (11 models, one process each)
edge_s2st/arm/run_checks.sh a72       # arm64, QEMU_CPU=cortex-a72: cpu, kernels (no DotProd)
edge_s2st/arm/run_checks.sh max       # arm64, QEMU_CPU=max: cpu, kernels (SVE/i8mm/SME2)
edge_s2st/arm/run_checks.sh ort3      # the hub's MT engine as of this check (NLLBMultiORT3, nllb600m-v3t .int8/.int4) on x86 and arm64-a76
edge_s2st/arm/run_checks.sh server    # arm64-a76: runtime imports + server unit/integration tests
edge_s2st/arm/run_checks.sh controls  # x86: int8 sensitivity controls (mt_numerics.py, ORT_ENABLE_BASIC MT run)
edge_s2st/arm/run_checks.sh compare   # arm/compare.py diffs -> results/compare_*.json, results/kernels_compare.json
# (run_checks.sh all = every step above in order, one container at a time)
# Single check / model:
MSYS_NO_PATHCONV=1 docker run --rm --platform linux/arm64 -e QEMU_CPU=cortex-a76 --cpus=6 --memory=6g \
  -v edge-s2st:/data -v gemma-data:/gd:ro -v "D:/gemma-translator/edge_s2st:/work" -w /work edge-s2st:arm64 \
  python arm/functional_check.py --tag arm64-a76 --checks asr --asr-models nemotron-560
# The hub's MT engine as of this check (NLLBMultiORT3 + nllb600m-v3t), same container options, tag x86 or arm64-a76:
#   python arm/functional_check.py --tag arm64-a76 --checks mt --mt-engine ort3 --mt-dir /data/models/nllb600m-v3t --mt-variant .int8   (or .int4)
#   python arm/compare.py --a x86 --b arm64-a76 --mt-name mt_ort3_nllb600m-v3t_int8 --checks mt
# Server tests + runtime imports on arm64 (no volumes needed):
#   docker run --rm --platform linux/arm64 -e QEMU_CPU=cortex-a76 -v "D:/gemma-translator/edge_s2st:/work" -w /work edge-s2st:arm64 \
#     python -m unittest server.tests.test_units server.tests.test_integration
# Controls (x86, edge-s2st:dev): python arm/mt_numerics.py ; python arm/mt_numerics.py --tts ;
#   python arm/functional_check.py --tag x86-basic --checks mt --mt-opt-level basic
```

Files: `functional_check.py` (checks), `compare.py` (diffs), `mt_numerics.py` (int8 sensitivity
controls), `run_checks.sh` (docker commands), `results/` (JSON, logs). Raw arrays, WAVs and
verbose logs are in `/data/arm_check/<tag>/` on the edge-s2st volume.

## 9. Problems and caveats

- **No performance numbers.** QEMU's TCG translates every NEON/SDOT instruction, so its wall
  times have nothing to do with a Pi 5. Kernel selection, by contrast, is the same as on a Pi
  (same HWCAPs, same MIDR, cpuinfo works).
- **Dynamic int8 is not bit-reproducible across machines, or even across ORT fusion levels on one
  machine.** NLLB int8 encoder outputs move by 3–3.7% RMS (as large as int8's own error against
  fp32), and greedy decoding then changes words. MMS int8 HiFi-GAN decoders give 37–44 dB SNR
  against each other. Measure quality statistically on many sentences, not by matching x86
  tokens. Single sentences can end differently: loop guard on one platform, early `</s>` on the
  other.
- **Three different ONNX Runtime builds in the one arm64 image** (hub and nodes use the same image):
  - 1.32.0 (Python wheel: MT on the hub, the voices on the nodes, and the optional nemotron-int4 ASR model)
  - 1.28.2 (inside sherpa-onnx 2.0.4: every sherpa ASR model, and the pipeline's Silero VAD,
    which `s2st/pipeline.py` loads through `sherpa_onnx.VoiceActivityDetector`; both on the hub)
  - 1.23.2 (inside moonshine-voice 0.1.6; only for the moonshine-* ASR models)

  Each picks its kernels independently. Each is configured through its own interface:
  - 1.32.0: `onnxruntime.SessionOptions`.
  - 1.28.2: sherpa's `num_threads` plus the `cpu:<file>` provider string that `s2st/asr.py` uses
    for `SessionConfig` entries.
  - 1.23.2: moonshine exposes only a single-thread switch.
- **QEMU shows 16 processors** (the host's) in /proc/cpuinfo and in the scheduler affinity mask;
  a Pi 5 has 4. `--cpus=6` is only a CFS quota.
  Anything that sizes thread pools from the CPU count would get 16 here and 4 on the Pi. Examples:
  ORT with `intra_op_num_threads=0`, and moonshine with threads≠1, which uses ORT's default.
  The checks set threads explicitly (4), except for moonshine.
- `evtstrm` is missing under QEMU. It is the kernel's timer event stream, not an instruction-set
  feature, and no kernel selection reads it.
- **Not covered here:**
  - real Pi 5 or node hardware;
  - ALSA capture through sounddevice: the module imports and loads PortAudio, but there is no
    microphone in the container;
  - the end-to-end hub (`s2st.hub`) and node (`sim/node.py`) on arm64;
  - multicast over real Wi-Fi, and the hotspot.
- **deploy/pi gap** (section 1): `moonshine-voice` is still missing from the Pi installer
  (`sounddevice` and `libportaudio2` have since been added).
