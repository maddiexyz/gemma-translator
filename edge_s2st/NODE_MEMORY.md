# Node memory-cap test: can one language's voice run on a small board?

Date: 2026-12-17/18. Branch `edge-s2st`, uncommitted.
Question: in the hub-and-node design, each node loads one language's voice. How much memory does that need, and does it fit a Zero 2 W (about 380 MB usable), a 1 GB board (about 600 MB) or a 2 GB board (about 1.4 GB)? The usable-memory figures are the brief's assumptions for what is left after the operating system. They were not measured.

**Labels.** [M] means measured on the x86 PC in this test. [P] means projected. [D] means derived arithmetic.

**This PC is faster than any candidate node.** The PC is an i7-11800H with boost on, not clock-matched. One of its cores is projected to be 2.36–3.88× faster than a Pi 5 core (HISTORY.md, from the earlier single-box study). It is roughly 23–37× faster than a Zero 2 W core [P]. Every time and RTF below is therefore a best case for a node. Memory is x86 memory. On arm64 it should be similar but not identical, and it was not measured. Measuring under QEMU would inflate resident memory, so that was not attempted.

## Answer

1. **Streaming is mandatory below 1.4 GB.**
   - At the 380 MB cap, all 13 voices failed to synthesize the 59-word sentence in one pass. The kernel's out-of-memory killer stopped every run, on both 1 and 2 cores [M].
   - Streamed synthesis (the encoder over the whole utterance, then the decoder in small windows) passed for every voice at every cap [M].
   - Short clauses passed in both modes at every cap [M].
2. **Streaming cut peak memory by 50–69%.** On the long sentence, the peak fell from 489–732 MB to 212–357 MB [M].
   - Urdu is the outlier at 357 MB. It has the longest phoneme sequence (1,041 ids).
   - Every other voice peaked at 258 MB or less [M].
3. **Streaming with the current 32-frame windows is slow.**
   - It costs 1.37–1.45× the whole-utterance time for Piper and 1.63–1.89× for MMS [M].
   - 128-frame windows bring this down to 1.02–1.03× for Piper and 1.11–1.19× for MMS [M].
   - Peak memory stays at or below 294 MB for the five voices tested this way, except Urdu, which reaches 389 MB on the long sentence [M].
4. **The rest of the node is small** [M]:
   - a separate receiver plus curses UI process: 13.8 MB;
   - the same code inside the voice process: +0.9 MB;
   - `aplay`: 2.9 MB.
5. **A 1 GB board has enough memory for the whole node.**
   - The worst case measured is about 374 MB: Urdu's 59-word sentence streamed (357 MB), plus the receiver/UI (13.8 MB) and `aplay` (2.9 MB).
   - That is inside a 600 MB budget, with about 225 MB of headroom [M + D].
   - The OS figure inside that budget is the brief's assumption, not a measurement.
6. **On a Zero 2 W, memory is tight but workable; speed is not.**
   - Memory: clause-length text fits with about 110 MB to spare [M + D]. Long Urdu text with large windows does not fit.
   - Speed: this test does not change the earlier verdict. Even the best streamed configuration is projected at 1.1–1.8× real time for Piper medium on all four Zero 2 W cores [P]. A node must stay below 0.76–1.02, depending on language.
7. **Swap rescued every killed run**, at a 1.0–2.3× slowdown [M]. That swap was the PC's fast virtual disk. A Pi's SD card would be much slower, but this was not measured. Don't rely on swap.

## What was run

- **Harness:**
  - `bench/node_mem.py` (worker + sweep), `bench/run_node_mem.sh` (driver), `bench/node_mem_report.py` (tables);
  - raw records: `results/node/runs.jsonl` (370 runs); tables: `results/node/summary.md`, `results/node/summary.json`.
- **Voices (13):**
  - the 10 primary voices: Piper medium for ne, ur, af, sw, fr, si and vi; MMS fp32 for dz, ms and my;
  - the 3 MMS voices with an int8 decoder.
- **Texts** (`results/node/node_texts.json`):
  - English source: a single 59-word sentence and an 8-word clause, plus a 6-word warm-up clause;
  - translated with the shipped NLLB model (v3k3x int8) and post-processed;
  - every translation stayed one sentence: 304–395 characters for the long one, 15.7–31.4 s of speech [M].
  - The hub's segmenter currently caps segments at 24 words (`seg_max_words` in `sim/hub_pi5.json`), so the long sentence is worse than anything the hub would send today.
- **Modes:**
  - *whole*: the voice synthesizes the full text in one call;
  - *streamed*: the node's streaming path (`backend.chunks`, as called by `sim/node.py`), here with fixed 32-frame decoder windows and 16 frames of overlap (one frame is 256 samples). The window test also ran 64 and 128 frames.
- **One fresh process per run, in four steps:**
  1. Import the code (30.4–30.9 MB resident).
  2. Load the voice (load peak 139–198 MB).
  3. Warm up on a different short clause in the same mode, then measure steady memory.
  4. Synthesize the test text once, timed. Record peak memory (the process high-water mark), RTF and first-audio time.
- **Monitoring:** the parent process samples the worker's resident and swapped memory, and the container's memory and swap counters, every 10 ms. It reads kills from the cgroup's `memory.events`.
- **Caps:** `docker --memory` at 380, 600 and 1400 MB, with swap off (`--memory-swap` equal to the cap). Killed runs were re-run with 1024 MB of swap allowed.
- **Cores:** pinned to 1 core (CPU 0), then 2 physical cores (CPUs 0 and 2), with matching thread counts.
- **Memory doesn't depend on core count:** 1-core and 2-core peaks agree within 2.2 MB for every voice [M].

## Memory per voice (MB) [M]

Cap 1400 MB, 1 core. Steady is the resident size after loading and warm-up, using the streamed run's value; whole-mode warm-up keeps more allocator memory (175–267 MB).

| Voice | Lang | Steady | Peak, long whole | Peak, long streamed | Peak, short whole | Peak, short streamed |
|---|---|---|---|---|---|---|
| Piper ne chitwan-medium | ne | 178 | 570 | 252 | 203 | 178 |
| MMS dzo fp32 | dz | 221 | 676 | 258 | 274 | 223 |
| Piper ur fasih-medium | ur | 202 | 718 | **357** | 230 | 203 |
| Piper af google-medium | af | 191 | 557 | 225 | 243 | 192 |
| Piper sw lanfrica-medium | sw | 178 | 585 | 216 | 237 | 179 |
| Piper fr siwis-medium | fr | 178 | 541 | 212 | 232 | 179 |
| MMS zlm fp32 | ms | 219 | 561 | 254 | 255 | 222 |
| MMS mya fp32 | my | 221 | **732** | 248 | 277 | 223 |
| Piper si google-medium | si | 191 | 656 | 231 | 246 | 192 |
| Piper vi vais1000-medium | vi | 178 | 489 | 213 | 198 | 178 |
| MMS dzo, int8 decoder | dz | 187 | 632 | 224 | 246 | 188 |
| MMS zlm, int8 decoder | ms | 186 | 598 | 220 | 246 | 185 |
| MMS mya, int8 decoder | my | 187 | 684 | 214 | 247 | 189 |

## Which runs were killed (swap off, same result on 1 and 2 cores) [M]

| Cap | Long sentence, whole | Long sentence, streamed | Short clause, both modes |
|---|---|---|---|
| 380 MB | **killed: all 13 voices** | all passed | all passed |
| 600 MB | **killed: dz, ur, my, si, and dz/my with the int8 decoder** (6 of 13); passed: ne, af, sw, fr, ms, vi, ms with the int8 decoder | all passed | all passed |
| 1400 MB | all passed | all passed | all passed |

No run swapped while swap was off: the sampled swap was 0.0 MB in all 312 runs [M].

## Speed: RTF and first-audio time [M, PC, cap 1400 MB, 32-frame windows]

RTF is synthesis time divided by audio length. First audio is the time until the first playable audio exists; in whole mode that is the full synthesis time.

| Voices | Cores | RTF, long whole | RTF, long streamed | First audio, long whole | First audio, long streamed | First audio, short streamed |
|---|---|---|---|---|---|---|
| Piper medium (7) | 1 | 0.165–0.188 | 0.237–0.263 | 2.47–3.98 s | 0.97–1.40 s | 0.16–0.20 s |
| Piper medium (7) | 2 | 0.096–0.112 | 0.130–0.151 | 1.53–2.25 s | 0.53–0.87 s | 0.11–0.13 s |
| MMS fp32 (3) | 1 | 0.784–0.791 | 1.473–1.493 | 17.5–24.7 s | 1.35–1.53 s | 0.64–0.65 s |
| MMS fp32 (3) | 2 | 0.421–0.433 | 0.753–0.754 | 9.3–13.6 s | 0.74–0.84 s | 0.35–0.36 s |
| MMS, int8 decoder (3) | 1 | 0.627–0.642 | 1.049–1.062 | 14.2–20.0 s | 1.15–1.37 s | 0.49 s |
| MMS, int8 decoder (3) | 2 | 0.382–0.393 | 0.599–0.602 | 8.7–12.0 s | 0.69–0.77 s | 0.30 s |

- Streamed runs ran at the same speed under every cap: RTF varied by 0.06 or less between 380, 600 and 1400 MB [M].
- With 32-frame windows, even the PC can't stream MMS in real time on 1 core (RTF 1.47) [M].

### Decoder window size [M, 1 core, 380 MB cap, overlap 16]

Each cell is RTF / peak MB / first audio in seconds.

| Voice | Text | 32 frames | 64 frames | 128 frames | Whole (1400 MB cap) |
|---|---|---|---|---|---|
| MMS dzo fp32 | long | 1.441 / 259 / 1.45 | 1.111 / 281 / 1.84 | 0.936 / 294 / 2.61 | 0.784 / 676 / 21.08 |
| MMS dzo fp32 | short | 1.400 / 222 / 0.64 | 1.046 / 246 / 1.03 | 0.851 / 252 / 1.78 | 0.751 / 274 / 2.82 |
| MMS mya fp32 | long | 1.442 / 247 / 1.42 | 1.104 / 271 / 1.80 | 0.928 / 283 / 2.56 | 0.789 / 732 / 24.74 |
| MMS mya, int8 decoder | long | 1.048 / 214 / 1.25 | 0.823 / 236 / 1.57 | 0.707 / 248 / 2.15 | 0.636 / 684 / 19.95 |
| Piper ur fasih-medium | long | 0.248 / 357 / 1.32 | 0.211 / 378 / 1.46 | 0.191 / **389** / 1.55 | 0.185 / 718 / 3.61 |
| Piper ne chitwan-medium | long | 0.250 / 252 / 1.15 | 0.219 / 273 / 1.28 | 0.191 / 285 / 1.30 | 0.188 / 570 / 2.95 |

- **Why small windows are slow.** Each window decodes 16 extra frames of overlap on each side, so 32-frame windows do about twice the decoder work. The MMS decoder is 96% of that voice's compute (`tts/compute.json`), so it suffers most.
- **The trade-off.** Larger windows run faster and use a little more memory, but the first audio arrives later.
- **Not tested yet:** a small first window followed by 128-frame windows. The code already supports this (`first_chunk`), and it should keep the early first audio together with the lower cost.
- **About Urdu's 389 MB.** It is a process high-water mark and was not killed, although it exceeds the 380 MB cap. Resident memory includes shared library pages that the cgroup doesn't charge in full. Treat the peaks as ±10–20 MB against a cap.

## Swap rescue of the killed runs [M]

All 38 killed runs completed with 1024 MB of swap allowed.

| Cap | Swap used | Slowdown vs the 1400 MB run |
|---|---|---|
| 380 MB | 74–318 MB | 1.0–1.4× for most voices; 1.8–2.3× for Burmese (fp32 and int8) and Sinhala |
| 600 MB | 0–99 MB | 0.99–1.14× |

That swap was a virtual disk on the PC's NVMe drive. An SD card or USB stick on a Pi would be slower; how much slower was not measured. Swap is not a plan.

## Rest of the node (`bench/node_rest_mem.py`, `results/node/rest_mem.json`) [M, x86]

| Part | Resident memory |
|---|---|
| Python 3.11 interpreter, bare | 12.4 MB |
| Separate receiver + curses UI process: UDP socket joined to one multicast group, JSON, sequence/dedup table, status screen, receiving 300-byte messages at 10 Hz | 13.8 MB |
| The same receiver + UI inside the voice process | +0.9 MB |
| ALSA output: `aplay` fed 22.05 kHz 16-bit mono PCM through a pipe in 100 ms chunks, to the `null` device | 2.9 MB |

Not measured:
- the operating system (kernel, systemd, wpa_supplicant, journald);
- the GPU memory split;
- a display driver;
- the sound card driver's buffer (small and fixed);
- PipeWire, PulseAudio or BlueALSA, which Bluetooth output would later need.

## Whole-node memory budget [M for the parts, D for the sums; OS overhead is the brief's assumption]

Parts used: worst streamed voice peak, plus the separate receiver/UI (13.8 MB) and `aplay` (2.9 MB).

| Board (usable memory) | Worst case, 32-frame windows | Clause-length text (≤ 8 words, any voice, any window) | Whole-sentence mode | Verdict |
|---|---|---|---|---|
| Zero 2 W (380 MB) | 374 MB (Urdu, 59 words): **6 MB margin**. Other voices ≤ 275 MB | ≤ 270 MB: **about 110 MB margin** | Long sentences killed for every voice | Fits only if streamed and text is capped near clause length. Speed is the blocker (below). |
| 1 GB board (600 MB) | 374 MB: **about 225 MB margin** | ≤ 270 MB | Long sentences killed for 6 of 13 voices; clauses fit (≤ 294 MB) | **Enough for the whole node**, with streaming or clause-length text. |
| 2 GB board (1.4 GB) | 374 MB | ≤ 270 MB | Everything fits (worst 749 MB) | Plenty. |

## What this means for the node design

- **Always stream on the node.**
  - Use larger decoder windows: try a small first window, then 128 frames, as the first follow-up test.
  - Cap each utterance near clause length on the node too. `Voice.synth_stream` already has `max_chars`. This bounds encoder memory: Urdu's long-sentence peak is driven by the encoder running over 1,041 phoneme ids.
- **Load the voice once and keep it loaded.** Load time and the load peak (139–198 MB) only happen when the language is selected.
- **Zero 2 W speed is still the deciding problem** [P]:
  - Method: the PC's 1-core RTF × 2.36–3.88 (PC → Pi 5 core) × 9.6 (Pi 5 core → A53 at 1 GHz, from peak FP32 rates; an assumption, not a measurement) ÷ 4 cores with perfect scaling.
  - Piper medium, 128-frame streaming (PC 1-core RTF ≈ 0.19): **1.1–1.8 RTF** on a Zero 2 W. That misses the keep-up limit for every language: 0.76 for sw and 0.79 for my, up to 1.02 for vi.
  - MMS: far worse.
  - The memory result doesn't rescue the Zero 2 W.
- **A Pi 5–class node** [P], same scaling without the A53 factor:
  - Piper medium with 128-frame streaming: 0.45–0.74 RTF on **one** core, inside every keep-up limit except possibly Swahili's 0.76 at the slow end.
  - MMS with the int8 decoder: 1.67–2.74 RTF per core. It needs most of the board's 4 cores, and is still marginal for Burmese.
  - Measure on hardware.

## What only hardware can tell

- arm64 memory: allocator, libraries, and ONNX Runtime's arm64 kernels.
- The real Pi 5 and A53 speed ratios.
- OS overhead on each board.
- How fast swap runs on an SD card, and whether zram helps.
- Heat under sustained synthesis.

Run `bench/node_mem.py sweep` unchanged on the board, without the Docker caps, to get all of these at once. The board's real memory is the cap.

---

## Update 2026-12-18: the new streaming default

The default in `s2st/tts.py` is now a 32-frame first window, then 64, then 128-frame windows (`STREAM_FIRST`, `STREAM_CHUNK`, `STREAM_GROW`). The node (`sim/node.py`, `--stream grow128` by default) picks it up automatically.

**What was run.** `bench/run_stream_default.sh` ran four modes back to back per voice and text, on 1 core and on 2 cores at a 1400 MB cap, then the two new modes at 380 MB on 1 core: 260 runs [M, x86 PC].
- *one-pass*: the whole utterance in one call.
- *s32*: the old 32-frame windows.
- *jump128*: 32 frames, then 128.
- *grow128*: 32, 64, then 128 (the new default).

Outputs: `results/node/stream_default.jsonl`, plus tables in `results/node/stream_default_summary.md` (per voice) and `.json`.

**The audio is unchanged.** For all 10 fp32 voices, every window setup reproduces the one-pass audio to float precision: maximum difference ≤ 3.6e-6 (`results/node/stream_exact.json`).
- The three int8-decoder MMS voices differ, but already did with 32-frame windows.
- The difference is quantization noise spread evenly through the signal, not clicks at window edges (`results/node/stream_int8_check.json`).
  - Streamed int8 sits 18.5–23.4 dB from the fp32 one-pass audio.
  - One-pass int8 itself sits 18.8–22.4 dB from fp32.

**Overhead against one-pass and against the old 32-frame setup** [M, PC, cap 1400 MB]:

| Voices | Cores | Text | RTF one-pass | RTF s32 | RTF grow128 | grow128 ÷ one-pass | grow128 ÷ s32 | First audio: one-pass / s32 / grow128 (s) |
|---|---|---|---|---|---|---|---|---|
| Piper medium (7) | 1 | 59 words | 0.167–0.192 | 0.234–0.259 | 0.169–0.198 | 0.97–1.06× | 0.69–0.76× | 2.47–3.87 / 0.97–1.44 / 0.92–1.36 |
| Piper medium (7) | 1 | 8 words | 0.140–0.165 | 0.215–0.230 | 0.160–0.182 | 1.03–1.27× | 0.74–0.82× | 0.33–0.56 / 0.16–0.20 / 0.16–0.19 |
| Piper medium (7) | 2 | 59 words | 0.094–0.112 | 0.132–0.148 | 0.092–0.106 | 0.94–1.00× | 0.70–0.74× | 1.44–2.31 / 0.53–0.84 / 0.52–0.82 |
| Piper medium (7) | 2 | 8 words | 0.081–0.085 | 0.123–0.132 | 0.092–0.108 | 1.08–1.30× | 0.73–0.82× | 0.20–0.33 / 0.11–0.13 / 0.11–0.13 |
| MMS fp32 (3) | 1 | 59 words | 0.766–0.776 | 1.450–1.462 | 0.932–0.940 | 1.21–1.22× | 0.64–0.65× | 17.1–24.0 / 1.33–1.48 / 1.32–1.46 |
| MMS fp32 (3) | 1 | 8 words | 0.743–0.745 | 1.376–1.416 | 1.016–1.066 | 1.37–1.43× | 0.73–0.75× | 2.80–3.01 / 0.64–0.65 / 0.64–0.65 |
| MMS fp32 (3) | 2 | 59 words | 0.427–0.434 | 0.755–0.768 | 0.487–0.498 | 1.12–1.16× | 0.64–0.65× | 9.5–13.6 / 0.77–0.83 / 0.76–0.81 |
| MMS fp32 (3) | 2 | 8 words | 0.392–0.403 | 0.722–0.736 | 0.531–0.548 | 1.36× | 0.73–0.76× | 1.49–1.63 / 0.35–0.36 / 0.36 |
| MMS int8 decoder (3) | 1 | 59 words | 0.636–0.648 | 1.044–1.065 | 0.695–0.721 | 1.07–1.13× | 0.67–0.68× | 14.3–20.4 / 1.17–1.31 / 1.17–1.31 |
| MMS int8 decoder (3) | 2 | 59 words | 0.379–0.396 | 0.600–0.604 | 0.384–0.390 | 0.97–1.02× | 0.64–0.65× | 8.6–12.4 / 0.69–0.76 / 0.70–0.75 |
| MMS int8 decoder (3) | 2 | 8 words | 0.317–0.334 | 0.565–0.588 | 0.421–0.436 | 1.31–1.33× | 0.72–0.76× | 1.20–1.33 / 0.29–0.30 / 0.29–0.30 |

- **Long sentences.** The new default is 18–36% faster than the old 32-frame streaming, and close to one-pass speed: Piper at 0.94–1.06×, MMS at 0.97–1.22×.
- **First audio is unchanged.** The first window is the same 32 frames as before.
- **Short clauses still pay something.** Piper costs 1.03–1.30× one-pass and MMS 1.28–1.43×, because a short clause is mostly the 32- and 64-frame ramp windows.
- **Ratios scatter a little at 2 cores.** Ratios slightly below 1 are run-to-run noise on the PC.

**Why grow beats jumping straight to 128.** I projected playback gaps by scaling every compute time by k: k = 2.36–3.88 for a Pi 5 core, and k = 4.66 for an A76 at 2.0 GHz, assuming the slowdown is linear (projected, [P]). Playback starts at first audio here, with no pre-roll buffer.
- **Piper on 2 cores:** grow128 has no gaps even at k = 4.66. jump128 has one gap of 0.07–0.18 s, because a slow board must finish a 128-frame window before 0.37 s of first audio has played.
- **Piper on 1 core at k ≥ 3.88:** both have gaps (grow128 0.07–0.41 s; jump128 0.32–0.56 s).
- **MMS:** gaps of seconds to minutes at every k ≥ 2.36, in every mode. MMS is simply too slow for a Pi-class core (see `VOICE_PLAN.md`).

**Memory at the 380 MB cap (1 core, swap off)** [M]:
- All 13 voices passed with both new modes, long and short.
- Peaks: Piper 244–390 MB on long text and ≤ 225 MB on short; MMS 248–294 MB on long.
- Urdu's long sentence is the edge case at 390 MB. It survived, because resident memory counts shared library pages the cgroup charges only partly.
- On a 1 GB node (600 MB budget) every case has ≥ 200 MB of margin.
