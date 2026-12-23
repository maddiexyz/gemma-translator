# Hub-and-node translator: containerized simulation and board comparison

Labels used throughout: SIMULATED = measured in Docker containers on the x86 development PC (i7-11800H, boost on, not clock-matched); MEASURED = on real hardware; PROJECTED = PC numbers scaled by a stated factor range. PC container timings are never Pi 5 or Cubie A7Z speeds.


## 1. Summary

- Simulated: 2 real hub runs (ASR + segmenter + NLLB, multicast out), 6 real-TTS node runs, 8 scale runs and 14 network-fault runs with replayed hub traffic and mock nodes, and 261 per-voice benchmark cases on the PC board stand-in.
- Measured on real hardware: 0 board file(s) - none yet; every board number below is simulated or projected.
- Hub, SIMULATED (4 PC cores, 4g limit): speaker stop to translated text p50 1.45 s, p90 1.97 s, p99 2.95 s over all sentence-language pairs; all 10 languages out by 1.65 s (p50). Peak hub memory 2116 MB resident (2020 MB container peak).
- Hub, MEASURED on pi5-8gb: speaker stop to translated text p50 1.96 s, p90 3.04 s; all 10 by 2.26 s (p50); peak memory 2088 MB. Board state during the run (957 one-second samples): no under-voltage or throttling; 5 V input at least 4.88 V; 43.3 -> 77.4 °C (peak); PMIC rail power median 3.1 W, max 6.6 W (board, not wall).
- MT decode step, all 10 languages in one batch, same hub settings: 55.5 ms MEASURED on pi5-8gb against 32.7 ms SIMULATED on the PC (stage1_hub4g): a measured Pi/PC ratio of 1.70, below the 2.36–3.88 range used for the projected Pi 5 cells. This is int8 MT only; the voices (fp32, different kernels) are not measured on a Pi.
- Hub on a Pi 5, PROJECTED (trace-driven, Pi/PC ratio 2.36–3.88): text latency p50 2.45–4.18 s, p90 3.93–6.99 s; all 10 by 2.82–4.77 s (p50).
- Node on a Cubie A7Z, PROJECTED from the PC stand-in (factor 2.83–5.17): primary voices pass the keep-up RTF in 7 of 10 languages, are uncertain in 0 and fail in 3 (details in the decision sheet, section 4).
- Real-TTS nodes, SIMULATED: segments skipped because they would have started more than 6 s late - run stage1_hub4g: Malay (espeak:ms) 8%, Burmese (mms:mya) 32%, Swahili (piper:sw_CD-lanfrica-medium) 8%; run stage2_hub8g: Malay (espeak:ms) 8%, Burmese (mms:mya) 32%, Swahili (piper:sw_CD-lanfrica-medium) 7%. eSpeak synthesises in milliseconds yet still skips: translated speech is longer than the source speech, so part of the backlog is not a compute problem.
- Network, SIMULATED: with 5% random loss per node and no reliability layer 6.4% of segments were lost; with repeats + heartbeat + unicast repair 0.00%.
- Board stand-in pc-container-2c, SIMULATED: 261 per-voice cases; a 30-minute sustained run of piper:sw_CD-lanfrica-medium kept RTF p50 at 0.089 -> 0.089 (first vs last 10%); the PC container has no temperature sensors, so thermals still need a real board.
- Finding: eSpeak NG 1.52.0 aborted ('buffer overflow detected') on 3 of 13 Burmese benchmark sentences (SIMULATED, x86 container), so eSpeak is not a safe Burmese fallback as shipped.


## 2. Architecture

The hub turns microphone audio into text in all ten languages and sends each language to its own UDP multicast group (239.192.10.11–239.192.10.20, ports 5411–5420). A control group (239.192.10.1:5400) carries the language map every 2 s, so nodes need no per-site configuration. A node loads one voice, joins one group and speaks what arrives. The hub never synthesises speech.

| Piece | What it does (s2st/net.py, s2st/hub.py, sim/node.py) |
|---|---|
| Audio in -> ASR | Streaming ASR (nemotron-560, 2 threads); the segmenter commits clauses (Silero VAD, ASR endpoint, 24-word cap). |
| Translation | NLLB-600M (.int8, custom ONNX Runtime engine) decodes all ten languages as one batch with 2 threads; each language is published as soon as its row finishes. |
| Message | One JSON datagram per segment (at most 1200 bytes; longer text is fragmented under one sequence number): language, per-language sequence number, hub epoch, send time, source end time, text. |
| Reliability | Each segment is sent 3 times 0.03 s apart (hub defaults); a heartbeat every 1 s carries the latest sequence number; a node that sees a gap waits 0.12 s, then sends a NACK by unicast to the hub (port 5399), which answers from 120 s of history; delivery is in order, and a segment still missing after 2 s is skipped. |
| Unicast fallback | If multicast is unavailable, nodes subscribe every 2 s and the hub sends each datagram to each subscriber. |
| Node | Receiver -> queue -> one loaded voice (streaming: 32-frame first window, then growing to 128-frame windows) -> real-time player with a 1 s pre-roll; speaks 1.25x faster when more than 2.5 s late and skips a segment that would start more than 6 s late; control on 127.0.0.1 (UDP JSON), status to a file or a curses screen. |


## 3. Metrics


### 3.1 Hub per stage - SIMULATED (container, 4 physical PC cores) and MEASURED (real boards)

| Run | Kind | RAM limit / board | Audio (s) | ASR CPU per audio-s | MT CPU per audio-s | MT time per segment, 10 languages p50–p90 (s) | Commit delay, audio clock p50–p90 (s) | Commit delay, wall p50–p90 (s) | Peak RSS (MB) | Container peak (MB) | Average cores used |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1_hub4g | simulated | 4g | 1888 | 0.704 | 0.238 | 0.78–1.55 | 0.57–0.92 | 0.79–1.14 | 2116 | 2020 | 0.93 |
| stage2_hub8g | simulated | 8g | 944 | 0.706 | 0.248 | 0.79–1.55 | 0.57–0.92 | 0.78–1.16 | 2054 | 1716 | 0.94 |
| pi5_hub | measured | pi5-8gb | 944 | 0.754 | 0.462 | 1.34–2.74 | 0.57–0.92 | 0.78–1.14 | 2088 | 0 | 1.21 |

CPU per stage = busy time of the cores the stage is pinned to (ASR cores 0,2; MT cores 4,6). The hub is one process; its RSS includes all models.


### 3.2 Speaker stop -> translated text out, per language - SIMULATED

| Language | p50 (s) | p90 (s) | p99 (s) | max (s) |
|---|---|---|---|---|
| Nepali | 1.42 | 1.94 | 2.80 | 3.00 |
| Dzongkha | 1.57 | 2.15 | 3.19 | 3.26 |
| Urdu | 1.47 | 2.04 | 2.80 | 3.35 |
| Afrikaans | 1.44 | 1.89 | 2.77 | 3.05 |
| Swahili | 1.40 | 1.85 | 2.80 | 2.96 |
| French | 1.48 | 1.97 | 2.85 | 3.14 |
| Malay | 1.31 | 1.77 | 2.77 | 2.92 |
| Burmese | 1.51 | 1.98 | 2.85 | 3.18 |
| Sinhala | 1.58 | 2.05 | 2.84 | 3.61 |
| Vietnamese | 1.44 | 1.89 | 2.83 | 2.98 |
| All pairs | 1.45 | 1.97 | 2.95 | 3.61 |
| All 10 published | 1.65 | 2.23 | 3.19 | 3.61 |

Run stage1_hub4g; speaker stop = Silero-VAD end of each FLEURS sentence; n = 1600 sentence-language pairs.

*Chart in the HTML version: Hub text latency per language, simulated on the PC*


### 3.3 Speaker stop -> text out on a Raspberry Pi 5 - PROJECTED and MEASURED

| Language | Replay of the simulated run, p50 (s) | Pi 5 p50 (s) PROJECTED | Pi 5 p90 (s) PROJECTED | Pi 5 p50 / p90 (s) MEASURED (pi5_hub, pi5-8gb) |
|---|---|---|---|---|
| Nepali | 1.41 | 2.36–3.99 | 3.79–6.73 | 1.87 / 2.84 |
| Dzongkha | 1.57 | 2.71–4.50 | 4.30–7.37 | 2.20 / 3.40 |
| Urdu | 1.47 | 2.57–4.28 | 3.98–7.08 | 2.01 / 3.01 |
| Afrikaans | 1.44 | 2.49–4.13 | 3.60–6.68 | 1.99 / 2.91 |
| Swahili | 1.40 | 2.33–4.01 | 3.58–6.45 | 1.79 / 2.84 |
| French | 1.48 | 2.53–4.22 | 3.96–6.86 | 2.02 / 3.08 |
| Malay | 1.31 | 2.15–3.54 | 3.15–6.30 | 1.70 / 2.49 |
| Burmese | 1.51 | 2.46–4.29 | 4.10–7.29 | 2.03 / 3.11 |
| Sinhala | 1.58 | 2.64–4.48 | 4.31–7.59 | 2.06 / 3.29 |
| Vietnamese | 1.44 | 2.44–4.07 | 3.56–6.61 | 1.99 / 2.78 |
| All pairs | 1.45 | 2.45–4.18 | 3.93–6.99 | 1.96 / 3.04 |
| All 10 published | 1.65 | 2.82–4.77 | 4.43–7.76 | 2.26 / 3.44 |

analysis/project_e2e.py on the simulated hub run: audio-clock commits are kept, the last ASR chunk costs 0.35–0.72 x 0.56 s, and every MT service time is scaled by the Pi/PC ratio 2.36–3.88 with the FIFO queue re-simulated. Pairs out within 1 s on the Pi 5: 1.0% (fast end) to 0.0% (slow end). The replay column reproduces the simulated run (self-check). Not included: Wi-Fi delivery and memory-bus contention.


### 3.4 Nodes with real TTS - SIMULATED (container: 600m memory limit, 1-2 threads on as many PC cores)

| Run | Language | Voice | Threads | Idle RAM: receiver + UI (MB) | With voice loaded (MB) | Steady (MB) | Peak (MB) | Voice load (s) | CPU % idle / synthesising | Text arrival -> first audio p50–p90 (s) | Speaker stop -> audio p50–p90 (s) | Skipped | Sped up | Underruns | Backlog p50 / max (s) | CPU s per audio s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1_hub4g | Malay | espeak:ms | 1 | 16 | 31 | 34 | 37 | 0.32 | 0.4 / 0.5 | 0.04–4.61 | 2.09–5.75 | 27/332 | 73 | 0 | 2.3–11.6 | 0.006 |
| stage1_hub4g | Burmese | mms:mya | 2 | 16 | 208 | 280 | 294 | 1.46 | 0.5 / 166.9 | 1.75–5.01 | 3.78–6.79 | 107/332 | 82 | 0 | 3.1–9.9 | 0.946 |
| stage1_hub4g | Swahili | piper:sw_CD-lanfrica-medium | 2 | 16 | 166 | 242 | 247 | 1.41 | 0.5 / 45.7 | 0.29–3.99 | 2.27–5.63 | 26/332 | 62 | 0 | 1.7–9.7 | 0.184 |
| stage2_hub8g | Malay | espeak:ms | 1 | 16 | 32 | 34 | 37 | 0.32 | 0.4 / 1.0 | 0.03–4.50 | 1.85–5.31 | 13/167 | 32 | 0 | 2.1–11.6 | 0.007 |
| stage2_hub8g | Burmese | mms:mya | 2 | 16 | 208 | 275 | 280 | 1.44 | 0.5 / 166.9 | 1.64–5.06 | 3.61–6.42 | 53/167 | 42 | 0 | 3.0–10.1 | 0.947 |
| stage2_hub8g | Swahili | piper:sw_CD-lanfrica-medium | 2 | 16 | 166 | 230 | 242 | 1.32 | 0.5 / 50.1 | 0.29–3.94 | 2.22–5.64 | 12/167 | 28 | 0 | 1.5–9.6 | 0.182 |

Underruns counted with a 1 s pre-roll player. Skips happen when a segment would start more than 6 s after it arrived.


### 3.5 Rest of the node (receiver, UI, ALSA) - SIMULATED on x86

| Part | Resident memory (MB) |
|---|---|
| Python interpreter, bare | 12.4 |
| Receiver + curses UI, separate process | 13.8 |
| Receiver + UI inside the voice process (increment) | 0.9 |
| aplay (ALSA output, null device) | 2.9 |


### 3.6 Per voice on the PC board stand-in (pc-container-2c) - SIMULATED

x86 PC container: i7-11800H, 2 physical cores (cpus 8,10), 600 MB limit; boost on, not clock-matched

| Voice | Threads | Length | Mode | Load cold (s) | Load warm (s) | Steady RSS (MB) | Peak while synthesising (MB) | High-water (MB) | RTF p50–p90 | First audio p50–p90 (s) | Full audio p50–p90 (s) | CPU s per audio s | Cores used | Underruns, 1 s buffer | Max sentences / min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| espeak:af | 1 | short | whole | 0.00 | 0.00 | 31 | 31 | 32 | 0.006–0.007 | 0.01–0.02 | 0.01–0.02 | 0.001 | 0.10 | 0 (0.00 s) | 3856.0 |
| espeak:af | 1 | medium | whole | 0.00 | 0.00 | 31 | 32 | 33 | 0.004–0.004 | 0.02–0.02 | 0.02–0.02 | 0.001 | 0.13 | 0 (0.00 s) | 2664.3 |
| espeak:af | 1 | long | whole | 0.00 | 0.00 | 31 | 31 | 36 | 0.002–0.003 | 0.05–0.05 | 0.05–0.05 | 0.001 | 0.22 | 0 (0.00 s) | 1261.8 |
| espeak:fr-fr | 1 | short | whole | 0.00 | 0.00 | 32 | 32 | 32 | 0.006–0.007 | 0.01–0.02 | 0.01–0.02 | 0.001 | 0.10 | 0 (0.00 s) | 3952.6 |
| espeak:fr-fr | 1 | medium | whole | 0.00 | 0.00 | 32 | 32 | 32 | 0.004–0.004 | 0.02–0.02 | 0.02–0.02 | 0.001 | 0.13 | 0 (0.00 s) | 2835.5 |
| espeak:fr-fr | 1 | long | whole | 0.00 | 0.00 | 32 | 33 | 36 | 0.003–0.003 | 0.04–0.04 | 0.04–0.04 | 0.001 | 0.19 | 0 (0.00 s) | 1342.3 |
| espeak:ms | 1 | short | whole | 0.00 | 0.00 | 32 | 32 | 32 | 0.005–0.005 | 0.02–0.02 | 0.02–0.02 | 0.001 | 0.10 | 0 (0.00 s) | 3708.3 |
| espeak:ms | 1 | medium | whole | 0.00 | 0.00 | 32 | 32 | 33 | 0.003–0.004 | 0.02–0.03 | 0.02–0.03 | 0.001 | 0.14 | 0 (0.00 s) | 2588.4 |
| espeak:ms | 1 | long | whole | 0.00 | 0.00 | 32 | 36 | 37 | 0.002–0.002 | 0.05–0.05 | 0.05–0.05 | 0.001 | 0.21 | 0 (0.00 s) | 1166.2 |
| espeak:my | 1 | short | whole | 0.00 | 0.00 | 32 | 32 | 32 | 0.005–0.005 | 0.01–0.02 | 0.01–0.02 | 0.001 | 0.10 | 0 (0.00 s) | 4048.6 |
| espeak:ne | 1 | short | whole | 0.00 | 0.00 | 32 | 32 | 32 | 0.005–0.006 | 0.02–0.02 | 0.02–0.02 | 0.001 | 0.09 | 0 (0.00 s) | 3826.5 |
| espeak:ne | 1 | medium | whole | 0.00 | 0.00 | 32 | 32 | 34 | 0.003–0.004 | 0.02–0.03 | 0.02–0.03 | 0.001 | 0.15 | 0 (0.00 s) | 2512.6 |
| espeak:ne | 1 | long | whole | 0.00 | 0.00 | 32 | 34 | 38 | 0.003–0.003 | 0.05–0.06 | 0.05–0.06 | 0.001 | 0.20 | 0 (0.00 s) | 1138.5 |
| espeak:si | 1 | short | whole | 0.00 | 0.00 | 32 | 32 | 32 | 0.006–0.006 | 0.02–0.02 | 0.02–0.02 | 0.001 | 0.10 | 0 (0.00 s) | 3401.4 |
| espeak:si | 1 | medium | whole | 0.00 | 0.00 | 32 | 33 | 34 | 0.004–0.004 | 0.02–0.03 | 0.02–0.03 | 0.001 | 0.15 | 0 (0.00 s) | 2457.0 |
| espeak:si | 1 | long | whole | 0.00 | 0.00 | 31 | 31 | 37 | 0.002–0.003 | 0.04–0.06 | 0.04–0.06 | 0.001 | 0.21 | 0 (0.00 s) | 1230.8 |
| espeak:sw | 1 | short | whole | 0.00 | 0.00 | 32 | 32 | 32 | 0.004–0.005 | 0.02–0.02 | 0.02–0.02 | 0.001 | 0.10 | 0 (0.00 s) | 3764.1 |
| espeak:sw | 1 | medium | whole | 0.00 | 0.00 | 32 | 33 | 34 | 0.003–0.003 | 0.02–0.03 | 0.02–0.03 | 0.001 | 0.16 | 0 (0.00 s) | 2300.6 |
| espeak:sw | 1 | long | whole | 0.00 | 0.00 | 32 | 35 | 38 | 0.002–0.003 | 0.06–0.06 | 0.06–0.06 | 0.001 | 0.23 | 0 (0.00 s) | 1001.7 |
| espeak:ur | 1 | short | whole | 0.00 | 0.00 | 32 | 32 | 32 | 0.005–0.006 | 0.02–0.02 | 0.02–0.02 | 0.001 | 0.09 | 0 (0.00 s) | 3759.4 |
| espeak:ur | 1 | medium | whole | 0.00 | 0.00 | 32 | 32 | 34 | 0.003–0.004 | 0.02–0.03 | 0.02–0.03 | 0.001 | 0.15 | 0 (0.00 s) | 2451.0 |
| espeak:ur | 1 | long | whole | 0.00 | 0.00 | 32 | 32 | 38 | 0.002–0.002 | 0.05–0.06 | 0.05–0.06 | 0.001 | 0.21 | 0 (0.00 s) | 1135.3 |
| espeak:vi | 1 | short | whole | 0.00 | 0.00 | 32 | 32 | 32 | 0.006–0.007 | 0.01–0.02 | 0.01–0.02 | 0.001 | 0.09 | 0 (0.00 s) | 4087.2 |
| espeak:vi | 1 | medium | whole | 0.00 | 0.00 | 32 | 32 | 33 | 0.004–0.004 | 0.02–0.02 | 0.02–0.02 | 0.001 | 0.13 | 0 (0.00 s) | 2985.1 |
| espeak:vi | 1 | long | whole | 0.00 | 0.00 | 32 | 35 | 36 | 0.003–0.003 | 0.04–0.04 | 0.04–0.04 | 0.001 | 0.21 | 0 (0.00 s) | 1456.3 |
| mms:dzo | 1 | short | grow128 | 0.69 | 0.58 | 330 | 332 | 332 | 0.926–0.986 | 0.65–0.67 | 4.42–4.99 | 0.945 | 1.01 | 5 (0.92 s) | 14.3 |
| mms:dzo | 1 | short | s32 | 0.67 | 0.65 | 330 | 331 | 331 | 1.377–1.390 | 0.66–0.67 | 6.52–7.54 | 1.386 | 1.01 | 21 (3.65 s) | 9.7 |
| mms:dzo | 1 | short | whole | 0.71 | 0.68 | 348 | 353 | 353 | 0.722–0.727 | 3.38–3.94 | 3.38–3.94 | 0.733 | 1.01 | 0 (0.00 s) | 18.4 |
| mms:dzo | 1 | medium | grow128 | 0.72 | 0.70 | 330 | 334 | 334 | 0.921–0.935 | 0.77–0.84 | 8.25–11.20 | 0.931 | 1.01 | 5 (1.23 s) | 7.0 |
| mms:dzo | 1 | medium | s32 | 0.69 | 0.63 | 330 | 332 | 332 | 1.402–1.405 | 0.78–0.84 | 12.59–16.93 | 1.409 | 1.01 | 68 (13.03 s) | 4.7 |
| mms:dzo | 1 | medium | whole | 0.71 | 0.64 | 348 | 466 | 466 | 0.728–0.740 | 6.63–8.79 | 6.63–8.79 | 0.737 | 1.01 | 0 (0.00 s) | 8.9 |
| mms:dzo | 1 | long | grow128 | 0.68 | 0.65 | 334 | 347 | 347 | 0.912–0.918 | 1.37–1.40 | 24.68–25.14 | 0.925 | 1.01 | 2 (0.51 s) | 2.4 |
| mms:dzo | 1 | long | s32 | 0.82 | 0.66 | 335 | 352 | 352 | 1.410–1.416 | 1.36–1.39 | 38.06–38.86 | 1.428 | 1.01 | 97 (19.18 s) | 1.6 |
| mms:dzo | 2 | short | grow128 | 0.67 | 0.62 | 338 | 340 | 340 | 0.496–0.527 | 0.37–0.38 | 2.38–2.66 | 0.980 | 1.95 | 0 (0.00 s) | 26.6 |
| mms:dzo | 2 | short | s32 | 0.68 | 0.62 | 333 | 334 | 334 | 0.736–0.744 | 0.37–0.38 | 3.49–4.01 | 1.425 | 1.94 | 0 (0.00 s) | 18.2 |
| mms:dzo | 2 | short | whole | 0.70 | 0.60 | 348 | 353 | 353 | 0.393–0.403 | 1.84–2.20 | 1.84–2.20 | 0.768 | 1.96 | 0 (0.00 s) | 34.0 |
| mms:dzo | 2 | medium | grow128 | 0.68 | 0.60 | 332 | 333 | 333 | 0.493–0.506 | 0.44–0.49 | 4.42–6.01 | 0.971 | 1.96 | 0 (0.00 s) | 13.1 |
| mms:dzo | 2 | medium | s32 | 0.67 | 0.60 | 330 | 332 | 332 | 0.748–0.757 | 0.45–0.49 | 6.70–9.13 | 1.464 | 1.95 | 0 (0.00 s) | 8.6 |
| mms:dzo | 2 | medium | whole | 0.67 | 0.64 | 349 | 472 | 472 | 0.399–0.404 | 3.62–4.83 | 3.62–4.83 | 0.783 | 1.97 | 0 (0.00 s) | 16.3 |
| mms:dzo | 2 | long | grow128 | 0.67 | 0.62 | 330 | 362 | 362 | 0.484–0.488 | 0.80–0.83 | 13.11–13.34 | 0.954 | 1.96 | 0 (0.00 s) | 4.5 |
| mms:dzo | 2 | long | s32 | 0.84 | 0.70 | 330 | 347 | 347 | 0.754–0.758 | 0.79–0.82 | 20.37–20.79 | 1.474 | 1.95 | 0 (0.00 s) | 2.9 |
| mms:dzo-int8dec | 1 | short | grow128 | 0.68 | 0.60 | 283 | 285 | 285 | 0.693–0.732 | 0.49–0.51 | 3.26–3.72 | 0.704 | 1.01 | 0 (0.00 s) | 19.2 |
| mms:dzo-int8dec | 1 | short | s32 | 0.68 | 0.61 | 283 | 285 | 285 | 0.997–1.009 | 0.49–0.52 | 4.73–5.45 | 1.004 | 1.01 | 0 (0.00 s) | 13.4 |
| mms:dzo-int8dec | 1 | short | whole | 0.71 | 0.64 | 307 | 313 | 313 | 0.562–0.571 | 2.66–3.12 | 2.66–3.12 | 0.572 | 1.02 | 0 (0.00 s) | 23.7 |
| mms:dzo-int8dec | 1 | medium | grow128 | 0.69 | 0.65 | 283 | 285 | 285 | 0.690–0.698 | 0.62–0.68 | 6.18–8.39 | 0.698 | 1.01 | 0 (0.00 s) | 9.4 |
| mms:dzo-int8dec | 1 | medium | s32 | 0.66 | 0.59 | 277 | 281 | 281 | 1.026–1.044 | 0.61–0.70 | 9.19–12.59 | 1.040 | 1.01 | 0 (0.00 s) | 6.3 |
| mms:dzo-int8dec | 1 | medium | whole | 0.68 | 0.61 | 309 | 434 | 434 | 0.593–0.600 | 5.24–7.24 | 5.24–7.24 | 0.602 | 1.01 | 0 (0.00 s) | 10.9 |
| mms:dzo-int8dec | 1 | long | grow128 | 0.68 | 0.60 | 283 | 309 | 309 | 0.682–0.689 | 1.20–1.26 | 18.53–18.79 | 0.695 | 1.01 | 0 (0.00 s) | 3.2 |
| mms:dzo-int8dec | 1 | long | s32 | 0.81 | 0.63 | 283 | 294 | 294 | 1.032–1.041 | 1.21–1.24 | 27.97–28.45 | 1.048 | 1.01 | 0 (0.00 s) | 2.1 |
| mms:dzo-int8dec | 2 | short | grow128 | 0.67 | 0.62 | 278 | 279 | 279 | 0.399–0.428 | 0.32–0.33 | 1.90–2.13 | 0.729 | 1.82 | 0 (0.00 s) | 33.2 |
| mms:dzo-int8dec | 2 | short | s32 | 0.66 | 0.60 | 284 | 285 | 285 | 0.597–0.606 | 0.31–0.33 | 2.82–3.31 | 1.070 | 1.79 | 0 (0.00 s) | 22.4 |
| mms:dzo-int8dec | 2 | short | whole | 0.67 | 0.63 | 309 | 314 | 314 | 0.321–0.330 | 1.50–1.80 | 1.50–1.80 | 0.590 | 1.83 | 0 (0.00 s) | 41.4 |
| mms:dzo-int8dec | 2 | medium | grow128 | 0.67 | 0.64 | 284 | 285 | 285 | 0.396–0.404 | 0.40–0.43 | 3.54–4.84 | 0.727 | 1.83 | 0 (0.00 s) | 16.3 |
| mms:dzo-int8dec | 2 | medium | s32 | 0.68 | 0.61 | 284 | 285 | 285 | 0.606–0.617 | 0.39–0.43 | 5.45–7.31 | 1.089 | 1.80 | 0 (0.00 s) | 10.7 |
| mms:dzo-int8dec | 2 | medium | whole | 0.67 | 0.64 | 303 | 434 | 434 | 0.347–0.353 | 3.08–4.26 | 3.08–4.26 | 0.641 | 1.84 | 0 (0.00 s) | 18.6 |
| mms:dzo-int8dec | 2 | long | grow128 | 0.68 | 0.61 | 281 | 310 | 310 | 0.390–0.395 | 0.74–0.77 | 10.62–10.76 | 0.722 | 1.84 | 0 (0.00 s) | 5.6 |
| mms:dzo-int8dec | 2 | long | s32 | 0.82 | 0.66 | 283 | 294 | 294 | 0.605–0.611 | 0.71–0.74 | 16.42–16.67 | 1.096 | 1.80 | 0 (0.00 s) | 3.6 |
| mms:mya | 1 | short | grow128 | 0.69 | 0.62 | 334 | 335 | 335 | 0.970–0.988 | 0.63–0.64 | 4.00–4.48 | 0.982 | 1.01 | 4 (0.86 s) | 15.8 |
| mms:mya | 1 | short | s32 | 0.68 | 0.60 | 337 | 338 | 338 | 1.381–1.392 | 0.63–0.64 | 5.48–6.52 | 1.389 | 1.01 | 16 (2.56 s) | 11.2 |
| mms:mya | 1 | short | whole | 0.71 | 0.70 | 349 | 351 | 351 | 0.720–0.721 | 2.90–3.40 | 2.90–3.40 | 0.728 | 1.01 | 0 (0.00 s) | 21.3 |
| mms:mya | 1 | medium | grow128 | 0.67 | 0.62 | 332 | 336 | 336 | 0.924–0.946 | 0.76–0.84 | 8.28–12.36 | 0.934 | 1.01 | 5 (1.28 s) | 6.8 |
| mms:mya | 1 | medium | s32 | 0.77 | 0.66 | 330 | 332 | 332 | 1.398–1.399 | 0.75–0.84 | 12.54–19.09 | 1.409 | 1.01 | 71 (13.62 s) | 4.5 |
| mms:mya | 1 | medium | whole | 0.67 | 0.69 | 350 | 504 | 504 | 0.723–0.739 | 6.59–10.09 | 6.59–10.09 | 0.737 | 1.01 | 0 (0.00 s) | 8.6 |
| mms:mya | 1 | long | grow128 | 0.67 | 0.64 | 330 | 336 | 336 | 0.905–0.914 | 0.96–1.36 | 16.56–28.40 | 0.918 | 1.01 | 2 (0.49 s) | 2.7 |
| mms:mya | 1 | long | s32 | 0.87 | 0.67 | 339 | 341 | 341 | 1.406–1.416 | 0.96–1.36 | 25.49–44.43 | 1.427 | 1.01 | 88 (17.44 s) | 1.7 |
| mms:mya | 2 | short | grow128 | 0.68 | 0.62 | 331 | 333 | 333 | 0.518–0.525 | 0.36–0.37 | 2.13–2.42 | 1.011 | 1.95 | 0 (0.00 s) | 29.5 |
| mms:mya | 2 | short | s32 | 0.68 | 0.60 | 330 | 331 | 331 | 0.732–0.741 | 0.35–0.36 | 2.92–3.50 | 1.421 | 1.94 | 0 (0.00 s) | 21.0 |
| mms:mya | 2 | short | whole | 0.69 | 0.62 | 351 | 353 | 353 | 0.392–0.401 | 1.59–1.89 | 1.59–1.89 | 0.772 | 1.96 | 0 (0.00 s) | 38.9 |
| mms:mya | 2 | medium | grow128 | 0.68 | 0.63 | 330 | 332 | 332 | 0.496–0.517 | 0.43–0.48 | 4.45–6.70 | 0.980 | 1.96 | 0 (0.00 s) | 12.6 |
| mms:mya | 2 | medium | s32 | 0.73 | 0.69 | 330 | 334 | 334 | 0.749–0.754 | 0.44–0.49 | 6.69–10.29 | 1.461 | 1.95 | 0 (0.00 s) | 8.4 |
| mms:mya | 2 | medium | whole | 0.67 | 0.60 | 349 | 502 | 502 | 0.406–0.409 | 3.66–5.53 | 3.66–5.53 | 0.793 | 1.97 | 0 (0.00 s) | 15.6 |
| mms:mya | 2 | long | grow128 | 0.67 | 0.60 | 331 | 352 | 352 | 0.482–0.486 | 0.56–0.79 | 8.74–15.25 | 0.952 | 1.96 | 0 (0.00 s) | 5.0 |
| mms:mya | 2 | long | s32 | 0.82 | 0.66 | 331 | 338 | 338 | 0.751–0.753 | 0.55–0.78 | 13.61–23.63 | 1.470 | 1.95 | 0 (0.00 s) | 3.2 |
| mms:mya-int8dec | 1 | short | grow128 | 0.66 | 0.63 | 283 | 285 | 285 | 0.710–0.727 | 0.46–0.49 | 2.94–3.29 | 0.720 | 1.01 | 0 (0.00 s) | 21.6 |
| mms:mya-int8dec | 1 | short | s32 | 0.66 | 0.62 | 277 | 279 | 279 | 0.991–1.003 | 0.47–0.48 | 3.92–4.70 | 0.999 | 1.01 | 0 (0.00 s) | 15.5 |
| mms:mya-int8dec | 1 | short | whole | 0.72 | 0.63 | 309 | 310 | 310 | 0.552–0.562 | 2.23–2.65 | 2.23–2.65 | 0.561 | 1.01 | 0 (0.00 s) | 27.7 |
| mms:mya-int8dec | 1 | medium | grow128 | 0.68 | 0.63 | 277 | 280 | 280 | 0.684–0.701 | 0.59–0.69 | 6.13–9.21 | 0.694 | 1.01 | 0 (0.00 s) | 9.2 |
| mms:mya-int8dec | 1 | medium | s32 | 0.66 | 0.60 | 283 | 285 | 285 | 1.031–1.032 | 0.59–0.69 | 9.20–14.08 | 1.041 | 1.01 | 0 (0.00 s) | 6.1 |
| mms:mya-int8dec | 1 | medium | whole | 0.74 | 0.66 | 309 | 444 | 444 | 0.589–0.603 | 5.19–8.23 | 5.19–8.23 | 0.600 | 1.01 | 0 (0.00 s) | 10.6 |
| mms:mya-int8dec | 1 | long | grow128 | 0.69 | 0.66 | 278 | 296 | 296 | 0.691–0.697 | 0.82–1.25 | 12.63–21.67 | 0.702 | 1.01 | 0 (0.00 s) | 3.5 |
| mms:mya-int8dec | 1 | long | s32 | 0.82 | 0.64 | 283 | 285 | 285 | 1.028–1.032 | 0.83–1.20 | 18.70–32.26 | 1.041 | 1.01 | 0 (0.00 s) | 2.4 |
| mms:mya-int8dec | 2 | short | grow128 | 0.67 | 0.61 | 284 | 285 | 285 | 0.417–0.422 | 0.30–0.31 | 1.71–1.90 | 0.753 | 1.81 | 0 (0.00 s) | 36.9 |
| mms:mya-int8dec | 2 | short | s32 | 0.68 | 0.64 | 284 | 286 | 286 | 0.593–0.597 | 0.29–0.31 | 2.34–2.81 | 1.060 | 1.79 | 0 (0.00 s) | 25.9 |
| mms:mya-int8dec | 2 | short | whole | 0.67 | 0.60 | 303 | 304 | 304 | 0.316–0.321 | 1.26–1.49 | 1.26–1.49 | 0.577 | 1.83 | 0 (0.00 s) | 48.5 |
| mms:mya-int8dec | 2 | medium | grow128 | 0.67 | 0.66 | 284 | 285 | 285 | 0.398–0.408 | 0.38–0.43 | 3.56–5.29 | 0.727 | 1.83 | 0 (0.00 s) | 15.8 |
| mms:mya-int8dec | 2 | medium | s32 | 0.70 | 0.63 | 283 | 285 | 285 | 0.601–0.604 | 0.37–0.42 | 5.42–8.21 | 1.087 | 1.81 | 0 (0.00 s) | 10.4 |
| mms:mya-int8dec | 2 | medium | whole | 0.68 | 0.64 | 309 | 444 | 444 | 0.348–0.372 | 3.05–5.07 | 3.05–5.07 | 0.649 | 1.84 | 0 (0.00 s) | 17.8 |
| mms:mya-int8dec | 2 | long | grow128 | 0.67 | 0.63 | 284 | 300 | 300 | 0.384–0.393 | 0.50–0.74 | 7.13–12.05 | 0.708 | 1.83 | 0 (0.00 s) | 6.3 |
| mms:mya-int8dec | 2 | long | s32 | 0.80 | 0.68 | 283 | 285 | 285 | 0.601–0.607 | 0.50–0.72 | 10.90–19.05 | 1.094 | 1.81 | 0 (0.00 s) | 4.0 |
| mms:zlm | 1 | short | grow128 | 0.66 | 0.64 | 335 | 336 | 336 | 0.983–0.988 | 0.63–0.64 | 3.62–4.00 | 0.977 | 1.01 | 4 (0.66 s) | 16.7 |
| mms:zlm | 1 | short | s32 | 0.66 | 0.60 | 329 | 331 | 331 | 1.352–1.372 | 0.62–0.63 | 5.05–5.43 | 1.365 | 1.01 | 13 (2.00 s) | 11.9 |
| mms:zlm | 1 | short | whole | 0.74 | 0.71 | 336 | 338 | 338 | 0.718–0.730 | 2.64–2.92 | 2.64–2.92 | 0.730 | 1.01 | 0 (0.00 s) | 22.4 |
| mms:zlm | 1 | medium | grow128 | 0.66 | 0.64 | 329 | 331 | 331 | 0.935–0.948 | 0.73–0.75 | 7.40–7.93 | 0.946 | 1.01 | 5 (1.25 s) | 8.4 |
| mms:zlm | 1 | medium | s32 | 0.69 | 0.62 | 332 | 334 | 334 | 1.394–1.399 | 0.73–0.75 | 11.01–11.86 | 1.408 | 1.01 | 52 (9.76 s) | 5.7 |
| mms:zlm | 1 | medium | whole | 0.66 | 0.60 | 335 | 433 | 433 | 0.722–0.735 | 5.71–6.15 | 5.71–6.15 | 0.732 | 1.01 | 0 (0.00 s) | 10.9 |
| mms:zlm | 1 | long | grow128 | 0.67 | 0.64 | 335 | 361 | 361 | 0.905–0.917 | 1.17–1.27 | 17.99–20.28 | 0.922 | 1.01 | 2 (0.49 s) | 3.1 |
| mms:zlm | 1 | long | s32 | 0.83 | 0.65 | 329 | 344 | 344 | 1.415–1.417 | 1.19–1.28 | 28.11–31.33 | 1.431 | 1.01 | 73 (14.40 s) | 2.0 |
| mms:zlm | 2 | short | grow128 | 0.67 | 0.59 | 330 | 331 | 331 | 0.524–0.532 | 0.35–0.36 | 1.93–2.13 | 1.009 | 1.95 | 0 (0.00 s) | 31.1 |
| mms:zlm | 2 | short | s32 | 0.66 | 0.68 | 334 | 336 | 336 | 0.728–0.744 | 0.36–0.36 | 2.74–2.93 | 1.415 | 1.94 | 0 (0.00 s) | 22.1 |
| mms:zlm | 2 | short | whole | 0.68 | 0.59 | 330 | 331 | 331 | 0.394–0.400 | 1.47–1.60 | 1.47–1.60 | 0.768 | 1.96 | 0 (0.00 s) | 41.0 |
| mms:zlm | 2 | medium | grow128 | 0.67 | 0.62 | 338 | 341 | 341 | 0.505–0.512 | 0.43–0.45 | 4.01–4.22 | 0.983 | 1.96 | 0 (0.00 s) | 15.7 |
| mms:zlm | 2 | medium | s32 | 0.67 | 0.60 | 337 | 340 | 340 | 0.750–0.764 | 0.43–0.45 | 5.90–6.35 | 1.459 | 1.95 | 0 (0.00 s) | 10.5 |
| mms:zlm | 2 | medium | whole | 0.72 | 0.60 | 338 | 436 | 436 | 0.400–0.410 | 3.12–3.49 | 3.12–3.49 | 0.790 | 1.97 | 0 (0.00 s) | 19.7 |
| mms:zlm | 2 | long | grow128 | 0.68 | 0.62 | 343 | 353 | 353 | 0.483–0.487 | 0.68–0.74 | 9.61–10.77 | 0.952 | 1.96 | 0 (0.00 s) | 5.9 |
| mms:zlm | 2 | long | s32 | 0.82 | 0.66 | 329 | 339 | 339 | 0.756–0.762 | 0.69–0.73 | 15.02–16.84 | 1.479 | 1.95 | 0 (0.00 s) | 3.8 |
| mms:zlm-int8dec | 1 | short | grow128 | 0.67 | 0.86 | 277 | 279 | 279 | 0.717–0.728 | 0.47–0.48 | 2.64–2.96 | 0.720 | 1.01 | 0 (0.00 s) | 22.7 |
| mms:zlm-int8dec | 1 | short | s32 | 0.69 | 0.63 | 283 | 285 | 285 | 0.985–1.002 | 0.48–0.48 | 3.68–3.95 | 0.997 | 1.01 | 0 (0.00 s) | 16.4 |
| mms:zlm-int8dec | 1 | short | whole | 0.70 | 0.68 | 283 | 306 | 306 | 0.552–0.558 | 2.03–2.26 | 2.03–2.26 | 0.560 | 1.01 | 0 (0.00 s) | 29.2 |
| mms:zlm-int8dec | 1 | medium | grow128 | 0.70 | 0.59 | 277 | 279 | 279 | 0.695–0.706 | 0.58–0.60 | 5.53–5.89 | 0.704 | 1.01 | 0 (0.00 s) | 11.4 |
| mms:zlm-int8dec | 1 | medium | s32 | 0.65 | 0.61 | 277 | 280 | 280 | 1.017–1.022 | 0.59–0.60 | 8.00–8.69 | 1.030 | 1.01 | 0 (0.00 s) | 7.8 |
| mms:zlm-int8dec | 1 | medium | whole | 0.68 | 0.64 | 283 | 393 | 393 | 0.589–0.603 | 4.62–5.01 | 4.62–5.01 | 0.600 | 1.01 | 0 (0.00 s) | 13.4 |
| mms:zlm-int8dec | 1 | long | grow128 | 0.67 | 0.61 | 282 | 307 | 307 | 0.690–0.699 | 1.04–1.12 | 13.70–15.45 | 0.705 | 1.01 | 0 (0.00 s) | 4.1 |
| mms:zlm-int8dec | 1 | long | s32 | 0.80 | 0.63 | 282 | 292 | 292 | 1.042–1.048 | 1.03–1.12 | 20.70–23.18 | 1.057 | 1.01 | 0 (0.00 s) | 2.7 |
| mms:zlm-int8dec | 2 | short | grow128 | 0.68 | 0.63 | 283 | 285 | 285 | 0.428–0.436 | 0.31–0.31 | 1.59–1.77 | 0.768 | 1.82 | 0 (0.00 s) | 38.2 |
| mms:zlm-int8dec | 2 | short | s32 | 0.67 | 0.64 | 283 | 285 | 285 | 0.593–0.606 | 0.30–0.31 | 2.21–2.39 | 1.065 | 1.79 | 0 (0.00 s) | 27.2 |
| mms:zlm-int8dec | 2 | short | whole | 0.70 | 0.63 | 283 | 306 | 306 | 0.317–0.325 | 1.16–1.31 | 1.16–1.31 | 0.582 | 1.82 | 0 (0.00 s) | 50.6 |
| mms:zlm-int8dec | 2 | medium | grow128 | 0.68 | 0.60 | 283 | 285 | 285 | 0.400–0.408 | 0.37–0.39 | 3.15–3.42 | 0.729 | 1.82 | 0 (0.00 s) | 19.7 |
| mms:zlm-int8dec | 2 | medium | s32 | 0.73 | 0.61 | 282 | 285 | 285 | 0.605–0.613 | 0.37–0.39 | 4.83–5.15 | 1.093 | 1.80 | 0 (0.00 s) | 13.0 |
| mms:zlm-int8dec | 2 | medium | whole | 0.71 | 0.62 | 283 | 393 | 393 | 0.346–0.361 | 2.73–2.99 | 2.73–2.99 | 0.639 | 1.84 | 0 (0.00 s) | 22.7 |
| mms:zlm-int8dec | 2 | long | grow128 | 0.67 | 0.60 | 283 | 307 | 307 | 0.387–0.391 | 0.64–0.68 | 7.70–8.65 | 0.712 | 1.83 | 0 (0.00 s) | 7.3 |
| mms:zlm-int8dec | 2 | long | s32 | 0.84 | 0.68 | 283 | 293 | 293 | 0.610–0.615 | 0.63–0.67 | 12.13–13.59 | 1.107 | 1.81 | 0 (0.00 s) | 4.7 |
| piper:af_ZA-google-medium | 1 | short | grow128 | 0.65 | 0.47 | 265 | 295 | 295 | 0.157–0.160 | 0.14–0.18 | 0.35–0.57 | 0.161 | 1.01 | 0 (0.00 s) | 141.4 |
| piper:af_ZA-google-medium | 1 | short | s32 | 0.67 | 0.46 | 264 | 264 | 264 | 0.207–0.211 | 0.14–0.18 | 0.47–0.75 | 0.211 | 1.01 | 0 (0.00 s) | 107.7 |
| piper:af_ZA-google-medium | 1 | short | whole | 0.69 | 0.49 | 284 | 314 | 314 | 0.128–0.136 | 0.29–0.48 | 0.29–0.48 | 0.131 | 1.01 | 0 (0.00 s) | 172.9 |
| piper:af_ZA-google-medium | 1 | medium | grow128 | 0.66 | 0.49 | 265 | 295 | 295 | 0.154–0.159 | 0.28–0.30 | 0.97–1.08 | 0.156 | 1.01 | 0 (0.00 s) | 65.2 |
| piper:af_ZA-google-medium | 1 | medium | s32 | 0.64 | 0.45 | 265 | 265 | 266 | 0.210–0.212 | 0.29–0.30 | 1.36–1.47 | 0.213 | 1.01 | 0 (0.00 s) | 47.6 |
| piper:af_ZA-google-medium | 1 | medium | whole | 0.65 | 0.47 | 284 | 388 | 388 | 0.129–0.145 | 0.83–1.00 | 0.83–1.00 | 0.134 | 1.01 | 0 (0.00 s) | 75.6 |
| piper:af_ZA-google-medium | 1 | long | grow128 | 0.65 | 0.50 | 263 | 302 | 302 | 0.159–0.163 | 0.86–0.86 | 2.91–2.92 | 0.163 | 1.01 | 0 (0.00 s) | 20.6 |
| piper:af_ZA-google-medium | 1 | long | s32 | 0.74 | 0.48 | 263 | 273 | 273 | 0.223–0.224 | 0.86–0.86 | 4.00–4.08 | 0.227 | 1.01 | 0 (0.00 s) | 14.8 |
| piper:af_ZA-google-medium | 1 | long | whole | 0.68 | 0.48 | 282 | 592 | 592 | 0.139–0.159 | 2.54–2.84 | 2.54–2.84 | 0.150 | 1.01 | 0 (0.00 s) | 22.3 |
| piper:af_ZA-google-medium | 2 | short | grow128 | 0.66 | 0.46 | 268 | 298 | 298 | 0.098–0.100 | 0.10–0.12 | 0.22–0.34 | 0.173 | 1.77 | 0 (0.00 s) | 229.5 |
| piper:af_ZA-google-medium | 2 | short | s32 | 0.65 | 0.46 | 268 | 268 | 268 | 0.126–0.135 | 0.09–0.12 | 0.30–0.45 | 0.227 | 1.78 | 0 (0.00 s) | 175.7 |
| piper:af_ZA-google-medium | 2 | short | whole | 0.65 | 0.47 | 287 | 316 | 316 | 0.080–0.082 | 0.18–0.29 | 0.18–0.29 | 0.143 | 1.78 | 0 (0.00 s) | 280.0 |
| piper:af_ZA-google-medium | 2 | medium | grow128 | 0.65 | 0.47 | 268 | 299 | 299 | 0.091–0.094 | 0.19–0.20 | 0.58–0.63 | 0.165 | 1.81 | 0 (0.00 s) | 110.5 |
| piper:af_ZA-google-medium | 2 | medium | s32 | 0.68 | 0.46 | 268 | 268 | 268 | 0.127–0.129 | 0.19–0.20 | 0.82–0.88 | 0.230 | 1.81 | 0 (0.00 s) | 79.0 |
| piper:af_ZA-google-medium | 2 | medium | whole | 0.65 | 0.48 | 287 | 391 | 391 | 0.076–0.087 | 0.49–0.60 | 0.49–0.60 | 0.145 | 1.84 | 0 (0.00 s) | 126.6 |
| piper:af_ZA-google-medium | 2 | long | grow128 | 0.65 | 0.47 | 267 | 305 | 305 | 0.090–0.093 | 0.53–0.53 | 1.65–1.66 | 0.168 | 1.83 | 0 (0.00 s) | 36.2 |
| piper:af_ZA-google-medium | 2 | long | s32 | 0.71 | 0.49 | 267 | 275 | 275 | 0.129–0.130 | 0.52–0.52 | 2.31–2.35 | 0.234 | 1.82 | 0 (0.00 s) | 25.7 |
| piper:af_ZA-google-medium | 2 | long | whole | 0.67 | 0.47 | 283 | 592 | 592 | 0.085–0.091 | 1.55–1.63 | 1.55–1.63 | 0.163 | 1.85 | 0 (0.00 s) | 37.7 |
| piper:fr_FR-siwis-medium | 1 | short | grow128 | 0.63 | 0.46 | 246 | 276 | 276 | 0.162–0.169 | 0.15–0.18 | 0.44–0.57 | 0.164 | 1.01 | 0 (0.00 s) | 138.1 |
| piper:fr_FR-siwis-medium | 1 | short | s32 | 0.61 | 0.45 | 245 | 245 | 245 | 0.208–0.216 | 0.15–0.18 | 0.57–0.75 | 0.211 | 1.01 | 0 (0.00 s) | 107.2 |
| piper:fr_FR-siwis-medium | 1 | short | whole | 0.65 | 0.49 | 245 | 294 | 294 | 0.129–0.142 | 0.35–0.51 | 0.35–0.51 | 0.134 | 1.01 | 0 (0.00 s) | 169.6 |
| piper:fr_FR-siwis-medium | 1 | medium | grow128 | 0.63 | 0.48 | 245 | 275 | 276 | 0.154–0.161 | 0.29–0.32 | 0.98–1.17 | 0.157 | 1.01 | 0 (0.00 s) | 61.2 |
| piper:fr_FR-siwis-medium | 1 | medium | s32 | 0.62 | 0.45 | 244 | 244 | 244 | 0.209–0.213 | 0.28–0.32 | 1.35–1.57 | 0.212 | 1.01 | 0 (0.00 s) | 45.3 |
| piper:fr_FR-siwis-medium | 1 | medium | whole | 0.62 | 0.45 | 245 | 377 | 377 | 0.129–0.148 | 0.82–1.08 | 0.82–1.08 | 0.134 | 1.01 | 0 (0.00 s) | 71.8 |
| piper:fr_FR-siwis-medium | 1 | long | grow128 | 0.64 | 0.48 | 245 | 296 | 296 | 0.159–0.163 | 0.80–0.87 | 2.66–2.89 | 0.163 | 1.01 | 0 (0.00 s) | 21.6 |
| piper:fr_FR-siwis-medium | 1 | long | s32 | 0.74 | 0.47 | 245 | 267 | 267 | 0.222–0.222 | 0.80–0.85 | 3.73–3.94 | 0.225 | 1.01 | 0 (0.00 s) | 15.6 |
| piper:fr_FR-siwis-medium | 1 | long | whole | 0.61 | 0.47 | 246 | 580 | 580 | 0.138–0.159 | 2.32–2.81 | 2.32–2.81 | 0.150 | 1.01 | 0 (0.00 s) | 23.4 |
| piper:fr_FR-siwis-medium | 2 | short | grow128 | 0.63 | 0.46 | 237 | 267 | 267 | 0.099–0.104 | 0.11–0.13 | 0.27–0.35 | 0.176 | 1.77 | 0 (0.00 s) | 225.1 |
| piper:fr_FR-siwis-medium | 2 | short | s32 | 0.63 | 0.45 | 239 | 240 | 240 | 0.132–0.134 | 0.11–0.12 | 0.36–0.46 | 0.230 | 1.77 | 0 (0.00 s) | 171.8 |
| piper:fr_FR-siwis-medium | 2 | short | whole | 0.65 | 0.48 | 239 | 288 | 288 | 0.080–0.085 | 0.21–0.30 | 0.21–0.30 | 0.143 | 1.78 | 0 (0.00 s) | 277.6 |
| piper:fr_FR-siwis-medium | 2 | medium | grow128 | 0.62 | 0.47 | 239 | 269 | 269 | 0.090–0.095 | 0.19–0.22 | 0.58–0.69 | 0.165 | 1.81 | 0 (0.00 s) | 104.6 |
| piper:fr_FR-siwis-medium | 2 | medium | s32 | 0.62 | 0.45 | 239 | 240 | 240 | 0.128–0.128 | 0.19–0.21 | 0.82–0.95 | 0.230 | 1.80 | 0 (0.00 s) | 74.5 |
| piper:fr_FR-siwis-medium | 2 | medium | whole | 0.63 | 0.47 | 240 | 371 | 371 | 0.077–0.089 | 0.49–0.65 | 0.49–0.65 | 0.147 | 1.84 | 0 (0.00 s) | 119.0 |
| piper:fr_FR-siwis-medium | 2 | long | grow128 | 0.63 | 0.49 | 239 | 290 | 290 | 0.090–0.093 | 0.49–0.53 | 1.51–1.64 | 0.168 | 1.84 | 0 (0.00 s) | 38.0 |
| piper:fr_FR-siwis-medium | 2 | long | s32 | 0.66 | 0.46 | 239 | 260 | 260 | 0.130–0.133 | 0.49–0.55 | 2.18–2.36 | 0.237 | 1.80 | 0 (0.00 s) | 26.4 |
| piper:fr_FR-siwis-medium | 2 | long | whole | 0.63 | 0.46 | 240 | 579 | 579 | 0.081–0.094 | 1.36–1.66 | 1.36–1.66 | 0.162 | 1.85 | 0 (0.00 s) | 39.7 |
| piper:ne_NP-chitwan-medium | 1 | short | grow128 | 0.63 | 0.47 | 245 | 263 | 263 | 0.164–0.170 | 0.16–0.16 | 0.39–0.46 | 0.166 | 1.01 | 0 (0.00 s) | 150.3 |
| piper:ne_NP-chitwan-medium | 1 | short | s32 | 0.65 | 0.48 | 245 | 245 | 245 | 0.214–0.218 | 0.16–0.17 | 0.53–0.58 | 0.217 | 1.01 | 0 (0.00 s) | 115.5 |
| piper:ne_NP-chitwan-medium | 1 | short | whole | 0.86 | 0.52 | 255 | 266 | 267 | 0.133–0.137 | 0.34–0.37 | 0.34–0.37 | 0.136 | 1.02 | 0 (0.00 s) | 184.7 |
| piper:ne_NP-chitwan-medium | 1 | medium | grow128 | 0.62 | 0.47 | 246 | 276 | 276 | 0.161–0.168 | 0.29–0.35 | 0.87–1.05 | 0.164 | 1.01 | 0 (0.00 s) | 67.0 |
| piper:ne_NP-chitwan-medium | 1 | medium | s32 | 0.62 | 0.47 | 245 | 245 | 245 | 0.218–0.223 | 0.29–0.35 | 1.20–1.42 | 0.221 | 1.01 | 0 (0.00 s) | 49.7 |
| piper:ne_NP-chitwan-medium | 1 | medium | whole | 0.61 | 0.45 | 254 | 359 | 359 | 0.138–0.147 | 0.76–0.93 | 0.76–0.93 | 0.141 | 1.01 | 0 (0.00 s) | 77.7 |
| piper:ne_NP-chitwan-medium | 1 | long | grow128 | 0.61 | 0.46 | 244 | 333 | 333 | 0.168–0.182 | 0.85–1.09 | 2.42–2.86 | 0.177 | 1.01 | 0 (0.00 s) | 22.7 |
| piper:ne_NP-chitwan-medium | 1 | long | s32 | 0.72 | 0.46 | 245 | 305 | 305 | 0.231–0.244 | 0.85–1.10 | 3.34–3.83 | 0.241 | 1.01 | 0 (0.00 s) | 16.8 |
| piper:ne_NP-chitwan-medium | 1 | long | whole | 0.63 | 0.45 | 256 | 594 | 594 | 0.152–0.183 | 2.19–2.87 | 2.19–2.87 | 0.168 | 1.00 | 0 (0.00 s) | 23.7 |
| piper:ne_NP-chitwan-medium | 2 | short | grow128 | 0.63 | 0.46 | 239 | 257 | 257 | 0.102–0.104 | 0.11–0.12 | 0.24–0.28 | 0.180 | 1.77 | 0 (0.00 s) | 243.7 |
| piper:ne_NP-chitwan-medium | 2 | short | s32 | 0.61 | 0.45 | 240 | 240 | 240 | 0.132–0.133 | 0.11–0.11 | 0.33–0.35 | 0.235 | 1.78 | 0 (0.00 s) | 187.0 |
| piper:ne_NP-chitwan-medium | 2 | short | whole | 0.61 | 0.50 | 250 | 261 | 261 | 0.081–0.086 | 0.20–0.23 | 0.20–0.23 | 0.144 | 1.75 | 0 (0.00 s) | 301.0 |
| piper:ne_NP-chitwan-medium | 2 | medium | grow128 | 0.62 | 0.47 | 237 | 267 | 267 | 0.095–0.102 | 0.20–0.23 | 0.53–0.61 | 0.174 | 1.81 | 0 (0.00 s) | 112.7 |
| piper:ne_NP-chitwan-medium | 2 | medium | s32 | 0.61 | 0.44 | 239 | 240 | 240 | 0.131–0.133 | 0.20–0.23 | 0.72–0.85 | 0.235 | 1.79 | 0 (0.00 s) | 82.9 |
| piper:ne_NP-chitwan-medium | 2 | medium | whole | 0.62 | 0.47 | 250 | 355 | 355 | 0.083–0.089 | 0.46–0.56 | 0.46–0.56 | 0.155 | 1.83 | 0 (0.00 s) | 128.0 |
| piper:ne_NP-chitwan-medium | 2 | long | grow128 | 0.62 | 0.47 | 239 | 329 | 329 | 0.096–0.108 | 0.51–0.70 | 1.39–1.69 | 0.184 | 1.80 | 0 (0.00 s) | 39.1 |
| piper:ne_NP-chitwan-medium | 2 | long | s32 | 0.68 | 0.45 | 237 | 297 | 297 | 0.136–0.147 | 0.52–0.70 | 1.97–2.31 | 0.257 | 1.81 | 0 (0.00 s) | 28.0 |
| piper:ne_NP-chitwan-medium | 2 | long | whole | 0.62 | 0.45 | 250 | 594 | 594 | 0.088–0.109 | 1.28–1.71 | 1.28–1.71 | 0.178 | 1.80 | 0 (0.00 s) | 40.2 |
| piper:si_LK-google-medium | 1 | short | grow128 | 0.65 | 0.49 | 266 | 296 | 296 | 0.158–0.174 | 0.17–0.18 | 0.51–0.58 | 0.161 | 1.01 | 0 (0.00 s) | 113.3 |
| piper:si_LK-google-medium | 1 | short | s32 | 0.64 | 0.46 | 264 | 264 | 264 | 0.208–0.209 | 0.18–0.19 | 0.68–0.77 | 0.210 | 1.01 | 0 (0.00 s) | 87.0 |
| piper:si_LK-google-medium | 1 | short | whole | 0.70 | 0.52 | 274 | 316 | 316 | 0.129–0.140 | 0.42–0.52 | 0.42–0.52 | 0.132 | 1.01 | 0 (0.00 s) | 138.3 |
| piper:si_LK-google-medium | 1 | medium | grow128 | 0.65 | 0.48 | 265 | 295 | 295 | 0.158–0.158 | 0.32–0.34 | 1.13–1.22 | 0.159 | 1.01 | 0 (0.00 s) | 56.0 |
| piper:si_LK-google-medium | 1 | medium | s32 | 0.66 | 0.49 | 266 | 266 | 266 | 0.212–0.215 | 0.32–0.34 | 1.53–1.65 | 0.215 | 1.01 | 0 (0.00 s) | 41.3 |
| piper:si_LK-google-medium | 1 | medium | whole | 0.65 | 0.45 | 272 | 399 | 399 | 0.131–0.148 | 0.94–1.14 | 0.94–1.14 | 0.136 | 1.01 | 0 (0.00 s) | 65.4 |
| piper:si_LK-google-medium | 1 | long | grow128 | 0.65 | 0.48 | 264 | 307 | 307 | 0.159–0.163 | 0.75–1.15 | 2.52–3.72 | 0.164 | 1.01 | 0 (0.00 s) | 19.2 |
| piper:si_LK-google-medium | 1 | long | s32 | 0.82 | 0.49 | 263 | 279 | 279 | 0.222–0.226 | 0.75–1.17 | 3.50–5.16 | 0.227 | 1.01 | 0 (0.00 s) | 13.9 |
| piper:si_LK-google-medium | 2 | short | grow128 | 0.64 | 0.48 | 268 | 298 | 298 | 0.095–0.102 | 0.12–0.13 | 0.31–0.35 | 0.172 | 1.79 | 0 (0.00 s) | 188.7 |
| piper:si_LK-google-medium | 2 | short | s32 | 0.66 | 0.49 | 268 | 268 | 268 | 0.127–0.128 | 0.12–0.13 | 0.42–0.46 | 0.225 | 1.78 | 0 (0.00 s) | 143.1 |
| piper:si_LK-google-medium | 2 | short | whole | 0.65 | 0.49 | 278 | 320 | 320 | 0.079–0.084 | 0.26–0.31 | 0.26–0.31 | 0.143 | 1.80 | 0 (0.00 s) | 227.1 |
| piper:si_LK-google-medium | 2 | medium | grow128 | 0.64 | 0.50 | 268 | 298 | 298 | 0.093–0.095 | 0.21–0.22 | 0.65–0.71 | 0.168 | 1.82 | 0 (0.00 s) | 95.4 |
| piper:si_LK-google-medium | 2 | medium | s32 | 0.71 | 0.48 | 266 | 266 | 266 | 0.129–0.131 | 0.21–0.23 | 0.93–0.98 | 0.234 | 1.81 | 0 (0.00 s) | 67.9 |
| piper:si_LK-google-medium | 2 | medium | whole | 0.67 | 0.47 | 277 | 404 | 404 | 0.078–0.089 | 0.55–0.69 | 0.55–0.69 | 0.148 | 1.84 | 0 (0.00 s) | 109.3 |
| piper:si_LK-google-medium | 2 | long | grow128 | 0.69 | 0.47 | 269 | 312 | 312 | 0.090–0.093 | 0.45–0.70 | 1.41–2.13 | 0.168 | 1.83 | 0 (0.00 s) | 33.9 |
| piper:si_LK-google-medium | 2 | long | s32 | 0.81 | 0.49 | 269 | 283 | 283 | 0.130–0.132 | 0.45–0.70 | 2.05–3.02 | 0.237 | 1.81 | 0 (0.00 s) | 23.7 |
| piper:sw_CD-lanfrica-medium | 1 | short | grow128 | 0.62 | 0.45 | 244 | 274 | 274 | 0.161–0.164 | 0.15–0.18 | 0.46–0.60 | 0.160 | 1.01 | 0 (0.00 s) | 129.9 |
| piper:sw_CD-lanfrica-medium | 1 | short | s32 | 0.63 | 0.47 | 245 | 245 | 245 | 0.207–0.209 | 0.15–0.18 | 0.58–0.81 | 0.206 | 1.01 | 0 (0.00 s) | 100.7 |
| piper:sw_CD-lanfrica-medium | 1 | short | whole | 0.65 | 0.47 | 254 | 297 | 297 | 0.129–0.139 | 0.37–0.54 | 0.37–0.54 | 0.132 | 1.01 | 0 (0.00 s) | 158.0 |
| piper:sw_CD-lanfrica-medium | 1 | medium | grow128 | 0.62 | 0.46 | 244 | 274 | 274 | 0.154–0.159 | 0.27–0.36 | 0.92–1.31 | 0.156 | 1.01 | 0 (0.00 s) | 58.9 |
| piper:sw_CD-lanfrica-medium | 1 | medium | s32 | 0.62 | 0.45 | 245 | 245 | 245 | 0.211–0.213 | 0.27–0.36 | 1.22–1.77 | 0.213 | 1.01 | 0 (0.00 s) | 43.1 |
| piper:sw_CD-lanfrica-medium | 1 | medium | whole | 0.66 | 0.48 | 254 | 390 | 390 | 0.130–0.145 | 0.75–1.21 | 0.75–1.21 | 0.135 | 1.01 | 0 (0.00 s) | 68.4 |
| piper:sw_CD-lanfrica-medium | 1 | long | grow128 | 0.63 | 0.48 | 246 | 302 | 302 | 0.159–0.163 | 0.87–0.99 | 2.87–3.22 | 0.163 | 1.01 | 0 (0.00 s) | 19.7 |
| piper:sw_CD-lanfrica-medium | 1 | long | s32 | 0.76 | 0.51 | 245 | 273 | 273 | 0.221–0.224 | 0.87–0.97 | 3.99–4.44 | 0.226 | 1.01 | 0 (0.00 s) | 14.2 |
| piper:sw_CD-lanfrica-medium | 2 | short | grow128 | 0.63 | 0.45 | 238 | 268 | 268 | 0.096–0.098 | 0.10–0.13 | 0.28–0.36 | 0.169 | 1.79 | 0 (0.00 s) | 217.1 |
| piper:sw_CD-lanfrica-medium | 2 | short | s32 | 0.63 | 0.46 | 239 | 240 | 240 | 0.124–0.137 | 0.10–0.12 | 0.36–0.48 | 0.225 | 1.78 | 0 (0.00 s) | 162.3 |
| piper:sw_CD-lanfrica-medium | 2 | short | whole | 0.62 | 0.47 | 249 | 292 | 292 | 0.079–0.083 | 0.22–0.32 | 0.22–0.32 | 0.143 | 1.79 | 0 (0.00 s) | 257.2 |
| piper:sw_CD-lanfrica-medium | 2 | medium | grow128 | 0.64 | 0.48 | 239 | 270 | 270 | 0.089–0.093 | 0.18–0.23 | 0.54–0.75 | 0.164 | 1.83 | 0 (0.00 s) | 101.3 |
| piper:sw_CD-lanfrica-medium | 2 | medium | s32 | 0.65 | 0.47 | 239 | 240 | 240 | 0.129–0.132 | 0.19–0.23 | 0.76–1.08 | 0.232 | 1.79 | 0 (0.00 s) | 70.4 |
| piper:sw_CD-lanfrica-medium | 2 | medium | whole | 0.63 | 0.46 | 249 | 385 | 385 | 0.078–0.086 | 0.45–0.72 | 0.45–0.72 | 0.146 | 1.84 | 0 (0.00 s) | 114.4 |
| piper:sw_CD-lanfrica-medium | 2 | long | grow128 | 0.63 | 0.46 | 239 | 296 | 296 | 0.091–0.093 | 0.52–0.61 | 1.65–1.85 | 0.170 | 1.83 | 0 (0.00 s) | 34.3 |
| piper:sw_CD-lanfrica-medium | 2 | long | s32 | 0.76 | 0.46 | 240 | 266 | 266 | 0.131–0.132 | 0.53–0.59 | 2.37–2.61 | 0.239 | 1.82 | 0 (0.00 s) | 24.1 |
| piper:ur_PK-fasih-medium | 1 | short | grow128 | 0.49 | 0.29 | 261 | 281 | 281 | 0.169–0.172 | 0.14–0.17 | 0.34–0.49 | 0.169 | 1.01 | 0 (0.00 s) | 167.5 |
| piper:ur_PK-fasih-medium | 1 | short | s32 | 0.49 | 0.28 | 273 | 273 | 273 | 0.209–0.213 | 0.14–0.17 | 0.45–0.61 | 0.212 | 1.01 | 0 (0.00 s) | 133.8 |
| piper:ur_PK-fasih-medium | 1 | short | whole | 0.55 | 0.33 | 269 | 286 | 286 | 0.133–0.139 | 0.28–0.40 | 0.28–0.40 | 0.136 | 1.01 | 0 (0.00 s) | 208.2 |
| piper:ur_PK-fasih-medium | 1 | medium | grow128 | 0.49 | 0.28 | 261 | 309 | 309 | 0.160–0.166 | 0.29–0.35 | 0.91–1.11 | 0.163 | 1.01 | 0 (0.00 s) | 66.3 |
| piper:ur_PK-fasih-medium | 1 | medium | s32 | 0.48 | 0.28 | 272 | 281 | 281 | 0.221–0.224 | 0.29–0.36 | 1.25–1.50 | 0.223 | 1.01 | 0 (0.00 s) | 48.4 |
| piper:ur_PK-fasih-medium | 1 | medium | whole | 0.49 | 0.28 | 280 | 406 | 406 | 0.137–0.157 | 0.78–1.05 | 0.78–1.05 | 0.143 | 1.01 | 0 (0.00 s) | 75.6 |
| piper:ur_PK-fasih-medium | 1 | long | grow128 | 0.49 | 0.30 | 261 | 464 | 464 | 0.169–0.179 | 0.85–1.28 | 2.51–3.50 | 0.177 | 1.01 | 0 (0.00 s) | 20.0 |
| piper:ur_PK-fasih-medium | 1 | long | s32 | 0.61 | 0.30 | 261 | 436 | 436 | 0.229–0.245 | 0.85–1.37 | 3.40–4.78 | 0.242 | 1.01 | 0 (0.00 s) | 14.7 |
| piper:ur_PK-fasih-medium | 2 | short | grow128 | 0.51 | 0.30 | 249 | 274 | 274 | 0.107–0.111 | 0.10–0.12 | 0.21–0.32 | 0.186 | 1.76 | 0 (0.00 s) | 265.0 |
| piper:ur_PK-fasih-medium | 2 | short | s32 | 0.49 | 0.27 | 238 | 240 | 240 | 0.132–0.136 | 0.10–0.12 | 0.28–0.38 | 0.236 | 1.78 | 0 (0.00 s) | 211.8 |
| piper:ur_PK-fasih-medium | 2 | short | whole | 0.49 | 0.27 | 262 | 280 | 280 | 0.083–0.089 | 0.17–0.24 | 0.17–0.24 | 0.146 | 1.75 | 0 (0.00 s) | 334.6 |
| piper:ur_PK-fasih-medium | 2 | medium | grow128 | 0.48 | 0.27 | 250 | 295 | 295 | 0.095–0.097 | 0.20–0.23 | 0.54–0.65 | 0.172 | 1.81 | 0 (0.00 s) | 112.0 |
| piper:ur_PK-fasih-medium | 2 | medium | s32 | 0.49 | 0.27 | 251 | 260 | 260 | 0.131–0.134 | 0.20–0.23 | 0.74–0.90 | 0.236 | 1.79 | 0 (0.00 s) | 81.0 |
| piper:ur_PK-fasih-medium | 2 | medium | whole | 0.49 | 0.27 | 247 | 381 | 381 | 0.083–0.095 | 0.47–0.64 | 0.47–0.64 | 0.156 | 1.83 | 0 (0.00 s) | 125.0 |
| piper:ur_PK-fasih-medium | 2 | long | grow128 | 0.50 | 0.28 | 250 | 451 | 451 | 0.098–0.105 | 0.53–0.81 | 1.45–2.05 | 0.183 | 1.80 | 0 (0.00 s) | 34.4 |
| piper:ur_PK-fasih-medium | 2 | long | s32 | 0.62 | 0.28 | 251 | 412 | 412 | 0.136–0.147 | 0.54–0.89 | 2.01–2.86 | 0.252 | 1.78 | 0 (0.00 s) | 24.6 |
| piper:vi_VN-vais1000-medium | 1 | short | grow128 | 0.63 | 0.46 | 244 | 262 | 262 | 0.173–0.186 | 0.14–0.17 | 0.33–0.42 | 0.176 | 1.01 | 0 (0.00 s) | 172.0 |
| piper:vi_VN-vais1000-medium | 1 | short | s32 | 0.64 | 0.46 | 244 | 244 | 244 | 0.216–0.220 | 0.13–0.17 | 0.41–0.54 | 0.217 | 1.01 | 0 (0.00 s) | 139.2 |
| piper:vi_VN-vais1000-medium | 1 | short | whole | 0.65 | 0.48 | 254 | 266 | 266 | 0.140–0.141 | 0.25–0.35 | 0.25–0.35 | 0.140 | 1.01 | 0 (0.00 s) | 215.8 |
| piper:vi_VN-vais1000-medium | 1 | medium | grow128 | 0.63 | 0.45 | 246 | 276 | 276 | 0.166–0.176 | 0.27–0.32 | 0.77–0.89 | 0.170 | 1.01 | 0 (0.00 s) | 78.7 |
| piper:vi_VN-vais1000-medium | 1 | medium | s32 | 0.63 | 0.46 | 244 | 244 | 244 | 0.221–0.222 | 0.27–0.31 | 1.02–1.20 | 0.222 | 1.01 | 0 (0.00 s) | 60.1 |
| piper:vi_VN-vais1000-medium | 1 | medium | whole | 0.62 | 0.46 | 253 | 318 | 318 | 0.141–0.154 | 0.65–0.77 | 0.65–0.77 | 0.145 | 1.01 | 0 (0.00 s) | 92.2 |
| piper:vi_VN-vais1000-medium | 1 | long | grow128 | 0.63 | 0.48 | 245 | 298 | 298 | 0.173–0.179 | 0.84–0.90 | 2.33–2.45 | 0.178 | 1.01 | 0 (0.00 s) | 25.1 |
| piper:vi_VN-vais1000-medium | 1 | long | s32 | 0.66 | 0.46 | 244 | 267 | 267 | 0.234–0.235 | 0.82–0.88 | 3.16–3.22 | 0.237 | 1.01 | 0 (0.00 s) | 18.8 |
| piper:vi_VN-vais1000-medium | 1 | long | whole | 0.63 | 0.44 | 254 | 530 | 530 | 0.154–0.175 | 2.07–2.39 | 2.07–2.39 | 0.166 | 1.01 | 0 (0.00 s) | 26.9 |
| piper:vi_VN-vais1000-medium | 2 | short | grow128 | 0.63 | 0.46 | 239 | 258 | 258 | 0.107–0.116 | 0.10–0.12 | 0.20–0.26 | 0.188 | 1.76 | 0 (0.00 s) | 279.6 |
| piper:vi_VN-vais1000-medium | 2 | short | s32 | 0.63 | 0.45 | 240 | 240 | 240 | 0.135–0.137 | 0.10–0.12 | 0.25–0.35 | 0.237 | 1.75 | 0 (0.00 s) | 220.8 |
| piper:vi_VN-vais1000-medium | 2 | short | whole | 0.63 | 0.46 | 248 | 260 | 260 | 0.086–0.091 | 0.16–0.22 | 0.16–0.22 | 0.152 | 1.76 | 0 (0.00 s) | 345.8 |
| piper:vi_VN-vais1000-medium | 2 | medium | grow128 | 0.63 | 0.46 | 239 | 270 | 270 | 0.101–0.112 | 0.18–0.21 | 0.47–0.54 | 0.185 | 1.79 | 0 (0.00 s) | 128.3 |
| piper:vi_VN-vais1000-medium | 2 | medium | s32 | 0.64 | 0.46 | 239 | 240 | 240 | 0.135–0.136 | 0.19–0.21 | 0.62–0.73 | 0.240 | 1.79 | 0 (0.00 s) | 98.3 |
| piper:vi_VN-vais1000-medium | 2 | medium | whole | 0.63 | 0.46 | 248 | 313 | 313 | 0.085–0.093 | 0.39–0.47 | 0.39–0.47 | 0.158 | 1.81 | 0 (0.00 s) | 151.7 |
| piper:vi_VN-vais1000-medium | 2 | long | grow128 | 0.63 | 0.46 | 239 | 292 | 292 | 0.101–0.104 | 0.52–0.55 | 1.36–1.43 | 0.188 | 1.83 | 0 (0.00 s) | 43.0 |
| piper:vi_VN-vais1000-medium | 2 | long | s32 | 0.64 | 0.45 | 239 | 262 | 262 | 0.139–0.141 | 0.51–0.54 | 1.90–1.90 | 0.252 | 1.80 | 0 (0.00 s) | 31.6 |
| piper:vi_VN-vais1000-medium | 2 | long | whole | 0.63 | 0.48 | 248 | 528 | 528 | 0.091–0.103 | 1.23–1.41 | 1.23–1.41 | 0.179 | 1.83 | 0 (0.00 s) | 45.4 |

Lengths: short 6-8, medium 16-19, long 54-59 English words (results/boards/bench_texts.json), translated by the shipped MT. Modes: whole = one-pass; s32 = 32-frame windows; grow128 = 32, 64, then 128-frame windows (default).

Cases that did not finish: long whole, killed (SIGKILL) inside the memory limit: mms:dzo (1t), mms:dzo (2t), piper:ur_PK-fasih-medium (1t), piper:ur_PK-fasih-medium (2t), piper:sw_CD-lanfrica-medium (1t), piper:sw_CD-lanfrica-medium (2t), mms:zlm (1t), mms:zlm (2t), mms:mya (1t), mms:mya (2t), piper:si_LK-google-medium (1t), piper:si_LK-google-medium (2t), mms:dzo-int8dec (1t), mms:dzo-int8dec (2t), mms:zlm-int8dec (1t), mms:zlm-int8dec (2t), mms:mya-int8dec (1t), mms:mya-int8dec (2t); medium whole, crashed (SIGABRT): espeak:my (1t); long whole, crashed (SIGABRT): espeak:my (1t). The container's OOM counter was not recorded in this run (added to the harness since); a SIGKILL with no other cause inside a memory-capped container is the out-of-memory killer, as in the memory-cap test (NODE_MEMORY.md). Reproduced outside the harness: espeak-ng -v my stopped with '*** buffer overflow detected ***: terminated' on 3 of 13 Burmese texts (medium #3, 104 characters, long #1, 333 characters, long #2, 197 characters) - results/node/espeak_my_crash.json.

Caveat on the texts: Burmese long sentence 2 is 197 characters against 333 for sentence 1, while the English is 54 against 59 words. The translation may have dropped a clause, so that language's long-sentence numbers rest partly on a shorter text (the scorecard uses medium sentences).

*Chart in the HTML version: Per-voice real-time factor on the PC stand-in (lower is faster); keep-up limits are in the scorecard*


### 3.7 Sustained load (thermal soak) - SIMULATED

piper:sw_CD-lanfrica-medium, 2 threads, 1800 s, 2002 sentences: RTF p50 0.089, first 10% 0.089, last 10% 0.089 (drift x1.000). Temperature sensors: none readable in this environment.

*Chart in the HTML version: RTF during the sustained-load run*


### 3.8 Trace-driven node runs on the boards (real voice, hub traffic replayed from the simulated run)

| Board | Kind | Language | Voice | Threads | Steady RSS (MB) | Peak RSS (MB) | Synthesis RTF p50 | Synthesis RTF p90 | Arrival -> first chunk ready p50–p90 (s) | Arrival -> audio starts p50–p90 (s) | Skipped | Sped up | Underruns | Backlog p50 / max (s) | CPU s per audio s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pc-container-2c | simulated | Swahili | piper:sw_CD-lanfrica-medium | 2 | 243 | 248 | 0.092 | 0.104 | 0.13–0.21 | 0.28–3.98 | 24/322 | 61 | 0 | 1.9–9.7 | 0.169 |
| pc-container-2c | simulated | Burmese | mms:mya | 2 | 282 | 295 | 0.487 | 0.530 | 0.38–0.47 | 1.73–4.95 | 103/322 | 78 | 0 | 3.1–10.7 | 0.933 |

sim/node.py --trace: the translated segments of the simulated hub run arrive at their recorded times; the node speaks them with its real voice. Audio start includes waiting behind earlier speech. RSS is the process high-water mark; the container's memory.peak also counts page cache and is not shown. Projected boards have no node run.


### 3.9 Scale: 1-30 nodes, multicast vs unicast - SIMULATED (replayed hub, mock TTS)

| Mode | Nodes | Hub datagrams sent | Hub process CPU % | Hub network threads CPU (s) | Send queue max | Delivered | Lost | Duplicates dropped | First-copy delay p50 (ms) | Worst node p99 (ms) | Skipped (speech too long) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mcast | 1 | 3840 | 0.59 | 0.30 | 21 | 46 | 0 | 92 | 0.30 | 0.40 | 0/46 |
| mcast | 5 | 3840 | 0.61 | 0.41 | 21 | 230 | 0 | 460 | 0.30 | 0.80 | 7/230 |
| mcast | 10 | 3840 | 0.69 | 0.59 | 21 | 460 | 0 | 920 | 0.30 | 0.70 | 21/460 |
| mcast | 30 | 3840 | 0.92 | 1.14 | 21 | 1380 | 0 | 2760 | 0.40 | 4.40 | 63/1380 |
| ucast | 1 | 383 | 0.56 | 0.19 | 21 | 46 | 0 | 92 | 0.30 | 0.50 | 0/46 |
| ucast | 5 | 1913 | 0.58 | 0.34 | 21 | 230 | 0 | 460 | 0.30 | 0.50 | 7/230 |
| ucast | 10 | 3824 | 0.67 | 0.52 | 21 | 460 | 0 | 920 | 0.30 | 0.50 | 21/460 |
| ucast | 30 | 11475 | 0.93 | 1.13 | 21 | 1380 | 0 | 2760 | 0.30 | 5.20 | 63/1380 |

Replay of 240 s of the simulated hub run; hub container 1 CPU. Delays are container bridge delays (no Wi-Fi). Multicast sends each datagram once whatever the node count; unicast sends one copy per subscriber.

*Chart in the HTML version: Hub transmissions vs node count*


### 3.10 Network faults - SIMULATED (10 nodes, tc netem on the hub, iptables loss per node)

| Setting | Hub netem | Per-node loss | Repeats | NACK | Mode | Gaps seen | NACKs sent | Repaired by NACK | Filled by a later copy | Lost | Lost % | Duplicates | Repair latency p50 (s) | Repair p90, worst node (s) | Repair max (s) | Delivery p50 (ms) | Delivery p99, worst node (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | — | 0.00 | 3 | on | mcast | 0 | 0 | 0 | 0 | 0 | 0.00 | 560 | — | — | — | 0.3 | 1.8 |
| loss01 | — | 0.01 | 3 | on | mcast | 0 | 0 | 0 | 0 | 0 | 0.00 | 552 | — | — | — | 0.3 | 0.5 |
| loss05 | — | 0.05 | 3 | on | mcast | 1 | 0 | 0 | 1 | 0 | 0.00 | 518 | 0.00 | 0.00 | 0.00 | 0.3 | 0.6 |
| loss10 | — | 0.10 | 3 | on | mcast | 0 | 0 | 0 | 0 | 0 | 0.00 | 491 | — | — | — | 0.3 | 0.5 |
| loss20 | — | 0.20 | 3 | on | mcast | 2 | 2 | 1 | 1 | 0 | 0.00 | 413 | 0.02 | 0.40 | 0.40 | 0.3 | 1.7 |
| burst | loss gemodel 2% 30% 70% 0.1% | 0.00 | 3 | on | mcast | 2 | 2 | 2 | 0 | 0 | 0.00 | 520 | 0.15 | 0.15 | 0.15 | 0.3 | 0.6 |
| jitter_loss02 | delay 50ms 30ms | 0.02 | 3 | on | mcast | 5 | 0 | 0 | 5 | 0 | 0.00 | 544 | 0.02 | 0.04 | 0.04 | 42.5 | 80.4 |
| dtim_loss05 | delay 102ms 102ms | 0.05 | 3 | on | mcast | 5 | 0 | 0 | 5 | 0 | 0.00 | 519 | 0.03 | 0.05 | 0.05 | 52.8 | 203.6 |
| rate1mbit_loss05 | rate 1mbit | 0.05 | 3 | on | mcast | 0 | 0 | 0 | 0 | 0 | 0.00 | 512 | — | — | — | 3.0 | 12.1 |
| loss05_norel | — | 0.05 | 1 | off | mcast | 18 | 0 | 0 | 0 | 18 | 6.43 | 0 | — | — | — | 0.3 | 0.6 |
| loss05_repeats_only | — | 0.05 | 3 | off | mcast | 0 | 0 | 0 | 0 | 0 | 0.00 | 514 | — | — | — | 0.3 | 1.4 |
| loss05_nack_only | — | 0.05 | 1 | on | mcast | 17 | 18 | 17 | 0 | 0 | 0.00 | 0 | 0.15 | 0.42 | 0.42 | 0.3 | 0.6 |
| loss20_nack_only | — | 0.20 | 1 | on | mcast | 57 | 69 | 57 | 0 | 0 | 0.00 | 0 | 0.15 | 0.43 | 0.65 | 0.3 | 0.6 |
| ucast_loss05 | — | 0.05 | 3 | on | ucast | 1 | 0 | 0 | 1 | 0 | 0.00 | 511 | 0.03 | 0.03 | 0.03 | 0.3 | 0.6 |

'Lost' = a segment a node never received within the 2 s give-up time (it was skipped). Gaps include heartbeat-detected tails.

*Chart in the HTML version: Residual loss per network setting*


## 4. Boards


### 4.1 Scorecard: one row per voice, one column per board

Cell = RTF p90 for medium sentences (16-19 English words; hub segments are at most 24), default streaming, the board's largest tested thread count up to 2 / first audio p50 / peak RSS while synthesising, and pass/fail against the keep-up RTF the language needs (1 / (speech-length ratio x speaking share), from doc_facts.json). Projected cells are ranges, shaded and marked (P); a projected cell passes only if its slow end passes.

| Voice | Language | Needed RTF | pc-container-2c (simulated) | projected-cubie-a7z (projected) | projected-pi-zero2w (projected) | projected-pi5 (projected) | projected-radxa-zero3w (projected) |
|---|---|---|---|---|---|---|---|
| piper:ne_NP-chitwan-medium | Nepali | 0.97 | 0.102 / 0.20 s / 267 MB  ✔ pass | 0.288–0.526 / 0.56–1.02 s / 267 MB  ✔ pass (P) | 2.311–3.787 / 4.47–7.32 s / 267 MB  ✘ fail (P) | 0.240–0.395 / 0.46–0.76 s / 267 MB  ✔ pass (P) | 0.539–0.988 / 1.04–1.91 s / 267 MB  ? uncertain (P) |
| mms:dzo | Dzongkha | 1.00 | 0.506 / 0.44 s / 333 MB  ✔ pass | 1.432–2.616 / 1.26–2.30 s / 333 MB  ✘ fail (P) | 11.489–18.827 / 10.09–16.53 s / 333 MB  ✘ fail (P) | 1.194–1.964 / 1.05–1.72 s / 333 MB  ✘ fail (P) | 2.682–4.909 / 2.35–4.31 s / 333 MB  ✘ fail (P) |
| piper:ur_PK-fasih-medium | Urdu | 1.01 | 0.097 / 0.20 s / 295 MB  ✔ pass | 0.275–0.503 / 0.57–1.04 s / 295 MB  ✔ pass (P) | 2.209–3.620 / 4.57–7.48 s / 295 MB  ✘ fail (P) | 0.230–0.378 / 0.47–0.78 s / 295 MB  ✔ pass (P) | 0.516–0.944 / 1.07–1.95 s / 295 MB  ✔ pass (P) |
| piper:af_ZA-google-medium | Afrikaans | 1.00 | 0.094 / 0.19 s / 299 MB  ✔ pass | 0.266–0.485 / 0.55–1.00 s / 299 MB  ✔ pass (P) | 2.131–3.493 / 4.39–7.19 s / 299 MB  ✘ fail (P) | 0.222–0.364 / 0.46–0.75 s / 299 MB  ✔ pass (P) | 0.498–0.911 / 1.02–1.88 s / 299 MB  ✔ pass (P) |
| piper:sw_CD-lanfrica-medium | Swahili | 0.76 | 0.093 / 0.18 s / 270 MB  ✔ pass | 0.263–0.480 / 0.52–0.95 s / 270 MB  ✔ pass (P) | 2.109–3.456 / 4.17–6.84 s / 270 MB  ✘ fail (P) | 0.219–0.360 / 0.43–0.71 s / 270 MB  ✔ pass (P) | 0.492–0.901 / 0.97–1.78 s / 270 MB  ? uncertain (P) |
| piper:fr_FR-siwis-medium | French | 1.01 | 0.095 / 0.19 s / 269 MB  ✔ pass | 0.270–0.493 / 0.54–1.00 s / 269 MB  ✔ pass (P) | 2.163–3.545 / 4.37–7.16 s / 269 MB  ✘ fail (P) | 0.225–0.370 / 0.45–0.75 s / 269 MB  ✔ pass (P) | 0.505–0.924 / 1.02–1.87 s / 269 MB  ✔ pass (P) |
| mms:zlm | Malay | 0.92 | 0.512 / 0.43 s / 341 MB  ✔ pass | 1.449–2.647 / 1.23–2.25 s / 341 MB  ✘ fail (P) | 11.620–19.043 / 9.87–16.17 s / 341 MB  ✘ fail (P) | 1.208–1.986 / 1.03–1.69 s / 341 MB  ✘ fail (P) | 2.713–4.965 / 2.30–4.22 s / 341 MB  ✘ fail (P) |
| mms:mya | Burmese | 0.79 | 0.517 / 0.43 s / 332 MB  ✔ pass | 1.464–2.674 / 1.23–2.25 s / 332 MB  ✘ fail (P) | 11.743–19.244 / 9.86–16.16 s / 332 MB  ✘ fail (P) | 1.221–2.007 / 1.03–1.69 s / 332 MB  ✘ fail (P) | 2.742–5.018 / 2.30–4.21 s / 332 MB  ✘ fail (P) |
| piper:si_LK-google-medium | Sinhala | 1.00 | 0.095 / 0.21 s / 298 MB  ✔ pass | 0.270–0.493 / 0.60–1.09 s / 298 MB  ✔ pass (P) | 2.163–3.545 / 4.78–7.84 s / 298 MB  ✘ fail (P) | 0.225–0.370 / 0.50–0.82 s / 298 MB  ✔ pass (P) | 0.505–0.924 / 1.12–2.04 s / 298 MB  ✔ pass (P) |
| piper:vi_VN-vais1000-medium | Vietnamese | 1.02 | 0.112 / 0.18 s / 270 MB  ✔ pass | 0.318–0.581 / 0.52–0.95 s / 270 MB  ✔ pass (P) | 2.549–4.178 / 4.19–6.87 s / 270 MB  ✘ fail (P) | 0.265–0.436 / 0.44–0.72 s / 270 MB  ✔ pass (P) | 0.595–1.089 / 0.98–1.79 s / 270 MB  ? uncertain (P) |
| mms:dzo-int8dec | Dzongkha | 1.00 | 0.404 / 0.40 s / 285 MB  ✔ pass | 1.142–2.087 / 1.12–2.04 s / 285 MB  ✘ fail (P) | 9.162–15.014 / 8.97–14.71 s / 285 MB  ✘ fail (P) | 0.953–1.566 / 0.93–1.53 s / 285 MB  ? uncertain (P) | 2.139–3.915 / 2.10–3.83 s / 285 MB  ✘ fail (P) |
| mms:zlm-int8dec | Malay | 0.92 | 0.408 / 0.37 s / 285 MB  ✔ pass | 1.153–2.107 / 1.05–1.93 s / 285 MB  ✘ fail (P) | 9.252–15.163 / 8.46–13.86 s / 285 MB  ✘ fail (P) | 0.962–1.581 / 0.88–1.45 s / 285 MB  ✘ fail (P) | 2.160–3.954 / 1.97–3.61 s / 285 MB  ✘ fail (P) |
| mms:mya-int8dec | Burmese | 0.79 | 0.408 / 0.38 s / 285 MB  ✔ pass | 1.154–2.109 / 1.06–1.95 s / 285 MB  ✘ fail (P) | 9.259–15.174 / 8.54–13.99 s / 285 MB  ✘ fail (P) | 0.963–1.583 / 0.89–1.46 s / 285 MB  ✘ fail (P) | 2.162–3.957 / 1.99–3.65 s / 285 MB  ✘ fail (P) |
| espeak:ne | Nepali | 0.97 | 0.004 / 0.02 s / 32 MB  ✔ pass | 0.011–0.019 / 0.07–0.12 s / 32 MB  ✔ pass (P) | 0.084–0.138 / 0.53–0.87 s / 32 MB  ✔ pass (P) | 0.009–0.014 / 0.06–0.09 s / 32 MB  ✔ pass (P) | 0.020–0.036 / 0.12–0.23 s / 32 MB  ✔ pass (P) |
| espeak:ur | Urdu | 1.01 | 0.004 / 0.02 s / 32 MB  ✔ pass | 0.011–0.021 / 0.07–0.13 s / 32 MB  ✔ pass (P) | 0.091–0.149 / 0.56–0.92 s / 32 MB  ✔ pass (P) | 0.009–0.015 / 0.06–0.10 s / 32 MB  ✔ pass (P) | 0.021–0.039 / 0.13–0.24 s / 32 MB  ✔ pass (P) |
| espeak:af | Afrikaans | 1.00 | 0.004 / 0.02 s / 32 MB  ✔ pass | 0.011–0.020 / 0.07–0.12 s / 32 MB  ✔ pass (P) | 0.086–0.141 / 0.54–0.88 s / 32 MB  ✔ pass (P) | 0.009–0.015 / 0.06–0.09 s / 32 MB  ✔ pass (P) | 0.020–0.037 / 0.13–0.23 s / 32 MB  ✔ pass (P) |
| espeak:sw | Swahili | 0.76 | 0.003 / 0.02 s / 33 MB  ✔ pass | 0.010–0.018 / 0.07–0.13 s / 33 MB  ✔ pass (P) | 0.077–0.127 / 0.55–0.91 s / 33 MB  ✔ pass (P) | 0.008–0.013 / 0.06–0.09 s / 33 MB  ✔ pass (P) | 0.018–0.033 / 0.13–0.24 s / 33 MB  ✔ pass (P) |
| espeak:fr-fr | French | 1.01 | 0.004 / 0.02 s / 32 MB  ✔ pass | 0.011–0.020 / 0.06–0.11 s / 32 MB  ✔ pass (P) | 0.088–0.145 / 0.50–0.82 s / 32 MB  ✔ pass (P) | 0.009–0.015 / 0.05–0.09 s / 32 MB  ✔ pass (P) | 0.021–0.038 / 0.12–0.21 s / 32 MB  ✔ pass (P) |
| espeak:ms | Malay | 0.92 | 0.004 / 0.02 s / 32 MB  ✔ pass | 0.011–0.019 / 0.07–0.12 s / 32 MB  ✔ pass (P) | 0.084–0.138 / 0.53–0.87 s / 32 MB  ✔ pass (P) | 0.009–0.014 / 0.06–0.09 s / 32 MB  ✔ pass (P) | 0.020–0.036 / 0.12–0.23 s / 32 MB  ✔ pass (P) |
| espeak:my | Burmese | 0.79 | ✘ crashed (SIGABRT) | ✘ crashed (SIGABRT) in the PC run it is scaled from (P) | ✘ crashed (SIGABRT) in the PC run it is scaled from (P) | ✘ crashed (SIGABRT) in the PC run it is scaled from (P) | ✘ crashed (SIGABRT) in the PC run it is scaled from (P) |
| espeak:si | Sinhala | 1.00 | 0.004 / 0.02 s / 33 MB  ✔ pass | 0.011–0.019 / 0.07–0.13 s / 33 MB  ✔ pass (P) | 0.084–0.138 / 0.57–0.93 s / 33 MB  ✔ pass (P) | 0.009–0.014 / 0.06–0.10 s / 33 MB  ✔ pass (P) | 0.020–0.036 / 0.13–0.24 s / 33 MB  ✔ pass (P) |
| espeak:vi | Vietnamese | 1.02 | 0.004 / 0.02 s / 32 MB  ✔ pass | 0.012–0.021 / 0.06–0.10 s / 32 MB  ✔ pass (P) | 0.093–0.152 / 0.46–0.75 s / 32 MB  ✔ pass (P) | 0.010–0.016 / 0.05–0.08 s / 32 MB  ✔ pass (P) | 0.022–0.040 / 0.11–0.20 s / 32 MB  ✔ pass (P) |

Memory in projected columns is the x86 PC value (arm64 not measured). Keep-up RTF is the fraction of real time a node may spend synthesising so it can speak a language's longer translated speech without falling behind; Dzongkha, Afrikaans, Sinhala have no measured ratio and use 1.0.


### 4.2 Decision sheet

| Board | Kind | Pass (primary voice) | Uncertain | Fail | Passing fallback for a failing language | Node RAM budget (MB) | Peak voice RSS, medium (MB) | Margin after voice + receiver/UI/ALSA (MB) | Still needs a real measurement |
|---|---|---|---|---|---|---|---|---|---|
| pc-container-2c | simulated | Nepali, Dzongkha, Urdu, Afrikaans, Swahili, French, Malay, Burmese, Sinhala, Vietnamese | — | — | — | 600 | 341 | 242 | arm64 speed and memory, thermals, audio output, Wi-Fi (container on the PC) |
| projected-cubie-a7z | projected | Nepali, Urdu, Afrikaans, Swahili, French, Sinhala, Vietnamese | — | Dzongkha, Malay, Burmese | Dzongkha: none (mms:dzo-int8dec too slow, eSpeak NG has no voice for it); Malay -> espeak:ms; Burmese: none (espeak:my crashed (SIGABRT), mms:mya-int8dec too slow) | 600 | 341 | 242 | everything: voice speed, memory on arm64, thermals, audio output, Wi-Fi |
| projected-pi-zero2w | projected | — | — | Nepali, Dzongkha, Urdu, Afrikaans, Swahili, French, Malay, Burmese, Sinhala, Vietnamese | Nepali -> espeak:ne; Dzongkha: none (mms:dzo-int8dec too slow, eSpeak NG has no voice for it); Urdu -> espeak:ur; Afrikaans -> espeak:af; Swahili -> espeak:sw; French -> espeak:fr-fr; Malay -> espeak:ms; Burmese: none (espeak:my crashed (SIGABRT), mms:mya-int8dec too slow); Sinhala -> espeak:si; Vietnamese -> espeak:vi | 380 | 341 | 22 | everything: voice speed, memory on arm64, thermals, audio output, Wi-Fi |
| projected-pi5 | projected | Nepali, Urdu, Afrikaans, Swahili, French, Sinhala, Vietnamese | — | Dzongkha, Malay, Burmese | Dzongkha: none (mms:dzo-int8dec too slow, eSpeak NG has no voice for it); Malay -> espeak:ms; Burmese: none (espeak:my crashed (SIGABRT), mms:mya-int8dec too slow) | 1400 | 341 | 1042 | everything: voice speed, memory on arm64, thermals, audio output, Wi-Fi |
| projected-radxa-zero3w | projected | Urdu, Afrikaans, French, Sinhala | Nepali, Swahili, Vietnamese | Dzongkha, Malay, Burmese | Nepali -> espeak:ne; Dzongkha: none (mms:dzo-int8dec too slow, eSpeak NG has no voice for it); Swahili -> espeak:sw; Malay -> espeak:ms; Burmese: none (espeak:my crashed (SIGABRT), mms:mya-int8dec too slow); Vietnamese -> espeak:vi | 600 | 341 | 242 | everything: voice speed, memory on arm64, thermals, audio output, Wi-Fi |

Receiver + UI + ALSA = 16.7 MB (section 3.5). Budgets: projected boards use the stated RAM after OS overhead; containers use their memory limit; measured boards use MemAvailable at the start of the run.


### 4.3 Which boards, and why

| Role | Board | Status | Why (data) |
|---|---|---|---|
| Hub | Raspberry Pi 5, 4 GB or more | planned | Peak simulated hub memory 2116 MB rules out 2 GB; projected text latency 2.45–4.18 s p50. CPU 4x Cortex-A76 @2.4 GHz; needs a 5 V / 5 A USB-PD supply. |
| Node | Radxa Cubie A7Z 1 GB (Allwinner A733) | planned (tentative) | 2x Cortex-A76 up to 2.0 GHz for the voice; projected scorecard above; no 3.5 mm jack or onboard codec; I2S0 on the 40-pin header (no documented overlay); USB-C; Micro HDMI; measured 5.4 W at full CPU against a '5 V via USB-C, rated 5V/1A' rating; guaranteed until at least September 2034 (Radxa). |
| Node | Raspberry Pi Zero 2 W | ruled out | 4x Cortex-A53 @1.0 GHz, 512 MB: too slow for neural voices (projected column above). |
| Hub | NVIDIA Jetson Orin class | ruled out | hub size constraint (project decision); its projected text floor was 0.42 s p50 (HISTORY.md). |
| Node backup | Radxa Zero 3W | backup | 4x Cortex-A55 (RK3566); specs unverified; projection is rough. |
| Reference | Raspberry Pi 5 2 GB | reference node | Same CPU as the hub; the projected Pi 5 column doubles as a node reference. |
| Later | Raspberry Pi CM5 | later | Same SoC as the Pi 5, for a custom carrier board. |
| Undecided | - | open | Node RAM size (1 vs 2 GB), A733 audio path, external access point, hub battery. |


## 5. Additional components for the portable system

| Component | For | Status | Notes (prices not quoted: unverified) |
|---|---|---|---|
| Hub supply | Pi 5 | undecided | Pi 5 needs 5 V / 5 A USB-PD; measured 10.5–13.9 W during inference (research). |
| Battery + charger + protection (hub) | hub | undecided | Capacity depends on the hub's measured power on battery: not measured. |
| Battery + charger + protection (node) | node | undecided | A7Z measured 2.2-5.4 W (research). |
| 5 V converters | hub, node | undecided | A7Z rated '5 V via USB-C, rated 5V/1A' but measured 5.4 W at full CPU (= 1.08 A at 5 V, above that rating): size the node converter above that, plus the DAC; exact rating undecided. |
| Microphone input | hub | undecided | USB microphone (s2st.hub --input alsa); gain matters for ASR (HISTORY.md caveats). |
| External 2.4 GHz access point + antenna | hub | undecided | Onboard Pi 5 radio: about 8 clients (stock firmware), 19 (minimal firmware); no multicast-to-unicast in its driver. |
| I2S DAC or USB DAC | node | undecided | A7Z has no audio jack; its I2S0 pins have no documented overlay (unverified in software). |
| Earphones | node | undecided | Wired; Bluetooth later shares the node radio. |
| Display | node | built separately | Behind the node status interface (sim/node.py NodeUI). |
| Buttons | node | built separately | Behind the node control port (language, volume). |
| Cases and cooling | hub, node | undecided | Pi 5 throttles between 80 and 85 °C; the A7Z has a fan header (research). |
| Storage | hub, node | undecided | Node holds one or all voice packs: 590 MB of Piper voice files in tts/MANIFEST.json (MMS files not sized there). |


## 6. Risks and open questions

- Wi-Fi multicast loss: no ACKs for multicast; a loss rate of 5% or more is not uncommon; sent at the lowest basic rate; held until the next DTIM beacon if any station is in power save (RFC 9119). The simulation shows the reliability layer recovering random loss (20% per-node loss -> 0 of 280 segments lost); real radios, power save and DTIM buffering (worst 204.8 ms with hostapd defaults) still need a field test.
- Access-point client limit: about 8 clients on the Pi 5 radio with stock firmware (19 with the minimal one) - an external AP is likely needed beyond that.
- A733 software maturity: Radxa images ship a 5.15 BSP kernel (Armbian 6.6 vendor kernel exists); no documented I2S overlay; ONNX Runtime thread placement on its 2+6 cores is unmeasured.
- Voice quality and weight: Dzongkha, Malay and Burmese use MMS (heavy, non-commercial); the lighter-voice plan is in VOICE_PLAN.md (Burmese fine-tune first, Malay after data rights, Dzongkha needs data).
- Speech length: translated speech is longer than the source in several languages; nodes skip segments even with instant synthesis (section 3.4).
- Hub RAM: the simulated hub peaks near 2116 MB, the measured Pi 5 hub at 2088 MB - a 2 GB Pi 5 is out; 4 GB leaves headroom.
- Thermal limits: the Pi 5 hub without a cooler went from 43.3 to 77.4 °C in a 16-minute run (no throttling; the soft limit starts at 80 °C) and was still warming: longer sessions need a cooler. No node board has run the 30-minute soak yet.
- eSpeak NG Burmese crashes: 3 of 13 benchmark sentences aborted with a buffer-overflow check (x86 container). Burmese has no working light fallback until this is fixed or avoided (for example by splitting text), or until the Burmese Piper voice in VOICE_PLAN.md exists.


## 7. Licence notes

| Component | Licence | What it means here | Source |
|---|---|---|---|
| NLLB-200 (600M distilled, used for translation) | CC-BY-NC-4.0 | Non-commercial: internal institute use only; get written approval; attribution required. | research/mt_langs.md |
| MMS-TTS voices for dz, ms, my | CC-BY-NC-4.0 | Non-commercial, as above. | tts/MANIFEST.json; huggingface.co/facebook/mms-tts-* |
| NVIDIA Nemotron Speech Streaming EN 0.6B (ASR) | NVIDIA Open Model License | Read the licence terms before distribution. | research/asr_edge.md |
| Piper engine (OHF-Voice/piper1-gpl, Python package piper-tts) | GPL-3.0 (engine code; voices carry their own licences) | Obligations on distribution (source offer for GPL code shipped on devices). | research/voice_replacement/vr_training-route.md (piper1-gpl LICENSING.md) |
| eSpeak NG | GPL-3.0 | Obligations on distribution, as above. | research/voice_replacement/vr_espeak-fallback.md (GitHub API) |

| Voice | Language | Licence (tts/MANIFEST.json) |
|---|---|---|
| piper:ne_NP-chitwan-medium | npi_Deva | CC0 |
| piper:ne_NP-google-x_low | npi_Deva | CC-BY-SA-4.0 International |
| piper:ur_PK-fasih-medium | urd_Arab | mit (card front matter); MIT (card License section) |
| piper:af_ZA-google-medium | afr_Latn | Attribution-ShareAlike 4.0 International |
| piper:sw_CD-lanfrica-medium | swh_Latn | See URL |
| piper:fr_FR-siwis-medium | fra_Latn | CC-BY 4.0 |
| piper:fr_FR-siwis-low | fra_Latn | CC-BY 4.0 |
| piper:si_LK-google-medium | sin_Sinh | Attribution-ShareAlike 4.0 International |
| piper:vi_VN-vais1000-medium | vie_Latn | https://creativecommons.org/licenses/by/4.0/ |
| piper:vi_VN-25hours_single-low | vie_Latn | Unknown |
| mms:dzo | dzo_Tibt | cc-by-nc-4.0 |
| mms:mya | mya_Mymr | cc-by-nc-4.0 |
| mms:zlm | zsm_Latn | cc-by-nc-4.0 |


## 8. What to measure next on real boards (in order)

1. One Cubie A7Z, per-voice and node tests (replaces every projected node cell): bash bench/board_bench.sh cubie-a7z-1gb --cpus 6,7 --threads 1 2 (check which CPU numbers are the A76 cores with lscpu first).
2. Pi 5 hub, real time: done 2026-12-23 on pi5-8gb (MEASURED rows in sections 1, 3.1 and 3.3; every step in PI_README.md). Still to do: repeat with the official 27 W supply and a cooler, run longer than 16 minutes for thermals, and run from a USB microphone.
3. eSpeak NG Burmese on the node board: run espeak-ng -v my on the 13 Burmese texts in results/boards/bench_texts.json (the board benchmark does this as part of --parts voice); if it still aborts, try a newer eSpeak NG build or splitting at punctuation.
4. Wi-Fi multicast with real nodes: hub on the Pi 5 access point, 3+ nodes running python sim/node.py --lang swh_Latn --log node.jsonl; compare loss, repairs and delay with section 3.10.
5. Access-point client count: join 9, then 20 stations to the Pi 5 AP (stock vs minimal firmware), one past each reported limit.
6. Audio output on the A7Z: an I2S DAC overlay or a USB DAC; python sim/node.py ... --audio aplay with APLAY_DEVICE set.
7. 30-minute thermal soak on each board: included in board_bench.sh (--parts soak), with and without the case.
8. Pi 5 as a node reference: bash bench/board_bench.sh pi5-8gb --threads 1 2 4.


*Generated by bench/build_report.py from the data files; colours, shading and charts are in SIM_REPORT.html.*
