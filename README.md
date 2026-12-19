# Offline English → 10-language speech translator: hub and nodes

A speaker talks in English. A **hub** recognizes the speech and translates it into ten languages:
Nepali, Dzongkha, Urdu, Afrikaans, Swahili, French, Malay, Burmese, Sinhala and Vietnamese. It sends
**only text** over its own Wi-Fi, one UDP multicast group per language. Each listener has a small
**node** board. The node joins one language group and **synthesizes the speech itself**, with that
language's voice. Everything runs offline on CPUs.

```
mic ─► HUB (Pi 5 class)                                   NODES (one per listener, e.g. Cubie A7Z)
       streaming ASR ─► segmenter ─► NLLB-200 600M  ──UDP multicast text──►  join 1 language ─► voice ─► speaker
       (Nemotron 560 ms)             (10 languages,    239.192.10.11-.20    (Piper or MMS; eSpeak NG fallback)
                                      int8 ONNX)       NACK repair, heartbeat
```

All the code is in [`edge_s2st/`](edge_s2st). This branch holds only this design.

## Status

There are no measured numbers from real hardware yet. Every figure in the reports is labelled with
how it was obtained:
- **simulated:** containers on an x86 PC, at PC speeds;
- **projected:** scaled from the PC to a board;
- **measured:** taken on the real board.

The full write-up is [`edge_s2st/SIM_REPORT.html`](edge_s2st/SIM_REPORT.html), also available as
[Markdown](edge_s2st/SIM_REPORT.md). It covers the architecture, the metrics, a voice × board
scorecard, the boards, the parts list, risks, licences and what to measure next, and it is built from
the data files. Notes on the voices and on node memory are in
[`VOICE_PLAN.md`](edge_s2st/VOICE_PLAN.md) and [`NODE_MEMORY.md`](edge_s2st/NODE_MEMORY.md).
[`REPORT.md`](edge_s2st/REPORT.md) is the earlier single-box baseline that the simulation report cites.

## Layout (`edge_s2st/`)

| Path | What |
|---|---|
| `s2st/hub.py` | Hub entry point. Audio comes from a microphone, a WAV file or the browser (`--input speak`). It runs ASR, the segmenter and MT, then sends text by multicast. `--web-port` adds the web pages. |
| `s2st/net.py` | Hub ↔ node protocol: per-language multicast groups, sequence numbers, NACK repair, heartbeat. |
| `s2st/pipeline.py`, `asr.py`, `segmenter.py`, `mt_nllb_ort3.py` (+`ort2`), `postproc.py`, `tts.py`, `device.py` | Pipeline stages and engines. The hub builds its stages through `device.py`. |
| `sim/node.py` | Node: one voice, real-time playback clock, skip and speed-up rules, language switch. `--web PORT` serves the node's page (demo). |
| `server/` | Web app: listener page (captions and audio), speaker page (browser microphone), status page. |
| `sim/run_demo.sh`, `sim/demo.html` | Web UI demo (below). |
| `sim/run_stage1.sh`, `run_stage2.sh`, `run_stage3.sh`, `run_net.sh`, `analyze_run.py` | Container simulation: clean network, scale, network faults. |
| `bench/board_bench.sh` | Board benchmark harness. It writes `results/boards/<board>.json`. `bench/project_board.py` makes projected boards from it, and `bench/build_report.py` rebuilds the report from every board file. |
| `bench/node_mem*.py`, `run_node_mem.sh`, `run_stream_default.sh` | Node memory-cap and streaming-mode tests. |
| `tools/`, `tts/prepare_piper.py`, `eval/build_fleurs_stream.py` | Fetch and build the models, and build the English test stream. |
| `docker/` | `Dockerfile.dev` (x86 dev image), `Dockerfile.asr` (ASR fetch extras), `Dockerfile.arm64` (board runtime). `sim/Dockerfile` adds network tools on top of the dev image. |
| `deploy/pi/` | Raspberry Pi install (systemd service, hotspot). It still starts the earlier single-box entry point `s2st.device`. Switching it to `s2st.hub` has not been done or tested. |
| `arm/` | arm64 functional and numerics checks under QEMU. |
| `results/` | Data behind the reports: boards, node tests, simulation runs. |

## Setup

Models and data live in the Docker volume `edge-s2st`, mounted at `/data`, never in git. The image
build commands, model fetching and the step-by-step MT model build are in
[`REPORT.md` §9](edge_s2st/REPORT.md#9-reproduce). The simulation image is built on top of the dev
image:

```bash
cd edge_s2st
docker build -f docker/Dockerfile.dev -t edge-s2st:dev docker
docker build -f sim/Dockerfile -t edge-s2st:sim sim
```

## Demo with web pages (no hardware needed)

The web pages stand in for the hardware. The hub's speaker page takes your microphone. Each node
container is one listener's device, and its page acts as that device's screen, speaker and language
knob. Picking a language there switches the node: it loads that voice and joins that language's
group. Git Bash on Windows, Docker Desktop:

```bash
bash edge_s2st/sim/run_demo.sh start      # hub + 3 node containers; NODES="swh_Latn fra_Latn mya_Mymr" sets 1-6 of them
```

- **Hub:** http://localhost:8080/speak (speaker code `2468`), or http://localhost:8080/demo for the hub and every node on one page.
- **Nodes:** http://localhost:8081, :8082, :8083, or `http://<PC address>:8081` from a phone on the same Wi-Fi. The script prints the addresses.
- **Recorded English instead of a microphone:** `INPUT=wav bash edge_s2st/sim/run_demo.sh start`.
- **Stop:** `bash edge_s2st/sim/run_demo.sh stop`.

The demo runs at PC speeds, not board speeds.

## Measure a real board

```bash
bash edge_s2st/bench/board_bench.sh <board-name> --cpus <two fast cores> --threads 1 2
python edge_s2st/bench/build_report.py     # picks up every results/boards/*.json
```

---

Forked from Google Creative Lab's Gemma Translator. The earlier prototypes (the Whisper + Mozilla MT
web prototype and the Nemotron LAN hub) remain in git history and on their own branches.
