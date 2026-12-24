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

The hub has been measured on a real Raspberry Pi 5 (8 GB); node boards have no real-hardware
measurements yet. Every figure in the reports is labelled with how it was obtained:
- **simulated:** containers on an x86 PC, at PC speeds;
- **projected:** scaled from the PC to a board;
- **measured:** taken on the real board.

The full write-up is [`edge_s2st/SIM_REPORT.html`](edge_s2st/SIM_REPORT.html), also available as
[Markdown](edge_s2st/SIM_REPORT.md). It covers the architecture, the metrics, a voice × board
scorecard, the boards, the parts list, risks, licences and what to measure next, and it is built from
the data files. Notes on the voices, node memory, Pi 5 bring-up, and context-aware MT are in
[`VOICE_PLAN.md`](edge_s2st/VOICE_PLAN.md), [`NODE_MEMORY.md`](edge_s2st/NODE_MEMORY.md),
[`PI_README.md`](edge_s2st/PI_README.md), and [`MT_CONTEXT.md`](edge_s2st/MT_CONTEXT.md).
How the design got here, including the earlier single-box attempt and the results that still describe
the hub, is in [`HISTORY.md`](edge_s2st/HISTORY.md).

## Layout (`edge_s2st/`)

| Path | What |
|---|---|
| `s2st/hub.py` | Hub entry point. Audio comes from a microphone, a WAV file or the browser (`--input speak`). It runs ASR, the segmenter and MT, then sends text by multicast. `--web-port` adds the web pages. |
| `s2st/net.py` | Hub ↔ node protocol: per-language multicast groups, sequence numbers, NACK repair, heartbeat. |
| `s2st/pipeline.py`, `asr.py`, `segmenter.py`, `mt_nllb_ort3.py` (+`ort2`), `postproc.py`, `tts.py`, `device.py` | Pipeline stages and engines. `tts.py` is the voice runtime the nodes load. `device.py` is the earlier single-box entry point (see HISTORY.md); the hub reuses its `factories`, `load_config` and `run_alsa`. |
| `sim/node.py` | Node: one voice, real-time playback clock, skip and speed-up rules, language switch. `--web PORT` serves the node's page (demo). |
| `server/` | Demo web pages only, standing in for hardware: the hub's speaker page (browser microphone) and status page, and each node's listener page (its screen, speaker and language knob). In the earlier single-box design this was the phone-facing product. |
| `sim/run_demo.sh`, `sim/demo.html` | Web UI demo (below). |
| `sim/run_stage1.sh`, `run_stage2.sh`, `run_stage3.sh`, `run_net.sh`, `analyze_run.py` | Container simulation: clean network, scale, network faults. |
| `bench/board_bench.sh` | Board benchmark harness. It writes `results/boards/<board>.json`. `bench/project_board.py` makes projected boards from it, and `bench/build_report.py` rebuilds the report from every board file. |
| `bench/node_mem*.py`, `run_node_mem.sh`, `run_stream_default.sh` | Node memory-cap and streaming-mode tests. |
| `tools/`, `tts/prepare_piper.py`, `eval/build_fleurs_stream.py` | Fetch and build the models, and build the English test stream. |
| `docker/` | `Dockerfile.dev` (x86 dev image), `Dockerfile.asr` (ASR fetch extras), `Dockerfile.arm64` (board runtime). `sim/Dockerfile` adds network tools on top of the dev image. |
| `deploy/pi/` | Raspberry Pi 5 hub install: systemd service running `s2st.hub`, the hotspot, and the hub config `pi5_config.json`. Not yet tested on a Pi. Node boards have no installer yet; they run `sim/node.py`. |
| `arm/` | arm64 functional and numerics checks under QEMU. |
| `results/` | Data behind the reports: boards, node tests, simulation runs. |

## Setup

Models and data live in the Docker volume `edge-s2st`, mounted at `/data`, never in git. Run these
from `edge_s2st/`, with the Python scripts inside the dev image (project at `/work`, volume at `/data`).

1. **Images:**
   ```bash
   docker build -f docker/Dockerfile.dev -t edge-s2st:dev docker
   docker build -f docker/Dockerfile.asr -t edge-s2st:asr docker   # for tools/fetch_asr.py
   docker build -f sim/Dockerfile -t edge-s2st:sim sim
   ```
2. **Data and models:**
   - `tools/fetch_eval_data.py`, `tools/fetch_nllb.py`, `tools/fetch_asr.py` (in `edge-s2st:asr`) and `tools/fetch_tts.py`;
   - then `tools/export_mms_onnx.py` and `tts/prepare_piper.py`.
3. **The hub's MT model** (`nllb600m-v3k3x`). HF_DIR is the NLLB-200-distilled-600M snapshot:
   1. `tools/export_nllb_onnx_v2.py HF_DIR V2_DIR`, then `tools/quantize_nllb_onnx.py V2_DIR int8 --graphs encode,step`.
   2. `tools/build_keep_ids.py HF_DIR V2_DIR keep_ids.json`.
   3. `tools/build_nllb_step_v3.py HF_DIR V2_DIR TOPK_DIR --topk 8`, then `tools/quantize_nllb_onnx.py TOPK_DIR int8 --graphs step`, then `tools/collect_topk_vocab.py TOPK_DIR keep_ids.json keep_topk8`.
   4. `tools/build_nllb_step_v3.py HF_DIR V2_DIR nllb600m-v3k3x --keep keep_topk8_min3.json --extra_rows`, then `tools/quantize_nllb_onnx.py nllb600m-v3k3x int8 --graphs step` (add `--context` to build `nllb600m-v3k3x-ctx` for context-aware decoding; see `MT_CONTEXT.md`).
4. **The English test stream** used by the simulation and `INPUT=wav`: `eval/build_fleurs_stream.py`. It needs the Silero VAD from the `gemma-data` volume.

These steps are carried over from the single-box study and were not re-run on 2026-12-19.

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
