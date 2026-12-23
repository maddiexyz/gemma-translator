# Measuring the hub on a real Raspberry Pi 5

Every hub number in `SIM_REPORT.md` is SIMULATED (Docker containers on an x86 PC) or PROJECTED (PC
numbers scaled by a stated factor range). These steps produce the first MEASURED hub numbers with
the same scripts, plus node-board and multicast measurements, so the projections can be checked.
They follow `SIM_REPORT.md` section 8 ("What to measure next on real boards").

## 0. Setup

- Use a Pi 5 (8 GB) with the official Active Cooler and a 5 V / 5 A supply. Without cooling the
  CPU soft-throttles within 30 s of a 4-core load, and the numbers become meaningless.
- Install with `install.sh` (README.md). The hub needs the same models under `/data/models` as the
  simulation: `nllb600m-v3k3x`, the `nemotron-560` ASR folder and `vad/silero_vad.onnx`.
- Copy the English test stream from the development machine's `edge-s2st` volume:
  `/data/eval/streams/fleurs80/stream.wav` (80 FLEURS sentences, 15.7 min, built by
  `eval/build_fleurs_stream.py`).
- Stop the service so nothing else runs: `sudo systemctl stop s2st`.
- Record the conditions:
  `vcgencmd measure_clock arm; vcgencmd measure_temp; vcgencmd get_throttled; cat /proc/cpuinfo | grep Features | head -1`
  - `get_throttled` must be `0x0` before and after every run.
- Use the stock clock (2.4 GHz). The optional overclock in `perf_optional.sh` is a separate
  experiment. Report it separately and never mix it with stock numbers.

Run the commands from a writable copy of the project (for example `~/edge_s2st`, the copy used
for the install; `/opt/s2st/app` is read-only and has no `results/`), with the venv:
`source /opt/s2st/venv/bin/activate`.

## 1. Hub, real time (SIM_REPORT.md section 8, step 2)

```bash
mkdir -p results/sim/pi5_hub
python -m s2st.hub --input wav:/data/eval/streams/fleurs80/stream.wav \
    --config sim/hub_pi5_board.json --log results/sim/pi5_hub/hub.events.jsonl
python sim/analyze_run.py results/sim/pi5_hub --config '{"label":"measured","hub_mem":"pi5-8gb"}'
```

- `sim/hub_pi5_board.json` holds the simulation's hub settings pinned to the Pi's cores (ASR on
  0-1, MT on 2-3). `deploy/pi/pi5_config.json`, which the service uses, has the same settings.
- The hub plays the file in real time and multicasts the text; no node is needed for this run.
- `analyze_run.py` writes `results/sim/pi5_hub/summary.json` and adds a row to
  `results/sim/table_hub.jsonl`. After `python bench/build_report.py`, the row appears in
  `SIM_REPORT.md` section 3.1 and in the summary as MEASURED, next to the projected Pi 5 latency in
  section 3.3.
- The `ev="res"` lines in the event log give the hub's memory (RSS) and CPU per stage on arm64,
  which the simulation could not measure.

## 2. Node boards (SIM_REPORT.md section 8, steps 1, 3, 7 and 8)

On each node candidate, from a copy of the project with numpy, onnxruntime, piper-tts, soundfile,
espeak-ng and the voices under `/data/models/tts`:

```bash
lscpu                                                                  # which CPU numbers are the A76 cores?
bash bench/board_bench.sh cubie-a7z-1gb --cpus 6,7 --threads 1 2       # Radxa Cubie A7Z
bash bench/board_bench.sh pi5-8gb --threads 1 2 4                      # Pi 5 as a node reference
python bench/build_report.py                                          # picks up every results/boards/*.json
```

- It runs the per-voice tests, a trace-driven node run, a 30-minute thermal soak and records the
  system info (`--parts sys,voice,node,soak` chooses among them). It writes `results/boards/<board-name>.json` and resumes if re-run.
- The voice part also runs eSpeak NG Burmese on the 13 texts in `results/boards/bench_texts.json`
  (it aborted on 3 of 13 in the x86 container).
- It never changes clocks, governors or power settings.

## 3. Wi-Fi multicast with real nodes (SIM_REPORT.md section 8, steps 4 and 5)

1. Bring up the Pi 5 access point (README.md section 3). Check that `ip route get 239.192.10.15`
   names the AP interface.
2. Start 3 or more nodes on boards joined to that access point, each with its own log name:

   ```bash
   python sim/node.py --lang swh_Latn --hub 10.42.0.1 --log node_a.jsonl
   ```

3. Run the hub on the test stream into a new directory:

   ```bash
   mkdir -p results/sim/pi5_net
   HUB_IP=10.42.0.1 python -m s2st.hub --input wav:/data/eval/streams/fleurs80/stream.wav \
       --config sim/hub_pi5_board.json --log results/sim/pi5_net/hub.events.jsonl
   ```

4. Stop the nodes, copy their `node_*.jsonl` logs into `results/sim/pi5_net/`, then:

   ```bash
   python sim/analyze_run.py results/sim/pi5_net --config '{"label":"measured","hub_mem":"pi5-8gb"}' --no-table
   ```

   `--no-table` keeps step 1 as the only measured hub row. Per-node loss, NACK repairs and
   delivery delay are in `results/sim/pi5_net/summary.json`; compare them with `SIM_REPORT.md`
   section 3.10. Delivery delays compare the hub's send time with the node's receive time, so they
   only mean something if the clocks of hub and nodes are synchronized.
5. Repeat with the hub's `--net-mode ucast` and the nodes' `--net-mode ucast --hub 10.42.0.1`.
6. Access-point client count: join 9, then 20 stations to the Pi 5 access point (stock firmware,
   then `hotspot.sh --minimal-fw`), one past each reported limit, and check with
   `sudo ./hotspot.sh --status`.

## 4. What to send back

`results/sim/pi5_hub/`, `results/sim/pi5_net/`, `results/sim/table_hub.jsonl`, every
`results/boards/<board-name>.json`, and the `vcgencmd` lines.
