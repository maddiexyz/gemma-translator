# Running the hub on a real Raspberry Pi 5: what was done, step by step

This is a running log of setting up and measuring the hub on real hardware: a Raspberry Pi 5
reached over SSH from the development PC. Every command that was run is here, in order, so it can
be repeated. Numbers taken on this Pi are labelled **measured**. Anything else keeps its label from
[SIM_REPORT](SIM_REPORT.md): simulated or projected.

The Pi is set up as the **hub** only: it does speech recognition and translation and sends text.
The nodes, which do the speech synthesis, are separate boards. Until those exist, node containers on
the PC stand in for them.

## 0. The board (2026-12-23)

Read-only checks, run over SSH:

| Item | Value |
|---|---|
| Board | Raspberry Pi 5 Model B Rev 1.1, 8 GB RAM (8062 MB total), 2 GB swap |
| OS | Raspberry Pi OS Lite 64-bit = Debian 13 (trixie), kernel 6.18.65+rpt-rpi-2712 |
| Python | 3.13.5 (system); `python3-venv` and `ensurepip` present, no system `pip` |
| CPU | 4x Cortex-A76; flags include `asimddp` (dot product), no `i8mm`/`sve` |
| CPU governor | `ondemand` (left unchanged; this project never changes clocks, governors or power settings) |
| Storage | 57 GB SD card, 51 GB free |
| Network | Wi-Fi client `wlan0`, 192.168.0.105, host name `pi` (`pi.local`) |
| Audio input | none (`arecord -l` lists no capture device) |
| sudo | needs the user's password, so everything below is installed **without root**, in `~/s2st` |

### Problems found before any measurement

- **Under-voltage.** `vcgencmd get_throttled` = `0x50000`: under-voltage has occurred (bit 16) and
  the CPU has been throttled (bit 18) since boot.
  - The kernel log shows repeated `hwmon hwmon2: Undervoltage detected!` messages.
  - `vcgencmd pmic_read_adc EXT5V_V` reads **4.81 V at idle**.
  - `usb_max_current_enable=0`: the Pi does not recognize the supply as a 5 V / 5 A one.
  - Under a 4-core load the Pi will throttle, and speed numbers would come out too low. **Fix:** use the
    official 27 W (5 V, 5 A) USB-C supply, or an equivalent USB-PD supply that offers 5 V at 5 A.
- **No fan detected.** There is no `cooling_fan` device and no fan sensor among the `hwmon` devices.
  Without an Active Cooler or another heatsink and fan, a long 4-core run will reach the thermal
  throttle point (80-85 °C per `research/pi5_hw.md`).

Measurements are held until both are fixed. Installation goes ahead.

## 1. SSH access from the PC

On the PC (Git Bash), a key used only for this Pi, with no passphrase:

```bash
ssh-keygen -q -t ed25519 -N "" -C "claude-code-pc-to-pi" -f ~/.ssh/id_ed25519_pi
cat ~/.ssh/id_ed25519_pi.pub
```

On the Pi (in an existing SSH session), authorize it:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh && echo '<the .pub line>' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
```

From then on, from the PC:

```bash
ssh -i ~/.ssh/id_ed25519_pi admin@192.168.0.105
```

To revoke access later, delete the `claude-code-pc-to-pi` line from `~/.ssh/authorized_keys` on the Pi.

## 2. Power supply tried (2026-12-23)

The Pi was moved to a **Nothing 65 W USB-C charger** (no official 27 W supply available) and has no cooler.
- A laptop-class USB-PD charger gives its high power at 9-20 V. The Pi 5 runs on 5 V only, and standard
  USB-PD offers at most 3 A at 5 V (15 W). The official supply is unusual in offering 5 A at 5 V. The
  Nothing charger's exact output list was not checked.
- After the switch: `usb_max_current_enable=0`, still **4.81 V at idle**, and `throttled=0x50000` again
  shortly after boot (under-voltage had occurred).
- The Pi rebooted twice during setup. The second reboot was the charger swap. The first, around
  17:25, has no known cause: Pi OS Lite keeps no journal across reboots by default
  (`journalctl --list-boots` shows one boot), so a power dip cannot be confirmed or ruled out.

### New USB-C cable (2026-12-23, 17:46)

Same Nothing charger, different USB-C cable. Read-only checks, about 30 s after boot:

| | Old cable | New cable |
|---|---|---|
| 5 V input at idle (`vcgencmd pmic_read_adc EXT5V_V`) | 4.73-4.83 V | **4.966-4.974 V** (5 readings, 1 s apart) |
| `vcgencmd get_throttled` | `0x50000`, and `0x50005` (under-voltage and throttling at that moment) during the model copy | **`0x0`** |
| "Undervoltage detected" in the kernel log since boot | 8 | **0** |
| `usb_max_current_enable` | 0 | 0 (the charger still does not offer 5 A at 5 V) |

The cable was the main voltage loss. Whether 5 V holds under a 4-core load is not known yet.

Because the supply is marginal, every run logs the Pi's power and thermal state once a second with
`deploy/pi/pi_monitor.py` (below). A run whose monitor log shows no `undervoltage_now`, `freq_capped_now`
or `throttled_now` sample is valid; otherwise its numbers are labelled throttled.

## 3. Code, Python and models on the Pi (no root)

Layout on the Pi: `~/s2st/app` (code), `~/s2st/venv` (Python), `~/s2st/data` (models and the test
stream, the same tree as the Docker volume's `/data`).

**Code**, from the PC (Git Bash, in `edge_s2st/`):

```bash
P="ssh -i ~/.ssh/id_ed25519_pi admin@192.168.0.105"
$P 'mkdir -p ~/s2st/app ~/s2st/data'
tar cf - --exclude=results --exclude=__pycache__ --exclude='*.pyc' --exclude=SIM_REPORT.html . | $P 'tar xf - -C ~/s2st/app'
tar cf - results/sim/stream_meta.json results/sim/stream_meta_2loops.json | $P 'tar xf - -C ~/s2st/app'
```

**Python**: a venv on the system Python 3.13.5 with the hub's pinned packages from
`deploy/pi/requirements-pi.txt`, binary wheels only. `piper-tts` and `sounddevice` were left out
(no voices on the hub, no microphone yet). All installed from cp313 aarch64 wheels:

```bash
$P 'python3 -m venv ~/s2st/venv && ~/s2st/venv/bin/pip install -q --upgrade pip && \
    ~/s2st/venv/bin/pip install --only-binary=:all: onnxruntime==1.32.0 sherpa-onnx==2.0.4 sentencepiece==0.2.3 \
      numpy==2.4.6 soundfile==0.14.0 soxr==1.2.0 aiohttp==3.14.5 psutil==7.2.2'
```

Note: the x86 development image and the arm64 image use Python 3.11. The Pi uses 3.13 with the same
package versions.

**Models and test stream** (about 1.6 GB): the Nemotron 560 ms ASR, the int8 files of the MT model
`nllb600m-v3k3x` (not its fp32 copies), the Silero VAD and the FLEURS test stream.
- Streaming them straight from the Docker volume over SSH broke after 40 MB ("Connection reset by peer").
- So they are exported to a PC folder with a checksum list, then copied file by file with `scp`. Each file
  is verified with `sha256sum` on the Pi and re-sent until it matches (script below).

```bash
mkdir -p /d/s2st-pi-transfer
MSYS_NO_PATHCONV=1 docker run --rm -v edge-s2st:/data -v "D:/s2st-pi-transfer:/out" edge-s2st:sim sh -c 'cd /data && tar cf - \
  models/asr/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25 models/vad/silero_vad.onnx eval/streams/fleurs80 \
  models/nllb600m-v3k3x/encode.int8.onnx models/nllb600m-v3k3x/encode.int8.onnx.data models/nllb600m-v3k3x/step.int8.onnx \
  models/nllb600m-v3k3x/step.int8.onnx.data models/nllb600m-v3k3x/embed_f16.npy models/nllb600m-v3k3x/pos_f32.npy \
  models/nllb600m-v3k3x/keep_ids.json models/nllb600m-v3k3x/meta.json models/nllb600m-v3k3x/vocab.json \
  models/nllb600m-v3k3x/sentencepiece.bpe.model | tar xf - -C /out && cd /out && find . -type f | sort | xargs sha256sum > SHA256SUMS'
```

Copy with verification (`ssh -n` matters: without it, `ssh` inside the loop swallows the file list):

```bash
cd /d/s2st-pi-transfer
K=~/.ssh/id_ed25519_pi; H=admin@192.168.0.105; O="-i $K -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5"
grep -v ' ./SHA256SUMS$' SHA256SUMS | while read -r sum f; do f=${f#./}
  for try in 1 2 3 4 5; do
    [ "$(ssh -n $O $H "sha256sum ~/s2st/data/$f 2>/dev/null | cut -d' ' -f1")" = "$sum" ] && { echo "ok $f"; break; }
    ssh -n $O $H "mkdir -p ~/s2st/data/$(dirname "$f")" && scp -q $O "$f" "$H:s2st/data/$f"
  done
done
```

**Hub config with the Pi's paths.** The configs use `/data/...`. Without root there is no `/data` on
the Pi, so the paths are rewritten for the home folder, and `ASR_MODELS` points at the ASR folder:

```bash
$P 'cd ~/s2st/app && sed "s#/data/#/home/admin/s2st/data/#g" sim/hub_pi5_board.json > sim/hub_pi5_board_home.json'
```

`sim/hub_pi5_board.json` holds the simulation's hub settings, pinned to the Pi's cores: ASR on cores
0-1, MT on 2-3, 2 threads each.

**Monitor**, copied with the code (`deploy/pi/pi_monitor.py`). It only reads `vcgencmd` and changes nothing:

```bash
$P '~/s2st/venv/bin/python ~/s2st/app/deploy/pi/pi_monitor.py /tmp/mon.jsonl'   # Ctrl-C to stop
```

At idle it read: 1.5-1.7 GHz, 49-50 °C, 4.81-4.83 V, about 1.5 W on the PMIC rails.

## 4. First 30 s hub check: failed at start-up because of corrupted files (17:52)

The test script `~/s2st/smoke.sh` on the Pi runs the first 30 s of the FLEURS test stream through
the hub, with the monitor alongside. It is started detached (`setsid nohup`) so that a dropped SSH
connection does not kill it:

```bash
#!/bin/bash
# 30 s hub check: the first 30 s of the FLEURS test stream through ASR + MT + multicast, monitor alongside.
cd ~/s2st/app && R=~/s2st/results/smoke && mkdir -p $R && rm -f $R/*
~/s2st/venv/bin/python deploy/pi/pi_monitor.py $R/monitor.jsonl & MON=$!
T0=$(date +%s)
ASR_MODELS=$HOME/s2st/data/models/asr HUB_IP=192.168.0.105 timeout 400 ~/s2st/venv/bin/python -m s2st.hub \
  --input wav:$HOME/s2st/data/eval/streams/fleurs80/stream.wav --max-s 30 --tail-s 5 \
  --config sim/hub_pi5_board_home.json --log $R/hub.events.jsonl > $R/hub.stdout.txt 2>&1
echo "exit=$? wall_s=$(( $(date +%s) - T0 ))" > $R/done.txt
kill $MON; sync
```

```bash
ssh -n -i ~/.ssh/id_ed25519_pi admin@192.168.0.105 'setsid nohup ~/s2st/smoke.sh > /dev/null 2>&1 < /dev/null &'
```

**Result: the hub stopped at start-up** with `stage startup failed`:
- MT: `JSONDecodeError`;
- ASR: `Load model from .../vad/silero_vad.onnx failed: Protobuf parsing failed`.

**Cause: two model files were full of zero bytes.**
- `silero_vad.onnx` and `vocab.json` had the right size but zero content. Both had passed the
  `sha256sum` check when they were copied at 17:41.
- They were the last two files written before the Pi lost power twice: the crashed earlier test run
  and the cable swap. Linux keeps recent writes in memory for a few seconds before writing them to the
  SD card. An unclean power-off in that window can leave files with zeroed blocks.
- A re-check of all 22 files (`sha256sum -c SHA256SUMS` in `~/s2st/data`) found only those two bad.
  They were re-copied, then `sync` was run, and all 22 verified.

**Lessons**
- Run `sync` after copying files to the Pi, before anything that might cut its power.
- Re-verify checksums after any unclean power-off. The list stays on the Pi:
  `cd ~/s2st/data && sha256sum -c --quiet SHA256SUMS`.
- `bc` is not installed on Pi OS Lite; the script uses shell arithmetic instead.

## 5. 30 s hub check, second try: works (17:53, measured)

Same script, intact files: **exit 0**, 41 s in total (4.35 s model load, 30 s of audio, 5 s tail).
The logs were copied to the PC, to `results/pi5/smoke/`: `hub.events.jsonl`, `monitor.jsonl`,
`hub.stdout.txt` and `done.txt`.

```bash
mkdir -p results/pi5/smoke && scp -i ~/.ssh/id_ed25519_pi 'admin@192.168.0.105:s2st/results/smoke/*' results/pi5/smoke/
```

**Power and heat** (`monitor.jsonl`, 42 samples, 1 s apart). The run is valid: there was no
under-voltage and no throttling at any point.

| Item | Value (measured) |
|---|---|
| Throttle flags during the run | none (`0x0` in every sample) |
| 5 V input | 4.89-4.98 V |
| CPU clock | 2.4 GHz under load; 1.5-1.6 GHz between segments (`ondemand`) |
| Temperature | 44.4 °C at the start, 58.2 °C peak (no cooler; 30 s is far too short to show the long-run limit) |
| PMIC rail power (board, not wall) | 1.5-6.2 W, median 2.4 W |

**Hub** (`hub.events.jsonl`; settings `sim/hub_pi5_board.json`: ASR on cores 0-1, MT on cores 2-3,
2 threads each). 5 segments, all 10 languages each, 50 translations:

| Item | Value (measured, 30 s of audio) |
|---|---|
| Model load | 4.35 s; memory 1464 MB after load, peak 1758 MB |
| ASR keeping up | each commit was made 0.19 s (once 0.40 s) of wall time after its audio time, so ASR ran in real time |
| MT speed, all 10 languages in one batch | 38.5-65.9 ms per decode step per segment, **mean 55.4 ms** (142 steps, 7.87 s) |
| MT encoder, once per segment | 0.026-0.065 s |
| Translation published after the segment's last word | 1.07-3.99 s over the 50 translations, median 2.90 s |

How this compares with the earlier projections ([HISTORY.md](HISTORY.md)):
- **MT per step.** The projection for a Pi 5 at 2 threads was 73-120 ms per step. The measured mean,
  55.4 ms, is faster than the whole projected range.
- **Text delay.** The projected median was 2.5-4.1 s; this run's 2.90 s falls inside that range. But the
  definitions differ: this run counts from the segment's last ASR word, the projection from when the
  speaker stops as marked by VAD on the clean source.
- **Too small to replace the projections.** It is 5 segments, and the first segment includes warm-up
  (65.9 ms per step). The full 16-minute run (SIM_REPORT section 8, step 2) is the real measurement.

ASR made the same errors as on the PC: "Goth" for "Goethe", "Fitched" for "Fichte", "Balgoma" for "While Goma".

## 6. Full hub measurement: the whole 15.7 min test stream (started 17:59:02)

This is step 2 of "What to measure next" in SIM_REPORT section 8, with the Pi's home-folder paths.
At the start the Pi was at 42.8 °C with `throttled=0x0`. Script `~/s2st/full.sh` on the Pi:

```bash
#!/bin/bash
# Full hub measurement (SIM_REPORT section 8, step 2): the whole 15.7 min FLEURS test stream, real time,
# simulation hub settings pinned to cores 0-1 (ASR) and 2-3 (MT), monitor alongside.
mkdir -p /home/admin/s2st/results/pi5_hub && cd /home/admin/s2st/app || exit 1
R=/home/admin/s2st/results/pi5_hub
~/s2st/venv/bin/python deploy/pi/pi_monitor.py $R/monitor.jsonl & MON=$!
T0=$(date +%s)
ASR_MODELS=$HOME/s2st/data/models/asr HUB_IP=192.168.0.105 timeout 1500 ~/s2st/venv/bin/python -m s2st.hub \
  --input wav:$HOME/s2st/data/eval/streams/fleurs80/stream.wav \
  --config sim/hub_pi5_board_home.json --log $R/hub.events.jsonl > $R/hub.stdout.txt 2>&1
echo "exit=$? wall_s=$(( $(date +%s) - T0 ))" > $R/done.txt
kill $MON; sync
```

Started detached:

```bash
ssh -n -i ~/.ssh/id_ed25519_pi admin@192.168.0.105 'setsid nohup ~/s2st/full.sh > /dev/null 2>&1 < /dev/null &'
```

The script writes into a new, empty folder and never deletes anything: an earlier version cleared old
results with `rm -f $R/*`, which a safety check blocked.

The analysis, once the run ends (on the PC, in `edge_s2st/`):

```bash
mkdir -p results/sim/pi5_hub && scp -i ~/.ssh/id_ed25519_pi 'admin@192.168.0.105:s2st/results/pi5_hub/*' results/sim/pi5_hub/
python sim/analyze_run.py results/sim/pi5_hub --config '{"label":"measured","hub_mem":"pi5-8gb"}'
python bench/build_report.py
```

## 7. Full hub measurement: results (finished 18:15:01, measured)

`exit=0 wall_s=957`; no reboot. Logs are in `results/sim/pi5_hub/` (`hub.events.jsonl`,
`monitor.jsonl`, `hub.stdout.txt`, `done.txt`). The analysis (`summary.json` there, and a row in
`results/sim/table_hub.jsonl` labelled measured) was run with the commands at the end of step 6.
SIM_REPORT was rebuilt with it.

**The run is valid.** None of the 957 monitor samples shows under-voltage, a frequency cap or throttling.

| Power and heat (measured, no cooler, Nothing charger with the new cable) | Value |
|---|---|
| 5 V input | 4.882 V minimum, 4.957 V median |
| CPU clock | 2.4 GHz in 96.1% of samples; the rest 1.5-1.6 GHz between segments (`ondemand`, not throttling) |
| Temperature | 43.3 °C at the start, **77.4 °C peak**, 66.4 °C at the end. It climbed steadily (2-minute maxima: 64, 69, 72, 74, 75, 75, 75, 77 °C), close to the 80 °C soft limit. A longer session needs a cooler. |
| PMIC rail power (board, not wall) | median 3.1 W, 90th percentile 5.4 W, max 6.6 W |

**Hub** (80 FLEURS sentences, 944 s of audio, 163 segments; settings `sim/hub_pi5_board.json`):

| Item | Measured on the Pi 5 | Simulated on the PC (`stage1_hub4g`, same settings) |
|---|---|---|
| Speaker stop → translated text, all 800 sentence-language pairs, p50 / p90 | **1.96 / 3.04 s** | 1.45 / 1.97 s |
| All 10 languages published, p50 / p90 | **2.26 / 3.44 s** | 1.65 / 2.23 s |
| Commit delay on the audio clock, p50 / p90 | 0.57 / 0.92 s | 0.57 / 0.92 s (the same, as expected: it does not depend on the CPU) |
| Commit delay in wall time, p50 / p90 | 0.78 / 1.14 s | 0.79 / 1.14 s |
| MT, mean ms per decode step (10 languages in one batch, 2 threads) | **55.5 ms** | 32.7 ms |
| MT wall time per segment, p50 / p90 | 1.34 / 2.74 s | |
| Peak memory (resident) | 2088 MB | 2116 MB |
| Multicast sent | 14,420 datagrams, 2.03 MB in 944 s (about 2.1 kB/s; no nodes joined) | |

Per language, p50 ranges from 1.70 s (Malay) to 2.20 s (Dzongkha); see SIM_REPORT section 3.3.

**Compared with the projection** (SIM_REPORT section 3.3, trace-driven, Pi/PC ratio 2.36-3.88):
- **Delay is below the whole projected range.** The projection was p50 2.45-4.18 s and p90 3.93-6.99 s
  for all pairs; the measured values are 1.96 and 3.04 s. All 10 languages were projected out by
  2.82-4.77 s at p50, against 2.26 s measured.
- **The reason is translation speed.** The measured Pi/PC ratio for the MT step is 55.5 / 32.7 = **1.70**,
  below the 2.36-3.88 range used for every projected Pi 5 number.
- **This is int8 MT only.** The voices (fp32, other kernels) have not been measured on a Pi, so the
  projected Pi 5 and node voice cells keep their projection labels until `bench/board_bench.sh` runs on
  a board.

**Limits of this run**
- No cooler: it peaked at 77.4 °C and was still rising.
- No official supply: it was a Nothing 65 W charger on a short cable. The voltage held during this run.
- 16 minutes only.
- Input was a WAV file, not a microphone.
- No nodes were listening, so this measures the hub's compute only, not Wi-Fi delivery.

## 8. Demo: hub on the Pi, one node container on the PC (2026-12-23)

Layout (everyone on the same Wi-Fi, 192.168.0.x):

| Part | Where | Address |
|---|---|---|
| Hub: ASR + MT for all 10 languages, web UI | Pi 5, `~/s2st/demo.sh` | `http://192.168.0.105:8080` |
| Speaker page (the hub's microphone input) | PC browser, through an SSH tunnel to the Pi | `http://localhost:8080/speak` (code 2468), or `/demo` |
| Node n1: one receiver, Piper voice, starts on French | PC, Docker container `s2s-demo-n1` (2 cores, 600 MB) | `http://192.168.0.100:8081/?lang=fra_Latn` from any device |

Why the tunnel: a browser only opens the microphone on https or on `localhost`. The tunnel makes
the Pi's page appear at `localhost:8080` on the PC. Other devices can still view the hub's caption page
at `http://192.168.0.105:8080/`, but they can't be the speaker without https.

Why unicast (`--net-mode ucast`) and not multicast: Docker Desktop on Windows sits behind a NAT
and does not pass Wi-Fi multicast into a container. In unicast mode the node subscribes to the hub at
`192.168.0.105:5399` every 2 s, and the hub sends that language's text straight to it.

Fix needed for this (in `s2st/net.py`): the hub used to send unicast from a random port, so the NAT
dropped the replies. The hub got 30 segments out, and the node received none. Now all hub unicast
(data, map and repairs) leaves from port 5399, the address the node sent to. Multicast is unchanged.
After the fix the node received and spoke 3 of 3 French segments from a 20 s test clip.

Steps:

```bash
# Pi: start the hub (it loads in about 5 s). Logs go to ~/s2st/results/demo/.
ssh -i ~/.ssh/id_ed25519_pi admin@192.168.0.105 'setsid nohup ~/s2st/demo.sh >/dev/null 2>&1 < /dev/null &'
# PC: the node container (repo mounted, so the node runs the PC's copy of the code)
MSYS_NO_PATHCONV=1 docker run -d --name s2s-demo-n1 -p 8081:8081 --cpuset-cpus=8,10 --memory=600m --memory-swap=600m \
  -v edge-s2st:/data -v "$(pwd -W):/work" -w /work edge-s2st:sim python sim/node.py --lang fra_Latn --threads 2 \
  --ui none --node-id n1 --hub 192.168.0.105 --net-mode ucast --web 8081 --log results/sim/demo/node_n1.jsonl
# PC: the tunnel for the speaker page (keep it open)
ssh -N -i ~/.ssh/id_ed25519_pi -L 127.0.0.1:8080:127.0.0.1:8080 admin@192.168.0.105
```

Stop: `docker rm -f s2s-demo-n1` on the PC, close the tunnel, and on the Pi `pkill -f "python -m s2st.hub"`
(demo.sh then stops its monitor).

Caveats:
- The Pi's and the PC's clocks differ by about 1 s (the node's `t_recv` comes out before the hub's `t_send`).
  So latencies taken from timestamps on two different machines are wrong by that much. Use only
  timestamps from one machine.
- Unicast scales with listeners. Each node gets its own copy, which is fine for a demo; multicast is still the design for many nodes.

## 9. Voltage check and context-aware MT benchmarks on the Pi 5 (2026-12-24, measured)

Use `admin@pi.local` as the SSH host name going forward (rather than hard-coding `192.168.0.105`).

### Idle voltage check (read-only)
5 samples 1 s apart via `vcgencmd pmic_read_adc EXT5V_V`:
- `EXT5V_V`: **5.167 V** steady (idle), `throttled=0x0`, `usb_max_current_enable=0`, 0 kernel under-voltage events, 44.4 °C, 1.60 GHz.

### Deploying `nllb600m-v3k3x-ctx` (delta transfer)
Only `step.int8.onnx` (1.1 MB), `step.int8.onnx.data` (236 MB), and `meta.json` differ from `nllb600m-v3k3x`. They were copied to `~/s2st/data/models/nllb600m-v3k3x-ctx`, verified with `sha256sum -c SHA256SUMS`, symlinked to the unchanged encoder/embedding/tokenizer files in `../nllb600m-v3k3x/`, and flushed with `sync`. Updated `s2st/mt_nllb_ort3.py` and `s2st/pipeline.py` were copied to `~/s2st/app/s2st/`.

### Measured Pi 5 MT context benchmarks (cores 2–3, 2 threads, `B = 10`, 12 multi-seg FLEURS sentences = 33 segments)

Raw JSONs and 1 s `pi_monitor.py` logs are in `results/pi5/ctx_bench/`. Full design and PC quality comparison are in [MT_CONTEXT.md](MT_CONTEXT.md).

1. **First pass (`TopK=2`, cap 64, back-to-back without cooldown; `results.json`, `monitor.jsonl`):**
   - `orig_v3_n0`: wall p50/p90 **0.897 / 2.017 s** (41.1 ms/step, HWM 832.7 MB).
   - `ctx_v4_n0`: wall p50/p90 **0.821 / 1.779 s** (36.3 ms/step, HWM 832.7 MB) — 12% faster at `n=0`.
   - `ctx_n1_midonly`: wall p50/p90 **1.297 / 2.344 s** (prefill 542 ms mean / 1015 ms p90, `fb=16`, HWM 1027.2 MB).
   - `ctx_n1_all`: wall p50/p90 **1.792 / 3.061 s** (prefill 545 ms mean, `fb=26`, HWM 1037.9 MB) — **caveat:** 8/199 monitor samples hit thermal throttling at 83.4 °C at the end of this run (no cooler). Power held cleanly (`5.097 V` min).
2. **Second pass (`TopK=4` EOS+punctuation skip + unified batch caps 32 cross / 48 mid, 10 s pauses between modes; `results_k4.json`, `monitor_k4.jsonl`):**
   - **Valid run:** 146 samples, **`throttled_now=0`**, `5.097 V` min / `5.136 V` median, `48.3 → 78.5 °C`, PMIC `4.52 W` median / `5.55 W` max.
   - `ctx_v4_n0`: wall p50/p90 **0.849 / 1.799 s** (37.3 ms/step).
   - **`ctx_mid_k4_cap48`** (15/33 ctx): wall p50/p90 **1.103 / 2.148 s** (prefill 454 / 704 ms, `fb=1`, HWM 1001.8 MB).
   - **`ctx_all_k4_cap32`** (25/33 ctx): wall p50/p90 **1.479 / 2.253 s** (mean 1.446 s, prefill 451 / 670 ms, `fb=5`, HWM 929.9 MB).
