# Install the hub on a Raspberry Pi 5

The hub listens to an English speaker through a USB microphone, runs streaming ASR and NLLB into
10 languages, and multicasts the translated **text only** over its own Wi-Fi network, one UDP group
per language (`s2st/hub.py`, `s2st/net.py`). It never synthesizes speech. Each listener has a
**node board** (for example a Radxa Cubie A7Z) that joins one language group, synthesizes the
text with one voice and plays it on its own speaker (`sim/node.py`). Audio never crosses the Wi-Fi.

```
USB mic -> s2st.hub (ASR -> segmenter -> NLLB x10; no TTS)
        -> s2st.net.HubNet: UDP multicast, one group per language + a control group,
           repeats + unicast NACK repair -> Wi-Fi AP (NetworkManager)
        -> node boards (sim/node.py: one voice each -> local speaker)
```

**Status:** none of this has run on a real Pi 5 yet. Every hub number in `SIM_REPORT.md` is
simulated on a PC or projected. The node boards have no installer yet; they run `sim/node.py`
(section 6). The earlier single-box design, where the Pi also synthesized every voice and streamed
audio to phone browsers, is described in `HISTORY.md`.

Files in this directory:

| file | what it does |
|---|---|
| `install.sh` | apt packages, user `s2st`, app in `/opt/s2st/app`, venv with pinned aarch64 wheels, models, systemd unit |
| `requirements-pi.txt` | pinned Python wheels (same versions as the `edge-s2st:dev` image) |
| `hotspot.sh` | the access point: SSID/password, band, country, `10.42.0.1` shared mode, captive DNS, QR codes |
| `s2st.service` | systemd unit: restart, nice, CPU affinity, port 80 without root (demo web app only) |
| `s2st.socket` | optional socket activation for port 80 (demo web app only; alternative to the capability in the unit) |
| `s2st.env` | default `/etc/default/s2st`: program to run (`s2st.hub`), microphone, transport, demo web app |
| `pi5_config.json` | hub pipeline settings: the simulation's hub settings (`sim/hub_pi5_board.json`), ASR on cores 0-1, MT on cores 2-3, no TTS |
| `audio_check.sh` | lists capture devices, records a 16 kHz test, prints the level |
| `perf_optional.sh` | **optional, device-only**: CPU governor, overclock, quiet timers |
| `BENCHMARK_ON_PI.md` | how to measure the hub on a real Pi 5 |

Sources for the hardware and network facts below are `edge_s2st/research/pi5_hw.md`,
`net_audio.md` and `net_audio.verify.md`. Where a number was measured on another board, or not
measured at all, the text says so.

## 1. Hardware

- **Raspberry Pi 5** with 8 GB of RAM. The hub loads NLLB 600M int8, the streaming ASR and the
  Silero VAD; no voices. The simulated hub peaked near 2.1 GB resident on x86, so a 2 GB board is
  out and 4 GB leaves headroom (`SIM_REPORT.md` section 6, SIMULATED; arm64 memory unmeasured).
  Smaller boards were not tested.
- **Active Cooler, or an equivalent fan.** It is mandatory. A bare board soft-throttles within
  30 s of a 4-core load (2256 MHz at 83.4 °C). With the Active Cooler, 2400 MHz holds at 60-71 °C.
- **5 V / 5 A USB-C PD supply**, or a power bank that offers that profile. Without it, the Pi
  caps USB peripherals (the microphone) at 600 mA. Under-voltage throttling starts below
  about 4.63 V. Measured wall power for a Pi 5 is 2.4-3.3 W idle and 10.5-13.9 W under inference
  [research]. The hub's own power draw has not been measured, so battery size is still open.
- **USB microphone** (UAC class, no driver needed). The Pi 5 has no analogue audio input.
- **Wi-Fi for the node boards.** Every listener's node is one station on the hub's access point.
  - The onboard radio is fine for **up to about 8 stations**. New clients failed once there were
    more than 8 with the default firmware (measured on a Pi 5).
  - With `hotspot.sh --minimal-fw`, up to 19 is the expected figure. That comes from RaspAP and
    was not measured on a Pi 5.
  - For about 50 nodes, add an AP-class radio:
    - a USB **MT7612U** adapter (mt76x2u driver, 128 station slots, rated "very solid" in
      5 GHz AP mode by morrownr), used with `--ifname wlan1`; or
    - a small **MT7981/MT7986 router** (mt7915 family, about 522 slots) in access-point
      (bridge) mode, cabled to the Pi's Ethernet port (see 3.4).
  - Avoid MT7921AU/MT7925U adapters (at most 13 stations) and Intel cards (no 5 GHz AP).

## 2. Install

1. **OS.** Flash Raspberry Pi OS Lite **64-bit**, Bookworm or Trixie. In Raspberry Pi Imager,
   set the hostname, user, SSH and **Wi-Fi country**. For the install itself, connect the Pi
   to the internet by Ethernet.
2. **Copy this project** to the Pi, for example `git clone` the repository or
   `rsync -a edge_s2st/ pi@<pi>:edge_s2st/`.
3. **Models.** The hub needs the NLLB folder `nllb600m-v3k3x`, the ASR folder and the Silero VAD
   (paths in `pi5_config.json`). The NLLB build needs torch and about 8 GB of RAM, so build the
   models on the development machine (the Docker volume `edge-s2st`, see the top-level README) and
   copy them over:

   ```bash
   # on the development machine: copy the model folders out of the Docker volume
   docker run --rm -v edge-s2st:/data -v "$PWD/s2st-models:/out" alpine \
       sh -c 'cp -a /data/models/nllb600m-v3k3x /data/models/asr /data/models/vad /out/ 2>/dev/null; ls /out'
   # put s2st-models/ on a USB stick, or rsync it to the Pi
   ```

   Copy only the ASR model the configuration uses (`nemotron-560`). The hub needs no TTS voices.
   `tools/package_models.py` also works, but it puts NLLB in `nllb/` (then set `mt_dir` in
   `pi5_config.json` to `/data/models/nllb`) and packs every voice, which the hub does not use.
4. **Run the installer** on the Pi:

   ```bash
   cd edge_s2st/deploy/pi
   sudo ./install.sh --models-from /media/<user>/<stick>/s2st-models
   # or fetch the ASR model directly on the Pi (needs internet; NLLB still comes from the dev machine):
   sudo ./install.sh --models-from devbox:/path/s2st-models --fetch asr
   ```

   The installer does the following:
   - installs apt packages (`python3-venv`, `libportaudio2`, `libsndfile1`, `alsa-utils`,
     `network-manager`, `dnsmasq-base`, `iw`, `rfkill`, `qrencode`, `openssl`; also `libopus0` and
     `espeak-ng`, which the hub does not need);
   - creates the system user `s2st` (group `audio`);
   - copies the app to `/opt/s2st/app` and creates a venv in `/opt/s2st/venv`;
   - installs `requirements-pi.txt` with `--only-binary=:all:`. On 2026-12-16 every pinned
     package had a manylinux aarch64 wheel for CPython 3.11 (Bookworm) and 3.13 (Trixie);
   - runs an import check;
   - writes `/etc/default/s2st` (`S2ST_MODULE=s2st.hub`), then enables and starts `s2st.service`.

   For an offline re-install, use `--no-apt` with `--wheelhouse DIR`.
5. **Hub address.** `/etc/default/s2st` sets `HUB_IP=10.42.0.1`, the access-point address (change it with `hotspot.sh --address`). The hub announces this
   address to the nodes for repairs. Without it, it announces whatever its host name resolves to,
   which on Raspberry Pi OS is usually `127.0.1.1`.
6. **Access point:** see the next section. Then check the hub as in section 4 and start a node as
   in section 6.

## 3. Wi-Fi access point (`hotspot.sh`)

```bash
sudo ./hotspot.sh --country IN --ssid S2ST-Translate --password 'choose-8+chars' --band 5
sudo ./hotspot.sh --status        # state and number of associated stations
sudo ./hotspot.sh --down
```

### 3.1 What it configures

- **NetworkManager connection `s2st-ap`:** AP mode, WPA2-PSK (CCMP), Wi-Fi power save off,
  `ipv4.method shared` at `10.42.0.1/24`, IPv6 off.
  - Shared mode means NetworkManager runs dnsmasq for DHCP and DNS. NetworkManager 1.42.4 and
    1.52.0 set no DHCP lease limit for it (checked in their sources).
  - AP isolation is requested through NetworkManager's `802-11-wireless.ap-isolation`.
    Whether the radio driver enforces it was not verified. Nodes only talk to the hub, never to
    each other.
- **Regulatory domain** via `raspi-config nonint do_wifi_country`, plus a `cfg80211` module
  option. 5 GHz AP mode needs a correct country.
- **Captive-portal DNS** (on by default, `--no-captive-dns` turns it off): every host name
  resolves to `10.42.0.1`. It only matters when phones open the optional demo web app
  (section 7), and only if that runs on port 80. Node boards do not use it.
- **Optional `--rto-min 20`:** lowers TCP's minimum retransmission timeout on the AP subnet. It
  only affects the demo web app (TCP). Hub-to-node text is UDP with its own repair.

### 3.2 Choosing the band

| | 5 GHz (default, channel 36) | 2.4 GHz (channel 6) |
|---|---|---|
| Interference | low | usually crowded |
| Range and walls | shorter | longer |
| Onboard radio client limit | about 8 (default fw) / 19 expected (minimal fw) | same: the limit is in the firmware |
| Notes | stay on non-DFS channels 36-48 (the minimal firmware has no DFS or ACS) | — |

Check that the node board's radio supports the chosen band.

### 3.3 Multicast delivery to the nodes

- Each language has its own group (239.192.10.11-239.192.10.20, UDP ports 5411-5420). A control
  group (239.192.10.1:5400) carries the language map every 2 s, so nodes need no per-site setup.
- Each segment is sent 3 times, 0.03 s apart (`--repeats`, `--repeat-gap`). A node that sees a gap
  asks the hub for the segment by unicast (NACK to UDP port 5399, the `HUB_IP` address).
- **Multicast on Wi-Fi** has no ACKs, goes out at the lowest basic rate, and waits for the next
  DTIM beacon when any station is in power save. The onboard Pi 5 radio's driver has no
  multicast-to-unicast conversion (`SIM_REPORT.md` sections 5 and 6). The repair layer was only
  tested in the container simulation (`SIM_REPORT.md` section 3.10).
- **Which interface:** `s2st/net.py` does not pick one, so the kernel routing table decides. Check
  on the Pi with `ip route get 239.192.10.15`: it should name the AP interface (`wlan0`). If it
  names `eth0` (an Ethernet default route) or fails (no route at all on an offline Pi), add a
  route for 239.192.10.0/24 on the AP interface. This has not been tried on a Pi.
- **Fallback:** if multicast does not reach the nodes, run the hub with `--net-mode ucast` (add it
  to `S2ST_ARGS`, or set `NET_MODE=ucast`) and the nodes with `--net-mode ucast --hub 10.42.0.1`
  (they cannot learn the address from the multicast map then). Nodes subscribe by unicast and the
  hub sends one copy per node.

The per-phone audio airtime figures of the earlier single-box design no longer apply: no audio
crosses the Wi-Fi (earlier single-box design, see HISTORY.md).

### 3.4 External access point (more than ~8 node boards)

- **USB MT7612U:** `sudo ./hotspot.sh --ifname wlan1 --country IN ...`. Turn the onboard
  radio off, or leave it unconfigured.
- **Router in AP / bridge mode, cabled to `eth0`:**
  1. Disable DHCP on the router. Let the Pi serve DHCP and DNS on the cable:

     ```bash
     sudo nmcli connection add type ethernet ifname eth0 con-name s2st-lan autoconnect yes \
          ipv4.method shared ipv4.addresses 10.42.0.1/24 ipv6.method disabled
     ```

  2. Set the router's SSID, password and channel on the router itself.
  3. Multicast now also depends on the router. Routers with IGMP snooping can drop group traffic
     when no IGMP querier is present. If the nodes get no text, turn snooping off or run the hub
     with `--net-mode ucast`. The multicast route (3.3) must point at `eth0` in this setup.

## 4. The service

```bash
systemctl status s2st          # running?
journalctl -u s2st -f          # logs; READY {"input", "net", "ip"} once the models are loaded
sudo systemctl restart s2st    # after editing /etc/default/s2st
```

- `READY` shows the input (`alsa:USB`), the transport mode and the repair address the nodes are
  told. That address must be `10.42.0.1` (section 2, step 5).
- `SPEAKER_CODE` is printed only in the browser-microphone demo (`--input speak`, section 7).
- For an event log, set `S2ST_LOG=/data/logs/hub.events.jsonl`. It holds the segments, the
  latencies, and every second an `ev="res"` line with memory, CPU per stage and the network send
  queue. `sim/analyze_run.py` summarizes such a log only for the FLEURS test-stream run in `BENCHMARK_ON_PI.md` (it maps segments to that stream's sentences); for a live-microphone log, read the `ev="res"` lines directly.

`s2st.service` runs `python -m $S2ST_MODULE $S2ST_ARGS` from `/opt/s2st/app` as user `s2st`. By
default that is `python -m s2st.hub --config /opt/s2st/app/deploy/pi/pi5_config.json`. Its settings:
- `Restart=always`.
- `Nice=-5` for the whole service. `LimitNICE=-15` lets the optional demo web app's thread raise
  itself further (`S2ST_THREAD_NICE`).
- `CPUAffinity=0-3` as the outer bound. The pipeline pins ASR to cores 0-1 and MT to cores 2-3
  (`pi5_config.json`).
- `AmbientCapabilities=CAP_NET_BIND_SERVICE`, the only privilege. It is needed only if the demo web
  app runs on port 80. The multicast transport uses unprivileged UDP ports (5399, 5400, 5411-5420).
  Socket activation through `s2st.socket` is the alternative to that capability.
- `ProtectSystem=full`, `ProtectHome=yes`, `PrivateTmp=yes`, and write access only to `/data`
  and `/var/lib/s2st`.

`pi5_config.json` holds only fields of `s2st.pipeline.Config`; `load_config` rejects unknown
keys. `"tts": null` because the hub never synthesizes (`s2st.hub` also forces it).

The `server.BroadcastServer` publisher contract (`publish_audio`, `audio_demand`) belonged to the
earlier single-box entry point `s2st.device` (see HISTORY.md). The hub publishes through
`s2st.net.HubNet`.

## 5. Microphone

```bash
arecord -l                                  # is the USB microphone there?
./audio_check.sh plughw:CARD=Device,DEV=0 5 # record 5 s at 16 kHz mono, print peak / RMS in dBFS
alsamixer -c 1                              # F4: capture gain
/opt/s2st/venv/bin/python -m sounddevice    # the PortAudio names the hub uses
```

- The hub opens the microphone through PortAudio. Give it a substring of the PortAudio input name,
  or its index: `S2ST_AUDIO_DEVICE=USB` in `/etc/default/s2st` (the default), or
  `S2ST_INPUT=alsa:USB`, or `--input alsa:USB` in `S2ST_ARGS`. The order is `--input`, then
  `S2ST_INPUT`, then `alsa:$S2ST_AUDIO_DEVICE`, then the default input.
- The ALSA `plughw:` name is only for `audio_check.sh`. If the microphone cannot capture 16 kHz,
  the hub captures at its native rate and resamples.
- Aim for speech peaks around -12 to -6 dBFS without clipping. The script flags clipping and
  very quiet input.
- Keep the microphone 10-30 cm from the speaker's mouth.
- Bluetooth microphones add latency and are not recommended.

## 6. Listener nodes

There is no node installer yet. A node board runs `sim/node.py` from a copy of this project, with
numpy, onnxruntime, piper-tts, soundfile and espeak-ng, and its voice under `/data/models/tts`
(the same needs as `bench/board_bench.sh`):

```bash
python sim/node.py --lang swh_Latn --hub 10.42.0.1 --audio aplay --log node.jsonl   # APLAY_DEVICE = the DAC
```

- The node loads one voice, joins its language group and plays what arrives. It speaks faster when
  it runs late and skips a segment that would start more than 6 s late.
- Language knob and volume: JSON datagrams to `127.0.0.1:5390` (`{"cmd":"lang","lang":"fra_Latn"}`,
  `{"cmd":"volume","value":0.5}`, `{"cmd":"status"}`). `--ui curses` draws a text screen.
- `--hub 10.42.0.1` makes the node send repairs there even if the map announces another address.
- Node board candidates and their per-voice results are in `SIM_REPORT.md` section 4. Measure a
  board with `bash bench/board_bench.sh <board-name>` (see `BENCHMARK_ON_PI.md`).

## 7. Optional demo web app (`--web-port`)

The pages in `server/` are a demo stand-in for the hardware, not the product. With
`--web-port 8080` in `S2ST_ARGS` (or `S2ST_WEB_PORT=8080`), the hub also serves:
- the captions, English and translated, straight from the hub (text only);
- `/speak`, the browser speaker page, for `--input speak` (the hub then prints `SPEAKER_CODE`).
  Browsers open the microphone only on https or localhost: set `S2ST_HTTPS_PORT=8443`
  (self-signed certificate in `S2ST_CERT_DIR`);
- `/demo`, one page with the speaker and every node's listener page (`--demo-nodes LANG@PORT,...`).

The other `S2ST_<FIELD>` settings in `/etc/default/s2st` (captive mode, codes, thread nice) apply
only to this web app. `sim/run_demo.sh` runs the same demo on a PC with node containers. Optional:
`sudo /opt/s2st/venv/bin/pip install --only-binary=:all: uvloop==0.24.0` runs the web app's event
loop on uvloop (`S2ST_UVLOOP=auto`); no speed figure is claimed.

The phone onboarding notes (QR codes, browser audio, Android mobile data, fonts) belonged to the
earlier single-box design, see HISTORY.md; they are in this file's git history.

## 8. OPTIONAL device-only performance settings

> **Only for the Raspberry Pi in the hub. Never on a development PC.** `perf_optional.sh`
> refuses to run unless the board reports "Raspberry Pi 5" and `--i-am-on-the-pi` is passed.
> Nothing here is needed for correct operation; measure before and after.

```bash
sudo ./perf_optional.sh --i-am-on-the-pi --governor        # cpufreq "performance" at every boot
sudo ./perf_optional.sh --i-am-on-the-pi --quiet-timers    # no apt/man-db timers during a talk
sudo ./perf_optional.sh --i-am-on-the-pi --overclock 2800  # arm_freq=2800 + over_voltage_delta (reboot)
sudo ./perf_optional.sh --i-am-on-the-pi --undo
```

- **Governor `performance`:** removes the clock ramp-up at the start of each burst of work. It
  costs idle power.
- **Overclock (`arm_freq` up to 3000, the firmware cap):** the gains are small and it needs the
  Active Cooler and a 5 A supply.
  - Raspberry Pi measured Geekbench 6 single-core +17% but multi-core only +2% at 3.0 GHz.
  - The LPDDR4X clock is fixed, so memory-bound decoder steps barely move: 4-thread decode was
    +9% for +60% clock.
  - Jeff Geerling found 3.0 GHz cost about 20% more power for about 10% speed-up.
  - Afterwards, under full load, check that `vcgencmd get_throttled` stays at `0x0` and watch
    `vcgencmd measure_temp`.
- Also worth checking on the image: `dmesg | grep -i numa` should show the NUMA interleave of
  current Raspberry Pi OS kernels.

## 9. Troubleshooting

| symptom | check |
|---|---|
| node cannot join the Wi-Fi | `hotspot.sh --status`. Correct `--country`? More than ~8 stations on the onboard radio? Does the node's radio support the band? Try `--no-pmf` |
| node joins but gets no text | `ip route get 239.192.10.15` names the AP interface (3.3)? Multicast blocked by an external router (3.4)? Try `--net-mode ucast` on the hub. The hub log's `ev="res"` lines show the `net` counters |
| node misses segments, no repairs | the hub's `READY` line shows `"ip": "127.0.1.1"`: set `HUB_IP=10.42.0.1`, or start the node with `--hub 10.42.0.1` |
| node audio stutters or skips | the node's own synthesis speed, not the Wi-Fi: `bash bench/board_bench.sh` on the node. Some translated speech is longer than the source (`SIM_REPORT.md` section 3.4) |
| hub prints no `READY` | `journalctl -u s2st -e`. Missing model folders under `/data/models` (`pi5_config.json` paths)? Unknown key in the config? |
| hub hears nothing | `audio_check.sh`, then `python -m sounddevice`: does `S2ST_AUDIO_DEVICE` match a PortAudio input name? |

## 10. Licences

| where | component | licence |
|---|---|---|
| hub | Python wheels | see `requirements-pi.txt`; soxr is LGPL-2.1+ |
| hub | NLLB-200 600M and the ASR model | NLLB is CC-BY-NC-4.0 (non-commercial); ASR see `edge_s2st/asr/MANIFEST.json` |
| node boards | piper-tts and the voices | piper-tts is GPL-3.0-or-later; voices see `edge_s2st/tts/MANIFEST.json`. Some voices are CC-BY-NC |
| demo web app only | Noto fonts (`server/static/fonts`) | SIL OFL 1.1 (`OFL-*.txt`, provenance and hashes in `MANIFEST.json`) |
| demo web app only | `opus-decoder.min.js` 0.7.12 | MIT; the bundled libopus is BSD (`server/static/vendor`, `VENDOR.json`) |
