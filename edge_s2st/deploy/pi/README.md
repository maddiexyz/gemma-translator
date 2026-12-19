# Edge S2ST on a Raspberry Pi 5: install, Wi-Fi access point, service

The device listens to an English speaker through a USB microphone, translates live into 10
languages and serves captions and speech to listeners' phones over its own Wi-Fi network.
Phones open `http://10.42.0.1/` in an ordinary browser. No app and no internet are needed.

```
USB mic -> pipeline (ASR -> NLLB x10 -> TTS, s2st/pipeline.py) -> server.BroadcastServer
        -> WebSocket per phone (captions + Opus / mu-law / PCM audio) -> Wi-Fi AP (NetworkManager)
```

Files in this directory:

| file | what it does |
|---|---|
| `install.sh` | apt packages, user `s2st`, app in `/opt/s2st/app`, venv with pinned aarch64 wheels, models, systemd unit |
| `requirements-pi.txt` | pinned Python wheels (same versions as the `edge-s2st:dev` image) |
| `hotspot.sh` | the access point: SSID/password, band, country, `10.42.0.1` shared mode, captive DNS, QR codes |
| `s2st.service` | systemd unit: restart, nice, CPU affinity, port 80 without root |
| `s2st.socket` | optional socket activation for port 80 (alternative to the capability in the unit) |
| `s2st.env` | default `/etc/default/s2st` (program to run and server settings) |
| `audio_check.sh` | lists capture devices, records a 16 kHz test, prints the level |
| `perf_optional.sh` | **optional, device-only**: CPU governor, overclock, quiet timers |

Sources for the hardware and network facts below are `edge_s2st/research/pi5_hw.md`,
`net_audio.md` and `net_audio.verify.md`. Where a number was measured on another board, or not
measured at all, the text says so.

## 1. Hardware

- **Raspberry Pi 5** with 8 GB of RAM. The models (NLLB 600M int8, streaming ASR, TTS voices) and
  the OS fit in 8 GB, which leaves headroom. Smaller boards were not tested.
- **Active Cooler, or an equivalent fan.** It is mandatory. A bare board soft-throttles within
  30 s of a 4-core load (2256 MHz at 83.4 °C). With the Active Cooler, 2400 MHz holds at 60-71 °C.
- **5 V / 5 A USB-C PD supply**, or a power bank that offers that profile. Without it, the Pi
  caps USB peripherals (the microphone) at 600 mA. Under-voltage throttling starts below
  about 4.63 V. Measured wall power for a Pi 5 is 2.4-3.3 W idle and 10.5-13.9 W under inference.
  A 74 Wh pack (20,000 mAh at 3.7 V) therefore lasts about 6 h at 12 W, before conversion losses.
- **USB microphone** (UAC class, no driver needed). The Pi 5 has no analogue audio input.
- **Wi-Fi for the listeners:**
  - The onboard radio is fine for **up to about 8 phones**. New clients failed once there were
    more than 8 with the default firmware (measured on a Pi 5).
  - With `hotspot.sh --minimal-fw`, up to 19 is the expected figure. That comes from RaspAP and
    was not measured on a Pi 5.
  - For about 50 listeners, add an AP-class radio:
    - a USB **MT7612U** adapter (mt76x2u driver, 128 station slots, rated "very solid" in
      5 GHz AP mode by morrownr), used with `--ifname wlan1`; or
    - a small **MT7981/MT7986 router** (mt7915 family, about 522 slots) in access-point
      (bridge) mode, cabled to the Pi's Ethernet port (see 3.3).
  - Avoid MT7921AU/MT7925U adapters (at most 13 stations) and Intel cards (no 5 GHz AP).

## 2. Install

1. **OS.** Flash Raspberry Pi OS Lite **64-bit**, Bookworm or Trixie. In Raspberry Pi Imager,
   set the hostname, user, SSH and **Wi-Fi country**. For the install itself, connect the Pi
   to the internet by Ethernet.
2. **Copy this project** to the Pi, for example `git clone` the repository or
   `rsync -a edge_s2st/ pi@<pi>:edge_s2st/`.
3. **Models.** The NLLB ONNX export needs torch and about 8 GB of RAM, so build the models on
   the development machine (the Docker volume `edge-s2st`) and copy them over:

   ```bash
   # on the development machine: copy the model folders out of the Docker volume
   docker run --rm -v edge-s2st:/data -v "$PWD/s2st-models:/out" alpine \
       sh -c 'cp -a /data/models/nllb600m-v3 /data/models/asr /data/models/tts /out/ 2>/dev/null; ls /out'
   # put s2st-models/ on a USB stick, or rsync it to the Pi
   ```

   Copy only the folders your pipeline configuration uses. The pipeline's defaults are
   `mt_dir=/data/models/nllb600m-v3` and the ASR and TTS folders that `tools/fetch_asr.py` and
   `tools/fetch_tts.py` create.
4. **Run the installer** on the Pi:

   ```bash
   cd edge_s2st/deploy/pi
   sudo ./install.sh --models-from /media/<user>/<stick>/s2st-models
   # or fetch the ASR / TTS models directly on the Pi (needs internet; NLLB still comes from the dev machine):
   sudo ./install.sh --models-from devbox:/path/s2st-models --fetch asr,tts
   ```

   The installer does the following:
   - installs apt packages (`python3-venv`, `libopus0`, `libsndfile1`, `espeak-ng`,
     `alsa-utils`, `network-manager`, `dnsmasq-base`, `iw`, `rfkill`, `qrencode`, `openssl`);
   - creates the system user `s2st` (group `audio`);
   - copies the app to `/opt/s2st/app` and creates a venv in `/opt/s2st/venv`;
   - installs `requirements-pi.txt` with `--only-binary=:all:`. On 2026-12-16 every pinned
     package had a manylinux aarch64 wheel for CPython 3.11 (Bookworm) and 3.13 (Trixie);
   - runs an import check (it also prints the libopus version);
   - writes `/etc/default/s2st`, then enables and starts `s2st.service`.

   For an offline re-install, use `--no-apt` with `--wheelhouse DIR`.
5. **Access point:** see the next section. Then check the following:
   - Join the network with a phone and open `http://10.42.0.1/`.
   - The default program is the **demo publisher**: real FLORES sentences in all 11 scripts,
     test tones as audio. Use it to check phones, fonts and Wi-Fi before the pipeline runs.
   - `http://10.42.0.1/status` shows listeners, audio demand, latencies and CPU temperature.

## 3. Wi-Fi access point (`hotspot.sh`)

```bash
sudo ./hotspot.sh --country IN --ssid S2ST-Translate --password 'choose-8+chars' --band 5 --qr
sudo ./hotspot.sh --status        # state and number of associated phones
sudo ./hotspot.sh --down
```

### 3.1 What it configures

- **NetworkManager connection `s2st-ap`:** AP mode, WPA2-PSK (CCMP), Wi-Fi power save off,
  `ipv4.method shared` at `10.42.0.1/24`, IPv6 off.
  - Shared mode means NetworkManager runs dnsmasq for DHCP and DNS. NetworkManager 1.42.4 and
    1.52.0 set no DHCP lease limit for it (checked in their sources).
  - AP isolation is requested through NetworkManager's `802-11-wireless.ap-isolation`.
    Whether the radio driver enforces it was not verified.
- **Regulatory domain** via `raspi-config nonint do_wifi_country`, plus a `cfg80211` module
  option. 5 GHz AP mode needs a correct country.
- **Captive-portal DNS:** `/etc/NetworkManager/dnsmasq-shared.d/s2st-captive.conf` contains
  `address=/#/10.42.0.1`, so every host name resolves to the device. NetworkManager passes that
  directory to its dnsmasq only if it exists; the script creates it.
  - The web server then handles foreign host names according to `S2ST_CAPTIVE` in
    `/etc/default/s2st`:
    - **`portal` (default):** every unknown host name, and every OS connectivity probe, gets a
      redirect to `http://10.42.0.1/`. Phones offer "Sign in to network" and open the listener
      page by themselves.
    - **`quiet`:** answers the probes the way the OS expects, for example `204` for
      Android's `/generate_204` or the "Success" page for Apple. Other foreign hosts are still
      redirected.
  - HTTPS probes are refused (nothing listens on 443).
- **Optional `--rto-min 20`:** a NetworkManager dispatcher hook sets the `rto_min 20ms` route
  option on the AP subnet. Linux's minimum TCP retransmission timeout is 200 ms, and a lost
  segment with one segment in flight waits at least that plus 2 × RTT. On the Raspberry Pi
  6.12 kernel the per-route option is the way to change it (there is no `TCP_RTO_MIN_US`
  socket option there).

### 3.2 Choosing the band

| | 5 GHz (default, channel 36) | 2.4 GHz (channel 6) |
|---|---|---|
| Interference | low | usually crowded |
| Range and walls | shorter | longer |
| Phone support | almost all current phones | all phones |
| Onboard radio client limit | about 8 (default fw) / 19 expected (minimal fw) | same: the limit is in the firmware |
| Notes | stay on non-DFS channels 36-48 (the minimal firmware has no DFS or ACS) | — |

Delivery is one unicast WebSocket per phone; phone browsers cannot receive multicast. What
limits capacity is per-message airtime, not raw throughput. The server therefore sends audio
in messages of up to 200 ms, and Opus first.

The derived airtime for 50 listeners comes from `python server/tools/airtime.py 50 200`. It
uses the 802.11ac model of `research/net_audio.md` §2.4 and assumes no retries:

| per listener, 5 msg/s | MCS0/20 | MCS4/20 | MCS7/20 | MCS7/40 | MCS9/80 |
|---|---|---|---|---|---|
| Opus 24 kbit/s (660 B/msg) | 37.3 % | 14.7 % | 12.9 % | 11.5 % | 10.6 % |
| mu-law 16 kHz (3240 B) | 124.4 % | 29.7 % | 22.2 % | 16.3 % | 12.7 % |
| PCM 16 kHz (6440 B) | 243.8 % | 52.9 % | 38.1 % | 26.5 % | 19.5 % |

With 8 phones on the onboard radio, every codec fits under the 60 % budget. The worst case,
PCM at 22.05 kHz with every phone at MCS0, uses 54 % of airtime (`airtime.py 8 200`).

### 3.3 External access point (more than ~8 phones)

- **USB MT7612U:** `sudo ./hotspot.sh --ifname wlan1 --country IN ...`. Turn the onboard
  radio off, or leave it unconfigured.
- **Router in AP / bridge mode, cabled to `eth0`:**
  1. Disable DHCP on the router. Let the Pi serve DHCP and DNS on the cable:

     ```bash
     sudo nmcli connection add type ethernet ifname eth0 con-name s2st-lan autoconnect yes \
          ipv4.method shared ipv4.addresses 10.42.0.1/24 ipv6.method disabled
     sudo mkdir -p /etc/NetworkManager/dnsmasq-shared.d   # the captive DNS file from hotspot.sh applies here too
     ```

  2. Set the router's SSID, password and channel on the router itself.

## 4. The service

```bash
systemctl status s2st          # running?
journalctl -u s2st -f          # logs; the speaker code (for /speak) is printed at start
sudo systemctl restart s2st    # after editing /etc/default/s2st
```

`s2st.service` runs `python -m $S2ST_MODULE $S2ST_ARGS` from `/opt/s2st/app` as user `s2st`.
Its settings:
- `Restart=always`.
- `Nice=-5` for the whole service. The server's event-loop thread raises itself to
  `S2ST_THREAD_NICE=-10`, which `LimitNICE=-15` allows, so fan-out to phones is never queued
  behind busy-waiting ONNX Runtime pools.
- `CPUAffinity=0-3` as the outer bound. The pipeline pins its stages inside that set.
- `AmbientCapabilities=CAP_NET_BIND_SERVICE`, the only privilege, so it can bind port 80
  without root.
- Socket activation through `s2st.socket` is the alternative to that capability.
- `ProtectSystem=full`, `ProtectHome=yes`, `PrivateTmp=yes`, and write access only to `/data`
  and `/var/lib/s2st`.

### Running the pipeline

The program is any module that creates `server.BroadcastServer()` and passes it to the
pipeline as its publisher. The server reads all its `S2ST_<FIELD>` settings (port 80, captive
mode, codecs, codes) from the environment file, so the entry point needs no networking code:

```python
from server import BroadcastServer
from s2st.pipeline import Pipeline, Config

srv = BroadcastServer().start()                 # settings from /etc/default/s2st
pipe = Pipeline(Config(...), publisher=srv, asr_factory=..., mt_factory=..., tts_factory=...)
# feed 16 kHz mono audio from S2ST_AUDIO_DEVICE (ALSA) into the pipeline ...
```

Then set `S2ST_MODULE=<that module>` and `S2ST_ARGS=...` in `/etc/default/s2st`.
`s2st/pipeline.py` already calls the publisher API in its expected form:
- `publish_en(None, partial_text, False, None, t)`;
- `publish_en(seg, text, True, t_src_end, t)`;
- `publish_text(lang, seg, text, final, t_src_end, t)`;
- `publish_audio(lang, seg, pcm_int16_bytes, sr, t_src_end, False)`, then
  `publish_audio(lang, seg, b"", 0, t_src_end, True)`;
- `audio_demand()`.

`server/tests/test_integration.py` exercises exactly these calls.

Optional: `sudo /opt/s2st/venv/bin/pip install --only-binary=:all: uvloop==0.24.0`. The server then
runs its event loop on uvloop (`S2ST_UVLOOP=auto`; `off` disables it). Its integration tests and
the slow-listener test also pass on uvloop. No speed figure is claimed here; measure on the device.

## 5. Audio input

```bash
arecord -l                                  # is the USB microphone there?
./audio_check.sh plughw:CARD=Device,DEV=0 5 # record 5 s at 16 kHz mono, print peak / RMS in dBFS
alsamixer -c 1                              # F4: capture gain
```

- Use the `plughw:` form so ALSA converts to 16 kHz mono when the microphone only offers
  48 kHz or stereo.
- Put the name in `S2ST_AUDIO_DEVICE`.
- Aim for speech peaks around -12 to -6 dBFS without clipping. The script flags clipping and
  very quiet input.
- Keep the microphone 10-30 cm from the speaker's mouth.
- Bluetooth microphones add latency and are not recommended.

## 6. Listener onboarding

- **Print two QR codes** (`hotspot.sh --qr` writes `/var/lib/s2st/qr-wifi.png` and
  `qr-url.png`): first "join the Wi-Fi", then `http://10.42.0.1/`.
  - Use the IP literal, not a name. "Private DNS" in strict mode or browser DNS-over-HTTPS
    could bypass the device's DNS.
  - `http://10.42.0.1/?lang=fra_Latn` opens a language directly. ISO codes such as `fr`,
    `my` and `dz` also work.
- **The page works on plain http.** It uses WebSocket, Web Audio buffer scheduling with an
  adaptive ~200 ms jitter buffer, and Opus decoded in WebAssembly.
  - It sets `navigator.audioSession.type = "playback"`, so iOS 17+ plays even with the silent
    switch on.
  - Screen Wake Lock needs https, so over http the page asks listeners to keep the screen on.
- **Android with mobile data on:** the no-internet Wi-Fi is not the default network, so traffic
  to `10.42.0.1` can go out over cellular and fail. This is a code inference with medium
  confidence. Listeners should either:
  - tap "Sign in to network" (captive mode `portal`; Android shows the sign-in page through the
    Wi-Fi itself; not yet tested on devices), or
  - accept "Stay connected / Use without internet", or
  - turn mobile data off.

  Android 17 adds a local-network permission for apps; browser behaviour was not established.
  **Test with the phones your audience uses.**
- **"Phone voice"** reads finals with the phone's own TTS (Web Speech API) when the phone has a
  voice for the language. It switches the device audio off for that listener, which also
  saves device CPU because the pipeline only synthesises languages with audio subscribers.
- **Fonts:** Noto Serif Tibetan, Myanmar, Sinhala, Devanagari, Nastaliq Urdu and Sans Arabic
  (OFL) are served by the device. A phone downloads only the font its language needs
  (29-162 kB); the language picker uses 3-8 kB subsets.

## 7. OPTIONAL device-only performance settings

> **Only for the Raspberry Pi in the device. Never on a development PC.** `perf_optional.sh`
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

## 8. Troubleshooting

| symptom | check |
|---|---|
| phone cannot join | `hotspot.sh --status`. Correct `--country`? More than ~8 phones on the onboard radio? Try `--no-pmf` for old phones |
| joins, but the page does not open | mobile data / "no internet" prompt (section 6). Open `http://10.42.0.1/` literally |
| captions but no sound | tap **Audio**. On iOS, raise the volume. The status line shows `voice ≈ x s` when audio flows |
| sound stutters | `/status`: "Congested now", dropped frames. Too many phones for the radio, or a distant phone at a low rate. Phones use Opus unless its decoder failed to load (`window.S2ST.opus` in the browser console) |
| empty boxes instead of letters | the phone blocks web fonts (rare). Check `http://10.42.0.1/static/fonts/fonts.css` loads |
| `/speak` says https needed | set `S2ST_HTTPS_PORT=8443` and open `https://10.42.0.1:8443/speak` (self-signed certificate). The USB microphone is the normal input |
| service restarts | `journalctl -u s2st -e`. Missing model folders under `/data/models`? |

## 9. Licences of what the device serves

| component | licence |
|---|---|
| Noto fonts (`server/static/fonts`) | SIL OFL 1.1 (`OFL-*.txt`, provenance and hashes in `MANIFEST.json`) |
| `opus-decoder.min.js` 0.7.12 | MIT; the bundled libopus is BSD (`server/static/vendor`, `VENDOR.json`) |
| Python wheels | see `requirements-pi.txt`. piper-tts is GPL-3.0-or-later; soxr is LGPL-2.1+ |
| models | see `edge_s2st/asr/MANIFEST.json` and `edge_s2st/tts/MANIFEST.json`. Some voices are CC-BY-NC |
