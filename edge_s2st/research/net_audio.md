# Getting live translated text and audio to listeners' phones over Wi-Fi hosted by the device

Research date: 2026-12-16. Scope: Raspberry Pi 5-class device, offline, 10 language channels, up to about 50 listeners using ordinary phone browsers.

How to read the labels:

- **Verified (primary)**: I fetched and read the primary source myself. For kernel, Android and aiortc sources, I downloaded the file and searched it with grep.
- **Snippet**: the number came from a search-engine result snippet. I could not open the page body.
- **Derived**: my own arithmetic. The arithmetic is shown. **Assumption** marks a constant I did not re-verify in this session.
- The web search budget ran out partway through. Items I could not confirm are marked "not found" or listed under open questions. None of them is guessed.

---

## 0. TL;DR (the decisions)

1. **The Pi 5's onboard Wi-Fi cannot serve 50 listeners.**
   - The CYW43455/brcmfmac AP stops accepting clients after about **8** with the default ("standard") firmware.
   - It reaches about **19** with the "minimal" firmware (`update-alternatives --config cyfmac43455-sdio.bin`).
   - The limit sits in the chip's firmware/SRAM. hostapd's `max_num_sta` makes no difference.
   - Use an AP-class radio:
     - an external OpenWrt AP or travel router on MediaTek MT7981/MT7986 (mt7915 driver, which has **268** station slots), connected over Ethernet;
     - an M.2 MT7915/MT7916 card on the Pi 5 PCIe slot (**268/524** slots);
     - or a USB **MT7612U** (mt76x2u driver, **128** station slots; morrownr rates it "very solid" in 5 GHz AP mode).
   - **Avoid MT7921AU/MT7925U** for this job. The mt792x driver allocates at most **14** station entries.
   - Intel cards are officially client-only. Where AP mode works at all, it is 2.4 GHz only.
2. **Phone browsers cannot receive IP multicast.**
   - Chrome Direct Sockets multicast exists only in Isolated Web Apps.
   - iOS apps need an Apple-approved multicast entitlement.
   - Wi-Fi multicast is also bad on its own terms: it goes out at the basic rate with no ACK (≥5% loss "not uncommon"), and it is held back until DTIM beacons. With hostapd defaults (beacon 100 TU, DTIM 2), that adds up to **≈205 ms** of burst delay.
   - hostapd's `multicast_to_unicast` cannot help on the Pi radio either. brcmfmac does not implement the cfg80211 op (checked in the source), so nl80211 returns `-EOPNOTSUPP`.
   - **So: per-listener unicast.**
3. **Packet rate limits capacity, not bitrate.**
   - Each unicast Wi-Fi frame costs about 0.2–0.4 ms of airtime, mostly fixed overhead (DIFS + backoff + preamble + SIFS + ACK). The TCP ACK coming back costs about the same again.
   - 50 listeners × 20 ms packets needs **>100% airtime** at any MCS (derived).
   - Bundling **≥100 ms of Opus per WebSocket message** brings this to **≈21–26%** at MCS4–MCS9, or 52% at MCS0. 200 ms bundles bring it to **≈11–14%**.
   - Uncompressed PCM (256 kbps) does not fit at low MCS: 246% airtime at MCS0.
   - TTS produces audio in bursts faster than real time, so sending each synthesized chunk whole adds **no** packetization latency.
4. **`http://10.42.0.1` is not a secure context.** These are unavailable there:
   - **AudioWorklet**: `[SecureContext]` in the Web Audio spec IDL.
   - **WebCodecs AudioDecoder**: `[SecureContext]` in the WebCodecs IDL.
   - **Screen Wake Lock**, Service Workers and WebTransport: MDN secure-context list.

   These still work over plain HTTP: WebSocket, AudioContext, AudioBufferSourceNode, ScriptProcessorNode (deprecated), decodeAudioData, WebAssembly, `<audio>`, and RTCPeerConnection (the WebRTC spec has no `[SecureContext]`).
5. **Recommended pipeline** (simplest and most robust):

   ```text
   HTTP page + one WebSocket per listener
     -> server encodes Opus once per language (24–32 kbps, mono)
     -> fans out the same bytes in ≥100 ms messages, or whole TTS chunks
     -> text as JSON on the same socket
     -> client decodes with a WASM Opus decoder in a Worker (opus-decoder, 85.5 KiB)
     -> schedules AudioBufferSourceNodes on one AudioContext, ~100–150 ms safety margin
   ```

   - On iOS 17+, set `navigator.audioSession.type = "playback"`. Otherwise the silent switch mutes Web Audio.
   - The latency this adds is the Wi-Fi delivery (single-digit ms of airtime per message) plus the client safety buffer plus the phone's output latency. It does **not** add HLS-style seconds.
6. **Rejected options:**
   - HLS and LL-HLS: the spec requires HOLD-BACK ≥ 3 × target duration and PART-HOLD-BACK ≥ 2× (should be ≥ 3×) the part target. That is a floor of about 1 s before production delay.
   - MSE: not on iPhone. iOS has only ManagedMediaSource, from 17.1.
   - aiortc as a broadcast server: it encodes once per peer connection and does SRTP per peer in Python.

---

## 1. Raspberry Pi 5 built-in Wi-Fi (CYW43455) as an access point

### 1.1 Spec

- The Pi 5 product page lists "Dual-band 802.11ac Wi-Fi®" and "Bluetooth 5.0 / Bluetooth Low Energy (BLE)". Verified: https://www.raspberrypi.com/products/raspberry-pi-5/
- The radio is single-stream. A packet capture of a Pi 5 as a **client** (wifidiving, 2024-04-08, kernel 6.6.20, Quantenna AP at 1 m) showed:
  - 1 spatial stream, VHT80 max;
  - upstream stable around MCS9 (433 Mbps PHY);
  - downstream mostly MCS8 (390 Mbps), dropping to MCS7 after retries;
  - TCP throughput/PHY efficiency "hovering around the mid-50% level";
  - broadcast retransmissions at 6 Mbps.

  Verified: https://wifidiving.substack.com/p/raspberry-pi-5-in-built-wifi
- 802.11ac 1SS PHY rates (Wikipedia table), 800/400 ns GI:

  | Width | MCS0 | MCS7 | MCS9 |
  |---|---|---|---|
  | 20 MHz | 6.5/7.2 | 65/72.2 | n/a |
  | 40 MHz | 13.5/15 | 135/150 | 180/200 |
  | 80 MHz | 29.3/32.5 | 292.5/325 | 390/433.3 |

  Source: https://en.wikipedia.org/wiki/IEEE_802.11ac-2013
- Pi 5 as a Wi-Fi client, measured by Tom's Hardware (Snippet; article body not retrievable):
  - near the router, 5 GHz: iperf3 sender 217.6 Mbps, receiver 216.3 Mbps;
  - far location: 48.7/47.9 Mbps;
  - wired: 932.7/931.7 Mbps.

  Source: https://www.tomshardware.com/news/raspberry-pi-5-wi-fi-faster

### 1.2 Setup on Raspberry Pi OS Bookworm/Trixie

- Bookworm and Trixie use NetworkManager. The one-line hotspot is:

  ```bash
  sudo nmcli device wifi hotspot ssid <SSID> password <PW> [ifname wlan1]
  ```

  - Adafruit's guide appears to target Trixie. For the "802.1X error on a Pi 3B" it suggests `nmcli con modify Hotspot 802-11-wireless-security.pmf 1` (disables PMF).
  - Source: https://learn.adafruit.com/using-a-raspberry-pi-as-a-router/wifi-access-point
  - The official raspberrypi.com documentation page could not be retrieved in this session. Forum posts say the same command comes from it.
- NetworkManager `ipv4.method shared`: "If you do not specify an IP address and subnet mask in 'ipv4.addresses', NetworkManager assigns 10.42.x.1/24 to the interface". It also runs DHCP and DNS (dnsmasq).
  - Band: `802-11-wireless.band` is "a" for 5 GHz, "bg" for 2.4 GHz, or "6GHz".
  - `802-11-wireless.ap-isolation` "prevents communication between wireless devices connected to this AP". Turn it on, because listeners never need to reach each other.
  - Verified: https://networkmanager.dev/docs/api/latest/nm-settings-nmcli.html
- hostapd + dnsmasq remains the alternative when you need full control: beacon/DTIM, rates, `max_num_sta`, `multicast_to_unicast` on mac80211 drivers.
  - hostapd.conf documents `beacon_int` default 100 kus (1.024 ms units), `dtim_period` default 2, and `max_num_sta` default 2007 ("IEEE 802.11 has a limit of 2007 different association IDs").
  - Verified from the AOSP mirror of hostap: https://android.googlesource.com/platform/external/wpa_supplicant_8/+/refs/heads/main/hostapd/hostapd.conf
  - git.w1.fi was blocked by Anubis bot protection.
- 5 GHz channels: RaspAP advises 36/40/44/48 if a 5 GHz AP fails. The minimal firmware removes DFS radar and ACS, so stay on non-DFS channels.
  - Source: https://docs.raspap.com/faq/

### 1.3 Maximum associated clients (CRITICAL)

| Source | Board / firmware | Result |
|---|---|---|
| Qiita, 2026-04-29 (verified fetch) https://qiita.com/tsuzuki_takaaki/items/dd91d9cd7606e1c9181e | **Pi 5**, default `cyfmac43455-sdio-standard.bin` | New clients fail once there are **more than 8** |
| same | Pi 5, `cyfmac43455-sdio-minimal.bin` (selected with `sudo update-alternatives --config cyfmac43455-sdio.bin`) | **up to 19** clients. Author cites "800 KB SRAM built-in to the wireless chip" as the cause; Pi RAM size is irrelevant |
| RaspAP FAQ (verified) https://docs.raspap.com/faq/ | Pi 3B and newer | "up to 19 simultaneous clients with a Pi model 3B", fewer on newer models. The cause is the firmware. The minimal firmware is "tuned to maximise the number of clients in AP mode while still supporting STA". It removes 802.11k/v/r, DFS, ACS and swdiv |
| RaspAP GitHub #462 https://github.com/RaspAP/raspap-webgui/issues/462 | Pi 3B+ | Refused after about 8 clients even though `max_num_sta` = 2007 |
| IIAB PR #3103 (verified) https://github.com/iiab/iiab/pull/3103 | Pi 3/Zero W (**43430**, a different chip) | Stock fw 7.45.98.118 gave about 10 clients; older fw 7.45.98.65 gave 30. Context only |
| Infineon community (Snippet; chip unspecified) https://community.infineon.com:443/t5/Wi-Fi-Combo/Is-there-a-way-to-disable-target-features-like-STA-TDLS-P2P-to/td-p/229758 | Cypress FullMAC | Vendor reply: "maximum limit is 8… no plans to increase… limited memory" |

- Caveat (Snippet; the commit page itself was a login wall): a meta-raspberrypi commit "linux-firmware-rpidistro: Fix WiFi on Raspberry Pi 5" says the minimal firmware on a Pi 5 "is unable to connect to a WiFi access point". That is a STA-mode problem. It does not matter for an AP-only offline device, but test it.
  - Source: https://demo.gitea.com/rapgenic/meta-raspberrypi/src/commit/d605ed7ae7defbe0e09cf8ed4c01e6cfdd188192
- **Conclusion:** the onboard radio gives 8 clients, or about 19 with the minimal firmware. That is far below 50. No official Raspberry Pi or Infineon number was found.

### 1.4 Measured AP throughput

- **Pi 4** onboard AP (same CYW43455 family), DietPi forum, 2023-08-11:
  - hostapd `hw_mode=a`, ch36, VHT80 (`vht_oper_chwidth=1`, `vht_oper_centr_freq_seg0_idx=42`);
  - iperf3 through the AP: **92.1 Mbps** average (78.1–105 Mbps per second);
  - the user considered this lower than expected.
  - Verified: https://dietpi.com/forum/t/suddenly-low-bandwidth-on-iperf-through-onboard-wifi-access-point/17645
- **No Pi 5 AP-mode iperf number was found.**
- Derived: aggregate audio goodput is 50 × 24 kbps = 1.2 Mbps, or 50 × 256 kbps PCM = 12.8 Mbps. Both are far below 92 Mbps. **Raw throughput is not the constraint. Client count and per-frame airtime are** (§2.4).

### 1.5 AP + client (STA) concurrency

- brcmfmac interface combinations, read from `brcmf_setup_ifmodes()` in the RPi kernel `rpi-6.12.y` cfg80211.c:
  - the STA+AP combination has `num_different_channels = 1 + (rsdb || (p2p && mchan))`;
  - the P2P combination with STA+AP has `num_different_channels = 1`.
  - Derived: the CYW43455 is a single radio without RSDB, so **AP and STA must share one channel**. If the STA roams, the AP channel moves with it.
  - Source: https://raw.githubusercontent.com/raspberrypi/linux/rpi-6.12.y/drivers/net/wireless/broadcom/brcm80211/brcmfmac/cfg80211.c
- raspberrypi/linux **#7092** (opened 2025-10-17, still open):
  - On a **Pi 5 running Trixie** (kernel 6.12.47, fw 7.45.265), STA+AP (wlan0 + ap0, AP on 2.4 GHz ch6, NetworkManager shared) crashes the firmware intermittently. The trigger is an ESP32 client power-cycling without a deauth, about 1 in 4 times.
  - The same setup was stable on Bookworm.
  - Verified: https://github.com/raspberrypi/linux/issues/7092
  - **Design implication:** run AP-only (we are offline anyway) and pin the OS/firmware version.

### 1.6 Multicast-to-unicast on the onboard radio (CRITICAL)

- `brcmf_cfg80211_ops` in mainline master and in RPi `rpi-6.12.y` has **no `.set_multicast_to_unicast`** member. I grep'd the downloaded source on 2026-12-16.
- `nl80211_set_multicast_to_unicast()` returns `-EOPNOTSUPP` when the op is missing.
- So hostapd `multicast_to_unicast=1` **has no effect on the Pi 5's onboard Wi-Fi**.
- Sources: https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/broadcom/brcm80211/brcmfmac/cfg80211.c and https://raw.githubusercontent.com/torvalds/linux/master/net/wireless/nl80211.c
- The Linux bridge per-port `mcast_to_unicast` (bridge(8)) does work in software. It is "intended for interface types which have a more reliable and/or efficient way to deliver unicast packets than broadcast ones (e.g. WiFi)". It needs IGMP/MLD snooping and AP isolation.
  - Source: https://man7.org/linux/man-pages/man8/bridge.8.html
  - It is moot for browser clients, which cannot join multicast groups (§2.3).

### 1.7 Other radios for the same box

| Radio | Driver | Station-table ceiling (from driver source, derived) | AP-mode notes |
|---|---|---|---|
| **MT7612U** (e.g. ALFA AWUS036ACM, Panda PAU0D) USB 3 | mt76x2u | `mt76_wcid_alloc(..., MT76x02_N_WCIDS)`, with `MT76x02_N_WCIDS = 128`. VIF group WCIDs sit at 247–254, outside that range, so **≤128** | morrownr: "a very solid, stable performer in 5 GHz AP mode", "can sustain 400+ Mb/s" at 80 MHz |
| MT7610U (AC600) USB | mt76x0u | same mt76x02 code, so ≤128 | morrownr: "exceptional in 2.4 GHz AP mode and good in 5 GHz", max 433 Mb/s |
| **MT7921AU** (AWUS036AXML, Netgear A8000, EDUP EP-AX1672…) | mt7921u | `mt76_wcid_alloc(..., MT792x_WTBL_STA - 1)`, with `MT792x_WTBL_STA = 20-1-4 = 15`, so **≤14 stations**. `MT7921_MAX_AID = 20` | AP mode from kernel 5.19. One AP interface per adapter. OpenWrt user hit "Could not add STA to kernel driver" |
| MT7925U (Netgear A9000/A8500) | mt7925u | same mt792x macro, so **≤14** | AP mode from kernel 6.7. Reviewer is "very impressed with AP mode" |
| MT7663U | mt7615 (mt7663) | `MT7663_WTBL_SIZE 32`, `MAX_INTERFACES 16`, so ≤15 | – |
| **MT7915 / MT7916** M.2 (PCIe HAT) or in MT7981/MT7986 routers | mt7915 | WTBL 288/544, minus 1, minus 19 interfaces, so **268 / 524** | AP-class silicon. No Pi 5 AP test report found |
| Intel AX210/BE200 M.2 | iwlwifi | – | Intel KB 000030429 (snippet, last reviewed 2026-01-23): "client-only… don't support master or AP mode". Kernel iwlwifi doc (snippet): "AP mode on 2.4GHz … no 5GHz AP support due to LAR" |
| Realtek RTL8812AU/8814AU/8811AU (in-kernel rtw88) | rtw88 | not checked | AP mode only from kernel 6.14/6.16 (morrownr) |

- mt76 sources (mainline master, fetched 2026-12-16):
  - https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt792x.h
  - https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt7921/main.c
  - https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt76x02_util.c
  - https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/util.c
  - https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt7915/mt7915.h
  - https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt7615/mt7615.h
- OpenWrt community list of station limits by driver (2023-04-04, zekica, "errors" likely). Cross-check: MT7921K listed as 16, while the macros give 15.
  - https://forum.openwrt.org/t/reference-for-number-of-supported-stations-in-different-wifi-hardware/156535
- morrownr USB-WiFi in-kernel adapter list (updated 2026-05-08):
  - https://github.com/morrownr/USB-WiFi/blob/main/home/USB_WiFi_Adapters_that_are_supported_with_Linux_in-kernel_drivers.md
- Pi 5 + M.2 Wi-Fi as AP, OpenWrt thread (Nov 2025): MT7925 and Qualcomm QCNCM865 reported working as AP on the Pi 5, but "only one radio at a time".
  - https://forum.openwrt.org/t/ap-build-rpi5-with-wifi7-m-2-card-that-works-100-in-ap-mode/242785
- MT7925E on the Pi 5 needs `dtoverlay=pcie-32bit-dma-pi5` (snippet).
  - https://pipci.jeffgeerling.com/cards_network/mediatek-MT7925e-wifi-7.html
- Intel sources:
  - https://www.intel.com/content/www/us/en/support/articles/000030429/wireless.html
  - https://wireless.docs.kernel.org/en/latest/en/users/drivers/iwlwifi.html
  - https://community.intel.com/t5/Wireless/Intel-AX210-Gentoo-Linux-OS-Unable-To-Enable-AP-Operation-at-Any/m-p/1329233
- **Caveat:** driver table size is an upper bound. Firmware, airtime and hostapd can cap lower. Validate with real phones.

---

## 2. Multicast over Wi-Fi, and airtime math

### 2.1 Why multicast is unreliable (RFC 9119, Oct 2021; verified)

- §3.1.2: multicast/broadcast "is generally transmitted at the slowest rate of all the connected devices". There can be "more than 3 orders of magnitude difference in the transmission rate" compared with unicast.
- §3.1.1: "there are no ACKs for multicast packets". "It is not uncommon for there to be a packet loss rate of 5% or more".
- §4.3: "the AP buffers all multicast frames and sends them only after the next DTIM beacon". §3.1.4: "Multicast traffic is delayed in a wireless network if any of the STAs in that network are power savers."
- §4.6: multicast-to-unicast exists in the Linux bridging code. The trade-off is "sending the same packet multiple times over the Wi-Fi link". §4.6.3: DMS "is not currently implemented in products". §4.7: GCR "still does not guarantee success".
- Source: https://www.rfc-editor.org/rfc/rfc9119.html
- Derived DTIM delay with hostapd defaults: beacon_int 100 TU × 1.024 ms × DTIM 2 = **204.8 ms** worst-case buffering per multicast frame. That alone is about 20% of the 1 s budget, and bursty.

### 2.2 hostapd `multicast_to_unicast`

- hostapd.conf: "Request that the AP will do multicast-to-unicast conversion for ARP, IPv4, and IPv6 frames… sent to each station separately, with the DA replaced by their own MAC address". It "doesn't implement the 802.11 DMS". The default is off.
  - Source: AOSP mirror, link in §1.2.
- It only works if the driver implements the cfg80211 op. mac80211 drivers such as mt76 and ath do. **brcmfmac does not** (§1.6).
- Once converted, the airtime equals unicast. It inherits ACKs and power-save buffering per station, and scales with the number of listeners.

### 2.3 Browsers cannot receive multicast at all (CRITICAL)

- Chrome Direct Sockets: multicast needs the `direct-sockets-multicast` permission. It is available only in **Isolated Web Apps** (ChromeOS per the Blink intent), not in a normal tab.
  - https://developer.chrome.com/docs/iwa/direct-sockets
- iOS native apps: sending or receiving multicast/broadcast needs `com.apple.developer.networking.multicast`, which "requires permission from Apple".
  - https://developer.apple.com/forums/thread/663271 (Apple DTS)
  - https://developer.apple.com/forums/thread/663875 (Local Network Privacy FAQ)
- **Result:** multicast is only an option if you ship native apps. Even then the RF problems above remain.

### 2.4 Airtime math (Derived)

Constants and model:

- 5 GHz OFDM: slot 9 µs, SIFS 16 µs, DIFS 34 µs (https://en.wikipedia.org/wiki/DCF_Interframe_Space).
- OFDM symbol 4 µs; 6 Mbps = 24 data bits per symbol (https://en.wikipedia.org/wiki/IEEE_802.11a-1999).
- Assumptions (standard 802.11 constants, not re-verified this session):
  - legacy PLCP preamble + SIGNAL = 20 µs;
  - VHT 1SS preamble = 40 µs;
  - CWmin = 15, so mean backoff = 67.5 µs;
  - ACK = 14 B at 6 Mbps, so 44 µs; compressed BlockAck = 32 B at 6 Mbps, so 68 µs;
  - MAC overhead 54 B (QoS header 26, CCMP 16, FCS 4, LLC/SNAP 8);
  - IPv4 + TCP with timestamps = 52 B; WebSocket header 2–4 B; MSS 1448;
  - **one TCP ACK from the phone per message** (worst case);
  - no collisions or retries;
  - 1SS AP rates.
- Script: `<local scratch folder, not in the repo>\scripts\airtime.py`, run 2026-12-16. The scratchpad may be wiped; the model is fully described here. Per-message downlink airtime = DIFS + backoff + preamble + ceil((16 + 8·bytes + 6)/NDBPS) × 4 µs + SIFS + (Block)ACK, plus the uplink TCP ACK frame with the same structure. Multi-segment messages are sent as one A-MPDU (4 B delimiter + 4 B padding per subframe) with a BlockAck.

Unicast, **N = 50 listeners, one stream each**. Values are percent of total airtime.

| Payload per WebSocket message | MCS0 20 MHz (6.5) | MCS4 20 MHz (39) | MCS7 20 MHz (65) | MCS7 40 MHz (135) | MCS9 80 MHz (433) |
|---|---|---|---|---|---|
| Opus 24 kbps, **20 ms** (60 B, 50 msg/s) | 188% | 116% | 111% | 106% | 103% |
| Opus 24 kbps, 60 ms (180 B) | 75% | 41% | 38% | 36% | 35% |
| Opus 24 kbps, **100 ms** (300 B) | 52% | 26% | 24% | 22% | 21% |
| Opus 24 kbps, **200 ms** (600 B) | 36% | 14% | 13% | 11% | 11% |
| Opus 32 kbps, 100 ms (400 B) | 59% | 27% | 24% | 22% | 21% |
| Opus 64 kbps, 100 ms (800 B) | 83% | 31% | 27% | 23% | 21% |
| PCM 16 kHz/16-bit 256 kbps, 100 ms (3200 B, A-MPDU) | 246% | 59% | 44% | 32% | 25% |
| PCM 256 kbps, 20 ms (640 B) | 367% | 146% | 129% | 115% | 106% |

- Per-message costs: about 206–414 µs downlink plus 206–338 µs for the TCP ACK at 20 ms; about 210–710 µs downlink at 100 ms.
- At a 60% airtime budget, Opus 24 kbps in 100 ms messages supports about **57 listeners at MCS0** and about 116–144 at MCS4–MCS9.
- **Takeaway:** at 20 ms packetization, 50 unicast listeners saturate one radio no matter the codec bitrate. Bundle ≥100 ms per message, or send whole TTS chunks.
- The same logic applies to WebRTC. Use ptime 60–120 ms rather than the default 20. webrtcHacks says 20→60 ms "saves ~18.6 kbps of header overhead" and lists 60/120 ms as normal VoIP values: https://webrtchacks.com/how-webrtcs-neteq-jitter-buffer-provides-smooth-audio/

Multicast, **10 channels**, Opus 24 kbps + RTP/UDP, no ACK. The cost is independent of N.

| Packetization | 6 Mbps basic rate (5 GHz) | 24 Mbps (raised basic rate) | 1 Mbps DSSS (2.4 GHz with 11b rates, long preamble 192 µs assumed) |
|---|---|---|---|
| 20 ms | 16.5% | 8.7% | 88.4% |
| 60 ms | 8.2% | 3.6% | 45.5% |
| 100 ms | 6.5% | 2.5% | 36.9% |

- Multicast is cheap in airtime at 5 GHz, but browsers cannot receive it. It also loses ≥5% of packets and adds up to 205 ms of DTIM delay. **At 2.4 GHz with 802.11b basic rates it is ruinous.**

---

## 3. Browser low-latency audio paths

### 3.1 Secure-context matrix for `http://10.42.0.1` (CRITICAL)

- Potentially trustworthy origins are https/wss/file, 127.0.0.0/8, ::1, `localhost`, and `*.localhost`. Private LAN IPs over http are **not** on the list.
  - https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts
- Unavailable on http://10.42.0.1:
  - **AudioWorklet**: spec IDL `[SecureContext] readonly attribute AudioWorklet audioWorklet` and `[SecureContext] interface AudioWorkletNode`. https://webaudio.github.io/web-audio-api/ and MDN banner https://developer.mozilla.org/en-US/docs/Web/API/BaseAudioContext/audioWorklet
  - **WebCodecs AudioDecoder/Encoder**: `[SecureContext] interface AudioDecoder`. https://w3c.github.io/webcodecs/ and https://developer.mozilla.org/en-US/docs/Web/API/AudioDecoder
  - **Screen Wake Lock**, **Service Workers** (no offline caching or PWA install), **WebTransport**, Web Share, Clipboard, Notifications. https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts/features_restricted_to_secure_contexts and https://developer.mozilla.org/en-US/docs/Web/API/Screen_Wake_Lock_API
- Available on http (not secure-context-restricted):
  - **WebSocket (ws://)**, **AudioContext**, **AudioBufferSourceNode** (Chrome 14, Safari 6);
  - **ScriptProcessorNode** (deprecated, still shipped: Chrome 24, Safari 7);
  - decodeAudioData, WebAssembly, `<audio>`/`<video>`, MediaSession, MSE/ManagedMediaSource;
  - **RTCPeerConnection**: the WebRTC spec contains no `[SecureContext]` (grep count 0). https://w3c.github.io/webrtc-pc/ Only getUserMedia needs a secure context.
- HTTPS on an offline LAN means owning a real domain, getting a publicly trusted certificate while online (DNS-01), and resolving the name to 10.42.0.1 with dnsmasq.
  - Certificates now have to be renewed regularly. CA/B Forum ballot SC-081 (passed: 25-0-5 issuers, 4 consumers) reduces maximum TLS validity "from 398 days to 47 days", in steps "starting in March 2026 and concluding in March 2029". I could not confirm the intermediate steps from the fetched text.
  - https://cabforum.org/2025/04/11/ballot-sc081v3-introduce-schedule-of-reducing-validity-and-data-reuse-periods/
  - So the device needs internet periodically to renew.
  - A self-signed or private CA would need every listener to install a profile, which is not viable for walk-up users.
- **Decision:** design the client to work fully over plain HTTP. Treat HTTPS as an optional upgrade that unlocks AudioWorklet, WebCodecs, Wake Lock and Service Worker.

### 3.2 Codec support on phones

Browser-compat-data (main, 2026-12-16): https://github.com/mdn/browser-compat-data. caniuse (main): https://github.com/Fyrd/caniuse.

| Feature | Chrome / Chrome Android | Safari / iOS Safari | Firefox desktop / Android |
|---|---|---|---|
| WebCodecs AudioDecoder | 94 (Android mirrors desktop) | **26** (caniuse: 16.4 video-only, 26.0 full) | 130 / **not supported** |
| AudioWorklet | 66 | 14.1 | 76 |
| Screen Wake Lock | 84 | 16.4. iOS: 16.4–18.4 partial ("does not work in standalone Home Screen Web Apps"), full from **18.4** | 126 |
| MediaSource (MSE) | 31 | iOS 13 partial: "Exposed in Mobile Safari on iPad but not on iPhone" | 42 / 41 |
| ManagedMediaSource | no | Safari 17, **iOS 17.1** | no |
| Audio Session API (`navigator.audioSession`) | no | 16.4 per BCD. A WebKit engineer says the type is settable from **iOS 17** | preview |
| AudioContext.outputLatency | 102 | **18.4** | 70 |
| WebTransport | 97 | **26.4** | 114 |
| Opus in `<audio>`/decodeAudioData (caniuse) | 33+ | iOS 11: CAF only; 17.4: WebM (with a known regression); 17.5: WebM; **18.4: full (Ogg)** | yes |

- WASM fallback for Opus: **opus-decoder** (eshaz/wasm-audio-decoders).
  - Decodes raw Opus frames, not files. Output is Float32Array per channel, "can be used directly in the WebAudio API".
  - "85.5 KiB minified bundle size"; "Built in Web Worker support"; browser + Node.
  - No performance numbers are published.
  - Works in insecure contexts (it is just WebAssembly).
  - https://github.com/eshaz/wasm-audio-decoders/tree/main/src/opus-decoder
- Opus facts (RFC 6716):
  - frames of 2.5/5/10/20/40/60 ms, up to 120 ms per packet;
  - 6–510 kbit/s;
  - algorithmic delay 5–65.2 ms;
  - "sweet spot" 16–20 kbit/s for wideband speech at 20 ms frames.
  - https://www.rfc-editor.org/rfc/rfc6716
  - webrtcHacks calls 20–25 kbps "fair perception quality" for Opus.

### 3.3 WebRTC

- Works over http (above). It has a built-in adaptive jitter buffer, packet loss concealment (PLC) and Opus.
- NetEq target delay (webrtcHacks, Fengdeng Lyu, 2025-06-03; verified fetch):
  - target = 0.95 quantile of a histogram with 20 ms buckets;
  - relative-delay window 2 s; forget factor 0.983;
  - example targets 100, 120, 140 and 180 ms;
  - it "takes 3.5s (175 packets)" to adapt from a 140 ms target to a 20 ms target.
  - "real-time audio conversations require latencies of less than 500ms".
  - No minimum delay in ms is published. The NetEq g3doc gives no numbers.
  - https://webrtchacks.com/how-webrtcs-neteq-jitter-buffer-provides-smooth-audio/
  - https://webrtc.googlesource.com/src/+/HEAD/modules/audio_coding/neteq/g3doc/index.md
- LAN best case (Snippet; JAES 2022, Sacchetto et al.): a custom DataChannel + AudioWorklet path reached "only 40 ms between two MacBooks on a LAN", and outperformed stock RTCPeerConnection on latency.
  - https://iris.polito.it/bitstream/11583/2974022/1/JackTrip_WebRTC_Journal.post-print.pdf (HTTP 403 when fetched)
- **aiortc cost model** (source read 2026-12-16, https://raw.githubusercontent.com/aiortc/aiortc/main/src/aiortc/rtcrtpsender.py):
  - each `RTCRtpSender` owns its own encoder (`self.__encoder = get_encoder(codec)`);
  - raw `Frame`s are encoded per sender in `run_in_executor`;
  - pre-encoded `av.Packet`s are only `pack()`ed, with no re-encode.
  - So 50 listeners means 50 Opus encodes, unless you feed pre-encoded packets. DTLS/SRTP per peer in Python remains either way.
  - Only anecdotal CPU reports exist (a Pi 4 VP8 CPU spike). **No Pi multi-peer measurement found.** https://github.com/aiortc/aiortc/discussions/746
- Alternatives for a C or Go fan-out (Janus streaming plugin, MediaMTX WHEP): **no Pi 5 viewer-count benchmark found**.
  - A MediaMTX user reported WebRTC crashes on a Pi Zero 2 W/Pi 4 with v1.15.2: https://github.com/bluenviron/mediamtx/issues/5093
  - Habr comment (snippet): Orange Pi Zero 2, 200–500 ms over Wi-Fi, <10% CPU (viewer count unknown): https://habr.com/en/articles/828142/comments
- **Verdict:** WebRTC is viable but brings ICE/DTLS/SRTP complexity, per-peer crypto, and NetEq's 100–180 ms-class adaptive buffer. It does not beat a well-built WebSocket path on a single-hop LAN, and the WebSocket path is far simpler. Keep it as plan B.

### 3.4 WebSocket + Web Audio (recommended)

- Transport is TCP, so there is head-of-line blocking on loss.
  - Linux `TCP_RTO_MIN = HZ/5` (**200 ms**) and `TCP_DELACK_MIN = HZ/25` (40 ms): https://raw.githubusercontent.com/torvalds/linux/master/include/net/tcp.h
  - Mainline also has the sysctl `net.ipv4.tcp_rto_min_us` (default 200000, "recommended… ≤ 200000"), the socket option `TCP_RTO_MIN_US`, and the per-route `rto_min`, which takes precedence: https://raw.githubusercontent.com/torvalds/linux/master/Documentation/networking/ip-sysctl.rst
  - **Hack:** `ip route change 10.42.0.0/24 dev wlan0 rto_min 20ms` (or the sysctl) on the Pi shrinks the stall after a lost segment.
  - Wi-Fi MAC retries hide most loss before TCP ever sees it.
- Server fan-out: the `websockets` library's `broadcast()` "doesn't apply backpressure". Slow clients are eventually cut off by ping_timeout; per-client queues let you "skip or batch". No performance numbers are published.
  - https://websockets.readthedocs.io/en/stable/topics/broadcast.html
- Client (works over http):
  1. Tap-to-start creates or resumes the AudioContext. Chrome: an AudioContext created before a gesture is "suspended" (since Chrome 71) and `resume()` must follow a user gesture. https://developer.chrome.com/blog/autoplay
  2. Set `navigator.audioSession.type = "playback"` (iOS 17+).
  3. Decode Opus in a Worker: opus-decoder via WASM, or WebCodecs when on HTTPS.
  4. Schedule `AudioBufferSourceNode.start(t)` back to back, with t = max(now + margin, end of previous chunk).
  5. Initial margin about 100–150 ms. This is a design choice, not a measurement. Adapt it from observed lateness, and drop or skip when the backlog exceeds about 1 s.
  6. Text messages arrive on the same socket.
  - AudioWorklet would allow a ring buffer with tighter control, but needs HTTPS. Scheduled buffers are sufficient.

### 3.5 MSE and HLS/LL-HLS (rejected)

- iPhone has no MSE, only ManagedMediaSource from iOS 17.1 (BCD). That would mean fMP4 packaging per language with little latency benefit.
- HLS (draft-pantos-hls-rfc8216bis-22, 2026-05-01):
  - HOLD-BACK "MUST be at least three times the Target Duration";
  - PART-HOLD-BACK "MUST be at least twice the Part Target Duration" and "SHOULD be at least three times".
  - https://datatracker.ietf.org/doc/html/draft-pantos-hls-rfc8216bis
  - Derived: with 200 ms parts, PART-HOLD-BACK is at least 0.4–0.6 s before part production, playlist blocking reload and decoder buffering. That breaks a sub-1 s total budget once ASR, MT and TTS are added. Plain HLS with 1 s segments is ≥3 s.

### 3.6 iOS autoplay, silent switch, background and screen lock

- **Silent switch:** WebKit bug 237322 (resolved "CONFIGURATION CHANGED"). Web Audio is muted when the ringer switch is on, because the default audio session type is `ambient`.
  - Fix (Jean-Yves Avenard, 2024-09-25): `navigator.audioSession.type = "playback"`, available from iOS 17.
  - The old workaround, a looping silent `<audio>`, shows lock-screen media controls.
  - https://bugs.webkit.org/show_bug.cgi?id=237322
- **Background/lock:** WebKit bug 261554 (RESOLVED FIXED). The AudioContext was suspended in the background even with `playback`.
  - Broken in iOS 17.0, fixed in 17.1, broken again in 17.2–17.3, reported fixed in 17.5.
  - Fix 275558@main (2024-03-01), Safari branch 2024-06-06.
  - https://bugs.webkit.org/show_bug.cgi?id=261554
  - Bug 237878 (AudioContext suspended on iOS when backgrounded) was marked FIXED for iOS 16, but users still reported it in 16.1 and 16.3: https://bugs.webkit.org/show_bug.cgi?id=237878
  - A 2025-09 report: iOS 26 home-screen web app plays Web Audio only on first run: https://developer.apple.com/forums/thread/762582
  - **Treat background/locked playback on iOS as best-effort.** Ask listeners to keep the screen on.
- **Keep screen on:** Wake Lock needs HTTPS (iOS 16.4+; 18.4+ inside home-screen apps). On http, the only fallback is the NoSleep-style looping inline muted video trick. **Not verified in this session for iOS 18/26.**

### 3.7 Captive portal and onboarding

- Android NetworkMonitor (AOSP main, source read):
  - HTTP probe: `http://connectivitycheck.gstatic.com/generate_204`
  - HTTPS probe: `https://www.google.com/generate_204`
  - fallback: `http://play.googleapis.com/generate_204`
  - "Capport API saying it's a portal is authoritative"; any HTTP portal result is conclusive.
  - **"All HTTPS failed and at least one HTTP succeeded, then it's PARTIAL."**
  - So faking a 204 on the Pi yields "partial connectivity", not "validated". The HTTPS probe cannot be faked offline.
  - https://android.googlesource.com/platform/packages/modules/NetworkStack/+/refs/heads/main/src/com/android/server/connectivity/NetworkMonitor.java
  - https://android.googlesource.com/platform/packages/modules/NetworkStack/+/refs/heads/main/res/values/config.xml
- Android NetworkRanker (AOSP main): the default-network choice prefers a network that is **EVER_USER_SELECTED && ACCEPT_UNVALIDATED**, then any **validated** network.
  - So with mobile data on, cellular stays the system default unless the user accepts "stay connected" on the no-internet Wi-Fi.
  - netd's local-route rules only cover VPN exclusion from the default network.
  - https://android.googlesource.com/platform/packages/modules/Connectivity/+/refs/heads/main/service/src/com/android/server/connectivity/NetworkRanker.java
  - https://android.googlesource.com/platform/system/netd/+/refs/heads/main/server/RouteController.h
  - **Whether Chrome's traffic to 10.42.0.1 still reaches the Wi-Fi in that state was NOT established. Must test.** Mitigations: tell users to turn mobile data off, or tap "Stay connected".
- Android 11+ supports **DHCP option 114** (RFC 7710bis/8910) plus the Captive Portal API (RFC 8908): "devices fetch the API contents immediately after connecting and prompt users to log in if the network is captive". `venue-info-url` is also supported.
  - https://developer.android.com/about/versions/11/features/captive-portal
- iOS: Apple's captive-network page returned HTTP 500 (https://developer.apple.com/news/?id=q78sq5rv).
  - iOS 14+ RFC 8910 support and CNA behaviour (whether audio plays inside the CNA sheet, the "Use Other Network / without internet" choice) are **not verified**.
- Join by QR: ZXing format `WIFI:T:WPA;S:<ssid>;P:<pass>;;`, "Wi-Fi Network config (Android, iOS 11+)": https://github.com/zxing/zxing/wiki/Barcode-Contents
  - Put a second QR code with the URL as an **IP literal** (`http://10.42.0.1/`). Android "Private DNS" in strict mode, or browser DoH, could break hostname resolution offline. That is an inference: test it.
- Scripts: Dzongkha (Tibetan), Burmese (Myanmar), Sinhala and Urdu (Nastaliq) need fonts. Phone font coverage was **not verified**. Serving Noto WOFF2 subsets from the Pi is a cheap safeguard (design suggestion).

---

## 4. Latency each delivery method adds (network + buffer + output)

| Component | Number | Kind / source |
|---|---|---|
| One unicast Wi-Fi frame (≤1 KB) | about 0.2–0.4 ms at MCS4–9, about 0.4–1.1 ms at MCS0 | derived (§2.4) |
| 100 ms Opus message to 50 listeners, sequential | 50 × 0.21–0.71 ms ≈ 10–36 ms to reach the last listener. Fan-out spread, not per-listener latency | derived |
| Multicast with any power-saving station | +0 to 204.8 ms (DTIM 2 × 102.4 ms) | derived from hostapd defaults + RFC 9119 |
| TCP loss recovery (WebSocket) | ≥200 ms RTO default; ~20 ms if `rto_min` tuned | kernel tcp.h, ip-sysctl.rst |
| WebSocket client safety buffer | 100–150 ms suggested start, adaptive | design choice, not measured |
| WebRTC NetEq | adaptive, 0.95-quantile target; examples 100–180 ms; adaptation ≈3.5 s | webrtcHacks 2025 |
| Custom DataChannel + AudioWorklet (LAN) | 40 ms best case, end to end | JAES 2022 (snippet) |
| LL-HLS | PART-HOLD-BACK ≥ 2× (should ≥ 3×) part target, so ≥0.4–0.6 s at 200 ms parts plus production, giving about 1 s or more in practice | spec + derived |
| HLS | ≥ 3 × target duration (≥3 s at 1 s segments) | spec |
| MSE (fMP4) | **not found** | – |
| Phone audio output latency | **not found**. Measure with `AudioContext.outputLatency` (Chrome 102+, Safari 18.4+) | BCD |
| Bluetooth earbuds | **not found** in this session. Flag as a risk | – |
| Opus algorithmic delay | 5–65.2 ms depending on mode | RFC 6716 |
| Phone Wi-Fi power-save on unicast downlink | **not found**. Measure. Continuous traffic every 100–200 ms likely keeps phones awake (unverified) | – |

---

## 5. Recommendation for 10 channels × up to ~50 listeners

1. **Radio.** Do not rely on the Pi 5 onboard AP beyond about 8 clients, or about 19 with the minimal firmware. Pick one:
   - **(a) Best robustness:** a small AP-class MediaTek router (MT7981/MT7986, i.e. the mt7915 family with 268+ station slots), powered from the same pack and cabled to the Pi over Ethernet. The Pi stays DHCP/DNS/web server, or the router does DHCP.
   - **(b) Single enclosure:** a USB **MT7612U** adapter in AP mode on 5 GHz with hostapd (mac80211 driver, 128 slots; `multicast_to_unicast` and ap_isolate work).
   - **(c)** An M.2 MT7915/MT7916 card on a PCIe HAT, if the PCIe lane is not needed for an NPU or NVMe.
   - Use 5 GHz, a non-DFS channel (36–48), 20 or 40 MHz (more robust for many 1–2SS phones than 80 MHz), AP isolation on, and no 802.11b rates.
2. **Server.** One asyncio or Go process.
   - TTS output → resample → **one Opus encoder per language** (mono, 24–32 kbps, 20 ms frames internally).
   - Pack frames into **messages of ≥100 ms**, or send each TTS chunk whole the moment it is synthesized.
   - Broadcast identical bytes to that language's subscribers over **ws://** with TCP_NODELAY.
   - Per-client bounded queue: drop the oldest audio if a client lags by more than about 1 s.
   - Text (source transcript + translation per language) as small JSON on the same socket.
   - Tune `rto_min` for the AP subnet.
   - CPU: 10 encodes total, independent of listener count. Fan-out is memcpy plus a TCP send. **Not measured on a Pi**, but structurally tiny next to ASR/MT/TTS.
3. **Client (plain HTTP).**
   - Language picker, then "Tap to listen" (creates the AudioContext).
   - Set `navigator.audioSession.type = 'playback'` where it exists.
   - WASM Opus decode in a Worker; scheduled AudioBufferSourceNodes; adaptive safety margin of about 100–150 ms.
   - Live text view with locally served fonts. Prompt users to keep the screen on.
   - Optional HTTPS mode (own domain + cert) unlocks AudioWorklet, WebCodecs, Wake Lock and offline Service Worker caching.
4. **Onboarding.** Two QR codes (Wi-Fi join, then the `http://10.42.0.1` URL).
   - On Android, instruct users to accept "stay connected" or disable mobile data until the routing question in §3.7 is tested.
   - Consider DHCP option 114 to make the page pop up as a captive portal, but test whether audio playback works inside the captive-portal WebView on both OSes.
5. **Why not the others:**
   - multicast: browsers cannot receive it; loss; DTIM delay; brcmfmac cannot convert it;
   - WebRTC: complexity and per-peer DTLS/SRTP; aiortc encodes per peer; no Pi capacity data;
   - LL-HLS/HLS: spec floors around 1 s or more;
   - MSE: not on iPhone;
   - PCM over Wi-Fi: airtime blows up for distant phones.

---

## 6. Open questions / must-measure list

1. Real client ceiling of the Pi 5 CYW43455 AP with current Bookworm and Trixie firmware, standard vs minimal, with 20+ real phones under audio load.
2. Whether Android Chrome reaches `http://10.42.0.1` when cellular is the default network and the Wi-Fi is unvalidated or partial.
3. iOS 18/26: does Web Audio keep playing with the screen locked when `audioSession.type = 'playback'`? Does the CNA sheet play audio? What happens on "Cancel" in the CNA?
4. Phone power-save wake latency on unicast downlink at 100–200 ms message intervals. Real end-to-end p50/p95 from Pi send to speaker.
5. `AudioContext.outputLatency` on typical Android and iPhone models. Bluetooth earbud latency.
6. MediaMTX or Janus WebRTC capacity on a Pi 5 for 50 peers, if WebRTC is ever needed.
7. Tibetan, Myanmar, Sinhala and Nastaliq font coverage on target phones.
8. The exact CA/B maximum certificate validity as of Dec 2026. The fetched text confirmed only 398→47 days, 2026–2029.
9. MT7612U AP stability with about 50 associated phones. The driver table allows 128, but this is untested here.

---

## 7. Sources (all URLs used)

**Pi / CYW43455 / AP setup**
- https://www.raspberrypi.com/products/raspberry-pi-5/
- https://wifidiving.substack.com/p/raspberry-pi-5-in-built-wifi
- https://www.tomshardware.com/news/raspberry-pi-5-wi-fi-faster (snippet only)
- https://qiita.com/tsuzuki_takaaki/items/dd91d9cd7606e1c9181e
- https://docs.raspap.com/faq/
- https://docs.raspap.com/features-core/ap-basics/
- https://github.com/RaspAP/raspap-webgui/issues/462
- https://github.com/iiab/iiab/pull/3103
- https://forum.openwrt.org/t/remove-limit-of-8-devices-on-wifi-network-on-raspberry-pi/128734
- https://dietpi.com/forum/t/wifi-hotspot-number-of-clients-limited/18401
- https://community.infineon.com:443/t5/Wi-Fi-Combo/Is-there-a-way-to-disable-target-features-like-STA-TDLS-P2P-to/td-p/229758 (snippet)
- https://demo.gitea.com/rapgenic/meta-raspberrypi/src/commit/d605ed7ae7defbe0e09cf8ed4c01e6cfdd188192 (snippet)
- https://github.com/raspberrypi/linux/issues/7092
- https://github.com/raspberrypi/firmware/issues/1991
- https://dietpi.com/forum/t/suddenly-low-bandwidth-on-iperf-through-onboard-wifi-access-point/17645
- https://learn.adafruit.com/using-a-raspberry-pi-as-a-router/wifi-access-point
- https://networkmanager.dev/docs/api/latest/nm-settings-nmcli.html
- https://android.googlesource.com/platform/external/wpa_supplicant_8/+/refs/heads/main/hostapd/hostapd.conf

**Kernel sources (downloaded and grep'd 2026-12-16)**
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/broadcom/brcm80211/brcmfmac/cfg80211.c
- https://raw.githubusercontent.com/raspberrypi/linux/rpi-6.12.y/drivers/net/wireless/broadcom/brcm80211/brcmfmac/cfg80211.c
- https://raw.githubusercontent.com/torvalds/linux/master/net/wireless/nl80211.c
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt792x.h
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt7921/main.c
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt7921/mt7921.h
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt7925/main.c
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt76x02.h
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt76x02_util.c
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt76x02_mac.h
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/util.c
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt7915/mt7915.h
- https://raw.githubusercontent.com/torvalds/linux/master/drivers/net/wireless/mediatek/mt76/mt7615/mt7615.h
- https://raw.githubusercontent.com/torvalds/linux/master/include/net/tcp.h
- https://raw.githubusercontent.com/torvalds/linux/master/Documentation/networking/ip-sysctl.rst

**USB / PCIe radios**
- https://github.com/morrownr/USB-WiFi/blob/main/home/USB_WiFi_Adapters_that_are_supported_with_Linux_in-kernel_drivers.md
- https://forum.openwrt.org/t/reference-for-number-of-supported-stations-in-different-wifi-hardware/156535
- https://forum.openwrt.org/t/ap-build-rpi5-with-wifi7-m-2-card-that-works-100-in-ap-mode/242785
- https://pipci.jeffgeerling.com/cards_network/intel-ax210-wifi-6e.html
- https://pipci.jeffgeerling.com/cards_network/mediatek-MT7925e-wifi-7.html (snippet)
- https://www.intel.com/content/www/us/en/support/articles/000030429/wireless.html (snippet)
- https://wireless.docs.kernel.org/en/latest/en/users/drivers/iwlwifi.html (snippet)
- https://community.intel.com/t5/Wireless/Intel-AX210-Gentoo-Linux-OS-Unable-To-Enable-AP-Operation-at-Any/m-p/1329233 (snippet)

**Multicast**
- https://www.rfc-editor.org/rfc/rfc9119.html
- https://man7.org/linux/man-pages/man8/bridge.8.html
- https://git.openwrt.org/09ea1db93b53d2c1e4a081f20fbbddd4bffd451d (snippet: OpenWrt `multicast_to_unicast_all` rename)
- https://developer.chrome.com/docs/iwa/direct-sockets
- https://developer.apple.com/forums/thread/663271
- https://developer.apple.com/forums/thread/663875

**802.11 PHY constants**
- https://en.wikipedia.org/wiki/DCF_Interframe_Space
- https://en.wikipedia.org/wiki/IEEE_802.11a-1999
- https://en.wikipedia.org/wiki/IEEE_802.11ac-2013

**Browser APIs**
- https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts
- https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts/features_restricted_to_secure_contexts
- https://developer.mozilla.org/en-US/docs/Web/API/BaseAudioContext/audioWorklet
- https://developer.mozilla.org/en-US/docs/Web/API/AudioDecoder
- https://developer.mozilla.org/en-US/docs/Web/API/Screen_Wake_Lock_API
- https://webaudio.github.io/web-audio-api/
- https://w3c.github.io/webcodecs/
- https://w3c.github.io/webrtc-pc/
- https://github.com/mdn/browser-compat-data (api/*.json, main branch)
- https://github.com/Fyrd/caniuse (features-json/opus.json, webcodecs.json, mediasource.json, wake-lock.json, ogg-vorbis.json, webm.json)
- https://github.com/eshaz/wasm-audio-decoders/tree/main/src/opus-decoder
- https://www.rfc-editor.org/rfc/rfc6716
- https://websockets.readthedocs.io/en/stable/topics/broadcast.html
- https://developer.chrome.com/blog/autoplay
- https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Autoplay
- https://bugs.webkit.org/show_bug.cgi?id=237322
- https://bugs.webkit.org/show_bug.cgi?id=261554
- https://bugs.webkit.org/show_bug.cgi?id=237878
- https://developer.apple.com/forums/thread/762582 (snippet)
- https://cabforum.org/2025/04/11/ballot-sc081v3-introduce-schedule-of-reducing-validity-and-data-reuse-periods/

**WebRTC / streaming latency**
- https://webrtchacks.com/how-webrtcs-neteq-jitter-buffer-provides-smooth-audio/
- https://webrtc.googlesource.com/src/+/HEAD/modules/audio_coding/neteq/g3doc/index.md
- https://raw.githubusercontent.com/aiortc/aiortc/main/src/aiortc/rtcrtpsender.py
- https://github.com/aiortc/aiortc/discussions/746
- https://github.com/bluenviron/mediamtx/issues/5093 (snippet)
- https://habr.com/en/articles/828142/comments (snippet)
- https://iris.polito.it/bitstream/11583/2974022/1/JackTrip_WebRTC_Journal.post-print.pdf (snippet; 403 on fetch)
- https://datatracker.ietf.org/doc/html/draft-pantos-hls-rfc8216bis

**Captive portal / onboarding**
- https://android.googlesource.com/platform/packages/modules/NetworkStack/+/refs/heads/main/src/com/android/server/connectivity/NetworkMonitor.java
- https://android.googlesource.com/platform/packages/modules/NetworkStack/+/refs/heads/main/res/values/config.xml
- https://android.googlesource.com/platform/packages/modules/Connectivity/+/refs/heads/main/service/src/com/android/server/connectivity/NetworkRanker.java
- https://android.googlesource.com/platform/system/netd/+/refs/heads/main/server/RouteController.h
- https://developer.android.com/about/versions/11/features/captive-portal
- https://github.com/zxing/zxing/wiki/Barcode-Contents
