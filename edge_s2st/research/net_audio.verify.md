# net_audio: adversarial fact-check

Checked 2026-12-16. Scope: all 19 critical findings in `net_audio.md`, plus 16 non-critical findings.

Method:
- Primary sources were re-fetched, never reused from the researcher's notes. For kernel, AOSP, aiortc, hostapd, browser-compat-data, caniuse, spec, WebKit, Chromium and Gecko sources, I downloaded fresh raw files with `curl` on 2026-12-16 and grepped them.
- Every derived airtime number was recomputed with an independent script (`airtime.py`; its output is reproduced below).
- Nothing was run on a Pi, and nothing heavy was run.

Status legend:
- **verified**: an independent primary source supports the claim.
- **corrected**: the true value differs.
- **refuted**: the claim is false.
- **unverifiable**: no support could be found.

---

## Summary table

| id | critical | status | one-line reason |
|---|---|---|---|
| pi5-cyw43455-ap-client-limit | yes | **corrected** | 8 was measured on a Pi 5. 19 is RaspAP's "expected" figure and Pi 3B lore, not a Pi 5 measurement |
| brcmfmac-no-mcast-to-unicast | yes | verified | The ops struct in master and rpi-6.12.y has no `.set_multicast_to_unicast`. nl80211 returns -EOPNOTSUPP |
| browsers-cannot-receive-multicast | yes | verified | Direct Sockets is IWA-only. The iOS entitlement is required for multicast/broadcast send and receive |
| wifi-multicast-unreliable-rfc9119 | yes | **corrected** | The RFC says the rate gap can be "more than 3 orders of magnitude", not "up to". Everything else is verified |
| airtime-20ms-unicast-saturates | yes | verified | Reproduced exactly: 187.8% (MCS0/20) and 102.8% (MCS9/80) |
| airtime-100ms-bundles | yes | verified | Reproduced: 52.3/25.8/23.5/21.9/20.9%; 200 ms 35.5/14.4/12.7/11.4/10.6%; 57 listeners at MCS0 |
| airtime-pcm-infeasible | yes | verified | Reproduced: 246.2/59.0/44.0/32.4/25.4%; 20 ms 105.8–366.8% |
| secure-context-http-lan | yes | verified | MDN rules, plus [SecureContext] in the Web Audio and WebCodecs IDL |
| insecure-context-ok-apis | yes | verified | BCD versions match. The WebRTC spec and WebKit RTCPeerConnection IDL have no SecureContext |
| webcodecs-audiodecoder-support | yes | verified (+nuance) | Versions match. WebKit's AudioDecoder IDL lacks [SecureContext] (Chromium and Gecko have it) |
| ios-silent-switch-mutes-webaudio | yes | verified (+nuance) | Bug 237322 comment by Jean-Yves Avenard, 2024-09-25. WebKit `navigator.audioSession` IDL has no SecureContext |
| ios-background-audio-flaky | yes | **corrected** | The iOS 26 "first run only" report is WebKit bug 291892, not Apple forum 762582. A user reported a fix in iOS 26.2 beta 3 |
| aiortc-per-peer-encode | yes | verified | `self.__encoder = get_encoder(codec)` per sender; Frames are encoded in an executor; Packets are pack()ed |
| tcp-rto-min | yes | verified (+caveat) | rpi-6.12.y has no TCP_RTO_MIN_US socket option. TLP is 2·SRTT + rto_min when 1 segment is in flight |
| hls-llhls-latency-floor | yes | verified | draft-pantos-hls-rfc8216bis-22, 2026-05-01: HOLD-BACK ≥3×TD; PART-HOLD-BACK MUST ≥2×, SHOULD ≥3× |
| mt792x-max-14-stations | yes | **corrected** | **≤13**: wcid 0 is pre-allocated to the global (beacon/mgmt) wcid by `mt792x_init_wcid()` |
| mt76x2u-128-stations | yes | verified | `mt76_wcid_alloc(mask, 128)`, no reserved index. The morrownr quotes match (page updated 05-08-2026) |
| mt7915-mt7916-stations | yes | **corrected** | ≈**266 / 522** with one AP interface (wcid 0 global + 1 wcid per VIF come from the same mask) |
| android-captive-probes-and-ranking | yes | verified (+detail) | Code matches. There are **two** default fallback URLs, not one |
| pi-minimal-fw-tradeoffs | no | verified | RaspAP FAQ quotes match. The Yocto commit title matches (commit body unreadable) |
| dtim-multicast-delay | no | verified | hostapd.conf: beacon_int default 100, dtim_period default 2. 2×100×1.024 = 204.8 ms |
| airtime-multicast-10ch | no | verified | Reproduced 16.5/8.2/6.5%, 8.7/3.6/2.5%, 88.4/45.5/36.9% |
| opus-safari-native-support | no | verified | caniuse matches. "Including Ogg" is not stated in caniuse (minor) |
| wasm-opus-decoder | no | verified | 85.5 KiB; raw frames; Float32Array per channel; Worker; no perf numbers |
| iphone-no-mse | no | verified | BCD: iOS 13 partial "iPad but not iPhone"; ManagedMediaSource iOS 17.1, Chrome no |
| wake-lock-support | no | verified | BCD: Chrome 84, Safari 16.4, iOS 18.4 (16.4 partial), Firefox 126 |
| webrtc-neteq-target | no | verified | webrtcHacks 2025-06-03: numbers match |
| intel-cards-client-only | no | verified | Intel KB 000030429, last reviewed 01/23/2026, quote matches |
| pi5-wifi-spec-and-client-perf | no | verified | Product page; wifidiving 2024-04-08 (kernel 6.6.20); Tom's numbers via search snippet |
| pi5-sta-ap-concurrency | no | verified (+nuance) | Issue #7092 details match. Combo logic nuance noted |
| android11-capport-dhcp114 | no | verified | Android 11 page matches |
| cert-lifetime-reduction | no | verified (+schedule) | Vote 25-0-5 / 4-0-0. Steps: 200 d (2026-03-15), 100 d (2027-03-15), 47 d (2029-03-15) |
| hostapd-mcast2ucast-semantics | no | verified | Text matches w1.fi hostapd.conf |
| opus-codec-facts | no | verified | RFC 6716 wording matches |
| chrome-autoplay-webaudio, nm-hotspot-setup, pi4-ap-throughput, lan-webrtc-best-case | no | not checked | (outside the sample) |

---

## Critical findings: evidence

### pi5-cyw43455-ap-client-limit: CORRECTED
- Qiita, https://qiita.com/tsuzuki_takaaki/items/dd91d9cd7606e1c9181e, posted 2026-04-29 on a **Raspberry Pi 5**: "Wi-Fi のクライアント（エッジデバイス）が 8 台を超えた時点で、接続できなくなりました" (connections fail once there are more than 8 clients). This is a measurement.
- For the minimal firmware the author writes "最大で 19 台の接続が可能になるようです" ("it **appears** up to 19 are possible"). That is cited from an unlinked GitHub issue; the author did not test it. The 800 KB SRAM explanation is also quoted from that issue. The CYW43455 datasheet does list 800 KB SRAM and 704 KB ROM (search: Infineon/Mouser datasheet).
- RaspAP FAQ, https://docs.raspap.com/faq/: "Users of RaspAP have reported up to 19 simultaneous clients with a Pi model 3B, but a smaller number with a newer model." Also: "The expected number of supported clients using this firmware is now 19."
- RaspAP issue #462, https://github.com/RaspAP/raspap-webgui/issues/462: Pi 3B+, 8 clients, max_num_sta 2007/100/10 made no difference (2019-12-25). A Pi 4 on Buster was "unable to get past 7 clients" (2020-10-21). On Stretch: 19 (3B) and 14 (3B+).
- **Correction:** 8 is measured on a Pi 5 with standard firmware. The 19 is an expected/vendor figure, not measured on a Pi 5. The design conclusion (an external AP-class radio is needed for about 50 listeners) is unchanged.

### brcmfmac-no-mcast-to-unicast: VERIFIED
- I fetched `drivers/net/wireless/broadcom/brcm80211/brcmfmac/cfg80211.c` fresh from torvalds/master and raspberrypi/rpi-6.12.y. The `brcmf_cfg80211_ops` initializer has 46 members and no `set_multicast_to_unicast`. The only "mcast" hits are station statistics counters.
- `net/wireless/nl80211.c` (master), `nl80211_set_multicast_to_unicast()`: `if (!rdev->ops->set_multicast_to_unicast) return -EOPNOTSUPP;`.
- Bridge option, https://man7.org/linux/man-pages/man8/bridge.8.html: `mcast_to_unicast` works on top of multicast snooping (IGMP/MLD reports) and is intended for Wi-Fi.
- Nit: "only software alternative" is overstated. An nftables/ebtables MAC rewrite or application-level unicast would also work. The point is moot for browsers, which never join IP multicast groups.

### browsers-cannot-receive-multicast: VERIFIED
- https://developer.chrome.com/docs/iwa/direct-sockets: the API "is restricted to Isolated Web Apps (IWAs)". Multicast requires the `direct-sockets-multicast` manifest permission.
- The Blink Intent to Ship (search result, https://groups.google.com/a/chromium.org/g/blink-dev/c/evWztDc6WyQ) says multicast is only available to end users "where Isolated Web Apps are supported, which is currently ChromeOS". Since Chrome 143, IWA installs require a Google allowlist.
- Apple, https://developer.apple.com/forums/thread/663875 (Local Network Privacy FAQ-3, Quinn "The Eskimo!", Oct 2020): "sending or receiving multicast or broadcast traffic requires the multicast entitlement (com.apple.developer.networking.multicast)". Sending and receiving UDP multicast and broadcast are each marked "yes". The restrictions are "correctly enforced by iOS 16 and later".
- Approval-gated: https://developer.apple.com/forums/thread/663271 mentions "folks who've been granted access" and "your request's approval".

### wifi-multicast-unreliable-rfc9119: CORRECTED (minor)
- I grepped https://www.rfc-editor.org/rfc/rfc9119.txt (Oct 2021, **Informational**):
  - "It is not uncommon for there to be a packet loss rate of 5% or more".
  - "there can be **more than** 3 orders of magnitude difference in the transmission rate between multicast/broadcast versus optimal unicast".
  - "the AP buffers all multicast frames and sends them only after the next DTIM beacon".
  - "DMS is not currently implemented in products".
  - "GCR … still does not guarantee success".
- **Correction:** "up to 3 orders of magnitude" inverts the RFC's bound. Everything else is verified.

### airtime-20ms / airtime-100ms / airtime-pcm: VERIFIED (reproduced exactly)
Inputs:
- Slot 9 µs and DIFS 34 µs (https://en.wikipedia.org/wiki/DCF_Interframe_Space). SIFS 16 µs = (34 − 2·9).
- Mean backoff 7.5 slots (CWmin 15). VHT preamble 40 µs (1 SS). Legacy preamble 20 µs.
- ACK at 6 Mbps = 20 + 4·ceil((16+112+6)/24) = 44 µs. BlockAck at 6 Mbps = 68 µs.
- MAC overhead 54 B (QoS header 26 + FCS 4 + CCMP 16 + LLC 8). TCP/IPv4 with timestamps 52 B. WebSocket header 2 B (≤125 B payload) or 4 B.
- NDBPS (1 SS, LGI): MCS0/20 26, MCS4/20 156, MCS7/20 260, MCS7/40 540, MCS9/80 1560.

These assumptions reproduce the researcher's per-frame times exactly: 413.5/205.5 µs downlink and 337.5/205.5 µs ACK. Script output:

```
20ms  MPDU 168 B: MCS0/20 187.8% | MCS4/20 115.8% | MCS7/20 110.8% | MCS7/40 105.8% | MCS9/80 102.8%  (max N @60%: 16..29)
100ms MPDU 410 B: 52.3% | 25.8% | 23.5% | 21.9% | 20.9%   (max N @60%: 57 | 117 | 127 | 137 | 143)
200ms MPDU 710 B: 35.5% | 14.4% | 12.7% | 11.4% | 10.6%
PCM 100 ms (3 TCP segs, A-MPDU 3538 B + BA): 246.2% | 59.0% | 44.0% | 32.4% | 25.4%
PCM 20 ms: 366.8% | 145.8% | 128.8% | 114.8% | 105.8%
Sensitivity, 100 ms bundles with AIFS(BE)=43 µs and ACK at 24 Mbps for MCS>=4: 53.2 | 25.1 | 22.9 | 21.2 | 20.2 %
Sensitivity, 20 ms with phone delayed-ACK (1 TCP ACK per 2 messages): 145.6 | 87.6 | 83.6 | 79.6 | 77.1 %  (max N @60%: 21..39)
```

- The researcher's "116–144 listeners" is 117–143 in my run (rounding only).
- Caveats: the model ignores collisions and retries (optimistic with 50 uplink contenders) and beacons (about 0.4%). It assumes 6 Mbps control responses (pessimistic). All conclusions survive: 20 ms per-listener packetization exceeds a 60% budget even with delayed ACKs, and 100 ms or larger bundles fit.

### secure-context-http-lan: VERIFIED
- MDN, https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts, lists potentially trustworthy origins: https, wss, file, 127.0.0.0/8, ::1/128, localhost and *.localhost. A private 10.x http origin is not among them.
- MDN, https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts/features_restricted_to_secure_contexts, lists Screen Wake Lock, Service Workers, WebTransport, WebCodecs, Web Share and Notifications. AudioWorklet is not on MDN's list, but the specs mark it.
- Web Audio spec source (`WebAudio/web-audio-api` index.bs, main): `[SameObject, SecureContext] readonly attribute AudioWorklet audioWorklet;`, `[Exposed=Window, SecureContext] interface AudioWorklet`, and `[Exposed=Window, SecureContext] interface AudioWorkletNode`.
- WebCodecs spec source (`w3c/webcodecs` index.src.html): `[Exposed=(Window,DedicatedWorker), SecureContext] interface AudioDecoder` (and AudioEncoder).
- WebKit IDL agrees for AudioWorklet: `BaseAudioContext.idl` has `[SameObject, SecureContext] … audioWorklet`, and `AudioWorkletNode.idl` has `SecureContext`.

### insecure-context-ok-apis: VERIFIED
- BCD (main, fetched 2026-12-16): AudioBufferSourceNode Chrome 14, Safari 6. ScriptProcessorNode Chrome 24, Safari 7 (deprecated). RTCPeerConnection Chrome 56 (prefixed 23), Safari 11.
- The `w3c/webrtc-pc` webrtc.html source has 0 occurrences of "SecureContext". WebKit `RTCPeerConnection.idl` has no SecureContext either. Of these APIs, only `getUserMedia()` is on MDN's secure-context list.

### webcodecs-audiodecoder-support: VERIFIED (+nuance)
- BCD `api/AudioDecoder.json`: Chrome 94, chrome_android mirror, Firefox 130, firefox_android **false**, Safari 26, safari_ios mirror.
- caniuse `webcodecs.json`: Safari and iOS 16.4 are "a #1 Video-only support", 26.0 is "y". Firefox for Android (162) is "n".
- Nuance: the spec, Chromium (`audio_decoder.idl`: `Exposed=(Window,DedicatedWorker), SecureContext`) and Gecko (`AudioDecoder.webidl`: `SecureContext`) all require a secure context. **WebKit's `WebCodecsAudioDecoder.idl` (main) has no `SecureContext` attribute.** So Safari 26 may expose AudioDecoder on http://; this is untested on a device. The decision stands: Chrome on http and older iOS still need the WASM decoder.

### ios-silent-switch-mutes-webaudio: VERIFIED (+useful nuance)
- https://bugs.webkit.org/show_bug.cgi?id=237322: "webaudio api is muted when the iOS ringer is muted", filed 2022-03-01, RESOLVED CONFIGURATION CHANGED. Jean-Yves Avenard, 2024-09-25: the default type is "ambient"; from iOS 17, `navigator.audioSession.type = "playback"` avoids the muting.
- BCD: AudioSession is in Safari 16.4; Chrome is false; Firefox is "preview".
- Nuance: WebKit `Navigator+AudioSession.idl` and `DOMAudioSession.idl` carry **no [SecureContext]**. Per the IDL, the fix works on plain http://10.42.0.1.

### ios-background-audio-flaky: CORRECTED (source misattributed)
- https://bugs.webkit.org/show_bug.cgi?id=261554, filed 2023-09-14 and RESOLVED FIXED:
  - 2024-01-28: broken in 17.0, fixed in 17.1 (via bug 261414), broken again in 17.2–17.3.
  - 2024-02-11: still present in 17.3.1.
  - 2024-03-01: "Committed 275558@main".
  - 2024-05-14: user reports 17.5 fixed it.
- https://bugs.webkit.org/show_bug.cgi?id=237878: on 2022-06-07 a WebKit engineer said the fix "should be in the iOS 16 beta 1". Users still reported the problem in 16.1 (2022-10-26) and 16.3 (2023-02-01).
- **The cited Apple forum thread https://developer.apple.com/forums/thread/762582 is from Aug 2024.** It is about a PWA's `<audio>`/lock-screen controls dying after 30 s paused, and it names no iOS version. It does not support "iOS 26 … only on first run".
- The real source is https://bugs.webkit.org/show_bug.cgi?id=291892 (status NEW, filed 2025-04-22). Mariano Goni, 2025-07-08, on iOS 26 beta 2: "works the first time, but not next times". tony, 2025-09-29: "any webpage added to the home screen as a PWA will only work with Web Audio on the first run".
- Peter Woods, 2025-11-19, said it "appears to have been fixed" in iOS 26.2 beta 3. This is an unverified user report, and the bug is still open.
- Conclusion (version-dependent, unreliable) unchanged.

### aiortc-per-peer-encode: VERIFIED
- `src/aiortc/rtcrtpsender.py` (main):
  - Line 153: `self.__encoder: Optional[Encoder] = None`.
  - Lines 465–466: `if self.__encoder is None: self.__encoder = get_encoder(codec)`.
  - Line 477: Frames are encoded via `run_in_executor(… self.__encoder.encode …)`.
  - Line 488: other data goes through `self.__encoder.pack(...)`.
- https://github.com/aiortc/aiortc/discussions/746 (2022-06-27): Pi 4, VP8, 480p, one peer. It reports a "spike in the CPU usage" with no numbers.

### tcp-rto-min: VERIFIED (+Pi-kernel caveat)
- `include/net/tcp.h` (master): `TCP_RTO_MIN ((unsigned)(HZ / 5))` and `TCP_DELACK_MIN ((unsigned)(HZ/25))` (when HZ ≥ 100).
- `ip-sysctl.rst` (master): tcp_rto_min_us, default 200000, "recommended … ≤ 200000". Precedence: route rto_min, then TCP_BPF_RTO_MIN and TCP_RTO_MIN_US socket options, then the sysctl.
- **Caveat:**
  - In **raspberrypi/linux rpi-6.12.y**, the `include/uapi/linux/tcp.h` has **no TCP_RTO_MIN_US** (master defines it as 45, plus TCP_RTO_MAX_MS 44). The 6.12 ip-sysctl.rst lists only "rto_min route option > TCP_BPF_RTO_MIN socket option > tcp_rto_min_us sysctl". On the Pi, use `ip route … rto_min 20ms` or the sysctl.
  - `tcp_schedule_loss_probe()` (in both master and rpi-6.12.y) sets the TLP timeout to `srtt/4·… (=2·SRTT) + tcp_rto_min_us(sk)` when `packets_out == 1`. With 100 ms bundles there is usually one segment in flight, so a lost message waits at least 200 ms + 2·SRTT by default. Lowering rto_min shortens both TLP and RTO.

### hls-llhls-latency-floor: VERIFIED
- https://datatracker.ietf.org/doc/html/draft-pantos-hls-rfc8216bis is revision **-22, 1 May 2026**:
  - HOLD-BACK: "MUST be at least three times the Target Duration".
  - PART-HOLD-BACK: "MUST be at least twice the Part Target Duration" and "SHOULD be at least three times".
- The derived arithmetic is correct: 200 ms parts give 0.4–0.6 s; 1 s segments give ≥3 s.

### mt792x-max-14-stations: CORRECTED to ≤13
- `mt792x.h`: WTBL_SIZE 20, RESERVED 19, MAX_INTERFACES 4, so WTBL_STA = 15.
- `mt7921/main.c:817` and `mt7925/main.c:931`: `mt76_wcid_alloc(dev->mt76.wcid_mask, MT792x_WTBL_STA - 1)`. The `util.c` allocator returns 0..size-1, so 14 indices.
- **But** `mt792x_core.c` `mt792x_init_wcid()` runs ("Beacon and mgmt frames should occupy wcid 0"). It calls the same allocator, takes index 0 for `global_wcid`, and is invoked from `mt7921/init.c:223` and `mt7925/init.c:296`. Stations therefore get indices 1..13: **at most 13 associated stations**.
- VIF wcids are `MT792x_WTBL_RESERVED - idx` (16–19), outside the range. `MT7921_MAX_AID` is 20.
- For context, OpenWrt forum user zekica (2023-04-04, inferred from source) listed MT7921k as 16, so the third-party figure is unreliable too.
- Decision unchanged: do not use these adapters as a 50-listener AP.

### mt76x2u-128-stations: VERIFIED
- `mt76x02.h`: `MT76x02_N_WCIDS 128`. `mt76x02_util.c:248`: `mt76_wcid_alloc(dev->mt76.wcid_mask, MT76x02_N_WCIDS)`.
- The global wcid is 255 and VIF group wcids are `MT_VIF_WCID(n) = 254 - (n&7)`. No station index is reserved (grepped mt76x0/init.c, mt76x2/init.c, mt76x2/usb_init.c, mt76x2/usb_main.c and mt76x02_usb_core.c: no wcid_mask writes).
- morrownr, https://github.com/morrownr/USB-WiFi/blob/main/home/USB_WiFi_Adapters_that_are_supported_with_Linux_in-kernel_drivers.md ("Updated on: 05-08-2026"): "It is a very solid, stable performer in 5 GHz AP mode", and "can sustain 400+ Mb/s as measured by iperf3".
- OpenWrt forum: MT7612E 128 stations (Archer C50v4) and 115 (Cudy WR1300).

### mt7915-mt7916-stations: CORRECTED (minor)
- `mt7915.h`: WTBL 288/544, MAX_INTERFACES 19, so WTBL_STA = 268/524. `mt7915/main.c:761`: the station allocation uses `MT7915_WTBL_STA`.
- **But** two other users draw from the same mask. `mt7915/init.c:899` allocates wcid 0 for `global_wcid`. `mt7915/main.c:249` (add_interface) allocates one wcid per VIF.
- Result: ≈**266 (MT7915) / 522 (MT7916, MT7981/MT7986)** stations with one AP interface, and one fewer per extra VIF.
- The OpenWrt forum's "268 stations" for MT7915 is the same uncorrected reading. Decision unchanged.

### android-captive-probes-and-ranking: VERIFIED (+detail)
- NetworkStack `res/values/config.xml` (main): HTTP probe `http://connectivitycheck.gstatic.com/generate_204` and HTTPS probe `https://www.google.com/generate_204`. The fallback list has **two** entries: `http://www.google.com/gen_204` and `http://play.googleapis.com/generate_204`.
- `NetworkMonitor.java`: "Capport API saying it's a portal is authoritative" and "All HTTPS failed and at least one HTTP succeeded, then it's partial". The API "cannot force the system to detect no portal if the HTTPS probe fails".
- `NetworkRanker.java`: invincible, then VPN, then (EVER_USER_SELECTED && ACCEPT_UNVALIDATED), then (IS_VALIDATED || ACCEPT_UNVALIDATED, with yield-to-bad-wifi), then not-exiting.
- The researcher's open question about routing is answered in missed-critical #4 below.

---

## Non-critical findings checked
- **pi-minimal-fw-tradeoffs: verified.** The RaspAP FAQ lists the removed features (802.11k/v/r, dfsradar, obss-obssdump ACS, swdiv) and says "This method will persist across `firmware-brcm80211` updates". The Yocto commit "linux-firmware-rpidistro: Fix WiFi on Raspberry Pi 5" (Joshua Watt) defaults the Pi 5 to the standard firmware because the minimal one "is unable to connect to a WiFi access point". This was seen via search and the OE layer index patch "Default 43455 firmware to standard variant"; the gitea page needs a login.
- **dtim-multicast-delay: verified.** w1.fi hostapd.conf: "Beacon interval in kus (1.024 ms) (default: 100…)" and "(default: 2)" for dtim_period. 2×100×1.024 = 204.8 ms.
- **airtime-multicast-10ch: verified.** It reproduces with a 92-byte overhead (RTP 12 + UDP 8 + IP 20 + LLC 8 + 24-byte header + FCS 4 + CCMP 16). 11b uses DIFS 50 and mean backoff 15.5×20 µs.
- **opus-safari-native-support: verified.** caniuse opus.json: iOS 11 "CAF … CBR only", 17.4 WebM "known regression", 17.5 WebM, 18.4 "y". Chrome 33. Minor: "including Ogg" is not stated.
- **wasm-opus-decoder: verified.** https://github.com/eshaz/wasm-audio-decoders/tree/main/src/opus-decoder: "85.5 KiB minified bundle size", for users who "already have Opus frames extracted", outputs per-channel Float32Array, `OpusDecoderWebWorker`, runs in browsers and Node, publishes no performance numbers.
- **iphone-no-mse: verified.** BCD MediaSource safari_ios is 13 (partial), "Exposed in Mobile Safari on iPad but not on iPhone". ManagedMediaSource: Safari 17, iOS 17.1, Chrome false.
- **wake-lock-support: verified.** BCD: Chrome 84, Firefox 126, Safari 16.4. safari_ios is 18.4, with 16.4 partial until 18.4: "Does not work in standalone Home Screen Web Apps" (bug 254545).
- **webrtc-neteq-target: verified.** https://webrtchacks.com/how-webrtcs-neteq-jitter-buffer-provides-smooth-audio/ (Fengdeng Lyu, 2025-06-03): 0.95 quantile, 20 ms buckets, 2 s window, forget factor 0.983, examples 100 and 180 ms, 3.5 s (175 packets) to adapt from 140 to 20 ms, about 18.6 kbps saved going from 20 to 60 ms, and "20kbps-25kbps … fair perception quality". No minimum delay is given.
- **intel-cards-client-only: verified.** https://www.intel.com/content/www/us/en/support/articles/000030429/wireless.html: "All current Intel® Wireless Adapters are client-only devices and don't support the master or AP mode." Last reviewed 01/23/2026.
- **pi5-wifi-spec-and-client-perf: verified.** The product page says "Dual-band 802.11ac Wi-Fi®" and "Bluetooth 5.0 / BLE". wifidiving (2024-04-08, kernel 6.6.20+rpt-rpi-2712, Pi as client of a Quantenna AP) reports a single spatial stream, upstream MCS9 433 Mbps, downstream mostly MCS8 390, efficiency in the "mid-50%" range, and broadcast relays at 6 Mbps. Tom's Hardware figures of 217.6/216.3 Mbps near and 48.7/47.9 Mbps far were confirmed only via a search snippet, since the page body was truncated.
- **pi5-sta-ap-concurrency: verified (+nuance).** https://github.com/raspberrypi/linux/issues/7092 (opened 2025-10-17, still open): Pi 5, Trixie, kernel 6.12.47+rpt-rpi-2712, fw 7.45.265; Bookworm was stable. The crash affects about 1 in 4 connection attempts with ESP32 IoT clients that leave without deauth. On the combo logic: with p2p && !rsdb, `combo[0]` (where `num_different_channels = 1 + (rsdb || (p2p && mchan))`) contains **no AP**. STA+AP exists only in the second combo, which has `num_different_channels = 1`. With !p2p && !rsdb the formula gives 1. Either way the same-channel conclusion holds.
- **android11-capport-dhcp114: verified.** "Android 11 supports DHCP option 114 as described in RFC7710bis… devices fetch the API contents immediately after connecting". venue-info-url is supported. Otherwise HTTP/HTTPS probes "as before".
- **cert-lifetime-reduction: verified (+schedule).** CA/B ballot SC-081v3: issuers 25 yes / 0 / 5 abstain, consumers 4 / 0 / 0. DigiCert (https://www.digicert.com/blog/tls-certificate-lifetimes-will-officially-reduce-to-47-days, 2025-05-16) gives the schedule: 200 days from 2026-03-15 (in force today), 100 days from 2027-03-15, 47 days from 2029-03-15. DCV reuse follows: 200 / 100 / **10 days**.
- **hostapd-mcast2ucast-semantics: verified.** The text matches w1.fi: it is off by default, "doesn't implement the 802.11 DMS", and max_num_sta defaults to 2007. Note that the sample file itself sets `max_num_sta=255`.
- **opus-codec-facts: verified.** RFC 6716 (Sept 2012): frames of 2.5–60 ms, packets up to 120 ms, 6–510 kbit/s, algorithmic delay 5–65.2 ms, "16-20 kbit/s for WB speech" at 20 ms frames.

---

## Missed decision-critical facts
1. **Android 17 Local Network Protection (API 37).** Apps targeting API 37 need the runtime `ACCESS_LOCAL_NETWORK` permission (NEARBY_DEVICES group) to make outgoing TCP connections to local network addresses. Without it, TCP "will typically result in a timeout error". WebViews inherit the host app's state. Browsers get special guidance (`android_getnetworkblockedreason`).
   - Firefox for Android added the permission in 155 (https://bugzilla.mozilla.org/show_bug.cgi?id=2044968, VERIFIED FIXED). Chrome's handling: **not found**.
   - Source: https://developer.android.com/privacy-and-security/local-network-permission
   - Impact: the walk-up browser listener on 10.42.0.1 may hit a "Nearby devices" prompt or a silent failure on Android 17. Test this, and add onboarding text.
2. **Android low-latency Wi-Fi lock requires internet.** AOSP says low-latency mode starts only when "Wi-Fi is enabled and the device has internet access", the app is in the foreground, and the screen is on (https://source.android.com/docs/core/connect/wifi-low-latency). `WIFI_MODE_FULL_HIGH_PERF` was deprecated in API 34 and is auto-converted to LOW_LATENCY (https://developer.android.com/reference/android/net/wifi/WifiManager).
   - Impact: on an offline AP even a native app may not be able to stop client power save. Browsers cannot take Wi-Fi locks at all.
3. **802.11 PSM delivery delay.** With PSM, the AP buffers a dozing station's frames until the next beacon. Krashinsky & Balakrishnan (MobiCom 2002, https://groups.csail.mit.edu/cag/pub/scale/papers/wireless_psm-mobicom02.pdf) found PSM "can harm performance by increasing fast round trip times (RTTs) to 100 ms", with BeaconPeriod "typically 100 ms".
   - If a phone dozes between 100–200 ms bundles, each burst can slip by up to one beacon interval (102.4 ms at the hostapd default) or by multiples of the listen interval.
   - Current Android and iPhone PSM timeouts: **not found**. Budget about 100 ms of client jitter, and measure on real phones.
4. **Android routing answers the researcher's open question.** netd `RouteController.h` (main) says the `LOCAL_ROUTES` rules (priority 26000) "contain directly-connected local routes taken from the default network" and exist only for VPN exclusion. A non-default Wi-Fi's subnet is reachable only by sockets explicitly bound to that network.
   - So with cellular as default, browser traffic to 10.42.0.1 follows the cellular default and fails. That lasts until the user accepts the no-internet Wi-Fi (EVER_USER_SELECTED + ACCEPT_UNVALIDATED, which NetworkRanker ranks above validated cellular) or turns mobile data off.
   - User reports agree: B4X forum (https://www.b4x.com/android/forum/threads/fail-route-network.119805/) and Plex (https://forums.plex.tv/t/android-app-not-working-when-internet-is-down/922961). Medium confidence (code inference plus anecdotes), so test on devices.
5. **TLS lifetime is 200 days now.** SC-081 has been in force since 2026-03-15: 200-day maximum, 100 days from 2027-03-15, 47 days from 2029-03-15, and DCV reuse falls to 10 days in 2029.
   - Impact: the HTTPS route to AudioWorklet, WebCodecs or Wake Lock on an offline device needs online re-validation and renewal at least every 200 days today, tightening to 47 days.
   - Source: DigiCert link above.
6. **WebKit IDL exposes two APIs without [SecureContext].** `navigator.audioSession` / `AudioSession` and `AudioDecoder` (WebCodecs) have no [SecureContext] in WebKit main (`Source/WebCore/Modules/audiosession/*.idl`, `Source/WebCore/Modules/webcodecs/WebCodecsAudioDecoder.idl`). Chromium and Gecko keep AudioDecoder secure-context-only.
   - Impact: the iOS silent-switch fix works on plain http, and Safari 26 may offer native Opus decode on http. Device test pending.
7. **Pi kernel 6.12 TCP knobs.** The kernel has no `TCP_RTO_MIN_US` socket option; it exists only in newer mainline. Use the per-route `rto_min` or the `net.ipv4.tcp_rto_min_us` sysctl.
   - TLP waits 2·SRTT + rto_min when one segment is in flight, so per-route rto_min about 20 ms on 10.42.0.0/24 cuts both TLP and RTO stalls.
   - Sources: raspberrypi/linux rpi-6.12.y `include/uapi/linux/tcp.h`, `Documentation/networking/ip-sysctl.rst`, `net/ipv4/tcp_output.c`.

Watch item (not counted above): Chrome Local Network Access (https://developer.chrome.com/blog/local-network-access, 2025-06-09) prompts since Chrome 142 for public→local requests only. The prompt can be requested only from secure contexts. Chrome says it plans to cover WebSockets, WebTransport and WebRTC, and later local→local. A page served from 10.42.0.1 talking to itself is unaffected today.
