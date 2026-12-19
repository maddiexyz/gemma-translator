"""Derived Wi-Fi airtime of the listener protocol (arithmetic, not a measurement).

Same 802.11ac model and constants as research/net_audio.md section 2.4 (reproduced exactly in
research/net_audio.verify.md): 5 GHz OFDM slot 9 us, SIFS 16, DIFS 34, mean backoff 7.5 slots,
VHT 1-SS preamble 40 us, legacy 20 us, ACK / compressed BlockAck at 6 Mbps, MAC overhead 54 B
(QoS 26 + FCS 4 + CCMP 16 + LLC/SNAP 8), IPv4+TCP+timestamps 52 B, MSS 1448, no collisions or
retries. Extended for this server's messages:
  * a message larger than one MSS is several TCP segments sent as one A-MPDU (4 B delimiter,
    4 B padding per subframe) answered by one BlockAck, split into several PPDUs when one would
    exceed aPPDUMaxTime = 5.484 ms;
  * the phone sends one TCP ACK per message, or one per two full segments (RFC 5681 receivers
    acknowledge at least every second full-sized segment), whichever is more;
  * audio is sent in frames of FRAME_MS (server default 200 ms) = 5 messages per second of speech.
usage: python server/tools/airtime.py [listeners] [frame_ms]
"""
import math
import sys

SLOT, SIFS, DIFS = 9, 16, 34
BACKOFF = 7.5 * SLOT
VHT_PRE, LEG_PRE = 40, 20
PPDU_MAX_US = 5484
MAC, TCPIP, MSS = 54, 52, 1448
NDBPS = {"MCS0/20 (6.5)": 26, "MCS4/20 (39)": 156, "MCS7/20 (65)": 260, "MCS7/40 (135)": 540,
         "MCS9/80 (390)": 1560}


def sym(bits, ndbps):
    return math.ceil(bits / ndbps)


ACK6 = LEG_PRE + 4 * sym(16 + 14 * 8 + 6, 24)
BA6 = LEG_PRE + 4 * sym(16 + 32 * 8 + 6, 24)


def ppdu(nbytes, ndbps, resp):
    return DIFS + BACKOFF + VHT_PRE + 4 * sym(16 + 8 * nbytes + 6, ndbps) + SIFS + resp


def message_us(payload, ndbps):
    """Downlink + uplink airtime of one WebSocket message carrying `payload` bytes."""
    ws = payload + (2 if payload <= 125 else 4 if payload < 65536 else 10)
    segs = [MSS] * (ws // MSS) + ([ws % MSS] if ws % MSS else [])
    mpdus = [s + TCPIP + MAC for s in segs]
    if len(mpdus) == 1:
        dl = ppdu(mpdus[0], ndbps, ACK6)
    else:
        dl, cur = 0.0, 0
        for m in mpdus:                       # pack subframes into PPDUs of at most 5.484 ms
            sub = math.ceil((m + 4) / 4) * 4
            if cur and VHT_PRE + 4 * sym(16 + 8 * (cur + sub) + 6, ndbps) > PPDU_MAX_US:
                dl += ppdu(cur, ndbps, BA6)
                cur = 0
            cur += sub
        dl += ppdu(cur, ndbps, BA6)
    acks = max(1, len(segs) // 2)
    ul = acks * ppdu(TCPIP + MAC, ndbps, ACK6)
    return dl + ul


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    frame_ms = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    per_s = 1000 / frame_ms
    hdr = 40
    rows = [
        ("Opus 24 kbit/s", hdr + int(24000 * frame_ms / 1000 / 8) + 2 * (frame_ms // 20)),
        ("mu-law 16 kHz", hdr + 16 * frame_ms),
        ("PCM 16 kHz", hdr + 32 * frame_ms),
        ("PCM 22.05 kHz", hdr + int(44.1 * frame_ms)),
    ]
    print(f"{n} listeners, one audio stream each, {frame_ms} ms frames ({per_s:g} messages/s per listener),"
          " percent of total airtime:")
    print(f"{'payload/message':28s}" + "".join(f"{k:>16s}" for k in NDBPS))
    for name, payload in rows:
        cells = [f"{100 * n * per_s * message_us(payload, nd) / 1e6:15.1f}%" for nd in NDBPS.values()]
        print(f"{name + f' ({payload} B)':28s}" + "".join(cells))
    print("max listeners at a 60% airtime budget:")
    for name, payload in rows:
        cells = [f"{0.6 / (per_s * message_us(payload, nd) / 1e6):16.0f}" for nd in NDBPS.values()]
        print(f"{name:28s}" + "".join(cells))


if __name__ == "__main__":
    main()
