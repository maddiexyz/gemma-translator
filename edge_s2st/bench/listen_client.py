"""Headless listener swarm for the web-page server (server/protocol.py, version 1). It was written for
the earlier single-box design (see HISTORY.md), where server/ was the product serving many phones.
In the hub-and-node design server/ is only the demo stand-in for hardware, and the hub-to-node text
path (s2st/net.py, UDP multicast) is tested by sim/run_net.sh instead.

N asyncio WebSocket listeners over chosen channels. For every text event and audio frame it
records the receive time, computes delivery latency (receive - t_emit, corrected by a ping/pong
clock-offset estimate so it also works across machines) and checks correctness:
  * finals: fseq contiguous per channel from the hello baseline (finals are never dropped);
  * audio: seq contiguous from the first received frame, except seqs the server announced in
    a "drop" notice for this listener; FIRST/LAST segment structure; payload length matches the
    header (PCM 2*n, mu-law n); Opus packets parse and (with libopus) decode to exactly
    n_samples; channel index and codec match the subscription;
  * completeness: at the "session_end" notice the last fseq/aseq received must equal the
    channel counters carried by the notice;
  * no event for a foreign channel, no JSON/protocol errors.
Optional stress: --slow K listeners read slowly with a small socket receive buffer (to make the
server's slow-client protection act), --churn F of the listeners toggle audio off/on mid-run.

This is a functional test tool. Latency numbers it prints from a development machine are NOT
board performance numbers.

usage (server from server/demo_publisher.py):
  python bench/listen_client.py --url ws://127.0.0.1:8088 --listeners 50 --langs all \
      --audio-frac 0.7 --codecs opus,ulaw,pcm --src-frac 0.2 --until-notice --timeout 300 \
      --out /tmp/listen_50.json
"""
import argparse
import asyncio
import json
import os
import random
import socket
import sys
import time

import aiohttp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from server import channels as C  # noqa: E402
from server import protocol as P  # noqa: E402

try:
    from server.codecs import OpusDecoder, load_opus
    HAVE_OPUS = load_opus() is not None
except Exception:  # numpy/libopus missing: Opus packets are parsed but not decoded
    HAVE_OPUS = False


def pct(xs):
    if not xs:
        return {"n": 0}
    a = sorted(xs)
    n = len(a)

    def q(p):
        return round(a[min(n - 1, max(0, int(p * n + 0.999999) - 1))] * 1000, 1)
    return {"n": n, "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": round(a[-1] * 1000, 1)}


def small_rcvbuf(nbytes):
    def factory(addr_info):
        family, type_, proto, _, _ = addr_info
        s = socket.socket(family=family, type=type_, proto=proto)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, nbytes)
        return s
    return factory


class Listener:
    def __init__(self, idx, args, lang, audio, codec_pref, src, slow, churn):
        self.idx, self.a, self.lang, self.audio, self.codec_pref, self.src = idx, args, lang, audio, codec_pref, src
        self.slow, self.churn = slow, churn
        self.ch_index = C.INDEX[lang]
        self.errors, self.warnings = [], []
        self.hello = None
        self.codec = None
        self.offset, self.best_rtt = 0.0, 1e9
        self.lat_final, self.lat_partial, self.lat_audio = [], [], []
        self.n_text = self.n_final = self.n_partial = self.n_src = self.n_hist = 0
        self.fseq_last = None
        self.en_fseq_last = None
        self.fseq_gaps = []
        self.aseq_last = None
        self.aseq_gaps = []
        self.dropped = set()
        self.n_drop_notices = 0
        self.frames = self.samples = self.audio_bytes = 0
        self.audio_s = 0.0
        self.segs = {}            # seg -> "open" | "closed"
        self.notice = None
        self.complete = None
        self.close_info = None
        self.decoders = {}
        self.audio_epoch = 0      # bumps when audio is re-enabled (seq tracking restarts)

    def err(self, msg):
        if len(self.errors) < 20:
            self.errors.append(msg)

    # ------------------------------------------------------------------ messages
    def on_text(self, m, t):
        typ = m.get("type")
        if typ == "hello":
            self.hello = m
            self.fseq_last = m["seq"]["fseq"]
            self.codec = m.get("codec") if m.get("audio") else None
            if m.get("lang") != self.lang:
                self.err(f"hello for {m.get('lang')} instead of {self.lang}")
            if self.audio and not m.get("audio"):
                self.err("audio requested but hello says audio off")
            if self.audio:
                want = next((c for c in self.codec_pref.split(",") if c in m.get("codecs", [])), "pcm")
                if m.get("codec") != want:
                    self.err(f"codec {m.get('codec')} negotiated, expected {want}")
        elif typ == "history":
            self.n_hist += len(m.get("items", []))
            for it in m.get("items", []):
                if it.get("lang") != self.lang or not it.get("final"):
                    self.err("history item not a final of this channel")
        elif typ == "text":
            lang = m.get("lang")
            lat = t + self.offset - m["t_emit"]
            if lang == self.lang:
                self.n_text += 1
                if m.get("final"):
                    self.n_final += 1
                    self.lat_final.append(lat)
                    fs = m.get("fseq")
                    if self.fseq_last is not None and fs != self.fseq_last + 1:
                        self.fseq_gaps.append((self.fseq_last + 1, fs))
                    self.fseq_last = fs
                else:
                    self.n_partial += 1
                    self.lat_partial.append(lat)
            elif lang == C.EN and self.src:
                self.n_src += 1
                if m.get("final"):
                    fs = m.get("fseq")
                    if self.en_fseq_last is not None and fs != self.en_fseq_last + 1:
                        self.fseq_gaps.append(("en", self.en_fseq_last + 1, fs))
                    self.en_fseq_last = fs
            else:
                self.err(f"text event for foreign channel {lang}")
        elif typ == "drop":
            self.n_drop_notices += 1
            if m.get("lang") != self.lang:
                self.err("drop notice for a foreign channel")
            for a, b in m.get("ranges", []):
                self.dropped.update(range(a, b + 1))
        elif typ == "audio":
            self.codec = m.get("codec") if m.get("on") else None
            if m.get("on"):
                self.aseq_last = None          # stream restarts at the next frame received
                self.segs.clear()
                self.audio_epoch += 1
        elif typ == "notice":
            if m.get("code") == "session_end":
                self.notice = m
        elif typ == "pong":
            rtt = time.perf_counter() - m["t"]
            if 0 <= rtt < self.best_rtt:
                self.best_rtt = rtt
                self.offset = m["ts"] - (t - rtt / 2)
        elif typ == "error":
            self.err(f"server error: {m.get('code')} {m.get('message')}")
        elif typ == "live":
            pass
        else:
            self.warnings.append(f"unknown message type {typ}")

    def on_audio(self, buf, t):
        try:
            h, payload = P.unpack_audio(buf)
        except ValueError as e:
            self.err(f"bad audio frame: {e}")
            return
        if h["ch"] != self.ch_index:
            self.err(f"audio for channel index {h['ch']} (subscribed {self.ch_index})")
        codec = P.CODEC_NAMES.get(h["codec"])
        if self.codec is None:
            self.err("audio frame while audio is off")
        elif codec != self.codec:
            self.err(f"audio codec {codec} but negotiated {self.codec}")
        seq, seg, ns, sr = h["seq"], h["seg"], h["n_samples"], h["sample_rate"]
        # sequence
        if self.aseq_last is None:
            if self.hello and self.audio_epoch == 0 and seq <= self.hello["seq"]["aseq"]:
                self.err(f"stale audio seq {seq} <= hello baseline {self.hello['seq']['aseq']}")
        elif seq != self.aseq_last + 1:
            missing = set(range(self.aseq_last + 1, seq))
            if seq <= self.aseq_last or not missing <= self.dropped:
                self.aseq_gaps.append((self.aseq_last + 1, seq))
        first_frame = self.aseq_last is None
        self.aseq_last = seq
        # segment structure (frames lost to announced drops may hide FIRST/LAST)
        st = self.segs.get(seg)
        if h["flags"] & P.FLAG_FIRST:
            if st is not None:
                self.err(f"FIRST flag on already seen segment {seg}")
        elif st is None and not first_frame and not self.dropped:
            self.err(f"segment {seg} started without FIRST flag")
        if st == "closed":
            self.err(f"frame after LAST in segment {seg}")
        self.segs[seg] = "closed" if h["flags"] & P.FLAG_LAST else "open"
        # payload
        if codec == "pcm":
            if len(payload) != 2 * ns:
                self.err(f"PCM payload {len(payload)} B for {ns} samples")
        elif codec == "ulaw":
            if len(payload) != ns:
                self.err(f"mu-law payload {len(payload)} B for {ns} samples")
            if sr != 16000:
                self.err(f"mu-law at {sr} Hz")
        elif codec == "opus":
            try:
                pk = P.split_opus(payload, h["n_packets"])
            except ValueError as e:
                self.err(f"opus payload: {e}")
                pk = []
            if sr not in (16000, 24000):
                self.err(f"opus at {sr} Hz")
            if ns != h["n_packets"] * sr // 50:
                self.err(f"opus n_samples {ns} != {h['n_packets']} x 20 ms")
            if self.a.verify_opus and HAVE_OPUS and pk:
                dec = self.decoders.get(sr)
                if dec is None:
                    dec = self.decoders[sr] = OpusDecoder(sr)
                try:
                    got = sum(len(dec.decode(p)) for p in pk)
                    if got != ns:
                        self.err(f"opus decoded {got} samples, header says {ns}")
                except ValueError as e:
                    self.err(f"opus decode: {e}")
        self.frames += 1
        self.samples += ns
        self.audio_s += ns / sr if sr else 0.0
        self.audio_bytes += len(buf)
        self.lat_audio.append(t + self.offset - h["t_emit"])

    # ------------------------------------------------------------------ run
    async def run(self, deadline):
        q = f"lang={self.lang}&audio={int(self.audio)}&codec={self.codec_pref}&src={int(self.src)}"
        url = self.a.url.rstrip("/") + "/ws/listen?" + q
        conn = aiohttp.TCPConnector(socket_factory=small_rcvbuf(self.a.slow_rcvbuf)) if self.slow else aiohttp.TCPConnector()
        try:
            async with aiohttp.ClientSession(connector=conn) as sess:
                async with sess.ws_connect(url, max_msg_size=0, autoping=True, compress=0) as ws:
                    pinger = asyncio.ensure_future(self._pings(ws))
                    churner = asyncio.ensure_future(self._churn(ws)) if self.churn else None
                    try:
                        while True:
                            left = deadline - time.monotonic()
                            if left <= 0:
                                self.close_info = "timeout"
                                break
                            try:
                                msg = await asyncio.wait_for(ws.receive(), timeout=left)
                            except asyncio.TimeoutError:
                                self.close_info = "timeout"
                                break
                            t = time.time()
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                try:
                                    m = json.loads(msg.data)
                                except ValueError:
                                    self.err("invalid JSON text message")
                                    continue
                                self.on_text(m, t)
                                if self.notice is not None and self.a.until_notice:
                                    self.close_info = "session_end"
                                    break
                            elif msg.type == aiohttp.WSMsgType.BINARY:
                                self.on_audio(msg.data, t)
                            elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING,
                                              aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                self.close_info = f"closed by server ({ws.close_code} {msg.extra or ''})".strip()
                                break
                            if self.slow:
                                await asyncio.sleep(self.a.slow_delay)
                    finally:
                        pinger.cancel()
                        if churner:
                            churner.cancel()
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as e:
            self.close_info = f"connection failed: {e!r}"
            if not self.slow:
                self.err(self.close_info)
        self.check_complete()

    async def _pings(self, ws):
        for _ in range(5):
            await ws.send_str(json.dumps({"type": "ping", "t": time.perf_counter()}))
            await asyncio.sleep(0.2)
        while True:
            await asyncio.sleep(5)
            await ws.send_str(json.dumps({"type": "ping", "t": time.perf_counter()}))

    async def _churn(self, ws):
        await asyncio.sleep(random.uniform(3, 8))
        await ws.send_str(json.dumps({"type": "set", "audio": False}))
        await asyncio.sleep(random.uniform(2, 5))
        await ws.send_str(json.dumps({"type": "set", "audio": True, "codec": self.codec_pref}))

    def check_complete(self):
        n = self.notice
        if n is None:
            return
        ok = True
        if n["lang"] != self.lang:
            self.err("session_end notice for a foreign channel")
        if self.hello and n["seq"]["fseq"] > self.hello["seq"]["fseq"] and self.fseq_last != n["seq"]["fseq"]:
            self.err(f"finals incomplete: last fseq {self.fseq_last}, channel {n['seq']['fseq']}")
            ok = False
        if self.codec is not None and self.aseq_last is not None and self.aseq_last != n["seq"]["aseq"]:
            tail = set(range(self.aseq_last + 1, n["seq"]["aseq"] + 1))
            if not tail <= self.dropped:
                self.err(f"audio incomplete: last seq {self.aseq_last}, channel {n['seq']['aseq']}")
                ok = False
        open_segs = [s for s, v in self.segs.items() if v == "open"]
        if open_segs and not self.dropped:
            self.err(f"segments without LAST at session end: {open_segs[:5]}")
            ok = False
        self.complete = ok and not self.fseq_gaps and not self.aseq_gaps


async def main_async(a):
    langs = C.IDS if a.langs == "all" else [C.resolve(x) for x in a.langs.split(",")]
    if None in langs:
        raise SystemExit(f"unknown language in {a.langs}")
    codecs = [c.strip() for c in a.codecs.split(",") if c.strip()]
    rng = random.Random(a.seed)
    random.seed(a.seed)
    Ls, ci = [], 0
    for i in range(a.listeners):
        lang = langs[i % len(langs)]
        audio = (i * 7919 % 100) < a.audio_frac * 100
        pref = ",".join(codecs[ci % len(codecs):] + codecs[:ci % len(codecs)]) if audio else "pcm"
        if audio:
            ci += 1
        src = rng.random() < a.src_frac and lang != C.EN
        slow = i < a.slow
        churn = (not slow) and audio and rng.random() < a.churn
        Ls.append(Listener(i, a, lang, audio, pref, src, slow, churn))
    deadline = time.monotonic() + a.timeout
    t0 = time.time()

    async def start(L, delay):
        await asyncio.sleep(delay)
        await L.run(deadline)
    await asyncio.gather(*(start(L, i * a.ramp) for i, L in enumerate(Ls)))
    return summarize(a, Ls, time.time() - t0)


def summarize(a, Ls, wall):
    per = {}
    for L in Ls:
        d = per.setdefault(L.lang, {"listeners": 0, "audio_listeners": 0, "codecs": {}, "finals_rx": 0,
                                    "partials_rx": 0, "audio_frames_rx": 0, "audio_s_rx": 0.0,
                                    "fseq_gaps": 0, "aseq_gaps": 0, "dropped_frames": 0, "errors": 0,
                                    "complete": 0, "with_notice": 0})
        d["listeners"] += 1
        if L.audio:
            d["audio_listeners"] += 1
            d["codecs"][L.codec or "off"] = d["codecs"].get(L.codec or "off", 0) + 1
        d["finals_rx"] += L.n_final
        d["partials_rx"] += L.n_partial
        d["audio_frames_rx"] += L.frames
        d["audio_s_rx"] = round(d["audio_s_rx"] + L.audio_s, 2)
        d["fseq_gaps"] += len(L.fseq_gaps)
        d["aseq_gaps"] += len(L.aseq_gaps)
        d["dropped_frames"] += len(L.dropped)
        d["errors"] += len(L.errors)
        d["complete"] += 1 if L.complete else 0
        d["with_notice"] += 1 if L.notice is not None else 0
    normal = [L for L in Ls if not L.slow]
    slow = [L for L in Ls if L.slow]
    tot = {
        "listeners": len(Ls), "normal": len(normal), "slow": len(slow),
        "audio_listeners": sum(1 for L in Ls if L.audio), "src_listeners": sum(1 for L in Ls if L.src),
        "churn_listeners": sum(1 for L in Ls if L.churn),
        "connected": sum(1 for L in Ls if L.hello is not None),
        "finals_rx": sum(L.n_final for L in Ls), "partials_rx": sum(L.n_partial for L in Ls),
        "src_text_rx": sum(L.n_src for L in Ls), "history_items_rx": sum(L.n_hist for L in Ls),
        "audio_frames_rx": sum(L.frames for L in Ls), "audio_s_rx": round(sum(L.audio_s for L in Ls), 2),
        "audio_bytes_rx": sum(L.audio_bytes for L in Ls),
        "fseq_gaps": sum(len(L.fseq_gaps) for L in Ls), "aseq_gaps_unexplained": sum(len(L.aseq_gaps) for L in Ls),
        "drop_notices": sum(L.n_drop_notices for L in Ls), "dropped_frames_announced": sum(len(L.dropped) for L in Ls),
        "errors": sum(len(L.errors) for L in Ls),
        "normal_complete": sum(1 for L in normal if L.complete), "normal_with_notice": sum(1 for L in normal if L.notice),
        "normal_dropped_frames": sum(len(L.dropped) for L in normal),
        "slow_outcomes": [L.close_info for L in slow],
        "slow_drop_notices": sum(L.n_drop_notices for L in slow),
        "wall_s": round(wall, 1),
    }
    ok = (tot["errors"] == 0 and tot["fseq_gaps"] == 0 and tot["aseq_gaps_unexplained"] == 0
          and tot["connected"] == len(Ls)
          and (not a.until_notice or tot["normal_complete"] == len(normal)))
    errors = [f"listener {L.idx} ({L.lang}, audio={L.audio}, codec={L.codec}, slow={L.slow}): {e}"
              for L in Ls for e in L.errors][:60]
    return {
        "tool": "bench/listen_client.py", "protocol": P.VERSION, "ok": ok,
        "config": {k: v for k, v in vars(a).items()},
        "opus_decode_verified": bool(a.verify_opus and HAVE_OPUS),
        "totals": tot, "per_channel": per,
        "delivery_latency_ms_note": "receive - t_emit on the test machine; functional check only, not device performance",
        "delivery_latency_ms": {"text_final": pct([x for L in normal for x in L.lat_final]),
                                "text_partial": pct([x for L in normal for x in L.lat_partial]),
                                "audio_frame": pct([x for L in normal for x in L.lat_audio])},
        "errors": errors,
        "warnings": sorted({w for L in Ls for w in L.warnings})[:20],
        "listeners_detail": [{"idx": L.idx, "lang": L.lang, "audio": L.audio, "codec": L.codec, "src": L.src,
                              "slow": L.slow, "churn": L.churn, "finals": L.n_final, "partials": L.n_partial,
                              "frames": L.frames, "dropped": len(L.dropped), "complete": L.complete,
                              "end": L.close_info} for L in Ls],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://127.0.0.1:8080", help="server base URL (ws://host:port)")
    ap.add_argument("--listeners", type=int, default=50)
    ap.add_argument("--langs", default="all", help="'all' (11 channels) or a comma list; assigned round-robin")
    ap.add_argument("--audio-frac", type=float, default=0.7, help="fraction of listeners with audio on")
    ap.add_argument("--codecs", default="opus,ulaw,pcm", help="codecs rotated over the audio listeners")
    ap.add_argument("--src-frac", type=float, default=0.2, help="fraction asking for the English text too")
    ap.add_argument("--slow", type=int, default=0, help="listeners that read slowly (small receive buffer)")
    ap.add_argument("--slow-delay", type=float, default=0.25, help="seconds a slow listener sleeps per message")
    ap.add_argument("--slow-rcvbuf", type=int, default=4096)
    ap.add_argument("--churn", type=float, default=0.0, help="fraction of audio listeners toggling audio mid-run")
    ap.add_argument("--ramp", type=float, default=0.02, help="seconds between listener connects")
    ap.add_argument("--until-notice", action="store_true", help="stop at the session_end notice and check completeness")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--verify-opus", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = asyncio.run(main_async(a))
    t = res["totals"]
    print(json.dumps({"ok": res["ok"], "totals": t}, indent=1))
    for lang, d in res["per_channel"].items():
        print(f"{lang:9s} listeners={d['listeners']:2d} audio={d['audio_listeners']:2d} {d['codecs']} "
              f"finals={d['finals_rx']} partials={d['partials_rx']} frames={d['audio_frames_rx']} "
              f"audio_s={d['audio_s_rx']} gaps={d['fseq_gaps']}/{d['aseq_gaps']} dropped={d['dropped_frames']} "
              f"errors={d['errors']} complete={d['complete']}/{d['with_notice']}")
    for e in res["errors"][:20]:
        print("ERROR", e)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
        print("wrote", a.out)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
