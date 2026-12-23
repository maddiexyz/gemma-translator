"""Web-app fan-out (not the translation hub s2st/hub.py): channel state, WebSocket subscribers,
fan-out and slow-client protection.

Threading model
  * Everything that touches clients or channel state runs on the server's event-loop thread.
  * The publisher methods (publish_text / publish_en / publish_audio / publish_notice / set_live /
    set_stats) may be called from any thread. Expensive work (resampling, mu-law, Opus) runs in
    the calling thread; the finished payloads are handed to the loop with call_soon_threadsafe.
    Per channel, the order of publish calls is the order on the wire.

Fan-out ("raw" send mode, default)
  Each message is serialised and WebSocket-framed ONCE; the same bytes object is written to the
  transport of every subscriber (asyncio transport.write is a buffer append, no coroutine per
  listener). permessage-deflate is disabled on /ws/listen so no per-listener recompression.
  aiohttp's own writer is still used for ping/pong/close frames; all writes happen on the loop
  thread at whole-frame granularity, so frames never interleave.

Slow-client protection
  * listener sockets get TCP_NOTSENT_LOWAT (Linux) so unsent data cannot pile up in the kernel
    (where it can no longer be dropped) and the asyncio transport reports back-pressure early;
  * when a transport is above its high-water mark the client is "congested": new messages go to
    a per-client queue instead of the socket, where
      - a newer partial caption for the same (channel, segment) replaces the queued one in place,
      - finals and notices are always kept,
      - if more than audio_drop_s of audio is queued, the oldest audio frames are discarded down
        to audio_keep_s and a {"type":"drop"} notice listing the dropped seqs takes their place,
      - a client whose queue exceeds close_bytes / close_age_s, or whose socket makes no progress
        for stall_close_s, is disconnected (the page reconnects by itself);
  * a drain task per congested client waits for the transport to drain (asyncio flow control)
    and flushes the queue.
"""
import asyncio
import collections
import logging
import math
import os
import socket
import threading
import time

import numpy as np

from . import channels as C
from . import protocol as P
from .codecs import ChannelEncoder, load_opus, opus_version

log = logging.getLogger("s2st.server")

KIND_TEXT, KIND_AUDIO, KIND_CTRL = 0, 1, 2
_TCP_NOTSENT_LOWAT = getattr(socket, "TCP_NOTSENT_LOWAT", 25)


class Ring:
    """Bounded sample window with a percentile summary (only touched on the loop thread)."""

    __slots__ = ("d",)

    def __init__(self, n=512):
        self.d = collections.deque(maxlen=n)

    def add(self, v):
        if v is not None:
            self.d.append(float(v))

    def summary(self, scale=1.0, nd=1):
        if not self.d:
            return {"n": 0}
        a = sorted(self.d)
        n = len(a)

        def q(p):
            return round(a[min(n - 1, int(math.ceil(p * n)) - 1)] * scale, nd)

        return {"n": n, "p50": q(0.5), "p90": q(0.9), "max": round(a[-1] * scale, nd)}


class Msg:
    """One outgoing WebSocket message, shared by all its recipients."""

    __slots__ = ("kind", "opcode", "data", "size", "audio_s", "ch", "seq")

    def __init__(self, kind, opcode, data, audio_s=0.0, ch=-1, seq=0):
        self.kind, self.opcode, self.data = kind, opcode, data   # data: framed (raw) or payload
        self.size, self.audio_s, self.ch, self.seq = len(data), audio_s, ch, seq


class QItem:
    __slots__ = ("msg", "key", "t")

    def __init__(self, msg, key, t):
        self.msg, self.key, self.t = msg, key, t


class Client:
    __slots__ = ("id", "ws", "transport", "protocol", "peer", "ua", "t_connect", "ch", "audio",
                 "codec", "src", "queue", "q_bytes", "q_audio_s", "slots", "paused", "drain_task",
                 "writer_task", "wake", "closed", "close_reason", "sent_msgs", "sent_bytes",
                 "dropped_frames", "coalesced")

    def __init__(self, cid, ws, request):
        self.id, self.ws = cid, ws
        self.transport, self.protocol = request.transport, request.protocol
        self.peer = request.remote
        self.ua = (request.headers.get("User-Agent") or "")[:160]
        self.t_connect = time.time()
        self.ch, self.audio, self.codec, self.src = None, False, P.CODEC_PCM, False
        self.queue = collections.deque()
        self.q_bytes, self.q_audio_s = 0, 0.0
        self.slots = {}
        self.paused = False
        self.drain_task = self.writer_task = None
        self.wake = None
        self.closed, self.close_reason = False, None
        self.sent_msgs = self.sent_bytes = self.dropped_frames = self.coalesced = 0


class Channel:
    def __init__(self, idx, spec):
        self.idx, self.id = idx, spec[0]
        self.name, self.native = spec[1], spec[2]
        self.clients = set()
        self.audio = {P.CODEC_PCM: set(), P.CODEC_ULAW: set(), P.CODEC_OPUS: set()}
        self.tseq = self.fseq = self.aseq = 0
        self.next_seg = 0                   # where a seg_id=None partial is shown
        self.revs = collections.OrderedDict()
        self.history = collections.deque(maxlen=32)
        self.partial = None
        self.n_partials = self.n_finals = self.audio_frames = self.audio_calls = 0
        self.audio_s = 0.0
        self.bytes_out = 0
        self.lat_final = Ring()
        self.lat_audio_first = Ring()
        self.encode_ms = Ring()


def _ranges(seqs):
    out = []
    for s in seqs:
        if out and s == out[-1][1] + 1:
            out[-1][1] = s
        else:
            out.append([s, s])
    return out


class Hub:
    def __init__(self, cfg):
        self.cfg = cfg
        self.raw = cfg.send_mode == "raw"
        self.channels = [Channel(i, spec) for i, spec in enumerate(C.CHANNELS)]
        self.encoders = [ChannelEncoder(cfg.frame_ms, cfg.ulaw_rate, cfg.opus_bitrate, cfg.opus_complexity)
                         for _ in self.channels]
        want = [P.CODEC_IDS[c] for c in cfg.codec_list() if c in P.CODEC_IDS]
        if P.CODEC_OPUS in want and load_opus() is None:
            log.warning("libopus not found: Opus disabled (clients fall back to mu-law / PCM)")
            want.remove(P.CODEC_OPUS)
        self.codecs = want or [P.CODEC_PCM]
        self.clients = {}
        self.src_clients = set()
        self._next_id = 0
        self._codec_snap = [() for _ in self.channels]   # read by publisher threads
        self.demand = frozenset()                         # read by publisher threads
        self.on_demand_change = None
        self.live = False
        self.stats = None
        self.stats_t = 0.0
        self.t_start = time.time()
        self.loop = None
        self.loop_tid = None
        self.closes = collections.Counter()
        self.drop_frames = self.coalesced = self.n_connects = 0
        self.handoff = Ring()
        self.fanout = Ring()
        self._psutil = None
        try:
            import psutil
            self._psutil = psutil
            psutil.cpu_percent(percpu=True)
        except Exception:
            pass

    # ------------------------------------------------------------------ loop plumbing
    def attach(self, loop):
        self.loop = loop
        self.loop_tid = threading.get_ident()

    def _post(self, fn, *args):
        loop = self.loop
        if loop is None or loop.is_closed():
            return False
        if threading.get_ident() == self.loop_tid:
            fn(*args)
        else:
            try:
                loop.call_soon_threadsafe(fn, *args)
            except RuntimeError:       # loop closed during shutdown
                return False
        return True

    def _ch(self, lang):
        cid = C.resolve(lang)
        if cid is None:
            raise KeyError(f"unknown channel {lang!r}; use one of {C.IDS}")
        return C.INDEX[cid]

    def _mk(self, kind, opcode, parts, audio_s=0.0, ch=-1, seq=0):
        if self.raw:
            n = sum(len(p) for p in parts)
            data = b"".join((P.ws_header(opcode, n), *parts))
        else:
            data = b"".join(parts)
        return Msg(kind, opcode, data, audio_s, ch, seq)

    def _mk_json(self, obj, kind=KIND_CTRL, ch=-1):
        return self._mk(kind, P.OP_TEXT, (P.dumps(obj),), ch=ch)

    # ------------------------------------------------------------------ publisher API (any thread)
    def publish_text(self, lang, seg_id, text, final, t_src_end=None, t_emit=None, **extra):
        """seg_id None = "the segment being spoken that has no id yet" (the pipeline's English
        partials before the segmenter commits): shown as the next segment after the channel's
        last final, which is the id the pipeline's Segmenter assigns next (consecutive ids)."""
        ch = self._ch(lang)
        t_emit = time.time() if t_emit is None else float(t_emit)
        return self._post(self._dispatch_text, ch, None if seg_id is None else int(seg_id),
                          "" if text is None else str(text), bool(final),
                          None if t_src_end is None else float(t_src_end), t_emit,
                          extra or None, time.perf_counter())

    def publish_audio(self, lang, seg_id, pcm16, sample_rate, t_src_end=None, last=False, t_emit=None):
        """An empty chunk (b"", any sample_rate, e.g. 0) with last=True only ends the segment."""
        ch = self._ch(lang)
        if isinstance(pcm16, np.ndarray):
            x = pcm16
            if x.dtype.kind == "f":
                x = np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)
            elif x.dtype != np.int16:
                x = x.astype(np.int16)
            x = np.ascontiguousarray(x.reshape(-1))
        else:
            b = memoryview(pcm16).cast("B") if pcm16 is not None else memoryview(b"")
            x = np.frombuffer(b[: len(b) // 2 * 2], dtype="<i2")
        sr = int(sample_rate or 0)
        if len(x) and sr <= 0:
            raise ValueError("publish_audio: sample_rate must be > 0 for non-empty audio")
        t_emit = time.time() if t_emit is None else float(t_emit)
        t_src = None if t_src_end is None else float(t_src_end)
        enc = self.encoders[ch]
        codecs = self._codec_snap[ch]
        with enc.lock:                      # encode + hand-off atomically: keeps Opus order
            seg = enc.last_seg if seg_id is None else int(seg_id)
            if seg is None:
                seg = 0
            first = enc.last_seg != seg
            enc.last_seg = seg
            dt = None
            if not len(x):
                n_frames, out = enc.empty(codecs, sr)
            elif codecs:
                t0 = time.perf_counter()
                n_frames, out = enc.encode(x, sr, codecs)
                dt = time.perf_counter() - t0
            else:
                n_frames, out = enc.n_frames(len(x), sr), {}
            return self._post(self._dispatch_audio, ch, seg, n_frames, out, first, bool(last), t_src,
                              t_emit, len(x) / sr if sr else 0.0, dt, time.perf_counter())

    def publish_notice(self, code, text=None, langs=None, **extra):
        idx = None if langs is None else [self._ch(x) for x in langs]
        return self._post(self._dispatch_notice, str(code), text, idx, extra or None)

    def set_live(self, on):
        return self._post(self._dispatch_live, bool(on))

    def set_stats(self, stats):
        self.stats, self.stats_t = stats, time.time()

    def audio_demand(self):
        return self.demand

    def listener_counts(self):
        return {ch.id: len(ch.clients) for ch in self.channels}

    # ------------------------------------------------------------------ dispatch (loop thread)
    def _dispatch_text(self, ci, seg, text, final, t_src_end, t_emit, extra, t_post):
        self.handoff.add(time.perf_counter() - t_post)
        ch = self.channels[ci]
        if seg is None:
            seg = ch.next_seg
        ch.tseq += 1
        rev = ch.revs.pop(seg, 0) + 1
        ch.revs[seg] = rev
        if len(ch.revs) > 256:
            ch.revs.popitem(last=False)
        ev = {"type": "text", "lang": ch.id, "seg": seg, "rev": rev, "final": final, "text": text,
              "seq": ch.tseq, "t_src_end": t_src_end, "t_emit": t_emit}
        if extra:
            for k, v in extra.items():
                if k not in ev:
                    ev[k] = v
        if final:
            ch.fseq += 1
            ev["fseq"] = ch.fseq
            ch.n_finals += 1
            ch.next_seg = max(ch.next_seg, seg + 1)
            ch.history.append(ev)
            if ch.partial is not None and ch.partial["seg"] <= seg:
                ch.partial = None
            if t_src_end:
                ch.lat_final.add(t_emit - t_src_end)
            key = None
        else:
            ch.n_partials += 1
            ch.partial = ev
            key = (ci, seg)
        msg = self._mk_json(ev, KIND_TEXT, ci)
        t0 = time.perf_counter()
        for c in tuple(ch.clients):
            self._send(c, msg, key)
        if ci == 0 and self.src_clients:
            for c in tuple(self.src_clients):
                self._send(c, msg, key)
        self.fanout.add(time.perf_counter() - t0)

    def _dispatch_audio(self, ci, seg, n_frames, out, first, last, t_src_end, t_emit, dur, enc_dt, t_post):
        self.handoff.add(time.perf_counter() - t_post)
        ch = self.channels[ci]
        base = ch.aseq + 1
        ch.aseq += n_frames
        ch.audio_frames += n_frames
        ch.audio_calls += 1
        ch.audio_s += dur
        if first and t_src_end:
            ch.lat_audio_first.add(t_emit - t_src_end)
        if enc_dt is not None:
            ch.encode_ms.add(enc_dt * 1000.0)
        t0 = time.perf_counter()
        for codec, (rate, frames) in out.items():
            subs = ch.audio.get(codec)
            if not subs:
                continue
            msgs = []
            for k, (ns, data, npk) in enumerate(frames):
                flags = (P.FLAG_FIRST if (first and k == 0) else 0) | \
                        (P.FLAG_LAST if (last and k == n_frames - 1) else 0)
                hdr = P.pack_audio(codec, flags, ci, npk, seg, base + k, rate, ns, t_src_end, t_emit)
                msgs.append(self._mk(KIND_AUDIO, P.OP_BINARY, (hdr, data), ns / rate if rate else 0.0,
                                     ci, base + k))
            for c in tuple(subs):
                for m in msgs:
                    self._send(c, m)
        self.fanout.add(time.perf_counter() - t0)

    def _dispatch_notice(self, code, text, idx, extra):
        for ch in (self.channels if idx is None else [self.channels[i] for i in idx]):
            ev = {"type": "notice", "code": code, "text": text, "lang": ch.id,
                  "seq": {"text": ch.tseq, "fseq": ch.fseq, "aseq": ch.aseq}}
            if extra:
                ev.update({k: v for k, v in extra.items() if k not in ev})
            msg = self._mk_json(ev, KIND_CTRL, ch.idx)
            for c in tuple(ch.clients):
                self._send(c, msg)

    def _dispatch_live(self, on):
        if on == self.live:
            return
        self.live = on
        msg = self._mk_json({"type": "live", "on": on})
        for c in tuple(self.clients.values()):
            self._send(c, msg)

    # ------------------------------------------------------------------ sending (loop thread)
    def _send(self, c, msg, key=None):
        if c.closed:
            return
        if not self.raw:
            self._enqueue(c, msg, key)
            if c.wake is not None:
                c.wake.set()
            return
        if c.paused or c.queue:
            self._enqueue(c, msg, key)
            return
        tr = c.transport
        if tr is None or tr.is_closing() or c.ws.closed:
            self._kill(c, "gone")
            return
        tr.write(msg.data)
        c.sent_msgs += 1
        c.sent_bytes += msg.size
        if msg.ch >= 0:
            self.channels[msg.ch].bytes_out += msg.size
        if c.protocol.writing_paused:         # transport went above its high-water mark
            c.paused = True
            if c.drain_task is None:
                c.drain_task = asyncio.ensure_future(self._drain(c))

    def _enqueue(self, c, msg, key):
        now = time.monotonic()
        if key is not None:
            old = c.slots.get(key)
            if old is not None:               # latest-wins: replace the queued partial in place
                c.q_bytes += msg.size - old.msg.size
                old.msg = msg
                c.coalesced += 1
                self.coalesced += 1
                return
        it = QItem(msg, key, now)
        c.queue.append(it)
        c.q_bytes += msg.size
        c.q_audio_s += msg.audio_s
        if key is not None:
            c.slots[key] = it
        if c.q_audio_s > self.cfg.audio_drop_s:
            self._drop_audio(c)
        if c.q_bytes > self.cfg.close_bytes or (c.queue and now - c.queue[0].t > self.cfg.close_age_s):
            self._kill(c, "too_slow", abort=True)

    def _drop_audio(self, c):
        keep, dropped, pos = [], [], None
        for it in c.queue:
            m = it.msg
            if m.kind == KIND_AUDIO and c.q_audio_s > self.cfg.audio_keep_s:
                c.q_audio_s -= m.audio_s
                c.q_bytes -= m.size
                dropped.append(m)
                if pos is None:
                    pos = len(keep)
                continue
            keep.append(it)
        if not dropped:
            return
        ch = self.channels[dropped[0].ch]
        note = self._mk_json({"type": "drop", "lang": ch.id, "ranges": _ranges([m.seq for m in dropped]),
                              "frames": len(dropped), "audio_s": round(sum(m.audio_s for m in dropped), 3)})
        keep.insert(pos, QItem(note, None, time.monotonic()))
        c.q_bytes += note.size
        c.queue = collections.deque(keep)
        c.dropped_frames += len(dropped)
        self.drop_frames += len(dropped)

    def _pop(self, c):
        it = c.queue.popleft()
        m = it.msg
        c.q_bytes -= m.size
        c.q_audio_s -= m.audio_s
        if it.key is not None and c.slots.get(it.key) is it:
            del c.slots[it.key]
        return m

    async def _drain(self, c):
        """Raw mode: wait for the transport to drain, then flush the client's queue."""
        try:
            while not c.closed:
                if c.protocol.writing_paused:
                    try:
                        await asyncio.wait_for(c.protocol._drain_helper(), self.cfg.stall_close_s)
                    except asyncio.TimeoutError:
                        self._kill(c, "stalled", abort=True)
                        return
                    except (ConnectionError, RuntimeError):
                        self._kill(c, "gone")
                        return
                    continue
                tr = c.transport
                while c.queue and not c.protocol.writing_paused:
                    if tr is None or tr.is_closing() or c.ws.closed:
                        self._kill(c, "gone")
                        return
                    m = self._pop(c)
                    tr.write(m.data)
                    c.sent_msgs += 1
                    c.sent_bytes += m.size
                    if m.ch >= 0:
                        self.channels[m.ch].bytes_out += m.size
                if not c.queue and not c.protocol.writing_paused:
                    c.paused = False
                    return
        finally:
            c.drain_task = None

    async def _writer(self, c):
        """aiohttp send mode: one writer task per client using the public send API."""
        try:
            while not c.closed:
                if not c.queue:
                    c.wake.clear()
                    await c.wake.wait()
                    continue
                m = self._pop(c)
                if m.opcode == P.OP_TEXT:
                    await c.ws.send_str(m.data.decode("utf-8"))
                else:
                    await c.ws.send_bytes(m.data)
                c.sent_msgs += 1
                c.sent_bytes += m.size
                if m.ch >= 0:
                    self.channels[m.ch].bytes_out += m.size
        except asyncio.CancelledError:
            raise
        except Exception:
            self._kill(c, "gone")

    def _kill(self, c, reason, abort=False, code=4008):
        if c.closed:
            return
        c.closed, c.close_reason = True, reason
        self.closes[reason] += 1
        self._detach(c)
        c.queue.clear()
        c.slots.clear()
        for t in (c.drain_task, c.writer_task):
            if t is not None and t is not asyncio.current_task():
                t.cancel()
        if reason != "gone":
            log.info("listener %d (%s) disconnected: %s", c.id, c.peer, reason)
        if abort:
            if c.transport is not None:
                c.transport.abort()           # a stalled peer cannot receive a close frame anyway
        else:
            asyncio.ensure_future(self._close_ws(c.ws, code, reason))

    @staticmethod
    async def _close_ws(ws, code, reason):
        try:
            await ws.close(code=code, message=reason.encode()[:120])
        except Exception:
            pass

    # ------------------------------------------------------------------ subscriptions (loop thread)
    def pick_codec(self, pref):
        names = [p.strip().lower() for p in (pref or "").split(",") if p.strip()]
        for n in names:
            cid = P.CODEC_IDS.get(n)
            if cid in self.codecs:
                return cid
        return P.CODEC_PCM if P.CODEC_PCM in self.codecs else self.codecs[0]

    def add_client(self, ws, request, lang, audio, codec, src):
        self._next_id += 1
        self.n_connects += 1
        c = Client(self._next_id, ws, request)
        self.clients[c.id] = c
        if self.raw:
            tr = c.transport
            try:
                tr.set_write_buffer_limits(high=self.cfg.high_water, low=self.cfg.low_water)
            except Exception:
                pass
            sock = tr.get_extra_info("socket") if tr is not None else None
            if sock is not None and self.cfg.notsent_lowat and hasattr(socket, "IPPROTO_TCP"):
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, _TCP_NOTSENT_LOWAT, self.cfg.notsent_lowat)
                except OSError:
                    pass
        else:
            c.wake = asyncio.Event()
            c.writer_task = asyncio.ensure_future(self._writer(c))
        self._subscribe(c, C.INDEX[lang], audio, codec, src)
        return c

    def remove_client(self, c):
        if not c.closed:
            c.closed, c.close_reason = True, "disconnect"
            self.closes["disconnect"] += 1
            self._detach(c)
            for t in (c.drain_task, c.writer_task):
                if t is not None:
                    t.cancel()

    def _detach(self, c):
        self.clients.pop(c.id, None)
        self.src_clients.discard(c)
        ch = c.ch
        if ch is not None:
            ch.clients.discard(c)
            for s in ch.audio.values():
                s.discard(c)
            self._update_demand(ch)

    def _subscribe(self, c, ci, audio, codec, src):
        ch = self.channels[ci]
        c.ch, c.audio, c.codec, c.src = ch, bool(audio), codec, bool(src) and ci != 0
        ch.clients.add(c)
        if c.audio:
            ch.audio[codec].add(c)
        if c.src:
            self.src_clients.add(c)
        self._update_demand(ch)
        hello = {"type": "hello", "v": P.VERSION, "client_id": c.id, "lang": ch.id, "audio": c.audio,
                 "codec": P.CODEC_NAMES[c.codec], "codecs": [P.CODEC_NAMES[x] for x in self.codecs],
                 "src": c.src, "frame_ms": self.cfg.frame_ms, "jitter_ms": self.cfg.client_jitter_ms,
                 "t_server": time.time(), "live": self.live, "name": self.cfg.name,
                 "channels": C.info(), "seq": {"text": ch.tseq, "fseq": ch.fseq, "aseq": ch.aseq}}
        self._send(c, self._mk_json(hello))
        n = self.cfg.history
        hist = {"type": "history", "lang": ch.id, "items": list(ch.history)[-n:] if n else [],
                "partial": ch.partial}
        if c.src:
            en = self.channels[0]
            hist["en"] = {"items": list(en.history)[-n:] if n else [], "partial": en.partial}
        self._send(c, self._mk_json(hist))

    def _unsubscribe(self, c):
        ch = c.ch
        if ch is None:
            return
        ch.clients.discard(c)
        for s in ch.audio.values():
            s.discard(c)
        self.src_clients.discard(c)
        self._update_demand(ch)
        # queued partial slots of the old channel can stay: they are delivered as ordinary items
        c.ch = None

    def _update_demand(self, ch):
        self._codec_snap[ch.idx] = tuple(k for k, s in ch.audio.items() if s)
        d = frozenset(x.id for x in self.channels if any(x.audio.values()))
        if d != self.demand:
            self.demand = d
            cb = self.on_demand_change
            if cb is not None:
                try:
                    cb(d)
                except Exception:
                    log.exception("on_demand_change callback failed")

    def handle_control(self, c, obj):
        t = obj.get("type")
        if t == "ping":
            self._send(c, self._mk_json({"type": "pong", "t": obj.get("t"), "ts": time.time()}))
        elif t == "set":
            lang = C.resolve(obj["lang"]) if obj.get("lang") is not None else c.ch.id
            if lang is None:
                self._send(c, self._mk_json({"type": "error", "code": "bad_lang",
                                              "message": f"unknown channel {obj.get('lang')!r}"}))
                return
            audio = bool(obj["audio"]) if "audio" in obj else c.audio
            codec = self.pick_codec(obj["codec"]) if obj.get("codec") else c.codec
            src = bool(obj["src"]) if "src" in obj else c.src
            if lang != c.ch.id or src != c.src:
                self._unsubscribe(c)
                self._subscribe(c, C.INDEX[lang], audio, codec, src)
            elif audio != c.audio or codec != c.codec:
                ch = c.ch
                for s in ch.audio.values():
                    s.discard(c)
                c.audio, c.codec = audio, codec
                if audio:
                    ch.audio[codec].add(c)
                self._update_demand(ch)
                self._send(c, self._mk_json({"type": "audio", "on": audio, "codec": P.CODEC_NAMES[codec]}))

    # ------------------------------------------------------------------ status (loop thread)
    def status(self, clients=False):
        now = time.time()
        chans = []
        for ch in self.channels:
            chans.append({
                "id": ch.id, "name": ch.name, "native": ch.native, "listeners": len(ch.clients),
                "audio": {P.CODEC_NAMES[k]: len(s) for k, s in ch.audio.items()},
                "src_listeners": sum(1 for c in self.src_clients if c.ch is ch),
                "finals": ch.n_finals, "partials": ch.n_partials, "audio_frames": ch.audio_frames,
                "audio_chunks": ch.audio_calls, "audio_s": round(ch.audio_s, 2), "bytes_out": ch.bytes_out,
                "seq": {"text": ch.tseq, "fseq": ch.fseq, "aseq": ch.aseq},
                "latency_final_ms": ch.lat_final.summary(1000.0, 0),
                "latency_audio_first_ms": ch.lat_audio_first.summary(1000.0, 0),
                "encode_ms": ch.encode_ms.summary(1.0, 2),
            })
        congested = sum(1 for c in self.clients.values() if c.paused or c.queue)
        out = {
            "server": {
                "name": self.cfg.name, "protocol": P.VERSION, "uptime_s": round(now - self.t_start, 1),
                "t_server": now, "send_mode": self.cfg.send_mode,
                "codecs": [P.CODEC_NAMES[x] for x in self.codecs], "opus": opus_version(),
                "frame_ms": self.cfg.frame_ms, "clients": len(self.clients), "connects": self.n_connects,
                "congested": congested, "closes": dict(self.closes), "dropped_audio_frames": self.drop_frames,
                "coalesced_partials": self.coalesced, "live": self.live,
                "handoff_ms": self.handoff.summary(1000.0, 2), "fanout_ms": self.fanout.summary(1000.0, 3),
                "pid": os.getpid(),
            },
            "audio_demand": sorted(self.demand),
            "channels": chans,
            "pipeline": self.stats,
            "pipeline_age_s": round(now - self.stats_t, 1) if self.stats_t else None,
            "system": self._system(),
        }
        if clients:
            out["clients"] = [{"id": c.id, "lang": c.ch.id if c.ch else None, "audio": c.audio,
                               "codec": P.CODEC_NAMES[c.codec], "src": c.src, "peer": c.peer, "ua": c.ua,
                               "age_s": round(now - c.t_connect, 1), "sent_msgs": c.sent_msgs,
                               "sent_bytes": c.sent_bytes, "queued_bytes": c.q_bytes,
                               "queued_audio_s": round(c.q_audio_s, 2), "dropped_frames": c.dropped_frames,
                               "coalesced": c.coalesced, "congested": bool(c.paused or c.queue)}
                              for c in self.clients.values()]
        return out

    def _system(self):
        s = {}
        try:
            s["loadavg"] = [round(x, 2) for x in os.getloadavg()]
        except (OSError, AttributeError):
            pass
        try:
            with open("/sys/class/thermal/thermal_zone0/temp") as f:
                s["temp_c"] = round(int(f.read().strip()) / 1000.0, 1)
        except (OSError, ValueError):
            pass
        if self._psutil is not None:
            try:
                s["cpu_percent"] = self._psutil.cpu_percent(percpu=True)
                s["rss_mb"] = round(self._psutil.Process().memory_info().rss / 2**20, 1)
                s["mem_available_mb"] = round(self._psutil.virtual_memory().available / 2**20, 1)
            except Exception:
                pass
        return s
