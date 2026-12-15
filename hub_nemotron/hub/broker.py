"""Output broker: one asyncio process for all channels.

Workers connect on a unix socket and stream S/A/E frames. Each channel is
played out at 1x real time: audio is cut into 100 ms pieces and each piece is
sent to every listener HUB_LEAD_S (default 0.1 s) before its playout time.
A channel's port opens only after its worker reported ready.

Listener protocol (TCP, server -> client only; frame = 1 byte type +
4 byte big-endian length + payload):
  H {"channel", "sample_rate", "format": "s16le", "channels": 1}   on connect
  S {segment header, see README}                                   segment start
  A <s16le mono PCM, ~100 ms>                                      audio
  E {"id", "skipped", "audio_s", "t_tts_end", "t_broker_last_sent"} segment end
Skipped segments (lateness policy) arrive as S with "skipped": true and E,
with no A frames in between: the text is delivered, the speech is not.
A new listener starts at the next S. Timestamps: Unix epoch seconds,
container clock.
"""

import asyncio
import json
import os
import time

from hub.common import BROKER_SOCK, HDR, JsonLog, env_f, frame, pin, say

LEAD_S = env_f("HUB_LEAD_S", 0.1)
PIECE_S = 0.1
MAX_BUF = 4 << 20  # drop a listener whose unsent buffer exceeds 4 MB


class Listener:
    def __init__(self, writer):
        self.w = writer
        self.synced = False


class Channel:
    def __init__(self, name, sr, port):
        self.name, self.sr, self.port = name, sr, port
        self.q = asyncio.Queue()
        self.listeners = set()
        self.play_t = 0.0
        self.log = JsonLog(f"broker-{name}.jsonl")

    def send(self, data, kind):
        dead = []
        for L in self.listeners:
            if kind == "S":
                L.synced = True
            if not L.synced:
                continue
            if L.w.transport.get_write_buffer_size() > MAX_BUF:
                dead.append(L)
                continue
            L.w.write(data)
        for L in dead:
            self.listeners.discard(L)
            L.w.close()
            say("broker", f"{self.name}: dropped a slow listener")

    def _send_header(self, hdr):
        t = time.time()
        hdr["t_broker_first_sent"] = t
        hdr["listeners"] = len(self.listeners)
        self.send(frame("S", hdr), "S")
        lag = t - hdr["t_src_end"]
        stages = (f"asr {hdr['t_release'] - hdr['t_src_end']:.2f}s, "
                  f"queue {hdr['t_mt_start'] - hdr['t_worker_recv']:.2f}s, "
                  f"mt {hdr['t_mt_end'] - hdr['t_mt_start']:.2f}s")
        if hdr.get("skipped"):
            say("broker", f"{self.name} {hdr['id']} text only (speech skipped), {lag:.2f}s after speech")
        else:
            stages += (f", tts-first {hdr['t_tts_first'] - hdr['t_mt_end']:.2f}s, "
                       f"playout-wait {t - hdr['t_tts_first']:.2f}s")
            say("broker", f"{self.name} {hdr['id']} first audio out {lag:.2f}s after speech "
                          f"({stages}) -> {len(self.listeners)} listener(s)")
        self.log.write(event="segment", id=hdr["id"], skipped=bool(hdr.get("skipped")),
                       lag_s=lag, listeners=len(self.listeners))

    async def pace(self):
        bps = self.sr * 2
        piece = int(PIECE_S * self.sr) * 2
        hdr = None
        while True:
            kind, body = await self.q.get()
            if kind == "S":
                hdr = body
                continue
            if kind == "E":
                if hdr is not None:      # no audio: skipped or empty
                    self._send_header(hdr)
                    hdr = None
                body["t_broker_last_sent"] = time.time()
                self.send(frame("E", body), "E")
                continue
            for i in range(0, len(body), piece):
                p = body[i:i + piece]
                now = time.time()
                start = max(now, self.play_t)
                wait = start - LEAD_S - now
                if wait > 0:
                    await asyncio.sleep(wait)
                if hdr is not None:
                    self._send_header(hdr)
                    hdr = None
                self.send(frame("A", p), "A")
                self.play_t = start + len(p) / bps

    async def on_listener(self, reader, writer):
        L = Listener(writer)
        writer.write(frame("H", {"channel": self.name, "sample_rate": self.sr,
                                 "format": "s16le", "channels": 1}))
        self.listeners.add(L)
        try:
            while await reader.read(4096):
                pass
        except (ConnectionError, OSError):
            pass
        finally:
            self.listeners.discard(L)
            writer.close()


class Broker:
    def __init__(self):
        self.cpus = pin("HUB_BROKER_CPUS", "4,6")
        self.channels = {}

    async def on_worker(self, reader, writer):
        ch = None
        while True:
            try:
                kind, n = HDR.unpack(await reader.readexactly(HDR.size))
                body = await reader.readexactly(n) if n else b""
            except (asyncio.IncompleteReadError, ConnectionError):
                say("broker", f"worker {ch.name if ch else '?'} disconnected")
                return
            kind = kind.decode()
            if kind in "RSE":
                body = json.loads(body)
            if kind == "R":
                ch = self.channels.get(body["channel"])
                if ch is None:
                    ch = Channel(body["channel"], body["sample_rate"], body.get("port"))
                    self.channels[ch.name] = ch
                    asyncio.create_task(ch.pace())
                    if ch.port:
                        await asyncio.start_server(ch.on_listener, "0.0.0.0", ch.port)
                    say("broker", f"READY: channel {ch.name} ({body['lang']}, {ch.sr} Hz) on :{ch.port}")
                continue
            ch.q.put_nowait((kind, body))

    async def main(self):
        if os.path.exists(BROKER_SOCK):
            os.unlink(BROKER_SOCK)
        srv = await asyncio.start_unix_server(self.on_worker, BROKER_SOCK)
        say("broker", f"waiting for workers, cpus={self.cpus}")
        async with srv:
            await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(Broker().main())
