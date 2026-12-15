"""Listen to a hub output channel: play it, save it to a WAV, or both.

  python listen.py --port 9002                    # French: play (needs: pip install sounddevice numpy)
  python listen.py --port 9003 --out de.wav       # German: save to WAV (standard library only)
  python listen.py --port 9002 --out fr.wav --play

Prints one line per segment: English source, translation, and how late it
arrived. Lateness = arrival time - t_src_end (container clock). It is exact
only if this machine's clock matches the container's; on Docker Desktop the
VM clock follows the host closely, but treat small values as approximate.
Segments the hub decided not to speak (lateness policy) are printed as TEXT ONLY.

Output protocol (see README): frames of 1 byte type + 4 byte big-endian
length + payload. H hello (JSON, sample_rate), S segment start (JSON),
A s16le mono PCM, E segment end (JSON).
"""

import argparse
import json
import queue
import socket
import struct
import sys
import time
import wave

HDR = struct.Struct(">cI")


def recv_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        b = s.recv(n - len(buf))
        if not b:
            raise EOFError
        buf += b
    return bytes(buf)


class Player:
    """Plays PCM through sounddevice with a small jitter buffer."""

    def __init__(self, sr, prebuffer_s):
        import numpy as np
        import sounddevice as sd
        self.np = np
        self.q = queue.Queue()
        self.buf = np.zeros(0, np.int16)
        self.started = False
        self.pre = int(prebuffer_s * sr)
        self.stream = sd.OutputStream(samplerate=sr, channels=1, dtype="int16", callback=self._cb)
        self.stream.start()

    def _cb(self, out, frames, t, status):
        np = self.np
        while not self.q.empty():
            self.buf = np.concatenate([self.buf, self.q.get_nowait()])
        if not self.started:
            if len(self.buf) < self.pre:
                out[:] = 0
                return
            self.started = True
        n = min(frames, len(self.buf))
        out[:n, 0] = self.buf[:n]
        out[n:] = 0
        self.buf = self.buf[n:]
        if n < frames:
            self.started = False  # underrun: re-buffer

    def feed(self, pcm):
        self.q.put(self.np.frombuffer(pcm, "<i2").copy())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9002, help="9002 French, 9003 German")
    ap.add_argument("--out", help="save the received audio to this WAV file")
    ap.add_argument("--play", action="store_true", help="play (default when --out is not given)")
    ap.add_argument("--prebuffer", type=float, default=0.3, help="seconds buffered before playback")
    a = ap.parse_args()
    play = a.play or not a.out

    s = socket.create_connection((a.host, a.port))
    wav = player = None
    sr = None
    n_seg = n_skip = 0
    try:
        while True:
            kind, n = HDR.unpack(recv_exact(s, HDR.size))
            body = recv_exact(s, n) if n else b""
            kind = kind.decode()
            now = time.time()
            if kind == "H":
                h = json.loads(body)
                sr = h["sample_rate"]
                print(f"connected to channel {h['channel']} ({sr} Hz {h['format']}); waiting for the next segment",
                      file=sys.stderr)
                if a.out:
                    wav = wave.open(a.out, "wb")
                    wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(sr)
                if play:
                    try:
                        player = Player(sr, a.prebuffer)
                    except ImportError:
                        sys.exit("playback needs: pip install sounddevice numpy (or use --out)")
            elif kind == "S":
                m = json.loads(body)
                n_seg += 1
                late = now - m["t_src_end"]
                if m.get("skipped"):
                    n_skip += 1
                    print(f"[{m['id']}] TEXT ONLY ({late:.1f}s late, speech skipped)\n"
                          f"    EN: {m['src_text']}\n    {m['channel'].upper()}: {m['text']}")
                else:
                    print(f"[{m['id']}] {late:.1f}s after the speaker\n"
                          f"    EN: {m['src_text']}\n    {m['channel'].upper()}: {m['text']}")
            elif kind == "A":
                if wav:
                    wav.writeframes(body)
                if player:
                    player.feed(body)
    except (EOFError, KeyboardInterrupt, ConnectionError):
        pass
    finally:
        s.close()
        if wav:
            wav.close()
            print(f"saved {a.out}", file=sys.stderr)
        print(f"{n_seg} segments, {n_skip} text-only", file=sys.stderr)


if __name__ == "__main__":
    main()
