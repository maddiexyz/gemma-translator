"""Stream a WAV file or the microphone to the hub's :9001 at real-time pace.

  python send_audio.py talk.wav                 # WAV file (any rate/channels if numpy is installed)
  python send_audio.py --mic                    # default microphone (needs: pip install sounddevice numpy)
  python send_audio.py talk.wav --host 192.168.1.20 --chunk-ms 20

Protocol: one TCP connection, raw little-endian signed 16-bit PCM, 16 kHz,
mono, no header. Closing the connection ends the session (the hub flushes the
last words). WAVs that are already 16 kHz mono 16-bit need only the standard
library; anything else is converted with numpy (downmix + linear resampling).
"""

import argparse
import socket
import sys
import time
import wave

SR = 16000


def load_wav(path):
    with wave.open(path) as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if (sr, ch, sw) == (SR, 1, 2):
        return raw
    try:
        import numpy as np
    except ImportError:
        sys.exit(f"{path} is {sr} Hz, {ch} ch, {8*sw}-bit; install numpy to convert, "
                 "or convert it to 16 kHz mono 16-bit first")
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2**31
    elif sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    else:
        sys.exit(f"unsupported sample width {sw}")
    x = x.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        t = np.arange(int(len(x) * SR / sr)) * (sr / SR)
        x = np.interp(t, np.arange(len(x)), x)
    print(f"converted {sr} Hz {ch} ch -> 16 kHz mono", file=sys.stderr)
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def send_file(sock, pcm, chunk_ms):
    step = SR * chunk_ms // 1000 * 2
    t0 = time.monotonic()
    for i, off in enumerate(range(0, len(pcm), step)):
        d = t0 + i * chunk_ms / 1000 - time.monotonic()
        if d > 0:
            time.sleep(d)
        sock.sendall(pcm[off:off + step])
    print(f"sent {len(pcm)/2/SR:.1f} s", file=sys.stderr)


def send_mic(sock, chunk_ms, device):
    try:
        import sounddevice as sd
    except ImportError:
        sys.exit("--mic needs: pip install sounddevice numpy")
    print("streaming microphone, Ctrl+C to stop", file=sys.stderr)
    with sd.RawInputStream(samplerate=SR, channels=1, dtype="int16", device=device,
                           blocksize=SR * chunk_ms // 1000) as s:
        try:
            while True:
                data, overflow = s.read(SR * chunk_ms // 1000)
                if overflow:
                    print("input overflow", file=sys.stderr)
                sock.sendall(bytes(data))
        except KeyboardInterrupt:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", nargs="?")
    ap.add_argument("--mic", action="store_true")
    ap.add_argument("--device", default=None, help="sounddevice input device (name or index)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument("--chunk-ms", type=int, default=20)
    a = ap.parse_args()
    if not a.mic and not a.wav:
        ap.error("give a WAV file or --mic")
    sock = socket.create_connection((a.host, a.port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        if a.mic:
            send_mic(sock, a.chunk_ms, a.device)
        else:
            send_file(sock, load_wav(a.wav), a.chunk_ms)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
