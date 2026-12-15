"""Shared helpers: framing, CPU pinning, config, logging.

Frame format (internal unix sockets and the :9002/:9003 output ports):
    1 byte type (ASCII) | 4 bytes big-endian payload length | payload
Types: H hello (JSON), S sentence start (JSON), A audio (s16le PCM),
       E sentence end (JSON), G segment from ASR (JSON), R worker ready (JSON)
"""

import json
import os
import socket
import struct
import sys
import threading
import time

HDR = struct.Struct(">cI")
RUN_DIR = os.environ.get("HUB_RUN", "/run/hub")
LOG_DIR = os.environ.get("HUB_LOGS", "/logs")
MODELS = os.environ.get("HUB_MODELS", "/models")
BROKER_SOCK = os.path.join(RUN_DIR, "broker.sock")
JSON_KINDS = "HSEGR"


def env_f(name, default):
    return float(os.environ.get(name, default))


def env_i(name, default):
    return int(os.environ.get(name, default))


def env_b(name, default):
    return os.environ.get(name, str(int(default))).strip().lower() in ("1", "true", "yes", "on")


def channels():
    """HUB_CHANNELS='fr:fr,de:de' -> [(channel, lang)]; the ASR fans out to all."""
    spec = os.environ.get("HUB_CHANNELS", "fr:fr,de:de")
    return [tuple(c.split(":")) for c in spec.split(",") if c]


def ports():
    """HUB_PORTS='fr=9002,de=9003' -> {channel: port}."""
    spec = os.environ.get("HUB_PORTS", "fr=9002,de=9003")
    return {k: int(v) for k, v in (p.split("=") for p in spec.split(",") if p)}


def worker_sock(channel):
    return os.path.join(RUN_DIR, f"worker-{channel}.sock")


def pin(env_name, default):
    """Pin this process to the CPUs listed in $env_name (e.g. '0,2')."""
    cpus = {int(c) for c in os.environ.get(env_name, default).split(",") if c.strip() != ""}
    allowed = os.sched_getaffinity(0)
    use = cpus & allowed
    if not use:
        raise SystemExit(f"{env_name}={sorted(cpus)} is not inside the container's CPU set "
                         f"{sorted(allowed)}; check --cpuset-cpus and the HUB_*_CPUS settings")
    os.sched_setaffinity(0, use)
    return sorted(use)


def frame(kind, payload):
    if isinstance(payload, (dict, list)):
        payload = json.dumps(payload, ensure_ascii=False).encode()
    return HDR.pack(kind.encode(), len(payload)) + payload


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        b = sock.recv(n - len(buf))
        if not b:
            return None
        buf += b
    return bytes(buf)


def recv_frame(sock):
    h = recv_exact(sock, HDR.size)
    if h is None:
        return None, None
    kind, n = HDR.unpack(h)
    body = recv_exact(sock, n) if n else b""
    if body is None:
        return None, None
    kind = kind.decode()
    return kind, (json.loads(body) if kind in JSON_KINDS else body)


def connect_unix(path, what, timeout_s=900):
    """Connect to a unix socket, retrying while the other process starts."""
    t0 = time.time()
    while True:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(path)
            return s
        except OSError:
            s.close()
            if time.time() - t0 > timeout_s:
                raise SystemExit(f"gave up waiting for {what} at {path}")
            time.sleep(0.1)


class JsonLog:
    """Append-only JSONL log in $HUB_LOGS (thread-safe)."""

    def __init__(self, name):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.f = open(os.path.join(LOG_DIR, name), "a", buffering=1, encoding="utf-8")
        self.lock = threading.Lock()

    def write(self, **rec):
        rec.setdefault("t", time.time())
        line = json.dumps(rec, ensure_ascii=False)
        with self.lock:
            self.f.write(line + "\n")


def say(proc, msg):
    """Readable live log line on the container output."""
    print(f"{time.strftime('%H:%M:%S')} [{proc:>6}] {msg}", file=sys.stdout, flush=True)
