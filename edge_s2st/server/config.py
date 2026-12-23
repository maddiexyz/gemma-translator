"""Server configuration: a dataclass, filled from defaults < environment (S2ST_<FIELD>) < CLI flags."""
import argparse
import dataclasses
import os
from dataclasses import dataclass

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8080                    # demo: hub 8080, nodes 8081+ (sim/run_demo.sh); the legacy
                                        # single-box s2st.service used 80 (CAP_NET_BIND_SERVICE)
    name: str = "Live translation"
    static_dir: str = STATIC_DIR
    # audio on the wire
    codecs: str = "opus,ulaw,pcm"       # codecs the server may encode (opus only if libopus loads)
    frame_ms: int = 200                 # max audio per WebSocket message (multiple of 20)
    ulaw_rate: int = 16000              # mu-law stream sample rate (TTS audio is resampled to it)
    opus_bitrate: int = 24000
    opus_complexity: int = 5
    client_jitter_ms: int = 200         # initial jitter buffer the page uses (sent in hello)
    # fan-out and slow-client protection
    send_mode: str = "raw"              # raw (pre-framed, direct transport writes) | aiohttp
    high_water: int = 64 * 1024         # transport buffer above which a client counts as congested
    low_water: int = 16 * 1024
    notsent_lowat: int = 16 * 1024      # TCP_NOTSENT_LOWAT per listener socket (0 = leave default)
    audio_drop_s: float = 6.0           # queued audio above this -> drop oldest frames ...
    audio_keep_s: float = 2.0           # ... down to this
    close_bytes: int = 4 * 1024 * 1024  # queued bytes above this -> disconnect
    close_age_s: float = 30.0           # oldest queued message older than this -> disconnect
    stall_close_s: float = 20.0         # socket made no progress for this long -> disconnect
    heartbeat_s: float = 20.0           # WebSocket ping interval (dead clients are dropped)
    max_clients: int = 300
    history: int = 8                    # finals replayed to a newly joined listener
    # access
    listener_code: str = ""             # optional code for /ws/listen
    speaker_code: str = ""              # code for /ws/speak (random 6 digits if empty)
    # optional HTTPS listener (browsers only open the microphone on https or localhost)
    https_port: int = 0
    tls_cert: str = ""
    tls_key: str = ""
    cert_dir: str = "/var/lib/s2st/certs"
    # captive-portal behaviour for a device hotspot (earlier single-box design, where phones joined
    # the device's hotspot; off by default and in the hub/node demo)
    captive: str = "off"                # off | portal (redirect foreign hosts) | quiet (answer OS probes)
    portal_host: str = "10.42.0.1"
    extra_hosts: str = ""               # comma list of extra host names served without redirect
    # process
    thread_nice: int = 0                # nice for the server thread when run_in_thread (0 = unchanged)
    uvloop: str = "auto"                # auto | on | off
    log_level: str = "INFO"
    access_log: bool = False

    def codec_list(self):
        return [c.strip().lower() for c in self.codecs.split(",") if c.strip()]

    @classmethod
    def add_arguments(cls, ap):
        g = ap.add_argument_group("broadcast server")
        for f in dataclasses.fields(cls):
            if f.name == "static_dir":
                continue
            flag = "--" + f.name.replace("_", "-")
            if f.type in (bool, "bool"):
                g.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=None)
            else:
                typ = {"int": int, "float": float, "str": str}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
                g.add_argument(flag, dest=f.name, type=typ, default=None, metavar=f.name.upper())
        return ap

    @classmethod
    def from_env_and_args(cls, args=None, **overrides):
        cfg = cls()
        for f in dataclasses.fields(cls):
            env = os.environ.get("S2ST_" + f.name.upper())
            if env is not None and env != "":
                setattr(cfg, f.name, _coerce(f, env))
            if args is not None and getattr(args, f.name, None) is not None:
                setattr(cfg, f.name, getattr(args, f.name))
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg


def _coerce(f, s):
    t = f.type if isinstance(f.type, str) else f.type.__name__
    if t == "int":
        return int(s)
    if t == "float":
        return float(s)
    if t == "bool":
        return s.strip().lower() in ("1", "true", "yes", "on")
    return s
