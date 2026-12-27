"""Shared state models for the S2ST Hub TUI."""
from dataclasses import dataclass, field
from typing import List, Optional

from s2st.net import CANONICAL_GROUPS, TARGETS

LANG_META = {
    "npi_Deva": {"name": "Nepali",     "short": "ne"},
    "dzo_Tibt": {"name": "Dzongkha",   "short": "dz"},
    "urd_Arab": {"name": "Urdu",       "short": "ur"},
    "afr_Latn": {"name": "Afrikaans",  "short": "af"},
    "swh_Latn": {"name": "Swahili",    "short": "sw"},
    "fra_Latn": {"name": "French",     "short": "fr"},
    "zsm_Latn": {"name": "Malay",      "short": "ms"},
    "mya_Mymr": {"name": "Burmese",    "short": "my"},
    "sin_Sinh": {"name": "Sinhala",    "short": "si"},
    "vie_Latn": {"name": "Vietnamese", "short": "vi"},
}

DEFAULT_LANGS = ["npi_Deva", "sin_Sinh", "swh_Latn", "fra_Latn", "urd_Arab"]


def group_label(lang: str) -> str:
    g = CANONICAL_GROUPS.get(lang)
    if not g:
        return ""
    last_octet = g[0].split(".")[-1]
    return f".{last_octet}:{g[1]}"


@dataclass
class HubConfigState:
    broadcast_mode: str = "text"             # "text" | "audio"
    langs: List[str] = field(default_factory=lambda: list(DEFAULT_LANGS))
    net_mode: str = "mcast"                  # always UDP multicast by default
    tts_mode: str = "grow128"
    mt_context_n: int = 0
    input_src: str = "alsa"                  # "alsa" or "wav:<path>"
    hub_ip: str = "10.42.0.1"

    def clone(self) -> "HubConfigState":
        return HubConfigState(
            broadcast_mode=self.broadcast_mode,
            langs=list(self.langs),
            net_mode="mcast",
            tts_mode=self.tts_mode,
            mt_context_n=self.mt_context_n,
            input_src=self.input_src,
            hub_ip=self.hub_ip,
        )


@dataclass
class CaptionEntry:
    seg_id: int
    en_text: str
    translations: dict = field(default_factory=dict)
    wall_ts: float = 0.0


@dataclass
class PiTelemetry:
    asr_ready: bool = False
    loading: bool = False
    loading_msg: str = ""
    loading_pct: int = 0
    hub_running: bool = False
    hub_status: str = "LOADING"              # "LOADING" | "READY" | "LIVE" | "ERROR"
    broadcast_mode: str = "text"
    active_langs: List[str] = field(default_factory=list)
    temp_c: Optional[float] = None
    temp_max_c: Optional[float] = None
    temp_history: List[float] = field(default_factory=list)
    arm_ghz: Optional[float] = None
    ext5v_v: Optional[float] = None
    ext5v_min_v: Optional[float] = None
    pmic_w: Optional[float] = None
    pmic_max_w: Optional[float] = None
    throttled_hex: str = "0x0"
    active_flags: List[str] = field(default_factory=list)
    throttled_count: int = 0
    cpu_per_core: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    cpu_total_cores: float = 0.0
    ram_used_mb: float = 0.0
    ram_total_mb: float = 8062.0
    hub_rss_mb: float = 0.0
    hub_hwm_mb: float = 0.0
    asr_commit_p50_s: float = 0.0
    mt_step_p50_ms: float = 0.0
    tts_qwait_p50_ms: float = 0.0
    tx_dgrams: int = 0
    tx_kbps: float = 0.0
    nack_repairs: int = 0
    last_error: str = ""


@dataclass
class ConnectedDevice:
    hostname: str
    ip: str
    mac: str
    state: str = "Connected"
    signal_dbm: Optional[int] = None


@dataclass
class WifiReadOnlyState:
    ap_active: bool = False
    ap_name: str = "s2st-ap"
    ifname: str = "wlan0"
    ssid: str = "S2ST-Translate"
    password: str = ""
    password_readable: bool = False
    band_channel: str = "2.4 GHz (Ch 6)"
    wifi_ip: str = "10.42.0.1/24"
    devices: List[ConnectedDevice] = field(default_factory=list)
