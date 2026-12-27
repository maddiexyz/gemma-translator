"""Telemetry, Wi-Fi AP, and persistent-ASR hub lifecycle providers (Mock & Raspberry Pi 5 Live)."""
import collections
import json
import math
import os
import re
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

from s2st.net import TARGETS
from s2st.tui.models import (
    CaptionEntry,
    ConnectedDevice,
    HubConfigState,
    LANG_META,
    PiTelemetry,
    WifiReadOnlyState,
)

_THR_FLAGS = {
    0: "UNDERVOLT",
    1: "FREQ_CAP",
    2: "THROTTLED",
    3: "SOFT_TEMP",
}


def _run_cmd(args: List[str], timeout: float = 1.5) -> str:
    try:
        r = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return r.stdout or ""
    except Exception:
        return ""


def _humanize_lang_msg(msg: str) -> str:
    for code, meta in LANG_META.items():
        if code in msg:
            msg = msg.replace(code, meta["name"])
    return msg


class BaseProvider(ABC):
    @abstractmethod
    def load_config(self) -> HubConfigState: ...

    @abstractmethod
    def boot(self) -> Tuple[bool, str]: ...

    @abstractmethod
    def apply_config(self, cfg: HubConfigState) -> Tuple[bool, str]: ...

    @abstractmethod
    def start_hub(self, cfg: HubConfigState) -> Tuple[bool, str]: ...

    @abstractmethod
    def stop_hub(self) -> Tuple[bool, str]: ...

    @abstractmethod
    def reset_peaks(self) -> None: ...

    @abstractmethod
    def poll_telemetry(self) -> PiTelemetry: ...

    @abstractmethod
    def poll_captions(self) -> List[CaptionEntry]: ...

    @abstractmethod
    def poll_wifi(self) -> WifiReadOnlyState: ...

    def close(self) -> None:
        pass


class MockProvider(BaseProvider):
    """Realistic mock provider simulating first-boot ASR load and fast MT+TTS reconfig."""

    _DEMO_SEGS = [
        (
            "Welcome everyone, please make sure your receiver is tuned to your language.",
            {
                "npi_Deva": "सबैलाई स्वागत छ, कृपया आफ्नो भाषा च्यानल चयन गर्नुहोस्।",
                "sin_Sinh": "සැමට සාදරයෙන් පිළිගනිමු, කරුණාකර ඔබේ භාෂාව තෝරන්න.",
                "swh_Latn": "Karibuni nyote, tafadhali chagua lugha yako kwenye kipokezi.",
                "fra_Latn": "Bienvenue à tous, veuillez régler votre récepteur sur votre langue.",
                "urd_Arab": "سب کو خوش آمدید، براہ کرم اپنی زبان منتخب کریں۔",
                "afr_Latn": "Welkom almal, kies asseblief jou taal op die ontvanger.",
                "vie_Latn": "Chào mừng mọi người, vui lòng chọn ngôn ngữ của bạn.",
                "zsm_Latn": "Selamat datang semua, sila pilih bahasa anda.",
                "dzo_Tibt": "བྱོན་པ་ལེགས་སོ། ཁྱོད་རའི་སྐད་ཡིག་གདམ་ཁ་རྐྱབས།",
                "mya_Mymr": "အားလုံးကို ကြိုဆိုပါတယ်၊ မိမိဘာသာစကားကို ရွေးချယ်ပါ။",
            },
        ),
        (
            "Live translation is broadcasting over the hub's local Wi-Fi.",
            {
                "npi_Deva": "प्रत्यक्ष अनुवाद हबको स्थानीय वाई-फाई मार्फत प्रसारण भइरहेको छ।",
                "sin_Sinh": "සජීවී පරිවර්තනය හබ් හි දේශීය වයි-ෆයි හරහා විකාශනය වේ.",
                "swh_Latn": "Tafsiri ya moja kwa moja inarushwa kupitia Wi-Fi ya kitovu.",
                "fra_Latn": "La traduction en direct est diffusée sur le Wi-Fi local du hub.",
                "urd_Arab": "براہ راست ترجمہ ہب کے مقامی وائی فائی پر نشر ہو رہا ہے۔",
                "afr_Latn": "Regstreekse vertaling word oor die spil se plaaslike Wi-Fi uitgesaai.",
                "vie_Latn": "Bản dịch trực tiếp đang phát qua Wi-Fi nội bộ của hub.",
                "zsm_Latn": "Terjemahan langsung sedang disiarkan melalui Wi-Fi tempatan hab.",
                "dzo_Tibt": "ཐད་ཀར་སྐད་སྒྱུར་འདི་ ཧབ་ཀྱི་ཝའི་ཕའི་ཐོག་ལས་ བརྒྱུད་འཕྲིན་འབད་དོ།",
                "mya_Mymr": "တိုက်ရိုက်ဘာသာပြန်မှုကို Hub ၏ Wi-Fi မှတစ်ဆင့် ထုတ်လွှင့်နေပါသည်။",
            },
        ),
    ]

    def __init__(self, boot_s: float = 0.6, reconfig_s: float = 0.5) -> None:
        self.cfg = HubConfigState(broadcast_mode="text", langs=list(HubConfigState().langs))
        self.boot_s = boot_s
        self.reconfig_s = reconfig_s
        self._boot_t0: Optional[float] = None
        self.asr_ready = False
        self._reconfig_t0: Optional[float] = None
        self.running = False
        self._t0 = time.time()
        self._last_cap_t = 0.0
        self._seg_idx = 0
        self._captions: collections.deque = collections.deque(maxlen=12)
        self._temp_hist: collections.deque = collections.deque(maxlen=24)
        self._temp_max = 52.0
        self._v5_min = 5.14
        self._pmic_max = 4.2
        self._tx_dgrams = 0

    def load_config(self) -> HubConfigState:
        return self.cfg.clone()

    def boot(self) -> Tuple[bool, str]:
        self._boot_t0 = time.time()
        if self.boot_s <= 0:
            self.asr_ready = True
        return True, "Transcription model ready"

    def apply_config(self, cfg: HubConfigState) -> Tuple[bool, str]:
        self.cfg = cfg.clone()
        self.cfg.net_mode = "mcast"
        if not self.cfg.langs:
            self.running = False
            self._reconfig_t0 = None
            return False, "Select at least one language."
        self.asr_ready = True
        if self.reconfig_s <= 0:
            self._reconfig_t0 = None
            self.running = True
        else:
            self._reconfig_t0 = time.time()
            self.running = False
        self._captions.clear()
        self._last_cap_t = 0.0
        return True, f"Loading {self.cfg.broadcast_mode.upper()} ({len(self.cfg.langs)} languages)..."

    def start_hub(self, cfg: HubConfigState) -> Tuple[bool, str]:
        return self.apply_config(cfg)

    def stop_hub(self) -> Tuple[bool, str]:
        self.running = False
        self._reconfig_t0 = None
        return True, "Broadcast stopped (Ready)"

    def reset_peaks(self) -> None:
        self._temp_max = self._temp_hist[-1] if self._temp_hist else 52.0
        self._v5_min = 5.14
        self._pmic_max = 4.2

    def poll_telemetry(self) -> PiTelemetry:
        now = time.time()
        dt = now - self._t0

        loading = False
        loading_msg = ""
        loading_pct = 0

        if not self.asr_ready:
            if self._boot_t0 is None:
                self._boot_t0 = now
            el = now - self._boot_t0
            if el >= self.boot_s:
                self.asr_ready = True
            else:
                loading = True
                loading_pct = int(min(95, (el / max(0.05, self.boot_s)) * 100))
                loading_msg = "Starting Pi Wi-Fi..." if loading_pct < 30 else "Loading speech transcription model..."
        elif self._reconfig_t0 is not None:
            el = now - self._reconfig_t0
            if el >= self.reconfig_s:
                self._reconfig_t0 = None
                self.running = True
            else:
                loading = True
                loading_pct = int(min(95, (el / max(0.05, self.reconfig_s)) * 100))
                if self.cfg.broadcast_mode == "audio" and loading_pct >= 45:
                    loading_msg = f"Loading {len(self.cfg.langs)} voice model(s)..."
                else:
                    loading_msg = "Loading translation model..."

        n_langs = len(self.cfg.langs)
        if not self.running:
            base_c = 0.08
            temp = 51.0 + 0.5 * math.sin(dt * 0.4)
            pmic = 3.8
            rss = 720.0 if self.asr_ready else 220.0
            kbps = 0.0
        elif self.cfg.broadcast_mode == "text":
            base_c = 0.85 + 0.03 * n_langs
            temp = 66.0 + 1.5 * math.sin(dt * 0.3)
            pmic = 5.8
            rss = 1820.0
            kbps = 2.2 * n_langs
        else:
            base_c = min(3.8, 0.9 + 0.36 * n_langs)
            temp = min(84.0, 68.0 + 4.5 * n_langs)
            pmic = min(9.5, 5.8 + 0.7 * n_langs)
            rss = 1850.0 + 160.0 * n_langs
            kbps = 65.0 * n_langs

        self._temp_hist.append(round(temp, 1))
        self._temp_max = max(self._temp_max, temp)
        v5 = 5.14 - 0.012 * pmic
        self._v5_min = min(self._v5_min, v5)
        self._pmic_max = max(self._pmic_max, pmic)

        if self.running:
            self._tx_dgrams += 4 * max(1, n_langs)
            if now - self._last_cap_t >= 4.0:
                self._last_cap_t = now
                en, tr = self._DEMO_SEGS[self._seg_idx % len(self._DEMO_SEGS)]
                self._seg_idx += 1
                self._captions.append(
                    CaptionEntry(
                        seg_id=self._seg_idx,
                        en_text=en,
                        translations={l: tr[l] for l in self.cfg.langs if l in tr},
                        wall_ts=now,
                    )
                )

        if loading:
            status = "LOADING"
        elif self.running:
            status = "LIVE"
        else:
            status = "READY"

        c0 = min(98.0, base_c * 30.0)
        c1 = min(98.0, base_c * 24.0)
        c2 = min(98.0, base_c * 26.0)
        c3 = min(98.0, base_c * 20.0)

        return PiTelemetry(
            asr_ready=self.asr_ready,
            loading=loading,
            loading_msg=loading_msg,
            loading_pct=loading_pct,
            hub_running=self.running,
            hub_status=status,
            broadcast_mode=self.cfg.broadcast_mode,
            active_langs=list(self.cfg.langs) if self.running else [],
            temp_c=round(temp, 1),
            temp_max_c=round(self._temp_max, 1),
            temp_history=list(self._temp_hist),
            arm_ghz=2.40 if self.running else 1.50,
            ext5v_v=round(v5, 3),
            ext5v_min_v=round(self._v5_min, 3),
            pmic_w=round(pmic, 2),
            pmic_max_w=round(self._pmic_max, 2),
            throttled_hex="0x0",
            active_flags=[],
            throttled_count=0,
            cpu_per_core=[round(c0, 1), round(c1, 1), round(c2, 1), round(c3, 1)],
            cpu_total_cores=round((c0 + c1 + c2 + c3) / 100.0, 2),
            ram_used_mb=round(rss + 650.0, 1),
            ram_total_mb=8062.0,
            hub_rss_mb=round(rss, 1),
            hub_hwm_mb=round(rss + 45.0, 1),
            asr_commit_p50_s=0.42 if self.running else 0.0,
            mt_step_p50_ms=17.4 if self.running else 0.0,
            tts_qwait_p50_ms=12.5 if (self.running and self.cfg.broadcast_mode == "audio") else 0.0,
            tx_dgrams=self._tx_dgrams,
            tx_kbps=round(kbps, 1),
            nack_repairs=0,
        )

    def poll_captions(self) -> List[CaptionEntry]:
        return list(self._captions)

    def poll_wifi(self) -> WifiReadOnlyState:
        return WifiReadOnlyState(
            ap_active=True,
            ap_name="s2st-ap",
            ifname="wlan0",
            ssid="S2ST-Translate",
            password="s2st2026",
            password_readable=True,
            band_channel="2.4 GHz (Ch 6)",
            wifi_ip="10.42.0.1/24",
            devices=[
                ConnectedDevice("node-french", "10.42.0.14", "b8:27:eb:11:22:33", "Connected", -48),
                ConnectedDevice("node-nepali", "10.42.0.21", "dc:a6:32:44:55:66", "Connected", -53),
            ],
        )


class PiLiveProvider(BaseProvider):
    """Live Raspberry Pi 5 provider: ensures onboard Wi-Fi AP and drives persistent-ASR hub daemon."""

    def __init__(
        self,
        app_dir: Optional[Path] = None,
        data_dir: Optional[Path] = None,
        state_dir: Optional[Path] = None,
        input_src: Optional[str] = None,
        web_demo_port: int = 0,
    ) -> None:
        self.app_dir = Path(app_dir or Path(__file__).resolve().parents[2])
        self.data_dir = Path(data_dir or (Path.home() / "s2st" / "data"))
        self.state_dir = Path(state_dir or (Path.home() / "s2st" / "tui_state"))
        self.web_demo_port = int(web_demo_port or 0)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.cfg_file = self.state_dir / "tui_config.json"
        self.hub_cfg_file = self.state_dir / "hub_active.json"
        self.log_file = self.state_dir / "hub_events.jsonl"
        self.stdout_file = self.state_dir / "hub_stdout.log"

        if input_src:
            self._default_input = input_src
        else:
            candidates = (
                self.data_dir / "eval" / "streams" / "svarah15m" / "stream.wav",
                self.data_dir / "test_audio" / "svarah_en_in_225s.wav",
                self.data_dir / "test_audio" / "fleurs_en_us_25s.wav",
            )
            found = next((p for p in candidates if p.exists()), None)
            self._default_input = f"wav:{found}" if found else "alsa"

        self.cfg = self._load_or_init_config()
        self.proc: Optional[subprocess.Popen] = None
        self._stdout_handle = None
        self.asr_ready = False
        self.hub_live = False
        self._loading = True
        self._loading_msg = "Starting Pi Wi-Fi..."
        self._loading_pct = 10
        self.last_error = ""
        self._log_pos = 0
        self._captions: collections.deque = collections.deque(maxlen=15)
        self._cap_by_seg = {}
        self._mt_steps = collections.deque(maxlen=40)
        self._asr_commits = collections.deque(maxlen=40)
        self._tts_qwaits = collections.deque(maxlen=40)
        self._last_res = {}
        self._last_tx_bytes = 0
        self._last_tx_t = time.time()
        self._tx_kbps = 0.0
        self._temp_hist = collections.deque(maxlen=24)
        self._temp_max = None
        self._v5_min = None
        self._pmic_max = None
        self._thr_count = 0

        try:
            import psutil
            psutil.cpu_percent(percpu=True)
        except Exception:
            pass

    def _active_wlan_con(self, ifname: str = "wlan0") -> str:
        out = _run_cmd(["nmcli", "-t", "-f", "GENERAL.CONNECTION", "device", "show", ifname])
        for line in out.splitlines():
            if ":" in line:
                return line.split(":", 1)[1].strip()
        return ""

    def _detect_ap_ip(self, ifname: str = "wlan0") -> str:
        wlan = self._iface_ip(ifname)
        if wlan:
            return wlan.split("/")[0]
        return "10.42.0.1"

    def _ensure_ap(self) -> Tuple[bool, str]:
        """Ensure wlan0 is emitting the hub's own AP (s2st-ap) rather than client Wi-Fi."""
        if self._active_wlan_con("wlan0") == "s2st-ap":
            return True, "Pi Wi-Fi AP active"
        helper = Path("/usr/local/bin/s2st-wifi-helper")
        if helper.exists():
            try:
                r = subprocess.run(
                    ["sudo", "-n", str(helper), "ensure-ap", "wlan0", "s2st-ap"],
                    capture_output=True,
                    text=True,
                    timeout=12.0,
                    check=False,
                )
                if r.returncode == 0 and self._active_wlan_con("wlan0") == "s2st-ap":
                    return True, "Started Pi Wi-Fi AP"
                err = (r.stderr or r.stdout or "").strip()
                return False, f"AP not active: {err or 'run hotspot.sh'}"
            except Exception as e:
                return False, f"AP check error: {e}"
        return False, "Pi Wi-Fi AP (s2st-ap) not configured yet"

    def _load_or_init_config(self) -> HubConfigState:
        if self.cfg_file.exists():
            try:
                d = json.loads(self.cfg_file.read_text(encoding="utf-8"))
                bm = d.get("broadcast_mode", "text")
                if bm not in ("text", "audio"):
                    bm = "text"
                return HubConfigState(
                    broadcast_mode=bm,
                    langs=[l for l in d.get("langs", []) if l in TARGETS] or list(HubConfigState().langs),
                    net_mode="mcast",
                    tts_mode="grow128",
                    mt_context_n=0,
                    input_src=d.get("input_src", self._default_input),
                    hub_ip=self._detect_ap_ip(),
                )
            except Exception:
                pass
        return HubConfigState(
            broadcast_mode="text",
            langs=list(HubConfigState().langs),
            net_mode="mcast",
            input_src=self._default_input,
            hub_ip=self._detect_ap_ip(),
        )

    def _save_config_files(self, cfg: HubConfigState) -> None:
        self.cfg_file.write_text(json.dumps({
            "broadcast_mode": cfg.broadcast_mode,
            "langs": cfg.langs,
            "net_mode": "mcast",
            "tts_mode": "grow128",
            "mt_context_n": 0,
            "input_src": cfg.input_src,
            "hub_ip": cfg.hub_ip,
        }, indent=2), encoding="utf-8")

        mt_dir = self.data_dir / "models/nllb600m-v3k3x"
        hub_json = {
            "langs": list(cfg.langs),
            "asr": "nemotron-560",
            "asr_threads": 2,
            "asr_cpus": [0, 1],
            "mt_dir": str(mt_dir),
            "mt_variant": ".int8",
            "mt_threads": 2,
            "mt_cpus": [2, 3],
            "mt_spin": False,
            "mt_context_n": 0,
            "mt_context_mode": "midonly",
            "tts": None,
            "seg_sentence": True,
            "seg_pause_s": None,
            "seg_clause_min": 8,
            "seg_max_words": 24,
            "seg_vad_s": 0.3,
            "vad_model": str(self.data_dir / "models/vad/silero_vad.onnx"),
            "asr_endpoint_s": 1.2,
        }
        self.hub_cfg_file.write_text(json.dumps(hub_json, indent=2), encoding="utf-8")

    def load_config(self) -> HubConfigState:
        return self.cfg.clone()

    def _is_proc_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def boot(self) -> Tuple[bool, str]:
        """Bring up the Pi's own Wi-Fi AP and start the persistent-ASR hub daemon once."""
        self._loading = True
        self._loading_pct = 15
        self._loading_msg = "Starting Pi Wi-Fi hotspot..."
        ap_ok, ap_msg = self._ensure_ap()
        self.cfg.hub_ip = self._detect_ap_ip()
        self._save_config_files(self.cfg)

        if self._is_proc_alive():
            return True, "Hub daemon already running"

        self._loading_pct = 35
        self._loading_msg = "Loading speech transcription model..."
        try:
            if self.log_file.exists():
                self.log_file.unlink()
        except OSError:
            pass
        self._log_pos = 0
        self.asr_ready = False
        self.hub_live = False
        self.last_error = "" if ap_ok else ""

        env = os.environ.copy()
        env["ASR_MODELS"] = str(self.data_dir / "models/asr")
        env["TTS_MODEL_DIR"] = str(self.data_dir / "models/tts")
        env["HUB_IP"] = self.cfg.hub_ip
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            sys.executable, "-m", "s2st.hub",
            "--daemon",
            "--input", self.cfg.input_src,
            "--config", str(self.hub_cfg_file),
            "--log", str(self.log_file),
            "--tts-mode", "grow128",
            "--tts-threads", "1",
        ]
        if self.web_demo_port > 0:
            cmd += ["--web-demo-port", str(self.web_demo_port)]

        try:
            if self._stdout_handle is not None:
                try:
                    self._stdout_handle.close()
                except Exception:
                    pass
            self._stdout_handle = open(self.stdout_file, "w", encoding="utf-8")
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(self.app_dir),
                env=env,
                stdin=subprocess.PIPE,
                stdout=self._stdout_handle,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            return True, "Booting transcription model..." if ap_ok else f"Booting ASR ({ap_msg})"
        except Exception as e:
            self._loading = False
            self.last_error = str(e)
            return False, f"Failed to start hub daemon: {e}"

    def _send_daemon_cmd(self, payload: dict) -> bool:
        if not self._is_proc_alive() or self.proc.stdin is None:
            return False
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            return True
        except Exception as e:
            self.last_error = f"Daemon command failed: {e}"
            return False

    def stop_hub(self) -> Tuple[bool, str]:
        self._loading = False
        self.hub_live = False
        self._captions.clear()
        self._cap_by_seg.clear()
        if self._is_proc_alive():
            self._send_daemon_cmd({"cmd": "stop"})
        return True, "Broadcast stopped (Ready)"

    def start_hub(self, cfg: HubConfigState) -> Tuple[bool, str]:
        return self.apply_config(cfg)

    def apply_config(self, cfg: HubConfigState) -> Tuple[bool, str]:
        c = cfg.clone()
        c.net_mode = "mcast"
        if c.broadcast_mode not in ("text", "audio"):
            c.broadcast_mode = "text"
        if not c.langs:
            return False, "Select at least one language."

        ap_ok, ap_msg = self._ensure_ap()
        if not ap_ok:
            self.last_error = ap_msg
            return False, ap_msg

        c.hub_ip = self._detect_ap_ip()
        self.cfg = c
        self._save_config_files(self.cfg)

        if not self._is_proc_alive():
            ok, msg = self.boot()
            if not ok:
                return False, msg

        self._captions.clear()
        self._cap_by_seg.clear()
        self._mt_steps.clear()
        self._asr_commits.clear()
        self._tts_qwaits.clear()
        self._last_res = {}
        self._last_tx_bytes = 0
        self._tx_kbps = 0.0
        self.hub_live = False
        self.last_error = ""
        self._loading = True
        self._loading_pct = 10
        self._loading_msg = (
            f"Reloading translation + {len(c.langs)} voice model(s)..."
            if c.broadcast_mode == "audio"
            else "Reloading translation model..."
        )

        ok = self._send_daemon_cmd({
            "cmd": "reconfig",
            "broadcast": c.broadcast_mode,
            "langs": list(c.langs),
            "net_mode": "mcast",
            "tts_mode": "grow128",
            "hub_ip": c.hub_ip,
            "repeats": 2 if c.broadcast_mode == "audio" else 3,
            "repeat_gap": 0.02 if c.broadcast_mode == "audio" else 0.03,
        })
        if not ok:
            self._loading = False
            return False, self.last_error or "Could not send config to hub"
        return True, f"Loading {c.broadcast_mode.upper()} ({len(c.langs)} languages)..."

    def reset_peaks(self) -> None:
        self._temp_max = self._temp_hist[-1] if self._temp_hist else None
        self._v5_min = None
        self._pmic_max = None
        self._thr_count = 0

    def _tail_hub_log(self) -> None:
        if not self.log_file.exists():
            return
        try:
            with open(self.log_file, "r", encoding="utf-8") as f:
                f.seek(self._log_pos)
                lines = f.readlines()
                self._log_pos = f.tell()
        except OSError:
            return
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            k = ev.get("ev")
            if k == "boot_start":
                self._loading = True
                self._loading_pct = 45
                self._loading_msg = "Loading speech transcription model..."
            elif k == "asr_ready":
                self.asr_ready = True
                self._loading = False
                self._loading_pct = 100
                self._loading_msg = ""
            elif k in ("reconfig_start", "reconfig_stage"):
                self._loading = True
                self.hub_live = False
                self._loading_pct = int(ev.get("pct", self._loading_pct or 20))
                self._loading_msg = _humanize_lang_msg(str(ev.get("msg") or "Loading models..."))
            elif k == "hub_ready":
                self.asr_ready = True
                self.hub_live = True
                self._loading = False
                self._loading_pct = 100
                self._loading_msg = ""
                self.last_error = ""
            elif k == "hub_stopped":
                self.hub_live = False
                self._loading = False
                self._loading_msg = ""
            elif k == "hub_error":
                self._loading = False
                self.hub_live = False
                self.last_error = str(ev.get("error") or "Hub error")
            elif k == "res":
                self._last_res = ev
                net_st = (ev.get("net") or {}).get("stats") or {}
                b_now = int(net_st.get("bytes", 0))
                t_now = ev.get("wall", time.time())
                dt = max(0.2, t_now - self._last_tx_t)
                if b_now >= self._last_tx_bytes:
                    self._tx_kbps = round((b_now - self._last_tx_bytes) * 8.0 / dt / 1000.0, 1)
                self._last_tx_bytes = b_now
                self._last_tx_t = t_now
            elif k == "commit":
                seg = ev.get("seg", 0)
                ent = self._cap_by_seg.get(seg)
                if ent is None:
                    ent = CaptionEntry(seg_id=seg, en_text=ev.get("text", ""), wall_ts=ev.get("wall", time.time()))
                    self._cap_by_seg[seg] = ent
                    self._captions.append(ent)
                else:
                    ent.en_text = ev.get("text", "")
                if ev.get("t_commit_stream") is not None and ev.get("t_last_word") is not None:
                    self._asr_commits.append(max(0.0, ev["t_commit_stream"] - ev["t_last_word"]))
            elif k == "mt_final":
                seg = ev.get("seg", 0)
                ent = self._cap_by_seg.get(seg)
                if ent is None:
                    ent = CaptionEntry(seg_id=seg, en_text="", wall_ts=ev.get("wall", time.time()))
                    self._cap_by_seg[seg] = ent
                    self._captions.append(ent)
                ent.translations[ev["lang"]] = ev.get("text", "")
            elif k == "mt_done":
                steps = max(1, int(ev.get("steps", 1)))
                step_ms = (float(ev.get("wall_s", 0.0)) - float(ev.get("enc_s", 0.0))) / steps * 1000.0
                if step_ms > 0:
                    self._mt_steps.append(step_ms)
            elif k == "tts_seg":
                self._tts_qwaits.append(float(ev.get("qwait_s", 0.0)) * 1000.0)

    def _read_vcgencmd(self):
        temp = arm_ghz = ext5v = pmic_w = None
        thr_hex = "0x0"
        flags: List[str] = []
        t_out = _run_cmd(["vcgencmd", "measure_temp"])
        m = re.search(r"([\d.]+)", t_out)
        if m:
            temp = float(m.group(1))
        c_out = _run_cmd(["vcgencmd", "measure_clock", "arm"])
        if "=" in c_out:
            try:
                arm_ghz = round(int(c_out.strip().split("=")[1]) / 1e9, 2)
            except Exception:
                pass
        th_out = _run_cmd(["vcgencmd", "get_throttled"])
        if "=" in th_out:
            try:
                thr = int(th_out.strip().split("=")[1], 16)
                thr_hex = hex(thr)
                flags = [name for bit, name in _THR_FLAGS.items() if (thr >> bit) & 1]
            except Exception:
                pass
        adc_out = _run_cmd(["vcgencmd", "pmic_read_adc"])
        if adc_out:
            cur, volt = {}, {}
            for line in adc_out.splitlines():
                mm = re.match(r"\s*(\S+?)_([AV]) (?:current|volt)\(\d+\)=([\d.]+)", line)
                if mm:
                    (cur if mm.group(2) == "A" else volt)[mm.group(1)] = float(mm.group(3))
            pmic_w = round(sum(cur[k] * volt[k] for k in cur if k in volt), 2)
            ext_out = _run_cmd(["vcgencmd", "pmic_read_adc", "EXT5V_V"])
            em = re.search(r"EXT5V_V volt\(\d+\)=([\d.]+)", ext_out)
            if em:
                ext5v = round(float(em.group(1)), 3)
        return temp, arm_ghz, ext5v, pmic_w, thr_hex, flags

    def poll_telemetry(self) -> PiTelemetry:
        self._tail_hub_log()
        alive = self._is_proc_alive()
        if self.proc is not None and not alive:
            rc = self.proc.poll()
            if rc not in (0, None, -2, -15):
                self.last_error = f"Hub exited ({rc}) — see {self.stdout_file.name}"
            self.proc = None
            self.hub_live = False
            self._loading = False

        temp, arm_ghz, ext5v, pmic_w, thr_hex, flags = self._read_vcgencmd()
        if temp is not None:
            self._temp_hist.append(temp)
            self._temp_max = temp if self._temp_max is None else max(self._temp_max, temp)
        if ext5v is not None:
            self._v5_min = ext5v if self._v5_min is None else min(self._v5_min, ext5v)
        if pmic_w is not None:
            self._pmic_max = pmic_w if self._pmic_max is None else max(self._pmic_max, pmic_w)
        if flags:
            self._thr_count += 1

        per_core = [0.0, 0.0, 0.0, 0.0]
        ram_used = 0.0
        ram_total = 8062.0
        try:
            import psutil
            per_core = [round(x, 1) for x in psutil.cpu_percent(percpu=True)]
            vm = psutil.virtual_memory()
            ram_used = round((vm.total - vm.available) / (1024 * 1024), 1)
            ram_total = round(vm.total / (1024 * 1024), 1)
        except Exception:
            pass

        def med(dq):
            if not dq:
                return 0.0
            s = sorted(dq)
            return round(s[len(s) // 2], 2)

        net_st = (self._last_res.get("net") or {}).get("stats") or {}
        if self.last_error and not self._loading:
            status = "ERROR"
        elif self._loading or (alive and not self.asr_ready):
            status = "LOADING"
        elif alive and self.hub_live:
            status = "LIVE"
        else:
            status = "READY"

        return PiTelemetry(
            asr_ready=self.asr_ready,
            loading=self._loading or (alive and not self.asr_ready),
            loading_msg=self._loading_msg,
            loading_pct=self._loading_pct,
            hub_running=alive and self.hub_live,
            hub_status=status,
            broadcast_mode=self.cfg.broadcast_mode,
            active_langs=list(self.cfg.langs) if (alive and self.hub_live) else [],
            temp_c=temp,
            temp_max_c=round(self._temp_max, 1) if self._temp_max is not None else None,
            temp_history=list(self._temp_hist),
            arm_ghz=arm_ghz,
            ext5v_v=ext5v,
            ext5v_min_v=round(self._v5_min, 3) if self._v5_min is not None else None,
            pmic_w=pmic_w,
            pmic_max_w=round(self._pmic_max, 2) if self._pmic_max is not None else None,
            throttled_hex=thr_hex,
            active_flags=flags,
            throttled_count=self._thr_count,
            cpu_per_core=per_core[:4],
            cpu_total_cores=round(sum(per_core) / 100.0, 2),
            ram_used_mb=ram_used,
            ram_total_mb=ram_total,
            hub_rss_mb=float(self._last_res.get("rss_mb", 0.0)) if alive else 0.0,
            hub_hwm_mb=float(self._last_res.get("hwm_mb", 0.0)) if alive else 0.0,
            asr_commit_p50_s=med(self._asr_commits) if self.hub_live else 0.0,
            mt_step_p50_ms=med(self._mt_steps) if self.hub_live else 0.0,
            tts_qwait_p50_ms=med(self._tts_qwaits) if self.hub_live else 0.0,
            tx_dgrams=int(net_st.get("dgrams", 0)) if self.hub_live else 0,
            tx_kbps=self._tx_kbps if self.hub_live else 0.0,
            nack_repairs=int(net_st.get("repairs", 0)) if self.hub_live else 0,
            last_error=self.last_error,
        )

    def poll_captions(self) -> List[CaptionEntry]:
        return list(self._captions)

    def _iface_ip(self, ifname: str) -> str:
        out = _run_cmd(["ip", "-4", "-br", "addr", "show", ifname])
        m = re.search(r"(\d+\.\d+\.\d+\.\d+/\d+)", out)
        return m.group(1) if m else ""

    def _read_wifi_devices(self, ifname: str) -> List[ConnectedDevice]:
        leases = {}
        lease_txt = ""
        helper = Path("/usr/local/bin/s2st-wifi-helper")
        if helper.exists():
            lease_txt = _run_cmd(["sudo", "-n", str(helper), "leases", ifname])
        if not lease_txt:
            for p in (
                Path(f"/var/lib/NetworkManager/dnsmasq-{ifname}.leases"),
                Path("/var/lib/misc/dnsmasq.leases"),
            ):
                try:
                    if p.exists():
                        lease_txt += "\n" + p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    pass
        for line in lease_txt.splitlines():
            parts = line.split()
            if len(parts) >= 4:
                mac, ip, host = parts[1].lower(), parts[2], parts[3]
                leases[mac] = (ip, host if host != "*" else ip)

        signals = {}
        stations = set()
        st_out = _run_cmd(["iw", "dev", ifname, "station", "dump"])
        cur_mac = None
        for line in st_out.splitlines():
            m = re.match(r"Station\s+([0-9a-f:]+)", line, re.I)
            if m:
                cur_mac = m.group(1).lower()
                stations.add(cur_mac)
            elif cur_mac and "signal:" in line:
                sm = re.search(r"(-?\d+)\s*dBm", line)
                if sm:
                    signals[cur_mac] = int(sm.group(1))

        seen = {}
        neigh = _run_cmd(["ip", "-4", "neigh", "show", "dev", ifname])
        for line in neigh.splitlines():
            parts = line.split()
            if len(parts) >= 5 and "lladdr" in parts:
                ip = parts[0]
                mac = parts[parts.index("lladdr") + 1].lower()
                state = parts[-1].capitalize()
                if state.upper() == "FAILED":
                    continue
                host = leases.get(mac, (ip, ip))[1]
                seen[mac] = ConnectedDevice(hostname=host, ip=ip, mac=mac, state=state, signal_dbm=signals.get(mac))

        for mac, (ip, host) in leases.items():
            if mac not in seen:
                seen[mac] = ConnectedDevice(hostname=host, ip=ip, mac=mac, state="Connected", signal_dbm=signals.get(mac))

        for mac in stations:
            if mac not in seen:
                seen[mac] = ConnectedDevice(hostname=mac, ip="", mac=mac, state="Associated", signal_dbm=signals.get(mac))

        return list(seen.values())

    def poll_wifi(self) -> WifiReadOnlyState:
        ifname = "wlan0"
        con_name = "s2st-ap"
        active_con = self._active_wlan_con(ifname)
        ap_active = (active_con == con_name)
        wifi_ip = self._iface_ip(ifname) or "10.42.0.1/24"

        ssid = "S2ST-Translate"
        psk = ""
        psk_ok = False
        band_ch = "2.4 GHz (Ch 6)"

        # Prefer hotspot.sh's readable metadata file
        for info_p in (Path("/var/lib/s2st/wifi_info.json"), Path.home() / "s2st" / "wifi_info.json"):
            try:
                if info_p.exists():
                    info = json.loads(info_p.read_text(encoding="utf-8"))
                    if info.get("ssid"):
                        ssid = info["ssid"]
                    if "password" in info:
                        psk = info.get("password") or ""
                        psk_ok = True
                    if info.get("band") and info.get("channel"):
                        band_ch = f"{info['band']} (Ch {info['channel']})"
                    break
            except Exception:
                pass

        if not psk_ok:
            s_out = _run_cmd(["nmcli", "-s", "-g", "802-11-wireless-security.psk", "connection", "show", con_name])
            if s_out.strip():
                psk = s_out.strip()
                psk_ok = True

        devices = self._read_wifi_devices(ifname) if ap_active else []
        return WifiReadOnlyState(
            ap_active=ap_active,
            ap_name=con_name,
            ifname=ifname,
            ssid=ssid,
            password=psk,
            password_readable=psk_ok,
            band_channel=band_ch,
            wifi_ip=wifi_ip,
            devices=devices,
        )

    def close(self) -> None:
        if self._is_proc_alive():
            self._send_daemon_cmd({"cmd": "shutdown"})
            try:
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=2.0)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
        self.proc = None
        if self._stdout_handle is not None:
            try:
                self._stdout_handle.close()
            except Exception:
                pass
            self._stdout_handle = None
