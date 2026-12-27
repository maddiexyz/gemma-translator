"""Small-screen-first (50x15 / 64x18) paged screens: LivePane, ConfigPane, PerfPane, WifiPane."""
from typing import List, Optional

from textual.app import ComposeResult
from textual.containers import Grid, Vertical
from textual.message import Message
from textual.widgets import Static

from s2st.net import TARGETS
from s2st.tui.models import (
    CaptionEntry,
    HubConfigState,
    LANG_META,
    PiTelemetry,
    WifiReadOnlyState,
)
from s2st.tui.widgets import LanguageTile, ModeToggleRow

_SPARK = "▁▂▃▄▅▆▇█"


def sparkline(vals: List[float], lo: float = 40.0, hi: float = 85.0) -> str:
    if not vals:
        return "—"
    out = []
    for v in vals[-16:]:
        idx = int(round(max(0.0, min(1.0, (v - lo) / max(1e-6, hi - lo))) * (len(_SPARK) - 1)))
        out.append(_SPARK[idx])
    return "".join(out)


def mini_bar(pct: float, width: int = 8) -> str:
    fill = int(round(max(0.0, min(100.0, pct)) / 100.0 * width))
    return "█" * fill + "░" * (width - fill)


class LivePane(Vertical):
    """Screen 1: Translating-in language abbreviations box + live English transcription only."""

    def compose(self) -> ComposeResult:
        yield Static("Translating in: --", id="live-langs", classes="strip-box")
        yield Static("TRANSCRIPT (EN)", classes="sub-hdr")
        yield Static("Ready — press GO LIVE (top right).", id="live-transcript", classes="content-box")

    def update_state(self, tel: PiTelemetry, cfg: HubConfigState, captions: List[CaptionEntry]) -> None:
        langs = tel.active_langs if tel.hub_running else cfg.langs
        abbrevs = "  ".join(LANG_META[l]["short"].upper() for l in langs if l in LANG_META) or "--"
        mode_lbl = (tel.broadcast_mode if tel.hub_running else cfg.broadcast_mode).upper()
        state_col = {"LIVE": "green", "LOADING": "yellow", "ERROR": "red"}.get(tel.hub_status, "cyan")
        self.query_one("#live-langs", Static).update(
            f"[bold {state_col}]{tel.hub_status}[/]  [dim]{mode_lbl}[/dim]  ▸  [b]{abbrevs}[/b]"
        )

        if tel.last_error and not tel.loading:
            body = f"[bold red]Error:[/bold red] {tel.last_error}"
        elif tel.loading:
            body = f"[bold yellow]{tel.loading_msg or 'Loading models...'}[/bold yellow]"
        elif not tel.hub_running:
            body = "[dim]Hub is ready.\nPress [b]GO LIVE[/b] (top right) to broadcast.[/dim]"
        elif not captions:
            body = "[green]Listening for speech...[/green]"
        else:
            lines = [ent.en_text.strip() for ent in captions[-3:] if ent.en_text and ent.en_text.strip()]
            body = "\n\n".join(lines) if lines else "[green]Listening for speech...[/green]"
        self.query_one("#live-transcript", Static).update(body)


class ConfigPane(Vertical):
    """Screen 2: Compact Stream toggle (TEXT/AUDIO) + paged 2x3 Language selector (no scrollbars)."""

    PAGE_SIZE = 6

    class DraftChanged(Message):
        pass

    def __init__(self, initial_cfg: HubConfigState, **kwargs) -> None:
        super().__init__(**kwargs)
        self.draft = initial_cfg.clone()
        self.applied = initial_cfg.clone()
        self.page = 0
        self.total_pages = (len(TARGETS) + self.PAGE_SIZE - 1) // self.PAGE_SIZE

    def compose(self) -> ComposeResult:
        yield ModeToggleRow(initial=self.draft.broadcast_mode, id="opt-mode")
        yield Static("LANGUAGES", id="lang-hdr", classes="sub-hdr")
        with Grid(id="lang-grid"):
            for i in range(self.PAGE_SIZE):
                yield LanguageTile(i)

    def on_mount(self) -> None:
        self._render_page()

    def is_dirty(self) -> bool:
        return (
            self.draft.broadcast_mode != self.applied.broadcast_mode
            or self.draft.langs != self.applied.langs
        )

    def sync_applied(self, cfg: HubConfigState) -> None:
        self.applied = cfg.clone()
        self.draft = cfg.clone()
        self.query_one("#opt-mode", ModeToggleRow).set_mode(cfg.broadcast_mode)
        self._render_page()

    def page_langs(self) -> List[str]:
        start = self.page * self.PAGE_SIZE
        return TARGETS[start : start + self.PAGE_SIZE]

    def visible_tiles(self) -> List[LanguageTile]:
        n = len(self.page_langs())
        return [self.query_one(f"#lang-slot-{i}", LanguageTile) for i in range(n)]

    def set_page(self, page: int, focus_slot: Optional[int] = None) -> bool:
        clamped = max(0, min(self.total_pages - 1, page))
        changed = (clamped != self.page)
        self.page = clamped
        self._render_page()
        if focus_slot is not None:
            tiles = self.visible_tiles()
            if tiles:
                tiles[max(0, min(len(tiles) - 1, focus_slot))].focus()
        return changed

    def _render_page(self) -> None:
        langs = self.page_langs()
        for i in range(self.PAGE_SIZE):
            tile = self.query_one(f"#lang-slot-{i}", LanguageTile)
            if i < len(langs):
                tile.bind_lang(langs[i], selected=(langs[i] in self.draft.langs))
            else:
                tile.bind_lang("", False)
        n_sel = len(self.draft.langs)
        self.query_one("#lang-hdr", Static).update(
            f"LANGUAGES ({n_sel})   [dim]◀ {self.page + 1}/{self.total_pages} ▶[/dim]"
        )

    def on_mode_toggle_row_changed(self, event: ModeToggleRow.Changed) -> None:
        event.stop()
        self.draft.broadcast_mode = event.mode
        self.post_message(self.DraftChanged())

    def on_language_tile_toggled(self, event: LanguageTile.Toggled) -> None:
        event.stop()
        if event.selected and event.lang not in self.draft.langs:
            self.draft.langs = [l for l in TARGETS if l in self.draft.langs or l == event.lang]
        elif not event.selected and event.lang in self.draft.langs:
            self.draft.langs = [l for l in self.draft.langs if l != event.lang]
        self._render_page()
        self.post_message(self.DraftChanged())


class PerfPane(Vertical):
    """Screen 3: 3 clean zero-scroll sub-pages (Hardware | CPU & RAM | Pipeline), RESET in top-right."""

    PAGE_NAMES = ("HARDWARE", "CPU & RAM", "PIPELINE")

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.page = 0
        self.last_tel = PiTelemetry()

    def compose(self) -> ComposeResult:
        yield Static("", id="perf-subtabs", classes="strip-box")
        yield Static("Waiting for telemetry...", id="perf-body", classes="content-box")

    def on_mount(self) -> None:
        self._render_page()

    def set_page(self, page: int) -> bool:
        clamped = max(0, min(len(self.PAGE_NAMES) - 1, page))
        changed = (clamped != self.page)
        self.page = clamped
        self._render_page()
        return changed

    def update_state(self, tel: PiTelemetry) -> None:
        self.last_tel = tel
        self._render_page()

    def _render_page(self) -> None:
        tel = self.last_tel
        pills = []
        for i, name in enumerate(self.PAGE_NAMES):
            if i == self.page:
                pills.append(f"[bold white on #1f5ca8] {i + 1} {name} [/]")
            else:
                pills.append(f"[dim] {i + 1} {name} [/]")
        self.query_one("#perf-subtabs", Static).update(" ".join(pills))

        if self.page == 0:
            t_cur = f"{tel.temp_c:.1f}°C" if tel.temp_c is not None else "N/A"
            t_max = f"{tel.temp_max_c:.1f}°C" if tel.temp_max_c is not None else "--"
            sp = sparkline(tel.temp_history)
            clk = f"{tel.arm_ghz:.2f} GHz" if tel.arm_ghz is not None else "--"
            v5 = f"{tel.ext5v_v:.3f}V" if tel.ext5v_v is not None else "--"
            v5m = f" (min {tel.ext5v_min_v:.2f}V)" if tel.ext5v_min_v is not None else ""
            pw = f"{tel.pmic_w:.2f}W" if tel.pmic_w is not None else "--"
            pwm = f" (max {tel.pmic_max_w:.1f}W)" if tel.pmic_max_w is not None else ""
            thr = (
                f"[bold red]THROTTLE ({','.join(tel.active_flags)})[/bold red]"
                if tel.active_flags
                else f"[green]OK ({tel.throttled_hex})[/green]"
            )
            t_col = "red" if (tel.temp_c or 0) >= 80 else ("yellow" if (tel.temp_c or 0) >= 72 else "green")
            body = (
                f"Temp:   [{t_col}][b]{t_cur}[/b][/{t_col}]  max {t_max}\n"
                f"Trend:  {sp}\n"
                f"Clock:  {clk}\n"
                f"5V:     {v5}{v5m}\n"
                f"Power:  {pw}{pwm}\n"
                f"Status: {thr}"
            )
        elif self.page == 1:
            cores = tel.cpu_per_core + [0.0] * max(0, 4 - len(tel.cpu_per_core))
            body = (
                f"Total CPU: [b]{tel.cpu_total_cores:.2f} / 4.00 cores[/b]\n"
                f"Sys RAM:   {tel.ram_used_mb/1024:.2f} / {tel.ram_total_mb/1024:.1f} GB\n"
                f"Hub RSS:   {tel.hub_rss_mb:.0f} MB  (Peak {tel.hub_hwm_mb:.0f} MB)\n\n"
                f"C0 [{mini_bar(cores[0], 6)}] {cores[0]:3.0f}%   C1 [{mini_bar(cores[1], 6)}] {cores[1]:3.0f}%\n"
                f"C2 [{mini_bar(cores[2], 6)}] {cores[2]:3.0f}%   C3 [{mini_bar(cores[3], 6)}] {cores[3]:3.0f}%"
            )
        else:
            body = (
                f"State:     [b]{tel.hub_status}[/b]  ({tel.broadcast_mode.upper()})\n"
                f"ASR p50:   {tel.asr_commit_p50_s:.2f} s\n"
                f"MT step:   {tel.mt_step_p50_ms:.1f} ms\n"
                f"TTS wait:  {tel.tts_qwait_p50_ms:.1f} ms\n"
                f"Mcast TX:  {tel.tx_dgrams} pkts  ({tel.tx_kbps:.1f} kbps)\n"
                f"Repairs:   {tel.nack_repairs}"
            )

        self.query_one("#perf-body", Static).update(body)


class WifiPane(Vertical):
    """Screen 4: Compact SSID + Password strip + full-space paged Connected Devices list."""

    PAGE_SIZE = 6

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.last_state: Optional[WifiReadOnlyState] = None
        self.page = 0

    def compose(self) -> ComposeResult:
        yield Static("SSID: --\nPASS: --", id="wifi-creds", classes="strip-box -tall")
        yield Static("CONNECTED DEVICES", id="wifi-dev-hdr", classes="sub-hdr")
        yield Static("No devices connected.", id="wifi-dev-list", classes="content-box")

    def total_pages(self) -> int:
        n = len(self.last_state.devices) if self.last_state else 0
        return max(1, (n + self.PAGE_SIZE - 1) // self.PAGE_SIZE)

    def set_page(self, page: int) -> bool:
        tp = self.total_pages()
        clamped = max(0, min(tp - 1, page))
        changed = (clamped != self.page)
        self.page = clamped
        if self.last_state is not None:
            self._render_devices(self.last_state)
        return changed

    def update_state(self, st: WifiReadOnlyState) -> None:
        self.last_state = st
        if not st.password_readable:
            pw_disp = "[dim](not set)[/dim]"
        elif not st.password:
            pw_disp = "[dim](Open)[/dim]"
        else:
            pw_disp = f"[bold yellow]{st.password}[/bold yellow]"

        self.query_one("#wifi-creds", Static).update(
            f"SSID  [bold white]{st.ssid}[/bold white]\n"
            f"PASS  {pw_disp}"
        )
        self.page = min(self.page, self.total_pages() - 1)
        self._render_devices(st)

    def _render_devices(self, st: WifiReadOnlyState) -> None:
        tp = self.total_pages()
        hdr = f"CONNECTED DEVICES ({len(st.devices)})"
        if tp > 1:
            hdr += f"   [dim]Page {self.page + 1}/{tp}[/dim]"
        self.query_one("#wifi-dev-hdr", Static).update(hdr)

        if not st.ap_active:
            body = "[dim]Hub Wi-Fi hotspot is off.[/dim]"
        elif not st.devices:
            body = "[dim]Waiting for listener devices to join...[/dim]"
        else:
            start = self.page * self.PAGE_SIZE
            chunk = st.devices[start : start + self.PAGE_SIZE]
            rows = []
            for d in chunk:
                ip_part = f" [dim]{d.ip}[/dim]" if d.ip and d.hostname != d.ip else ""
                sig = f" [dim]{d.signal_dbm}dBm[/dim]" if d.signal_dbm is not None else ""
                rows.append(f"• [b]{d.hostname}[/b]{ip_part}{sig}")
            body = "\n".join(rows)
        self.query_one("#wifi-dev-list", Static).update(body)
