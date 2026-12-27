"""Main Textual Hub TUI app: small-screen paged navigation + contextual top-right action slot."""
from typing import List, Optional

from textual import events, work
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.widgets import Static

from s2st.tui.models import CaptionEntry, HubConfigState, PiTelemetry, WifiReadOnlyState
from s2st.tui.providers import BaseProvider, MockProvider
from s2st.tui.screens import ConfigPane, LivePane, PerfPane, WifiPane
from s2st.tui.widgets import (
    ArrowTabBar,
    LanguageTile,
    LoadingStatusBar,
    ModeToggleRow,
    StartupLoadingScreen,
    TabButton,
    TopActionButton,
)

_DEFAULT_HINT = "←→/↑↓ Move  Enter Select  Esc Top  q Quit"


class HubTuiApp(App):
    """Edge S2ST Raspberry Pi 5 Hub Control TUI (compact 50x15 / Waveshare 4.3" 64x18)."""

    CSS_PATH = "tui.tcss"
    TITLE = "S2ST Hub"

    BINDINGS = [
        ("1", "switch_tab('live')", "Live"),
        ("2", "switch_tab('conf')", "Conf"),
        ("3", "switch_tab('perf')", "Perf"),
        ("4", "switch_tab('wifi')", "Wi-Fi"),
        ("q", "quit", "Quit"),
    ]

    def __init__(self, provider: Optional[BaseProvider] = None) -> None:
        super().__init__()
        self.provider: BaseProvider = provider or MockProvider()
        self.cfg: HubConfigState = self.provider.load_config()
        self.active_tab = "live"
        self.last_tel = PiTelemetry()
        self.last_wifi = WifiReadOnlyState()
        self.last_captions: List[CaptionEntry] = []
        self._boot_screen: Optional[StartupLoadingScreen] = None
        self._in_section = False
        self._toast_expires_at = 0.0

    def compose(self) -> ComposeResult:
        yield ArrowTabBar()
        yield LoadingStatusBar()
        with Container(id="body"):
            yield LivePane(id="pane-live", classes="pane -visible")
            yield ConfigPane(self.cfg, id="pane-conf", classes="pane")
            yield PerfPane(id="pane-perf", classes="pane")
            yield WifiPane(id="pane-wifi", classes="pane")

    def on_mount(self) -> None:
        self._boot_screen = StartupLoadingScreen()
        self.push_screen(self._boot_screen)
        self._boot_hub()
        self.set_interval(0.5, self._poll_telemetry_tick)
        self.set_interval(2.5, self._poll_wifi_tick)

    @work(thread=True, exclusive=True, group="hub_boot")
    def _boot_hub(self) -> None:
        ok, msg = self.provider.boot()
        self.call_from_thread(self._after_boot_kickoff, ok, msg)

    def _after_boot_kickoff(self, ok: bool, msg: str) -> None:
        if not ok:
            self._dismiss_boot_screen()
            self._set_toast(f"ERR: {msg}")
        self._poll_all()

    def _dismiss_boot_screen(self) -> None:
        if self._boot_screen is not None:
            scr = self._boot_screen
            self._boot_screen = None
            try:
                scr.dismiss(None)
            except Exception:
                pass
            self._in_section = False
            self.query_one(ArrowTabBar).focus_active_tab()

    def _set_toast(self, msg: str) -> None:
        pass

    def _refresh_top_action(self) -> None:
        bar = self.query_one(ArrowTabBar)
        tel = self.last_tel
        bar.update_live_dot(tel.hub_status)

        if self.active_tab == "live":
            if tel.loading:
                bar.update_action("… LOAD", "load", actionable=False)
            elif tel.hub_running:
                bar.update_action("■ STOP", "live", actionable=True)
            else:
                bar.update_action("▶ GO LIVE", "ready", actionable=True)
        elif self.active_tab == "conf":
            if tel.loading:
                bar.update_action("… LOAD", "load", actionable=False)
            else:
                dirty = self.query_one("#pane-conf", ConfigPane).is_dirty()
                lbl = "✓ APPLY*" if dirty else "✓ APPLY"
                bar.update_action(lbl, "apply", actionable=True)
        elif self.active_tab == "perf":
            bar.update_action("↺ RESET", "reset", actionable=True)
        else:
            st = self.last_wifi
            cnt = len(st.devices)
            if st.ap_active:
                bar.update_action(f"● ON · {cnt}", "wifi-on", actionable=False)
            else:
                bar.update_action(f"○ OFF · {cnt}", "wifi-off", actionable=False)

    def action_switch_tab(self, tab_id: str) -> None:
        if self._boot_screen is not None:
            return
        self._switch_to(tab_id, enter_body=False)
        self.query_one(ArrowTabBar).set_active(tab_id, focus_tab=True)

    def _switch_to(self, tab_id: str, enter_body: bool = False) -> None:
        self.active_tab = tab_id
        for tid in ("live", "conf", "perf", "wifi"):
            self.query_one(f"#pane-{tid}").set_class(tid == tab_id, "-visible")
        self._refresh_top_action()
        if enter_body:
            self._enter_section()
        else:
            self._in_section = False

    def _enter_section(self) -> None:
        self._in_section = True
        if self.active_tab == "live":
            if not self.query_one(ArrowTabBar).focus_action():
                self._in_section = False
                self.query_one(ArrowTabBar).focus_active_tab()
        elif self.active_tab == "conf":
            self.query_one("#opt-mode", ModeToggleRow).focus()
        elif self.active_tab == "perf":
            # Focus stays off tab buttons while browsing the 3 perf pages
            self.set_focus(None)
            self._set_toast("◀/▶ Page   ↑ Top   Enter Reset")
        elif self.active_tab == "wifi":
            self.set_focus(None)
            self._set_toast("↑ Top   ◀/▶ Devices page")

    def _leave_section_to_top(self) -> None:
        self._in_section = False
        self.query_one(ArrowTabBar).focus_active_tab()
        self._set_toast(_DEFAULT_HINT)

    def on_arrow_tab_bar_tab_changed(self, event: ArrowTabBar.TabChanged) -> None:
        self._switch_to(event.tab_id, enter_body=event.enter_body)

    def on_config_pane_draft_changed(self, event: ConfigPane.DraftChanged) -> None:
        event.stop()
        self._refresh_top_action()

    def on_top_action_button_triggered(self, event: TopActionButton.Triggered) -> None:
        event.stop()
        if self.active_tab == "live":
            if self.last_tel.loading:
                return
            if self.last_tel.hub_running:
                self._run_hub_action("stop")
            else:
                self._run_hub_action("start", self.cfg)
        elif self.active_tab == "conf":
            if self.last_tel.loading:
                return
            conf_pane = self.query_one("#pane-conf", ConfigPane)
            self._run_hub_action("apply", conf_pane.draft.clone())
        elif self.active_tab == "perf":
            self.provider.reset_peaks()
            self._set_toast("Peak counters reset.")
            self._poll_telemetry_tick()

    # --- Paged section-locked arrow-key navigation ------------------------------------------------
    def on_key(self, event: events.Key) -> None:
        if len(self.screen_stack) > 1:
            return
        focused = self.focused
        if isinstance(focused, TabButton):
            return  # Top-most row: ArrowTabBar handles Left/Right tab switching & Down into section

        if event.key == "escape":
            event.stop()
            self._leave_section_to_top()
            return

        # Focused on the contextual top-right action button
        if isinstance(focused, TopActionButton):
            if event.key == "up":
                event.stop()
                self._leave_section_to_top()
            elif event.key == "left":
                event.stop()
                if self.active_tab == "conf":
                    self.query_one("#opt-mode", ModeToggleRow).focus()
                elif self.active_tab == "perf":
                    self.set_focus(None)
                else:
                    self._leave_section_to_top()
            elif event.key == "down":
                event.stop()
                if self.active_tab == "conf":
                    tiles = self.query_one("#pane-conf", ConfigPane).visible_tiles()
                    if tiles:
                        tiles[0].focus()
                elif self.active_tab == "perf":
                    self.set_focus(None)
            return

        # Section-specific paged navigation (never switches main tabs until Up reaches top-most row!)
        if self.active_tab == "conf":
            self._handle_conf_key(event)
        elif self.active_tab == "perf":
            self._handle_perf_key(event)
        elif self.active_tab == "wifi":
            self._handle_wifi_key(event)
        elif self.active_tab == "live":
            if event.key == "up":
                event.stop()
                self._leave_section_to_top()

    def _handle_conf_key(self, event: events.Key) -> None:
        conf = self.query_one("#pane-conf", ConfigPane)
        focused = self.focused

        if isinstance(focused, ModeToggleRow):
            if event.key == "up":
                event.stop()
                self._leave_section_to_top()
            elif event.key == "left":
                event.stop()
                if focused.mode != "text":
                    focused.toggle()
            elif event.key == "right":
                event.stop()
                if focused.mode != "audio":
                    focused.toggle()
                else:
                    self.query_one(ArrowTabBar).focus_action()
            elif event.key == "down":
                event.stop()
                tiles = conf.visible_tiles()
                if tiles:
                    tiles[0].focus()
            return

        if isinstance(focused, LanguageTile):
            tiles = conf.visible_tiles()
            if focused not in tiles:
                return
            idx = tiles.index(focused)
            if event.key == "right":
                event.stop()
                if idx % 2 == 0 and idx + 1 < len(tiles):
                    tiles[idx + 1].focus()
                elif conf.page + 1 < conf.total_pages:
                    conf.set_page(conf.page + 1, focus_slot=0)
                else:
                    self.query_one(ArrowTabBar).focus_action()
            elif event.key == "left":
                event.stop()
                if idx % 2 == 1:
                    tiles[idx - 1].focus()
                elif conf.page > 0:
                    conf.set_page(conf.page - 1, focus_slot=1)
            elif event.key == "down":
                event.stop()
                if idx + 2 < len(tiles):
                    tiles[idx + 2].focus()
                elif conf.page + 1 < conf.total_pages:
                    # Flip cleanly to the next full page of languages!
                    conf.set_page(conf.page + 1, focus_slot=(idx % 2))
            elif event.key == "up":
                event.stop()
                if idx - 2 >= 0:
                    tiles[idx - 2].focus()
                elif conf.page > 0:
                    # Flip cleanly back to previous full page (bottom row, same col)
                    prev_page = conf.page - 1
                    conf.set_page(prev_page)
                    prev_tiles = conf.visible_tiles()
                    col = idx % 2
                    target = len(prev_tiles) - 2 + col if len(prev_tiles) >= 2 else 0
                    prev_tiles[max(0, min(len(prev_tiles) - 1, target))].focus()
                else:
                    self.query_one("#opt-mode", ModeToggleRow).focus()
            return

    def _handle_perf_key(self, event: events.Key) -> None:
        perf = self.query_one("#pane-perf", PerfPane)
        if event.key in ("right", "down"):
            event.stop()
            if perf.page + 1 < len(perf.PAGE_NAMES):
                perf.set_page(perf.page + 1)
            elif event.key == "right":
                self.query_one(ArrowTabBar).focus_action()
        elif event.key == "left":
            event.stop()
            if perf.page > 0:
                perf.set_page(perf.page - 1)
        elif event.key == "up":
            event.stop()
            if perf.page > 0:
                perf.set_page(perf.page - 1)
            else:
                self._leave_section_to_top()

    def _handle_wifi_key(self, event: events.Key) -> None:
        wifi = self.query_one("#pane-wifi", WifiPane)
        if event.key in ("right", "down"):
            event.stop()
            if wifi.page + 1 < wifi.total_pages():
                wifi.set_page(wifi.page + 1)
        elif event.key == "left":
            event.stop()
            if wifi.page > 0:
                wifi.set_page(wifi.page - 1)
        elif event.key == "up":
            event.stop()
            if wifi.page > 0:
                wifi.set_page(wifi.page - 1)
            else:
                self._leave_section_to_top()

    # --- Background workers & telemetry polling ---------------------------------------------------
    @work(thread=True, exclusive=True, group="hub_ctrl")
    def _run_hub_action(self, action: str, cfg: Optional[HubConfigState] = None) -> None:
        if action == "stop":
            ok, msg = self.provider.stop_hub()
        elif action == "start" and cfg is not None:
            ok, msg = self.provider.start_hub(cfg)
        elif action == "apply" and cfg is not None:
            ok, msg = self.provider.apply_config(cfg)
        else:
            return
        new_cfg = self.provider.load_config()
        self.call_from_thread(self._after_hub_action, ok, msg, new_cfg)

    def _after_hub_action(self, ok: bool, msg: str, new_cfg: HubConfigState) -> None:
        self.cfg = new_cfg
        self.query_one("#pane-conf", ConfigPane).sync_applied(new_cfg)
        self._set_toast(msg if ok else f"ERR: {msg}")
        self._refresh_top_action()
        self._poll_telemetry_tick()

    @work(thread=True, exclusive=True, group="poll_tel")
    def _poll_telemetry_tick(self) -> None:
        tel = self.provider.poll_telemetry()
        caps = self.provider.poll_captions()
        self.call_from_thread(self._apply_telemetry, tel, caps)

    @work(thread=True, exclusive=True, group="poll_wifi")
    def _poll_wifi_tick(self) -> None:
        st = self.provider.poll_wifi()
        self.call_from_thread(self._apply_wifi, st)

    def _poll_all(self) -> None:
        self._poll_telemetry_tick()
        self._poll_wifi_tick()

    def _apply_telemetry(self, tel: PiTelemetry, caps: List[CaptionEntry]) -> None:
        was_loading = self.last_tel.loading
        self.last_tel = tel
        self.last_captions = caps

        if self._boot_screen is not None:
            if tel.asr_ready or tel.hub_status == "ERROR":
                self._dismiss_boot_screen()
            else:
                self._boot_screen.update_status(tel.loading_pct, tel.loading_msg)

        # Clear stale "Loading..." toast the instant load finishes
        if was_loading and not tel.loading and not tel.last_error:
            self._set_toast(_DEFAULT_HINT)

        self._refresh_top_action()

        show_reconfig_bar = (self._boot_screen is None) and tel.loading
        self.query_one(LoadingStatusBar).update_progress(
            show_reconfig_bar, pct=tel.loading_pct, msg=tel.loading_msg
        )

        self.query_one("#pane-live", LivePane).update_state(tel, self.cfg, caps)
        self.query_one("#pane-perf", PerfPane).update_state(tel)

    def _apply_wifi(self, st: WifiReadOnlyState) -> None:
        self.last_wifi = st
        self.query_one("#pane-wifi", WifiPane).update_state(st)
        if self.active_tab == "wifi":
            self._refresh_top_action()

    def on_unmount(self) -> None:
        self.provider.close()
