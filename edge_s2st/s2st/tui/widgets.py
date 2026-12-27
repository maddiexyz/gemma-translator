"""Compact, small-screen-first (50x15 / 64x18) touch + arrow-key widgets for S2ST Hub."""
from typing import List, Tuple

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Static

from s2st.tui.models import LANG_META


def progress_bar(pct: int, width: int = 12) -> str:
    p = max(0, min(100, int(pct)))
    fill = int(round(p / 100.0 * width))
    return "█" * fill + "░" * (width - fill)


def page_dots(page: int, total: int) -> str:
    return " ".join("●" if i == page else "○" for i in range(max(1, total)))


class TabButton(Static):
    """Compact 1-row tappable + arrow-focusable tab button in the top bar."""

    can_focus = True

    class Selected(Message):
        def __init__(self, tab_id: str) -> None:
            super().__init__()
            self.tab_id = tab_id

    def __init__(self, tab_id: str, label: str) -> None:
        super().__init__(label, id=f"tab-{tab_id}", classes="tab-btn")
        self.tab_id = tab_id

    def set_active(self, active: bool) -> None:
        self.set_class(active, "-active")

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.focus()
        self.post_message(self.Selected(self.tab_id))

    def on_key(self, event: events.Key) -> None:
        if event.key in ("enter", "space"):
            event.stop()
            self.post_message(self.Selected(self.tab_id))


class TopActionButton(Static):
    """Contextual top-right action button (GO LIVE/STOP, APPLY, RESET) or status badge (WIFI)."""

    can_focus = True

    class Triggered(Message):
        pass

    def __init__(self) -> None:
        super().__init__("… LOAD", id="top-action", classes="-load")
        self.actionable = True

    def configure(self, label: str, style: str, actionable: bool = True) -> None:
        self.actionable = actionable
        self.can_focus = actionable
        self.update(label)
        self.remove_class("-live", "-ready", "-load", "-err", "-apply", "-reset", "-wifi-on", "-wifi-off")
        self.add_class(f"-{style}")

    def on_click(self, event: events.Click) -> None:
        if not self.actionable:
            return
        event.stop()
        self.focus()
        self.post_message(self.Triggered())

    def on_key(self, event: events.Key) -> None:
        if self.actionable and event.key in ("enter", "space"):
            event.stop()
            self.post_message(self.Triggered())


class ArrowTabBar(Horizontal):
    """Compact top navigation row + contextual top-right action/status slot."""

    TABS: List[Tuple[str, str]] = [
        ("live", "LIVE"),
        ("conf", "CONF"),
        ("perf", "PERF"),
        ("wifi", "WIFI"),
    ]

    class TabChanged(Message):
        def __init__(self, tab_id: str, enter_body: bool = False) -> None:
            super().__init__()
            self.tab_id = tab_id
            self.enter_body = enter_body

    def __init__(self) -> None:
        super().__init__(id="top-bar")
        self.active_tab = "live"

    def compose(self) -> ComposeResult:
        for tid, label in self.TABS:
            btn = TabButton(tid, label)
            if tid == self.active_tab:
                btn.set_active(True)
            yield btn
        yield TopActionButton()

    def set_active(self, tab_id: str, focus_tab: bool = False) -> None:
        self.active_tab = tab_id
        for tid, _ in self.TABS:
            btn = self.query_one(f"#tab-{tid}", TabButton)
            btn.set_active(tid == tab_id)
            if focus_tab and tid == tab_id:
                btn.focus()

    def update_live_dot(self, hub_status: str) -> None:
        """Show subtle live/loading/ready dot right on the LIVE tab so status is always visible."""
        btn = self.query_one("#tab-live", TabButton)
        if hub_status == "LIVE":
            btn.update("[bold #56d364]●[/]LIVE")
        elif hub_status == "LOADING":
            btn.update("[bold #f0b429]◐[/]LIVE")
        elif hub_status == "ERROR":
            btn.update("[bold #f85149]![/]LIVE")
        else:
            btn.update("[dim]○[/]LIVE")

    def update_action(self, label: str, style: str, actionable: bool = True) -> None:
        self.query_one("#top-action", TopActionButton).configure(label, style, actionable=actionable)

    def focus_active_tab(self) -> None:
        self.query_one(f"#tab-{self.active_tab}", TabButton).focus()

    def focus_action(self) -> bool:
        act = self.query_one("#top-action", TopActionButton)
        if act.actionable:
            act.focus()
            return True
        return False

    def on_tab_button_selected(self, event: TabButton.Selected) -> None:
        event.stop()
        self.set_active(event.tab_id)
        self.post_message(self.TabChanged(event.tab_id, enter_body=False))

    def on_key(self, event: events.Key) -> None:
        # Only intercept arrow keys when one of the 4 TabButtons has focus (not TopActionButton)
        if not isinstance(self.app.focused, TabButton):
            return
        ids = [t[0] for t in self.TABS]
        if self.active_tab not in ids:
            return
        idx = ids.index(self.active_tab)
        if event.key == "right":
            event.stop()
            nxt = ids[(idx + 1) % len(ids)]
            self.set_active(nxt, focus_tab=True)
            self.post_message(self.TabChanged(nxt, enter_body=False))
        elif event.key == "left":
            event.stop()
            prv = ids[(idx - 1) % len(ids)]
            self.set_active(prv, focus_tab=True)
            self.post_message(self.TabChanged(prv, enter_body=False))
        elif event.key in ("down", "enter"):
            event.stop()
            self.post_message(self.TabChanged(self.active_tab, enter_body=True))


class ModeToggleRow(Static):
    """Compact 1-row AUDIO / TEXT toggle (Enter/Space/Tap flips; Left/Right handled by app)."""

    can_focus = True

    class Changed(Message):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode

    def __init__(self, initial: str = "text", id: str = "opt-mode") -> None:
        super().__init__("", id=id, classes="mode-toggle")
        self.mode = initial if initial in ("text", "audio") else "text"

    def on_mount(self) -> None:
        self._refresh()

    def set_mode(self, mode: str) -> None:
        self.mode = mode if mode in ("text", "audio") else "text"
        self._refresh()

    def toggle(self) -> None:
        self.mode = "audio" if self.mode == "text" else "text"
        self._refresh()
        self.post_message(self.Changed(self.mode))

    def _refresh(self) -> None:
        if self.mode == "audio":
            aud = "[bold white on #1f5ca8] ● AUDIO [/]"
            txt = "[dim] ○ TEXT [/]"
        else:
            aud = "[dim] ○ AUDIO [/]"
            txt = "[bold white on #1f5ca8] ● TEXT [/]"
        self.update(f" Stream:  {txt}  {aud}")

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.focus()
        self.toggle()

    def on_key(self, event: events.Key) -> None:
        if event.key in ("enter", "space"):
            event.stop()
            self.toggle()


class LanguageTile(Static):
    """Compact 2-row selectable tile (no bulky box borders) for paged 2x3 language grid."""

    can_focus = True

    class Toggled(Message):
        def __init__(self, lang: str, selected: bool) -> None:
            super().__init__()
            self.lang = lang
            self.selected = selected

    def __init__(self, slot_idx: int) -> None:
        super().__init__("", id=f"lang-slot-{slot_idx}", classes="lang-tile")
        self.slot_idx = slot_idx
        self.lang = ""
        self.selected = False

    def bind_lang(self, lang: str, selected: bool) -> None:
        self.lang = lang
        self.selected = selected
        if not lang:
            self.can_focus = False
            self.display = False
            return
        self.can_focus = True
        self.display = True
        self._refresh_text()

    def toggle(self) -> None:
        if not self.lang:
            return
        self.selected = not self.selected
        self._refresh_text()
        self.post_message(self.Toggled(self.lang, self.selected))

    def _refresh_text(self) -> None:
        meta = LANG_META[self.lang]
        mark = "✓" if self.selected else " "
        short = meta["short"].upper()
        self.set_class(self.selected, "-checked")
        self.update(f" [{mark}] [b]{meta['name']}[/b] [dim]{short}[/dim]")

    def on_key(self, event: events.Key) -> None:
        if event.key in ("enter", "space"):
            event.stop()
            self.toggle()

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.focus()
        self.toggle()


class PagerBar(Static):
    """Clickable 1-row page indicator (tap left half = Prev, right half = Next)."""

    class StepPage(Message):
        def __init__(self, delta: int) -> None:
            super().__init__()
            self.delta = delta

    def __init__(self, id: str) -> None:
        super().__init__("", id=id, classes="pager-bar")

    def update_pager(self, page: int, total: int, hint: str = "") -> None:
        dots = page_dots(page, total)
        extra = f"   [dim]{hint}[/dim]" if hint else ""
        self.update(f" ◀  {dots}  ({page + 1}/{total})  ▶{extra}")

    def on_click(self, event: events.Click) -> None:
        event.stop()
        mid = max(10, self.size.width // 2)
        self.post_message(self.StepPage(-1 if event.x < mid else 1))


class LoadingStatusBar(Static):
    """Single-row docked loading bar shown below top bar ONLY during MT+TTS reload."""

    def __init__(self) -> None:
        super().__init__("", id="loading-bar")
        self._tick = 0

    def update_progress(self, visible: bool, pct: int = 0, msg: str = "") -> None:
        self.set_class(visible, "-visible")
        if not visible:
            return
        self._tick = (self._tick + 1) % 4
        spin = "⠋⠙⠹⠸"[self._tick]
        bar = progress_bar(pct, width=10)
        label = msg or "Loading models..."
        self.update(f" {spin} [{bar}] {pct:3d}% {label}")


class StartupLoadingScreen(ModalScreen[None]):
    """Compact full-screen startup screen shown on first boot while ASR loads."""

    def __init__(self) -> None:
        super().__init__()
        self._tick = 0

    def compose(self) -> ComposeResult:
        with Vertical(id="boot-box"):
            yield Static("[b]S2ST HUB[/b]", id="boot-title")
            yield Static("Loading speech transcription...", id="boot-step")
            yield Static("[███░░░░░░░░░]  15%", id="boot-bar")
            yield Static("[dim]First-boot setup[/dim]", id="boot-note")

    def update_status(self, pct: int, msg: str) -> None:
        self._tick = (self._tick + 1) % 4
        step = msg or "Loading speech transcription..."
        self.query_one("#boot-step", Static).update(step)
        self.query_one("#boot-bar", Static).update(f"[{progress_bar(pct, 16)}] {pct:3d}%")
