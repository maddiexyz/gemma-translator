"""Unit and Textual Pilot tests for CANONICAL_GROUPS, HubNet rebind/IP_MULTICAST_IF,
OGG/Opus audio_cast, small-screen (50x15 & 64x18) paged navigation, and top-right actions."""
import asyncio
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from s2st.net import CANONICAL_GROUPS, HubNet, TARGETS, default_groups
from s2st.tui.app import HubTuiApp
from s2st.tui.providers import MockProvider
from s2st.tui.screens import ConfigPane, LivePane, PerfPane, WifiPane
from s2st.tui.widgets import (
    ArrowTabBar,
    LanguageTile,
    LoadingStatusBar,
    ModeToggleRow,
    StartupLoadingScreen,
    TopActionButton,
)


# --- 1. Permanent Canonical Multicast Group & HubNet Rebind Tests ---------------------------------
def test_canonical_groups_never_shift_for_subsets():
    full = default_groups(TARGETS)
    assert full["fra_Latn"] == ("239.192.10.16", 5416)
    assert full["npi_Deva"] == ("239.192.10.11", 5411)
    assert full["vie_Latn"] == ("239.192.10.20", 5420)

    sub_fr = default_groups(["fra_Latn"])
    assert sub_fr["fra_Latn"] == CANONICAL_GROUPS["fra_Latn"] == ("239.192.10.16", 5416)


def test_hubnet_clean_close_and_rebind():
    """Verify persistent-ASR daemon can close and reopen HubNet on REPAIR_PORT without EADDRINUSE."""
    n1 = HubNet(langs=["fra_Latn"], mode="mcast", advertise_ip="127.0.0.1", bcast="text").start()
    n1.close()
    n2 = HubNet(langs=["npi_Deva", "fra_Latn"], mode="mcast", advertise_ip="127.0.0.1", bcast="audio").start()
    assert n2.bcast == "audio"
    n2.close()


# --- 2. OGG/Opus Audio Cast Round-Trip Tests ------------------------------------------------------
def test_opus_encode_decode_roundtrip():
    from s2st.audio_cast import OPUS_SR, decode_opus_chunk, encode_opus_chunk, parse_audio_packet

    sr = 22050
    t = np.linspace(0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    wav = (0.35 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    raw, enc_w, _ = encode_opus_chunk(wav, sr, cl=0.95)
    assert 200 < len(raw) < 6000
    assert enc_w >= 0.0

    pcm, dsr, dec_w, _ = decode_opus_chunk(raw)
    assert dsr == OPUS_SR
    assert pcm.dtype == np.int16
    assert abs(len(pcm) - OPUS_SR // 2) < 2000
    assert dec_w >= 0.0

    env = json.dumps({"k": "aud", "seg": 1, "ci": 0, "eos": False, "b64": "AA=="}, separators=(",", ":"))
    assert parse_audio_packet(env)["k"] == "aud"
    assert parse_audio_packet("Hello normal text") is None


# --- 3. Small-Screen (50x15 & 64x18) Paged Navigation & Contextual Top-Right Actions --------------
@pytest.mark.parametrize("size", [(50, 15), (64, 18)])
def test_tui_small_screen_paged_ui(size):
    async def run():
        prov = MockProvider(boot_s=0.25, reconfig_s=0.30)
        app = HubTuiApp(provider=prov)
        async with app.run_test(size=size) as pilot:
            # 1) Startup loading screen on boot
            await pilot.pause(0.05)
            assert isinstance(app.screen, StartupLoadingScreen)

            await pilot.pause(0.9)
            assert not isinstance(app.screen, StartupLoadingScreen)

            # Top-right on LIVE shows GO LIVE action button (no temperature!)
            act_txt = str(app.query_one("#top-action").render())
            assert "GO LIVE" in act_txt
            assert "°C" not in act_txt

            # Down from LIVE tab focuses top-right GO LIVE; Up returns to top bar
            await pilot.press("down")
            assert isinstance(app.focused, TopActionButton)
            await pilot.press("up")
            assert app.focused.id == "tab-live"

            # 2) Switch to CONF via top-most row only
            await pilot.press("right")
            assert app.active_tab == "conf"
            assert "APPLY" in str(app.query_one("#top-action").render())

            # Enter CONF body: ModeToggleRow -> Right toggles TEXT -> AUDIO
            await pilot.press("down")
            assert isinstance(app.focused, ModeToggleRow)
            assert app.focused.mode == "text"
            await pilot.press("right")
            await pilot.pause(0.05)
            conf_pane = app.query_one("#pane-conf", ConfigPane)
            assert conf_pane.draft.broadcast_mode == "audio"
            assert "APPLY*" in str(app.query_one("#top-action").render())

            # Down enters Page 1 of paged language grid (6 items: 3x2)
            await pilot.press("down")
            assert isinstance(app.focused, LanguageTile)
            assert conf_pane.page == 0
            assert app.focused.lang == TARGETS[0]
            # Left/Right stays inside CONF (does NOT switch main tabs!)
            await pilot.press("right")
            assert app.active_tab == "conf"
            assert app.focused.lang == TARGETS[1]

            # Down 3 times flips cleanly from Page 1 -> Page 2 (full page refresh!)
            await pilot.press("down", "down", "down")
            assert conf_pane.page == 1
            assert app.active_tab == "conf"
            assert app.focused.lang == TARGETS[7]  # col 1 of page 2 (mya_Mymr)
            await pilot.press("enter")
            await pilot.pause(0.05)
            assert "mya_Mymr" in conf_pane.draft.langs

            # Up flips cleanly back to Page 1 -> Up to ModeToggleRow -> Right to top-right APPLY
            await pilot.press("up")
            assert conf_pane.page == 0
            await pilot.press("up", "up", "up")
            assert isinstance(app.focused, ModeToggleRow)
            await pilot.press("right")  # already audio -> jumps to top-right APPLY!
            assert isinstance(app.focused, TopActionButton)
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert app.query_one(LoadingStatusBar).has_class("-visible")

            await pilot.pause(0.9)
            assert not app.query_one(LoadingStatusBar).has_class("-visible")
            assert prov.running is True
            assert prov.cfg.broadcast_mode == "audio"

            # Esc returns to top bar
            await pilot.press("escape")
            assert app.focused.id == "tab-conf"

            # 3) PERF: 3 sub-pages + top-right RESET
            await pilot.press("right")
            assert app.active_tab == "perf"
            assert "RESET" in str(app.query_one("#top-action").render())
            perf_pane = app.query_one("#pane-perf", PerfPane)
            assert perf_pane.page == 0
            await pilot.press("down")   # enter PERF section
            await pilot.press("right")  # page 1 -> 2 (CPU & RAM)
            assert app.active_tab == "perf"
            assert perf_pane.page == 1
            await pilot.press("right")  # page 2 -> 3 (PIPELINE)
            assert perf_pane.page == 2
            await pilot.press("left", "left", "up")  # back to page 0 then Up to top bar
            assert app.focused.id == "tab-perf"

            # 4) WI-FI: top-right shows AP ON + connected count; compact SSID/PASS + devices
            await pilot.press("right")
            assert app.active_tab == "wifi"
            top_wifi = str(app.query_one("#top-action").render())
            assert "ON" in top_wifi and "2" in top_wifi
            wifi_pane = app.query_one("#pane-wifi", WifiPane)
            creds_txt = str(wifi_pane.query_one("#wifi-creds").render())
            dev_txt = str(wifi_pane.query_one("#wifi-dev-list").render())
            assert "S2ST-Translate" in creds_txt
            assert "s2st2026" in creds_txt
            assert "node-french" in dev_txt

            # 5) Back to LIVE: shows language abbreviations + EN transcript ONLY (no translations), STOP in top-right
            await pilot.press("right")  # wraps WIFI -> LIVE
            assert app.active_tab == "live"
            assert "STOP" in str(app.query_one("#top-action").render())
            live_pane = app.query_one("#pane-live", LivePane)
            langs_txt = str(live_pane.query_one("#live-langs").render())
            assert "FR" in langs_txt and "NE" in langs_txt

            # Trigger STOP via top-right action button -> returns to GO LIVE (ASR still hot)
            await pilot.click("#top-action")
            await pilot.pause(0.2)
            assert prov.running is False
            assert prov.asr_ready is True
            assert "GO LIVE" in str(app.query_one("#top-action").render())

    asyncio.run(run())


# --- 4. Optional Web-Demo Server Tests (TEXT vs AUDIO routing) ------------------------------------
def test_web_demo_server_text_and_audio_modes():
    import aiohttp
    import struct
    from s2st.web_demo import WebDemoServer

    srv = WebDemoServer(port=18089, host="127.0.0.1").start()
    try:
        async def check():
            async with aiohttp.ClientSession() as sess:
                async with sess.get("http://127.0.0.1:18089/") as resp:
                    assert resp.status == 200
                    html = await resp.text()
                    assert "Tap to Listen" in html

                async with sess.ws_connect("http://127.0.0.1:18089/ws") as ws:
                    st = json.loads((await ws.receive()).data)
                    assert st["k"] == "state"

                    # Switch to LIVE TEXT mode with French + Nepali
                    srv.set_state("LIVE", "text", ["fra_Latn", "npi_Deva"])
                    st2 = json.loads((await ws.receive()).data)
                    assert st2["mode"] == "text"
                    assert [l["code"] for l in st2["langs"]] == ["fra_Latn", "npi_Deva"]

                    await ws.send_str(json.dumps({"k": "tune", "lang": "fra_Latn"}))
                    await asyncio.sleep(0.05)

                    # Untuned language is ignored; tuned French text arrives
                    srv.publish_text("npi_Deva", 1, "नमस्ते")
                    srv.publish_text("fra_Latn", 1, "Bonjour tout le monde")
                    msg = json.loads((await ws.receive()).data)
                    assert msg["k"] == "text"
                    assert msg["lang"] == "fra_Latn"
                    assert msg["text"] == "Bonjour tout le monde"

                    # Switch to LIVE AUDIO mode -> text suppressed, binary PCM arrives
                    srv.set_state("LIVE", "audio", ["fra_Latn"])
                    st3 = json.loads((await ws.receive()).data)
                    assert st3["mode"] == "audio"

                    srv.publish_text("fra_Latn", 2, "Should not send in audio mode")
                    wav = np.zeros(1024, dtype=np.float32)
                    srv.publish_pcm("fra_Latn", 2, wav, 22050)
                    raw = (await ws.receive()).data
                    assert isinstance(raw, (bytes, bytearray))
                    sr = struct.unpack("<I", raw[:4])[0]
                    assert sr == 22050
                    assert len(raw) == 4 + 1024 * 2

        asyncio.run(check())
    finally:
        srv.stop()
