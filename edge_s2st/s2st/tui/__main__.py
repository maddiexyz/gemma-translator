"""CLI entry point for the Edge S2ST Hub TUI:

    python -m s2st.tui --mock                # interactive offline mock mode (PC or Pi)
    python -m s2st.tui --live                # live Raspberry Pi 5 hub controller + monitor
    python -m s2st.tui --live --input wav:/home/admin/s2st/data/eval/streams/svarah15m/stream.wav
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from s2st.tui.app import HubTuiApp
from s2st.tui.providers import MockProvider, PiLiveProvider


def main() -> None:
    ap = argparse.ArgumentParser(description="Edge S2ST Raspberry Pi 5 Hub Terminal UI")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="run with simulated Pi 5 / Wi-Fi / captions (no models)")
    mode.add_argument("--live", action="store_true", help="connect to live Pi 5 hardware, nmcli, and s2st.hub")
    ap.add_argument("--app-dir", default=None, help="path to edge_s2st app directory (default: auto)")
    ap.add_argument("--data-dir", default=None, help="path to models/eval data dir (default: ~/s2st/data)")
    ap.add_argument("--state-dir", default=None, help="directory for TUI config & hub logs (default: ~/s2st/tui_state)")
    ap.add_argument("--input", default=None, help="default audio input spec (e.g. alsa or wav:/path/to/stream.wav)")
    ap.add_argument("--web-demo", action="store_true", help="enable optional minimal web listener on port 8080")
    ap.add_argument("--web-demo-port", type=int, default=0, help="custom port for optional web-demo listener")
    a = ap.parse_args()

    web_port = a.web_demo_port or (8080 if a.web_demo else 0)
    if a.live and not a.mock:
        provider = PiLiveProvider(
            app_dir=a.app_dir,
            data_dir=a.data_dir,
            state_dir=a.state_dir,
            input_src=a.input,
            web_demo_port=web_port,
        )
    else:
        provider = MockProvider()

    HubTuiApp(provider=provider).run()


if __name__ == "__main__":
    main()
