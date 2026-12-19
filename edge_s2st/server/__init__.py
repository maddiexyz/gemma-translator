"""edge_s2st broadcast server: live captions + speech to phone browsers over the device's Wi-Fi.

Public API (see server/app.py for the full docstrings, server/protocol.py for the wire format):
    BroadcastServer(cfg=None, **ServerConfig fields)
        .start() / .stop()                 run on an own event-loop thread
        await .start_async() / .stop_async()   run inside an existing asyncio loop
        .publish_en(seg_id, text, final, t_src_end=None, t_emit=None, **extra)
        .publish_text(lang, seg_id, text, final, t_src_end=None, t_emit=None, **extra)
        .publish_audio(lang, seg_id, pcm16, sample_rate, t_src_end=None, last=False, t_emit=None)
        .publish_notice(code, text=None, langs=None, **extra)
        .set_live(bool) / .set_stats(dict)
        .audio_demand() -> frozenset of channel ids with an audio subscriber
        .on_demand_change(callback) / .set_speak_sink(on_audio, on_state=None)
    ServerConfig, CHANNELS, TARGETS, Ring
"""
from .app import BroadcastServer
from .channels import CHANNELS, EN, IDS, TARGETS
from .config import ServerConfig
from .hub import Ring

__all__ = ["BroadcastServer", "ServerConfig", "CHANNELS", "EN", "IDS", "TARGETS", "Ring"]
