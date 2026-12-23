"""Hub entry point: audio in -> streaming ASR -> segmenter -> NLLB (10 languages) -> per-language
UDP multicast (s2st.net.HubNet). No TTS on the hub. Also samples the hub's own resource use.

    python -m s2st.hub --input wav:PATH [--loops N] [--config cfg.json] [--log events.jsonl]
                       [--net-mode mcast|ucast] [--repeats 3] [--repeat-gap 0.03]
    python -m s2st.hub --input alsa[:DEVICE]          # on the Pi, from a USB microphone
    python -m s2st.hub --input speak --web-port 8080 [--demo-nodes swh_Latn@8081,...]   # demo (sim/run_demo.sh)

--web-port P  also run the web app on port P: English + translated captions straight from the hub
              (text only; the hub never synthesizes), the browser speaker page /speak (needed for
              --input speak) and /demo, one page with the speaker and every node's listener page.

Every second it logs ev="res": process RSS, cgroup memory.current (container/systemd slice), process
CPU seconds, per-pipeline-stage CPU seconds, network send queue and counters.
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from s2st.device import factories, load_config, run_alsa  # noqa: E402
from s2st.net import HubNet, TARGETS  # noqa: E402
from s2st.pipeline import SR, Pipeline  # noqa: E402


def proc_mem():
    d = {}
    try:
        for line in open("/proc/self/status"):
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmHWM"):
                d[k] = int(v.split()[0]) / 1024.0
    except OSError:
        pass
    return d


def cg_mb(name):
    try:
        v = open(f"/sys/fs/cgroup/{name}").read().strip()
        return int(v) / 2 ** 20 if v.isdigit() else None
    except OSError:
        return None


class Sampler(threading.Thread):
    def __init__(self, pipe, net, every=1.0):
        super().__init__(daemon=True, name="hub-sampler")
        self.pipe, self.net, self.every = pipe, net, every
        self.stop_ev = threading.Event()

    def run(self):
        while not self.stop_ev.wait(self.every):
            m = proc_mem()
            t = os.times()
            self.pipe.log(ev="res", rss_mb=round(m.get("VmRSS", 0), 1), hwm_mb=round(m.get("VmHWM", 0), 1),
                          cg_mb=round(cg_mb("memory.current") or 0, 1), cg_peak_mb=round(cg_mb("memory.peak") or 0, 1),
                          cpu_s=round(t.user + t.system, 2), stage_cpu_s=dict(getattr(self.pipe, "cpu", {}) or {}),
                          queues=self.pipe.queue_depths(), net=self.net.snapshot())


class Tee:
    """Pipeline publisher that sends to the nodes (HubNet) and, for the demo, to the web app."""

    def __init__(self, net, srv):
        self.net, self.srv = net, srv

    def publish_text(self, lang, seg_id, text, final, t_src_end, now):
        self.net.publish_text(lang, seg_id, text, final, t_src_end, now)
        self.srv.publish_text(lang, seg_id, text, final, t_src_end, now)

    def publish_en(self, seg_id, text, final, t_src_end=None, now=None):
        self.srv.publish_en(seg_id, text, final, t_src_end, now)

    def publish_audio(self, *a, **k):
        pass

    def audio_demand(self):
        return set()               # the hub never synthesizes

    def set_stats(self, *a, **k):
        pass


def start_web(port, demo_nodes, speaker_code, input_kind="speak"):
    """The broadcast web app plus /demo (sim/demo.html with the node list filled in)."""
    from aiohttp import web
    from server import BroadcastServer

    page = open(os.path.join(os.path.dirname(__file__), "..", "sim", "demo.html"), encoding="utf-8").read()
    nodes = []
    for item in filter(None, (x.strip() for x in (demo_nodes or "").split(","))):
        lang, _, p = item.partition("@")
        nodes.append({"lang": lang, "port": int(p)})
    page = page.replace("/*NODES*/[]", json.dumps(nodes)).replace("/*INPUT*/\"speak\"", json.dumps(input_kind))

    class DemoServer(BroadcastServer):
        def make_app(self):
            app = super().make_app()

            async def demo(request):
                # the demo page pre-fills the speaker code (same origin as /speak); demo use only
                html = page.replace("/*CODE*/\"\"", json.dumps(self.speaker_code))
                return web.Response(text=html, content_type="text/html", headers={"Cache-Control": "no-cache"})
            app.router.add_get("/demo", demo)
            return app

    return DemoServer(port=port, speaker_code=speaker_code or None, name="Hub").start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.environ.get("S2ST_INPUT") or (    # same rule as s2st.device
        "alsa:" + os.environ["S2ST_AUDIO_DEVICE"] if os.environ.get("S2ST_AUDIO_DEVICE") else "alsa"))
    ap.add_argument("--config", default=os.environ.get("S2ST_CONFIG"))
    ap.add_argument("--log", default=os.environ.get("S2ST_LOG"))
    ap.add_argument("--loops", type=int, default=1, help="wav input: play the file this many times")
    ap.add_argument("--net-mode", default=os.environ.get("NET_MODE", "mcast"), choices=["mcast", "ucast"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--repeat-gap", type=float, default=0.03)
    ap.add_argument("--tail-s", type=float, default=8.0, help="keep serving this long after the input ends")
    ap.add_argument("--max-s", type=float, default=None, help="wav input: use only the first S seconds")
    ap.add_argument("--web-port", type=int, default=int(os.environ.get("S2ST_WEB_PORT", "0")),
                    help="also serve the web app (captions, /speak, /demo) on this port; 0 = off")
    ap.add_argument("--demo-nodes", default="", help="for /demo: comma list LANG@PORT of node web pages")
    a = ap.parse_args()
    if a.input == "speak" and not a.web_port:
        a.web_port = 8080
    cfg = load_config(a.config)
    cfg.tts = None                                    # never synthesize on the hub
    if a.log:
        cfg.log_path = a.log
    asr_f, mt_f, _ = factories()
    t_load = time.time()
    pipe = Pipeline(cfg, publisher=None, asr_factory=asr_f, mt_factory=mt_f, tts_factory=None)
    net = HubNet(langs=cfg.langs or TARGETS, mode=a.net_mode, repeats=a.repeats, repeat_gap=a.repeat_gap,
                 log=pipe.log)
    pipe.pub = net
    srv = None
    if a.web_port:
        srv = start_web(a.web_port, a.demo_nodes, os.environ.get("S2ST_SPEAKER_CODE", ""),
                        "speak" if a.input == "speak" else "recording")
        pipe.pub = Tee(net, srv)
        srv.set_live(a.input != "speak")
    net.start()
    pipe.start()
    pipe.log(ev="hub_ready", load_s=round(time.time() - t_load, 2), mem=proc_mem(), cg_mb=cg_mb("memory.current"))
    samp = Sampler(pipe, net)
    samp.start()
    print("READY", json.dumps({"input": a.input, "net": a.net_mode, "ip": net.advertise_ip}), flush=True)
    if a.input.startswith("wav:"):
        import soundfile as sf
        x, sr = sf.read(a.input[4:], dtype="float32")
        assert sr == SR, f"need 16 kHz input, got {sr}"
        x = x if x.ndim == 1 else x.mean(axis=1)
        if a.max_s:
            x = x[:int(a.max_s * SR)]
        if a.loops > 1:
            x = np.concatenate([x] * a.loops)
        pipe.run_wav(x, realtime=True)
        time.sleep(a.tail_s)
        samp.stop_ev.set()
        pipe.log(ev="hub_end", net=net.snapshot(), mem=proc_mem(), cg_peak_mb=cg_mb("memory.peak"))
        net.close()
        print("DONE", flush=True)
        if srv is not None:            # demo: keep the pages up after the recording ends
            threading.Event().wait()
    elif a.input == "speak":
        print("SPEAKER_CODE", srv.speaker_code, flush=True)
        pipe.begin(realtime=True)
        sessions = {"n": 0}

        def on_pcm(b):
            pipe.feed(np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0)

        def on_state(live, info=None):
            if live:
                pipe.reanchor()            # audio clock starts at "now" (also for the first speaker)
                sessions["n"] += 1
            else:
                pipe.flush_silence(1.5)    # let the ASR emit and commit the last words
        srv.set_speak_sink(on_pcm, on_state)
        threading.Event().wait()
    else:
        run_alsa(pipe, a.input.split(":", 1)[1] if ":" in a.input else None)


if __name__ == "__main__":
    main()
