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
import copy
import gc
import json
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from s2st.device import factories, load_config, run_alsa  # noqa: E402
from s2st.net import HubNet, TARGETS  # noqa: E402
from s2st.pipeline import EventLog, NullPublisher, SR, Pipeline, _pin  # noqa: E402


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


class _TextDemoTee:
    """Forwards final translated text to both HubNet (UDP multicast) and optional WebDemoServer."""

    def __init__(self, net, demo):
        self.net, self.demo = net, demo

    def publish_text(self, lang, seg_id, text, final, t_src_end, now):
        self.net.publish_text(lang, seg_id, text, final, t_src_end, now)
        if final:
            self.demo.publish_text(lang, seg_id, text)

    def publish_en(self, *a, **k):
        pass

    def publish_audio(self, *a, **k):
        pass

    def audio_demand(self):
        return set()

    def set_stats(self, *a, **k):
        pass


class HubDaemon:
    """Long-lived hub controller that loads ASR once on boot and reloads only MT + TTS on reconfig.

    Commands arrive on stdin as newline-delimited JSON:
      {"cmd": "reconfig", "broadcast": "text"|"audio", "langs": [...], "hub_ip": "10.42.0.1", ...}
      {"cmd": "stop"}
      {"cmd": "shutdown"}
    """

    def __init__(self, base_cfg, input_src, log_path, tts_mode="grow128", tts_threads=1,
                 tts_workers=None, opus_cl=0.95, loops=10, max_s=None, web_demo_port=0):
        self.base_cfg = base_cfg
        self.input_src = input_src
        self.log = EventLog(log_path)
        self.tts_mode = tts_mode
        self.tts_threads = tts_threads
        self.tts_workers = tts_workers
        self.opus_cl = opus_cl
        self.loops = loops
        self.max_s = max_s
        self.web_demo_port = int(web_demo_port or 0)
        self.web_demo = None

        self.asr_f, self.mt_f, _ = factories()
        self.asr = None
        self.wav_pcm = None

        self.pipe = None
        self.net = None
        self.audio_pub = None
        self.samp = None
        self.feed_stop = threading.Event()
        self.feed_thread = None

    def boot(self):
        """Load the transcription model (ASR) once on its pinned cores and pre-load WAV if used."""
        t0 = time.time()
        self.log(ev="boot_start", asr=self.base_cfg.asr)
        box = {}

        def _load_asr():
            try:
                _pin(self.base_cfg.asr_cpus, self.base_cfg.asr_nice)
                try:
                    box["asr"] = self.asr_f(self.base_cfg.asr, self.base_cfg.asr_threads,
                                            self.base_cfg.asr_endpoint_s)
                except TypeError:
                    box["asr"] = self.asr_f(self.base_cfg.asr, self.base_cfg.asr_threads)
            except Exception as e:
                box["err"] = e

        th = threading.Thread(target=_load_asr, name="asr-boot")
        th.start()
        th.join()
        if "err" in box:
            self.log(ev="hub_error", stage="asr_boot", error=str(box["err"]))
            raise box["err"]
        self.asr = box["asr"]

        if self.input_src.startswith("wav:"):
            import soundfile as sf
            x, sr = sf.read(self.input_src[4:], dtype="float32")
            assert sr == SR, f"need 16 kHz input, got {sr}"
            x = x if x.ndim == 1 else x.mean(axis=1)
            if self.max_s:
                x = x[:int(self.max_s * SR)]
            self.wav_pcm = np.ascontiguousarray(x, dtype=np.float32)

        load_s = round(time.time() - t0, 2)
        if self.web_demo_port > 0:
            from s2st.web_demo import WebDemoServer
            self.web_demo = WebDemoServer(port=self.web_demo_port).start()
            self.web_demo.set_state("READY", "text", list(self.base_cfg.langs or TARGETS))
        self.log(ev="asr_ready", load_s=load_s, web_demo_port=self.web_demo_port,
                 mem=proc_mem(), cg_mb=cg_mb("memory.current"))
        print("ASR_READY", json.dumps({"load_s": load_s, "input": self.input_src,
                                       "web_demo_port": self.web_demo_port}), flush=True)

    def _stop_active(self):
        self.feed_stop.set()
        if self.feed_thread is not None and self.feed_thread.is_alive():
            self.feed_thread.join(timeout=2.0)
        self.feed_thread = None

        if self.samp is not None:
            self.samp.stop_ev.set()
            self.samp = None

        if self.pipe is not None:
            self.pipe.pub = NullPublisher()
            try:
                self.pipe.end()
            except Exception:
                pass
            self.pipe = None

        if self.audio_pub is not None:
            try:
                self.audio_pub.stop_now()
            except Exception:
                pass
            self.audio_pub = None

        if self.net is not None:
            try:
                self.net.close()
            except Exception:
                pass
            self.net = None

        gc.collect()

    def _wav_loop(self, pipe, stop_ev):
        pcm = self.wav_pcm
        if pcm is None or len(pcm) == 0:
            return
        n = int(pipe.cfg.chunk_s * SR)
        pipe.begin(realtime=True)
        total_fed = 0
        while not stop_ev.is_set():
            for i in range(0, len(pcm), n):
                if stop_ev.is_set():
                    return
                chunk = pcm[i:i + n]
                total_fed += len(chunk)
                wait_s = pipe.t0 + (total_fed / SR) - time.time()
                if wait_s > 0:
                    if stop_ev.wait(wait_s):
                        return
                pipe.feed(chunk)

    def _alsa_loop(self, pipe, stop_ev):
        import queue as _q
        import sounddevice as sd
        dev = self.input_src.split(":", 1)[1] if ":" in self.input_src else None
        if dev is not None and str(dev).isdigit():
            dev = int(dev)
        try:
            sd.check_input_settings(device=dev, channels=1, samplerate=SR, dtype="float32")
            sr_in = SR
        except Exception:
            sr_in = int(sd.query_devices(dev, "input")["default_samplerate"])
        rs = None
        if sr_in != SR:
            import soxr
            rs = soxr.ResampleStream(sr_in, SR, 1, dtype="float32")
        aq = _q.Queue()

        def cb(indata, frames, t, status):
            if not stop_ev.is_set():
                aq.put(indata[:, 0].copy())

        with sd.InputStream(device=dev, channels=1, samplerate=sr_in, dtype="float32",
                            blocksize=int(sr_in * 0.05), callback=cb):
            pipe.begin(realtime=True)
            while not stop_ev.is_set():
                try:
                    x = aq.get(timeout=0.1)
                except _q.Empty:
                    continue
                pipe.feed(rs.resample_chunk(x) if rs is not None else x)

    def reconfig(self, msg):
        broadcast = msg.get("broadcast", "text")
        langs = list(msg.get("langs") or self.base_cfg.langs or TARGETS)
        net_mode = msg.get("net_mode", "mcast")
        tts_mode = msg.get("tts_mode", self.tts_mode)
        hub_ip = msg.get("hub_ip") or os.environ.get("HUB_IP")
        repeats = int(msg.get("repeats", 2 if broadcast == "audio" else 3))
        repeat_gap = float(msg.get("repeat_gap", 0.02 if broadcast == "audio" else 0.03))

        t0 = time.time()
        self.log(ev="reconfig_start", broadcast=broadcast, langs=langs, pct=10,
                 msg="Preparing models...")
        if self.web_demo is not None:
            self.web_demo.set_state("LOADING", broadcast, langs)
        try:
            self._stop_active()
            if broadcast == "off" or not langs:
                if self.web_demo is not None:
                    self.web_demo.set_state("READY", "text", [])
                self.log(ev="hub_stopped", mem=proc_mem())
                return

            # Reuse already-loaded ASR with a clean stream reset (0 ms model reload!)
            self.asr.reset()

            def _reuse_asr(*_a, **_k):
                return self.asr

            cfg = copy.deepcopy(self.base_cfg)
            cfg.langs = list(langs)
            cfg.tts = None
            cfg.log_path = None

            self.log(ev="reconfig_stage", stage="mt", pct=25, msg="Loading translation model...")
            t_mt0 = time.time()
            pipe = Pipeline(cfg, publisher=NullPublisher(), asr_factory=_reuse_asr,
                            mt_factory=self.mt_f, tts_factory=None)
            pipe.log = self.log
            pipe.start()
            mt_load_s = round(time.time() - t_mt0, 2)

            net = HubNet(langs=langs, mode=net_mode, repeats=repeats, repeat_gap=repeat_gap,
                         advertise_ip=hub_ip, log=self.log, bcast=broadcast)

            audio_pub = None
            tts_load_s = 0.0
            if broadcast == "audio":
                from s2st.audio_cast import AudioMulticastPublisher

                def _on_voice(idx, total, lang):
                    pct = 45 + int(45 * (idx - 1) / max(1, total))
                    self.log(ev="reconfig_stage", stage="tts", pct=pct,
                             msg=f"Loading voice {idx}/{total} ({lang})...")

                audio_pub = AudioMulticastPublisher(
                    net=net, log=self.log, tts_langs=langs,
                    tts_threads=self.tts_threads, tts_mode=tts_mode,
                    tts_workers=self.tts_workers, opus_cl=self.opus_cl,
                    on_progress=_on_voice,
                    on_pcm=self.web_demo.publish_pcm if self.web_demo is not None else None,
                )
                tts_load_s = round(audio_pub.tts_load_s, 2)

            if audio_pub is not None:
                pipe.pub = audio_pub
            elif self.web_demo is not None:
                pipe.pub = _TextDemoTee(net, self.web_demo)
            else:
                pipe.pub = net
            net.start()
            if self.web_demo is not None:
                self.web_demo.set_state("LIVE", broadcast, langs)

            self.pipe = pipe
            self.net = net
            self.audio_pub = audio_pub
            self.samp = Sampler(pipe, net)
            self.samp.start()

            self.feed_stop = threading.Event()
            if self.input_src.startswith("wav:"):
                self.feed_thread = threading.Thread(
                    target=self._wav_loop, args=(pipe, self.feed_stop),
                    daemon=True, name="hub-wav-feed",
                )
                self.feed_thread.start()
            else:
                self.feed_thread = threading.Thread(
                    target=self._alsa_loop, args=(pipe, self.feed_stop),
                    daemon=True, name="hub-alsa-feed",
                )
                self.feed_thread.start()

            self.log(ev="hub_ready", load_s=round(time.time() - t0, 2),
                     mt_load_s=mt_load_s, tts_load_s=tts_load_s,
                     broadcast=broadcast, langs=langs, ip=net.advertise_ip,
                     mem=proc_mem(), cg_mb=cg_mb("memory.current"))
            print("READY", json.dumps({"broadcast": broadcast, "langs": langs, "ip": net.advertise_ip}),
                  flush=True)
        except Exception as e:
            self._stop_active()
            self.log(ev="hub_error", stage="reconfig", error=str(e))
            print("ERROR", json.dumps({"error": str(e)}), flush=True)

    def run(self):
        self.boot()
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            cmd = msg.get("cmd")
            if cmd == "reconfig":
                self.reconfig(msg)
            elif cmd == "stop":
                self._stop_active()
                if self.web_demo is not None:
                    self.web_demo.set_state("READY", "text", list(self.base_cfg.langs or []))
                self.log(ev="hub_stopped", mem=proc_mem())
                print("STOPPED", flush=True)
            elif cmd == "shutdown":
                break
        self._stop_active()
        if self.web_demo is not None:
            self.web_demo.stop()
        self.log(ev="hub_end", mem=proc_mem(), cg_peak_mb=cg_mb("memory.peak"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.environ.get("S2ST_INPUT") or (    # same rule as s2st.device
        "alsa:" + os.environ["S2ST_AUDIO_DEVICE"] if os.environ.get("S2ST_AUDIO_DEVICE") else "alsa"))
    ap.add_argument("--config", default=os.environ.get("S2ST_CONFIG"))
    ap.add_argument("--log", default=os.environ.get("S2ST_LOG"))
    ap.add_argument("--loops", type=int, default=1, help="wav input: play the file this many times")
    ap.add_argument("--net-mode", default=os.environ.get("NET_MODE", "mcast"), choices=["mcast", "ucast"])
    ap.add_argument("--broadcast", default=os.environ.get("S2ST_BROADCAST", "text"), choices=["text", "audio"],
                    help="text = text multicast (no voices loaded); audio = on-hub TTS + OGG/Opus multicast")
    ap.add_argument("--tts-mode", default=os.environ.get("S2ST_TTS_MODE", "grow128"), choices=["grow128", "whole"])
    ap.add_argument("--tts-threads", type=int, default=int(os.environ.get("S2ST_TTS_THREADS", "1")))
    ap.add_argument("--tts-workers", type=int, default=None)
    ap.add_argument("--opus-cl", type=float, default=0.95)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--repeat-gap", type=float, default=0.03)
    ap.add_argument("--tail-s", type=float, default=8.0, help="keep serving this long after the input ends")
    ap.add_argument("--max-s", type=float, default=None, help="wav input: use only the first S seconds")
    ap.add_argument("--web-port", type=int, default=int(os.environ.get("S2ST_WEB_PORT", "0")),
                    help="also serve the web app (captions, /speak, /demo) on this port; 0 = off")
    ap.add_argument("--demo-nodes", default="", help="for /demo: comma list LANG@PORT of node web pages")
    ap.add_argument("--daemon", action="store_true",
                    help="persistent-ASR daemon mode: load ASR once, accept reconfig/stop JSON on stdin")
    ap.add_argument("--web-demo-port", type=int, default=int(os.environ.get("S2ST_WEB_DEMO_PORT", "0")),
                    help="optional minimal web-demo listener port for phones (0 = off)")
    a = ap.parse_args()
    if a.daemon:
        cfg = load_config(a.config)
        cfg.tts = None
        HubDaemon(
            base_cfg=cfg, input_src=a.input, log_path=a.log,
            tts_mode=a.tts_mode, tts_threads=a.tts_threads,
            tts_workers=a.tts_workers, opus_cl=a.opus_cl,
            loops=a.loops, max_s=a.max_s,
            web_demo_port=a.web_demo_port,
        ).run()
        return
    if a.input == "speak" and not a.web_port:
        a.web_port = 8080
    cfg = load_config(a.config)
    cfg.tts = None                                    # never synthesize on the hub
    if a.log:
        cfg.log_path = a.log
    asr_f, mt_f, _ = factories()
    t_load = time.time()
    langs = list(cfg.langs or TARGETS)
    pipe = Pipeline(cfg, publisher=None, asr_factory=asr_f, mt_factory=mt_f, tts_factory=None)
    net = HubNet(langs=langs, mode=a.net_mode, repeats=a.repeats, repeat_gap=a.repeat_gap,
                 log=pipe.log, bcast=a.broadcast)
    audio_pub = None
    if a.broadcast == "audio":
        from s2st.audio_cast import AudioMulticastPublisher
        audio_pub = AudioMulticastPublisher(
            net=net, log=pipe.log, tts_langs=langs,
            tts_threads=a.tts_threads, tts_mode=a.tts_mode,
            tts_workers=a.tts_workers, opus_cl=a.opus_cl,
        )
        base_pub = audio_pub
    else:
        base_pub = net
    pipe.pub = base_pub
    srv = None
    if a.web_port:
        srv = start_web(a.web_port, a.demo_nodes, os.environ.get("S2ST_SPEAKER_CODE", ""),
                        "speak" if a.input == "speak" else "recording")
        pipe.pub = Tee(base_pub, srv)
        srv.set_live(a.input != "speak")
    net.start()
    pipe.start()
    pipe.log(ev="hub_ready", load_s=round(time.time() - t_load, 2), broadcast=a.broadcast,
             tts_load_s=round(audio_pub.tts_load_s, 2) if audio_pub else 0.0,
             langs=langs, mem=proc_mem(), cg_mb=cg_mb("memory.current"))
    samp = Sampler(pipe, net)
    samp.start()
    print("READY", json.dumps({"input": a.input, "net": a.net_mode, "broadcast": a.broadcast,
                               "langs": langs, "ip": net.advertise_ip}), flush=True)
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
        if audio_pub is not None:
            audio_pub.drain_and_stop()
        time.sleep(a.tail_s)
        samp.stop_ev.set()
        pipe.log(ev="hub_end", net=net.snapshot(),
                 tts_summary=audio_pub.summary() if audio_pub else None,
                 mem=proc_mem(), cg_peak_mb=cg_mb("memory.peak"))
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
