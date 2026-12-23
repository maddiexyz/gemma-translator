"""Run the web app with a synthetic pipeline (no ASR / MT / TTS models needed), to exercise the
pages and the protocol. It simulates what the earlier single-box pipeline (s2st.device: ASR, MT
and one TTS worker per language in one process, see HISTORY.md) published, with the same threading
shape. In the hub-and-node design the hub publishes text only and each node synthesizes its own
language; for that demo use sim/run_demo.sh.
  * "ASR" thread: English words arrive at --wps words/s as partials (publish_en final=False,
    with a stable-prefix hint), then a final with t_src_end = end of the utterance;
  * "MT" thread: after --mt-delay, one partial and one final translation per language;
  * one "TTS" worker per language: synthetic speech-like audio, duration proportional to the
    text, published in chunks with --tts-rtf x chunk duration of simulated synthesis time,
    at 16 kHz or 22.05 kHz depending on the language (both paths get exercised). By default
    audio is only produced for languages in audio_demand(), as s2st.device does.
Text: aligned FLORES-200 dev sentences (eng_Latn + the 10 targets) when --flores-dir exists, so
every script (Tibetan, Myanmar, Sinhala, Nastaliq, Devanagari) shows real text; otherwise built-in
English sentences with "[lang]" placeholders (not translations).
Telemetry: set_stats() is fed with numbers measured on this synthetic pipeline itself
(source "demo_publisher"), so the status page can be exercised.

    python -m server.demo_publisher --port 8080                       # endless demo
    python -m server.demo_publisher --segments 20 --speed 4 --linger 5  # finite test run
    python -m server.demo_publisher --speak-loopback                  # browser mic -> 'en' audio
"""
import argparse
import itertools
import logging
import math
import os
import queue
import random
import threading
import time

import numpy as np

from .app import BroadcastServer
from .channels import EN, TARGETS
from .config import ServerConfig
from .hub import Ring

log = logging.getLogger("s2st.demo")

FALLBACK_EN = [
    "Good morning everyone and thank you for coming today.",
    "The meeting will start in five minutes, please take your seats.",
    "Water and snacks are available at the back of the hall.",
    "If you need help, please ask one of the volunteers in blue shirts.",
    "We will now hear a short report about the new clinic.",
    "Please keep your phone on silent during the presentation.",
]
RATE = {t: (22050 if i % 2 == 0 else 16000) for i, t in enumerate(TARGETS)}
RATE[EN] = 16000
F0 = {t: 100.0 + 12.0 * i for i, t in enumerate([EN] + TARGETS)}


def load_text(flores_dir):
    if flores_dir and os.path.exists(os.path.join(flores_dir, "eng_Latn.dev")):
        split = os.path.basename(os.path.normpath(flores_dir))
        cols = {}
        for lang in ["eng_Latn"] + TARGETS:
            with open(os.path.join(flores_dir, f"{lang}.{split}"), encoding="utf-8") as f:
                cols[lang] = [ln.rstrip("\n") for ln in f]
        n = min(len(v) for v in cols.values())
        rows = [{"en": cols["eng_Latn"][i], **{t: cols[t][i] for t in TARGETS}} for i in range(n)]
        return rows, f"FLORES-200 {split} ({n} aligned sentences)"
    rows = [{"en": s, **{t: f"[{t}] {s}" for t in TARGETS}} for s in FALLBACK_EN]
    return rows, "built-in English sentences with [lang] placeholders"


def synth(text, sr, f0, rng):
    """Speech-like test signal: harmonic buzz with a 4 Hz syllable envelope (not speech)."""
    dur = min(6.0, max(0.6, 0.055 * len(text)))
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = f0 * (1.0 + 0.04 * np.sin(2 * math.pi * 0.6 * t + rng.random() * 6.28))
    ph = 2 * math.pi * np.cumsum(f) / sr
    sig = sum(a * np.sin(k * ph) for k, a in ((1, 1.0), (2, 0.5), (3, 0.35), (4, 0.2), (5, 0.12)))
    env = (0.55 - 0.45 * np.cos(2 * math.pi * 4.0 * t)) * np.minimum(1.0, np.minimum(t / 0.03, (dur - t) / 0.05))
    return np.clip(0.28 * sig / 2.17 * env * 32767, -32768, 32767).astype(np.int16)


class Demo:
    def __init__(self, srv, args):
        self.srv, self.a = srv, args
        self.rows, self.source = load_text(args.flores_dir)
        self.rng = random.Random(args.seed)
        self.mtq = queue.Queue()
        self.ttsq = {t: queue.Queue() for t in TARGETS}
        self.audio_langs = set(TARGETS) if args.audio_langs == "all" else set(args.audio_langs.split(",")) & set(TARGETS)
        self.r_en, self.r_mt, self.r_tts = Ring(), Ring(), Ring()
        self.stop = threading.Event()
        self.idle = threading.Event()
        self.mt = None
        if args.mt:
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
            from s2st.mt_nllb_ort2 import NLLBMultiORT2
            self.mt = NLLBMultiORT2(args.mt, threads=args.mt_threads)
            self.source += f" + live NLLB from {args.mt}"

    def sleep(self, s):
        if s > 0:
            self.stop.wait(s / self.a.speed)

    # ---------------------------------------------------------------- simulated ASR
    def asr(self):
        start = self.rng.randrange(len(self.rows)) if self.a.random_start else 0
        segs = itertools.count(1) if self.a.segments <= 0 else range(1, self.a.segments + 1)
        self.srv.set_live(True)
        for seg in segs:
            if self.stop.is_set():
                break
            row = self.rows[(start + seg - 1) % len(self.rows)]
            words = row["en"].split()
            for i in range(1, len(words) + 1):
                self.sleep(1.0 / self.a.wps)
                text = " ".join(words[:i])
                stable = len(" ".join(words[:i - 1])) if i > 1 else 0
                self.srv.publish_en(seg, text, final=False, t_src_end=time.time(), stable=stable)
            t_end = time.time()
            self.srv.publish_en(seg, row["en"], final=True, t_src_end=t_end)
            self.r_en.add(0.0)
            self.mtq.put((seg, row, t_end))
            self.sleep(self.a.pause)
        self.mtq.put(None)

    # ---------------------------------------------------------------- simulated MT
    def mt_worker(self):
        while True:
            job = self.mtq.get()
            if job is None:
                for q in self.ttsq.values():
                    q.put(None)
                return
            seg, row, t_end = job
            if self.mt is not None:
                tr = self.mt.translate(row["en"])
            else:
                self.sleep(self.a.mt_delay * 0.5)
                for t in TARGETS:            # streaming-MT style partial: a prefix of the sentence
                    txt = row[t]
                    self.srv.publish_text(t, seg, txt[: max(1, int(len(txt) * 0.6))], final=False, t_src_end=t_end)
                self.sleep(self.a.mt_delay * 0.5)
                tr = {t: row[t] for t in TARGETS}
            for t in TARGETS:
                self.srv.publish_text(t, seg, tr[t], final=True, t_src_end=t_end)
            self.r_mt.add(time.time() - t_end)
            for t in TARGETS:
                self.ttsq[t].put((seg, tr[t], t_end))

    # ---------------------------------------------------------------- simulated TTS, one per language
    def tts_worker(self, lang):
        rng = random.Random(hash(lang) & 0xFFFF)
        q = self.ttsq[lang]
        while True:
            job = q.get()
            if job is None:
                return
            seg, text, t_end = job
            if lang not in self.audio_langs:
                continue
            if self.a.respect_demand and lang not in self.srv.audio_demand():
                continue                          # nobody listens: skip synthesis (saves CPU)
            sr = RATE[lang]
            pcm = synth(text, sr, F0[lang], rng)
            chunk = int(self.a.chunk_s * sr)
            pieces = [pcm[i:i + chunk] for i in range(0, len(pcm), chunk)] or [pcm]
            for k, p in enumerate(pieces):
                self.sleep(len(p) / sr * self.a.tts_rtf)
                self.srv.publish_audio(lang, seg, p, sr, t_src_end=t_end, last=(k == len(pieces) - 1))
                if k == 0:
                    self.r_tts.add(time.time() - t_end)

    # ---------------------------------------------------------------- telemetry
    def stats_loop(self):
        while not self.stop.wait(1.0):
            ms = lambda r: r.summary(1000.0, 0)  # noqa: E731
            self.srv.set_stats({
                "source": "demo_publisher (synthetic pipeline; numbers describe this simulation)",
                "text_source": self.source,
                "stages": {
                    "asr_sim": {"queue": 0, **{k: v for k, v in ms(self.r_en).items()}},
                    "mt_sim": {"queue": self.mtq.qsize(), **ms(self.r_mt)},
                    "tts_sim": {"queue": sum(q.qsize() for q in self.ttsq.values()), **ms(self.r_tts)},
                },
                "audio_demand": sorted(self.srv.audio_demand()),
            })

    def run(self):
        log.info("demo text: %s", self.source)
        threads = [threading.Thread(target=self.asr, name="asr-sim", daemon=True),
                   threading.Thread(target=self.mt_worker, name="mt-sim", daemon=True),
                   threading.Thread(target=self.stats_loop, name="stats", daemon=True)]
        threads += [threading.Thread(target=self.tts_worker, args=(t,), name=f"tts-{t}", daemon=True) for t in TARGETS]
        for th in threads:
            th.start()
        for th in threads:
            if th.name != "stats":
                th.join()
        self.srv.set_live(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", type=int, default=0, help="utterances to publish (0 = endless)")
    ap.add_argument("--wps", type=float, default=2.6, help="simulated speaking rate, words per second")
    ap.add_argument("--pause", type=float, default=0.6, help="pause between utterances, s")
    ap.add_argument("--speed", type=float, default=1.0, help="divide every simulated delay by this")
    ap.add_argument("--mt-delay", type=float, default=0.25)
    ap.add_argument("--tts-rtf", type=float, default=0.25)
    ap.add_argument("--chunk-s", type=float, default=1.2, help="simulated TTS chunk length, s")
    ap.add_argument("--audio-langs", default="all", help="'all' or a comma list of NLLB codes")
    ap.add_argument("--respect-demand", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--flores-dir", default="/data/eval/flores200/dev")
    ap.add_argument("--random-start", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--start-delay", type=float, default=0.0, help="wait before publishing, s")
    ap.add_argument("--linger", type=float, default=0.0, help="keep serving after a finite run, s (-1 = forever)")
    ap.add_argument("--mt", default="", help="model dir for real NLLB translations (NLLBMultiORT2)")
    ap.add_argument("--mt-threads", type=int, default=4)
    ap.add_argument("--speak-loopback", action="store_true",
                    help="accept /ws/speak and republish the microphone audio on the 'en' channel")
    ServerConfig.add_arguments(ap)
    args = ap.parse_args()
    cfg = ServerConfig.from_env_and_args(args)
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    srv = BroadcastServer(cfg)
    if args.speak_loopback:
        box = {"seg": 10**6, "buf": bytearray()}

        def on_state(live, info):
            if live:
                box["seg"] += 1
                box["buf"] = bytearray()
            else:
                srv.publish_audio(EN, box["seg"], bytes(box["buf"]), 16000, last=True)
                box["buf"] = bytearray()

        def on_audio(pcm):                     # 20 ms packets in; 200 ms frames out (airtime)
            box["buf"] += pcm
            if len(box["buf"]) >= 6400:
                srv.publish_audio(EN, box["seg"], bytes(box["buf"]), 16000, t_src_end=time.time())
                box["buf"] = bytearray()
        srv.set_speak_sink(on_audio, on_state)
    srv.start()
    try:
        if args.start_delay > 0:
            time.sleep(args.start_delay)
        Demo(srv, args).run()
        if args.segments > 0:
            srv.publish_notice("session_end", "Demo finished")
            log.info("demo finished: %d segments", args.segments)
            if args.linger < 0:
                threading.Event().wait()
            time.sleep(args.linger)
        else:
            threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
