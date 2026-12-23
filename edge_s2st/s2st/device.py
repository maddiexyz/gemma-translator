"""Earlier single-box entry point (see HISTORY.md): one process runs the web app, the whole pipeline
(ASR, MT and every voice) and the audio input, and serves captions + audio to browsers. Superseded
by s2st.hub (hub: ASR + MT, text multicast) and sim/node.py (nodes: one voice each). main() still runs;
s2st.hub reuses this module's factories(), load_config() and run_alsa().
deploy/pi now runs s2st.hub (S2ST_MODULE=s2st.hub in deploy/pi/s2st.env).

    python -m s2st.device --input alsa[:DEVICE] | speak | wav:PATH  [--config cfg.json]
                          [--port 8080] [--log events.jsonl] [--no-server] [--fast]

--input alsa     USB microphone through sounddevice/PortAudio (resampled to 16 kHz if needed)
--input speak    the browser speaker page (/ws/speak) streams 16 kHz PCM from a browser
--input wav:P    a 16 kHz WAV played in real time (tests; --fast drops the pacing)
--config         JSON overriding s2st.pipeline.Config fields (CPU split, voices, segmenter, ...)
Environment (systemd /etc/default/s2st): S2ST_INPUT, S2ST_CONFIG, S2ST_PORT, S2ST_LOG.
"""
import argparse
import json
import os
import queue
import statistics
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from s2st.pipeline import SR, Config, Pipeline  # noqa: E402


def factories():
    from s2st.asr import StreamingASR
    from s2st.mt_nllb_ort3 import NLLBMultiORT3
    from s2st.tts import Voice

    def asr_f(name, threads, endpoint_s=0.6):
        # segmentation is the Segmenter's job: ASR endpointing only as a long safety net
        # agc: causal automatic gain control in front of the model (quiet mics / FLEURS-level input)
        # endpoint rule2: 0.6 s of decoded trailing silence after text ends an utterance
        return StreamingASR(name, threads=threads, endpoint=True, rule1_s=2.4, rule2_s=endpoint_s,
                            rule3_s=20.0, agc=True)

    def mt_f(c):
        return NLLBMultiORT3(c.mt_dir, threads=c.mt_threads, variant=c.mt_variant, spin=c.mt_spin)

    def tts_f(lang, variant, threads):
        return Voice(lang, variant, threads=threads)
    return asr_f, mt_f, tts_f


def load_config(path):
    c = Config()
    if path:
        for k, v in json.load(open(path)).items():
            if not hasattr(c, k):
                raise KeyError(f"unknown config field {k}")
            setattr(c, k, tuple(v) if k.endswith("_cpus") and v is not None else v)
    return c


class StatsFeeder(threading.Thread):
    """Every second: per-stage queue depths and rolling latency percentiles -> /status."""

    def __init__(self, pipe, srv):
        super().__init__(daemon=True)
        self.pipe, self.srv = pipe, srv

    def run(self):
        while not self.pipe.done.is_set():
            time.sleep(1.0)
            ev = self.pipe.log.tail(2000)
            lat = {}
            for e in ev:
                if e.get("ev") == "mt_final":
                    lat.setdefault(e["lang"], []).append(e["wall"] - e["t_src_end"])
            stats = {"stages": {k: {"queue": v} for k, v in self.pipe.queue_depths().items()},
                     "latency": {l: {"p50_ms": round(1000 * statistics.median(v)),
                                     "p90_ms": round(1000 * sorted(v)[int(0.9 * (len(v) - 1))])}
                                 for l, v in lat.items() if v}}
            try:
                self.srv.set_stats(stats)
            except Exception:
                pass


def run_alsa(pipe, device):
    """USB microphone through PortAudio. Captures at 16 kHz when the device allows it, else at its
    native rate with a continuous (stateful) resampler, so there are no block-edge clicks. The
    audio clock starts at the first captured block; overflows (dropped samples) are logged."""
    import sounddevice as sd
    if device is not None and str(device).isdigit():
        device = int(device)
    try:                                   # most USB mics capture 16 kHz natively
        sd.check_input_settings(device=device, channels=1, samplerate=SR, dtype="float32")
        sr_in = SR
    except Exception:                      # else capture at the device rate and resample
        sr_in = int(sd.query_devices(device, "input")["default_samplerate"])
    rs = None
    if sr_in != SR:
        import soxr
        rs = soxr.ResampleStream(sr_in, SR, 1, dtype="float32")
    q = queue.Queue()
    overflows = [0]

    def cb(indata, frames, t, status):
        if status.input_overflow:
            overflows[0] += 1
        q.put(indata[:, 0].copy())
    with sd.InputStream(device=device, channels=1, samplerate=sr_in, dtype="float32",
                        blocksize=int(sr_in * 0.05), callback=cb):
        first = q.get()
        pipe.begin(realtime=True)          # t0 = arrival of the first captured block
        pipe.log(ev="audio_input", device=str(device), samplerate=sr_in)
        x = first
        last_report = 0
        while True:
            pipe.feed(rs.resample_chunk(x) if rs is not None else x)
            if overflows[0] != last_report:
                last_report = overflows[0]
                pipe.log(ev="audio_overflow", count=last_report)
            x = q.get()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.environ.get("S2ST_INPUT") or (
        "alsa:" + os.environ["S2ST_AUDIO_DEVICE"] if os.environ.get("S2ST_AUDIO_DEVICE") else "alsa"))
    ap.add_argument("--config", default=os.environ.get("S2ST_CONFIG"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("S2ST_PORT", "8080")))
    ap.add_argument("--log", default=os.environ.get("S2ST_LOG"))
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--fast", action="store_true", help="wav input without real-time pacing")
    ap.add_argument("--force_tts", default=None,
                    help="comma list of languages to synthesize even without listeners (tests)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.log:
        cfg.log_path = a.log
    srv = None
    if not a.no_server:
        from server import BroadcastServer
        srv = BroadcastServer(port=a.port).start()
    asr_f, mt_f, tts_f = factories()
    pipe = Pipeline(cfg, publisher=srv, asr_factory=asr_f, mt_factory=mt_f, tts_factory=tts_f)
    if a.force_tts:
        pipe.forced_demand = set(a.force_tts.split(","))
    pipe.start()
    if srv is not None:
        StatsFeeder(pipe, srv).start()
        try:
            srv.set_live(True)
        except Exception:
            pass
    print("READY", json.dumps({"input": a.input, "asr": cfg.asr, "mt": cfg.mt_dir + cfg.mt_variant,
                               "tts": sorted((cfg.tts or {}).keys())}), flush=True)
    if a.input.startswith("wav:"):
        import soundfile as sf
        x, sr = sf.read(a.input[4:], dtype="float32")
        assert sr == SR, f"need 16 kHz input, got {sr}"
        pipe.run_wav(x if x.ndim == 1 else x.mean(axis=1), realtime=not a.fast)
        pipe.done.set()
        print("DONE", flush=True)
    elif a.input == "speak":
        pipe.begin(realtime=True)
        sessions = {"n": 0}

        def on_pcm(b):
            pipe.feed(np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0)

        def on_state(live, info=None):
            # the server calls on_state(live, info) when a speaker connects / disconnects
            if live:
                if sessions["n"]:
                    pipe.reanchor()        # resume the audio clock at "now" after a gap
                sessions["n"] += 1
            else:
                pipe.flush_silence(1.5)    # let the ASR emit and commit the last words
        srv.set_speak_sink(on_pcm, on_state)
        threading.Event().wait()
    else:
        dev = a.input.split(":", 1)[1] if ":" in a.input else None
        run_alsa(pipe, dev)


if __name__ == "__main__":
    main()
