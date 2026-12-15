"""Whisper small.en through the backend's live path on the lecture stream, in real time.

The server code runs unchanged: backend/realtime.py Session._run_whole_clip (SpeechSegmenter
cuts at pauses / 8 s, one decode per utterance, self-paced partials about once a second,
backlog coalescing). Only send_threadsafe is replaced so events are logged instead of sent.
Audio: lecture/stream.wav, fed in 100 ms chunks at real-time pace.

Configs:
  --pause S     RT_SEGMENT_PAUSE (live default 0.45)
  --context     initial_prompt = the previous 1-2 final lines
  --filter      drop decoded segments Whisper itself marks as non-speech
                (no_speech_prob > 0.6 and avg_logprob < -1.0, Whisper's own rule) or very
                unlikely (avg_logprob < -1.5), and stock phantom lines ("thank you.",
                "thanks for watching", ...) when they are a whole utterance
The engine call is the same as backend/stt/engines/whisper_small.py (int8, beam 1, en,
without_timestamps, condition_on_previous_text=False, no VAD) plus the options above.

Writes runs_whisper/<name>.json: events (partial/final with wall time since start, final
audio span), segmenter cuts, decode busy time, peak RSS.
"""

import argparse
import json
import os
import queue
import re
import resource
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--pause", type=float, default=0.45)
ap.add_argument("--context", action="store_true")
ap.add_argument("--filter", action="store_true")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
os.environ["RT_SEGMENT_PAUSE"] = str(a.pause)     # read by realtime.py at import

import numpy as np               # noqa: E402
import soundfile as sf           # noqa: E402

sys.path.insert(0, "/app/backend")
import realtime                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000
CHUNK = SR // 10
PHANTOM = re.compile(r"^\s*(thank you|thanks for watching|thank you for watching|you|bye|"
                     r"please subscribe|thank you very much)[.!]*\s*$", re.I)


class Engine:
    streaming = False

    def __init__(self):
        from faster_whisper import WhisperModel
        self.m = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=a.threads)
        self.history = []
        self.busy = []
        self.dropped = []

    def transcribe(self, audio, dictionary=()):
        t = time.monotonic()
        prompt = " ".join(self.history[-2:]) if a.context and self.history else None
        segs, _ = self.m.transcribe(np.asarray(audio, np.float32), language="en", beam_size=1,
                                    without_timestamps=True, condition_on_previous_text=False,
                                    vad_filter=False, initial_prompt=prompt)
        out = []
        for s in segs:
            txt = s.text.strip()
            if a.filter and ((s.no_speech_prob > 0.6 and s.avg_logprob < -1.0) or s.avg_logprob < -1.5):
                self.dropped.append({"text": txt, "nsp": round(s.no_speech_prob, 3),
                                     "lp": round(s.avg_logprob, 3)})
                continue
            out.append(txt)
        text = " ".join(out).strip()
        if a.filter and PHANTOM.match(text):
            self.dropped.append({"text": text, "phantom": True})
            text = ""
        self.busy.append(time.monotonic() - t)
        return text


class Cuts(realtime.SpeechSegmenter):
    log = []

    def _cut(self, k):
        kind = "pause" if self.silence * 0.02 >= realtime.PAUSE_S else (
            "forced" if len(self.voiced) * 0.02 >= realtime.MAX_SEGMENT_S else "flush")
        seg, end, start = super()._cut(k)
        Cuts.log.append({"kind": kind, "audio_start": round(start, 3), "audio_end": round(end, 3)})
        return seg, end, start


def main():
    audio, _ = sf.read(os.path.join(HERE, "stream.wav"), dtype="float32")
    t_load = time.monotonic()
    eng = Engine()
    eng.transcribe(np.zeros(SR, np.float32))   # warm-up
    eng.busy.clear()
    eng.history.clear()
    load_s = time.monotonic() - t_load
    realtime.SpeechSegmenter = Cuts
    sess = realtime.Session(ws=None, loop=None, deps={"stt_dictionary": []},
                            msg={"session": "lec", "translate": False})
    events = []
    t0 = time.monotonic()

    def log(type_, **f):
        events.append({"t": round(time.monotonic() - t0, 4), "type": type_, **f})
        if type_ == "final" and a.context:
            eng.history.append(f.get("text", ""))

    sess.send_threadsafe = log
    put_wall = []

    def feeder():
        for i, s in enumerate(range(0, len(audio), CHUNK)):
            ch = audio[s:s + CHUNK]
            d = t0 + (s + len(ch)) / SR - time.monotonic()
            if d > 0:
                time.sleep(d)
            put_wall.append(round(time.monotonic() - t0, 4))
            sess.audio_q.put(ch)
        sess.audio_q.put(None)

    th = threading.Thread(target=feeder, daemon=True)
    th.start()
    sess._run_whole_clip(eng, threading.Lock())
    th.join()
    done = time.monotonic() - t0
    out = {"name": a.name, "pause_s": realtime.PAUSE_S, "max_segment_s": realtime.MAX_SEGMENT_S,
           "partial_s": realtime.PARTIAL_S, "context": a.context, "filter": a.filter, "threads": a.threads,
           "cpus": sorted(os.sched_getaffinity(0)), "load_s": round(load_s, 2),
           "audio_s": round(len(audio) / SR, 2), "tail_after_audio_s": round(done - len(audio) / SR, 2),
           "busy_s": round(sum(eng.busy), 2), "decode_calls": len(eng.busy),
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
           "dropped": eng.dropped, "cuts": Cuts.log, "put_wall": put_wall, "events": events}
    os.makedirs(os.path.join(HERE, "runs_whisper"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "runs_whisper", a.name + ".json"), "w"), ensure_ascii=False)
    print({k: v for k, v in out.items() if k not in ("events", "put_wall", "cuts", "dropped")},
          "finals", sum(e["type"] == "final" for e in events), "dropped", len(eng.dropped), flush=True)


if __name__ == "__main__":
    main()
