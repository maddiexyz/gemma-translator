"""Translation + speech worker for one output channel.

    ASR --G--> [queue] --> Opus-MT (CTranslate2 int8) --> Piper --S/A/E--> broker

Usage: python -m hub.worker --channel fr --lang fr

Every segment is translated and its text is always sent to listeners (S/E
frames). Lateness policy, TTS only: before speaking the oldest queued
segment the worker estimates the channel backlog

    backlog = (now - t_src_end)            how old the segment already is
            + unplayed audio already sent  the broker plays at 1x real time

If backlog > TTS_MAX_BACKLOG_S (default 5 s) the segment is not spoken: its
S frame carries "skipped": true and no audio follows. The skip is logged.
"""

import argparse
import collections
import glob
import json
import os
import socket
import threading
import time

from hub.common import (BROKER_SOCK, MODELS, JsonLog, connect_unix, env_f, env_i, frame, pin,
                        ports, recv_frame, say, worker_sock)


class Translator:
    """Opus-MT via CTranslate2: SentencePiece source.spm -> tokens + </s> ->
    translate -> target.spm decode (CTranslate2's documented Marian recipe)."""

    def __init__(self, lang, threads):
        import ctranslate2
        import sentencepiece as spm
        d = os.path.join(MODELS, f"opus-mt-en-{lang}")
        if not os.path.exists(os.path.join(d, "model.bin")):
            raise SystemExit(f"{d}/model.bin missing (run setup_models.sh)")
        self.model = ctranslate2.Translator(d, device="cpu", compute_type="int8",
                                            inter_threads=1, intra_threads=threads)
        self.sp_src = spm.SentencePieceProcessor(model_file=os.path.join(d, "source.spm"))
        self.sp_tgt = spm.SentencePieceProcessor(model_file=os.path.join(d, "target.spm"))
        self.beam = env_i("MT_BEAM", 4)

    def __call__(self, text):
        toks = self.sp_src.encode(text, out_type=str) + ["</s>"]
        res = self.model.translate_batch([toks], beam_size=self.beam, max_decoding_length=256)
        out = [t for t in res[0].hypotheses[0] if t != "</s>"]
        return self.sp_tgt.decode_pieces(out).strip()


class Tts:
    def __init__(self, lang, threads):
        import onnxruntime as ort
        from piper_tts import PiperVoice
        from piper_tts.config import PiperConfig
        found = glob.glob(os.path.join(MODELS, f"piper-{lang}", "*.onnx"))
        if not found:
            raise SystemExit(f"no Piper voice in {MODELS}/piper-{lang} (run setup_models.sh)")
        onnx = found[0]
        # Same construction as PiperVoice.load() (piper-tts 1.9.1), but with an
        # explicit ONNX thread budget instead of one sized from all host cores.
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        with open(onnx + ".json", encoding="utf-8") as f:
            config = PiperConfig.from_dict(json.load(f))
        self.voice = PiperVoice(config=config, session=ort.InferenceSession(
            onnx, sess_options=so, providers=["CPUExecutionProvider"]))
        self.sample_rate = self.voice.config.sample_rate
        self.name = os.path.basename(onnx)[:-5]

    def chunks(self, text):
        """Yield int16 PCM bytes, one chunk per sentence Piper finds."""
        for ch in self.voice.synthesize(text):
            yield ch.audio_int16_bytes


class Worker:
    def __init__(self, channel, lang):
        self.channel, self.lang = channel, lang
        self.cpus = pin("HUB_WORKER_CPUS", "4,6")
        self.mt_threads = env_i("HUB_MT_THREADS", 1)
        self.tts_threads = env_i("HUB_TTS_THREADS", 1)
        self.max_backlog = env_f("TTS_MAX_BACKLOG_S", 5.0)
        self.log = JsonLog(f"worker-{channel}.jsonl")
        self.q = collections.deque()
        self.cv = threading.Condition()
        self.play_end = 0.0
        self.n_skip = 0

    def load(self):
        t0 = time.time()
        self.mt = Translator(self.lang, self.mt_threads)
        t1 = time.time()
        self.tts = Tts(self.lang, self.tts_threads)
        t2 = time.time()
        for s in ("Hello, this is a warm-up sentence.", "The meeting starts at ten o'clock."):
            for _ in self.tts.chunks(self.mt(s)):
                pass
        t3 = time.time()
        say(self.channel, f"Opus-MT en-{self.lang} {t1-t0:.2f}s, Piper {self.tts.name} {t2-t1:.2f}s, "
                          f"warm-up {t3-t2:.2f}s | cpus={self.cpus} mt_threads={self.mt_threads} "
                          f"tts_threads={self.tts_threads} beam={self.mt.beam}")

    def serve_asr(self):
        path = worker_sock(self.channel)
        if os.path.exists(path):
            os.unlink(path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        srv.listen(2)
        say(self.channel, "READY: accepting segments from the ASR")
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self._read_asr, args=(conn,), daemon=True).start()

    def _read_asr(self, conn):
        while True:
            kind, msg = recv_frame(conn)
            if kind is None:
                return
            if kind == "G":
                msg["t_worker_recv"] = time.time()
                with self.cv:
                    self.q.append(msg)
                    self.cv.notify()

    def _next(self):
        with self.cv:
            while not self.q:
                self.cv.wait()
            msg = self.q.popleft()
            msg["queue_left"] = len(self.q)
            return msg

    def run(self):
        self.load()
        self.broker = connect_unix(BROKER_SOCK, "broker")
        self.broker.sendall(frame("R", {"channel": self.channel, "lang": self.lang,
                                        "port": ports().get(self.channel),
                                        "sample_rate": self.tts.sample_rate}))
        threading.Thread(target=self.serve_asr, daemon=True).start()
        sr = self.tts.sample_rate
        while True:
            msg = self._next()
            t_mt0 = time.time()
            tgt = self.mt(msg["text"])
            t_mt1 = time.time()
            hdr = {k: msg[k] for k in ("id", "session", "seq", "reason", "audio_start", "audio_end",
                                       "t_src_end", "t_first_token", "t_release", "t_worker_recv")}
            hdr.update(channel=self.channel, src_text=msg["text"], raw_src_text=msg.get("raw_text", msg["text"]),
                       text=tgt, t_mt_start=t_mt0,
                       t_mt_end=t_mt1, queue_left=msg["queue_left"], sample_rate=sr)
            now = time.time()
            playout = max(0.0, self.play_end - now)
            backlog = (now - msg["t_src_end"]) + playout
            rec = dict(id=msg["id"], src=msg["text"], text=tgt, mt_s=t_mt1 - t_mt0,
                       queue_wait_s=t_mt0 - msg["t_worker_recv"], backlog_s=backlog)
            if backlog > self.max_backlog:
                self.n_skip += 1
                hdr.update(skipped=True, backlog_s=round(backlog, 3), t_tts_first=None)
                self.broker.sendall(frame("S", hdr))
                self.broker.sendall(frame("E", {"id": msg["id"], "skipped": True, "audio_s": 0.0,
                                                "t_tts_end": time.time()}))
                self.log.write(event="tts_skipped", n_skipped=self.n_skip, playout_s=playout, **rec)
                say(self.channel, f"{msg['id']} TTS SKIPPED (backlog {backlog:.1f}s > "
                                  f"{self.max_backlog}s, {self.n_skip} so far) | {tgt}")
                continue
            n_samples, t_first = 0, None
            for pcm in self.tts.chunks(tgt):
                now = time.time()
                if t_first is None:
                    t_first = now
                    hdr.update(skipped=False, t_tts_first=now)
                    self.broker.sendall(frame("S", hdr))
                self.broker.sendall(frame("A", pcm))
                n_samples += len(pcm) // 2
                self.play_end = max(self.play_end, now) + len(pcm) / 2 / sr
            t_end = time.time()
            if t_first is None:  # empty translation: still deliver the text
                hdr.update(skipped=True, t_tts_first=None)
                self.broker.sendall(frame("S", hdr))
            self.broker.sendall(frame("E", {"id": msg["id"], "skipped": t_first is None,
                                            "audio_s": n_samples / sr, "t_tts_end": t_end}))
            self.log.write(event="spoken", tts_first_s=(t_first or t_end) - t_mt1,
                           tts_total_s=t_end - t_mt1, audio_s=n_samples / sr, **rec)
            say(self.channel, f"{msg['id']} mt {1000*(t_mt1-t_mt0):.0f}ms "
                              f"tts-first {1000*((t_first or t_end)-t_mt1):.0f}ms "
                              f"audio {n_samples/sr:.1f}s queue {msg['queue_left']} | {tgt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", required=True)
    ap.add_argument("--lang", required=True, choices=["fr", "de"])
    a = ap.parse_args()
    Worker(a.channel, a.lang).run()
