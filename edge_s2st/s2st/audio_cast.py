"""Promoted OGG/Opus streaming audio-multicast support for the hub and listener nodes.

Uses already-installed soundfile (libsndfile OGG/OPUS) + soxr (LQ 22050/16000 <-> 48000 Hz)
so no external ffmpeg/opusenc binaries are required. Each translated segment is synthesized
on the hub for the preselected language(s), encoded chunk-by-chunk to OGG/Opus (~26-31 kbps),
and transmitted over HubNet's permanent per-language UDP multicast groups with full heartbeat
and unicast NACK repair.
"""
import base64
import gc
import io
import json
import queue
import threading
import time

import numpy as np
import soundfile as sf
import soxr

from s2st.tts import PRIMARY, Voice

OPUS_SR = 48000

# Default hub audio-cast voices: Piper medium for the 7 Piper languages and int8-decoder MMS
# for Dzongkha, Malay, and Burmese (measured 2.0x faster than fp32 on Pi 5 ARM64 asimddp).
PRIMARY_AUDIO_VOICES = dict(PRIMARY)
PRIMARY_AUDIO_VOICES.update({
    "dzo_Tibt": "mms:dzo-int8dec",
    "zsm_Latn": "mms:zlm-int8dec",
    "mya_Mymr": "mms:mya-int8dec",
})

_WARMUP_TEXT = {
    "npi_Deva": "नमस्ते",
    "dzo_Tibt": "གསེར་གྱི་བྱ་",
    "urd_Arab": "سلام",
    "afr_Latn": "Hallo",
    "swh_Latn": "Habari",
    "fra_Latn": "Bonjour",
    "zsm_Latn": "Halo",
    "mya_Mymr": "ရွှေငှက်များ",
    "sin_Sinh": "ආයුබෝවන්",
    "vie_Latn": "Xin chào",
}


def encode_opus_chunk(pcm_f32, sr, cl=0.95):
    """Normalize a float32 mono chunk, resample to 48 kHz, and encode to OGG/Opus bytes."""
    t0 = time.perf_counter()
    c0 = time.thread_time()
    arr = np.asarray(pcm_f32, dtype=np.float32)
    m = float(np.max(np.abs(arr))) if arr.size else 0.0
    if m > 1e-8:
        arr = arr * (0.95 / m)
    w48 = soxr.resample(arr, int(sr), OPUS_SR, quality="LQ") if int(sr) != OPUS_SR else arr
    buf = io.BytesIO()
    sf.write(buf, w48, OPUS_SR, format="OGG", subtype="OPUS", compression_level=float(cl))
    raw = buf.getvalue()
    return raw, (time.perf_counter() - t0), (time.thread_time() - c0)


def decode_opus_chunk(raw):
    """Decode OGG/Opus bytes to int16 mono PCM at 48 kHz."""
    t0 = time.perf_counter()
    c0 = time.process_time()
    pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    return pcm, int(sr), (time.perf_counter() - t0), (time.process_time() - c0)


def parse_audio_packet(text):
    """Return parsed dict if `text` is an audio-cast JSON envelope (`aud` / `aud_eos`), else None."""
    if not text or not text.startswith('{"k":"aud'):
        return None
    try:
        d = json.loads(text)
    except Exception:
        return None
    if isinstance(d, dict) and d.get("k") in ("aud", "aud_eos"):
        return d
    return None


class AudioMulticastPublisher:
    """Pipeline publisher that synthesizes selected languages on the hub, Opus-encodes each
    streaming chunk, and multicasts over HubNet."""

    def __init__(self, net, log, tts_langs, tts_threads=1, tts_mode="grow128",
                 tts_workers=None, opus_cl=0.95, voice_overrides=None, on_progress=None,
                 on_pcm=None):
        self.net = net
        self.log = log or (lambda **k: None)
        self.tts_langs = list(tts_langs)
        self.tts_mode = tts_mode
        self.opus_cl = float(opus_cl)
        self.on_pcm = on_pcm
        self.voices = {}
        self.voice_locks = {}
        self.q = queue.Queue()
        self.stop_ev = threading.Event()
        self.cpu_lock = threading.Lock()
        self.tts_cpu_s = 0.0
        self.opus_cpu_s = 0.0
        self.tts_cpu_by_lang = {l: 0.0 for l in self.tts_langs}
        self.opus_cpu_by_lang = {l: 0.0 for l in self.tts_langs}
        self.opus_bytes_by_lang = {l: 0 for l in self.tts_langs}
        self.audio_s_by_lang = {l: 0.0 for l in self.tts_langs}
        self.segs_done_by_lang = {l: 0 for l in self.tts_langs}

        overrides = voice_overrides or {}
        t0 = time.perf_counter()
        total = len(self.tts_langs)
        for idx, lang in enumerate(self.tts_langs, 1):
            if on_progress is not None:
                try:
                    on_progress(idx, total, lang)
                except Exception:
                    pass
            vid = overrides.get(lang) or PRIMARY_AUDIO_VOICES.get(lang)
            v = Voice(lang, voice=vid, threads=int(tts_threads), mms_latin="native")
            wtxt = _WARMUP_TEXT.get(lang, "Hello")
            for _ in v.backend.chunks(wtxt):
                pass
            self.voices[lang] = v
            self.voice_locks[lang] = threading.Lock()
        encode_opus_chunk(np.zeros(4096, np.float32), 22050, cl=self.opus_cl)
        self.tts_load_s = time.perf_counter() - t0

        n_workers = tts_workers if tts_workers is not None else (1 if len(self.tts_langs) <= 1 else 2)
        self.workers = []
        for i in range(max(1, int(n_workers))):
            th = threading.Thread(target=self._worker, daemon=True, name=f"hub-tts-{i}")
            th.start()
            self.workers.append(th)

    def publish_text(self, lang, seg_id, text, final, t_src_end, now):
        if not final or not text or not text.strip():
            return
        if lang not in self.voices:
            return
        self.q.put((lang, seg_id, text, t_src_end, now, time.time()))

    def publish_en(self, *a, **k):
        pass

    def publish_audio(self, *a, **k):
        pass

    def audio_demand(self):
        return set()

    def set_stats(self, *a, **k):
        pass

    def queue_depth(self):
        return self.q.qsize()

    def _worker(self):
        while not self.stop_ev.is_set() or not self.q.empty():
            try:
                lang, seg_id, text, t_src_end, t_mt_done, t_enq = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._synth_and_send(lang, seg_id, text, t_src_end, t_mt_done, t_enq)
            except Exception as e:
                self.log(ev="tts_err", lang=lang, seg=seg_id, err=str(e))
            finally:
                self.q.task_done()

    def _synth_and_send(self, lang, seg_id, text, t_src_end, t_mt_done, t_enq):
        t_deq = time.time()
        qwait_s = t_deq - t_enq
        v = self.voices[lang]
        sr = v.sample_rate

        with self.voice_locks[lang]:
            t_s0 = time.perf_counter()
            c_tts_total = 0.0
            c_opus_total = 0.0
            opus_wall_total = 0.0
            total_samples = 0
            total_bytes = 0
            n_chunks = 0
            first_opus_enc_s = None
            t_chunk0_sent = None

            if self.tts_mode == "grow128":
                it = v.backend.chunks(text)
            else:
                def _one():
                    yield v.backend.audio(text)
                it = _one()

            c_before = time.thread_time()
            try:
                cur = next(it)
            except StopIteration:
                return
            c_tts_total += time.thread_time() - c_before
            ttfa_tts_s = time.perf_counter() - t_s0

            ci = 0
            while cur is not None:
                if self.on_pcm is not None:
                    try:
                        self.on_pcm(lang, seg_id, cur, sr)
                    except Exception:
                        pass
                dur_s = len(cur) / float(sr)
                raw, enc_w, enc_c = encode_opus_chunk(cur, sr, cl=self.opus_cl)
                opus_wall_total += enc_w
                c_opus_total += enc_c
                total_samples += len(cur)
                total_bytes += len(raw)

                t_send = time.time()
                if ci == 0:
                    first_opus_enc_s = enc_w
                    t_chunk0_sent = t_send

                payload = json.dumps({
                    "k": "aud",
                    "seg": seg_id,
                    "ci": ci,
                    "eos": (self.tts_mode == "whole"),
                    "sr": OPUS_SR,
                    "dur": round(dur_s, 4),
                    "t_src": round(t_src_end, 4) if t_src_end is not None else None,
                    "t_mt": round(t_mt_done, 4) if t_mt_done is not None else None,
                    "t_tx": round(t_send, 4),
                    "b64": base64.b64encode(raw).decode("ascii"),
                }, separators=(",", ":"))
                self.net.publish_text(lang, seg_id * 100 + ci, payload, True, t_src_end, t_send)
                n_chunks += 1
                ci += 1

                c_before = time.thread_time()
                try:
                    cur = next(it)
                except StopIteration:
                    cur = None
                c_tts_total += time.thread_time() - c_before

            if self.tts_mode != "whole":
                t_eos = time.time()
                eos_payload = json.dumps({
                    "k": "aud_eos",
                    "seg": seg_id,
                    "n_chunks": n_chunks,
                    "t_src": round(t_src_end, 4) if t_src_end is not None else None,
                }, separators=(",", ":"))
                self.net.publish_text(lang, seg_id * 100 + ci, eos_payload, True, t_src_end, t_eos)

            total_wall_s = time.perf_counter() - t_s0
            tts_wall_s = max(0.0, total_wall_s - opus_wall_total)
            aud_s = total_samples / float(sr) if sr else 0.0

        with self.cpu_lock:
            self.tts_cpu_s += c_tts_total
            self.opus_cpu_s += c_opus_total
            self.tts_cpu_by_lang[lang] += c_tts_total
            self.opus_cpu_by_lang[lang] += c_opus_total
            self.opus_bytes_by_lang[lang] += total_bytes
            self.audio_s_by_lang[lang] += aud_s
            self.segs_done_by_lang[lang] += 1

        self.log(
            ev="tts_seg",
            lang=lang,
            seg=seg_id,
            chars=len(text),
            n_chunks=n_chunks,
            audio_s=round(aud_s, 4),
            qwait_s=round(qwait_s, 4),
            ttfa_tts_s=round(ttfa_tts_s, 4),
            first_opus_enc_s=round(first_opus_enc_s or 0.0, 4),
            tts_wall_s=round(tts_wall_s, 4),
            opus_wall_s=round(opus_wall_total, 4),
            tts_cpu_s=round(c_tts_total, 4),
            opus_cpu_s=round(c_opus_total, 4),
            rtf=round(tts_wall_s / aud_s, 4) if aud_s > 0 else 0.0,
            opus_bytes=total_bytes,
            t_src_end=t_src_end,
            t_mt_done=t_mt_done,
            t_chunk0_sent=t_chunk0_sent,
        )

    def drain_and_stop(self):
        self.q.join()
        self.stop_ev.set()
        for th in self.workers:
            th.join(timeout=2.0)

    def stop_now(self):
        """Immediately stop workers without waiting for queued segments and free voice models."""
        self.stop_ev.set()
        while True:
            try:
                self.q.get_nowait()
                self.q.task_done()
            except queue.Empty:
                break
        for th in self.workers:
            th.join(timeout=2.0)
        self.voices.clear()
        self.voice_locks.clear()
        gc.collect()

    def summary(self):
        with self.cpu_lock:
            return {
                "tts_load_s": round(self.tts_load_s, 3),
                "tts_cpu_s": round(self.tts_cpu_s, 3),
                "opus_cpu_s": round(self.opus_cpu_s, 3),
                "tts_cpu_by_lang": {k: round(v, 3) for k, v in self.tts_cpu_by_lang.items()},
                "opus_cpu_by_lang": {k: round(v, 3) for k, v in self.opus_cpu_by_lang.items()},
                "opus_bytes_by_lang": dict(self.opus_bytes_by_lang),
                "audio_s_by_lang": {k: round(v, 2) for k, v in self.audio_s_by_lang.items()},
                "segs_done_by_lang": dict(self.segs_done_by_lang),
            }
