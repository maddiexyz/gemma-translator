"""The hub pipeline: audio -> streaming ASR -> segmenter -> NLLB (10 targets, one batch)
-> publisher (s2st.hub: s2st.net.HubNet text multicast to the nodes, plus the demo web app).
s2st.hub sets cfg.tts = None, so the hub never synthesizes; each node does its own speech
(sim/node.py). The optional TTS stage (cfg.tts) is used only by s2st.device, the earlier
single-box entry point (see HISTORY.md).

Threads, each pinned to its own cores BEFORE it builds its model (ONNX Runtime pool threads
inherit the creating thread's affinity):
  asr  consumes 16 kHz audio chunks, emits English words; the Segmenter cuts them into units
  mt   translates each unit into all target languages in one batched call; every language's
       final text is published the moment its batch row finishes (not when the slowest ends)
  tts  (single-box s2st.device only; not started when cfg.tts is None, as on the hub)
       one queue, oldest source segment first. For every item the predicted lateness
         late = (when its audio would start playing) - (when the speaker finished the segment)
       includes both the wait in the queue and the audio still playing for that language; above
       tts_rate_late_s the voice speaks faster, above tts_max_late_s the segment's audio is
       skipped (its text was already published). That bounds every language's audio lag
       (target speech runs 1.1-1.5x the English duration, so this is needed by design). In the
       hub-and-node design a similar skip rule runs on each node (sim/node.py --max-late-s).
All events go to a JSONL log with wall-clock and audio-clock times for scoring
(sim/analyze_run.py). The audio clock maps to wall time as wall = t0 + stream_t, valid for paced
input (live or a real-time file). Per-CPU /proc/stat counters are logged at start and end so
per-stage CPU (stages are pinned to distinct cores) includes ONNX Runtime's pool threads.
"""
import collections
import itertools
import json
import os
import queue
import threading
import time
import traceback
from dataclasses import dataclass

import numpy as np

from s2st.postproc import postprocess
from s2st.segmenter import Segmenter, Word

SR = 16000


@dataclass
class Config:
    langs: list = None                       # NLLB codes; default: the 10 targets
    asr: str = "nemotron-560"
    asr_threads: int = 1
    asr_cpus: tuple = None                   # e.g. (0,)
    asr_endpoint_s: float = 0.6              # ASR endpoint: decoded trailing silence after text (s)
    mt_dir: str = "/data/models/nllb600m-v3k3x"
    mt_variant: str = ".int8"
    mt_threads: int = 2
    mt_cpus: tuple = None                    # e.g. (1, 2)
    mt_spin: bool = True
    mt_partial_every: int = 0                # publish progressive partial text every k steps (0 = off)
    mt_context_n: int = 0                    # previous segments fed as decoder prefix (0 = off, 1 = prev 1)
    mt_context_mode: str = "all"             # "all" (mid+cross-sentence) or "midonly" (reset at . ? !)
    mt_context_max_tokens: int = 32          # max cross-sentence prefix tokens (keeps prefill fast & avoids split batch)
    mt_context_mid_max_tokens: int = 48      # max mid-sentence prefix tokens (clause continuations)
    mt_context_reset_s: float = 3.5          # reset MT context after this much silence between segments (s)
    mt_context_ban_eos: bool = True          # skip </s> & pure punctuation on step 0 using TopK(k=4)
    mt_context_strip_mid_punct: bool = True  # strip hallucinated trailing period on mid-sentence clauses
    tts: dict = None                         # {lang: voice variant}, in-process voices (s2st.device only); None = no TTS (the hub)
    tts_threads: int = 1
    tts_cpus: tuple = None                   # e.g. (3,)
    tts_max_late_s: float = 6.0              # skip a segment's audio if it would start later than this
    tts_rate_late_s: float = 2.5             # above this predicted lateness, speak faster
    tts_max_backlog_s: float = None          # deprecated (backlog-only rule); kept for old configs
    tts_rate_backlog_s: float = None         # deprecated
    tts_fast_scale: float = 0.8              # length scale used when late (1/0.8 = 1.25x speed)
    tts_stream: bool = True                  # decode in 32-frame windows: first audio after one window
    asr_nice: int = 0                        # per-thread nice (Linux); ORT pool threads inherit it
    mt_nice: int = 0
    tts_nice: int = 5                        # TTS yields to ASR and MT when they share cores
    seg_sentence: bool = True
    seg_pause_s: float = None                # audio-clock pause rule: off (see segmenter.py)
    seg_vad_s: float = None                  # Silero VAD hangover (s): commit as soon as speech has
                                             # ended AND the ASR has processed past that point
    vad_model: str = "/data/models/vad/silero_vad.onnx"
    seg_clause_min: int = None
    seg_max_words: int = 30
    chunk_s: float = 0.1
    log_path: str = None


class EventLog:
    """JSONL file log (complete) + a bounded in-memory tail for live statistics."""

    def __init__(self, path, keep=20000):
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8") if path else None
        self.lock = threading.Lock()
        self.events = collections.deque(maxlen=keep)

    def __call__(self, **ev):
        ev.setdefault("wall", time.time())
        with self.lock:
            self.events.append(ev)
            if self.f:
                self.f.write(json.dumps(ev, ensure_ascii=False) + "\n")
                self.f.flush()

    def tail(self, n):
        with self.lock:
            return list(self.events)[-n:]


def _pin(cpus, nice=0):
    if cpus:
        try:
            os.sched_setaffinity(0, set(cpus))     # Linux: applies to the calling thread
        except (AttributeError, OSError):
            pass
    if nice:
        try:   # lowering priority needs no privilege; per-thread on Linux, inherited by new threads
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), nice)
        except (AttributeError, OSError, PermissionError):
            pass


def cpu_jiffies():
    """{'cpuN': [user, nice, system, idle, iowait, irq, softirq, steal]} from /proc/stat."""
    out = {}
    try:
        for line in open("/proc/stat"):
            if line.startswith("cpu") and line[3:4].isdigit():
                p = line.split()
                out[p[0]] = [int(x) for x in p[1:9]]
    except OSError:
        pass
    return out


class NullPublisher:
    def publish_text(self, *a, **k): pass
    def publish_audio(self, *a, **k): pass
    def publish_en(self, *a, **k): pass
    def audio_demand(self): return set()
    def set_stats(self, *a, **k): pass


class Pipeline:
    def __init__(self, cfg: Config, publisher=None, asr_factory=None, mt_factory=None, tts_factory=None):
        from s2st.mt_nllb_ort2 import TARGETS
        self.cfg = cfg
        self.langs = cfg.langs or TARGETS
        self.pub = publisher or NullPublisher()
        self.log = EventLog(cfg.log_path)
        self.asr_factory, self.mt_factory, self.tts_factory = asr_factory, mt_factory, tts_factory
        self.audio_q = queue.Queue()
        self.mt_q = queue.Queue()
        self.tts_q = queue.PriorityQueue()
        self._tts_seq = itertools.count()     # tie-breaker: never compare (lang, text) or None
        self.t0 = None                       # wall time of stream t=0
        self.ready = {k: threading.Event() for k in ("asr", "mt", "tts")}
        self.errors = {}
        self.done = threading.Event()
        self.cpu = {}
        self.play_until = {}                 # lang -> wall time when queued audio ends
        self.forced_demand = None            # tests: languages to synthesize regardless of listeners
        self._t_audio = 0.0

    # ---- wall <-> stream ----------------------------------------------------------------
    def wall_of(self, stream_t):
        return self.t0 + stream_t

    def _fail(self, stage, e):
        self.errors[stage] = repr(e)
        self.log(ev="error", stage=stage, error=repr(e), tb=traceback.format_exc())

    # ---- ASR thread ---------------------------------------------------------------------
    def _asr_thread(self):
        try:
            self._asr_loop()
        except Exception as e:      # never leave MT waiting for an end marker that never comes
            self._fail("asr", e)
        finally:
            self.ready["asr"].set()
            self.cpu["asr_thread"] = time.thread_time()
            self.mt_q.put(None)

    def _asr_loop(self):
        c = self.cfg
        _pin(c.asr_cpus, c.asr_nice)
        try:
            asr = self.asr_factory(c.asr, c.asr_threads, c.asr_endpoint_s)
        except TypeError:
            asr = self.asr_factory(c.asr, c.asr_threads)
        seg = Segmenter(sentence=c.seg_sentence, pause_s=c.seg_pause_s,
                        clause_min=c.seg_clause_min, max_words=c.seg_max_words)
        vad = None
        if c.seg_vad_s:
            if hasattr(asr, "processed_s"):
                from s2st.asr import AGC
                vad = self._make_vad()
                vad_agc = AGC()              # same causal gain control as the ASR front end
            else:
                self.log(ev="warning", stage="asr",
                         msg=f"{c.asr} has no processed_s: VAD release disabled (endpoint only)")
        vad_ends = []                        # stream times where speech ended (Silero VAD)
        self.ready["asr"].set()
        tracker = WordTracker()
        while True:
            item = self.audio_q.get()
            if item is None:
                break
            chunk, t_end = item
            events = asr.accept(chunk)
            segs = []
            partial = None
            for ev in events:
                segs += seg.add_words(tracker.update(ev, t_end), t_end)
                if ev.get("type") == "final":
                    segs += seg.endpoint(t_end)
                    vad_ends.clear()
                elif ev.get("type") == "partial":
                    partial = True
            if vad is not None:
                vad.accept_waveform(np.ascontiguousarray(vad_agc(np.asarray(chunk, np.float32)), np.float32))
                while not vad.empty():
                    v = vad.front
                    vad_ends.append((v.start + len(v.samples)) / SR)
                    vad.pop()
                # speech ended at te and the encoder has decoded past it: words that ended before
                # the silence cannot grow any more, so release them and commit now instead of
                # waiting for the ASR endpoint. Words reaching past te + 0.25 s stay held back.
                while vad_ends and asr.processed_s >= vad_ends[0] + 0.08:
                    te = vad_ends.pop(0)
                    segs += seg.add_words(tracker.release(max_t_end=te + 0.25), t_end)
                    if seg.open and seg.open[-1].t_end <= te + 0.25 and not tracker.pending():
                        segs += [s._replace_reason("vad") for s in seg.endpoint(t_end)]
            segs += seg.tick(t_end)
            for s in segs:
                self._commit(s)
            if partial and seg.open:        # after the commits, so ids line up on listeners
                self.pub.publish_en(None, " ".join(w.text for w in seg.open), False, None, time.time())
        for ev in asr.finish():
            for s in seg.add_words(tracker.update(ev, self._t_audio), self._t_audio):
                self._commit(s)
        for s in seg.add_words(tracker.release(), self._t_audio) + seg.flush(self._t_audio):
            self._commit(s)

    def _make_vad(self):
        import sherpa_onnx
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = self.cfg.vad_model
        cfg.silero_vad.threshold = 0.5
        cfg.silero_vad.min_silence_duration = float(self.cfg.seg_vad_s)
        cfg.silero_vad.min_speech_duration = 0.1
        cfg.sample_rate = SR
        cfg.num_threads = 1
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)

    def _commit(self, s):
        if not s.text:
            return
        now = time.time()
        self.log(ev="commit", seg=s.id, text=s.text, reason=s.reason, t_commit_stream=s.t_commit,
                 t_last_word=s.t_last_end, t_first_word=s.t_first,
                 words=[[w.text, w.t_start, w.t_end] for w in s.words])
        self.pub.publish_en(s.id, s.text, True, self.wall_of(s.t_last_end), now)
        self.mt_q.put((s, now))

    # ---- MT thread ----------------------------------------------------------------------
    def _mt_thread(self):
        try:
            self._mt_loop()
        except Exception as e:
            self._fail("mt", e)
            while self.mt_q.get() is not None:      # drain so the ASR side can finish
                pass
        finally:
            self.ready["mt"].set()
            self.cpu["mt_thread"] = time.thread_time()
            self.tts_q.put((float("inf"), next(self._tts_seq), -1, None, None))

    def _mt_loop(self):
        c = self.cfg
        _pin(c.mt_cpus, c.mt_nice)
        mt = self.mt_factory(c)
        self.ready["mt"].set()
        ctx_hist = []                        # list of (src_text, {lang: [tok_ids]}, t_last_end)
        while True:
            item = self.mt_q.get()
            if item is None:
                break
            s, t_commit = item
            t_src_end = self.wall_of(s.t_last_end)
            demand = self.forced_demand if self.forced_demand is not None else self.pub.audio_demand()

            if c.mt_context_n > 0 and ctx_hist and c.mt_context_reset_s is not None:
                gap_s = s.t_first - ctx_hist[-1][2]
                if gap_s > c.mt_context_reset_s or gap_s < -1.0:
                    ctx_hist.clear()

            prev_src, prev_tgt = None, None
            if c.mt_context_n > 0 and ctx_hist and getattr(mt, "has_context", False):
                prev_src_cand = " ".join(x[0] for x in ctx_hist)
                prev_is_sent = bool(prev_src_cand.rstrip().endswith((".", "!", "?", "…")))
                if c.mt_context_mode == "midonly" and prev_is_sent:
                    ctx_hist.clear()
                else:
                    tok_cap = c.mt_context_max_tokens if prev_is_sent else c.mt_context_mid_max_tokens
                    cand = {}
                    for l in self.langs:
                        ids_l = []
                        ok = True
                        for x in ctx_hist:
                            if l not in x[1]:
                                ok = False
                                break
                            ids_l.extend(x[1][l])
                        if ok and 0 < len(ids_l):
                            cand[l] = ids_l
                    # Keep the whole B=10 batch unified: only use context if ALL languages exist and max len <= cap
                    if len(cand) == len(self.langs) and max(len(v) for v in cand.values()) <= tok_cap:
                        prev_src, prev_tgt = prev_src_cand, cand

            def on_step(lang, ids, finished, s=s, t_src_end=t_src_end, demand=demand):
                now = time.time()
                if finished:
                    txt = postprocess(lang, mt.detok(ids))   # e.g. Sinhala ZWJ restoration
                    self.log(ev="mt_final", seg=s.id, lang=lang, text=txt, t_src_end=t_src_end,
                             n_tok=len(ids))
                    self.pub.publish_text(lang, s.id, txt, True, t_src_end, now)
                    if c.tts and lang in c.tts and lang in demand and txt.strip():
                        self.tts_q.put((t_src_end, next(self._tts_seq), s.id, lang, txt))
                elif c.mt_partial_every and len(ids) % c.mt_partial_every == 0:
                    self.pub.publish_text(lang, s.id, mt.detok(ids), False, t_src_end, now)
            t_mt0 = time.time()
            kw = {}
            if prev_src is not None:
                kw = {"prev_src": prev_src, "prev_tgt": prev_tgt,
                      "ban_eos_step0": c.mt_context_ban_eos,
                      "strip_mid_punct": c.mt_context_strip_mid_punct}
            _, st = mt.translate(s.text, self.langs, return_stats=True, on_step=on_step, **kw)
            if c.mt_context_n > 0 and "tgt_ids" in st:
                max_store = max(c.mt_context_max_tokens, c.mt_context_mid_max_tokens)
                clean = {l: ids for l, ids in st["tgt_ids"].items()
                         if ids and str(st["stop"].get(l, "")).endswith("eos")
                         and len(ids) <= max_store}
                if len(clean) == len(self.langs):
                    ctx_hist.append((s.text, clean, s.t_last_end))
                    ctx_hist = ctx_hist[-c.mt_context_n:]
                else:
                    ctx_hist.clear()
            self.log(ev="mt_done", seg=s.id, t_start=t_mt0, wall_s=st["wall_s"], enc_s=st["enc_s"],
                     prefill_s=st.get("prefill_s", 0.0), prefill_T=st.get("prefill_T", 0),
                     steps=st["steps"], src_tokens=st["src_tokens"], tgt_tokens=st["tgt_tokens"],
                     stop=st["stop"], eos_banned=st.get("eos_banned", 0),
                     ctx_fallback=st.get("ctx_fallback", 0), queue_wait_s=t_mt0 - t_commit)

    # ---- TTS thread ---------------------------------------------------------------------
    def _tts_thread(self):
        try:
            self._tts_loop()
        except Exception as e:
            self._fail("tts", e)
        finally:
            self.ready["tts"].set()
            self.cpu["tts_thread"] = time.thread_time()

    def _tts_loop(self):
        c = self.cfg
        _pin(c.tts_cpus, c.tts_nice)
        voices = {l: self.tts_factory(l, v, c.tts_threads) for l, v in (c.tts or {}).items()}
        self.ready["tts"].set()
        while True:
            t_src_end, _, seg_id, lang, text = self.tts_q.get()
            if lang is None:
                break
            now = time.time()
            start_at = max(now, self.play_until.get(lang, now))
            late = start_at - t_src_end           # queue wait + audio still playing for this lang
            if late > c.tts_max_late_s:
                self.log(ev="tts_skip", seg=seg_id, lang=lang, late_s=late,
                         backlog_s=start_at - now, t_src_end=t_src_end)
                continue
            scale = c.tts_fast_scale if late > c.tts_rate_late_s else 1.0
            try:
                v = voices[lang]
                t_a = time.time()
                first = None
                total = 0.0
                gen = (((p, v.sample_rate) for p in v.synth_stream(text, length_scale=scale))
                       if c.tts_stream else v.synth_sentences(text, length_scale=scale))
                for pcm, sr in gen:
                    dur = len(pcm) / sr
                    total += dur
                    start = max(time.time(), self.play_until.get(lang, 0.0))
                    self.play_until[lang] = start + dur
                    if first is None:
                        first = time.time()
                        # play_start: when listeners actually hear it (after audio already queued)
                        self.log(ev="tts_first", seg=seg_id, lang=lang, t_src_end=t_src_end,
                                 late_s=late, scale=scale, play_start=start)
                    self.pub.publish_audio(lang, seg_id, pcm.tobytes(), sr, t_src_end, False)
                self.pub.publish_audio(lang, seg_id, b"", 0, t_src_end, True)
                self.log(ev="tts_done", seg=seg_id, lang=lang, synth_s=time.time() - t_a, audio_s=total,
                         t_first=first)
            except Exception as e:            # one bad item must not silence every language
                self.log(ev="error", stage="tts_item", seg=seg_id, lang=lang, error=repr(e),
                         tb=traceback.format_exc())

    # ---- driving ------------------------------------------------------------------------
    def start(self, timeout=600):
        self.threads = [threading.Thread(target=self._asr_thread, name="asr", daemon=True),
                        threading.Thread(target=self._mt_thread, name="mt", daemon=True)]
        if self.cfg.tts:
            self.threads.append(threading.Thread(target=self._tts_thread, name="tts", daemon=True))
        for t in self.threads:
            t.start()
        for k in ("asr", "mt") + (("tts",) if self.cfg.tts else ()):
            if not self.ready[k].wait(timeout):
                raise RuntimeError(f"stage {k} did not start within {timeout} s")
        if self.errors:
            raise RuntimeError(f"stage startup failed: {self.errors}")

    # live input (microphone / browser speaker): begin() once, feed() from the audio callback
    def begin(self, realtime=True):
        self._t_audio = 0.0
        self._n_fed = 0
        self._buf = np.zeros(0, np.float32)
        self.t0 = time.time()
        self.log(ev="start", t0=self.t0, realtime=realtime, cfg=self.cfg.__dict__,
                 cpu_jiffies=cpu_jiffies(), clk_tck=os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100)

    def reanchor(self):
        """Live input resumed after a gap (e.g. a new speaker session): map the current stream
        time to now, so wall = t0 + stream keeps meaning 'when this audio was spoken'."""
        self.t0 = time.time() - self._t_audio
        self.log(ev="reanchor", t0=self.t0, t_stream=self._t_audio)

    def feed(self, pcm_f32):
        """Append captured 16 kHz float32 audio; it is cut into chunk_s pieces for the ASR. The
        audio clock is the sample count, so stream time = samples / 16000 (wall = t0 + stream)."""
        n = int(self.cfg.chunk_s * SR)
        self._buf = np.concatenate([self._buf, np.asarray(pcm_f32, np.float32).reshape(-1)])
        while len(self._buf) >= n:
            piece, self._buf = self._buf[:n], self._buf[n:]
            self._n_fed += n
            self._t_audio = self._n_fed / SR
            self.audio_q.put((piece, self._t_audio))

    def flush_silence(self, seconds=1.5):
        """Speaker stopped: feed trailing silence so the ASR emits and commits its last words."""
        self.feed(np.zeros(int(seconds * SR), np.float32))

    def end(self):
        if len(self._buf):
            self._n_fed += len(self._buf)
            self._t_audio = self._n_fed / SR
            self.audio_q.put((self._buf, self._t_audio))
            self._buf = np.zeros(0, np.float32)
        self.audio_q.put(None)
        for t in self.threads:
            t.join()
        self.log(ev="end", cpu_thread_s=self.cpu, wall_s=time.time() - self.t0, errors=self.errors,
                 cpu_jiffies=cpu_jiffies())
        return self.log.tail(len(self.log.events))

    def run_wav(self, pcm_f32, realtime=True):
        """Feed a whole 16 kHz float32 signal as if spoken live (paced to the wall clock)."""
        n = int(self.cfg.chunk_s * SR)
        self.begin(realtime)
        for i in range(0, len(pcm_f32), n):
            if realtime:
                d = self.t0 + min(len(pcm_f32), i + n) / SR - time.time()
                if d > 0:
                    time.sleep(d)
            self.feed(pcm_f32[i:i + n])
        return self.end()

    def queue_depths(self):
        return {"asr": self.audio_q.qsize(), "mt": self.mt_q.qsize(), "tts": self.tts_q.qsize()}


class WordTracker:
    """Turns ASR events into NEW words. Supports two event styles:
      - events with 'words' [{w, t_start, t_end}] for the CURRENT utterance (cumulative), or
      - events with cumulative 'text' only (words get the event's t_audio as t_end).
    An event with type 'final' closes the current utterance (the next one starts empty)."""

    PUNCT_END = (".", "?", "!", ",", ";", ":", "…", '"', ")")

    def __init__(self):
        self.n_done = 0
        self.last_words = []
        self.last_t = 0.0

    def pending(self):
        return len(self.last_words) > self.n_done

    def release(self, max_t_end=None):
        """Release held-back words of the latest partial, in order, up to the first one that
        ends after max_t_end (used once speech is known to have ended and the ASR has decoded
        past it, so words that ended before the silence cannot grow any more)."""
        new = []
        for w in self.last_words[self.n_done:]:
            te = w.get("t_end", self.last_t)
            if max_t_end is not None and te > max_t_end:
                break
            new.append(Word(w["w"], te, w.get("t_start")))
        self.n_done += len(new)
        return new

    def update(self, ev, t_audio):
        words = ev.get("words")
        if words is None:
            toks = (ev.get("text") or "").split()
            words = [{"w": w, "t_start": None, "t_end": ev.get("t_audio", t_audio)} for w in toks]
        final = ev.get("type") == "final"
        # the last word of a partial may still grow by further sub-word tokens; it is complete
        # only if the event is final or the word ends with punctuation
        n_stable = len(words)
        if not final and words and not words[-1]["w"].endswith(self.PUNCT_END):
            n_stable -= 1
        new = [Word(w["w"], w.get("t_end", t_audio), w.get("t_start"))
               for w in words[self.n_done:n_stable]]
        self.n_done = max(self.n_done, n_stable)
        self.last_words, self.last_t = words, t_audio
        if final:
            self.n_done = 0
            self.last_words = []
        return new
