"""ASR process: :9001 audio in -> Nemotron streaming (one continuous stream,
caches kept) -> committed words -> released segments -> FR/DE workers.

Input protocol on :9001: raw TCP, little-endian signed 16-bit PCM, 16 kHz,
mono, no header. One connection = one speaker session; closing it flushes
and releases the last words. One speaker at a time: a second connection that
sends audio while a session is active is closed. A connection that sends no
bytes (the healthcheck probe) is ignored.

Feeding (no per-utterance clips):
  * Audio is cut into 20 ms frames; an energy gate (adaptive noise floor,
    same rule as backend/realtime.py's SpeechSegmenter) marks voiced frames.
  * While the speaker talks, every frame - including short pauses - goes to
    the model in fixed chunks of ASR_CHUNK_MS (560 ms = one encoder step;
    1120 ms = two encoder steps per feed, see README).
  * When the gate has seen ASR_PAUSE_S of silence, the pending audio plus
    ASR_FLUSH_S of digital silence is fed to flush the last tokens (rounded
    up so the last real sample is inside a completed encoder chunk). Then
    nothing is fed until speech returns: the last ASR_PREROLL_S of audio is
    fed first so word onsets are not cut.
  * Decoder/encoder state is kept for the whole session. ASR_RESET_S=0 (the
    default since v3) never resets it on silence; a value > 0 resets after a
    pause that long. Measured on 122 isolated one-word Svarah clips: a fresh
    state per utterance returned nothing for 99 of them, one continuous state
    for far fewer (see README "v3 fixes").
  * ASR_FEED_MODE=continuous (optional) feeds every frame, silence included,
    so real silence flushes the last word; the pause commit/release is then
    deferred until ASR_FLUSH_S of real audio after speech has been decoded.
  * GATE_MODE=silero (optional) uses the Silero VAD shipped with the Nemotron
    export instead of the energy gate for speech/pause decisions.

Words and segments:
  * Every emitted token is logged (asr_tokens.jsonl) with wall time and
    session time. Greedy RNN-T only appends tokens; the process still checks
    that earlier tokens never change and logs a WARNING if they do.
  * A word (SentencePiece pieces from one '▁' to the next) is committed when
    the next word starts, when it ends with sentence punctuation, after
    ASR_WORD_TIMEOUT_S without a new token, or at a pause flush.
  * Committed words are released to translation as one segment at the first
    of: a word ending in . ? ! (SEG_PUNCT=1; the model emits punctuation),
    a pause flush, SEG_MAX_WORDS words, or SEG_MAX_AGE_S since the segment's
    first word was emitted.
"""

import bisect
import collections
import os
import queue
import re
import socket
import threading
import time

import numpy as np

from hub.common import (JsonLog, MODELS, channels, connect_unix, env_b, env_f, env_i, frame,
                        pin, say, worker_sock)
from hub.nemotron import CHUNK_SAMPLES, ENC_FRAME_SAMPLES, HALF, HOP, SAMPLE_RATE, Nemotron

PROC = "asr"
FRAME = 320  # 20 ms
SENT_END = re.compile(r"[.?!][\"')\]]*$")
HAS_ALNUM = re.compile(r"[^\W_]")


class Gate:
    """Energy gate on 20 ms frames (rule copied from SpeechSegmenter)."""

    def __init__(self, min_rms, mult):
        self.noise = 0.005
        self.min_rms, self.mult = min_rms, mult

    def __call__(self, x):
        r = float(np.sqrt(np.mean(x * x)))
        v = r > max(self.min_rms, self.noise * self.mult)
        self.noise += (0.05 if r < self.noise else 0.0005) * (r - self.noise)
        return v


class SileroGate:
    """Silero VAD v5 (silero_vad.onnx from the Nemotron export) on 20 ms frames.

    The model takes 512 new samples (32 ms) plus the previous 64 samples of
    context, a [2,1,128] state and sr=16000, and returns a speech probability.
    Each 20 ms frame gets the latest probability, with hysteresis: voiced once
    p >= threshold, unvoiced again once p < threshold - 0.15 (Silero's own
    default offset).
    """

    WIN, CTX = 512, 64

    def __init__(self, path, threshold):
        import onnxruntime as ort
        if not os.path.exists(path):
            raise SystemExit(f"GATE_MODE=silero but {path} is missing (run setup_models.sh)")
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        self.s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        self.on, self.off = threshold, max(0.01, threshold - 0.15)
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros(self.CTX, np.float32)
        self.buf = np.zeros(0, np.float32)
        self.sr = np.array(SAMPLE_RATE, np.int64)
        self.voiced = False
        self.p = 0.0

    def __call__(self, x):
        self.buf = np.concatenate([self.buf, x])
        while len(self.buf) >= self.WIN:
            chunk, self.buf = self.buf[:self.WIN], self.buf[self.WIN:]
            inp = np.concatenate([self.ctx, chunk])[None]
            out, self.state = self.s.run(None, {"input": inp, "state": self.state, "sr": self.sr})
            self.ctx = chunk[-self.CTX:]
            self.p = float(out[0, 0])
            self.voiced = self.p >= (self.off if self.voiced else self.on)
        return self.voiced


class TimeMap:
    """Stream sample index (what the model saw) -> session time (what the
    speaker said). Flush silence maps to the last real sample before it."""

    def __init__(self):
        self.starts, self.spans = [], []   # stream start; (n, session_t0 or None)

    def add(self, stream_start, n, session_t0):
        self.starts.append(stream_start)
        self.spans.append((n, session_t0))
        if len(self.starts) > 4000:
            del self.starts[:2000], self.spans[:2000]

    def __call__(self, sample):
        i = max(0, bisect.bisect_right(self.starts, sample) - 1)
        while i >= 0:
            n, t0 = self.spans[i]
            if t0 is not None:
                off = min(sample - self.starts[i], n)
                return t0 + max(0, off) / SAMPLE_RATE
            i -= 1
        return 0.0


class Word:
    def __init__(self, text, t_audio, wall):
        self.text = text
        self.a_start = self.a_end = t_audio
        self.t_first = self.t_last = wall

    def add(self, piece, t_audio, wall):
        self.text += piece
        self.a_end = t_audio
        self.t_last = wall


class Asr:
    def __init__(self):
        self.cpus = pin("HUB_ASR_CPUS", "0,2")
        self.threads = env_i("HUB_ASR_THREADS", 2)
        self.chunk_ms = env_i("ASR_CHUNK_MS", 560)
        if self.chunk_ms % 560:
            raise SystemExit("ASR_CHUNK_MS must be a multiple of 560 (the export's encoder step)")
        self.steps = self.chunk_ms // 560   # encoder chunks per feed
        self.pause_s = env_f("ASR_PAUSE_S", 0.6)
        self.flush_s = env_f("ASR_FLUSH_S", 0.75)
        self.preroll_s = env_f("ASR_PREROLL_S", 0.3)
        self.reset_s = env_f("ASR_RESET_S", 0.0)          # 0 = never reset on silence
        self.feed_mode = os.environ.get("ASR_FEED_MODE", "gated").strip().lower()
        if self.feed_mode not in ("gated", "continuous"):
            raise SystemExit("ASR_FEED_MODE must be gated or continuous")
        self.gate_mode = os.environ.get("GATE_MODE", "energy").strip().lower()
        if self.gate_mode not in ("energy", "silero"):
            raise SystemExit("GATE_MODE must be energy or silero")
        self.silero_thr = env_f("SILERO_THRESHOLD", 0.5)
        self.word_timeout = env_f("ASR_WORD_TIMEOUT_S", 1.2)
        self.onset_frames = env_i("ASR_ONSET_FRAMES", 2)
        self.max_words = env_i("SEG_MAX_WORDS", 12)        # soft cap (words)
        self.max_age = env_f("SEG_MAX_AGE_S", 4.0)         # soft cap (seconds)
        self.hard_words = env_i("SEG_HARD_WORDS", 20)
        self.hard_age = env_f("SEG_HARD_AGE_S", 8.0)
        self.min_words_pause = env_i("SEG_MIN_WORDS_SHORT_PAUSE", 6)
        self.long_pause = env_f("SEG_LONG_PAUSE_S", 1.2)
        self.use_punct = env_b("SEG_PUNCT", True)
        self.boundary = {w.strip().lower() for w in os.environ.get(
            "SEG_BOUNDARY_WORDS", "and,but,which,so,because,or,that,who,where,when,while,then"
        ).split(",") if w.strip()}
        self.strip_fillers = env_b("SEG_STRIP_FILLERS", True)
        self.fillers = {w.strip().lower() for w in os.environ.get(
            "SEG_FILLERS", "uh,um,er,ah,hmm,uhm,erm,mm,mhm").split(",") if w.strip()}
        self.gate_args = (env_f("GATE_MIN_RMS", 0.01), env_f("GATE_NOISE_MULT", 3.0))
        self.tok_log = JsonLog("asr_tokens.jsonl")
        self.seg_log = JsonLog("segments.jsonl")
        self.q = queue.Queue()
        self.workers = []
        self.active = None
        self.active_lock = threading.Lock()
        self.seg_no = 0

    # ---- setup -------------------------------------------------------------
    def load(self):
        t0 = time.time()
        self.model = Nemotron(os.path.join(MODELS, "nemotron-int4"), self.threads)
        t1 = time.time()
        # Warm-up: 2.24 s of low noise + flush in a throwaway stream.
        st = self.model.new_stream()
        noise = np.random.default_rng(0).normal(0, 0.01, 4 * CHUNK_SAMPLES).astype(np.float32)
        self.model.accept(st, noise)
        self.model.accept(st, np.zeros(self.model.samples_to_complete_chunk(st) + CHUNK_SAMPLES,
                                       np.float32))
        t2 = time.time()
        say(PROC, f"Nemotron INT4 loaded in {t1-t0:.2f}s, warm-up {t2-t1:.2f}s | cpus={self.cpus} "
                  f"threads={self.threads} chunk={self.chunk_ms}ms pause={self.pause_s}s "
                  f"flush={self.flush_s}s reset={'never' if self.reset_s <= 0 else f'{self.reset_s}s'} "
                  f"feed={self.feed_mode} gate={self.gate_mode}"
                  f"{f'(thr {self.silero_thr})' if self.gate_mode == 'silero' else ''} "
                  f"words<={self.max_words} age<={self.max_age}s punct={self.use_punct}")
        if self.gate_mode == "silero":
            g = self._make_gate()
            for _ in range(10):
                g(np.zeros(FRAME, np.float32))   # warm-up

    def connect_workers(self):
        for ch, lang in channels():
            self.workers.append((ch, connect_unix(worker_sock(ch), f"worker {ch}")))
            say(PROC, f"connected to worker {ch} ({lang})")

    # ---- input connections ---------------------------------------------------
    def serve_conn(self, conn, addr, sid):
        carry = b""
        idx = 0
        mine = False
        try:
            while True:
                b = conn.recv(65536)
                if not b:
                    break
                if not mine:
                    with self.active_lock:
                        if self.active is not None:
                            say(PROC, f"rejecting {addr}: session {self.active} is active")
                            return
                        self.active = sid
                    mine = True
                    self.q.put(("start", sid, time.time(), str(addr)))
                b = carry + b
                n = len(b) // (FRAME * 2) * FRAME * 2
                carry = b[n:]
                pcm = np.frombuffer(b[:n], dtype="<i2").astype(np.float32) / 32768.0
                now = time.time()
                for k in range(0, len(pcm), FRAME):
                    self.q.put(("frame", sid, pcm[k:k + FRAME], idx, now))
                    idx += 1
        except OSError as e:
            say(PROC, f"session {sid} socket error: {e}")
        finally:
            conn.close()
            if mine:
                self.q.put(("end", sid, time.time(), None))

    def listen(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", env_i("HUB_IN_PORT", 9001)))
        srv.listen(8)
        say(PROC, "READY: listening for 16 kHz s16le mono PCM on :9001")
        n = 0
        while True:
            conn, addr = srv.accept()
            n += 1
            threading.Thread(target=self.serve_conn, args=(conn, addr, f"s{n}"), daemon=True).start()

    # ---- session state -----------------------------------------------------------
    def _new_session(self, sid, t0):
        self.sid, self.t0 = sid, t0
        self.st = self.model.new_stream()
        self.tmap = TimeMap()
        self.gate = self._make_gate()
        self.deferred = []           # continuous mode: pending pause commits (see _frame_continuous)
        self.state = "idle"          # idle (no speech yet) | speech | paused
        self.silence = 0
        self.onset = 0
        self.paused_at = 0.0
        self.paused_wall = 0.0
        self.preroll = collections.deque(maxlen=max(1, int(self.preroll_s / 0.02)))
        self.buf, self.buf_t0 = [], None
        self.buf_n = 0
        self.cur = None              # word in progress
        self.pending = []            # committed, not yet released
        self.n_tokens = 0
        self.tail = []               # copy of the last tokens, for the revision check
        self.enc_calls = self.enc_s = 0.0

    def _make_gate(self):
        if self.gate_mode == "silero":
            return SileroGate(os.path.join(MODELS, "silero-vad", "silero_vad.onnx"), self.silero_thr)
        return Gate(*self.gate_args)

    def _reset_stream(self, why):
        self._commit()
        self._release(why)
        self.st = self.model.new_stream()
        self.tmap = TimeMap()
        self.n_tokens, self.tail = 0, []
        self.deferred = []
        say(PROC, f"decoder state reset ({why})")

    def _feed(self, audio, session_t0):
        """Hand audio to the model, record the time map, process new tokens."""
        self.tmap.add(self.st.n_samples, len(audio), session_t0)
        t = time.time()
        before = len(self.st.tokens)
        new, calls = self.model.accept(self.st, audio)
        if calls:
            self.enc_calls += calls
            self.enc_s += time.time() - t
        self._check_revision(before, new)
        for tok, at in new:
            self._token(tok, at)

    def _feed_buffered(self, force=False):
        """Feed the buffer as soon as ASR_CHUNK_MS/560 more encoder chunks are
        complete (a chunk is ready 40 samples after its last sample)."""
        ready_at = (self.st.chunks_done + self.steps) * CHUNK_SAMPLES + HALF - HOP
        if self.buf and (force or self.st.n_samples + self.buf_n >= ready_at):
            audio = np.concatenate(self.buf)
            t0 = self.buf_t0
            self.buf, self.buf_t0, self.buf_n = [], None, 0
            self._feed(audio, t0)

    def _flush(self):
        """Pause endpoint: pending audio + trailing silence, then commit all."""
        self._feed_buffered(force=True)
        self._feed(np.zeros(int(self.flush_s * SAMPLE_RATE), np.float32), None)
        # round up so the flush silence also ends inside a completed chunk
        extra = self.model.samples_to_complete_chunk(self.st)
        if extra:
            self._feed(np.zeros(extra, np.float32), None)
        self._commit()

    # ---- tokens -> words -> segments -------------------------------------------
    def _check_revision(self, before, new):
        toks = self.st.tokens
        if before != self.n_tokens or (self.tail and [t for t, _ in toks[before - len(self.tail):before]] != self.tail):
            say(PROC, f"WARNING: earlier tokens were revised (had {self.n_tokens}, stream has "
                      f"{before} before this step)")
            self.tok_log.write(event="revision", had=self.n_tokens, stream_before=before)
        self.n_tokens = len(toks)
        self.tail = [t for t, _ in toks[-16:]]

    def _token(self, tok, at):
        piece = self.model.piece(tok)
        wall = time.time()
        t_audio = self.tmap(at + ENC_FRAME_SAMPLES)  # end of the emitting 80 ms frame
        self.tok_log.write(event="token", session=self.sid, id=tok, piece=piece,
                           t_audio=round(t_audio, 3), t=wall)
        if not piece:
            return  # <unk>
        if piece.startswith("\u2581"):
            self._commit()
            self.cur = Word(piece[1:], t_audio, wall)
        elif self.cur is not None:
            self.cur.add(piece, t_audio, wall)
        elif self.pending:
            self.pending[-1].add(piece, t_audio, wall)  # continuation after a timeout commit
            self.tok_log.write(event="late_continuation", piece=piece, word=self.pending[-1].text)
            if self.use_punct and SENT_END.search(self.pending[-1].text):
                self._release("punct")
            return
        elif not HAS_ALNUM.search(piece):
            # Fix 1: punctuation for a sentence that was already released is
            # dropped, never sent on its own (it was translated as "C'est vrai.").
            self.tok_log.write(event="late_punct_dropped", piece=piece)
            say(PROC, f"dropped late punctuation '{piece}' (its sentence was already released)")
            return
        else:
            say(PROC, f"WARNING: piece '{piece}' continues a word already released; sent as its own word")
            self.cur = Word(piece, t_audio, wall)
        if self.cur is not None and SENT_END.search(self.cur.text):
            self._commit()

    # ---- release rules ---------------------------------------------------------------
    def _is_content(self, w):
        """A word that counts: has a letter/digit and is not a filler."""
        core = re.sub(r"[^\w']", "", w.text.lower())
        return bool(core) and not (self.strip_fillers and core in self.fillers)

    def _n_content(self, words=None):
        return sum(1 for w in (self.pending if words is None else words) if self._is_content(w))

    def _commit(self):
        if self.cur is None:
            return
        w, self.cur = self.cur, None
        self.pending.append(w)
        if self.use_punct and SENT_END.search(w.text) and self._n_content():
            self._release("punct")
            return
        n = self._n_content()
        if n >= self.hard_words:
            self._release("hard_words")
            return
        age = time.time() - self.pending[0].t_first
        if n >= self.max_words or age >= self.max_age:
            # Fix 3 (soft cap): wait for a natural boundary instead of cutting here.
            if re.search(r"[,;:][\"')\]]*$", w.text):
                self._release("soft_comma")
            elif (w.text.lower().strip(",;:.?!") in self.boundary and len(self.pending) > 1
                  and self._n_content(self.pending[:-1])):
                self._release("soft_boundary", upto=len(self.pending) - 1)

    def _timers(self):
        now = time.time()
        if self.cur is not None and now - self.cur.t_last >= self.word_timeout:
            self._commit()
        if not self.pending:
            return
        if now - self.pending[0].t_first >= self.hard_age:
            self._release("hard_age")
        elif (self.state == "paused" and not self.deferred
              and now - self.paused_wall >= self.long_pause):
            # (continuous mode: not before the deferred pause commit has run)
            self._release("long_pause")

    def _on_short_pause(self, upto=None):
        """Fix 2: a short pause releases only a segment that is long enough
        (or already past the soft cap); shorter ones wait for more words, a
        long pause, or a hard cap. upto: only the first `upto` pending words
        belong to the speech before this pause (continuous mode)."""
        words = self.pending if upto is None else self.pending[:upto]
        if not words:
            return
        n = self._n_content(words)
        age = time.time() - words[0].t_first
        if n >= self.min_words_pause or n >= self.max_words or age >= self.max_age:
            self._release("pause", upto=upto)
        else:
            self.seg_log.write(event="held_at_pause", words=len(words), content_words=n,
                               text=" ".join(w.text for w in words))

    def _clean(self, words):
        """Fix 4: drop fillers (uh, um, ...) and punctuation-only words; a
        dropped word's sentence punctuation moves to the previous kept word."""
        out = []
        for w in words:
            if self._is_content(w):
                out.append(w.text)
                continue
            p = re.search(r"[.?!]$", w.text)
            if p and out and not SENT_END.search(out[-1]):
                out[-1] = out[-1].rstrip(",;:") + p.group(0)
        return " ".join(out).strip()

    def _release(self, reason, upto=None):
        if not self.pending:
            return
        if upto is None:
            words, self.pending = self.pending, []
        else:
            words, self.pending = self.pending[:upto], self.pending[upto:]
        raw = " ".join(w.text for w in words).strip()
        text = self._clean(words) if self.strip_fillers else raw
        if not HAS_ALNUM.search(text):
            # Fix 1: never send a segment with no letter or digit.
            self.seg_log.write(event="dropped_no_content", reason=reason, raw_text=raw)
            say(PROC, f"dropped segment with no words [{reason}]: {raw!r}")
            return
        self.seg_no += 1
        now = time.time()
        a_end = words[-1].a_end
        seg = {"id": f"{self.sid}-{self.seg_no}", "session": self.sid, "seq": self.seg_no,
               "reason": reason, "text": text, "raw_text": raw, "words": len(words),
               "audio_start": round(words[0].a_start, 3), "audio_end": round(a_end, 3),
               "t_src_end": self.t0 + a_end, "t_first_token": words[0].t_first,
               "t_last_token": words[-1].t_last, "t_release": now}
        data = frame("G", seg)
        for ch, s in self.workers:
            try:
                s.sendall(data)
            except OSError as e:
                say(PROC, f"worker {ch} send failed: {e}")
        enc_ms = 1000 * self.enc_s / self.enc_calls if self.enc_calls else 0
        self.seg_log.write(**seg, enc_ms_avg=round(enc_ms, 1), backlog_frames=self.q.qsize())
        say(PROC, f"SEG {seg['id']} [{reason}, {len(words)}w, audio {seg['audio_start']:.2f}-"
                  f"{a_end:.2f}s] release {now - seg['t_src_end']:.2f}s after speech | "
                  f"enc {enc_ms:.0f}ms/step | EN: {text}"
                  + (f"  (raw: {raw})" if raw != text else ""))

    # ---- frame loop -----------------------------------------------------------------
    def _frame_continuous(self, x, t_frame, voiced):
        """ASR_FEED_MODE=continuous: every frame is fed (silence too); the gate
        only decides pauses. A pause commit/release is deferred until the model
        has decoded ASR_FLUSH_S of real audio after the end of speech, so the
        last word is out before its segment is released.

        v3.1 fix: if speech resumes before that, the deferred pause is NOT
        cancelled (cancelling meant almost no pause releases in lecture flow,
        where most pauses are 0.3-2 s, so segments were cut by the 8 s cap).
        It still fires when the audio is decoded, and releases only the words
        whose audio starts before the speech resumed."""
        if not self.buf:
            self.buf_t0 = t_frame
        self.buf.append(x)
        self.buf_n += len(x)
        self._feed_buffered()
        if self.state == "speech":
            self.silence = 0 if voiced else self.silence + 1
            if self.silence * 0.02 >= self.pause_s:
                self.state = "paused"
                self.paused_at = t_frame - self.silence * 0.02
                self.paused_wall = time.time() - self.silence * 0.02
                self.onset = 0
                speech_end = self.st.n_samples + self.buf_n - self.silence * FRAME
                self.deferred.append({"target": speech_end + int(self.flush_s * SAMPLE_RATE),
                                      "t_resume": None})
        else:
            self.onset = self.onset + 1 if voiced else 0
            if self.onset >= self.onset_frames:
                if self.reset_s > 0 and self.state == "paused" and t_frame - self.paused_at >= self.reset_s:
                    self._reset_stream(f"pause of {t_frame - self.paused_at:.1f}s >= {self.reset_s}s")
                self.state = "speech"
                self.silence = 0
                t_resume = t_frame - (self.onset_frames - 1) * 0.02
                for d in self.deferred:
                    if d["t_resume"] is None:
                        d["t_resume"] = t_resume
        while self.deferred and self.st.chunks_done * CHUNK_SAMPLES >= self.deferred[0]["target"]:
            d = self.deferred.pop(0)
            if d["t_resume"] is None:          # still silent: everything so far is before the pause
                self._commit()
                self._on_short_pause()
                continue
            b = d["t_resume"]                  # speech resumed: split at the resume time
            if self.cur is not None and self.cur.a_start < b:
                self._commit()
            upto = 0
            while upto < len(self.pending) and self.pending[upto].a_start < b:
                upto += 1
            self._on_short_pause(upto)

    def _frame(self, x, idx):
        t_frame = idx * 0.02
        voiced = self.gate(x)
        if self.feed_mode == "continuous":
            self._frame_continuous(x, t_frame, voiced)
            return
        if self.state == "speech":
            if not self.buf:
                self.buf_t0 = t_frame
            self.buf.append(x)
            self.buf_n += len(x)
            self.silence = 0 if voiced else self.silence + 1
            self._feed_buffered()
            if self.silence * 0.02 >= self.pause_s:
                self._flush()
                self.state = "paused"
                self.paused_at = t_frame - self.silence * 0.02
                self.paused_wall = time.time() - self.silence * 0.02
                self.onset = 0
                self._on_short_pause()
            return
        # idle / paused: feed nothing, keep a short pre-roll
        self.preroll.append(x)
        self.onset = self.onset + 1 if voiced else 0
        if self.onset >= self.onset_frames:
            if self.reset_s > 0 and self.state == "paused" and t_frame - self.paused_at >= self.reset_s:
                self._reset_stream(f"pause of {t_frame - self.paused_at:.1f}s >= {self.reset_s}s")
            pre = list(self.preroll)
            self.preroll.clear()
            self.state = "speech"
            self.silence = 0
            self.buf = pre
            self.buf_t0 = t_frame - (len(pre) - 1) * 0.02
            self.buf_n = sum(len(p) for p in pre)
            self._feed_buffered()

    def loop(self):
        self.sid = None
        warned = 0.0
        while True:
            try:
                item = self.q.get(timeout=0.05)
            except queue.Empty:
                item = None
            if item is not None:
                kind, sid = item[0], item[1]
                if kind == "start":
                    self._new_session(sid, item[2])
                    say(PROC, f"session {sid} started ({item[3]})")
                elif kind == "frame" and sid == self.sid:
                    self._frame(item[2], item[3])
                elif kind == "end" and sid == self.sid:
                    if self.state == "speech" or self.feed_mode == "continuous":
                        self._flush()
                    self._commit()
                    self._release("end")
                    say(PROC, f"session {sid} ended")
                    self.sid = None
                    with self.active_lock:
                        self.active = None
            if self.sid is not None:
                self._timers()
                lag = self.q.qsize() * 0.02
                if lag > 1.0 and time.time() - warned > 5:
                    warned = time.time()
                    say(PROC, f"WARNING: ASR is {lag:.1f}s behind real time (input backlog)")

    def run(self):
        self.load()
        self.connect_workers()
        threading.Thread(target=self.loop, daemon=True, name="asr-loop").start()
        self.listen()


if __name__ == "__main__":
    Asr().run()
