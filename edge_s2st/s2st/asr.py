"""Streaming English ASR stage for edge_s2st: one interface over three runtimes.

    from s2st.asr import StreamingASR, MODELS
    asr = StreamingASR("nemotron-560", threads=2)
    for pcm in chunks:                       # float32 mono 16 kHz in [-1, 1], any length
        for ev in asr.accept(pcm):
            print(ev["type"], ev["t_audio"], ev["text"])
    for ev in asr.finish():                  # flush the tail; emits the last 'final'
        ...
    asr.reset()                              # fresh stream (same loaded model) for the next session

Event dicts
  type     'partial' (current utterance text, emitted whenever it changes) or
           'final'   (utterance text at an endpoint or at finish(); the next event starts a new
                      utterance).
  text     full text of the current utterance (not a delta).
  t_audio  seconds of audio passed to accept() when the event was produced: the audio clock
           ("emission time"). Audio fed by finish() as tail padding counts.
  utt      utterance index within the stream (0, 1, ...).
  words    [{"w", "t_start", "t_end"}] in stream seconds where the runtime gives token times
           (sherpa-onnx, nemotron-int4: emission frame of the first / last token of the word,
           t_end = end of that encoder frame); None otherwise (Moonshine unless word_timestamps).

Properties: name, kind, chunk_s (audio per model step = the output stride), lookahead_s
(audio needed beyond a chunk before that chunk can be decoded), algo_latency_s (chunk_s +
lookahead_s: worst case wait for a word at a chunk start, before compute), has_punct, cased,
tail_s (padding finish() feeds), sample_rate.

Endpointing (finals): sherpa-onnx's three rules, same meaning for every runtime except Moonshine.
Defaults rule1_s=2.4, rule2_s=0.8 (sherpa's default is 1.2), rule3_s=20.
  rule1: trailing silence >= rule1_s with no text in the utterance -> silent reset, no event
  rule2: trailing silence >= rule2_s after some text                -> final
  rule3: utterance length >= rule3_s                                -> final
  "Trailing silence" = decoded audio since the last non-blank token (sherpa counts trailing
  blank frames; the nemotron-int4 adapter implements the same rule). Encoder/decoder state is
  KEPT across endpoints (sherpa: keep_encoder_states=1): on Svarah a fresh state per segment
  dropped short words (hub_nemotron/ASR_EVALUATION.md, an earlier prototype no longer in the
  repo). Moonshine segments with its own VAD (a completed line -> final); rule3 maps to its
  vad_max_segment_duration.

Input level: agc=True puts a causal boost-only AGC (class AGC) in front of any model. Off by
default. FLEURS en_us is very quiet and two exports (fastconformer-480, zipformer-20m) lose most
words at such levels (asr/NOTES.md).

Runtimes and their python deps (imported lazily):
  sherpa   sherpa_onnx (OnlineRecognizer; NeMo cache-aware transducers, Zipformer). ORT
           intra-op spin-waiting is turned off by default (spin=False) through sherpa's
           'cpu:<config file>' provider string, so idle ASR threads do not burn the cores that
           MT (and, in the single-box s2st.device layout, TTS) share; spin=True restores ORT's
           default.
  int4     onnxruntime (incumbent Nemotron INT4 export, loop adapted from
           hub_nemotron/hub/nemotron.py of the earlier prototype); spin=False likewise.
  moonshine moonshine_voice 0.1.6 (pip; bundles its own ORT). Thread count: threads=1 sets
           MOONSHINE_ORT_SINGLE_THREAD=1; any other value leaves ORT's default (all cores it
           sees) because the library has no thread option on Linux (core/ort-utils/ort-utils.cpp).

Model files live under $ASR_MODELS (default /data/models/asr); see edge_s2st/asr/MANIFEST.json
and tools/fetch_asr.py.
"""
import ctypes
import os

import numpy as np

SR = 16000
ASR_ROOT = os.environ.get("ASR_MODELS", "/data/models/asr")
INT4_DIR_GD = ("/gd/.cache/huggingface/hub/models--Garnet-Owl--nemo-voice-typing-asr/snapshots/"
               "c5d3f9b11ddaf05ccd4b93e376a4f3fe1d414a39")

# chunk_s / lookahead_s / frame_s come from each export's ONNX metadata (recorded per model in
# asr/MANIFEST.json, see asr/NOTES.md); has_punct / cased from tokens.txt and the model cards.
MODELS = {
    # NVIDIA Nemotron Speech Streaming EN 0.6B, cache-aware FastConformer-RNNT, sherpa int8.
    "nemotron-560": dict(kind="sherpa", type="transducer",
                         dir="sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25",
                         chunk_s=0.56, lookahead_s=0.0, frame_s=0.08, has_punct=True, cased=True),
    "nemotron-160": dict(kind="sherpa", type="transducer",
                         dir="sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25",
                         chunk_s=0.16, lookahead_s=0.0, frame_s=0.08, has_punct=True, cased=True),
    # NVIDIA parakeet-unified-en-0.6b, sherpa int8 BUFFERED streaming (export metadata
    # buffered_streaming=1): every step re-encodes 5.6 s of left context + chunk + right context.
    "parakeet-unified-560": dict(kind="sherpa", type="transducer",
                                 dir="sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms",
                                 chunk_s=0.16, lookahead_s=0.40, frame_s=0.08, has_punct=True, cased=True),
    "parakeet-unified-240": dict(kind="sherpa", type="transducer",
                                 dir="sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-240ms",
                                 chunk_s=0.08, lookahead_s=0.16, frame_s=0.08, has_punct=True, cased=True),
    # NVIDIA FastConformer hybrid large streaming (~114M; NGC single-latency checkpoints
    # stt_en_fastconformer_hybrid_large_streaming_{80,480}ms per the export metadata), RNNT head,
    # sherpa int8. 80/480 in the names is the lookahead INSIDE the chunk: chunk = 160 / 560 ms.
    "fastconformer-80": dict(kind="sherpa", type="transducer",
                             dir="sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8",
                             chunk_s=0.16, lookahead_s=0.0, frame_s=0.08, has_punct=False, cased=False),
    "fastconformer-480": dict(kind="sherpa", type="transducer",
                              dir="sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-480ms-int8",
                              chunk_s=0.56, lookahead_s=0.0, frame_s=0.08, has_punct=False, cased=False),
    "fastconformer-ctc-80": dict(kind="sherpa", type="nemo_ctc",
                                 dir="sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms-int8",
                                 chunk_s=0.16, lookahead_s=0.0, frame_s=0.08, has_punct=False, cased=False),
    # icefall streaming Zipformer 20M (LibriSpeech), the speed floor.
    "zipformer-20m": dict(kind="sherpa", type="transducer",
                          dir="sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
                          chunk_s=0.32, lookahead_s=0.07, frame_s=0.04, has_punct=False, cased=False),
    # Moonshine v2 streaming via the official moonshine-voice runtime.
    "moonshine-tiny": dict(kind="moonshine", arch="TINY_STREAMING", dir="moonshine",
                           chunk_s=0.5, lookahead_s=0.08, has_punct=True, cased=True),
    "moonshine-small": dict(kind="moonshine", arch="SMALL_STREAMING", dir="moonshine",
                            chunk_s=0.5, lookahead_s=0.08, has_punct=True, cased=True),
    # Incumbent: Nemotron 0.6B INT4 ONNX (Garnet-Owl/nemo-voice-typing-asr @ c5d3f9b1), 560 ms.
    "nemotron-int4": dict(kind="int4", dir="nemotron-int4", chunk_s=0.56, lookahead_s=0.0025,
                          frame_s=0.08, has_punct=True, cased=True),
}


def model_dir(name):
    spec = MODELS[name]
    if spec["kind"] == "int4":
        local = os.path.join(ASR_ROOT, spec["dir"])
        return local if os.path.isdir(local) else INT4_DIR_GD
    return os.path.join(ASR_ROOT, spec["dir"])


def _pick(d, prefix, int8=True):
    """encoder.int8.onnx over encoder.onnx (or the reverse with int8=False)."""
    c = sorted(f for f in os.listdir(d) if f.startswith(prefix) and f.endswith(".onnx"))
    if not c:
        raise FileNotFoundError(f"no {prefix}*.onnx in {d}")
    q = [f for f in c if ".int8." in f]
    f = [f for f in c if ".int8." not in f]
    return os.path.join(d, (q or f)[0] if int8 else (f or q)[0])


def words_from_pieces(pieces, starts, frame_s, t0=0.0):
    """SentencePiece-style pieces ('▁' or ' ' starts a word) with emission times -> words.
    t_start = emission frame of the first piece, t_end = end of the last piece's frame. A lone
    '▁' piece opens a word that the following pieces fill."""
    out = []
    for p, t in zip(pieces, starts):
        if not p:
            continue
        core = p.lstrip("▁ ")
        if p[0] in ("▁", " ") or not out:
            out.append({"w": core, "t_start": round(t0 + t, 3), "t_end": round(t0 + t + frame_s, 3)})
        else:
            out[-1]["w"] += core
            if any(ch.isalnum() for ch in core):   # a late ',' or '.' does not move the word end
                out[-1]["t_end"] = round(t0 + t + frame_s, 3)
    return [w for w in out if w["w"]]


class AGC:
    """Causal boost-only automatic gain control, 10 ms blocks, no added delay.

    FLEURS en_us test is very quiet (median clip peak -41 dBFS; 65% of clips peak below 0.02),
    and some exports with no feature normalization (FastConformer 480 ms, Zipformer 20M) lose
    most words at such levels while the same clip at peak 0.5 decodes well. A peak follower
    (instant attack, release_s decay, held through near-silent blocks) sets the gain towards
    target_peak, limited to [1, max_gain_db]; the gain is ramped within each block and the
    output clipped to [-1, 1]."""

    def __init__(self, target_peak=0.3, max_gain_db=30.0, release_s=1.5, gate=1e-4, block=160):
        self.target, self.gmax = target_peak, 10 ** (max_gain_db / 20)
        self.rel = float(np.exp(-block / SR / release_s))
        self.gate, self.block = gate, block
        self.reset()

    def reset(self):
        self.env = self.target / self.gmax      # start at full boost
        self.g = self.gmax

    def __call__(self, x):
        out = np.empty_like(x)
        for k in range(0, len(x), self.block):
            b = x[k:k + self.block]
            p = float(np.abs(b).max()) if len(b) else 0.0
            if p > self.gate:
                self.env = max(p, self.env * self.rel)
            g = min(self.gmax, max(1.0, self.target / self.env))
            out[k:k + len(b)] = b * np.linspace(self.g, g, len(b), dtype=np.float32) if len(b) > 1 else b * g
            self.g = g
        return np.clip(out, -1.0, 1.0)


class _Base:
    sample_rate = SR

    def __init__(self, name, spec, threads, endpoint, rule1_s, rule2_s, rule3_s, agc=None):
        self.name, self.spec, self.threads = name, spec, threads
        self.kind = spec["kind"]
        self.chunk_s, self.lookahead_s = spec["chunk_s"], spec["lookahead_s"]
        self.algo_latency_s = self.chunk_s + self.lookahead_s
        self.has_punct, self.cased = spec["has_punct"], spec["cased"]
        self.endpoint, self.rule1_s, self.rule2_s, self.rule3_s = endpoint, rule1_s, rule2_s, rule3_s
        self.agc = (AGC(**agc) if isinstance(agc, dict) else AGC()) if agc else None
        self.n_fed = 0
        self.utt = 0

    @property
    def t_audio(self):
        return self.n_fed / SR

    def _pre(self, pcm):
        x = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
        return self.agc(x) if self.agc is not None and len(x) else x

    def _reset_agc(self):
        if self.agc is not None:
            self.agc.reset()

    def _ev(self, typ, text, words=None):
        return {"type": typ, "text": text, "t_audio": round(self.n_fed / SR, 4), "utt": self.utt,
                "words": words}

    def info(self):
        return {"name": self.name, "kind": self.kind, "threads": self.threads, "chunk_s": self.chunk_s,
                "lookahead_s": self.lookahead_s, "algo_latency_s": self.algo_latency_s,
                "has_punct": self.has_punct, "cased": self.cased, "tail_s": self.tail_s,
                "endpoint": [self.endpoint, self.rule1_s, self.rule2_s, self.rule3_s],
                "agc": None if self.agc is None else {"target_peak": self.agc.target,
                                                      "max_gain": round(self.agc.gmax, 2)}}


# ---------------------------------------------------------------------------------------------
# sherpa-onnx OnlineRecognizer (transducer / NeMo CTC)
# ---------------------------------------------------------------------------------------------
def _sherpa_provider(spin, ort_config):
    """sherpa-onnx provider string. 'cpu:<file>' forwards 'SessionConfig.<key>=<value>' lines to
    ORT's AddConfigEntry (sherpa-onnx csrc/session.cc; works in 2.0.4). Used to turn ORT's
    intra-op spin-waiting off, which sherpa otherwise leaves at ORT's default (on)."""
    entries = dict(ort_config or {})
    if not spin:
        entries.setdefault("session.intra_op.allow_spinning", "0")
    if not entries:
        return "cpu"
    import hashlib
    import tempfile
    body = "".join(f"SessionConfig.{k}={v}\n" for k, v in sorted(entries.items()))
    p = os.path.join(tempfile.gettempdir(), f"sherpa_ort_{hashlib.sha1(body.encode()).hexdigest()[:12]}.cfg")
    if not os.path.exists(p):
        with open(p, "w") as f:
            f.write(body)
    return "cpu:" + p


class _Sherpa(_Base):
    def __init__(self, name, spec, threads, endpoint, rule1_s, rule2_s, rule3_s, keep_state=True,
                 int8=True, tail_s=None, debug=False, spin=False, ort_config=None, agc=None):
        super().__init__(name, spec, threads, endpoint, rule1_s, rule2_s, rule3_s, agc)
        import sherpa_onnx
        d = model_dir(name)
        tokens = os.path.join(d, "tokens.txt")
        ep = dict(enable_endpoint_detection=endpoint, rule1_min_trailing_silence=rule1_s,
                  rule2_min_trailing_silence=rule2_s, rule3_min_utterance_length=rule3_s)
        self.provider = _sherpa_provider(spin, ort_config)
        if spec["type"] == "transducer":
            self.files = [_pick(d, "encoder", int8), _pick(d, "decoder", int8), _pick(d, "joiner", int8)]
            self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=tokens, encoder=self.files[0], decoder=self.files[1], joiner=self.files[2],
                num_threads=threads, sample_rate=SR, decoding_method="greedy_search",
                provider=self.provider, debug=debug, **ep)
        elif spec["type"] == "nemo_ctc":
            self.files = [_pick(d, "model", int8)]
            self.rec = sherpa_onnx.OnlineRecognizer.from_nemo_ctc(
                tokens=tokens, model=self.files[0], num_threads=threads, sample_rate=SR,
                decoding_method="greedy_search", provider=self.provider, debug=debug, **ep)
        else:
            raise ValueError(spec["type"])
        self.keep_state = keep_state
        self.frame_s = spec["frame_s"]
        # enough zeros to complete the last chunk and its right context, plus one frame
        self.tail_s = tail_s if tail_s is not None else round(self.chunk_s + self.lookahead_s + 0.3, 3)
        self.reset()

    def reset(self):
        self.st = self.rec.create_stream()
        if self.keep_state:
            self.st.set_option("keep_encoder_states", "1")
        self.n_fed, self.utt, self.last = 0, 0, ""
        self.n_dec = 0          # encoder chunks decoded so far (processed-audio horizon)
        self._reset_agc()

    @property
    def processed_s(self):
        """Audio (stream seconds) the encoder has consumed. Every word that ends before this time
        has been emitted, so a word followed by silence up to here cannot grow any more."""
        return self.n_dec * self.chunk_s

    def _words(self, r):
        try:
            return words_from_pieces(list(r.tokens), list(r.timestamps), self.frame_s, float(r.start_time))
        except Exception:
            return None

    def _drain(self, final=False):
        ev = []
        while self.rec.is_ready(self.st):
            self.rec.decode_stream(self.st)
            self.n_dec += 1
        r = self.rec.get_result_all(self.st)
        text = r.text.strip()
        if text and text != self.last:
            ev.append(self._ev("partial", text, self._words(r)))
            self.last = text
        if final or (self.endpoint and self.rec.is_endpoint(self.st)):
            if text:
                ev.append(self._ev("final", text, self._words(r)))
            if not final:
                self.rec.reset(self.st)
            if text:
                self.utt += 1
            self.last = ""
        return ev

    def accept(self, pcm):
        x = self._pre(pcm)
        if not len(x):
            return []
        self.st.accept_waveform(SR, x)
        self.n_fed += len(x)
        return self._drain()

    def finish(self):
        n = int(round(self.tail_s * SR))
        ev = []
        if n:
            self.st.accept_waveform(SR, np.zeros(n, np.float32))
            self.n_fed += n
            ev += self._drain()
        self.st.input_finished()
        ev += self._drain(final=True)
        return ev


# ---------------------------------------------------------------------------------------------
# Incumbent Nemotron INT4 ONNX (Garnet-Owl/nemo-voice-typing-asr). Feature frontend, encoder
# call, cache handling and greedy RNN-T decode copied from hub_nemotron/hub/nemotron.py
# (Apache-2.0 header there); endpointing and events added here.
# ---------------------------------------------------------------------------------------------
N_FFT, WIN, HOP, N_MELS, PREEMPH = 512, 400, 160, 128, 0.97
LOG_GUARD = 2.0 ** -24
CHUNK_FRAMES = 56                     # mel frames per encoder chunk (560 ms)
CHUNK_SAMPLES = CHUNK_FRAMES * HOP    # 8960
ENC_FRAME_SAMPLES = 8 * HOP           # 1280 samples (80 ms) per encoder frame
PRE_CACHE = 9
BLANK = 1024
MAX_SYMBOLS = 10
HALF = WIN // 2
INT4_FILES = ("encoder.onnx", "encoder.onnx.data", "decoder.onnx", "decoder.onnx.data", "joint.onnx",
              "joint.onnx.data", "vocab.txt")


def _slaney_mel_filters(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=8000.0):
    """librosa.filters.mel(htk=False, norm='slaney'), as NeMo uses."""
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        return np.where(f >= min_log_hz,
                        min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights.astype(np.float32)          # [128, 257]


class _Int4Stream:
    def __init__(self, dec_state):
        self.pe = np.zeros(0, np.float32)
        self.pe_start = 0
        self.n_samples = 0
        self.last_sample = None
        self.chunks_done = 0
        self.pre_cache = np.zeros((PRE_CACHE, N_MELS), np.float32)
        self.cache_ch = np.zeros((1, 24, 70, 1024), np.float32)
        self.cache_t = np.zeros((1, 24, 1024, 8), np.float32)
        self.cache_len = np.zeros(1, np.int64)
        self.h, self.c, self.dec_out = dec_state
        self.tokens = []


class _NemotronInt4(_Base):
    def __init__(self, name, spec, threads, endpoint, rule1_s, rule2_s, rule3_s, flush_s=0.75,
                 spin=False, model_path=None, agc=None):
        super().__init__(name, spec, threads, endpoint, rule1_s, rule2_s, rule3_s, agc)
        import onnxruntime as ort
        d = model_path or model_dir(name)
        missing = [f for f in INT4_FILES if not os.path.exists(os.path.join(d, f))]
        if missing:
            raise FileNotFoundError(f"Nemotron INT4 files missing in {d}: {missing}")
        self.dir = d
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
        prov = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(os.path.join(d, "encoder.onnx"), so, providers=prov)
        self.decoder = ort.InferenceSession(os.path.join(d, "decoder.onnx"), so, providers=prov)
        self.joint = ort.InferenceSession(os.path.join(d, "joint.onnx"), so, providers=prov)
        with open(os.path.join(d, "vocab.txt"), encoding="utf-8") as f:
            self.vocab = f.read().split("\n")[:BLANK + 1]
        self.window = np.hanning(WIN).astype(np.float32)
        self.mel_fb = _slaney_mel_filters()
        zeros = np.zeros((2, 1, 640), np.float32)
        self._init_dec = self._predict(BLANK, zeros, zeros)
        self.frame_s = ENC_FRAME_SAMPLES / SR
        self.flush_s = flush_s
        self.tail_s = flush_s     # plus the round-up to a complete chunk (see finish)
        self.reset()

    # ---- model pieces (as in hub_nemotron/hub/nemotron.py) ----
    def piece(self, tok):
        return self.vocab[tok] if 0 < tok < BLANK else ""

    def _predict(self, token, h, c):
        out, h2, c2 = self.decoder.run(None, {"targets": np.array([[token]], np.int64), "h_in": h, "c_in": c})
        return h2, c2, np.ascontiguousarray(out.transpose(0, 2, 1))

    def _features(self, st, t0, n):
        lo = t0 * HOP - HALF
        hi = (t0 + n - 1) * HOP + HALF
        seg = np.zeros(hi - lo, np.float32)
        a, b = max(lo, st.pe_start), min(hi, st.pe_start + len(st.pe))
        if b > a:
            seg[a - lo:b - lo] = st.pe[a - st.pe_start:b - st.pe_start]
        idx = np.arange(n)[:, None] * HOP + np.arange(WIN)[None, :]
        frames = seg[idx] * self.window
        spec = np.fft.rfft(frames, n=N_FFT, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        return np.log(power @ self.mel_fb.T + LOG_GUARD).astype(np.float32)

    def _run_chunk(self, st, new):
        t0 = st.chunks_done * CHUNK_FRAMES
        feats = self._features(st, t0, CHUNK_FRAMES)
        x = np.concatenate([st.pre_cache, feats])[None]
        st.pre_cache = feats[-PRE_CACHE:]
        enc, enc_len, st.cache_ch, st.cache_t, st.cache_len = self.encoder.run(
            None, {"audio_signal": x, "length": np.array([x.shape[1]], np.int64),
                   "cache_last_channel": st.cache_ch, "cache_last_time": st.cache_t,
                   "cache_last_channel_len": st.cache_len})
        chunk_start = st.chunks_done * CHUNK_SAMPLES
        st.chunks_done += 1
        keep_from = st.chunks_done * CHUNK_SAMPLES - HALF
        if keep_from > st.pe_start:
            st.pe = st.pe[keep_from - st.pe_start:]
            st.pe_start = keep_from
        self._decode(st, enc[0, :int(enc_len[0])], chunk_start, new)

    def _decode(self, st, enc, chunk_start, new):
        t, T = 0, enc.shape[0]
        while t < T:
            logits = self.joint.run(None, {"encoder_output": enc[None, t:],
                                           "decoder_output": st.dec_out})[0][0, :, 0]
            best = logits.argmax(-1)
            nz = np.flatnonzero(best != BLANK)
            if len(nz) == 0:
                return
            t += int(nz[0])
            tok = int(best[nz[0]])
            at = chunk_start + t * ENC_FRAME_SAMPLES
            for k in range(MAX_SYMBOLS):
                st.tokens.append((tok, at))
                new.append((tok, at))
                st.h, st.c, st.dec_out = self._predict(tok, st.h, st.c)
                if k == MAX_SYMBOLS - 1:
                    break
                tok = int(self.joint.run(None, {"encoder_output": enc[None, t:t + 1],
                                                "decoder_output": st.dec_out})[0][0, 0, 0].argmax())
                if tok == BLANK:
                    break
            t += 1

    def _feed(self, audio):
        """Feed float32 audio; run every complete encoder chunk; returns new (tok, sample)."""
        st = self.st
        x = np.asarray(audio, np.float32).reshape(-1)
        new = []
        self._consumed = 0
        if not len(x):
            return new
        pe = np.empty_like(x)
        pe[0] = x[0] if st.last_sample is None else x[0] - PREEMPH * st.last_sample
        pe[1:] = x[1:] - PREEMPH * x[:-1]
        st.last_sample = float(x[-1])
        st.pe = np.concatenate([st.pe, pe])
        st.n_samples += len(x)
        while st.n_samples >= (st.chunks_done + 1) * CHUNK_SAMPLES + HALF - HOP:
            self._run_chunk(st, new)
            self._chunk_done(new)
        return new

    def _samples_to_complete_chunk(self):
        st = self.st
        if st.n_samples <= st.chunks_done * CHUNK_SAMPLES:
            return 0
        k = -(-st.n_samples // CHUNK_SAMPLES)
        return max(0, k * CHUNK_SAMPLES + HALF - HOP - st.n_samples)

    # ---- utterance / endpoint bookkeeping ----
    def reset(self):
        self.st = _Int4Stream(self._init_dec)
        self.n_fed, self.utt = 0, 0
        self._reset_agc()
        self.cur = []            # [(piece, stream sample of the emitting frame)] of this utterance
        self.utt_start = 0       # stream sample where the utterance began (decoded audio)
        self.last_tok_end = 0
        self.last = ""
        self._pending = []

    def _text(self):
        return "".join(p for p, _ in self.cur).replace("▁", " ").strip()

    def _words(self):
        return words_from_pieces([p for p, _ in self.cur], [a / SR for _, a in self.cur], self.frame_s)

    def _chunk_done(self, new):
        """Called after each encoder chunk: tokens -> partial; endpoint rules -> final."""
        for tok, at in new[self._consumed:]:
            p = self.piece(tok)
            if p:
                self.cur.append((p, at))
                self.last_tok_end = at + ENC_FRAME_SAMPLES
        self._consumed = len(new)
        text = self._text()
        if text and text != self.last:
            self._pending.append(self._ev("partial", text, self._words()))
            self.last = text
        if not self.endpoint:
            return
        decoded = self.st.chunks_done * CHUNK_SAMPLES
        trailing = (decoded - max(self.last_tok_end, self.utt_start)) / SR
        length = (decoded - self.utt_start) / SR
        if text and (trailing >= self.rule2_s or length >= self.rule3_s):
            self._final(decoded)
        elif not text and trailing >= self.rule1_s:
            self.utt_start = decoded

    def _final(self, decoded):
        text = self._text()
        if text:
            self._pending.append(self._ev("final", text, self._words()))
            self.utt += 1
        self.cur, self.last, self.utt_start = [], "", decoded

    def accept(self, pcm):
        x = self._pre(pcm)
        self.n_fed += len(x)
        self._pending = []
        self._feed(x)
        ev, self._pending = self._pending, []
        return ev

    def finish(self):
        """Feed flush_s of zeros, rounded up so the last real sample is inside a completed
        encoder chunk (as the hub's pause flush), then emit the final."""
        n = int(round(self.flush_s * SR))
        self.n_fed += n
        self._pending = []
        self._feed(np.zeros(n, np.float32))
        extra = self._samples_to_complete_chunk()
        if extra:
            self.n_fed += extra
            self._feed(np.zeros(extra, np.float32))
        ev, self._pending = self._pending, []
        if self._text():
            ev.append(self._ev("final", self._text(), self._words()))
            self.utt += 1
            self.cur, self.last = [], ""
        return ev


# ---------------------------------------------------------------------------------------------
# Moonshine v2 streaming (moonshine-voice). The library's own Stream.add_audio decides when to
# re-decode from wall-clock pass times; here the decode cadence is fixed in audio time
# (update_s) so emission times are reproducible.
# ---------------------------------------------------------------------------------------------
class _Moonshine(_Base):
    def __init__(self, name, spec, threads, endpoint, rule1_s, rule2_s, rule3_s, update_s=None,
                 vad_threshold=None, word_timestamps=False, model_path=None, options=None, agc=None):
        super().__init__(name, spec, threads, endpoint, rule1_s, rule2_s, rule3_s, agc)
        if threads == 1:
            os.environ["MOONSHINE_ORT_SINGLE_THREAD"] = "1"
        from moonshine_voice.moonshine_api import ModelArch
        from moonshine_voice.transcriber import Transcriber
        self.update_s = update_s if update_s is not None else spec["chunk_s"]
        self.chunk_s = self.update_s
        self.algo_latency_s = self.chunk_s + self.lookahead_s
        arch = getattr(ModelArch, spec["arch"])
        path = model_path or self._find(spec["arch"])
        opts = {"vad_max_segment_duration": rule3_s, "identify_speakers": "false",
                "word_timestamps": "true" if word_timestamps else "false"}
        if vad_threshold is not None:
            opts["vad_threshold"] = vad_threshold
        opts.update(options or {})
        self.dir, self.options = path, opts
        self.tr = Transcriber(model_path=path, model_arch=arch, update_interval=self.update_s, options=opts)
        self.lib = self.tr._lib
        self.tail_s = 0.0
        self.stream = None
        self.reset()

    @staticmethod
    def _find(arch):
        """Model folder fetched by tools/fetch_asr.py (moonshine-voice cache layout)."""
        sub = {"TINY_STREAMING": "tiny-streaming-en", "SMALL_STREAMING": "small-streaming-en",
               "MEDIUM_STREAMING": "medium-streaming-en"}[arch]
        root = os.path.join(ASR_ROOT, "moonshine")
        for base, dirs, files in os.walk(root):
            if sub in base.split(os.sep) and any(f.endswith(".ort") for f in files):
                return base
        raise FileNotFoundError(f"no Moonshine {arch} model under {root} (run tools/fetch_asr.py)")

    def reset(self):
        if self.stream is not None:
            try:
                self.stream.close()
            except Exception:
                pass
        self.stream = self.tr.create_stream(update_interval=self.update_s)
        self.stream.start()
        self.n_fed, self.utt, self.since = 0, 0, 0
        self.utt_of, self.last_text, self.done = {}, {}, set()
        self._reset_agc()

    def _events(self, transcript, final_all=False):
        ev = []
        for ln in transcript.lines:
            lid = ln.line_id
            text = (ln.text or "").strip()
            if lid in self.done:
                continue
            if lid not in self.utt_of:
                self.utt_of[lid] = self.utt
            words = None
            if ln.words:
                words = [{"w": w.word.strip(), "t_start": float(w.start), "t_end": float(w.end)}
                         for w in ln.words if w.word.strip()]
            self.utt = self.utt_of[lid]
            if text and text != self.last_text.get(lid):
                ev.append(self._ev("partial", text, words))
                self.last_text[lid] = text
            if ln.is_complete or final_all:
                if text:
                    ev.append(self._ev("final", text, words))
                self.done.add(lid)
                self.utt = self.utt_of[lid] + (1 if text else 0)
        return ev

    def _add(self, x):
        from moonshine_voice.errors import check_error
        ptr = x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        check_error(self.lib.moonshine_transcribe_add_audio_to_stream(
            self.tr._handle, self.stream._handle, ptr, len(x), SR, 0))

    def accept(self, pcm):
        x = self._pre(pcm)
        if not len(x):
            return []
        self._add(x)
        self.n_fed += len(x)
        self.since += len(x)
        if self.since >= int(round(self.update_s * SR)):
            self.since = 0
            return self._events(self.stream.update_transcription(0))
        return []

    def finish(self):
        """Stop the stream (the library decodes what is left) and finalize every open line.
        Call reset() before feeding a new session."""
        from moonshine_voice.errors import check_error
        check_error(self.lib.moonshine_stop_stream(self.tr._handle, self.stream._handle))
        return self._events(self.stream.update_transcription(0), final_all=True)


# ---------------------------------------------------------------------------------------------
def StreamingASR(name, threads=2, endpoint=True, rule1_s=2.4, rule2_s=0.8, rule3_s=20.0, **kw):
    """Load model `name` (see MODELS) and open a stream. agc=True (or a dict of AGC kwargs)
    puts the causal AGC in front of the model. Extra keyword arguments go to the runtime adapter:
    sherpa (keep_state, int8, tail_s, spin, ort_config, debug), int4 (flush_s, spin, model_path),
    moonshine (update_s, vad_threshold, word_timestamps, model_path, options)."""
    if name not in MODELS:
        raise KeyError(f"unknown ASR model {name!r}; known: {sorted(MODELS)}")
    spec = MODELS[name]
    cls = {"sherpa": _Sherpa, "int4": _NemotronInt4, "moonshine": _Moonshine}[spec["kind"]]
    return cls(name, spec, threads, endpoint, rule1_s, rule2_s, rule3_s, **kw)
