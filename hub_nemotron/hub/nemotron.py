# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NVIDIA nemotron-speech-streaming-en-0.6b, INT4 ONNX, cache-aware streaming.

Adapted from the user's engine backend/stt/engines/nemotron_onnx.py (dropped
stash ea4bdc93, read with `git show`). The feature frontend, encoder call,
cache handling and greedy RNN-T decode are the same code. Changes for the hub:

* Model files are read from a local folder (HUB_MODELS/nemotron-int4), not
  downloaded at run time.
* Every emitted token is returned with the stream sample index of the
  encoder frame that emitted it (frame t of chunk c covers stream samples
  from (c*56 + t*8) * 160), so the caller can timestamp tokens.
* `accept()` returns only the NEW tokens, so the caller can watch for
  revisions (greedy RNN-T only appends; the caller still checks).

Model files: huggingface.co/Garnet-Owl/nemo-voice-typing-asr, revision
c5d3f9b11ddaf05ccd4b93e376a4f3fe1d414a39 (INT4 ONNX export of
nvidia/nemotron-speech-streaming-en-0.6b). The export is fixed at 560 ms
chunks: encoder input [1, 65, 128] = 9 cached + 56 new mel frames, output
7 frames of 80 ms (genai_config.json: chunk_samples 8960). A 1120 ms chunk
(att_context_size [70,13]) would need a different export.
"""

import os

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 512
WIN = 400
HOP = 160
N_MELS = 128
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24
CHUNK_FRAMES = 56                    # mel frames per encoder chunk (560 ms)
CHUNK_SAMPLES = CHUNK_FRAMES * HOP   # 8960
ENC_FRAME_SAMPLES = 8 * HOP          # 1280 samples (80 ms) per encoder frame
PRE_CACHE = 9                        # pre-encode cache, mel frames
BLANK = 1024
MAX_SYMBOLS = 10
HALF = WIN // 2                      # 200: samples either side of a centre
FILES = ("encoder.onnx", "encoder.onnx.data", "decoder.onnx",
         "decoder.onnx.data", "joint.onnx", "joint.onnx.data", "vocab.txt")


def _slaney_mel_filters(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS,
                        fmin=0.0, fmax=8000.0):
    """librosa.filters.mel(htk=False, norm='slaney'), as NeMo uses."""
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        return np.where(f >= min_log_hz,
                        min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep,
                        f / f_sp)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel,
                        min_log_hz * np.exp(logstep * (m - min_log_mel)),
                        f_sp * m)

    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights.astype(np.float32)          # [128, 257]


class Stream:
    """Whole-session state: audio/feature buffers, encoder caches, decoder."""

    def __init__(self, dec_state):
        self.pe = np.zeros(0, np.float32)  # pre-emphasised samples kept
        self.pe_start = 0                  # stream index of self.pe[0]
        self.n_samples = 0                 # samples fed so far
        self.last_sample = None            # for pre-emphasis continuity
        self.chunks_done = 0
        self.pre_cache = np.zeros((PRE_CACHE, N_MELS), np.float32)
        self.cache_ch = np.zeros((1, 24, 70, 1024), np.float32)
        self.cache_t = np.zeros((1, 24, 1024, 8), np.float32)
        self.cache_len = np.zeros(1, np.int64)
        self.h, self.c, self.dec_out = dec_state  # predictor primed on blank
        self.tokens = []                   # (token id, stream sample index)


class Nemotron:
    def __init__(self, model_dir, threads=2):
        import onnxruntime as ort
        missing = [f for f in FILES if not os.path.exists(os.path.join(model_dir, f))]
        if missing:
            raise SystemExit(f"Nemotron files missing in {model_dir}: {missing} "
                             "(run setup_models.sh)")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        prov = ["CPUExecutionProvider"]

        def load(name):
            return ort.InferenceSession(os.path.join(model_dir, name), opts, providers=prov)

        self.encoder = load("encoder.onnx")
        self.decoder = load("decoder.onnx")
        self.joint = load("joint.onnx")
        with open(os.path.join(model_dir, "vocab.txt"), encoding="utf-8") as f:
            self.vocab = f.read().split("\n")[:BLANK + 1]
        self.window = np.hanning(WIN).astype(np.float32)  # symmetric
        self.mel_fb = _slaney_mel_filters()
        zeros = np.zeros((2, 1, 640), np.float32)
        self._init_dec = self._predict(BLANK, zeros, zeros)

    def piece(self, tok):
        return self.vocab[tok] if 0 < tok < BLANK else ""

    # ---- model pieces (unchanged from nemotron_onnx.py) ----
    def _predict(self, token, h, c):
        out, h2, c2 = self.decoder.run(
            None, {"targets": np.array([[token]], np.int64), "h_in": h, "c_in": c})
        return h2, c2, np.ascontiguousarray(out.transpose(0, 2, 1))  # [1,1,640]

    def _features(self, st, t0, n):
        """Log-mel for frames t0..t0+n-1 (frame t centred at sample t*HOP)."""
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
        x = np.concatenate([st.pre_cache, feats])[None]       # [1,65,128]
        st.pre_cache = feats[-PRE_CACHE:]
        enc, enc_len, st.cache_ch, st.cache_t, st.cache_len = self.encoder.run(
            None, {"audio_signal": x,
                   "length": np.array([x.shape[1]], np.int64),
                   "cache_last_channel": st.cache_ch,
                   "cache_last_time": st.cache_t,
                   "cache_last_channel_len": st.cache_len})
        chunk_start = st.chunks_done * CHUNK_SAMPLES
        st.chunks_done += 1
        keep_from = st.chunks_done * CHUNK_SAMPLES - HALF   # drop samples no future frame needs
        if keep_from > st.pe_start:
            st.pe = st.pe[keep_from - st.pe_start:]
            st.pe_start = keep_from
        self._decode(st, enc[0, :int(enc_len[0])], chunk_start, new)

    def _decode(self, st, enc, chunk_start, new):
        t, T = 0, enc.shape[0]
        while t < T:
            logits = self.joint.run(
                None, {"encoder_output": enc[None, t:],
                       "decoder_output": st.dec_out})[0][0, :, 0]  # [T-t,1025]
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
                tok = int(self.joint.run(
                    None, {"encoder_output": enc[None, t:t + 1],
                           "decoder_output": st.dec_out})[0][0, 0, 0].argmax())
                if tok == BLANK:
                    break
            t += 1

    # ---- streaming interface ----
    def new_stream(self):
        return Stream(self._init_dec)

    def accept(self, st, audio):
        """Feed float32 audio; run every encoder chunk that is complete.
        Returns (new tokens [(id, stream_sample)], encoder calls made)."""
        x = np.asarray(audio, np.float32).reshape(-1)
        new = []
        if not len(x):
            return new, 0
        pe = np.empty_like(x)
        pe[0] = x[0] if st.last_sample is None else x[0] - PREEMPH * st.last_sample
        pe[1:] = x[1:] - PREEMPH * x[:-1]
        st.last_sample = float(x[-1])
        st.pe = np.concatenate([st.pe, pe])
        st.n_samples += len(x)
        calls = 0
        while st.n_samples >= (st.chunks_done + 1) * CHUNK_SAMPLES + HALF - HOP:
            self._run_chunk(st, new)
            calls += 1
        return new, calls

    def samples_to_complete_chunk(self, st):
        """Zero samples needed so every sample fed so far is inside a chunk
        that has been run (the condition accept() uses)."""
        if st.n_samples <= st.chunks_done * CHUNK_SAMPLES:
            return 0
        k = -(-st.n_samples // CHUNK_SAMPLES)  # chunks needed to cover the audio
        return max(0, k * CHUNK_SAMPLES + HALF - HOP - st.n_samples)
