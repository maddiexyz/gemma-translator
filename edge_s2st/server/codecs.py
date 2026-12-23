"""Audio encoders for the web app: PCM s16le, G.711 mu-law and Opus (libopus through ctypes).

Each language channel is encoded ONCE per codec that has at least one subscriber, never once per
listener. Encoding runs in the publishing thread (a node's synthesis loop, or the TTS worker of
the earlier single-box s2st.device); libopus, soxr and numpy release the GIL while they work.

Why three codecs: chosen for the earlier single-box design, which sent audio to every phone over
the device's Wi-Fi (airtime, research/net_audio.md section 2.4). 16 kHz PCM is 256 kbit/s per
listener, mu-law halves that with a 256-entry decode table in JS, Opus at 24 kbit/s is ~10x smaller
than PCM again but needs the WASM decoder (static/vendor/opus-decoder.min.js) in the browser. In
the hub-and-node design audio only goes from a node to its own demo listener page; hub-to-node
traffic is text (s2st/net.py).
"""
import ctypes
import ctypes.util
import math
import threading

import numpy as np

from .protocol import CODEC_OPUS, CODEC_PCM, CODEC_ULAW

try:  # high-quality resampler (C, releases the GIL); optional
    import soxr
except Exception:  # pragma: no cover - fallback path
    soxr = None

OPUS_RATES = (8000, 12000, 16000, 24000, 48000)
OPUS_FRAME_MS = 20


# --------------------------------------------------------------------------- resampling
def resample_i16(x, sr_in, sr_out):
    """int16 mono array -> int16 mono array at sr_out (soxr HQ, linear interpolation fallback)."""
    if sr_in == sr_out or len(x) == 0:
        return x
    if soxr is not None:
        y = soxr.resample(x.astype(np.float32) * (1.0 / 32768.0), sr_in, sr_out, quality="HQ")
        return np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16)
    n_out = int(round(len(x) * sr_out / sr_in))
    t = np.arange(n_out, dtype=np.float64) * (sr_in / sr_out)
    return np.interp(t, np.arange(len(x)), x.astype(np.float64)).round().astype(np.int16)


# --------------------------------------------------------------------------- G.711 mu-law
_ULAW_BIAS = 0x84
_ULAW_SEG_END = np.array([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF], dtype=np.int32)


def ulaw_encode(x):
    """int16 array -> G.711 mu-law bytes. Vectorised form of Sun's g711.c linear2ulaw (14-bit
    input = sample >> 2, clip 8159, bias 33), i.e. the same code words as CPython's audioop."""
    v = np.asarray(x, dtype=np.int32) >> 2                           # arithmetic shift, as in C
    neg = v < 0
    mag = np.minimum(np.where(neg, -v, v), 8159) + (_ULAW_BIAS >> 2)
    seg = np.searchsorted(_ULAW_SEG_END, mag, side="left")           # first seg_end >= mag (8 = none)
    mask = np.where(neg, 0x7F, 0xFF)
    segc = np.minimum(seg, 7)
    uval = (segc << 4) | ((mag >> (segc + 1)) & 0x0F)
    out = np.where(seg >= 8, 0x7F ^ mask, uval ^ mask)
    return out.astype(np.uint8).tobytes()


_ULAW_TABLE = None


def ulaw_decode(b):
    """mu-law bytes -> int16 array (used by tests and the bench client)."""
    global _ULAW_TABLE
    if _ULAW_TABLE is None:
        u = ~np.arange(256, dtype=np.int32) & 0xFF
        mag = (((u & 0x0F) << 3) + _ULAW_BIAS) << ((u >> 4) & 0x07)
        _ULAW_TABLE = np.where(u & 0x80, _ULAW_BIAS - mag, mag - _ULAW_BIAS).astype(np.int16)
    return _ULAW_TABLE[np.frombuffer(bytes(b), dtype=np.uint8)]


# --------------------------------------------------------------------------- libopus (ctypes)
OPUS_APPLICATION_VOIP = 2048
OPUS_SET_BITRATE = 4002
OPUS_SET_VBR = 4006
OPUS_SET_COMPLEXITY = 4010
OPUS_SET_SIGNAL = 4024
OPUS_GET_LOOKAHEAD = 4027
OPUS_SIGNAL_VOICE = 3001

_opus_lib = None
_opus_err = None
_opus_lock = threading.Lock()


def load_opus():
    """Load libopus once. Returns the ctypes library or None (then 'opus' is not offered)."""
    global _opus_lib, _opus_err
    with _opus_lock:
        if _opus_lib is not None or _opus_err is not None:
            return _opus_lib
        try:
            name = ctypes.util.find_library("opus") or "libopus.so.0"
            lib = ctypes.CDLL(name)
            lib.opus_get_version_string.restype = ctypes.c_char_p
            lib.opus_encoder_create.restype = ctypes.c_void_p
            lib.opus_encoder_create.argtypes = [ctypes.c_int32, ctypes.c_int, ctypes.c_int,
                                                ctypes.POINTER(ctypes.c_int)]
            lib.opus_encode.restype = ctypes.c_int32
            lib.opus_encode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int,
                                        ctypes.c_char_p, ctypes.c_int32]
            lib.opus_encoder_destroy.argtypes = [ctypes.c_void_p]
            lib.opus_encoder_ctl.restype = ctypes.c_int      # variadic: argtypes left unset
            lib.opus_decoder_create.restype = ctypes.c_void_p
            lib.opus_decoder_create.argtypes = [ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            lib.opus_decode.restype = ctypes.c_int
            lib.opus_decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
                                        ctypes.POINTER(ctypes.c_int16), ctypes.c_int, ctypes.c_int]
            lib.opus_decoder_destroy.argtypes = [ctypes.c_void_p]
            _opus_lib = lib
        except Exception as e:  # library missing or symbols absent
            _opus_err = repr(e)
        return _opus_lib


def opus_version():
    lib = load_opus()
    return lib.opus_get_version_string().decode() if lib else None


class OpusEncoder:
    """Mono Opus encoder, 20 ms packets, VOIP application, speech signal hint."""

    def __init__(self, sample_rate, bitrate=24000, complexity=5):
        lib = load_opus()
        if lib is None:
            raise RuntimeError(f"libopus not available: {_opus_err}")
        if sample_rate not in OPUS_RATES:
            raise ValueError(f"Opus needs one of {OPUS_RATES} Hz, got {sample_rate}")
        err = ctypes.c_int(0)
        st = lib.opus_encoder_create(sample_rate, 1, OPUS_APPLICATION_VOIP, ctypes.byref(err))
        if not st or err.value != 0:
            raise RuntimeError(f"opus_encoder_create failed ({err.value})")
        self.lib, self.st, self.sr = lib, ctypes.c_void_p(st), sample_rate
        self.frame = sample_rate * OPUS_FRAME_MS // 1000
        for req, val in ((OPUS_SET_BITRATE, bitrate), (OPUS_SET_COMPLEXITY, complexity),
                         (OPUS_SET_SIGNAL, OPUS_SIGNAL_VOICE), (OPUS_SET_VBR, 1)):
            r = lib.opus_encoder_ctl(self.st, ctypes.c_int(req), ctypes.c_int32(val))
            if r != 0:
                raise RuntimeError(f"opus_encoder_ctl({req}, {val}) failed ({r})")
        la = ctypes.c_int32(0)
        lib.opus_encoder_ctl(self.st, ctypes.c_int(OPUS_GET_LOOKAHEAD), ctypes.byref(la))
        self.lookahead = int(la.value)
        self._out = ctypes.create_string_buffer(1500)

    def encode(self, pcm):
        """int16 array whose length is a multiple of self.frame -> list of packets (bytes)."""
        pcm = np.ascontiguousarray(pcm, dtype=np.int16)
        F = self.frame
        assert len(pcm) % F == 0
        i16p = ctypes.POINTER(ctypes.c_int16)
        out = []
        for i in range(len(pcm) // F):
            view = pcm[i * F:(i + 1) * F]                      # contiguous slice, no copy
            n = self.lib.opus_encode(self.st, view.ctypes.data_as(i16p), F, self._out, len(self._out))
            if n < 0:
                raise RuntimeError(f"opus_encode failed ({n})")
            out.append(self._out.raw[:n])
        return out

    def close(self):
        if self.st:
            self.lib.opus_encoder_destroy(self.st)
            self.st = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class OpusDecoder:
    """Mono Opus decoder (tests and bench/listen_client.py only; browsers use the WASM build)."""

    def __init__(self, sample_rate):
        lib = load_opus()
        if lib is None:
            raise RuntimeError(f"libopus not available: {_opus_err}")
        err = ctypes.c_int(0)
        st = lib.opus_decoder_create(sample_rate, 1, ctypes.byref(err))
        if not st or err.value != 0:
            raise RuntimeError(f"opus_decoder_create failed ({err.value})")
        self.lib, self.st, self.sr = lib, ctypes.c_void_p(st), sample_rate
        self._pcm = (ctypes.c_int16 * (sample_rate * 120 // 1000))()

    def decode(self, packet):
        n = self.lib.opus_decode(self.st, packet, len(packet), self._pcm, len(self._pcm), 0)
        if n < 0:
            raise ValueError(f"opus_decode failed ({n})")
        return np.ctypeslib.as_array(self._pcm)[:n].copy()

    def close(self):
        if self.st:
            self.lib.opus_decoder_destroy(self.st)
            self.st = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def opus_rate_for(sr):
    """Opus input rate for a TTS rate: 16 kHz voices stay 16 kHz, 22.05/24/44.1/48 kHz -> 24 kHz."""
    return 16000 if sr <= 16000 else 24000


# --------------------------------------------------------------------------- per-channel encoder
class ChannelEncoder:
    """Turns one published PCM chunk into aligned frames for every requested codec.

    All codecs produce the same number of frames for a chunk (frame k covers the same time span),
    so one per-channel seq numbers them all. The Opus stream is continuous per channel; each
    chunk is zero-padded to whole 20 ms packets plus at least the encoder look-ahead, so a chunk's
    last syllable is never held back until the next chunk arrives (costs <= ~27 ms of silence at
    chunk ends, which fall at clause boundaries).
    """

    def __init__(self, frame_ms=200, ulaw_rate=16000, opus_bitrate=24000, opus_complexity=5):
        if frame_ms % OPUS_FRAME_MS:
            raise ValueError("frame_ms must be a multiple of 20")
        self.frame_ms = frame_ms
        self.ulaw_rate = ulaw_rate
        self.opus_bitrate, self.opus_complexity = opus_bitrate, opus_complexity
        self.lock = threading.Lock()      # held across encode + hand-off: keeps Opus order
        self._opus = None
        self.last_seg = None              # FIRST-flag bookkeeping (under self.lock)
        self.last_sr = None               # rate of the last chunk (for end-of-segment markers)

    def _opus_enc(self, rate):
        if self._opus is None or self._opus.sr != rate:
            if self._opus is not None:
                self._opus.close()
            self._opus = OpusEncoder(rate, self.opus_bitrate, self.opus_complexity)
        return self._opus

    def n_frames(self, n, sr):
        return max(1, math.ceil(n / max(1, sr * self.frame_ms // 1000)))

    def out_rate(self, codec, sr):
        if codec == CODEC_ULAW:
            return self.ulaw_rate or sr
        if codec == CODEC_OPUS:
            return opus_rate_for(sr)
        return sr

    def empty(self, codecs, sr):
        """One zero-sample frame per codec (an end-of-segment marker)."""
        sr = sr if sr > 0 else (self.last_sr or 16000)
        return 1, {c: (self.out_rate(c, sr), [(0, b"", 0)]) for c in codecs}

    def encode(self, pcm, sr, codecs):
        """pcm int16 mono at sr -> (n_frames, {codec: (rate, [(n_samples, payload, n_packets)])})."""
        self.last_sr = sr
        n = len(pcm)
        flen = max(1, sr * self.frame_ms // 1000)
        n_frames = max(1, math.ceil(n / flen))
        bounds = [min(k * flen, n) / sr for k in range(n_frames + 1)]   # seconds
        out = {}
        for codec in codecs:
            if codec == CODEC_PCM:
                frames = []
                for k in range(n_frames):
                    a, b = k * flen, min((k + 1) * flen, n)
                    frames.append((b - a, pcm[a:b].tobytes(), 0))
                out[codec] = (sr, frames)
            elif codec == CODEC_ULAW:
                rate = self.ulaw_rate or sr
                x = resample_i16(pcm, sr, rate)
                idx = [min(int(round(t * rate)), len(x)) for t in bounds]
                idx[-1] = len(x)
                frames = [(idx[k + 1] - idx[k], ulaw_encode(x[idx[k]:idx[k + 1]]), 0)
                          for k in range(n_frames)]
                out[codec] = (rate, frames)
            elif codec == CODEC_OPUS:
                rate = opus_rate_for(sr)
                enc = self._opus_enc(rate)
                x = resample_i16(pcm, sr, rate)
                F = enc.frame
                if len(x):
                    pad = (-len(x)) % F
                    if pad < enc.lookahead:
                        pad += F
                    x = np.concatenate([x, np.zeros(pad, np.int16)])
                packets = enc.encode(x) if len(x) else []
                cut = [min(int(round(t * rate / F)), len(packets)) for t in bounds]
                cut[-1] = len(packets)                      # padding packets go to the last frame
                frames = []
                for k in range(n_frames):
                    pk = packets[cut[k]:cut[k + 1]]
                    payload = b"".join(len(p).to_bytes(2, "little") + p for p in pk)
                    frames.append((len(pk) * F, payload, len(pk)))
                out[codec] = (rate, frames)
        return n_frames, out

    def close(self):
        if self._opus is not None:
            self._opus.close()
            self._opus = None
