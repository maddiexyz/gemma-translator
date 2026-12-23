"""TTS stage of the edge speech-to-speech translator: one Voice per target language. Each node
(sim/node.py) builds one Voice for the language it plays; the hub never synthesizes. (The earlier
single-box s2st.device ran one Voice per listened-to language in-process, see HISTORY.md.)

    from s2st.tts import Voice, PRIMARY, FAST
    v = Voice("npi_Deva")                    # primary voice, 1 intra-op thread
    audio, sr = v.synth("नमस्ते संसार।")        # np.int16 mono, sample rate
    for s in v.synth_sentences(text):        # one item per sentence: (text, audio, sample_rate)
        play(s.audio, s.sample_rate)
    for chunk in v.synth_stream(text):       # neural voices: audio in decoder-sized chunks
        play(chunk, v.sample_rate)

Languages are NLLB codes (npi_Deva, dzo_Tibt, urd_Arab, afr_Latn, swh_Latn, fra_Latn, zsm_Latn,
mya_Mymr, sin_Sinh, vie_Latn); short ISO codes (ne, dz, ur, af, sw, fr, ms, my, si, vi) work too.

Backends
  piper   Piper VITS voices (rhasspy/piper-voices). Text -> espeak-ng phonemes -> ids with the
          piper-tts package (its bundled espeak-ng), then ONNX Runtime. tts/prepare_piper.py turns
          each voice into <voice>.enc.onnx + <voice>.dec.onnx whose random-normal ops read seeded
          noise buffers instead (same weights, deterministic, decoder can be chunked). The original
          single .onnx is used only if the split files are missing (then noise is not seeded).
  mms     Meta MMS-TTS VITS (facebook/mms-tts-dzo/-mya/-zlm), exported by tools/export_mms_onnx.py
          to enc.onnx + dec.onnx (+ int8). Text frontend = MMSFrontend, an exact port of
          transformers' VitsTokenizer (per-character ids, blank id 0 interspersed, no uroman).
  espeak  espeak-ng formant synthesis through the CLI (no Dzongkha voice exists).

All neural voices: noise_scale / length_scale / noise_w as in the voice config, noise drawn from
fixed seeded standard-normal buffers (same text + seed -> same audio), configurable ORT intra-op
threads. Runtime deps: numpy, onnxruntime, piper-tts (piper voices), espeak-ng CLI (espeak voices).
"""
import json
import os
import re
import shutil
import subprocess
import threading
import unicodedata
from collections import namedtuple

import numpy as np

MODEL_ROOT = os.environ.get("TTS_MODEL_DIR", "/data/models/tts")
HOP = 256

# Streaming decoder windows (frames of HOP samples). The encoder runs on the whole utterance, then
# the decoder runs on windows of z with STREAM_OVERLAP frames of context on each side (>= the
# decoder receptive field, so the joined audio equals the one-pass decode to float precision).
# Default (results/node/, NODE_MEMORY.md): a small first window for early first audio, then
# 128-frame windows, which cut the overlap recompute from 1.37-1.89x of one-pass (32-frame
# windows) to about 1.0-1.2x. STREAM_GROW doubles each window after the first up to STREAM_CHUNK
# (32, 64, 128, 128, ...) so a slow node finishes the next window before the previous one has
# played; False jumps straight from the first window to STREAM_CHUNK.
STREAM_FIRST = 32
STREAM_CHUNK = 128
STREAM_OVERLAP = 16
STREAM_GROW = True

TARGETS = ["npi_Deva", "dzo_Tibt", "urd_Arab", "afr_Latn", "swh_Latn",
           "fra_Latn", "zsm_Latn", "mya_Mymr", "sin_Sinh", "vie_Latn"]
ALIASES = {"ne": "npi_Deva", "npi": "npi_Deva", "nep": "npi_Deva", "dz": "dzo_Tibt", "dzo": "dzo_Tibt",
           "ur": "urd_Arab", "urd": "urd_Arab", "af": "afr_Latn", "afr": "afr_Latn", "sw": "swh_Latn",
           "swh": "swh_Latn", "swa": "swh_Latn", "fr": "fra_Latn", "fra": "fra_Latn", "ms": "zsm_Latn",
           "zsm": "zsm_Latn", "zlm": "zsm_Latn", "msa": "zsm_Latn", "my": "mya_Mymr", "mya": "mya_Mymr",
           "si": "sin_Sinh", "sin": "sin_Sinh", "vi": "vie_Latn", "vie": "vie_Latn"}


def canon_lang(lang):
    if lang in TARGETS:
        return lang
    l = ALIASES.get(lang.lower().split("_")[0].split("-")[0])
    if l is None:
        raise ValueError(f"unknown language {lang!r}; use one of {TARGETS}")
    return l


def _piper(lang, key):
    return {"engine": "piper", "lang": lang, "key": key, "onnx": f"{lang}/{key}.onnx",
            "config": f"{lang}/{key}.onnx.json", "enc": f"{lang}/{key}.enc.onnx",
            "dec": f"{lang}/{key}.dec.onnx"}


def _mms(lang, iso, prec):
    enc, dec = {"fp32": ("enc.onnx", "dec.onnx"), "int8": ("enc.int8.onnx", "dec.int8.onnx"),
                "int8dec": ("enc.onnx", "dec.int8.onnx")}[prec]
    d = f"{lang}/mms-{iso}"
    return {"engine": "mms", "lang": lang, "iso": iso, "precision": prec, "dir": d,
            "enc": f"{d}/{enc}", "dec": f"{d}/{dec}"}


PIPER_KEYS = {
    "npi_Deva": ["ne_NP-chitwan-medium", "ne_NP-google-x_low"],
    "urd_Arab": ["ur_PK-fasih-medium"],
    "afr_Latn": ["af_ZA-google-medium"],
    "swh_Latn": ["sw_CD-lanfrica-medium"],
    "fra_Latn": ["fr_FR-siwis-medium", "fr_FR-siwis-low"],
    "sin_Sinh": ["si_LK-google-medium"],
    "vie_Latn": ["vi_VN-vais1000-medium", "vi_VN-25hours_single-low"],
}
MMS_ISO = {"dzo_Tibt": "dzo", "mya_Mymr": "mya", "zsm_Latn": "zlm"}
# espeak-ng voice names (system espeak-ng CLI); Dzongkha/Tibetan has no espeak-ng voice
ESPEAK = {"npi_Deva": "ne", "urd_Arab": "ur", "afr_Latn": "af", "swh_Latn": "sw", "fra_Latn": "fr-fr",
          "zsm_Latn": "ms", "mya_Mymr": "my", "sin_Sinh": "si", "vie_Latn": "vi"}

VOICES = {}
for _l, _keys in PIPER_KEYS.items():
    for _k in _keys:
        VOICES[f"piper:{_k}"] = _piper(_l, _k)
        VOICES[f"piper:{_k}-int8"] = dict(_piper(_l, _k), precision="int8", enc=f"{_l}/{_k}.enc.int8.onnx",
                                          dec=f"{_l}/{_k}.dec.int8.onnx")
        VOICES[f"piper:{_k}-int8dec"] = dict(_piper(_l, _k), precision="int8dec", dec=f"{_l}/{_k}.dec.int8.onnx")
for _l, _iso in MMS_ISO.items():
    VOICES[f"mms:{_iso}"] = _mms(_l, _iso, "fp32")
    VOICES[f"mms:{_iso}-int8"] = _mms(_l, _iso, "int8")
    VOICES[f"mms:{_iso}-int8dec"] = _mms(_l, _iso, "int8dec")
for _l, _v in ESPEAK.items():
    VOICES[f"espeak:{_v}"] = {"engine": "espeak", "lang": _l, "voice": _v}

# best available neural voice per language (quality first, licence notes in tts/MANIFEST.json)
PRIMARY = {
    "npi_Deva": "piper:ne_NP-chitwan-medium",
    "dzo_Tibt": "mms:dzo",
    "urd_Arab": "piper:ur_PK-fasih-medium",
    "afr_Latn": "piper:af_ZA-google-medium",
    "swh_Latn": "piper:sw_CD-lanfrica-medium",
    "fra_Latn": "piper:fr_FR-siwis-medium",
    "zsm_Latn": "mms:zlm",
    "mya_Mymr": "mms:mya",
    "sin_Sinh": "piper:si_LK-google-medium",
    "vie_Latn": "piper:vi_VN-vais1000-medium",
}
# smallest neural voice per language: 16 kHz Piper low/x_low where one exists. MMS has one
# architecture; FAST uses its int8 HiFi-GAN decoder (about 94% of MMS compute) with the fp32
# encoder, because the fully int8 encoder changed 6-15% of the token durations in verification
# while the int8 decoder kept every frame (waveform corr 0.989-0.998 vs fp32).
FAST = {
    "npi_Deva": "piper:ne_NP-google-x_low",
    "dzo_Tibt": "mms:dzo-int8dec",
    "urd_Arab": "piper:ur_PK-fasih-medium",
    "afr_Latn": "piper:af_ZA-google-medium",
    "swh_Latn": "piper:sw_CD-lanfrica-medium",
    "fra_Latn": "piper:fr_FR-siwis-low",
    "zsm_Latn": "mms:zlm-int8dec",
    "mya_Mymr": "mms:mya-int8dec",
    "sin_Sinh": "piper:si_LK-google-medium",
    "vie_Latn": "piper:vi_VN-25hours_single-low",
}
ESPEAK_VOICE = {l: f"espeak:{v}" for l, v in ESPEAK.items()}


def voice_id_for(lang, variant="primary"):
    lang = canon_lang(lang)
    table = {"primary": PRIMARY, "fast": FAST, "espeak": ESPEAK_VOICE}.get(variant)
    if table is None:
        raise ValueError(f"variant must be primary|fast|espeak, got {variant!r}")
    if lang not in table:
        raise ValueError(f"no {variant} voice for {lang} (espeak-ng has no Dzongkha voice)")
    return table[lang]


# ------------------------------------------------------------------------------------------------
# sentence splitting

NATIVE_ENDS = "।॥။།༎؟۔"           # danda, double danda, Myanmar section, Tibetan shad / nyis shad, Arabic ? , Urdu full stop
LATIN_ENDS = ".!?"
CLOSERS = "\"'”’»)]}›"
CLAUSE_MARKS = ",;:،؛၊、"           # used only to break over-long sentences (max_chars)
_ABBREV = {"dr", "mr", "mrs", "ms", "st", "prof", "m", "mm", "mme", "mlle", "no", "vs", "etc", "jr", "sr"}


def split_sentences(text, min_chars=1, max_chars=None):
    """Split text after sentence punctuation (। ॥ ။ ། ༎ ؟ ۔ . ! ?). A '.', '!' or '?' ends a
    sentence only before whitespace or end of text (so 3.5 and a.m. stay whole) and not after a
    single letter or a short abbreviation. Segments shorter than min_chars are merged into the
    next one; segments longer than max_chars are broken at the last clause mark or space."""
    text = text.strip()
    out, start, i, n = [], 0, 0, len(text)
    while i < n:
        ch = text[i]
        if ch in NATIVE_ENDS or ch in LATIN_ENDS:
            j = i + 1
            while j < n and (text[j] in CLOSERS or text[j] in NATIVE_ENDS or text[j] in LATIN_ENDS):
                j += 1
            end = True
            if ch in LATIN_ENDS and not (j >= n or text[j].isspace()):
                end = False
            if end and ch == ".":
                m = re.search(r"(\w+)\.$", text[start:i + 1])
                if m and (len(m.group(1)) == 1 and m.group(1).isalpha() or m.group(1).lower() in _ABBREV):
                    end = False
            if end:
                seg = text[start:j].strip()
                if seg:
                    out.append(seg)
                start = j
            i = j
            continue
        i += 1
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    if out:                                   # punctuation-only pieces (a lone "༎", '"') join the previous one
        joined = [out[0]]
        for seg in out[1:]:
            if any(ch.isalnum() for ch in seg):
                joined.append(seg)
            else:
                joined[-1] = f"{joined[-1]} {seg}"
        out = joined
    if min_chars > 1:
        merged, buf = [], ""
        for s in out:
            buf = f"{buf} {s}".strip() if buf else s
            if len(buf) >= min_chars:
                merged.append(buf)
                buf = ""
        if buf:
            if merged:
                merged[-1] = f"{merged[-1]} {buf}"
            else:
                merged.append(buf)
        out = merged
    if max_chars:
        out = [p for s in out for p in _break_long(s, max_chars)]
    return out


def _break_long(s, max_chars):
    parts = []
    while len(s) > max_chars:
        cut = max((s.rfind(c, 0, max_chars) for c in CLAUSE_MARKS), default=-1)
        if cut <= 0:
            cut = s.rfind(" ", 0, max_chars)
        if cut <= 0:
            break
        parts.append(s[:cut + 1].strip())
        s = s[cut + 1:].strip()
    if s:
        parts.append(s)
    return parts


# ------------------------------------------------------------------------------------------------
# seeded noise

_NOISE = {}
_NOISE_LOCK = threading.Lock()


def noise_buffers(seed, channels, n):
    """float32 [1, channels, >=n] standard-normal buffer. Column t is the same for any n (rows of
    a (n, channels) draw are generated in order), so growing the buffer never changes the noise
    an utterance already got. Cached per (seed, channels) and shared by all voices."""
    with _NOISE_LOCK:
        buf = _NOISE.get((seed, channels))
        if buf is None or buf.shape[2] < n:
            m = max(n, 2 * buf.shape[2] if buf is not None else n)
            rng = np.random.default_rng(seed)
            buf = np.ascontiguousarray(rng.standard_normal((m, channels), dtype=np.float32).T[None])
            _NOISE[(seed, channels)] = buf
        return buf


# ------------------------------------------------------------------------------------------------
# MMS text frontend (exact port of transformers' VitsTokenizer for is_uroman=False, phonemize=False)

class MMSFrontend:
    def __init__(self, model_dir):
        self.encoder = json.load(open(os.path.join(model_dir, "vocab.json"), encoding="utf-8"))
        tc = json.load(open(os.path.join(model_dir, "tokenizer_config.json"), encoding="utf-8"))
        self.add_blank = tc.get("add_blank", True)
        self.normalize = tc.get("normalize", True)
        if tc.get("is_uroman") or tc.get("phonemize"):
            raise NotImplementedError("uroman / phonemized MMS voices are not supported (none of the targets need it)")
        self.language = tc.get("language")
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.blank = self.decoder[0]
        pad, unk = tc.get("pad_token"), tc.get("unk_token", "<unk>")
        # added (special) tokens: HF keeps vocab ids for tokens already in the vocab, appends the rest
        added = {}
        nxt = len(self.encoder)
        for t in (pad, unk):
            if t is None or t in added:
                continue
            if t in self.encoder:
                added[t] = self.encoder[t]
            else:
                added[t] = nxt
                nxt += 1
        self.added = dict(sorted(added.items(), key=lambda kv: kv[1]))
        self.unk_id = self.added.get(unk, self.encoder.get(unk))
        self._all_vocab = list(self.encoder.keys()) + list(self.added.keys())
        self._added_by_len = sorted(self.added, key=len, reverse=True)

    def normalize_text(self, s):
        out, i = [], 0
        while i < len(s):
            for w in self._all_vocab:
                if s.startswith(w, i):
                    out.append(w)
                    i += len(w)
                    break
            else:
                out.append(s[i].lower())
                i += 1
        return "".join(out)

    def prepare(self, text):
        if self.normalize:
            text = self.normalize_text(text)
        if self.language == "ron":
            text = text.replace("ț", "ţ")
        if self.normalize:
            text = "".join(c for c in text if c in self.encoder).strip()
        return text

    def tokens(self, text):
        text = self.prepare(text)
        chunks, cur, i = [], [], 0
        while i < len(text):
            for t in self._added_by_len:
                if text.startswith(t, i):
                    if cur:
                        chunks.append(("".join(cur), False))
                        cur = []
                    chunks.append((t, True))
                    i += len(t)
                    break
            else:
                cur.append(text[i])
                i += 1
        if cur:
            chunks.append(("".join(cur), False))
        toks = []
        for c, special in chunks:
            if special:
                toks.append(c)
            elif self.add_blank:
                inter = [self.blank] * (2 * len(c) + 1)
                inter[1::2] = list(c)
                toks.extend(inter)
            else:
                toks.extend(c)
        return toks

    def ids(self, text):
        """Token ids exactly as VitsTokenizer(text)['input_ids']."""
        return [self.added[t] if t in self.added else self.encoder.get(t, self.unk_id) for t in self.tokens(text)]

    def missing_chars(self, text):
        """Characters of text (after lower-casing) that the voice drops because they are not in its vocab."""
        t = self.normalize_text(text) if self.normalize else text
        return {c for c in t if c not in self.encoder and not c.isspace()}

    def rescue(self, text, char_map=None):
        """Replace characters missing from the vocab (not part of VitsTokenizer; see mms_prenormalize)."""
        char_map = char_map or {}
        out = []
        for c in text:
            lc = c.lower() if self.normalize else c
            if lc in self.encoder or c.isspace():
                out.append(c)
                continue
            m = char_map.get(c) or char_map.get(lc)
            if m is not None and all(x in self.encoder for x in m):
                out.append(m)
                continue
            d = unicodedata.normalize("NFD", lc)
            if len(d) > 1 and all(x in self.encoder for x in d):
                out.append(d)
                continue
            base = "".join(x for x in d if x in self.encoder)
            out.append(base if (base and not unicodedata.category(c).startswith("P")) else c)
        return "".join(out)


# MMS text normalisation that runs *before* the tokenizer: numbers are spelled out (MMS vocabularies
# have no or only some digits, so digits would be dropped or read as stray Bible verse numbers) and
# characters outside the vocabulary are mapped to the nearest one where that is unambiguous.

_MS_ONES = ["kosong", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "lapan", "sembilan"]


def _ms_int(n):
    if n < 10:
        return _MS_ONES[n]
    if n == 10:
        return "sepuluh"
    if n == 11:
        return "sebelas"
    if n < 20:
        return f"{_MS_ONES[n - 10]} belas"
    if n < 100:
        t, o = divmod(n, 10)
        return f"{_MS_ONES[t]} puluh" + (f" {_MS_ONES[o]}" if o else "")
    for unit, word, se in ((10 ** 9, "bilion", "satu"), (10 ** 6, "juta", "satu"), (1000, "ribu", "se"), (100, "ratus", "se")):
        if n >= unit:
            q, r = divmod(n, unit)
            head = ("se" + word) if (q == 1 and se == "se") else f"{_ms_int(q)} {word}"
            return head + (f" {_ms_int(r)}" if r else "")
    return str(n)


def _ms_numbers(text):
    def num(m):
        s = m.group(0)
        if re.fullmatch(r"\d{1,3}(,\d{3})+", s):
            return _ms_int(int(s.replace(",", "")))
        if re.fullmatch(r"\d+[.,]\d+", s):
            a, b = re.split(r"[.,]", s)
            return f"{_ms_int(int(a))} perpuluhan " + " ".join(_MS_ONES[int(d)] for d in b)
        return _ms_int(int(s)) if len(s) <= 12 else " ".join(_MS_ONES[int(d)] for d in s)
    text = re.sub(r"(\d)\s*%", r"\1 peratus", text)
    return re.sub(r"\d{1,3}(?:,\d{3})+|\d+[.,]\d+|\d+", num, text)


_MY_DIGITS = ["သုည", "တစ်", "နှစ်", "သုံး", "လေး", "ငါး", "ခြောက်", "ခုနစ်", "ရှစ်", "ကိုး"]
# Burmese cardinals: digit + power word; ဆယ်/ရာ/ထောင် take the creaky tone (ဆယ့်/ရာ့/ထောင့်) when
# more digits follow (25 = နှစ်ဆယ့်ငါး, 2500 = နှစ်ထောင့်ငါးရာ).
_MY_POWERS = [(10 ** 6, "သန်း", "သန်း"), (10 ** 5, "သိန်း", "သိန်း"), (10 ** 4, "သောင်း", "သောင်း"),
              (1000, "ထောင်", "ထောင့်"), (100, "ရာ", "ရာ့"), (10, "ဆယ်", "ဆယ့်")]


def _my_int(n):
    if n == 0:
        return _MY_DIGITS[0]
    out = []
    for p, word, creaky in _MY_POWERS:
        q, n = divmod(n, p)
        if q:
            out.append(_MY_DIGITS[q] + (creaky if n else word))
    if n:
        out.append(_MY_DIGITS[n])
    return "".join(out)


def _my_numbers(text):
    def dval(sv):
        return [int(unicodedata.digit(c)) for c in sv if c.isdigit()]

    def rep(m):
        sv = m.group(0)
        if re.search(r"[.]", sv) and not re.fullmatch(r"[0-9၀-၉]{1,3}(?:,[0-9၀-၉]{3})+", sv):
            a, b = sv.split(".", 1)
            return f" {rep_int(a)} ဒသမ {' '.join(_MY_DIGITS[d] for d in dval(b))} "
        return f" {rep_int(sv)} "

    def rep_int(sv):
        ds = dval(sv)
        if not ds:
            return sv
        if len(ds) > 7 or (len(ds) > 1 and ds[0] == 0):
            return " ".join(_MY_DIGITS[d] for d in ds)          # phone numbers, codes: digit by digit
        return _my_int(int("".join(map(str, ds))))
    return re.sub(r"[0-9၀-၉]{1,3}(?:,[0-9၀-၉]{3})+|[0-9၀-၉]+(?:\.[0-9၀-၉]+)?", rep, text)


_BO_DIGITS = ["ཀླད་ཀོར", "གཅིག", "གཉིས", "གསུམ", "བཞི", "ལྔ", "དྲུག", "བདུན", "བརྒྱད", "དགུ"]


def _digits_to_words(text, words, native_zero):
    """Digit-by-digit reading (Latin and native digits), used for Dzongkha: its cardinal grammar
    is not implemented, but a digit string read digit by digit is still intelligible."""
    def rep(m):
        return " " + " ".join(words[int(unicodedata.digit(c))] for c in m.group(0) if c.isdigit()) + " "
    return re.sub(r"[0-9" + native_zero + r"-" + chr(ord(native_zero) + 9) + r"]+", rep, text)


# characters NLLB / FLORES text uses that an MMS vocabulary lacks, mapped to the closest in-vocab
# spelling (found with tts/functional_test.py coverage). Only applied to characters missing from
# the vocab; a mapping whose target is not in the vocab is ignored.
#  dzo: Tibetan retroflex letters (Indic/foreign words) -> dental ones; non-breaking tsheg ->
#       tsheg; vowel signs ai/au/reversed-i -> e/o/i; anusvara -> ma
#  mya: the logographic symbols are words: ၏ (genitive, read "i.") -> ဣ, ၍ ("ywe") -> ရွေ့,
#       ၌ ("hnaik") -> နှိုက်, ၎ (in ၎င်း "lagaung:") -> လဂေါ
#  zlm: v and x are not in the MMS Malay vocab: v -> f, x -> ks
MMS_CHAR_MAP = {
    "dzo": {"ཊ": "ཏ", "ཋ": "ཐ", "ཎ": "ན", "ཥ": "ཤ", "ྚ": "ྟ", "ྜ": "ྡ", "ྞ": "ྣ", "༌": "་",
            "ཻ": "ེ", "ཽ": "ོ", "ྀ": "ི", "ཾ": "མ"},
    "mya": {"၏": "ဣ", "၍": "ရွေ့", "၌": "နှိုက်", "၎": "လဂေါ"},
    "zlm": {"v": "f", "x": "ks"},
}
# MMS voices whose vocabulary has no Latin letters: Latin-script runs (names NLLB copies from the
# English source, e.g. "Stanford", "JAS 39C Gripen") would be silently deleted, so they are spoken
# by espeak-ng English instead (Voice(..., mms_latin='espeak'|'drop')).
MMS_LATIN_FOREIGN = {"dzo", "mya"}
_LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:['’.\-][A-Za-z0-9]+)*"
                        r"(?:[ ,]+[A-Za-z0-9][A-Za-z0-9]*(?:['’.\-][A-Za-z0-9]+)*)*")


def mms_prenormalize(iso, text, fe=None, char_map=True, numbers=True):
    """Spell out numbers, then rescue out-of-vocab characters (explicit map, else the canonical
    decomposition if all its parts are in the vocab, else its in-vocab base letters)."""
    if numbers:
        if iso == "zlm":
            text = _ms_numbers(text)
        elif iso == "mya":
            text = _my_numbers(text)
        elif iso == "dzo":
            text = _digits_to_words(text, _BO_DIGITS, "༠")
    if char_map and fe is not None:
        text = fe.rescue(text, MMS_CHAR_MAP.get(iso, {}))
    return text


# ------------------------------------------------------------------------------------------------
# ONNX Runtime VITS runner (shared by piper and mms voices)

def _session_options(threads, spin=False, affinity=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    if affinity:
        so.add_session_config_entry("session.intra_op_thread_affinities", affinity)
    return so


class _VitsRunner:
    """enc.onnx: (input, [input_lengths], scales, [sid], noise_dp, noise_z) -> z [1,C,F] (+ dur)
       dec.onnx: (z, [sid]) -> audio.  Falls back to a single full graph (no seeded noise)."""

    def __init__(self, enc=None, dec=None, full=None, threads=1, spin=False, affinity=None, seed=0):
        import onnxruntime as ort
        so = _session_options(threads, spin, affinity)
        prov = ["CPUExecutionProvider"]
        self.full = ort.InferenceSession(full, so, providers=prov) if full else None
        self.enc = ort.InferenceSession(enc, so, providers=prov) if enc else None
        self.dec = ort.InferenceSession(dec, so, providers=prov) if dec else None
        self.seed = int(seed)
        if self.enc is not None:
            self.enc_in = {i.name: i for i in self.enc.get_inputs()}
            self.dec_in = {i.name for i in self.dec.get_inputs()}
            nz = self.enc_in.get("noise_z")
            c = nz.shape[1] if nz is not None else None
            self.channels = c if isinstance(c, int) else 192
        else:
            self.enc_in = {i.name: i for i in self.full.get_inputs()}
        self.nz_len = 4096
        self.last_dur = None

    def _feed(self, names, ids, scales, sid):
        feed = {"input": np.asarray(ids, np.int64)[None],
                "input_lengths": np.array([len(ids)], np.int64),
                "scales": np.asarray(scales, np.float32)}
        if "sid" in names:
            feed["sid"] = np.array([0 if sid is None else sid], np.int64)
        return {k: v for k, v in feed.items() if k in names}

    def encode(self, ids, scales, sid=None):
        feed = self._feed(self.enc_in, ids, scales, sid)
        for attempt in range(3):
            feed["noise_dp"] = noise_buffers(self.seed, 2, max(len(ids), 1024))
            feed["noise_z"] = noise_buffers(self.seed + 1, self.channels, self.nz_len)
            try:
                out = self.enc.run(None, feed)
                break
            except Exception as e:  # more frames than the prior-noise buffer -> shape mismatch
                if attempt == 2 or not re.search(r"broadcast|dimension|shape", str(e), re.I):
                    raise
                self.nz_len *= 4
        self.last_dur = out[1][0] if len(out) > 1 else None
        return out[0]

    def decode(self, z, sid=None):
        feed = {"z": z}
        if "sid" in self.dec_in:
            feed["sid"] = np.array([0 if sid is None else sid], np.int64)
        return self.dec.run(None, feed)[0].reshape(-1)

    def ids_to_audio(self, ids, scales, sid=None):
        if self.enc is None:
            return self.full.run(None, self._feed(self.enc_in, ids, scales, sid))[0].reshape(-1)
        return self.decode(self.encode(ids, scales, sid), sid)

    def ids_to_chunks(self, ids, scales, sid=None, chunk=None, overlap=None, first_chunk=None, grow=None):
        """Decode z in overlapping windows; yields float32 audio pieces whose concatenation equals
        the whole-utterance decode to float precision when overlap >= the decoder receptive field
        (about 14 frames for the MMS/HiFi-GAN-V1 decoder, under 4 for Piper medium/low)."""
        if self.enc is None:
            yield self.ids_to_audio(ids, scales, sid)
            return
        chunk = STREAM_CHUNK if chunk is None else chunk
        overlap = STREAM_OVERLAP if overlap is None else overlap
        first_chunk = STREAM_FIRST if first_chunk is None else first_chunk
        grow = STREAM_GROW if grow is None else grow
        z = self.encode(ids, scales, sid)
        F = z.shape[2]
        start, size = 0, (first_chunk or chunk)
        while start < F:
            stop = min(F, start + size)
            lo, hi = max(0, start - overlap), min(F, stop + overlap)
            a = self.decode(np.ascontiguousarray(z[:, :, lo:hi]), sid)
            yield a[(start - lo) * HOP:(stop - lo) * HOP]
            start, size = stop, (min(chunk, size * 2) if grow else chunk)


def _to_int16(a, normalize=True, peak=0.95):
    a = np.asarray(a, np.float32)
    if normalize:
        m = float(np.max(np.abs(a))) if a.size else 0.0
        if m > 1e-8:
            a = a * (peak / m)
    return (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16)


# ------------------------------------------------------------------------------------------------
# backends

class _PiperBackend:
    def __init__(self, spec, root, threads, spin, affinity, seed, speaker_id=None, length_scale=None,
                 noise_scale=None, noise_w=None):
        from piper_tts.config import PiperConfig
        from piper_tts.voice import PiperVoice
        cfg_d = json.load(open(os.path.join(root, spec["config"]), encoding="utf-8"))
        self.cfg = PiperConfig.from_dict(cfg_d)
        self.pv = PiperVoice(session=None, config=self.cfg)      # used for phonemization only
        enc, dec = os.path.join(root, spec["enc"]), os.path.join(root, spec["dec"])
        if os.path.exists(enc) and os.path.exists(dec):
            self.runner = _VitsRunner(enc=enc, dec=dec, threads=threads, spin=spin, affinity=affinity, seed=seed)
            self.seeded = True
        else:
            if spec.get("precision") in ("int8", "int8dec"):
                raise FileNotFoundError(f"{enc} / {dec} missing (run tts/prepare_piper.py)")
            self.runner = _VitsRunner(full=os.path.join(root, spec["onnx"]), threads=threads, spin=spin,
                                      affinity=affinity, seed=seed)
            self.seeded = False
        self.sample_rate = self.cfg.sample_rate
        self.sid = (speaker_id if speaker_id is not None else self.cfg.default_speaker_id) if self.cfg.num_speakers > 1 else None
        self.scales = [self.cfg.noise_scale if noise_scale is None else noise_scale,
                       self.cfg.length_scale if length_scale is None else length_scale,
                       self.cfg.noise_w_scale if noise_w is None else noise_w]
        self.missing_phonemes = {}

    def text_to_ids(self, text):
        """List of phoneme-id sequences (piper may find more than one sentence in the text)."""
        seqs = []
        for ph in self.pv.phonemize(text):
            if not ph:
                continue
            for p in ph:
                if p not in self.cfg.phoneme_id_map:
                    self.missing_phonemes[p] = self.missing_phonemes.get(p, 0) + 1
            seqs.append(self.pv.phonemes_to_ids(ph))
        return seqs

    def _scales(self, length_scale):
        if length_scale is None:
            return self.scales
        return [self.scales[0], self.scales[1] * float(length_scale), self.scales[2]]

    def audio(self, text, length_scale=None):
        sc = self._scales(length_scale)
        parts = [self.runner.ids_to_audio(ids, sc, self.sid) for ids in self.text_to_ids(text)]
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def chunks(self, text, length_scale=None, **kw):
        sc = self._scales(length_scale)
        for ids in self.text_to_ids(text):
            yield from self.runner.ids_to_chunks(ids, sc, self.sid, **kw)


class _MMSBackend:
    def __init__(self, spec, root, threads, spin, affinity, seed, length_scale=None, noise_scale=None,
                 noise_w=None, prenormalize=True, latin="espeak"):
        d = os.path.join(root, spec["dir"])
        self.fe = MMSFrontend(d)
        self.iso = spec["iso"]
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
        self.sample_rate = cfg["sampling_rate"]
        self.scales = [cfg.get("noise_scale", 0.667) if noise_scale is None else noise_scale,
                       (1.0 / cfg.get("speaking_rate", 1.0)) if length_scale is None else length_scale,
                       cfg.get("noise_scale_duration", 0.8) if noise_w is None else noise_w]
        self.runner = _VitsRunner(enc=os.path.join(root, spec["enc"]), dec=os.path.join(root, spec["dec"]),
                                  threads=threads, spin=spin, affinity=affinity, seed=seed)
        self.prenormalize = prenormalize
        self.latin = latin if self.iso in MMS_LATIN_FOREIGN else "native"
        self._en = None
        self.seeded = True
        self.missing_chars = {}
        self.latin_runs = 0

    def text_to_ids(self, text):
        if self.prenormalize:
            text = mms_prenormalize(self.iso, text, self.fe)
        for c in self.fe.missing_chars(text):
            self.missing_chars[c] = self.missing_chars.get(c, 0) + 1
        ids = self.fe.ids(text)
        return [ids] if ids else []

    def segments(self, text):
        """[('mms', ids) | ('en', latin_text)] in reading order. Latin runs go to espeak-ng
        English when the voice has no Latin letters (dzo, mya) and mms_latin='espeak'."""
        if self.latin != "espeak":
            return [("mms", ids) for ids in self.text_to_ids(text)]
        out, pos = [], 0
        for m in _LATIN_RUN.finditer(text):
            if sum(ch.isalpha() for ch in m.group(0)) < 1:
                continue
            out += [("mms", ids) for ids in self.text_to_ids(text[pos:m.start()])]
            out.append(("en", m.group(0).strip(" ,")))
            self.latin_runs += 1
            pos = m.end()
        out += [("mms", ids) for ids in self.text_to_ids(text[pos:])]
        return out

    def _english(self, t, length_scale):
        if self._en is None:
            self._en = _EspeakBackend({"voice": "en-us"})
        a = self._en.audio(t, length_scale)
        a = _resample(a, self._en.sample_rate, self.sample_rate)
        m = float(np.abs(a).max()) if a.size else 0.0
        return a * (0.6 / m) if m > 1e-6 else a

    _scales = _PiperBackend._scales
    sid = None

    def audio(self, text, length_scale=None):
        sc = self._scales(length_scale)
        parts = [self.runner.ids_to_audio(x, sc) if k == "mms" else self._english(x, length_scale)
                 for k, x in self.segments(text)]
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def chunks(self, text, length_scale=None, **kw):
        sc = self._scales(length_scale)
        for k, x in self.segments(text):
            if k == "mms":
                yield from self.runner.ids_to_chunks(x, sc, **kw)
            else:
                yield self._english(x, length_scale)


def _resample(a, sr_in, sr_out):
    if sr_in == sr_out or a.size == 0:
        return a.astype(np.float32)
    try:
        import soxr
        return soxr.resample(a.astype(np.float32), sr_in, sr_out).astype(np.float32)
    except ImportError:
        n = int(round(len(a) * sr_out / sr_in))
        return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)


class _EspeakBackend:
    def __init__(self, spec, rate=None, pitch=None, exe=None):
        self.exe = exe or shutil.which("espeak-ng") or "espeak-ng"
        self.voice = spec["voice"]
        self.rate, self.pitch = rate, pitch
        self.sample_rate = 22050
        self.seeded = True

    def audio(self, text, length_scale=None):
        cmd = [self.exe, "-v", self.voice, "-b", "1", "--stdout"]
        rate = self.rate
        if length_scale is not None and length_scale != 1.0:
            rate = (rate or 175) / float(length_scale)        # espeak-ng default rate: 175 wpm
        if rate:
            cmd += ["-s", str(int(round(rate)))]
        if self.pitch is not None:
            cmd += ["-p", str(int(self.pitch))]
        r = subprocess.run(cmd, input=text.replace("\n", " ").encode("utf-8"), capture_output=True, check=True)
        wav = r.stdout
        if wav[:4] != b"RIFF":
            raise RuntimeError(f"espeak-ng returned no WAV: {r.stderr[:200]!r}")
        self.sample_rate = int.from_bytes(wav[24:28], "little")
        pos = 12
        while pos + 8 <= len(wav):
            cid, size = wav[pos:pos + 4], int.from_bytes(wav[pos + 4:pos + 8], "little")
            if cid == b"data":
                data = wav[pos + 8:]
                data = data[:len(data) - (len(data) % 2)]
                return np.frombuffer(data, "<i2").astype(np.float32) / 32768.0
            pos += 8 + size
        return np.zeros(0, np.float32)

    def chunks(self, text, length_scale=None, **kw):
        yield self.audio(text, length_scale)


# ------------------------------------------------------------------------------------------------

SentenceAudio = namedtuple("SentenceAudio", "text audio sample_rate")


class Voice:
    """Voice(lang, variant='primary'|'fast'|'espeak', threads=1).

    voice=<id from VOICES> picks a specific voice instead of the PRIMARY/FAST/espeak table
    (e.g. 'mms:dzo-int8dec', 'piper:ne_NP-google-x_low-int8'). seed fixes the noise buffers;
    normalize peak-normalizes each synthesized sentence to 0.95 full scale (Piper's own default
    normalizes to 1.0); speaker_id applies to multi-speaker Piper voices.
    MMS only: mms_prenormalize spells out numbers and maps out-of-vocab characters (see
    MMS_CHAR_MAP) before the exact VitsTokenizer port; mms_latin='espeak' speaks Latin-script runs
    in Dzongkha/Burmese text with espeak-ng English (resampled to 16 kHz) instead of dropping them
    ('drop' = transformers behaviour)."""

    def __init__(self, lang, variant="primary", threads=1, seed=0, voice=None, model_root=None,
                 speaker_id=None, length_scale=None, noise_scale=None, noise_w=None, normalize=True,
                 spin=False, affinity=None, espeak_rate=None, mms_prenormalize=True, mms_latin="espeak"):
        self.lang = canon_lang(lang)
        self.voice_id = voice or voice_id_for(self.lang, variant)
        spec = VOICES[self.voice_id]
        if spec["lang"] != self.lang:
            raise ValueError(f"{self.voice_id} is a {spec['lang']} voice, not {self.lang}")
        self.engine = spec["engine"]
        self.variant = variant
        self.threads = threads
        self.normalize = normalize
        root = model_root or MODEL_ROOT
        if self.engine == "piper":
            self.backend = _PiperBackend(spec, root, threads, spin, affinity, seed, speaker_id,
                                         length_scale, noise_scale, noise_w)
        elif self.engine == "mms":
            self.backend = _MMSBackend(spec, root, threads, spin, affinity, seed, length_scale,
                                       noise_scale, noise_w, prenormalize=mms_prenormalize, latin=mms_latin)
        else:
            self.backend = _EspeakBackend(spec, rate=espeak_rate)
        self.sample_rate = self.backend.sample_rate

    def __repr__(self):
        return f"Voice({self.lang!r}, voice={self.voice_id!r}, sr={self.sample_rate}, threads={self.threads})"

    def synth(self, text, length_scale=None):
        """Whole text -> (np.int16 mono, sample_rate). Sentences are synthesized one by one.
        length_scale multiplies the voice's own length scale for this call (>1 slower)."""
        parts = [self._sentence(s, length_scale) for s in split_sentences(text)]
        a = np.concatenate(parts) if parts else np.zeros(0, np.int16)
        return a, self.sample_rate

    def synth_sentences(self, text, length_scale=None, with_text=False, min_chars=1, max_chars=None):
        """Generator, one item per sentence: (np.int16 audio, sample_rate), or
        SentenceAudio(text, audio, sample_rate) with with_text=True. Sentences end at
        । ॥ ။ ། ༎ ؟ ۔ . ! ? (see split_sentences); max_chars breaks long ones at clause marks."""
        for s in split_sentences(text, min_chars=min_chars, max_chars=max_chars):
            a = self._sentence(s, length_scale)
            yield SentenceAudio(s, a, self.sample_rate) if with_text else (a, self.sample_rate)

    def synth_stream(self, text, length_scale=None, chunk=None, overlap=None, first_chunk=None, gain=1.0,
                     min_chars=1, max_chars=None, grow=None):
        """Generator of np.int16 chunks: each sentence's latent is decoded in windows (first
        `first_chunk` frames, then growing to `chunk` frames if `grow`; 256 samples per frame) with
        `overlap` frames of context, so the first audio is ready after the encoder and one decoder
        window instead of the whole sentence. None = the module defaults STREAM_*. Fixed gain (no
        per-sentence peak normalization, which would need the whole sentence)."""
        for s in split_sentences(text, min_chars=min_chars, max_chars=max_chars):
            for a in self.backend.chunks(s, length_scale=length_scale, chunk=chunk, overlap=overlap,
                                         first_chunk=first_chunk, grow=grow):
                yield _to_int16(a * gain, normalize=False)

    def _sentence(self, s, length_scale=None):
        a = self.backend.audio(s, length_scale)
        return _to_int16(a, normalize=self.normalize and self.engine != "espeak")

    @property
    def info(self):
        d = {"lang": self.lang, "voice": self.voice_id, "engine": self.engine, "sample_rate": self.sample_rate,
             "threads": self.threads, "seeded_noise": getattr(self.backend, "seeded", None)}
        if hasattr(self.backend, "scales"):
            d["scales"] = dict(zip(("noise_scale", "length_scale", "noise_w"), map(float, self.backend.scales)))
        if getattr(self.backend, "sid", None) is not None:
            d["speaker_id"] = self.backend.sid
        return d


def available(model_root=None):
    """{voice_id: bool} whether the files of each voice exist under model_root."""
    root = model_root or MODEL_ROOT
    out = {}
    for vid, s in VOICES.items():
        if s["engine"] == "espeak":
            out[vid] = shutil.which("espeak-ng") is not None
        elif s["engine"] == "piper" and "precision" not in s:
            out[vid] = all(os.path.exists(os.path.join(root, s[k])) for k in ("enc", "dec", "config")) or \
                os.path.exists(os.path.join(root, s["onnx"]))
        else:
            out[vid] = os.path.exists(os.path.join(root, s["enc"])) and os.path.exists(os.path.join(root, s["dec"]))
    return out


def write_wav(path, audio, sr):
    import wave
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.asarray(audio, np.int16).tobytes())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="synthesize text with one voice")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--variant", default="primary")
    ap.add_argument("--voice")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="out.wav")
    a = ap.parse_args()
    v = Voice(a.lang, a.variant, threads=a.threads, voice=a.voice)
    audio, sr = v.synth(a.text)
    write_wav(a.out, audio, sr)
    print(v, f"{len(audio) / sr:.2f}s ->", a.out)
