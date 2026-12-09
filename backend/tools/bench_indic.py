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

"""Indian-English STT benchmark with dictionary (contextual) biasing.

Extra deps beyond the backend image: pip install pyarrow wordfreq whisper-normalizer soxr
(qwen3-asr-0.6b additionally: torch qwen-asr). Engine qwen3-c needs the C
library (QWEN_ASR_LIB, built in the Dockerfile) and weights (QWEN_ASR_MODEL).
Run pinned to the target core count, e.g. docker run --cpuset-cpus 0-3 ...

Data: VoiceArena Monsoon en-IN public test (CC-BY-4.0), conversational Indian
English; a stratified sample by native state. Each clip is transcribed in one
batch call (how realtime.py drives segment-based engines).

Biasing protocol (as in contextual-biasing papers): per clip, the "dictionary"
is that clip's rare reference words (wordfreq zipf < RARE_ZIPF) plus
DISTRACTORS rare words from other clips. Reported:
  WER    all words, Whisper EnglishTextNormalizer on both sides
  B-WER  errors on reference words that are in the dictionary
  U-WER  errors on the other words
  RTF    compute / audio, p50_ms for 3-8 s clips (pipeline-sized segments)
  rss    engine memory: process RSS after the run minus RSS before loading it
  ":bias" passes the dictionary (Whisper: hotwords; Qwen3-ASR: context / C prompt;
  Whistle: keywords); ":prompt" = Whisper initial_prompt sentence, or for qwen3-c
  the README-style "Preserve spelling: ..." system prompt

usage: python bench_indic.py [engine[:bias] ...]   (bias = with dictionary)
"""
import io, json, os, random, re, resource, subprocess, sys, time

import numpy as np

N = int(os.environ.get("N", "100"))
SEED = 7
RARE_ZIPF = 4.0
DISTRACTORS = 30
THREADS = int(os.environ.get("THREADS", "4"))
CACHE = os.environ.get("BENCH_CACHE", "/bench")
OUT = os.environ.get("OUT", "/b/indic_results")


# ------------------------------------------------------------------ data
def load_clips():
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN",
                        "data/test-00000-of-00004.parquet", repo_type="dataset")
    t = pq.read_table(p, columns=["audio", "id", "text", "native_state", "audio_length_s", "gender"])
    rows = [r for r in t.to_pylist() if 2.0 <= r["audio_length_s"] <= 15.0 and r["text"].strip()]
    # stratify by native state: round-robin over states
    rng = random.Random(SEED)
    by_state = {}
    for r in rows:
        by_state.setdefault(r["native_state"], []).append(r)
    for v in by_state.values():
        rng.shuffle(v)
    picked, states = [], sorted(by_state)
    while len(picked) < N and any(by_state.values()):
        for s in states:
            if by_state[s] and len(picked) < N:
                picked.append(by_state[s].pop())
    clips = []
    for r in picked:
        audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:  # stored bytes are 44.1 kHz; `datasets` would resample on decode
            import soxr
            audio = soxr.resample(audio, sr, 16000).astype(np.float32)
        clips.append({"id": r["id"], "audio": audio, "ref": r["text"], "state": r["native_state"]})
    return clips


def build_dictionaries(clips):
    from wordfreq import zipf_frequency

    def rare_words(text):
        out = []
        for w in re.findall(r"[A-Za-z][A-Za-z'\-]+", text):
            wl = w.lower().strip("'-")
            if len(wl) >= 3 and zipf_frequency(wl, "en") < RARE_ZIPF and wl not in [x.lower() for x in out]:
                out.append(w)
        return out

    rng = random.Random(SEED)
    per = [rare_words(c["ref"]) for c in clips]
    pool = sorted({w for ws in per for w in ws}, key=str.lower)
    for c, own in zip(clips, per):
        others = [w for w in pool if w.lower() not in {o.lower() for o in own}]
        d = own + rng.sample(others, min(DISTRACTORS, len(others)))
        rng.shuffle(d)
        c["rare"], c["dict"] = own, d
    return clips


# ------------------------------------------------------------------ scoring
_norm = None


def norm(text):
    global _norm
    if _norm is None:
        from whisper_normalizer.english import EnglishTextNormalizer
        _norm = EnglishTextNormalizer()
    return _norm(text).split()


def align_errors(ref, hyp):
    """Per-ref-word error flags (sub/del) + insertion count, via edit-distance backtrace."""
    R, H = len(ref), len(hyp)
    d = np.zeros((R + 1, H + 1), dtype=np.int32)
    d[:, 0] = np.arange(R + 1)
    d[0, :] = np.arange(H + 1)
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, err, ins = R, H, [False] * R, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            err[i - 1] = ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            err[i - 1] = True
            i -= 1
        else:
            ins += 1
            j -= 1
    return err, ins


def score(clips, hyps):
    tot = errs = b_tot = b_err = u_tot = u_err = 0
    for c, h in zip(clips, hyps):
        ref = norm(c["ref"])
        bias = {t for w in c["rare"] for t in norm(w)}
        flags, ins = align_errors(ref, norm(h))
        tot += len(ref)
        errs += sum(flags) + ins
        for w, f in zip(ref, flags):
            if w in bias:
                b_tot += 1; b_err += f
            else:
                u_tot += 1; u_err += f
    return {"wer": 100 * errs / max(tot, 1), "bwer": 100 * b_err / max(b_tot, 1),
            "uwer": 100 * u_err / max(u_tot, 1), "words": tot, "bias_words": b_tot}


# ------------------------------------------------------------------ engines
def make_engine(name, mode=""):
    """Returns transcribe(audio, dictionary_or_None) -> text. mode "prompt" =
    Whisper initial_prompt sentence instead of hotwords."""
    if name == "moonshine-medium":
        from moonshine_voice import ModelArch, Transcriber, get_model_for_language
        p, a = get_model_for_language("en", wanted_model_arch=ModelArch.MEDIUM_STREAMING)
        tr = Transcriber(model_path=p, model_arch=a)
        return lambda audio, d: " ".join(l.text for l in tr.transcribe_without_streaming(audio, 16000).lines)

    if name == "whistle":
        import cactus
        cactus.set_threads(THREADS)
        w = cactus.Whistle()
        return lambda audio, d: w.transcribe(audio, language="en", keywords=d)["text"]

    if name.startswith("fw-"):  # faster-whisper (CTranslate2 int8)
        from faster_whisper import WhisperModel
        repo = {"fw-base.en": "Systran/faster-whisper-base.en",
                "fw-small.en": "Systran/faster-whisper-small.en",
                "fw-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
                "fw-indic-turbo": os.path.join(CACHE, "ct2-indian-accent-turbo")}[name]
        m = WhisperModel(repo, device="cpu", compute_type="int8", cpu_threads=THREADS)

        def run(audio, d):
            kw = {}
            if d and mode == "prompt":
                kw["initial_prompt"] = "In this conversation we talk about " + ", ".join(d) + "."
            elif d:
                kw["hotwords"] = ", ".join(d)
            segs, _ = m.transcribe(audio, language="en", beam_size=1, without_timestamps=True,
                                   condition_on_previous_text=False, vad_filter=False, **kw)
            return " ".join(s.text.strip() for s in segs)
        return run

    if name == "qwen3-c":  # antirez/qwen-asr (pure C, BF16 mmap, OpenBLAS) via ctypes
        import ctypes
        L = ctypes.CDLL(os.environ.get("QWEN_ASR_LIB", "/opt/qwen-asr/libqwen_asr.so"))
        libc = ctypes.CDLL(None)
        L.qwen_load.restype = ctypes.c_void_p
        L.qwen_load.argtypes = [ctypes.c_char_p]
        L.qwen_set_threads.argtypes = [ctypes.c_int]
        L.qwen_set_prompt.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.qwen_set_force_language.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.qwen_transcribe_audio.restype = ctypes.c_void_p
        L.qwen_transcribe_audio.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        libc.free.argtypes = [ctypes.c_void_p]
        L.qwen_set_threads(THREADS)
        ctx = L.qwen_load(os.environ.get("QWEN_ASR_MODEL", os.path.join(CACHE, "qwen3-asr-0.6b")).encode())
        if not ctx:
            raise RuntimeError("qwen_load failed")
        L.qwen_set_force_language(ctx, b"English")

        def run(audio, d):
            if d and mode == "prompt":
                p = "Preserve spelling: " + ", ".join(d)
            elif d:
                p = "Vocabulary that may appear: " + ", ".join(d)
            else:
                p = ""
            L.qwen_set_prompt(ctx, p.encode())
            a = np.ascontiguousarray(audio, dtype=np.float32)
            ptr = L.qwen_transcribe_audio(ctx, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(a))
            if not ptr:
                return ""
            text = ctypes.string_at(ptr).decode("utf-8", "replace")
            libc.free(ptr)
            return text
        return run

    if name == "qwen3-asr-0.6b":
        import torch
        from qwen_asr import Qwen3ASRModel
        torch.set_num_threads(THREADS)
        m = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-0.6B", dtype=torch.float32, device_map="cpu",
                                          max_inference_batch_size=1, max_new_tokens=256)

        def run(audio, d):
            ctx = ("Vocabulary that may appear: " + ", ".join(d)) if d else ""
            return m.transcribe(audio=(audio, 16000), context=ctx, language="English")[0].text
        return run

    raise ValueError(name)


def _rss_now():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024


def worker(spec):
    name, _, bias = spec.partition(":")
    clips = build_dictionaries(load_clips())
    import gc; gc.collect()
    rss0 = _rss_now()
    t0 = time.perf_counter()
    run = make_engine(name, bias)
    load_s = time.perf_counter() - t0
    run(clips[0]["audio"], None)  # warm-up
    hyps, times = [], []
    for c in clips:
        t = time.perf_counter()
        hyps.append(run(c["audio"], c["dict"] if bias else None).strip())
        times.append(time.perf_counter() - t)
    audio_s = sum(len(c["audio"]) for c in clips) / 16000
    seg = [t for t, c in zip(times, clips) if 3 <= len(c["audio"]) / 16000 <= 8]
    res = score(clips, hyps)
    res.update(engine=spec, clips=len(clips), audio_s=round(audio_s, 1), rtf=sum(times) / audio_s,
               p50_ms_3to8s=1000 * float(np.median(seg)) if seg else None, load_s=load_s,
               rss_mb=_rss_now() - rss0)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, spec.replace(":", "_") + ".jsonl"), "w") as f:
        for c, h in zip(clips, hyps):
            f.write(json.dumps({"id": c["id"], "state": c["state"], "ref": c["ref"], "hyp": h,
                                "rare": c["rare"]}, ensure_ascii=False) + "\n")
    print("RESULT " + json.dumps(res), flush=True)


def main():
    specs = sys.argv[1:]
    for s in specs:
        p = subprocess.run([sys.executable, __file__, "--worker", s], capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if not line:
            tail = (p.stderr or p.stdout).strip().splitlines()[-4:]
            print(f"{s:28} FAILED: {' | '.join(tail)}", flush=True)
            continue
        r = json.loads(line[7:])
        p50 = f"{r['p50_ms_3to8s']:5.0f}ms" if r["p50_ms_3to8s"] else "   n/a"
        print(f"{s:28} WER {r['wer']:5.1f}%  B-WER {r['bwer']:5.1f}%  U-WER {r['uwer']:5.1f}%  "
              f"RTF {r['rtf']:.3f}  p50(3-8s) {p50}  load {r['load_s']:.0f}s  rss {r['rss_mb']:.0f}MB  "
              f"[{r['clips']} clips, {r['words']} words, {r['bias_words']} dict words]", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        main()
