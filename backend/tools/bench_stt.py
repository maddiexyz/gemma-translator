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

"""Benchmark English streaming STT engines the way backend/realtime.py drives them.

Compares the in-place Moonshine sizes (tiny/small/medium streaming) with
sherpa-onnx streaming transducers. Extra deps: pip install pyarrow sherpa-onnx
Run on the target hardware (e.g. the Pi 5), with the app stopped:
    BENCH_CACHE=~/.cache/stt-bench python backend/tools/bench_stt.py [engine ...]
BENCH_UPDATE sets the Moonshine update interval in seconds (default 0.3, as in
realtime.py). Data: 73 LibriSpeech utterances (hf-internal-testing/
librispeech_asr_dummy) + Moonshine's two_cities.wav. Both are read audiobooks
(in-domain for LibriSpeech-trained models): add conversational audio before
drawing final accuracy conclusions.

Each engine runs in its own subprocess (for clean peak-RSS numbers). Audio is
fed in 100 ms chunks; Moonshine updates every 0.3 s of audio (as in realtime.py),
sherpa-onnx decodes whenever it has a full chunk. Reported:
  WER         corpus word error rate (lowercased, punctuation stripped)
  RTF         compute seconds / audio seconds (lower is better; <1 = realtime)
  tail_ms     compute after the last audio sample (stop/flush) — the part of
              "speaker stopped -> final text" latency that the engine adds
  rss_mb      peak resident memory of the process
"""
import glob, io, json, os, re, resource, subprocess, sys, tarfile, time, urllib.request

import numpy as np

CACHE = os.environ.get("BENCH_CACHE", "/bench")
SHERPA_MODELS = {
    "sherpa-zipformer-20M": "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
    "sherpa-zipformer-2023-06": "sherpa-onnx-streaming-zipformer-en-2023-06-26",
    "sherpa-nemo-fastconformer-80ms": "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms",
}
TWO_CITIES_REF = (
    "It was the best of times, it was the worst of times, it was the age of wisdom, "
    "it was the age of foolishness, it was the epoch of belief, it was the epoch of "
    "incredulity, it was the season of Light, it was the season of Darkness, it was "
    "the spring of hope, it was the winter of despair, we had everything before us, "
    "we had nothing before us, we were all going direct to Heaven, we were all going "
    "direct the other way, in short, the period was so far like the present period, "
    "that some of its noisiest authorities insisted on its being received, for good "
    "or for evil, in the superlative degree of comparison only."
)


def norm(t):
    t = t.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return t.split()


def edit_distance(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)]


def load_data():
    """[(name, float32 16k audio, reference text)]"""
    import soundfile as sf
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    items = []
    p = hf_hub_download("hf-internal-testing/librispeech_asr_dummy",
                        "clean/validation-00000-of-00001.parquet", repo_type="dataset")
    for row in pq.read_table(p).to_pylist():
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert sr == 16000
        items.append(("libri", audio, row["text"]))
    from moonshine_voice import get_assets_path
    audio, sr = sf.read(os.path.join(get_assets_path(), "two_cities.wav"), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        n = int(round(len(audio) * 16000 / sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    items.append(("two_cities", audio, TWO_CITIES_REF))
    return items


# ---------------------------------------------------------------- engines
def make_moonshine(arch_name):
    from moonshine_voice import ModelArch, Transcriber, get_model_for_language

    path, arch = get_model_for_language("en", wanted_model_arch=getattr(ModelArch, arch_name))
    tr = Transcriber(model_path=path, model_arch=arch)

    def run(audio):
        st = tr.create_stream(update_interval=float(os.environ.get("BENCH_UPDATE", "0.3")))
        st.start()
        for i in range(0, len(audio), 1600):
            st.add_audio(audio[i:i + 1600], 16000)
        t = time.perf_counter()
        tr_ = st.stop()
        tail = time.perf_counter() - t
        text = " ".join(l.text for l in tr_.lines) if tr_ else ""
        st.close()
        return text, tail

    return run


def make_whistle():
    """Cactus Whistle used per segment (batch), the way realtime.py drives it."""
    import cactus

    cactus.set_threads(int(os.environ.get("WHISTLE_THREADS", "4")))
    w = cactus.Whistle()

    def run(audio):
        # Whole utterance at once; "tail" = the full transcription time, since
        # nothing is computed before the pause in this mode.
        t = time.perf_counter()
        text = w.transcribe(audio, language="en")["text"]
        return text, time.perf_counter() - t

    return run


def fetch_sherpa(dirname):
    root = os.path.join(CACHE, "sherpa")
    os.makedirs(root, exist_ok=True)
    d = os.path.join(root, dirname)
    if not os.path.isdir(d):
        url = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{dirname}.tar.bz2"
        tmp = d + ".tar.bz2"
        urllib.request.urlretrieve(url, tmp)
        with tarfile.open(tmp) as tf:
            tf.extractall(root)
        os.remove(tmp)
    return d


def make_sherpa(dirname, threads=4):
    import sherpa_onnx

    d = fetch_sherpa(dirname)

    def pick(prefix):
        fs = sorted(glob.glob(os.path.join(d, f"{prefix}*.onnx")))
        int8 = [f for f in fs if "int8" in f]
        return (int8 or fs)[0]

    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=os.path.join(d, "tokens.txt"),
        encoder=pick("encoder"), decoder=pick("decoder"), joiner=pick("joiner"),
        num_threads=threads, sample_rate=16000, feature_dim=80,
        decoding_method="greedy_search",
    )

    def run(audio):
        s = rec.create_stream()
        for i in range(0, len(audio), 1600):
            s.accept_waveform(16000, audio[i:i + 1600])
            while rec.is_ready(s):
                rec.decode_stream(s)
        t = time.perf_counter()
        s.accept_waveform(16000, np.zeros(int(0.3 * 16000), dtype=np.float32))  # tail padding
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        tail = time.perf_counter() - t
        return rec.get_result(s), tail

    return run


def worker(engine):
    data = load_data()
    t0 = time.perf_counter()
    if engine.startswith("moonshine-"):
        run = make_moonshine(engine.split("-", 1)[1])
    elif engine == "cactus-whistle":
        run = make_whistle()
    else:
        run = make_sherpa(SHERPA_MODELS[engine])
    load_s = time.perf_counter() - t0
    run(data[0][1])  # warm-up
    res = {}
    for group in ("libri", "two_cities"):
        errs = words = 0
        compute = audio_s = 0.0
        tails = []
        sample = None
        for name, audio, ref in data:
            if name != group:
                continue
            t = time.perf_counter()
            hyp, tail = run(audio)
            compute += time.perf_counter() - t
            audio_s += len(audio) / 16000
            tails.append(tail)
            r, h = norm(ref), norm(hyp)
            errs += edit_distance(r, h)
            words += len(r)
            if sample is None or group == "two_cities":
                sample = hyp
        res[group] = {
            "wer": round(100 * errs / words, 1), "rtf": round(compute / audio_s, 3),
            "tail_ms_p50": round(1000 * float(np.median(tails))),
            "tail_ms_max": round(1000 * max(tails)), "audio_s": round(audio_s, 1),
            "sample": sample[:160],
        }
    res["load_s"] = round(load_s, 1)
    res["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    print("RESULT " + json.dumps(res), flush=True)


def main():
    engines = sys.argv[1:] or [
        "moonshine-TINY_STREAMING", "moonshine-SMALL_STREAMING", "moonshine-MEDIUM_STREAMING",
        *SHERPA_MODELS,
    ]
    for e in engines:
        p = subprocess.run([sys.executable, __file__, "--worker", e], capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line:
            r = json.loads(line[7:])
            L, T = r["libri"], r["two_cities"]
            print(f"{e:32} libri WER {L['wer']:5.1f}%  RTF {L['rtf']:.3f}  tail p50 {L['tail_ms_p50']:4d}ms max {L['tail_ms_max']:4d}ms | "
                  f"two_cities WER {T['wer']:5.1f}% | load {r['load_s']}s  rss {r['rss_mb']}MB", flush=True)
            print(f"    two_cities: {T['sample']}", flush=True)
        else:
            err = (p.stderr or p.stdout).strip().splitlines()[-3:]
            print(f"{e:32} FAILED: {' | '.join(err)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        main()
