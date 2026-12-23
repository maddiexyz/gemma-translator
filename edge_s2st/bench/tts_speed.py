"""TTS speed benchmark: per voice and intra-op thread count, synthesize a fixed set of sentences
(NLLB int8 translations of fixed FLORES-200 dev sentences, cached in a JSON so every voice of a
language gets the same text) and report

  rtf                 total synthesis wall time / total audio seconds (and per-sentence stats)
  ttfa_sentence_s     time to first audio for the first sentence when audio is produced per sentence
                      (Voice.synth_sentences): the whole first sentence must be synthesized
  ttfa_stream_s       time to the first chunk of Voice.synth_stream (encoder + one decoder window)
  cpu_s_per_audio_s   process CPU time (all threads + waited-for children, i.e. espeak-ng) / audio s
  peak_rss_mb         ru_maxrss of the worker process (load + synthesis); rss_after_load_mb
  load_s              Voice construction time

Each (voice, threads) runs in a fresh worker process so memory and thread pools do not mix.
A warm-up synthesis (of a different sentence) precedes the timed runs: a node loads and warms its
one voice when its language is selected, before speech arrives.

Do not run this for numbers outside the serialized measurement phase (pinned cores, nothing
else running). Example (inside edge-s2st:dev, cores pinned by the caller; candidate node boards
have two fast cores, so 1 and 2 threads):
  python bench/tts_speed.py --voices primary,fast,espeak --threads 1 2 --sentences 10
  python bench/tts_speed.py --voices mms:dzo,mms:dzo-int8,mms:dzo-int8dec --threads 1 2
  python bench/tts_speed.py --voices piper:ne_NP-chitwan-medium --threads 1 --sentences 1 --out /tmp/x.json  # smoke

Text set: /data/tts_samples/bench_texts.json, made on first use from
/data/tts_samples/nllb_flores_dev.json (tts/functional_test.py) or, if that is missing, by
translating with NLLBMultiORT2 (int8): the first 10 FLORES dev sentences (index order) whose
English side has 60-140 characters.
"""
import argparse
import datetime as dt
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)

TEXTS = "/data/tts_samples/bench_texts.json"
NLLB_CACHE = "/data/tts_samples/nllb_flores_dev.json"
FLORES = "/data/eval/flores200/dev"
NLLB_DIR = "/data/models/nllb600m-v2"
N_TEXTS, MIN_EN, MAX_EN = 10, 60, 140


def make_texts(path):
    from s2st.tts import TARGETS
    eng = [l.rstrip("\n") for l in open(os.path.join(FLORES, "eng_Latn.dev"), encoding="utf-8")]
    idx = [i for i, s in enumerate(eng) if MIN_EN <= len(s) <= MAX_EN][:N_TEXTS]
    hyp = None
    if os.path.exists(NLLB_CACHE):
        c = json.load(open(NLLB_CACHE, encoding="utf-8"))
        pos = {i: k for k, i in enumerate(c.get("flores_dev_idx", []))}
        if all(i in pos for i in idx):
            hyp = {l: [c["hyp"][l][pos[i]] for i in idx] for l in TARGETS}
            src = f"{NLLB_CACHE} ({c.get('mt')})"
    if hyp is None:
        from s2st.mt_nllb_ort2 import NLLBMultiORT2
        mt = NLLBMultiORT2(model_dir=NLLB_DIR, threads=4, variant=".int8")
        hyp = {l: [] for l in TARGETS}
        for i in idx:
            out = mt.translate(eng[i], langs=TARGETS)
            for l in TARGETS:
                hyp[l].append(out[l])
        src = f"NLLBMultiORT2({NLLB_DIR}, variant='.int8'), greedy"
    d = {"what": "TTS benchmark text set", "flores_dev_idx": idx, "eng": [eng[i] for i in idx], "hyp": hyp,
         "selection": f"first {N_TEXTS} FLORES-200 dev sentences with {MIN_EN}-{MAX_EN} English chars",
         "translations_from": src}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(d, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return d


def resolve_voices(spec):
    from s2st.tts import ESPEAK_VOICE, FAST, PRIMARY, VOICES
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        group = {"primary": list(PRIMARY.values()), "fast": list(FAST.values()),
                 "espeak": list(ESPEAK_VOICE.values()), "all": list(VOICES)}.get(tok)
        for v in (group if group is not None else [tok]):
            if v not in VOICES:
                raise SystemExit(f"unknown voice {v}")
            if v not in out:
                out.append(v)
    return out


def cpu_now():
    ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + ch.ru_utime + ch.ru_stime


def worker(voice_id, threads, texts_path, n, chunk, overlap, cpu_list):
    import numpy as np
    if cpu_list:
        os.sched_setaffinity(0, {int(c) for c in cpu_list.split(",")})
    from s2st.tts import VOICES, Voice
    spec = VOICES[voice_id]
    lang = spec["lang"]
    sents = json.load(open(texts_path, encoding="utf-8"))["hyp"][lang][:n]
    t0 = time.perf_counter()
    v = Voice(lang, voice=voice_id, threads=threads)
    load_s = time.perf_counter() - t0
    try:
        import psutil
        rss_load = psutil.Process().memory_info().rss / 2 ** 20
    except ImportError:
        rss_load = None
    warm = sents[-1] if len(sents) > 1 else sents[0]
    v.synth(warm)
    # time to first audio, per-sentence mode: the whole first sentence
    t0 = time.perf_counter()
    first = next(iter(v.synth_sentences(sents[0])))
    ttfa_sentence = time.perf_counter() - t0
    # time to first audio, streaming mode: first decoder window
    t0 = time.perf_counter()
    gen = v.synth_stream(sents[0], chunk=chunk, overlap=overlap)
    next(gen)
    ttfa_stream = time.perf_counter() - t0
    for _ in gen:
        pass
    per = []
    c_all, w_all, a_all = 0.0, 0.0, 0.0
    for s in sents:
        c0, w0 = cpu_now(), time.perf_counter()
        a, sr = v.synth(s)
        w = time.perf_counter() - w0
        c = cpu_now() - c0
        secs = len(a) / sr
        per.append({"chars": len(s), "audio_s": round(secs, 4), "wall_s": round(w, 5), "cpu_s": round(c, 5),
                    "rtf": round(w / secs, 5) if secs else None})
        c_all, w_all, a_all = c_all + c, w_all + w, a_all + secs
    rtfs = [p["rtf"] for p in per if p["rtf"] is not None]
    return {"voice": voice_id, "lang": lang, "engine": v.engine, "threads": threads, "sample_rate": v.sample_rate,
            "sentences": len(sents), "audio_s": round(a_all, 3), "wall_s": round(w_all, 4),
            "rtf": round(w_all / a_all, 5) if a_all else None,
            "rtf_per_sentence": {"mean": round(statistics.mean(rtfs), 5), "median": round(statistics.median(rtfs), 5),
                                 "max": round(max(rtfs), 5)} if rtfs else None,
            "cpu_s_per_audio_s": round(c_all / a_all, 5) if a_all else None,
            "ttfa_sentence_s": round(ttfa_sentence, 4), "first_sentence_audio_s": round(len(first[0]) / first[1], 3),
            "ttfa_stream_s": round(ttfa_stream, 4), "stream_chunk_frames": chunk, "stream_overlap_frames": overlap,
            "load_s": round(load_s, 3), "rss_after_load_mb": round(rss_load, 1) if rss_load else None,
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "info": v.info, "per_sentence": per}


def environment():
    env = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "python": sys.version.split()[0],
           "machine": platform.machine(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
           "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith(("model name", "cpu part", "hardware")):
                env.setdefault("cpu", line.split(":", 1)[1].strip())
    except OSError:
        pass
    try:
        env["cgroup_cpu_max"] = open("/sys/fs/cgroup/cpu.max").read().strip()
    except OSError:
        pass
    from importlib.metadata import version
    for m in ("onnxruntime", "piper-tts", "numpy"):
        try:
            env[m] = version(m)
        except Exception:
            env[m] = None
    try:
        env["espeak-ng"] = subprocess.run(["espeak-ng", "--version"], capture_output=True, text=True).stdout.strip()
    except OSError:
        env["espeak-ng"] = None
    try:
        env["git_commit"] = subprocess.run(["git", "-C", PROJECT, "rev-parse", "HEAD"], capture_output=True,
                                           text=True).stdout.strip() or None
    except OSError:
        pass
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--voices", default="primary,fast,espeak",
                    help="comma list of voice ids and/or groups primary,fast,espeak,all")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--sentences", type=int, default=N_TEXTS)
    ap.add_argument("--texts", default=TEXTS)
    ap.add_argument("--chunk", type=int, default=32, help="synth_stream decoder window (frames of 256 samples)")
    ap.add_argument("--overlap", type=int, default=16)
    ap.add_argument("--cpu-list", default=None, help="pin each worker to these CPUs, e.g. 2,3")
    ap.add_argument("--out", default=None)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--voice", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        r = worker(a.voice, a.threads[0], a.texts, a.sentences, a.chunk, a.overlap, a.cpu_list)
        print("RESULT " + json.dumps(r, ensure_ascii=False), flush=True)
        return
    texts = json.load(open(a.texts, encoding="utf-8")) if os.path.exists(a.texts) else make_texts(a.texts)
    voices = resolve_voices(a.voices)
    out = a.out or os.path.join(PROJECT, "results", "tts_speed",
                                f"tts_speed_{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    res = {"environment": environment(),
           "config": {"voices": voices, "threads": a.threads, "sentences": a.sentences, "texts": a.texts,
                      "texts_flores_dev_idx": texts.get("flores_dev_idx"), "chunk": a.chunk, "overlap": a.overlap,
                      "cpu_list": a.cpu_list},
           "results": [], "errors": []}
    for vid in voices:
        for th in (a.threads if not vid.startswith("espeak:") else a.threads[:1]):
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--voice", vid, "--threads", str(th),
                   "--texts", a.texts, "--sentences", str(a.sentences), "--chunk", str(a.chunk),
                   "--overlap", str(a.overlap)] + (["--cpu-list", a.cpu_list] if a.cpu_list else [])
            p = subprocess.run(cmd, capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if p.returncode != 0 or not line:
                res["errors"].append({"voice": vid, "threads": th, "rc": p.returncode, "stderr": p.stderr[-2000:]})
                print(f"{vid} t={th}: FAILED rc={p.returncode}", flush=True)
                continue
            r = json.loads(line[-1][7:])
            res["results"].append(r)
            print(f"{vid} t={th}: done ({r['sentences']} sentences, {r['audio_s']} s audio)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
