"""Node memory-cap test: can one language's voice run inside a small board's memory?

For each voice (the 10 primary voices, plus the int8-decoder MMS variants), each text (a 50+ word
single sentence and a short clause) and each mode (whole-utterance synthesis vs streamed decoder
windows), a FRESH worker process:
  1. imports the TTS stack                       -> rss_import_mb
  2. loads the voice (threads = cores)            -> rss_load_mb, hwm_load_mb, load_s
  3. warms up on a different short clause in the same mode
                                                  -> rss_steady_mb (after gc; the idle resident size)
  4. synthesizes the test text once, timed        -> first_audio_s, wall_s, audio_s, rtf
  5. reports its high-water mark                  -> peak_rss_mb (VmHWM, whole process lifetime)
The parent (inside the same capped container) samples every 10 ms: the worker's VmRSS/VmSwap and
the container cgroup's memory.current / memory.swap.current (which also count the small parent and
page cache), and reads memory.events oom_kill before/after, so each run says whether it was
killed and whether it swapped.

Whole mode: the full text goes through the voice backend in one call (Voice._sentence), with no
sentence splitting by us; Piper's own phonemizer may still split it (recorded as `utterances`).
Stream mode: backend.chunks(..., chunk=32, overlap=16), the node's streaming path with fixed 32-frame
windows (the node default is now 32 -> 64 -> 128, mode grow128 via --modes): the encoder runs on
the whole utterance, then the decoder runs in windows.

All numbers are from the x86 proxy (i7-11800H, boost on, not clock-matched). It is faster than
any candidate node, so times here are lower bounds for a Pi-class board; memory is x86 memory,
close to but not identical to arm64.

Usage (inside edge-s2st:dev; the caller sets --memory/--cpuset-cpus on the container):
  python bench/node_mem.py texts                                   # make results/node/node_texts.json
  python bench/node_mem.py sweep --threads 1 --tag cap380_1c --out results/node/runs.jsonl
  python bench/node_mem.py sweep ... --only mms:dzo/long/whole     # re-run selected cases
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)

TEXTS = os.path.join(PROJECT, "results", "node", "node_texts.json")
EN = {
    "long": ("When the morning session ends and everyone has returned from the short break, the speaker "
             "will explain how the new water project will bring clean drinking water to the villages in "
             "the hills, why the local farmers were asked to help plan it, and what each family should do "
             "to keep the pumps working during the long dry season."),
    "short": "Please sit down, the meeting will start soon.",
    "warm": "Thank you all for coming today.",
}
VOICE_SET = ["piper:ne_NP-chitwan-medium", "mms:dzo", "piper:ur_PK-fasih-medium", "piper:af_ZA-google-medium",
             "piper:sw_CD-lanfrica-medium", "piper:fr_FR-siwis-medium", "mms:zlm", "mms:mya",
             "piper:si_LK-google-medium", "piper:vi_VN-vais1000-medium",
             "mms:dzo-int8dec", "mms:zlm-int8dec", "mms:mya-int8dec"]


def proc_status(pid="self"):
    out = {}
    try:
        for line in open(f"/proc/{pid}/status"):
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmHWM", "VmSwap"):
                out[k] = int(v.split()[0]) / 1024.0      # kB -> MiB
    except OSError:
        pass
    return out


def cg(name):
    try:
        return open(f"/sys/fs/cgroup/{name}").read().strip()
    except OSError:
        return None


def cg_int(name):
    v = cg(name)
    return int(v) / 2 ** 20 if v and v.isdigit() else None


def oom_kills():
    v = cg("memory.events") or ""
    for line in v.splitlines():
        k, _, n = line.partition(" ")
        if k == "oom_kill":
            return int(n)
    return None


# ------------------------------------------------------------------------------------------------
def make_texts():
    from s2st.mt_nllb_ort3 import NLLBMultiORT3
    from s2st.postproc import postprocess
    from s2st.tts import TARGETS, split_sentences
    mt = NLLBMultiORT3("/data/models/nllb600m-v3k3x", threads=4, variant=".int8", spin=False)
    d = {"what": "node memory-cap test texts", "mt": "NLLBMultiORT3 nllb600m-v3k3x .int8 greedy + postprocess",
         "en": EN, "en_words": {k: len(v.split()) for k, v in EN.items()}, "hyp": {}, "sentences_by_splitter": {}}
    for k, en in EN.items():
        out = mt.translate(en, langs=TARGETS)
        for l in TARGETS:
            t = postprocess(l, out[l])
            d["hyp"].setdefault(l, {})[k] = t
            d["sentences_by_splitter"].setdefault(l, {})[k] = len(split_sentences(t))
    os.makedirs(os.path.dirname(TEXTS), exist_ok=True)
    json.dump(d, open(TEXTS, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for l in TARGETS:
        print(l, {k: len(d["hyp"][l][k]) for k in EN}, "chars; splitter pieces:", d["sentences_by_splitter"][l])


# ------------------------------------------------------------------------------------------------
# stream configurations: mode -> (first window, window, grow); "stream" = the 32-frame runs of 2026-12-17
STREAM_MODES = {"stream": (32, 32, False), "s32": (32, 32, False), "jump128": (32, 128, False),
                "grow128": (32, 128, True)}
# compute-slowdown factors for the playback-stall projection: 1 = this PC (measured timeline);
# 2.36 / 3.88 = the Pi 5 core range from the single-box study (HISTORY.md); 4.66 = 3.88 x 2.4/2.0 GHz (an A76 at 2.0 GHz, assumed)
STALL_K = (1.0, 2.36, 3.88, 4.66)


def stall(timeline, k):
    """Playback gaps if playback starts when the first chunk is ready and every chunk is played
    back to back as soon as it is ready; compute times are scaled by k (projection for k != 1)."""
    if not timeline:
        return None
    end, total, n = None, 0.0, 0
    for t, dur in timeline:
        t *= k
        if end is None:
            end = t + dur
            continue
        if t > end:
            total, n = total + (t - end), n + 1
            end = t
        end += dur
    return round(total, 3), n


def worker(voice_id, threads, text_key, mode, chunk=32, overlap=16):
    r = {"voice": voice_id, "threads": threads, "text": text_key, "mode": mode}
    import numpy as np
    from s2st import tts
    if mode in STREAM_MODES:
        first_chunk, chunk, grow = STREAM_MODES[mode]
        r.update({"first_chunk": first_chunk, "chunk": chunk, "grow": grow, "overlap": overlap})
    r["rss_import_mb"] = round(proc_status()["VmRSS"], 1)
    spec = tts.VOICES[voice_id]
    lang = spec["lang"]
    texts = json.load(open(TEXTS, encoding="utf-8"))["hyp"][lang]
    t0 = time.perf_counter()
    v = tts.Voice(lang, voice=voice_id, threads=threads)
    r["load_s"] = round(time.perf_counter() - t0, 3)
    st = proc_status()
    r["rss_load_mb"], r["hwm_load_mb"] = round(st["VmRSS"], 1), round(st["VmHWM"], 1)
    be = v.backend
    timeline = []

    def run(text):
        """-> (first_audio_s, wall_s, n_samples); fills timeline with (ready_s, duration_s) per chunk"""
        timeline.clear()
        t0 = time.perf_counter()
        if mode == "whole":
            a = v._sentence(text)
            t = time.perf_counter() - t0
            timeline.append((t, len(a) / v.sample_rate))
            return t, t, len(a)
        first, n = None, 0
        for piece in be.chunks(text, chunk=chunk, overlap=overlap, first_chunk=first_chunk, grow=grow):
            a = tts._to_int16(piece, normalize=False)
            now = time.perf_counter() - t0
            if first is None:
                first = now
            timeline.append((now, len(a) / v.sample_rate))
            n += len(a)
        return first, time.perf_counter() - t0, n

    run(texts["warm"])
    gc.collect()
    r["rss_steady_mb"] = round(proc_status()["VmRSS"], 1)
    text = texts[text_key]
    if v.engine == "piper":
        ids = be.text_to_ids(text)
        r["utterances"], r["max_ids"] = len(ids), max(len(x) for x in ids)
    else:
        segs = be.segments(text)
        r["utterances"] = sum(1 for k, _ in segs if k == "mms")
        r["max_ids"] = max((len(x) for k, x in segs if k == "mms"), default=0)
    r["chars"] = len(text)
    first, wall, n = run(text)
    st = proc_status()
    r.update({"sample_rate": v.sample_rate, "audio_s": round(n / v.sample_rate, 3), "wall_s": round(wall, 4),
              "first_audio_s": round(first, 4) if first is not None else None,
              "rtf": round(wall / (n / v.sample_rate), 4) if n else None,
              "rss_after_mb": round(st["VmRSS"], 1), "peak_rss_mb": round(st["VmHWM"], 1),
              "swap_self_mb": round(st.get("VmSwap", 0.0), 1),
              "chunks": len(timeline), "timeline": [[round(t, 4), round(d, 4)] for t, d in timeline],
              "stall_s_by_k": {str(k): stall(timeline, k) for k in STALL_K}})
    return r


def exact(voices, text_keys):
    """Is the streamed audio (each STREAM_MODES config) the same signal as the one-pass decode?"""
    import numpy as np
    from s2st import tts
    out = []
    for vid in voices:
        spec = tts.VOICES[vid]
        texts = json.load(open(TEXTS, encoding="utf-8"))["hyp"][spec["lang"]]
        v = tts.Voice(spec["lang"], voice=vid, threads=2)
        for tk in text_keys:
            ref = v.backend.audio(texts[tk])
            for m, (fc, ch, gr) in STREAM_MODES.items():
                if m == "stream":
                    continue
                a = np.concatenate(list(v.backend.chunks(texts[tk], chunk=ch, overlap=16, first_chunk=fc, grow=gr)))
                d = float(np.max(np.abs(a - ref))) if len(a) == len(ref) else None
                rec = {"voice": vid, "text": tk, "mode": m, "len_ref": len(ref), "len_stream": len(a),
                       "max_abs_diff": d, "ref_peak": float(np.max(np.abs(ref)))}
                out.append(rec)
                print(json.dumps(rec), flush=True)
    return out


# ------------------------------------------------------------------------------------------------
def sweep(a):
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out, encoding="utf-8"):
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get("tag") == a.tag:
                done.add((j["voice"], j["text"], j["mode"]))
    only = set(a.only.split(",")) if a.only else None
    env = {"cpuset": cg("cpuset.cpus.effective"), "memory_max": cg("memory.max"),
           "swap_max": cg("memory.swap.max"), "affinity": sorted(os.sched_getaffinity(0))}
    print("env", env, flush=True)
    for vid in a.voices:
        for tk in a.texts:
            for mode in a.modes:
                key = (vid, tk, mode)
                if key in done or (only and f"{vid}/{tk}/{mode}" not in only):
                    continue
                oom0 = oom_kills()
                cmd = [sys.executable, os.path.abspath(__file__), "worker", "--voice", vid, "--threads",
                       str(a.threads), "--text", tk, "--mode", mode]
                t0 = time.perf_counter()
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                mx = {"cg_mb": 0.0, "cg_swap_mb": 0.0, "rss_mb": 0.0, "swap_mb": 0.0}
                stop = threading.Event()

                def sample():
                    while not stop.is_set():
                        st = proc_status(p.pid)
                        for k, v in (("cg_mb", cg_int("memory.current")), ("cg_swap_mb", cg_int("memory.swap.current")),
                                     ("rss_mb", st.get("VmRSS")), ("swap_mb", st.get("VmSwap"))):
                            if v is not None and v > mx[k]:
                                mx[k] = v
                        time.sleep(0.01)

                th = threading.Thread(target=sample, daemon=True)
                th.start()
                out, err = p.communicate()
                stop.set()
                th.join()
                res = [l for l in out.splitlines() if l.startswith("RESULT ")]
                rec = {"tag": a.tag, "voice": vid, "text": tk, "mode": mode, "threads": a.threads,
                       "memory_max": env["memory_max"], "swap_max": env["swap_max"], "cpuset": env["cpuset"],
                       "rc": p.returncode, "elapsed_s": round(time.perf_counter() - t0, 2),
                       "oom_kill": (oom_kills() or 0) - (oom0 or 0),
                       "sampled_max_cgroup_mb": round(mx["cg_mb"], 1), "sampled_max_cgroup_swap_mb": round(mx["cg_swap_mb"], 1),
                       "sampled_max_rss_mb": round(mx["rss_mb"], 1), "sampled_max_swap_mb": round(mx["swap_mb"], 1)}
                if res:
                    rec.update(json.loads(res[-1][7:]))
                    rec["status"] = "ok"
                else:
                    rec["status"] = "killed" if (p.returncode == -9 or rec["oom_kill"] > 0) else "error"
                    rec["stderr_tail"] = err[-600:]
                rec["swapped"] = rec["sampled_max_swap_mb"] > 0.5 or rec["sampled_max_cgroup_swap_mb"] > 0.5
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"{a.tag} {vid:30s} {tk:5s} {mode:6s} {rec['status']:6s} "
                      f"peak={rec.get('peak_rss_mb')} steady={rec.get('rss_steady_mb')} rtf={rec.get('rtf')} "
                      f"first={rec.get('first_audio_s')} swap={rec['sampled_max_swap_mb']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["texts", "worker", "sweep", "exact"])
    ap.add_argument("--voice")
    ap.add_argument("--voices", nargs="+", default=VOICE_SET)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--text", default="long")
    ap.add_argument("--texts", nargs="+", default=["long", "short"])
    ap.add_argument("--mode", default="whole")
    ap.add_argument("--modes", nargs="+", default=["whole", "stream"])
    ap.add_argument("--tag", default="run")
    ap.add_argument("--chunk", type=int, default=32, help="unused (stream windows come from --modes / STREAM_MODES)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=os.path.join(PROJECT, "results", "node", "runs.jsonl"))
    a = ap.parse_args()
    if a.cmd == "texts":
        make_texts()
    elif a.cmd == "worker":
        r = worker(a.voice, a.threads, a.text, a.mode)
        print("RESULT " + json.dumps(r, ensure_ascii=False), flush=True)
    elif a.cmd == "exact":
        res = exact(a.voices, a.texts)
        json.dump(res, open(os.path.join(PROJECT, "results", "node", "stream_exact.json"), "w"), indent=1)
    else:
        sweep(a)


if __name__ == "__main__":
    main()
