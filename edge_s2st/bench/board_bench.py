"""Board benchmark: the same tests on any machine (PC container, Raspberry Pi, Radxa Cubie A7Z, ...),
written to results/boards/<board>.json in one format that the report reads (any number of boards).

Parts (all optional, chosen with --parts):
  sys    CPU model, cores, per-core max/current frequency, governor, RAM, OS, kernel, temperatures
         (taken before and after the whole run), Python / ONNX Runtime versions, container limits.
  voice  per voice x text length (short / medium / long, several sentences each) x streaming mode
         (whole = one-pass, s32 = 32-frame windows, grow128 = 32 then 64 then 128-frame windows, the default)
         x thread count, each in a FRESH process:
           model load time cold (first construction in the process) and warm (second construction);
           RSS after load, steady RSS (after a warm-up), peak RSS while synthesising (sampled every 20 ms),
           process high-water mark; per sentence: RTF, time to first audio, time to full audio, CPU time;
           cores used (CPU / wall); underruns when played at real time with a 1 s pre-roll buffer;
           max sustainable sentence rate (sentences per minute) = 60 / mean synthesis time.
         eSpeak voices have one mode (their output is not windowed).
  node   sim/node.py fed by a recorded text trace (no hub needed) for --node-s seconds per language:
         idle / with-voice / peak RAM, CPU % by state, arrival -> first audio, skips, underruns,
         backlog, CPU seconds per audio second.
  soak   sustained synthesis for --soak-s seconds (default 1800) on one voice with all given threads,
         logging per-sentence RTF, temperature and current frequency every sentence, so throttling shows.

    python bench/board_bench.py --board pi5-8gb --kind measured [--threads 1 2] [--cpus 4,5,6,7]
        [--voices all|primary|v1,v2] [--parts sys,voice,node,soak] [--node-langs swh_Latn,mya_Mymr]
        [--node-s 1800] [--soak-s 1800] [--soak-voice piper:sw_CD-lanfrica-medium]
--kind: "measured" on a real board, "simulated" in a container on the PC.
"""
import argparse
import datetime as dt
import gc
import glob
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
TEXTS = os.path.join(PROJECT, "results", "boards", "bench_texts.json")
TRACES = os.path.join(PROJECT, "results", "sim", "traces.json")
MODES = {"whole": None, "s32": (32, 32, False), "grow128": (32, 128, True)}
NEURAL = ["piper:ne_NP-chitwan-medium", "mms:dzo", "piper:ur_PK-fasih-medium", "piper:af_ZA-google-medium",
          "piper:sw_CD-lanfrica-medium", "piper:fr_FR-siwis-medium", "mms:zlm", "mms:mya", "piper:si_LK-google-medium",
          "piper:vi_VN-vais1000-medium", "mms:dzo-int8dec", "mms:zlm-int8dec", "mms:mya-int8dec"]
ESPEAK = ["espeak:ne", "espeak:ur", "espeak:af", "espeak:sw", "espeak:fr-fr", "espeak:ms", "espeak:my", "espeak:si", "espeak:vi"]


def rd(path, default=None):
    try:
        return open(path).read().strip()
    except OSError:
        return default


def temps():
    out = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        t = rd(z + "/temp")
        if t and t.lstrip("-").isdigit():
            out[rd(z + "/type", os.path.basename(z))] = int(t) / 1000.0
    return out or None


def freqs():
    out = {}
    for c in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*"), key=lambda p: int(p.rsplit("cpu", 1)[1])):
        f = c + "/cpufreq/"
        cur, mx, gov = rd(f + "scaling_cur_freq"), rd(f + "cpuinfo_max_freq"), rd(f + "scaling_governor")
        if cur or mx:
            out[os.path.basename(c)] = {"cur_mhz": int(cur) / 1000 if cur else None, "max_mhz": int(mx) / 1000 if mx else None,
                                        "governor": gov}
    return out or None


def sysinfo():
    cpu = {}
    try:
        for line in open("/proc/cpuinfo"):
            k, _, v = line.partition(":")
            k, v = k.strip().lower(), v.strip()
            if k in ("model name", "hardware", "cpu part", "cpu implementer", "cpu mhz", "bogomips") and k not in cpu:
                cpu[k] = v
    except OSError:
        pass
    parts = sorted({rd(p) for p in glob.glob("/sys/devices/system/cpu/cpu*/regs/identification/midr_el1")} - {None})
    mem = {}
    for line in open("/proc/meminfo"):
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable", "SwapTotal"):
            mem[k] = int(v.split()[0]) / 1024.0
    osr = {}
    for line in (rd("/etc/os-release", "") or "").splitlines():
        k, _, v = line.partition("=")
        osr[k] = v.strip('"')
    vers = {}
    for m in ("onnxruntime", "numpy", "piper-tts"):
        try:
            from importlib.metadata import version
            vers[m] = version(m)
        except Exception:
            vers[m] = None
    return {"utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "machine": platform.machine(),
            "cpu": cpu, "midr": parts, "cores_online": os.cpu_count(),
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "freqs": freqs(), "mem_mb": mem, "os": osr.get("PRETTY_NAME"), "kernel": platform.release(),
            "python": sys.version.split()[0], "versions": vers, "temps_c": temps(),
            "cgroup": {"memory_max": rd("/sys/fs/cgroup/memory.max"), "cpu_max": rd("/sys/fs/cgroup/cpu.max"),
                       "cpuset": rd("/sys/fs/cgroup/cpuset.cpus.effective"), "memory_events": rd("/sys/fs/cgroup/memory.events")}}


def rss():
    d = {}
    for line in open("/proc/self/status"):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM"):
            d[k] = int(v.split()[0]) / 1024.0
    return d


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    return round(v[min(len(v) - 1, int(round(q * (len(v) - 1))))], 4) if v else None


def underruns(timeline, buffer_s=1.0):
    """Play each sentence at real time once buffer_s of it exists (or it is complete);
    count the times the playhead reaches audio that is not ready."""
    if not timeline:
        return 0, 0.0
    total = sum(d for _, d in timeline)
    need = min(buffer_s, total)
    acc, start = 0.0, None
    for t, d in timeline:
        acc += d
        if acc >= need - 1e-9:
            start = t
            break
    play, n, gap, acc2 = start, 0, 0.0, 0.0
    for t, d in timeline:
        if acc2 + 1e-9 < need:          # part of the pre-roll
            acc2 += d
            play_end = start + acc2
            continue
        if t > play_end:
            n, gap = n + 1, gap + (t - play_end)
            play_end = t
        play_end += d
    return n, round(gap, 4)


def voice_worker(voice_id, threads, length, mode, cpus):
    if cpus:
        os.sched_setaffinity(0, {int(c) for c in cpus.split(",")})
    r = {"voice": voice_id, "threads": threads, "length": length, "mode": mode, "cpus": cpus}
    from s2st import tts
    r["rss_import_mb"] = round(rss()["VmRSS"], 1)
    lang = tts.VOICES[voice_id]["lang"]
    texts = json.load(open(TEXTS, encoding="utf-8"))["hyp"][lang]
    t0 = time.perf_counter()
    v = tts.Voice(lang, voice=voice_id, threads=threads)
    r["load_cold_s"] = round(time.perf_counter() - t0, 4)
    m = rss()
    r["rss_after_load_mb"], r["hwm_after_load_mb"] = round(m["VmRSS"], 1), round(m["VmHWM"], 1)
    t0 = time.perf_counter()
    v2 = tts.Voice(lang, voice=voice_id, threads=threads)
    r["load_warm_s"] = round(time.perf_counter() - t0, 4)
    del v
    gc.collect()
    v = v2
    be = v.backend
    fc_ch_gr = MODES.get(mode)

    def run(text):
        tl = []
        t0, c0 = time.perf_counter(), time.process_time()
        if mode == "whole" or v.engine == "espeak":
            a = v._sentence(text)
            tl.append((time.perf_counter() - t0, len(a) / v.sample_rate))
        else:
            fc, ch, gr = fc_ch_gr
            for p in be.chunks(text, chunk=ch, overlap=16, first_chunk=fc, grow=gr):
                a = tts._to_int16(p, normalize=False)
                tl.append((time.perf_counter() - t0, len(a) / v.sample_rate))
        return tl, time.perf_counter() - t0, time.process_time() - c0

    run(texts["warm"][0])
    gc.collect()
    r["rss_steady_mb"] = round(rss()["VmRSS"], 1)
    peak = [0.0]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], rss()["VmRSS"])
            time.sleep(0.02)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    per = []
    for text in texts[length]:
        tl, wall, cpu = run(text)
        audio = sum(d for _, d in tl)
        un, gap = underruns(tl, 1.0)
        per.append({"chars": len(text), "audio_s": round(audio, 3), "wall_s": round(wall, 4), "cpu_s": round(cpu, 4),
                    "rtf": round(wall / audio, 4) if audio else None, "first_audio_s": round(tl[0][0], 4),
                    "chunks": len(tl), "underruns": un, "underrun_s": gap,
                    "timeline": [[round(t, 4), round(d, 4)] for t, d in tl]})
    stop.set()
    th.join()
    m = rss()
    walls = [p["wall_s"] for p in per]
    r.update({"lang": lang, "engine": v.engine, "sentences": len(per), "per_sentence": per,
              "rtf_p50": pct([p["rtf"] for p in per], .5), "rtf_p90": pct([p["rtf"] for p in per], .9),
              "first_audio_p50_s": pct([p["first_audio_s"] for p in per], .5),
              "first_audio_p90_s": pct([p["first_audio_s"] for p in per], .9),
              "full_audio_p50_s": pct(walls, .5), "full_audio_p90_s": pct(walls, .9),
              "audio_s_mean": round(statistics.mean(p["audio_s"] for p in per), 3),
              "cpu_s_per_audio_s": round(sum(p["cpu_s"] for p in per) / sum(p["audio_s"] for p in per), 4),
              "cores_used": round(sum(p["cpu_s"] for p in per) / sum(walls), 3),
              "underruns": sum(p["underruns"] for p in per), "underrun_s": round(sum(p["underrun_s"] for p in per), 4),
              "max_sentences_per_min": round(60.0 / statistics.mean(walls), 2),
              "rss_peak_synth_mb": round(peak[0], 1), "hwm_mb": round(m["VmHWM"], 1)})
    return r


def run_voice_suite(a, out):
    voices = {"all": NEURAL + ESPEAK, "primary": NEURAL[:10], "neural": NEURAL, "espeak": ESPEAK}.get(a.voices, a.voices.split(","))
    done = {(r["voice"], r["threads"], r["length"], r["mode"]) for r in out["voice"] if "error" not in r}
    for vid in voices:
        modes = ["whole"] if vid.startswith("espeak:") else list(MODES)
        for th in (a.threads if not vid.startswith("espeak:") else a.threads[:1]):
            for length in a.lengths:
                for mode in modes:
                    if (vid, th, length, mode) in done:
                        continue
                    cmd = [sys.executable, os.path.abspath(__file__), "--worker", vid, str(th), length, mode, a.cpus or ""]
                    p = subprocess.run(cmd, capture_output=True, text=True)
                    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                    if p.returncode != 0 or not line:
                        rec = {"voice": vid, "threads": th, "length": length, "mode": mode, "error": p.stderr[-800:],
                               "rc": p.returncode}
                    else:
                        rec = json.loads(line[-1][7:])
                    out["voice"].append(rec)
                    save(a, out)
                    print(f"voice {vid} t{th} {length} {mode}: rtf_p50={rec.get('rtf_p50')} fa={rec.get('first_audio_p50_s')} "
                          f"peak={rec.get('rss_peak_synth_mb')} {'ERR' if 'error' in rec else ''}", flush=True)


def run_node(a, out):
    from sim.analyze_run import node_part
    for lang in a.node_langs.split(","):
        if any(n.get("lang") == lang for n in out["node"]):
            continue
        logp = os.path.join(PROJECT, "results", "boards", f".{a.board}_node_{lang}.jsonl")
        if os.path.exists(logp):
            os.remove(logp)
        cmd = [sys.executable, os.path.join(PROJECT, "sim", "node.py"), "--lang", lang, "--threads", str(max(a.threads)),
               "--trace", TRACES, "--duration", str(a.node_s), "--log", logp, "--ui", "none", "--node-id", f"{a.board}-{lang}"]
        if a.cpus:
            cmd = ["taskset", "-c", a.cpus] + cmd
        print("node", lang, "for", a.node_s, "s", flush=True)
        subprocess.run(cmd)
        evs = [json.loads(l) for l in open(logp, encoding="utf-8")]
        n = node_part(evs, None)
        n["threads"] = max(a.threads)
        out["node"].append(n)
        save(a, out)


def run_soak(a, out):
    from s2st import tts
    vid = a.soak_voice
    lang = tts.VOICES[vid]["lang"]
    texts = json.load(open(TEXTS, encoding="utf-8"))["hyp"][lang]
    pool = texts["medium"] + texts["long"]
    if a.cpus:
        os.sched_setaffinity(0, {int(c) for c in a.cpus.split(",")})
    v = tts.Voice(lang, voice=vid, threads=max(a.threads))
    log, t_end, i = [], time.time() + a.soak_s, 0
    print("soak", vid, "for", a.soak_s, "s", flush=True)
    while time.time() < t_end:
        text = pool[i % len(pool)]
        t0 = time.perf_counter()
        n = sum(len(p) for p in v.backend.chunks(text))
        wall = time.perf_counter() - t0
        f = freqs() or {}
        log.append({"t": round(time.time() - (t_end - a.soak_s), 2), "rtf": round(wall / (n / v.sample_rate), 4),
                    "temps_c": temps(), "cur_mhz": {k: x["cur_mhz"] for k, x in f.items()} if f else None})
        i += 1
    rt = [x["rtf"] for x in log]
    k = max(1, len(rt) // 10)
    out["soak"] = {"voice": vid, "threads": max(a.threads), "duration_s": a.soak_s, "sentences": len(rt),
                   "rtf_first10pct_p50": pct(rt[:k], .5), "rtf_last10pct_p50": pct(rt[-k:], .5),
                   "rtf_drift": round(pct(rt[-k:], .5) / pct(rt[:k], .5), 4) if rt else None,
                   "rtf_p50": pct(rt, .5), "rtf_p90": pct(rt, .9), "log": log}
    save(a, out)


def save(a, out):
    p = os.path.join(PROJECT, "results", "boards", f"{a.board}.json")
    tmp = p + ".tmp"
    json.dump(out, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    os.replace(tmp, p)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, vid, th, length, mode, cpus = sys.argv
        print("RESULT " + json.dumps(voice_worker(vid, int(th), length, mode, cpus or None), ensure_ascii=False), flush=True)
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--board", required=True)
    ap.add_argument("--kind", default="measured", choices=["measured", "simulated"])
    ap.add_argument("--note", default="")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--cpus", default=None, help="pin all tests to these CPUs (e.g. the big cores)")
    ap.add_argument("--voices", default="all")
    ap.add_argument("--lengths", nargs="+", default=["short", "medium", "long"])
    ap.add_argument("--parts", default="sys,voice,node,soak")
    ap.add_argument("--node-langs", default="swh_Latn,mya_Mymr")
    ap.add_argument("--node-s", type=float, default=1800)
    ap.add_argument("--soak-s", type=float, default=1800)
    ap.add_argument("--soak-voice", default="piper:sw_CD-lanfrica-medium")
    a = ap.parse_args()
    os.makedirs(os.path.join(PROJECT, "results", "boards"), exist_ok=True)
    p = os.path.join(PROJECT, "results", "boards", f"{a.board}.json")
    out = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"board": a.board, "kind": a.kind, "note": a.note,
                                                                         "voice": [], "node": []}
    out.update({"kind": a.kind, "note": a.note or out.get("note", ""),
                "config": {"threads": a.threads, "cpus": a.cpus, "lengths": a.lengths, "node_s": a.node_s, "soak_s": a.soak_s}})
    parts = a.parts.split(",")
    if "sys" in parts:
        out["sys_before"] = sysinfo()
        save(a, out)
    if "voice" in parts:
        run_voice_suite(a, out)
    if "node" in parts:
        run_node(a, out)
    if "soak" in parts:
        run_soak(a, out)
    if "sys" in parts:
        out["sys_after"] = sysinfo()
    save(a, out)
    print("wrote", p)


if __name__ == "__main__":
    main()
