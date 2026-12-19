"""Summarize one simulation run directory (results/sim/<tag>/): the hub event log (real hub or a replay)
and every node log in it. Writes <dir>/summary.json and appends one row per run to
results/sim/table_hub.jsonl and one row per node to results/sim/table_node.jsonl (raw-data tables,
each row carrying its container configuration). All numbers are "simulated" (containers on the PC).

Speaker stop = Silero-VAD speech end of each FLEURS sentence (results/sim/stream_meta.json), shifted by
the exact stream length for each loop. A segment belongs to the sentence holding most of its words
(eval/e2e_score.py rule). Latencies per sentence and language use the sentence's LAST segment.

    python sim/analyze_run.py results/sim/stage1_hub4g [--config '{"hub_mem":"4g",...}']
"""
import argparse
import collections
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(os.path.dirname(HERE), "results", "sim")


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    return round(v[min(len(v) - 1, int(round(q * (len(v) - 1))))], 4)


def dist(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "p50": pct(v, .5), "p90": pct(v, .9), "p99": pct(v, .99),
            "max": round(max(v), 4) if v else None, "mean": round(statistics.mean(v), 4) if v else None}


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def hub_part(evs, meta):
    start = next(e for e in evs if e["ev"] == "start")
    end = next((e for e in evs if e["ev"] == "end"), None)
    t0 = start["t0"]
    D = meta["exact_duration_s"]
    utts = []
    loops = int(round((end["wall_s"] if end else D) / D + 0.49)) if end else 1
    for k in range(max(1, loops)):
        for u in meta["utterances"]:
            utts.append({"k": k, "i": u["i"], "t0": u["t0"] + k * D, "speech_end": u["speech_end"] + k * D})
    utts.sort(key=lambda u: u["t0"])
    bounds = [(u["t0"], utts[j + 1]["t0"] if j + 1 < len(utts) else 1e12) for j, u in enumerate(utts)]

    def utt_of(t):
        for j, (lo, hi) in enumerate(bounds):
            if lo <= t < hi:
                return j
        return None

    commits = {e["seg"]: e for e in evs if e["ev"] == "commit"}
    seg_utt = {}
    for sid, c in commits.items():
        votes = collections.Counter(utt_of(te) for _, _, te in c.get("words", []))
        votes.pop(None, None)
        if votes:
            seg_utt[sid] = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    by_utt = collections.defaultdict(list)
    for sid, j in seg_utt.items():
        by_utt[j].append(sid)
    mt = collections.defaultdict(dict)
    for e in evs:
        if e["ev"] == "mt_final":
            mt[e["seg"]][e["lang"]] = e
    langs = sorted({e["lang"] for e in evs if e["ev"] == "mt_final"})
    lat = collections.defaultdict(list)
    commit_wall, commit_audio, all10 = [], [], []
    last_seg = {}
    for j, sids in by_utt.items():
        u = utts[j]
        last = max(sids, key=lambda s: commits[s]["t_commit_stream"])
        last_seg[j] = last
        se = t0 + u["speech_end"]
        commit_audio.append(commits[last]["t_commit_stream"] - u["speech_end"])
        commit_wall.append(commits[last]["wall"] - se)
        per = []
        for L in langs:
            pubs = [mt[s][L]["wall"] for s in sids if L in mt[s]]
            if pubs:
                lat[L].append(max(pubs) - se)
                per.append(max(pubs) - se)
        if len(per) == len(langs):
            all10.append(max(per))
    mt_done = [e for e in evs if e["ev"] == "mt_done"]
    # per-stage CPU from per-core busy jiffies (stages are pinned to their own cores; the dispatching
    # thread's own counter, cpu_thread_s, misses ONNX Runtime's worker threads)
    cfg = start.get("cfg", {})
    clk = start.get("clk_tck", 100)

    def busy(cpus):
        if not (end and cpus):
            return None
        tot = 0
        for c in cpus:
            a, b = start["cpu_jiffies"].get(f"cpu{c}"), end["cpu_jiffies"].get(f"cpu{c}")
            if a and b:
                d = [y - x for x, y in zip(a, b)]
                tot += sum(d) - d[3] - d[4]
        return round(tot / clk, 1)
    asr_core_s, mt_core_s = busy(cfg.get("asr_cpus")), busy(cfg.get("mt_cpus"))
    res = [e for e in evs if e["ev"] == "res"]
    audio_s = (end or {}).get("wall_s")
    cpu = (end or {}).get("cpu_thread_s") or {}
    out = {
        "audio_s": audio_s, "loops": loops, "n_sentences": len(by_utt), "n_segments": len(commits), "langs": langs,
        "asr": {"cores": cfg.get("asr_cpus"), "threads": cfg.get("asr_threads"), "core_busy_s": asr_core_s,
                "cpu_per_audio_s": round(asr_core_s / audio_s, 4) if asr_core_s and audio_s else None,
                "dispatch_thread_cpu_s": cpu.get("asr_thread")},
        "mt": {"cores": cfg.get("mt_cpus"), "threads": cfg.get("mt_threads"), "core_busy_s": mt_core_s,
               "cpu_per_audio_s": round(mt_core_s / audio_s, 4) if mt_core_s and audio_s else None,
               "dispatch_thread_cpu_s": cpu.get("mt_thread"),
               "wall_s_per_segment": dist([e["wall_s"] for e in mt_done]),
               "steps_per_segment": dist([e.get("steps") for e in mt_done])},
        "commit_delay_audio_s": dist(commit_audio), "commit_delay_wall_s": dist(commit_wall),
        "text_latency_s": {L: dist(v) for L, v in lat.items()},
        "text_latency_all_pairs_s": dist([x for v in lat.values() for x in v]),
        "all10_published_s": dist(all10),
        "rss_mb": {"max": max((e["rss_mb"] for e in res), default=None), "hwm": max((e.get("hwm_mb", 0) for e in res), default=None)},
        "cgroup_mb": {"max_current": max((e.get("cg_mb") or 0 for e in res), default=None),
                      "peak": max((e.get("cg_peak_mb") or 0 for e in res), default=None)},
        "process_cpu_s": res[-1]["cpu_s"] if res else None,
        "process_cores_avg": round(res[-1]["cpu_s"] / audio_s, 3) if res and audio_s else None,
        "net": res[-1]["net"] if res else None,
        "errors": [e for e in evs if e["ev"] == "error"][:5],
    }
    return out, {"t0": t0, "utts": utts, "by_utt": by_utt, "last_seg": last_seg, "commits": commits}


def replay_part(evs):
    st = next(e for e in evs if e["ev"] == "replay_start")
    end = next((e for e in evs if e["ev"] == "replay_end"), None)
    res = [e for e in evs if e["ev"] == "res"]
    pubs = [e for e in evs if e["ev"] == "net_pub"]
    dur = (end["wall"] - st["wall"]) if end else None
    return {"items": st["items"], "speed": st["speed"], "duration_s": round(dur, 2) if dur else None,
            "segments_published": len(pubs), "process_cpu_s": end.get("cpu_s") if end else None,
            "process_cpu_pct": round(100 * end["cpu_s"] / dur, 3) if end and dur else None,
            "net_thread_cpu_s": (end or {}).get("net", {}).get("cpu_s"),
            "send_backlog_max": max((e["net"]["max_backlog"] for e in res), default=None),
            "send_backlog_p99": pct([e["net"]["backlog"] for e in res], .99),
            "net_stats": (end or {}).get("net", {}).get("stats"), "hwm_mb": (end or {}).get("hwm_mb")}


def node_part(evs, hub_ctx):
    boot = next(e for e in evs if e["ev"] == "node_boot")
    vl = [e for e in evs if e["ev"] == "voice_loaded"]
    end = next((e for e in evs if e["ev"] == "node_end"), None)
    tts = [e for e in evs if e["ev"] == "seg_tts"]
    skips = [e for e in evs if e["ev"] == "seg_skip"]
    res = [e for e in evs if e["ev"] == "res"]
    args = boot.get("args", {})
    out = {"node": boot.get("node"), "lang": args.get("lang"), "voice": args.get("voice"), "threads": args.get("threads"),
           "stream": args.get("stream"), "mock": bool(args.get("mock")), "buffer_s": args.get("buffer_s"),
           "ram_mb": {"boot_rss": boot.get("rss_mb"), "after_voice_rss": vl[0]["rss_mb"] if vl else None,
                      "voice_load_s": vl[0]["load_s"] if vl else None,
                      "steady_rss_p50": pct([e["rss_mb"] for e in res], .5), "peak_hwm": end.get("hwm_mb") if end else None,
                      "cgroup_peak": end.get("cg_peak_mb") if end else None,
                      "cgroup_max_current": max((e.get("cg_mb") or 0 for e in res), default=None)},
           "segments": {"received": len(tts) + len(skips), "spoken": len(tts), "skipped": len(skips),
                        "sped_up": sum(1 for e in tts if e.get("scale"))},
           "underruns": sum(e["underruns"] for e in tts), "underrun_s": round(sum(e["underrun_s"] for e in tts), 3),
           "arrival_to_first_audio_s": dist([e["arrival_to_audio_s"] for e in tts]),
           "arrival_to_first_chunk_s": dist([e["t_first_chunk"] - e["t_recv"] for e in tts if e.get("t_first_chunk")]),
           "synth_rtf": dist([e["rtf"] for e in tts]),
           "backlog_s": dist([e["backlog_s"] for e in res]),
           "queue_max": max((e["queue"] for e in res), default=None),
           "audio_s": end.get("audio_s") if end else None,
           "cpu_s": end.get("cpu_s") if end else None,
           "cpu_s_per_audio_s": round(end["cpu_s"] / end["audio_s"], 4) if end and end.get("audio_s") else None,
           "cpu_pct_by_state": ({k: round(100 * end["state_cpu_s"][k] / max(1e-6, end["state_wall_s"].get(k, 0)), 2)
                                 for k in end.get("state_cpu_s", {})} if end else None),
           "net": end.get("net") if end else None,
           "delivery_delay_s": dist(end.get("delay", [])) if end else None,
           "repair_latency_s": dist(end.get("repair_lat", [])) if end else None}
    if hub_ctx:
        t0, utts, by_utt, last_seg = hub_ctx["t0"], hub_ctx["utts"], hub_ctx["by_utt"], hub_ctx["last_seg"]
        tts_by_seg = {e["seg"]: e for e in tts}
        e2e, ev_span = [], []
        for j, last in last_seg.items():
            e = tts_by_seg.get(last)
            if e and e.get("play_start"):
                e2e.append(e["play_start"] - (t0 + utts[j]["speech_end"]))
                c = hub_ctx["commits"].get(last)
                if c and c.get("t_last_word") is not None:
                    ev_span.append(e["play_start"] - (t0 + c["t_last_word"]))
        out["speaker_stop_to_audio_s"] = dist(e2e)
        out["ear_voice_span_s"] = dist(ev_span)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--config", default="{}", help="JSON with the container configuration for the table rows")
    ap.add_argument("--no-table", action="store_true")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(P, "stream_meta.json"), encoding="utf-8"))
    cfg = json.loads(a.config)
    tag = os.path.basename(os.path.normpath(a.dir))
    summ = {"tag": tag, "label": "simulated", "config": cfg}
    hub_ctx = None
    hp = os.path.join(a.dir, "hub.events.jsonl")
    if os.path.exists(hp):
        hev = load(hp)
        if any(e["ev"] == "replay_start" for e in hev):
            summ["replay_hub"] = replay_part(hev)
        else:
            summ["hub"], hub_ctx = hub_part(hev, meta)
    summ["nodes"] = {}
    for p in sorted(glob.glob(os.path.join(a.dir, "node_*.jsonl"))):
        n = node_part(load(p), hub_ctx)
        summ["nodes"][n["node"]] = n
    json.dump(summ, open(os.path.join(a.dir, "summary.json"), "w"), indent=1)
    if not a.no_table:
        if "hub" in summ:
            with open(os.path.join(P, "table_hub.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"tag": tag, "label": "simulated", **cfg, **summ["hub"]}) + "\n")
        if "replay_hub" in summ:
            with open(os.path.join(P, "table_net.jsonl"), "a", encoding="utf-8") as f:
                nodes = list(summ["nodes"].values())
                agg = {"nodes": len(nodes),
                       "delivered": sum((n["net"] or {}).get("stats", {}).get("delivered", 0) for n in nodes),
                       "lost": sum((n["net"] or {}).get("stats", {}).get("lost", 0) for n in nodes),
                       "dups": sum((n["net"] or {}).get("stats", {}).get("dup", 0) + (n["net"] or {}).get("stats", {}).get("dup_old", 0) for n in nodes),
                       "nacks_sent": sum((n["net"] or {}).get("stats", {}).get("nacks", 0) for n in nodes),
                       "repaired": sum((n["net"] or {}).get("stats", {}).get("repaired", 0) for n in nodes),
                       "gaps": sum((n["net"] or {}).get("stats", {}).get("gaps", 0) for n in nodes),
                       "late_fill": sum((n["net"] or {}).get("stats", {}).get("late_fill", 0) for n in nodes),
                       "rx_dgrams": sum((n["net"] or {}).get("stats", {}).get("rx_dgrams", 0) for n in nodes),
                       "skipped": sum(n["segments"]["skipped"] for n in nodes), "spoken": sum(n["segments"]["spoken"] for n in nodes)}
                f.write(json.dumps({"tag": tag, "label": "simulated", **cfg, "hub": summ["replay_hub"], **agg,
                                    "per_node": {k: {"lang": n["lang"], "delivery_delay_s": n["delivery_delay_s"],
                                                     "repair_latency_s": n["repair_latency_s"], "net": (n["net"] or {}).get("stats")}
                                                 for k, n in summ["nodes"].items()}}) + "\n")
        with open(os.path.join(P, "table_node.jsonl"), "a", encoding="utf-8") as f:
            for n in summ["nodes"].values():
                f.write(json.dumps({"tag": tag, "label": "simulated", **cfg, **n}) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "nodes"}, indent=1)[:3000])
    for n in summ["nodes"].values():
        print(n["node"], n["lang"], n["voice"], n["segments"], "underruns", n["underruns"], "e2e",
              (n.get("speaker_stop_to_audio_s") or {}).get("p50"), "ram", n["ram_mb"])


if __name__ == "__main__":
    main()
