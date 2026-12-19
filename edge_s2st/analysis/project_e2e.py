"""Trace-driven Raspberry Pi 5 projection of a measured end-to-end run.  [projected, never measured]

Replays one real-time proxy run (results/e2e/<cfg>.events.jsonl, s2st/pipeline.py) with Pi 5 costs:
  commit   = audio-clock commit time (t_commit_stream: compute-free, measured, the same on any board)
             + the board's compute for the last ASR chunk: asr_rtf x chunk_s.
             Pi 5: RTF 0.34-0.36 at 560 ms with 4 threads, measured on the SIBLING Nemotron 3.5 ASR
             Streaming 0.6B (same architecture, sherpa-onnx int8; no Pi data exists for the EN model)
             [research]; at 2 threads at most 2x that, 0.72 (halving the threads can at most double the
             time) [derived].
  MT       = one FIFO server, as in the pipeline. Each segment's measured service time (mt_done.wall_s) and
             each language's publish offset inside the batch (mt_final.wall - mt_done.t_start) are scaled
             by mt_scale x r. r is the Pi-vs-proxy CPU ratio. The research ratio is 2.99-3.88 (faster-whisper
             / CTranslate2, Pi 5 vs an i7-8650U); this proxy is faster than that chip (ratio would be larger),
             but ONNX Runtime int8 may scale better than CTranslate2 (the ASR cross-check implies <= 2.36),
             so the bias is unknown in either direction. mt_scale adjusts a trace to another MT setting
             (e.g. 2 threads and spinning off, from in-pipeline totals). Queueing behind the previous segment
             is re-simulated with the slower service times.
  latency  = publish of an utterance's last segment in language L - the utterance's real speech end
             (Silero VAD on the clean source), exactly as eval/e2e_score.py defines it. "all10" is the
             per-sentence time until every language has been published.
Not included: Wi-Fi delivery and client buffer (about 0.05-0.15 s [research]), contention between ASR, MT
and TTS for the Pi's shared memory bus, and a TTS thread sharing the MT cores. All make the real number larger.
Self-check: r=1 with the proxy's own ASR lag must reproduce the measured run (printed as "replay").

usage: python analysis/project_e2e.py EVENTS_JSONL STREAM_JSON [--out OUT_JSON] [--mt_scale 1.0]
                                       [--r 2.36 3.88] [--asr_rtf 0.35 0.72] [--chunk_s 0.56]
"""
import argparse
import json
import statistics
from collections import defaultdict


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def load(events_path, stream_path):
    evs = [json.loads(line) for line in open(events_path, encoding="utf-8")]
    utts = json.load(open(stream_path, encoding="utf-8"))["utterances"]
    start = next(e for e in evs if e["ev"] == "start")
    t0 = start["t0"]
    commits = {e["seg"]: e for e in evs if e["ev"] == "commit"}
    mt_done = {e["seg"]: e for e in evs if e["ev"] == "mt_done"}
    finals = defaultdict(dict)
    for e in evs:
        if e["ev"] == "mt_final":
            finals[e["seg"]][e["lang"]] = e
    # segment -> utterance, the same majority vote on word end times as eval/e2e_score.py
    bounds = [(u["t0"], utts[i + 1]["t0"] if i + 1 < len(utts) else 1e12) for i, u in enumerate(utts)]
    seg_utt = {}
    for sid, c in commits.items():
        votes = defaultdict(int)
        for _w, _ts, te in c["words"]:
            for i, (lo, hi) in enumerate(bounds):
                if lo <= te < hi:
                    votes[i] += 1
                    break
        if votes:
            seg_utt[sid] = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return evs, utts, t0, commits, mt_done, finals, seg_utt


def simulate(utts, t0, commits, mt_done, finals, seg_utt, r, asr_lag_s):
    """asr_lag_s: None = keep the proxy's measured commit wall times; else audio-clock commit + asr_lag_s."""
    order = sorted(mt_done, key=lambda s: commits[s]["wall"])
    free, busy, waits = None, 0.0, []
    pub = defaultdict(dict)
    for s in order:
        c = commits[s]
        commit = c["wall"] if asr_lag_s is None else t0 + c["t_commit_stream"] + asr_lag_s
        start = commit if free is None else max(commit, free)
        waits.append(start - commit)
        d = mt_done[s]
        for L, f in finals[s].items():
            pub[s][L] = start + (f["wall"] - d["t_start"]) * r
        service = d["wall_s"] * r
        free = start + service
        busy += service
    span = (free - t0) if free else 1.0
    langs = sorted({L for s in finals for L in finals[s]})
    by_utt = defaultdict(list)
    for s, i in seg_utt.items():
        if s in mt_done:
            by_utt[i].append(s)
    lat, all10 = defaultdict(list), []
    for i, u in enumerate(utts):
        sids = by_utt.get(i)
        if not sids:
            continue
        end = t0 + u["speech_end"]
        per = {}
        for L in langs:
            p = [pub[s][L] for s in sids if L in pub[s]]
            if len(p) == len(sids):
                per[L] = max(p) - end
                lat[L].append(per[L])
        if len(per) == len(langs):
            all10.append(max(per.values()))
    allv = [x for L in langs for x in lat[L]]
    return {
        "per_lang": {L: {"p50": round(pct(v, .5), 3), "p90": round(pct(v, .9), 3),
                         "share_under_1s": round(sum(x < 1 for x in v) / len(v), 3), "n": len(v)}
                     for L, v in lat.items()},
        "all_langs_p50": round(statistics.median(allv), 3),
        "all_langs_p90": round(pct(allv, .9), 3),
        "all10_p50": round(pct(all10, .5), 3),
        "all10_p90": round(pct(all10, .9), 3),
        "share_under_1s": round(sum(x < 1 for x in allv) / len(allv), 3),
        "share_under_2s": round(sum(x < 2 for x in allv) / len(allv), 3),
        "mt_busy_share": round(busy / span, 3),
        "mt_queue_wait_p90": round(pct(waits, .9), 3),
        "mt_queue_wait_max": round(max(waits), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events")
    ap.add_argument("stream")
    ap.add_argument("--out", default=None)
    ap.add_argument("--r", type=float, nargs=2, default=[2.36, 3.88])
    ap.add_argument("--asr_rtf", type=float, nargs=2, default=[0.35, 0.72])
    ap.add_argument("--chunk_s", type=float, default=0.56)
    ap.add_argument("--mt_scale", type=float, default=1.0)
    a = ap.parse_args()
    evs, utts, t0, commits, mt_done, finals, seg_utt = load(a.events, a.stream)
    lags = [c["wall"] - (t0 + c["t_commit_stream"]) for c in commits.values()]
    res = {"events": a.events, "r": a.r, "asr_rtf": a.asr_rtf, "chunk_s": a.chunk_s, "mt_scale": a.mt_scale,
           "proxy_asr_lag_p50_s": round(pct(lags, .5), 3),
           "replay": simulate(utts, t0, commits, mt_done, finals, seg_utt, 1.0, None),
           "pi5_low": simulate(utts, t0, commits, mt_done, finals, seg_utt,
                               a.mt_scale * a.r[0], a.asr_rtf[0] * a.chunk_s),
           "pi5_high": simulate(utts, t0, commits, mt_done, finals, seg_utt,
                                a.mt_scale * a.r[1], a.asr_rtf[1] * a.chunk_s)}
    for k in ("replay", "pi5_low", "pi5_high"):
        v = res[k]
        print(f"{k:9s} pooled p50 {v['all_langs_p50']:.2f} p90 {v['all_langs_p90']:.2f} | all-10 p50 {v['all10_p50']:.2f} "
              f"p90 {v['all10_p90']:.2f} | <1 s {v['share_under_1s']:.1%} <2 s {v['share_under_2s']:.1%} | "
              f"MT busy {v['mt_busy_share']:.0%} queue wait p90 {v['mt_queue_wait_p90']:.2f} max {v['mt_queue_wait_max']:.2f} s")
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
