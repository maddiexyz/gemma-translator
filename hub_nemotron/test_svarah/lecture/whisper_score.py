"""Score the Whisper live-path runs next to the Nemotron hub runs on the same lecture stream.

Same WER method as score.py (all references joined vs all final text joined, one alignment,
errors per clip -> bootstrap CI; paired difference vs Nemotron c3, the hub default).
Per clip (comparable across engines):
  first text  first live text that covers the clip minus when the clip started playing
              (Whisper: first partial/final of a line overlapping the clip;
               Nemotron: first emitted word whose audio time is in the clip)
  to MT       last text for the clip handed to translation minus when the clip ended
              (Whisper: last final overlapping it; Nemotron: last segment release overlapping it)
Also: finals/segments, forced 8 s cuts, text produced in pauses (finals overlapping no clip),
decode busy time per audio second.
  python whisper_score.py
"""

import glob
import json
import os

import numpy as np

from score import HERE, N, boot_ci, man, pct, per_clip_errors


def fed(put, pos):
    return put[min(int(pos / 0.1), len(put) - 1)]


def overl(s, e, it, pad=0.0):
    return e > it["start_s"] - pad and s < it["end_s"] + pad


def whisper(path):
    r = json.load(open(path, encoding="utf-8"))
    put, ev = r["put_wall"], r["events"]
    finals = [e for e in ev if e["type"] == "final"]
    first_seen = {}
    for e in ev:
        first_seen.setdefault(e.get("line"), e["t"])
    e_, n_, o = per_clip_errors(N(" ".join(f["text"] for f in finals)).split())
    ft, tm = [], []
    for it in man:
        fs = [f for f in finals if overl(f["audioStart"], f["audioEnd"], it)]
        if fs:
            ft.append(min(first_seen[f["line"]] for f in fs) - fed(put, it["start_s"]))
            tm.append(max(f["t"] for f in fs) - fed(put, it["end_s"]))
    in_pause = sum(len(f["text"].split()) for f in finals
                   if not any(overl(f["audioStart"], f["audioEnd"], it, 0.3) for it in man))
    return {"engine": "whisper small.en", "wer": 100 * e_.sum() / n_.sum(), "e": e_, "n": n_, "sdi": (o.substitutions, o.deletions, o.insertions),
            "lines": len(finals), "forced": sum(c["kind"] == "forced" for c in r["cuts"]),
            "first": ft, "tomt": tm, "in_pause": in_pause, "dropped": len(r["dropped"]),
            "cpu": r["busy_s"] / r["audio_s"], "rss": r["peak_rss_mb"],
            "cfg": f"pause {r['pause_s']} s, context {'on' if r['context'] else 'off'}, "
                   f"filter {'on' if r['filter'] else 'off'}, {r['threads']} threads"}


def nemotron(run):
    L = os.path.join(run, "logs")
    toks = [json.loads(l) for l in open(os.path.join(L, "asr_tokens.jsonl")) if '"token"' in l]
    segs = [json.loads(l) for l in open(os.path.join(L, "segments.jsonl")) if '"t_release"' in l]
    t0 = segs[0]["t_src_end"] - segs[0]["audio_end"]
    words = []
    for t in toks:
        p = t["piece"]
        if not p:
            continue
        if p.startswith("▁") or not words:
            words.append({"text": p.lstrip("▁"), "a": t["t_audio"], "t": t["t"]})
        else:
            words[-1]["text"] += p
    e_, n_, o = per_clip_errors(N(" ".join(w["text"] for w in words)).split())
    ft, tm = [], []
    for it in man:
        ws = [w for w in words if it["start_s"] - 0.1 <= w["a"] < it["end_s"] + 0.6]
        ss = [s for s in segs if overl(s["audio_start"], s["audio_end"], it)]
        if ws:
            ft.append(min(w["t"] for w in ws) - (t0 + it["start_s"]))
        if ss:
            tm.append(max(s["t_release"] for s in ss) - (t0 + it["end_s"]))
    return {"engine": "Nemotron hub", "wer": 100 * e_.sum() / n_.sum(), "e": e_, "n": n_, "sdi": (o.substitutions, o.deletions, o.insertions),
            "lines": len(segs), "forced": None, "first": ft, "tomt": tm, "in_pause": None, "dropped": None,
            "cpu": None, "rss": None, "cfg": os.path.basename(run)}


def main():
    rows = {os.path.basename(p)[:-5]: whisper(p) for p in sorted(glob.glob(os.path.join(HERE, "runs_whisper", "*.json")))}
    for name in ("c3_gated_ctx_flush075", "c1_v2_baseline"):
        d = os.path.join(HERE, "runs", name)
        if os.path.isdir(d):
            rows["nemotron_" + name] = nemotron(d)
    ref = rows.get("nemotron_c3_gated_ctx_flush075")
    L = ["# Whisper live path vs Nemotron hub: same 7-min lecture stream, real time", "",
         "| Run | Config | WER % (95% CI) | Δ vs Nemotron c3 (pt, 95% CI) | S/D/I | Lines | Forced 8 s cuts | "
         "First text p50/p90 s | To MT after clip end p50/p90 s | Words in pauses | Dropped by filter | "
         "Decode s per audio s | Peak RSS MB |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for k, v in rows.items():
        ci = boot_ci(v["e"], v["n"])
        dl = "–"
        if ref is not None and v is not ref:
            lo, hi = boot_ci(v["e"], v["n"], ref["e"])
            dl = f"{v['wer'] - ref['wer']:+.2f} ({lo:+.2f} to {hi:+.2f})"
        f = lambda x: "–" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))  # noqa: E731
        L.append(f"| {k} | {v['cfg']} | {v['wer']:.2f} ({ci[0]:.2f}–{ci[1]:.2f}) | {dl} | "
                 f"{'/'.join(map(str, v['sdi']))} | {v['lines']} | {f(v['forced'])} | "
                 f"{pct(v['first'], .5)}/{pct(v['first'], .9)} | {pct(v['tomt'], .5)}/{pct(v['tomt'], .9)} | "
                 f"{f(v['in_pause'])} | {f(v['dropped'])} | {f(v['cpu'])} | {f(v['rss'])} |")
        out[k] = {kk: vv for kk, vv in v.items() if kk not in ("e", "n")}
    L += ["", "Nemotron rows: the hub's ASR on 2 cores (2 threads), whole hub pinned to 0,2,4,6. "
          "Whisper rows: cpuset 0,2 with 2 threads (the same ASR budget), no MT/TTS running."]
    open(os.path.join(HERE, "whisper_vs_nemotron.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "whisper_vs_nemotron.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
