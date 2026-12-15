"""Score the lecture runs from the hub's own logs and the listener recordings.

Per run (runs/<name>/):
  WER       every reference (normalised) joined vs every emitted ASR word joined
            (asr_tokens.jsonl, raw text before filler stripping), one alignment; each
            reference word belongs to a clip, so errors are counted per clip for a
            1,000-resample bootstrap CI and paired differences vs c1 (the v2 hub).
  stuck     words whose emitting token came out after the NEXT clip had started playing
            (they waited for more speech instead of being flushed at the pause).
  in-pause  ASR words whose audio time lies inside a pause, >= 0.3 s from both clips:
            text produced from room tone.
  release   segment t_release - t_src_end (end of the segment's source speech).
  lag fr/de first translated audio frame at the listener - end of the segment's speech
            (same definition as report2.py).
  Also: segments, words per segment, release reasons, resets, ASR backlog warnings,
  encoder ms/step.
  python score.py            (all runs/*, writes summary.json and summary.md)
"""

import collections
import glob
import json
import os
import re
import statistics as st

import jiwer
import numpy as np
from whisper_normalizer.english import EnglishTextNormalizer

N = EnglishTextNormalizer()
HERE = os.path.dirname(os.path.abspath(__file__))
man = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))], 2) if xs else None


def per_clip_errors(hyp_words):
    rw, rc = [], []
    for k, it in enumerate(man):
        w = N(it["reference"]).split()
        rw += w
        rc += [k] * len(w)
    rc = np.array(rc)
    o = jiwer.process_words(" ".join(rw), " ".join(hyp_words) if hyp_words else "")
    e = np.zeros(len(man))
    for a in o.alignments[0]:
        if a.type in ("substitute", "delete"):
            np.add.at(e, rc[a.ref_start_idx:a.ref_end_idx], 1)
        elif a.type == "insert":
            e[rc[max(0, min(a.ref_start_idx - 1, len(rc) - 1))]] += a.hyp_end_idx - a.hyp_start_idx
    return e, np.bincount(rc, minlength=len(man)).astype(float), o


def analyze(run):
    L = os.path.join(run, "logs")
    toks = [json.loads(l) for l in open(os.path.join(L, "asr_tokens.jsonl")) if '"token"' in l]
    segs = [json.loads(l) for l in open(os.path.join(L, "segments.jsonl")) if '"t_release"' in l]
    log = open(os.path.join(run, "container.log"), encoding="utf-8", errors="replace").read()
    raw = json.load(open(os.path.join(run, "raw.json")))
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
            words[-1]["t"] = t["t"]
    hyp = N(" ".join(w["text"] for w in words)).split()
    e, n, o = per_clip_errors(hyp)

    stuck = in_pause = 0
    for w in words:
        k = next((i for i, it in enumerate(man) if it["start_s"] - 0.3 <= w["a"] < it["end_s"] + 0.3), None)
        if k is None:
            in_pause += 1
            continue
        if k + 1 < len(man) and w["t"] > t0 + man[k + 1]["start_s"]:
            stuck += 1

    lag = {}
    for ch in ("fr", "de"):
        fr = raw["frames"][ch]
        first = {}
        for f in fr:
            if f["kind"] == "A":
                first.setdefault(f["id"], f["t"])
        heads = [f["msg"] for f in fr if f["kind"] == "S"]
        lag[ch] = [first[m["id"]] - (raw["t0"] + m["audio_end"]) for m in heads if m["id"] in first]
        lag[ch + "_skipped"] = sum(1 for m in heads if m.get("skipped"))
    rel = [s["t_release"] - s["t_src_end"] for s in segs]
    wps = [s["words"] for s in segs]
    enc = re.findall(r"enc (\d+)ms/step", log)
    cfg = re.search(r"flush=.*?punct=\S+", log)
    return {
        "config": cfg.group(0) if cfg else "",
        "wer": round(100 * e.sum() / n.sum(), 2), "sub": o.substitutions, "del": o.deletions,
        "ins": o.insertions, "ref_words": int(n.sum()), "errs_per_clip": e.tolist(), "n_per_clip": n.tolist(),
        "stuck_words": stuck, "words_in_pauses": in_pause, "asr_words": len(words),
        "segments": len(segs), "words_per_segment_p50": st.median(wps) if wps else None,
        "segments_under_4_words": sum(1 for w in wps if w < 4),
        "release_reasons": dict(collections.Counter(s["reason"] for s in segs)),
        "release_p50_s": pct(rel, 0.5), "release_p90_s": pct(rel, 0.9),
        "fr_lag_p50_s": pct(lag["fr"], 0.5), "fr_lag_p90_s": pct(lag["fr"], 0.9),
        "fr_lag_max_s": round(max(lag["fr"]), 2) if lag["fr"] else None,
        "de_lag_p50_s": pct(lag["de"], 0.5), "de_lag_p90_s": pct(lag["de"], 0.9),
        "de_lag_max_s": round(max(lag["de"]), 2) if lag["de"] else None,
        "tts_skipped": lag["fr_skipped"] + lag["de_skipped"],
        "resets": len(re.findall(r"decoder state reset", log)),
        "backlog_warnings": len(re.findall(r"behind real time", log)),
        "enc_ms_step": int(enc[-1]) if enc else None,
    }


def boot_ci(e, n, base=None, B=1000):
    e, n = np.asarray(e), np.asarray(n)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(n), (B, len(n)))
    v = (e[idx].sum(1) - (0 if base is None else np.asarray(base)[idx].sum(1))) / n[idx].sum(1)
    return round(100 * float(np.percentile(v, 2.5)), 2), round(100 * float(np.percentile(v, 97.5)), 2)


def main():
    runs = sorted(d for d in glob.glob(os.path.join(HERE, "runs", "c*")) if os.path.isdir(d))
    res = {os.path.basename(r): analyze(r) for r in runs}
    base = res.get("c1_v2_baseline")
    for k, v in res.items():
        v["wer_ci95"] = boot_ci(v["errs_per_clip"], v["n_per_clip"])
        if base and k != "c1_v2_baseline":
            d = (sum(v["errs_per_clip"]) - sum(base["errs_per_clip"])) / sum(v["n_per_clip"])
            v["delta_vs_c1"] = [round(100 * d, 2), *boot_ci(v["errs_per_clip"], v["n_per_clip"], base["errs_per_clip"])]
    json.dump(res, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    sp = sum(i["end_s"] - i["start_s"] for i in man)
    lines = [f"# Lecture-like stream: 7 min ({len(man)} clips, {sp:.0f} s speech, one speaker), "
             "real-time through the hub", "",
             "| Config | WER % (95% CI) | Δ vs c1 (pt, 95% CI) | S/D/I | Stuck words | Words in pauses | "
             "Segments (p50 words) | Release p50/p90 s | FR lag p50/p90 s | DE lag p50/p90 s | TTS skipped | "
             "Resets |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        dl = (f"{v['delta_vs_c1'][0]:+.2f} ({v['delta_vs_c1'][1]:+.2f} to {v['delta_vs_c1'][2]:+.2f})"
              if "delta_vs_c1" in v else "–")
        lines.append(f"| {k} | {v['wer']:.2f} ({v['wer_ci95'][0]:.2f}–{v['wer_ci95'][1]:.2f}) | {dl} | "
                     f"{v['sub']}/{v['del']}/{v['ins']} | {v['stuck_words']} | {v['words_in_pauses']} | "
                     f"{v['segments']} ({v['words_per_segment_p50']}) | {v['release_p50_s']}/{v['release_p90_s']} | "
                     f"{v['fr_lag_p50_s']}/{v['fr_lag_p90_s']} | {v['de_lag_p50_s']}/{v['de_lag_p90_s']} | "
                     f"{v['tts_skipped']} | {v['resets']} |")
    lines += ["", "Configs:"] + [f"- {k}: `{v['config']}`; release reasons {v['release_reasons']}; "
                                 f"encoder {v['enc_ms_step']} ms/step; backlog warnings {v['backlog_warnings']}"
                                 for k, v in res.items()]
    open(os.path.join(HERE, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
