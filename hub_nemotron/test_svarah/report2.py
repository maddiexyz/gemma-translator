"""Before/after report for the segmentation fixes (runs/v1 vs runs/v2).

  python report2.py --manifest /t/set30/manifest.json --runs /t/runs --out /t/runs/compare
Needs transformers (for Whisper's EnglishTextNormalizer).

chrF here is our own implementation (character 1-6-grams, beta 2, spaces
removed), computed at document level (all clips joined). There are no human
French/German references: the "reference" side is MT of the reference English
with the same Opus-MT model, so the scores measure how much ASR errors and
segmentation change the output, not absolute translation quality.
"""

import argparse
import collections
import csv
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wer import edit_counts  # noqa: E402

FILLER_OUT = re.compile(r"(?<![\w'])(uh|um|euh|äh|ähm|er|hmm|uhm|erm|mm)(?![\w'])", re.I)


def chrf(hyp, ref, n=6, beta=2.0):
    hyp, ref = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    ps, rs = [], []
    for k in range(1, n + 1):
        h = collections.Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = collections.Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        m = sum((h & r).values())
        if h:
            ps.append(m / sum(h.values()))
        if r:
            rs.append(m / sum(r.values()))
    p, r = (sum(ps) / len(ps) if ps else 0), (sum(rs) / len(rs) if rs else 0)
    return 0.0 if p + r == 0 else round(100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r), 1)


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))], 2) if xs else None


def normalizer():
    from huggingface_hub import hf_hub_download
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    return EnglishTextNormalizer(json.load(open(hf_hub_download(
        "openai/whisper-small.en", "normalizer.json", revision="e8727524f962ee844a7319d92be39ac1bd25655a"))))


def analyze(run, man, norm):
    raw = json.load(open(os.path.join(run, "raw.json")))
    tr = json.load(open(os.path.join(run, "translations.json"), encoding="utf-8"))
    t0 = raw["t0"]
    res = {}
    for ch in ("fr", "de"):
        fr = raw["frames"][ch]
        heads = [f for f in fr if f["kind"] == "S"]
        first = {}
        for f in fr:
            if f["kind"] == "A":
                first.setdefault(f["id"], f["t"])
        lags, rel = [], []
        for h in heads:
            m = h["msg"]
            rel.append(m["t_release"] - m["t_src_end"])
            if m["id"] in first:
                lags.append(first[m["id"]] - (t0 + m["audio_end"]))
        msgs = [h["msg"] for h in heads]
        res[ch] = {"msgs": msgs, "lags": lags, "release": rel,
                   "skipped": sum(1 for m in msgs if m.get("skipped"))}
    msgs = res["fr"]["msgs"]
    words = [len(m["src_text"].split()) for m in msgs]
    raw_en = " ".join(m.get("raw_src_text", m["src_text"]) for m in msgs)
    ref_en = " ".join(m["reference"] for m in man)
    rw, hw = norm(ref_en).split(), norm(raw_en).split()
    s, d, i = edit_counts(rw, hw)
    out = {"segments": len(msgs), "words_per_segment_median": st.median(words),
           "words_per_segment_mean": round(st.mean(words), 1),
           "segments_under_4_words": sum(1 for w in words if w < 4),
           "segments_with_no_letters": sum(1 for m in msgs if not re.search(r"[^\W_]", m["src_text"])),
           "release_reasons": dict(collections.Counter(m["reason"] for m in msgs)),
           "en_wer_pct": round(100 * (s + d + i) / len(rw), 2), "ref_words": len(rw),
           "fillers_sent_to_mt": sum(len(FILLER_OUT.findall(m["src_text"])) for m in msgs)}
    for ch in ("fr", "de"):
        r = res[ch]
        out[f"{ch}_lag_median_s"] = pct(r["lags"], 0.5)
        out[f"{ch}_lag_mean_s"] = round(st.mean(r["lags"]), 2)
        out[f"{ch}_lag_p90_s"] = pct(r["lags"], 0.9)
        out[f"{ch}_lag_max_s"] = round(max(r["lags"]), 2)
        out[f"{ch}_tts_skipped"] = r["skipped"]
        out[f"{ch}_fillers_in_output"] = sum(len(FILLER_OUT.findall(m["text"])) for m in r["msgs"])
        pipe = " ".join(m["text"] for m in r["msgs"])
        mt_ref = " ".join(t[f"mt_ref_{ch}"] for t in tr)
        mt_asr = " ".join(t[f"mt_asr_{ch}"] for t in tr)
        out[f"{ch}_chrf_pipeline_vs_mtref"] = chrf(pipe, mt_ref)
        out[f"{ch}_chrf_mtasr_vs_mtref"] = chrf(mt_asr, mt_ref)
        out[f"{ch}_chrf_pipeline_vs_mtasr"] = chrf(pipe, mt_asr)
    out["release_delay_median_s"] = pct(res["fr"]["release"], 0.5)
    return out, res, tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    norm = normalizer()
    os.makedirs(a.out, exist_ok=True)
    summary, segrows = {}, []
    for v in ("v1", "v2"):
        o, res, tr = analyze(os.path.join(a.runs, v), man, norm)
        summary[v] = o
        fr_by = {m["id"]: m for m in res["fr"]["msgs"]}
        de_by = {m["id"]: m for m in res["de"]["msgs"]}
        for m in res["fr"]["msgs"]:
            segrows.append({"version": v, "id": m["id"], "reason": m["reason"],
                            "audio_start": m["audio_start"], "audio_end": m["audio_end"],
                            "en_raw": m.get("raw_src_text", m["src_text"]), "en_sent": m["src_text"],
                            "fr": m["text"], "de": de_by.get(m["id"], {}).get("text", "")})
        json.dump(tr, open(os.path.join(a.out, f"translations_{v}.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(a.out, "segments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(segrows[0]))
        w.writeheader(); w.writerows(segrows)
    keys = list(summary["v1"])
    print(f"{'metric':38} {'v1':>22} {'v2':>22}")
    for k in keys:
        print(f"{k:38} {str(summary['v1'][k]):>22} {str(summary['v2'][k]):>22}")


if __name__ == "__main__":
    main()
