"""Build the test report from raw.json (+ the hub's JSONL logs).

  python report.py --raw /t/results/raw.json --clips /t/clips --logs /t/logs --out /t/results

WER uses Whisper's EnglishTextNormalizer (openai/whisper-small.en
normalizer.json, transformers implementation), the scorer that reproduced the
earlier 9.41% Svarah figure. Needs transformers (run in hub-proto:models).
"""

import argparse
import csv
import json
import os
import statistics as st
import sys

sys.path.insert(0, "/harness")
from wer import edit_counts  # noqa: E402  (hub_proto/harness/wer.py)

SR_OUT = 22050


def normalizer():
    from huggingface_hub import hf_hub_download
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    return EnglishTextNormalizer(json.load(open(hf_hub_download(
        "openai/whisper-small.en", "normalizer.json", revision="e8727524f962ee844a7319d92be39ac1bd25655a"))))


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    norm = normalizer()
    raw = json.load(open(a.raw))
    refs = {r["id"]: r for r in json.load(open(os.path.join(a.clips, "references.json")))}
    segs_log = {s["id"]: s for s in jl(os.path.join(a.logs, "segments.jsonl"))}
    tok_events = jl(os.path.join(a.logs, "asr_tokens.jsonl"))
    revisions = sum(1 for e in tok_events if e.get("event") == "revision")
    late_cont = sum(1 for e in tok_events if e.get("event") == "late_continuation")
    n_tokens = sum(1 for e in tok_events if e.get("event") == "token")

    clips, seg_rows = [], []
    tot = {"n": 0, "s": 0, "d": 0, "i": 0}
    all_lags = {"fr": [], "de": []}
    for s in raw["sessions"]:
        lo, hi = s["t0"], s["t_window_end"]
        per = {}
        for ch, frames in raw["frames"].items():
            fs = [f for f in frames if lo <= f["t"] <= hi]
            heads = [f for f in fs if f["kind"] == "S"]
            audio = [f for f in fs if f["kind"] == "A"]
            first_a = {}
            for f in audio:
                first_a.setdefault(f["id"], f["t"])
            rows = []
            for h in heads:
                m = h["msg"]
                src_end = s["t0"] + m["audio_end"]
                fa = first_a.get(m["id"])
                lag = fa - src_end if fa else None
                if lag is not None:
                    all_lags[ch].append(lag)
                sl = segs_log.get(m["id"], {})
                rows.append({"clip": s["id"], "channel": ch, "segment": m["id"], "reason": m["reason"],
                             "skipped": m.get("skipped"), "audio_end_s": m["audio_end"],
                             "asr_release_s": round(m["t_release"] - m["t_src_end"], 3),
                             "mt_s": round(m["t_mt_end"] - m["t_mt_start"], 3),
                             "tts_first_s": round(m["t_tts_first"] - m["t_mt_end"], 3) if m.get("t_tts_first") else "",
                             "lag_first_audio_s": round(lag, 3) if lag is not None else "",
                             "started_while_sending": bool(fa and fa < s["t_send_end"]),
                             "enc_ms_avg": sl.get("enc_ms_avg", ""), "en": m["src_text"], "text": m["text"]})
            per[ch] = {"rows": rows, "audio_frames": len(audio),
                       "audio_s": sum(f["bytes"] for f in audio) / 2 / SR_OUT,
                       "first_audio": min((f["t"] for f in audio), default=None)}
            seg_rows += rows
        hyp = " ".join(r["en"] for r in per["fr"]["rows"])
        ref = refs[s["id"]]["text"]
        rw, hw = norm(ref).split(), norm(hyp).split()
        sb, dl, ins = edit_counts(rw, hw)
        tot["n"] += len(rw); tot["s"] += sb; tot["d"] += dl; tot["i"] += ins
        c = {"clip": s["id"], "audio_s": round(s["audio_s"], 2), "speaker_l1": refs[s["id"]]["primary_language"],
             "reference": ref, "transcript": hyp,
             "wer_pct": round(100 * (sb + dl + ins) / len(rw), 1), "ref_words": len(rw),
             "sub": sb, "del": dl, "ins": ins,
             "fr": " ".join(r["text"] for r in per["fr"]["rows"]),
             "de": " ".join(r["text"] for r in per["de"]["rows"]),
             "segments": len(per["fr"]["rows"])}
        for ch in ("fr", "de"):
            p = per[ch]
            lags = [r["lag_first_audio_s"] for r in p["rows"] if r["lag_first_audio_s"] != ""]
            c[f"{ch}_avg_lag_s"] = round(st.mean(lags), 2) if lags else None
            c[f"{ch}_first_audio_after_start_s"] = round(p["first_audio"] - s["t0"], 2) if p["first_audio"] else None
            c[f"{ch}_audio_frames"] = p["audio_frames"]
            c[f"{ch}_audio_s"] = round(p["audio_s"], 1)
            c[f"{ch}_started_while_speaker_talking"] = sum(r["started_while_sending"] for r in p["rows"])
            c[f"{ch}_skipped"] = sum(1 for r in p["rows"] if r["skipped"])
        clips.append(c)

    summary = {
        "clips": len(clips), "audio_s": round(sum(c["audio_s"] for c in clips), 1),
        "wer_pct_overall": round(100 * (tot["s"] + tot["d"] + tot["i"]) / tot["n"], 2),
        "ref_words": tot["n"], "sub": tot["s"], "del": tot["d"], "ins": tot["i"],
        "tokens_emitted": n_tokens, "token_revisions": revisions, "late_continuations": late_cont,
        **{f"{ch}_lag_mean_s": round(st.mean(v), 2) for ch, v in all_lags.items() if v},
        **{f"{ch}_lag_median_s": round(st.median(v), 2) for ch, v in all_lags.items() if v},
        **{f"{ch}_lag_max_s": round(max(v), 2) for ch, v in all_lags.items() if v},
        **{f"{ch}_segments_with_audio": len(v) for ch, v in all_lags.items()},
    }
    os.makedirs(a.out, exist_ok=True)
    json.dump({"summary": summary, "clips": clips}, open(os.path.join(a.out, "report.json"), "w"),
              indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "segments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(seg_rows[0]))
        w.writeheader(); w.writerows(seg_rows)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
