"""Fix 8 (diagnostic): translate, with the hub's own Opus-MT models,
  * each clip's reference English as one unit        -> MT(ref)
  * each clip's ASR English (segments joined) as one -> MT(asr)
so report2.py can separate ASR errors from segmentation effects.
Runs in the hub image with the models mounted at /models.

  python translate.py --manifest /t/set30/manifest.json --run /t/runs/v2
"""

import argparse
import json
import os
import sys

sys.path.insert(0, "/app")
from hub.worker import Translator  # noqa: E402


def clip_of(seg, man):
    mid = (seg["audio_start"] + seg["audio_end"]) / 2
    best = min(range(len(man)), key=lambda i: 0 if man[i]["start_s"] <= mid <= man[i]["end_s"]
               else min(abs(mid - man[i]["start_s"]), abs(mid - man[i]["end_s"])))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    raw = json.load(open(os.path.join(a.run, "raw.json")))
    segs = [f["msg"] for f in raw["frames"]["fr"] if f["kind"] == "S"]
    per = [[] for _ in man]
    for s in segs:
        per[clip_of(s, man)].append(s)
    mt = {lang: Translator(lang, 2) for lang in ("fr", "de")}
    out = []
    for m, ss in zip(man, per):
        asr = " ".join(s["src_text"] for s in ss)
        row = {"id": m["id"], "reference": m["reference"], "asr": asr,
               "raw_asr": " ".join(s.get("raw_src_text", s["src_text"]) for s in ss),
               "segments": [s["id"] for s in ss]}
        for lang in ("fr", "de"):
            row[f"mt_ref_{lang}"] = mt[lang](m["reference"])
            row[f"mt_asr_{lang}"] = mt[lang](asr) if asr else ""
        out.append(row)
    json.dump(out, open(os.path.join(a.run, "translations.json"), "w"), indent=1, ensure_ascii=False)
    print(f"translated {len(out)} clips")


if __name__ == "__main__":
    main()
