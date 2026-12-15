"""Score shortwords runs from the hub's own logs (asr_tokens.jsonl, segments.jsonl).

Words are rebuilt from tokens ('▁' starts a word). A word belongs to the item whose audio
window [start - 0.1, end + 0.6] s holds its first piece's t_audio (session time; flush
silence maps to the last real sample, so a word flushed at a pause lands on its clip, while
a word that only comes out when the NEXT speech is fed lands on the next item).
Per item kind: clips with no text, WER. "Stuck": a short clip whose last word was emitted
after the next item had started (it waited for more speech). Release delay: segment
t_release minus the wall time the clip ended.
  python score.py runs/<name> [runs/<name> ...]
"""
import json, os, re, sys, statistics as st
import jiwer
from whisper_normalizer.english import EnglishTextNormalizer
N = EnglishTextNormalizer()
HERE = os.path.dirname(os.path.abspath(__file__))
man = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))

def score(run):
    toks = [json.loads(l) for l in open(os.path.join(run, "logs", "asr_tokens.jsonl")) if '"token"' in l]
    segs = [json.loads(l) for l in open(os.path.join(run, "logs", "segments.jsonl")) if '"t_release"' in l]
    log = open(os.path.join(run, "container.log"), encoding="utf-8", errors="replace").read()
    t0 = segs[0]["t_src_end"] - segs[0]["audio_end"]
    words = []
    for t in toks:
        p = t["piece"]
        if not p:
            continue
        if p.startswith("▁") or not words:
            words.append({"text": p.lstrip("▁"), "a": t["t_audio"], "t": t["t"]})
        else:
            words[-1]["text"] += p; words[-1]["t"] = t["t"]
    res = {}
    for k, it in enumerate(man):
        lo, hi = it["start_s"] - 0.1, it["end_s"] + 0.6
        ws = [w for w in words if lo <= w["a"] < hi]
        hyp = " ".join(w["text"] for w in ws)
        r, h = N(it["reference"]), N(hyp)
        o = jiwer.process_words(r, h if h.strip() else "")
        nxt = man[k + 1]["start_s"] if k + 1 < len(man) else 1e9
        stuck = bool(ws) and max(w["t"] for w in ws) > t0 + nxt
        rel = [s["t_release"] - (t0 + it["end_s"]) for s in segs
               if s["audio_end"] >= lo and s["audio_start"] < hi]
        d = res.setdefault(it["kind"], {"n": 0, "empty": 0, "E": 0, "W": 0, "stuck": 0, "rel": []})
        d["n"] += 1; d["empty"] += not h.strip(); d["E"] += o.substitutions + o.deletions + o.insertions
        d["W"] += len(r.split()); d["stuck"] += stuck
        if rel and h.strip():
            d["rel"].append(max(rel))
    allr = " ".join(N(i["reference"]) for i in man)
    allh = N(" ".join(w["text"] for w in words))
    o = jiwer.process_words(allr, allh)
    resets = len(re.findall(r"decoder state reset", log))
    print(f"\n== {os.path.basename(run)}: stream WER {100*(o.substitutions+o.deletions+o.insertions)/len(allr.split()):.1f}% "
          f"| segments {len(segs)} | resets {resets} | {re.search(r'flush=.*?punct=\S+', log).group(0) if re.search(r'flush=.*?punct=', log) else ''}")
    for kind, d in res.items():
        rel = sorted(d["rel"])
        rs = f"release delay p50 {st.median(rel):.2f}s p90 {rel[int(0.9*(len(rel)-1))]:.2f}s" if rel else ""
        print(f"  {kind:20s} {d['n']:3d} clips | empty {d['empty']:3d} | WER {100*d['E']/max(1,d['W']):5.1f}% | "
              f"stuck until next speech {d['stuck']:3d} | {rs}")

for r in sys.argv[1:]:
    score(r)
