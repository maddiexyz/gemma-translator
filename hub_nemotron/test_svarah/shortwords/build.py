"""Hub test stream for isolated short words (the clips Nemotron returned nothing for on the
1,000-clip Svarah run). 60 of those clips (seed 3): half isolated, half 0.6-1.5 s after a
normal 3-10 s clip; every short clip is followed by 2-7 s of digital silence (some gaps exceed
the old 5 s reset). Writes stream.wav (16 kHz s16) and manifest.json next to this file."""
import json, os, random
import numpy as np, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__)); SR = 16000; S = "/data/bench/svarah"
b = [json.loads(l) for l in open(f"{S}/scored_nemotron-int4.jsonl")]
short = sorted((r for r in b if not r["hyp"].strip()), key=lambda r: r["id"])
ctx = sorted((r for r in b if 3 <= r["audio_s"] <= 10 and r["hyp"].strip()), key=lambda r: r["id"])
rng = random.Random(3)
pick = rng.sample(short, 60)
wav = lambda i: sf.read(f"{S}/wav/{i}.wav", dtype="float32")[0]
parts, pos, items = [np.zeros(SR, np.float32)], SR, []
def add(x, kind, r):
    global pos
    items.append({"id": r["id"], "kind": kind, "reference": r["ref"], "start_s": pos / SR,
                  "end_s": (pos + len(x)) / SR, "lang": r["lang"]})
    parts.append(x); pos += len(x)
def gap(lo, hi):
    global pos
    g = np.zeros(int(rng.uniform(lo, hi) * SR), np.float32); parts.append(g); pos += len(g)
    items[-1]["gap_after_s"] = round(len(g) / SR, 3)
for k, r in enumerate(pick):
    if k % 2:
        add(wav(c := rng.choice(ctx)["id"]), "context", next(x for x in ctx if x["id"] == c))
        gap(0.6, 1.5)
        add(wav(r["id"]), "short_after_speech", r)
    else:
        add(wav(r["id"]), "short_isolated", r)
    gap(2.0, 7.0)
sf.write(os.path.join(HERE, "stream.wav"), np.concatenate(parts), SR, subtype="PCM_16")
json.dump(items, open(os.path.join(HERE, "manifest.json"), "w"), indent=1, ensure_ascii=False)
print(len(items), "items", round(pos / SR, 1), "s;", sum(i.get("gap_after_s", 0) > 5 for i in items), "gaps > 5 s")
