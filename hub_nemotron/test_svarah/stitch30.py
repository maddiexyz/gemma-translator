"""Pick Svarah clips (6-20 s, seeded) and stitch them into one continuous
16 kHz stream with seeded 0.3-2.0 s silent gaps, at most --max-s seconds.

  python stitch30.py --svarah /data/bench/svarah --out /t/set30
Writes stream.wav and manifest.json (clip order, start/end in the stream, reference).
"""

import argparse
import json
import os
import random
import wave

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svarah", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-s", type=float, default=300)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = [json.loads(l) for l in open(os.path.join(a.svarah, "sample.jsonl"))]
    cand = [r for r in rows if 6 <= r["duration"] <= 20]
    rng.shuffle(cand)
    parts, man, t = [np.zeros(16000, "<i2")], [], 1.0
    for r in cand:
        with wave.open(os.path.join(a.svarah, "wav", r["id"] + ".wav")) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        gap = rng.uniform(0.3, 2.0)
        if t + len(x) / 16000 + gap + 1.0 > a.max_s:
            break
        parts.append(x)
        man.append({"id": r["id"], "start_s": round(t, 3), "end_s": round(t + len(x) / 16000, 3),
                    "reference": r["text"], "speaker_l1": r["primary_language"]})
        t += len(x) / 16000
        parts.append(np.zeros(int(gap * 16000), "<i2"))
        t += gap
    parts.append(np.zeros(16000, "<i2"))
    os.makedirs(a.out, exist_ok=True)
    with wave.open(os.path.join(a.out, "stream.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(np.concatenate(parts).tobytes())
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(f"{len(man)} clips, stream {sum(len(p) for p in parts)/16000:.1f} s, "
          f"speech {sum(m['end_s']-m['start_s'] for m in man):.1f} s")


if __name__ == "__main__":
    main()
