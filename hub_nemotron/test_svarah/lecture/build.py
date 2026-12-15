"""7-minute lecture-like stream: ONE Svarah speaker (metadata group Female / 18-30 / Bodo /
Kokrajhar / Post Graduate: 149 clips, 20 min; the most long extempore speech in Svarah).
Clips of 4 s or more, seeded order (seed 11), joined until the stream reaches 420 s.
Pauses between sentences: 70% 0.3-0.8 s, 20% 0.8-2.0 s, 10% 3-8 s (board-writing pauses,
longer than the old 5 s reset). Pauses are filled with room tone: Gaussian noise at the RMS
of the quietest 10% of 20 ms frames of the clip before it (not digital silence).
Writes stream.wav (16 kHz s16) and manifest.json next to this file."""
import glob, io, json, os, random
import numpy as np, pyarrow.parquet as pq, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__)); SR = 16000; TARGET = 420.0
KEY = ("Female", "18-30", "Bodo", "Kokrajhar", "Post Graduate")
fs = sorted(glob.glob("/data/.cache/huggingface/hub/datasets--ai4bharat--Svarah/snapshots/*/**/*.parquet", recursive=True))
clips = []
for f in fs:
    t = pq.read_table(f)
    for i, r in enumerate(t.to_pylist()):
        if (r["gender"], r["age-group"], r["primary_language"], r["native_place_district"],
                r["highest_qualification"]) == KEY and r["duration"] >= 4 and (r["text"] or "").strip():
            x, sr = sf.read(io.BytesIO(r["audio_filepath"]["bytes"]), dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != SR:
                x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / sr)), np.arange(len(x)), x).astype(np.float32)
            clips.append({"id": f"{f.rsplit('/', 1)[-1].split('.')[0]}_{i:05d}", "text": r["text"], "x": x})
clips.sort(key=lambda c: c["id"])
rng = random.Random(11); rng.shuffle(clips)
nrng = np.random.default_rng(11)
parts, pos, items = [], 0, []
for c in clips:
    x = c["x"]
    if (pos + len(x)) / SR > TARGET - 0.5:   # only whole clips; the rest is room tone
        continue
    items.append({"id": c["id"], "reference": c["text"], "start_s": round(pos / SR, 3),
                  "end_s": round((pos + len(x)) / SR, 3)})
    parts.append(x); pos += len(x)
    u = rng.random()
    g = rng.uniform(0.3, 0.8) if u < 0.7 else rng.uniform(0.8, 2.0) if u < 0.9 else rng.uniform(3.0, 8.0)
    n = len(x) // 320
    rms = np.sqrt(np.mean(x[: n * 320].reshape(n, 320) ** 2, axis=1))
    floor = float(np.mean(np.sort(rms)[: max(1, n // 10)]))
    tone = (nrng.standard_normal(int(g * SR)) * floor).astype(np.float32)
    items[-1].update(pause_after_s=round(g, 3), room_tone_rms=round(floor, 5))
    parts.append(tone); pos += len(tone)
audio = np.concatenate(parts)[: int(TARGET * SR)]
if len(audio) < TARGET * SR:   # pad with room tone at the last clip's floor
    audio = np.concatenate([audio, (nrng.standard_normal(int(TARGET * SR) - len(audio)) * floor).astype(np.float32)])
sf.write(os.path.join(HERE, "stream.wav"), audio, SR, subtype="PCM_16")
json.dump(items, open(os.path.join(HERE, "manifest.json"), "w"), indent=1, ensure_ascii=False)
sp = sum(i["end_s"] - i["start_s"] for i in items)
print(len(items), "clips;", round(len(audio) / SR, 1), "s stream;", round(sp, 1), "s speech;",
      sum(i.get("pause_after_s", 0) > 5 for i in items), "pauses > 5 s;",
      sum(i.get("pause_after_s", 0) >= 3 for i in items), "pauses >= 3 s")
