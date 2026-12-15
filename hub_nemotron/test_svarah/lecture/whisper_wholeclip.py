"""Whisper small.en on each lecture clip whole (cut from stream.wav by the manifest), no segmenter:
the accuracy Whisper gets on this speaker when segmentation and load play no part."""
import json, sys, time
import numpy as np, soundfile as sf, jiwer
sys.path.insert(0, "/app/backend")
from stt.engines.whisper_small import WhisperSmallEn
from whisper_normalizer.english import EnglishTextNormalizer
N = EnglishTextNormalizer()
man = json.load(open("/w/manifest.json", encoding="utf-8"))
x, sr = sf.read("/w/stream.wav", dtype="float32")
eng = WhisperSmallEn(threads=2)
hyps, wall = [], 0.0
for it in man:
    seg = x[int(it["start_s"] * sr):int(it["end_s"] * sr)]
    t = time.monotonic(); hyps.append(eng.transcribe(seg)); wall += time.monotonic() - t
r = " ".join(N(i["reference"]) for i in man); h = " ".join(N(t) for t in hyps)
o = jiwer.process_words(r, h)
print(f"whisper whole-clip on the 37 lecture clips: WER {100*(o.substitutions+o.deletions+o.insertions)/len(r.split()):.2f}% "
      f"S/D/I {o.substitutions}/{o.deletions}/{o.insertions}; decode {wall/sum(i['end_s']-i['start_s'] for i in man):.3f} s per audio s (2 threads)")
