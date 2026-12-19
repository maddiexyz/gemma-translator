"""Where do int8-decoder MMS streamed outputs differ from their one-pass output? Compares, per voice/text:
SNR(stream vs one-pass int8), SNR(one-pass int8 vs one-pass fp32 MMS), and the diff energy within
+-10 ms of window boundaries vs elsewhere. Output: results/node/stream_int8_check.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PROJECT = os.path.dirname(HERE); sys.path.insert(0, PROJECT)
from s2st import tts
TEXTS = json.load(open(os.path.join(PROJECT, "results", "node", "node_texts.json"), encoding="utf-8"))["hyp"]
MODES = {"s32": (32, 32, False), "jump128": (32, 128, False), "grow128": (32, 128, True)}
def snr(ref, x):
    n = np.sum((x - ref) ** 2); return float(10 * np.log10(np.sum(ref ** 2) / n)) if n > 0 else float("inf")
out = []
for iso in ("dzo", "zlm", "mya"):
    lang = tts.VOICES[f"mms:{iso}"]["lang"]
    v8 = tts.Voice(lang, voice=f"mms:{iso}-int8dec", threads=2); v32 = tts.Voice(lang, voice=f"mms:{iso}", threads=2)
    for tk in ("long", "short"):
        t = TEXTS[lang][tk]
        ref8 = v8.backend.audio(t); ref32 = v32.backend.audio(t)
        rec = {"voice": f"mms:{iso}-int8dec", "text": tk, "snr_onepass_int8_vs_fp32_db": round(snr(ref32, ref8), 2) if len(ref8) == len(ref32) else None}
        for m, (fc, ch, gr) in MODES.items():
            pieces = list(v8.backend.chunks(t, chunk=ch, overlap=16, first_chunk=fc, grow=gr))
            a = np.concatenate(pieces); d = a - ref8
            b = np.cumsum([len(p) for p in pieces])[:-1]; sr = v8.sample_rate; w = int(0.010 * sr)
            mask = np.zeros(len(a), bool)
            for x in b: mask[max(0, x - w):x + w] = True
            rec[m] = {"snr_vs_onepass_int8_db": round(snr(ref8, a), 2), "snr_vs_onepass_fp32_db": round(snr(ref32, a), 2) if len(a) == len(ref32) else None,
                      "diff_rms_near_boundaries": round(float(np.sqrt(np.mean(d[mask] ** 2))), 5) if mask.any() else None,
                      "diff_rms_elsewhere": round(float(np.sqrt(np.mean(d[~mask] ** 2))), 5),
                      "boundaries": int(len(b))}
        out.append(rec); print(json.dumps(rec), flush=True)
json.dump(out, open(os.path.join(PROJECT, "results", "node", "stream_int8_check.json"), "w"), indent=1)
