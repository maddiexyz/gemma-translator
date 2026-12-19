"""Build a continuous English "talk" from FLEURS en_us test utterances for end-to-end runs.

Each utterance keeps its own audio; utterances are joined with seeded pauses of
U(gap_min, gap_max) seconds filled with low-level room tone (-55 dBFS pink-ish noise), after a
1 s lead-in. Speech start/end inside every utterance come from Silero VAD (sherpa-onnx
VoiceActivityDetector), so latency can be measured from the moment the speaker actually stops
talking, independent of any ASR.

Outputs (in OUT_DIR): stream.wav (16 kHz mono int16) and stream.json:
  {"utterances": [{"i", "fleurs_id", "wav", "text", "flores_split", "flores_idx",
                   "t0", "t1" (placement in the stream), "speech_start", "speech_end"}], ...}

usage: python build_fleurs_stream.py OUT_DIR [--n 80] [--seed 5] [--gap_min 0.6] [--gap_max 1.6]
       [--vad /gd/.../silero_vad.onnx] [--all]
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import soundfile as sf

SR = 16000
FD = "/data/eval/fleurs_en_us"


def room_tone(n, rng, dbfs=-55.0):
    w = rng.standard_normal(n + 64).astype(np.float32)
    w = np.convolve(w, np.ones(8) / 8, mode="same")[:n]   # tilt toward low frequencies
    w /= (np.sqrt(np.mean(w ** 2)) + 1e-9)
    return w * (10 ** (dbfs / 20))


def find_vad():
    c = glob.glob("/gd/.cache/huggingface/hub/**/silero_vad.onnx", recursive=True)
    return c[0] if c else None


def speech_span(x, vad_path):
    import sherpa_onnx
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = vad_path
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.1
    cfg.sample_rate = SR
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    segs = []
    ws = cfg.silero_vad.window_size
    pad = np.zeros(SR, np.float32)
    y = np.concatenate([x, pad])
    for i in range(0, len(y) - ws + 1, ws):
        vad.accept_waveform(y[i:i + ws])
        while not vad.empty():
            s = vad.front
            segs.append((s.start / SR, (s.start + len(s.samples)) / SR))
            vad.pop()
    vad.flush()
    while not vad.empty():
        s = vad.front
        segs.append((s.start / SR, (s.start + len(s.samples)) / SR))
        vad.pop()
    if not segs:
        return 0.0, len(x) / SR
    return max(0.0, segs[0][0]), min(len(x) / SR, segs[-1][1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--all", action="store_true", help="use all 647 utterances")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--gap_min", type=float, default=0.6)
    ap.add_argument("--gap_max", type=float, default=1.6)
    ap.add_argument("--vad", default=None)
    ap.add_argument("--norm_peak_db", type=float, default=None,
                    help="scale each utterance to this peak level (dBFS), emulating correct mic gain")
    a = ap.parse_args()
    vad = a.vad or find_vad()
    assert vad, "silero_vad.onnx not found (mount gemma-data at /gd or pass --vad)"
    rows = [json.loads(l) for l in open(f"{FD}/index.jsonl", encoding="utf-8")]
    rng = random.Random(a.seed)
    if not a.all:
        # one recording per FLORES sentence, then a seeded sample
        seen, uniq = set(), []
        for r in rows:
            k = (r["flores_split"], r["flores_idx"])
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        rows = rng.sample(uniq, a.n)
    nrng = np.random.default_rng(a.seed)
    parts = [room_tone(SR, nrng)]
    t = 1.0
    utts = []
    for i, r in enumerate(rows):
        x, sr = sf.read(os.path.join(FD, "wav", r["wav"]), dtype="float32")
        assert sr == SR, sr
        if x.ndim > 1:
            x = x.mean(axis=1)
        if a.norm_peak_db is not None and np.max(np.abs(x)) > 0:
            x = x * (10 ** (a.norm_peak_db / 20) / np.max(np.abs(x)))
        s0, s1 = speech_span(x, vad)
        utts.append({"i": i, **{k: r[k] for k in ("fleurs_id", "wav", "text", "flores_split", "flores_idx")},
                     "t0": round(t, 4), "t1": round(t + len(x) / SR, 4),
                     "speech_start": round(t + s0, 4), "speech_end": round(t + s1, 4)})
        parts.append(x)
        t += len(x) / SR
        g = rng.uniform(a.gap_min, a.gap_max)
        parts.append(room_tone(int(g * SR), nrng))
        t += int(g * SR) / SR
    y = np.concatenate(parts)
    os.makedirs(a.out_dir, exist_ok=True)
    sf.write(os.path.join(a.out_dir, "stream.wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
    meta = {"seed": a.seed, "norm_peak_db": a.norm_peak_db, "gap": [a.gap_min, a.gap_max], "vad": vad, "duration_s": round(len(y) / SR, 2),
            "n": len(utts), "utterances": utts}
    json.dump(meta, open(os.path.join(a.out_dir, "stream.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    sp = sum(u["speech_end"] - u["speech_start"] for u in utts)
    print(f"stream {meta['duration_s']} s, {len(utts)} utterances, speech {sp:.0f} s, "
          f"words {sum(len(u['text'].split()) for u in utts)}")


if __name__ == "__main__":
    main()
