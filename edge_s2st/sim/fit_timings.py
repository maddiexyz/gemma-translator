"""Timing models for mock nodes (sim/node.py --mock): per voice, seconds of audio per character, and
first-chunk and total synthesis time as a + b * audio_s, fitted from real PC runs:
  neural voices: results/node/stream_default.jsonl, mode grow128 (the default), tag sd_cap1400_<C>c,
                 the short (8-word) and long (59-word) texts -> a two-point line per voice
  eSpeak voices: results/tts/tts_speed.json (1 thread; first audio and RTF over 10 sentences)
Writes results/sim/mock_timings_<C>c.json. These are PC timings (label: simulated); mock nodes use
them to load the network and the hub at realistic segment rates, not to predict a board's speed.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "results")


def line(x0, y0, x1, y1):
    b = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
    return {"a": round(y0 - b * x0, 5), "b": round(b, 5)}


def main(cores=2):
    out = {}
    rows = [json.loads(l) for l in open(os.path.join(R, "node", "stream_default.jsonl"), encoding="utf-8")]
    idx = {(r["voice"], r["text"]): r for r in rows if r["tag"] == f"sd_cap1400_{cores}c" and r["mode"] == "grow128"
           and r.get("status") == "ok"}
    for v in sorted({k[0] for k in idx}):
        s, l = idx.get((v, "short")), idx.get((v, "long"))
        if not (s and l):
            continue
        out[v] = {"source": f"stream_default.jsonl sd_cap1400_{cores}c grow128",
                  "audio_s_per_char": round((s["audio_s"] + l["audio_s"]) / (s["chars"] + l["chars"]), 5),
                  "first_audio": line(s["audio_s"], s["first_audio_s"], l["audio_s"], l["first_audio_s"]),
                  "synth_wall": line(s["audio_s"], s["wall_s"], l["audio_s"], l["wall_s"])}
    tts = json.load(open(os.path.join(R, "tts", "tts_speed.json"), encoding="utf-8"))
    for r in tts["results"]:
        if r["engine"] != "espeak":
            continue
        chars = sum(p["chars"] for p in r["per_sentence"])
        out[r["voice"]] = {"source": "tts_speed.json (1 thread)", "audio_s_per_char": round(r["audio_s"] / chars, 5),
                           "first_audio": {"a": r["ttfa_sentence_s"], "b": 0.0},
                           "synth_wall": {"a": 0.0, "b": r["rtf"]}}
    p = os.path.join(R, "sim", f"mock_timings_{cores}c.json")
    json.dump(out, open(p, "w"), indent=1)
    print(p, len(out), "voices")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
