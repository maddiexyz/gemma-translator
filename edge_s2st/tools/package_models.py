"""Collect the model files of the earlier single-box device (s2st.device; see HISTORY.md)
into one tarball: ASR, MT, VAD and every voice (no torch / transformers / export tools are needed
on the board). In the hub-and-node design the hub needs only nllb/, asr/ and vad/, and each node
only its language's tts/<lang>/ folder. Split hub and node packaging is not implemented yet.

    python tools/package_models.py --mt /data/models/nllb600m-v3k3x --mt_variant .int8 \
        --asr nemotron-560 --out /data/dist/s2st-models.tar      (all voices under /data/models/tts)

Layout inside the tar (extract to /data/models on the board). NLLB lands in nllb/, so set mt_dir to
/data/models/nllb in deploy/pi/pi5_config.json, which defaults to /data/models/nllb600m-v3k3x:
  nllb/       encode<v>.onnx(+.data) step<v>.onnx(+.data) embed_f16.npy pos_f32.npy keep_ids.json
              vocab.json sentencepiece.bpe.model meta.json
  asr/<dir>/  the sherpa-onnx export of the chosen model (MODELS[name]["dir"])
  tts/<lang>/ the voices named by s2st.tts PRIMARY / FAST tables (whole per-language folders)
  vad/silero_vad.onnx
  MANIFEST.json  sha256 + size of every file, source dirs, and the licence notes
Licences travel with the files: NLLB-200 and MMS-TTS are CC-BY-NC-4.0 (non-commercial).
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt", required=True)
    ap.add_argument("--mt_variant", default=".int8")
    ap.add_argument("--asr", default="nemotron-560")
    ap.add_argument("--tts_root", default="/data/models/tts")
    ap.add_argument("--asr_root", default="/data/models/asr")
    ap.add_argument("--vad", default="/data/models/vad/silero_vad.onnx")
    ap.add_argument("--out", default="/data/dist/s2st-models.tar")
    a = ap.parse_args()
    from s2st.asr import MODELS
    files = []                                   # (src, arcname)
    v = a.mt_variant
    for f in (f"encode{v}.onnx", f"encode{v}.onnx.data", f"step{v}.onnx", f"step{v}.onnx.data",
              "embed_f16.npy", "pos_f32.npy", "keep_ids.json", "vocab.json", "sentencepiece.bpe.model",
              "meta.json", "len_ratio.json"):
        p = os.path.join(a.mt, f)
        if os.path.exists(p):
            files.append((p, f"nllb/{f}"))
    d = os.path.join(a.asr_root, MODELS[a.asr]["dir"])
    for root, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(root, f)
            files.append((p, "asr/" + os.path.relpath(p, a.asr_root).replace(os.sep, "/")))
    for root, _, fs in os.walk(a.tts_root):
        for f in fs:
            p = os.path.join(root, f)
            files.append((p, "tts/" + os.path.relpath(p, a.tts_root).replace(os.sep, "/")))
    files.append((a.vad, "vad/silero_vad.onnx"))
    man = {"mt": a.mt, "mt_variant": v, "asr": a.asr, "files": {},
           "licences": {"nllb": "CC-BY-NC-4.0 (facebook/nllb-200-distilled-600M): non-commercial",
                        "mms_tts": "CC-BY-NC-4.0 (facebook/mms-tts-*): non-commercial",
                        "piper": "per voice MODEL_CARD (see tts/MANIFEST.json)",
                        "nemotron": "NVIDIA Open Model License",
                        "silero_vad": "MIT"}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with tarfile.open(a.out, "w") as t:
        for p, arc in files:
            man["files"][arc] = {"bytes": os.path.getsize(p), "sha256": sha(p)}
            t.add(p, arcname=arc)
        mp = a.out + ".manifest.json"
        json.dump(man, open(mp, "w"), indent=1)
        t.add(mp, arcname="MANIFEST.json")
    tot = sum(x["bytes"] for x in man["files"].values())
    print(f"wrote {a.out}: {len(files)} files, {tot/1e9:.2f} GB")


if __name__ == "__main__":
    main()
