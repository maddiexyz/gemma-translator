"""Download pinned model revisions into OUT and convert Opus-MT to
CTranslate2 int8. Run by setup_models.sh inside a python:3.12 container.

OUT/
  nemotron-int4/   encoder/decoder/joint .onnx + .onnx.data, vocab.txt (+ README, LICENSE, NOTICES, genai_config.json)
  opus-mt-en-fr/   model.bin, shared_vocabulary.json, config.json, source.spm, target.spm
  opus-mt-en-de/   same
  piper-fr/        fr_FR-siwis-medium.onnx + .onnx.json + MODEL_CARD
  piper-de/        de_DE-thorsten-medium.onnx + .onnx.json + MODEL_CARD
  silero-vad/      silero_vad.onnx (shipped in the same Nemotron export repo; used when GATE_MODE=silero)
  manifest.json    source, revision, size and sha256 of every file
Nothing is substituted: any failed download stops the script.
"""

import hashlib
import json
import os
import shutil
import sys

from huggingface_hub import hf_hub_download, snapshot_download

NEMOTRON = ("Garnet-Owl/nemo-voice-typing-asr", "c5d3f9b11ddaf05ccd4b93e376a4f3fe1d414a39",
            ["encoder.onnx", "encoder.onnx.data", "decoder.onnx", "decoder.onnx.data",
             "joint.onnx", "joint.onnx.data", "vocab.txt", "README.md", "LICENSE", "NOTICES",
             "genai_config.json"])
OPUS = {"fr": ("Helsinki-NLP/opus-mt-en-fr", "dd7f6540a7a48a7f4db59e5c0b9c42c8eea67f18"),
        "de": ("Helsinki-NLP/opus-mt-en-de", "6183067f769a302e3861815543b9f312c71b0ca4")}
PIPER_REV = "a71e68ee0ba811eb9dccd018bcc7c824aaf3ac3e"
PIPER = {"fr": os.environ.get("PIPER_FR", "fr/fr_FR/siwis/medium/fr_FR-siwis-medium"),
         "de": os.environ.get("PIPER_DE", "de/de_DE/thorsten/medium/de_DE-thorsten-medium")}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def describe(d):
    return {fn: {"bytes": os.path.getsize(os.path.join(d, fn)), "sha256": sha256(os.path.join(d, fn))}
            for fn in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, fn))}


def main(out):
    os.makedirs(out, exist_ok=True)
    man = {}

    repo, rev, files = NEMOTRON
    d = os.path.join(out, "nemotron-int4")
    os.makedirs(d, exist_ok=True)
    for fn in files:
        print(f"[nemotron] {fn}", flush=True)
        shutil.copy(hf_hub_download(repo, fn, revision=rev), os.path.join(d, fn))
    man["asr"] = {"source": f"https://huggingface.co/{repo}", "revision": rev,
                  "base_model": "https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b",
                  "files": describe(d)}

    print("[silero-vad] silero_vad.onnx", flush=True)
    d = os.path.join(out, "silero-vad")
    os.makedirs(d, exist_ok=True)
    shutil.copy(hf_hub_download(repo, "silero_vad.onnx", revision=rev), os.path.join(d, "silero_vad.onnx"))
    man["vad"] = {"source": f"https://huggingface.co/{repo}", "revision": rev,
                  "model": "Silero VAD v5 interface (input [1,512+64 context], state [2,1,128], sr)",
                  "files": describe(d)}

    import ctranslate2
    for lang, (repo, rev) in OPUS.items():
        print(f"[opus-mt] {repo} -> CTranslate2 int8", flush=True)
        src = f"/tmp/hf-{lang}"
        snapshot_download(repo, revision=rev, local_dir=src,
                          allow_patterns=["*.json", "*.spm", "pytorch_model.bin"])
        d = os.path.join(out, f"opus-mt-en-{lang}")
        ctranslate2.converters.TransformersConverter(src).convert(d, quantization="int8", force=True)
        for fn in ("source.spm", "target.spm"):
            shutil.copy(os.path.join(src, fn), d)
        man[f"mt_{lang}"] = {"source": f"https://huggingface.co/{repo}", "revision": rev,
                             "format": f"CTranslate2 {ctranslate2.__version__}, int8",
                             "files": describe(d)}
        shutil.rmtree(src)

    for lang, stem in PIPER.items():
        print(f"[piper] {stem}", flush=True)
        d = os.path.join(out, f"piper-{lang}")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        for ext in (".onnx", ".onnx.json"):
            shutil.copy(hf_hub_download("rhasspy/piper-voices", stem + ext, revision=PIPER_REV),
                        os.path.join(d, os.path.basename(stem) + ext))
        shutil.copy(hf_hub_download("rhasspy/piper-voices", os.path.dirname(stem) + "/MODEL_CARD",
                                    revision=PIPER_REV), os.path.join(d, "MODEL_CARD"))
        man[f"tts_{lang}"] = {"source": "https://huggingface.co/rhasspy/piper-voices", "revision": PIPER_REV,
                              "voice": os.path.basename(stem), "files": describe(d)}

    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    for k, v in man.items():
        print(f"{k:8} {sum(x['bytes'] for x in v['files'].values())/1e6:8.1f} MB  {v['source']}")


if __name__ == "__main__":
    main(sys.argv[1])
