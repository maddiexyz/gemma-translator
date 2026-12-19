"""Download NLLB-200 checkpoints into the HF cache (/data/hf) and convert them to
CTranslate2 int8 under /data/models. Records the exact HF revision of every model.

usage: python fetch_nllb.py [600M] [1.3B]
"""
import json
import os
import subprocess
import sys

from huggingface_hub import snapshot_download

MODELS = {"600M": "facebook/nllb-200-distilled-600M", "1.3B": "facebook/nllb-200-distilled-1.3B"}
OUT = "/data/models"


def main():
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1:] or ["600M"]
    man_p = os.path.join(OUT, "nllb_manifest.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else {}
    for k in which:
        repo = MODELS[k]
        path = snapshot_download(repo, allow_patterns=["*.json", "*.model", "*.bin", "*.safetensors", "*.txt"])
        rev = os.path.basename(path)
        out = os.path.join(OUT, f"nllb{k.lower().replace('.', '')}-ct2-int8")
        if not os.path.exists(os.path.join(out, "model.bin")):
            subprocess.run(["ct2-transformers-converter", "--model", path, "--quantization", "int8",
                            "--output_dir", out, "--copy_files", "tokenizer.json", "sentencepiece.bpe.model",
                            "special_tokens_map.json", "tokenizer_config.json"], check=True)
        man[k] = {"repo": repo, "revision": rev, "hf_path": path, "ct2_int8": out}
        print(k, man[k], flush=True)
    json.dump(man, open(man_p, "w"), indent=1)


if __name__ == "__main__":
    main()
