"""Fetch evaluation data into /data/eval (docker volume edge-s2st).

FLORES-200 (CC-BY-SA 4.0): the public NLLB tarball, dev + devtest for all 200 languages.
FLEURS en_us test (CC-BY 4.0): English read speech of FLORES sentences, used for
speech-in -> translation-out scoring against the FLORES references of the ten targets.

Every file's sha256 is written to /data/eval/manifest.json.
"""
import hashlib
import json
import os
import re
import tarfile
import unicodedata
import urllib.request

from huggingface_hub import hf_hub_download

EVAL = "/data/eval"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
LANGS = ["eng_Latn", "npi_Deva", "dzo_Tibt", "urd_Arab", "afr_Latn", "swh_Latn",
         "fra_Latn", "zsm_Latn", "mya_Mymr", "sin_Sinh", "vie_Latn"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def main():
    os.makedirs(EVAL, exist_ok=True)
    man = {}
    # FLORES-200
    tgz = os.path.join(EVAL, "flores200_dataset.tar.gz")
    if not os.path.exists(tgz):
        print("downloading", FLORES_URL, flush=True)
        urllib.request.urlretrieve(FLORES_URL, tgz)
    man["flores200_dataset.tar.gz"] = {"url": FLORES_URL, "sha256": sha256(tgz)}
    fl = os.path.join(EVAL, "flores200")
    os.makedirs(fl, exist_ok=True)
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            base = os.path.basename(m.name)
            for split in ("dev", "devtest"):
                for lang in LANGS:
                    if base == f"{lang}.{split}":
                        m.name = f"{split}/{base}"
                        t.extract(m, fl)
    for split in ("dev", "devtest"):
        for lang in LANGS:
            p = os.path.join(fl, split, f"{lang}.{split}")
            n = sum(1 for _ in open(p, encoding="utf-8"))
            man[f"flores200/{split}/{lang}"] = {"lines": n, "sha256": sha256(p)}
    print("FLORES ok", flush=True)

    # FLEURS en_us test
    fd = os.path.join(EVAL, "fleurs_en_us")
    os.makedirs(fd, exist_ok=True)
    tsv = hf_hub_download("google/fleurs", "data/en_us/test.tsv", repo_type="dataset")
    tar = hf_hub_download("google/fleurs", "data/en_us/audio/test.tar.gz", repo_type="dataset")
    man["fleurs/en_us/test.tsv"] = {"sha256": sha256(tsv)}
    man["fleurs/en_us/audio/test.tar.gz"] = {"sha256": sha256(tar)}
    with tarfile.open(tar) as t:
        for m in t.getmembers():
            if m.isfile() and m.name.endswith(".wav"):
                m.name = os.path.basename(m.name)
                t.extract(m, os.path.join(fd, "wav"))
    # map FLEURS utterances to FLORES sentence indices by normalized English text
    flores_en = {}
    for split in ("dev", "devtest"):
        for i, line in enumerate(open(os.path.join(fl, split, f"eng_Latn.{split}"), encoding="utf-8")):
            flores_en.setdefault(norm(line), (split, i))
    rows, unmatched = [], 0
    for line in open(tsv, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        fid, fname, raw = parts[0], parts[1], parts[2]
        nsamp = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else None
        key = flores_en.get(norm(raw))
        if key is None:
            unmatched += 1
            continue
        rows.append({"fleurs_id": fid, "wav": fname, "text": raw, "num_samples": nsamp,
                     "flores_split": key[0], "flores_idx": key[1]})
    with open(os.path.join(fd, "index.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man["fleurs_en_us_index"] = {"matched": len(rows), "unmatched": unmatched,
                                 "unique_sentences": len({(r['flores_split'], r['flores_idx']) for r in rows})}
    print("FLEURS ok", man["fleurs_en_us_index"], flush=True)
    with open(os.path.join(EVAL, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)


if __name__ == "__main__":
    main()
