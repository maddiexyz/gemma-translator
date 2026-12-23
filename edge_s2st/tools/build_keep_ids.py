"""Build the trimmed OUTPUT vocabulary (keep_ids.json) for NLLB multi-target decoding.

Kept = special tokens + the 11 language tokens
     + every token NLLB-600M (int8, greedy; engine below) generates when translating a held-out English
       corpus into each target (WikiText-103 validation sentences + FLORES *dev* sentences that
       are not FLEURS test sentences)
     + every token of the FLORES dev references of those same sentences
     + single-character pieces (with and without the word-boundary mark) of every script the
       11 languages use, so any word stays spellable.
Never used: FLORES devtest (quality evaluation) and any FLEURS test sentence (end-to-end eval).

usage: python build_keep_ids.py HF_DIR ORT2_DIR OUT_JSON [--n_wiki 1500] [--workers 4] [--threads 3]
(generation uses the ONNX Runtime engine NLLBMultiORT2 int8, the same family as the hub's
NLLBMultiORT3, with the loop guard: all 10 targets per call)
"""
import argparse
import json
import os
import random
import re
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from s2st.mt_nllb_ort2 import TARGETS  # noqa: E402

FLORES = "/data/eval/flores200"
FLEURS_IDX = "/data/eval/fleurs_en_us/index.jsonl"
SCRIPTS = [(0x0020, 0x024F), (0x1E00, 0x1EFF), (0x0300, 0x036F),   # Latin + Vietnamese
           (0x0900, 0x097F), (0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF),
           (0xFE70, 0xFEFF), (0x1000, 0x109F), (0xAA60, 0xAA7F), (0x0D80, 0x0DFF),
           (0x0F00, 0x0FFF), (0x2000, 0x206F), (0x20A0, 0x20CF)]


def wiki_sentences(n, seed=0):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
                        repo_type="dataset")
    sents = []
    for line in pd.read_parquet(p)["text"]:
        line = line.strip()
        if not line or line.startswith("="):
            continue
        line = re.sub(r" @(.)@ ", r"\1", line)            # wikitext tokenization artefacts
        line = re.sub(r"\s+([.,;:!?)])", r"\1", line).replace("( ", "(")
        for s in re.split(r"(?<=[.!?])\s+", line):
            if 6 <= len(s.split()) <= 40:
                sents.append(s)
    random.Random(seed).shuffle(sents)
    return sents[:n], p


def _gen(args):
    shard, model_dir, threads = args
    from s2st.mt_nllb_ort2 import NLLBMultiORT2
    eng = NLLBMultiORT2(model_dir, threads=threads, variant=".int8", spin=False)
    return [(i, eng.translate(s, TARGETS)) for i, s in shard]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("ort2_dir")
    ap.add_argument("out")
    ap.add_argument("--n_wiki", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hf_dir)
    V = len(tok)
    fleurs = set()
    for line in open(FLEURS_IDX, encoding="utf-8"):
        r = json.loads(line)
        fleurs.add((r["flores_split"], r["flores_idx"]))
    dev_en = [l.rstrip("\n") for l in open(f"{FLORES}/dev/eng_Latn.dev", encoding="utf-8")]
    dev_ok = [i for i in range(len(dev_en)) if ("dev", i) not in fleurs]
    wiki, wiki_src = wiki_sentences(a.n_wiki)
    english = [dev_en[i] for i in dev_ok] + wiki
    keep = set(tok.all_special_ids)
    for l in TARGETS + ["eng_Latn"]:
        keep.add(tok.convert_tokens_to_ids(l))
    import multiprocessing as mp
    items = list(enumerate(english))
    with mp.get_context("spawn").Pool(a.workers) as pool:
        gen = sum(pool.map(_gen, [(items[k::a.workers], a.ort2_dir, a.threads) for k in range(a.workers)]), [])
    gen.sort(key=lambda x: x[0])
    stats = {"english_sentences": len(english), "flores_dev_used": len(dev_ok),
             "flores_dev_excluded_fleurs": len(dev_en) - len(dev_ok), "wiki_source": wiki_src,
             "per_lang": {}}
    vocab = tok.get_vocab()
    for lang in TARGETS:
        hyps = [g[1][lang] for g in gen]
        refs = [l.rstrip("\n") for l in open(f"{FLORES}/dev/{lang}.dev", encoding="utf-8")]
        refs = [refs[i] for i in dev_ok]
        before = len(keep)
        lang_ids = set()
        for t in hyps + refs:
            lang_ids.update(tok(t, add_special_tokens=False)["input_ids"])
        keep |= lang_ids
        stats["per_lang"][lang] = {"distinct_tokens": len(lang_ids), "new_in_union": len(keep) - before}
        print(lang, stats["per_lang"][lang], flush=True)
    # spellability net: single characters of all scripts, with and without the boundary mark
    chars = 0
    for lo, hi in SCRIPTS:
        for cp in range(lo, hi + 1):
            ch = chr(cp)
            if unicodedata.category(ch).startswith("C"):
                continue
            for piece in (ch, "▁" + ch):
                if piece in vocab:
                    keep.add(vocab[piece])
                    chars += 1
    stats["char_pieces_added"] = chars
    keep = sorted(i for i in keep if i < V)
    stats["kept"] = len(keep)
    stats["full_vocab"] = V
    json.dump(keep, open(a.out, "w"))
    json.dump(stats, open(a.out.replace(".json", ".stats.json"), "w"), indent=1)
    print("kept", len(keep), "of", V)


if __name__ == "__main__":
    main()
