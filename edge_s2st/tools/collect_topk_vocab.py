"""Grow the trimmed output vocabulary from the FULL model's near-misses.

The first kept set used only argmax outputs (what the model chose); FLORES devtest showed the
remaining loss comes from cognates/rare words the model chooses in other contexts. Here the
full-vocabulary model decodes a held-out English sample and records the top-K candidate tokens at
every step for every language (TopK output of a --topk step graph). Tokens are ranked by how
often they appear as candidates; new kept sets = old set + candidates seen >= threshold.
Held out: FLORES devtest and every FLEURS test sentence (as in build_keep_ids.py).

usage: python collect_topk_vocab.py TOPK_MODEL_DIR OLD_KEEP_JSON OUT_PREFIX [--n_wiki 3000]
       [--seed 1] [--workers 4] [--threads 2]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.build_keep_ids import wiki_sentences  # noqa: E402

FLORES = "/data/eval/flores200"
FLEURS_IDX = "/data/eval/fleurs_en_us/index.jsonl"


def work(args):
    shard, model_dir, threads = args
    from s2st.mt_nllb_ort3 import TARGETS, NLLBMultiORT3
    eng = NLLBMultiORT3(model_dir, threads=threads, variant=".int8", spin=False)
    eng.collector = {}
    for s in shard:
        eng.translate(s, TARGETS)
    return eng.collector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("old_keep")
    ap.add_argument("out_prefix")
    ap.add_argument("--n_wiki", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    fleurs = {(json.loads(l)["flores_split"], json.loads(l)["flores_idx"]) for l in open(FLEURS_IDX)}
    dev = [l.rstrip("\n") for l in open(f"{FLORES}/dev/eng_Latn.dev", encoding="utf-8")]
    dev_ok = [s for i, s in enumerate(dev) if ("dev", i) not in fleurs]
    wiki, src = wiki_sentences(a.n_wiki, seed=a.seed)
    english = dev_ok + wiki
    shards = [english[k::a.workers] for k in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        parts = pool.map(work, [(sh, a.model_dir, a.threads) for sh in shards])
    counts = {}
    for p in parts:
        for lang, c in p.items():
            d = counts.setdefault(lang, {})
            for t, n in c.items():
                d[t] = d.get(t, 0) + n
    old = set(json.load(open(a.old_keep)))
    total = {}
    for lang, c in counts.items():
        for t, n in c.items():
            total[int(t)] = total.get(int(t), 0) + n
    json.dump({"english_sentences": len(english), "wiki_source": src, "seed": a.seed,
               "per_lang_distinct": {l: len(c) for l, c in counts.items()},
               "counts": {l: {str(t): n for t, n in c.items()} for l, c in counts.items()}},
              open(a.out_prefix + "_counts.json", "w"))
    sizes = {}
    for thr in (1, 2, 3, 5):
        keep = sorted(old | {t for t, n in total.items() if n >= thr})
        json.dump(keep, open(f"{a.out_prefix}_min{thr}.json", "w"))
        sizes[thr] = len(keep)
    print(json.dumps({"english": len(english), "old": len(old), "candidates": len(total),
                      "kept_by_min_count": sizes}, indent=1))


if __name__ == "__main__":
    main()
