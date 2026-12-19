"""NLLB-200 shared-encoder multi-target greedy decoder, ONNX Runtime, export format v2.

Per segment: encode once (encoder + all cross-attention K/V in one graph), compute the
decoder-start step once and tile it to N rows, then decode the N target languages as one
batch. Each step is ONE session call that returns argmax ids over the kept vocabulary, so no
logits cross into Python. A row leaves the batch when it emits </s>, hits its length cap, or
starts looping (repetition guard).

Runtime deps: onnxruntime, numpy, sentencepiece.
"""
import json
import re
import os
import time

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

TARGETS = ["npi_Deva", "dzo_Tibt", "urd_Arab", "afr_Latn", "swh_Latn",
           "fra_Latn", "zsm_Latn", "mya_Mymr", "sin_Sinh", "vie_Latn"]
SRC_LANG = "eng_Latn"


def loop_cut(out, kmax=8, reps=3):
    """If the tail of `out` is the same k-gram repeated `reps` times (k<=kmax), return the
    length to truncate to (keeping one copy), else None."""
    n = len(out)
    for k in range(1, kmax + 1):
        if n < reps * k:
            break
        tail = out[n - k:]
        if all(out[n - (r + 1) * k:n - r * k] == tail for r in range(1, reps)):
            return n - (reps - 1) * k
    return None


class NLLBMultiORT2:
    def __init__(self, model_dir, threads=4, variant=".int8", spin=True, max_ratio=None,
                 default_ratio=4.0, max_len=256, loop_guard=True, affinity=None):
        meta = json.load(open(os.path.join(model_dir, "meta.json")))
        assert meta.get("format") == 2, "needs an export_nllb_onnx_v2.py export"
        self.L, self.H, self.dh = meta["L"], meta["H"], meta["dh"]
        self.eos, self.start = meta["eos"], meta["decoder_start"]
        self.scale = np.float32(meta["embed_scale"])
        self.emb = np.load(os.path.join(model_dir, "embed_f16.npy"), mmap_mode="r")
        self.keep = np.asarray(json.load(open(os.path.join(model_dir, "keep_ids.json"))), np.int64)
        self.id2tok = json.load(open(os.path.join(model_dir, "vocab.json"), encoding="utf-8"))
        self.tok2id = {t: i for i, t in enumerate(self.id2tok)}
        self.unk = self.tok2id.get("<unk>", 3)
        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(model_dir, "sentencepiece.bpe.model"))
        rp = os.path.join(model_dir, "len_ratio.json")
        self.ratio = max_ratio or (json.load(open(rp)) if os.path.exists(rp) else {})
        self.default_ratio, self.max_len, self.loop_guard = default_ratio, max_len, loop_guard
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
        if affinity:   # e.g. "1;2;3" pins the pool's worker threads (Linux CPU ids, 1-based? see ORT docs)
            so.add_session_config_entry("session.intra_op_thread_affinities", affinity)

        def sess(n):
            p = os.path.join(model_dir, f"{n}{variant}.onnx")
            return ort.InferenceSession(p if os.path.exists(p) else os.path.join(model_dir, f"{n}.onnx"),
                                        so, providers=["CPUExecutionProvider"])
        self.s_enc, self.s_step = sess("encode"), sess("step")
        self.pk_names = [f"pk{i}" for i in range(self.L)]
        self.pv_names = [f"pv{i}" for i in range(self.L)]
        self.ck_names = [f"ck{i}" for i in range(self.L)]
        self.cv_names = [f"cv{i}" for i in range(self.L)]
        self.out_names = ["ids", "best"] + [f"nk{i}" for i in range(self.L)] + [f"nv{i}" for i in range(self.L)]
        self.last_stats = {}

    def src_ids(self, text):
        return ([self.tok2id[SRC_LANG]] + [self.tok2id.get(p, self.unk)
                for p in self.sp.encode(text, out_type=str)] + [self.eos])

    def detok(self, ids):
        # special ids (<unk>, language codes, <mask>, ...) are dropped: SentencePiece would
        # render <unk> as " ⁇ " on listeners' screens (NLLB emits it for characters missing
        # from its vocabulary, e.g. some Sinhala independent vowels)
        if not hasattr(self, "_special"):
            self._special = {i for i, t in enumerate(self.id2tok)
                             if (t.startswith("<") and t.endswith(">"))
                             or re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", t)}
        return self.sp.decode_pieces([self.id2tok[i] for i in ids if i not in self._special])

    def _embed(self, ids):
        return self.emb[np.asarray(ids)].astype(np.float32) * self.scale

    def translate(self, text, langs=TARGETS, return_stats=False, on_step=None):
        """on_step(lang, token_ids_so_far, finished) is called after every step for every
        language still decoding (progressive captions)."""
        t0 = time.perf_counter()
        src = self.src_ids(text)
        S = len(src)
        cross = self.s_enc.run(None, {"emb": self._embed(src)[None]})
        cfeed = dict(zip(self.ck_names + self.cv_names, cross))
        t_enc = time.perf_counter()
        L, H, dh = self.L, self.H, self.dh
        feed = {"x": self._embed([self.start])[None], "pos0": np.array(0, np.int64), **cfeed}
        empty = np.zeros((1, H, 0, dh), np.float32)
        for n in self.pk_names + self.pv_names:
            feed[n] = empty
        res = self.s_step.run(self.out_names, feed)
        B = len(langs)
        past = [np.repeat(a, B, axis=0) for a in res[2:]]
        cur = [self.tok2id[l] for l in langs]
        rows = list(range(B))
        outs = [[] for _ in range(B)]
        caps = [min(self.max_len, int(self.ratio.get(l, self.default_ratio) * S) + 8) for l in langs]
        finish = [None] * B
        why = [None] * B
        pos, steps = 1, 0
        while rows:
            feed = {"x": self._embed(cur)[:, None, :], "pos0": np.array(pos, np.int64), **cfeed}
            feed.update(zip(self.pk_names + self.pv_names, past))
            res = self.s_step.run(self.out_names, feed)
            nxt = self.keep[res[0][:, 0]]
            past = res[2:]
            steps += 1
            pos += 1
            alive = []
            now = time.perf_counter()
            for j, r in enumerate(rows):
                tid = int(nxt[j])
                done = None
                if tid == self.eos:
                    done = "eos"
                else:
                    outs[r].append(tid)
                    if self.loop_guard:
                        cut = loop_cut(outs[r])
                        if cut is not None:
                            del outs[r][cut:]
                            done = "loop"
                    if done is None and len(outs[r]) >= caps[r]:
                        done = "cap"
                if done:
                    finish[r], why[r] = now - t0, done
                else:
                    alive.append(j)
                if on_step:
                    on_step(langs[r], outs[r], bool(done))
            if len(alive) < len(rows):
                rows = [rows[j] for j in alive]
                if not rows:
                    break
                past = [p[alive] for p in past]
                nxt = nxt[alive]
            cur = [int(t) for t in nxt]
        now = time.perf_counter()
        result = {l: self.detok(outs[i]) for i, l in enumerate(langs)}
        self.last_stats = {"wall_s": now - t0, "enc_s": t_enc - t0, "steps": steps, "src_tokens": S,
                           "tgt_tokens": {l: len(outs[i]) for i, l in enumerate(langs)},
                           "finish_s": {l: finish[i] for i, l in enumerate(langs)},
                           "stop": {l: why[i] for i, l in enumerate(langs)}}
        return (result, self.last_stats) if return_stats else result

    def translate_many(self, texts, lang, batch_size=None):
        return [self.translate(t, [lang])[lang] for t in texts]
