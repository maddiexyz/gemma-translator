"""NLLB-200 multi-target greedy decoder on ONNX Runtime, step-graph format 3 (fused
MultiHeadAttention, fused QKV; built by tools/build_nllb_step_v3.py).

Same algorithm as mt_nllb_ort2 (encode once, start step once, N languages in one batch, rows
leave on </s> / loop / cap); differences: positions are added here, cross-attention K/V are
tiled to the batch once per segment (and sliced when rows leave), KV tensors go by name.
"""
import json
import re
import os
import time

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

from s2st.mt_nllb_ort2 import SRC_LANG, TARGETS, loop_cut  # noqa: F401


class NLLBMultiORT3:
    def __init__(self, model_dir, threads=4, variant=".int8", spin=True, max_ratio=None,
                 default_ratio=4.0, max_len=256, loop_guard=True, enc_variant=None):
        meta = json.load(open(os.path.join(model_dir, "meta.json")))
        assert meta.get("format") == 3, "needs a build_nllb_step_v3.py directory"
        self.L, self.H, self.dh = meta["L"], meta["H"], meta["dh"]
        self.eos, self.start = meta["eos"], meta["decoder_start"]
        self.scale = np.float32(meta["embed_scale"])
        self.pos_off = meta["pos_offset"]
        self.extra_rows = bool(meta.get("extra_rows"))
        self.kept = meta.get("kept")
        self.emb = np.load(os.path.join(model_dir, "embed_f16.npy"), mmap_mode="r")
        self.pos = np.load(os.path.join(model_dir, "pos_f32.npy"))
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

        self.loaded = {}

        def sess(n, v):
            p = os.path.join(model_dir, f"{n}{v}.onnx")
            if not os.path.exists(p):       # never fall back silently to another precision
                raise FileNotFoundError(f"{p} missing (requested variant {v!r})")
            self.loaded[n] = p
            return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        self.s_enc = sess("encode", enc_variant if enc_variant is not None else ".int8")
        self.s_step = sess("step", variant)
        self.out_names = [o.name for o in self.s_step.get_outputs()]
        L = self.L
        self.kv_out = {f"nk{i}": f"pk{i}" for i in range(L)}
        self.kv_out.update({f"nv{i}": f"pv{i}" for i in range(L)})
        self.cnames = [f"ck{i}" for i in range(L)] + [f"cv{i}" for i in range(L)]
        self.last_stats = {}
        self.collector = None         # {lang: Counter} filled from a topk_ids output, if present
        self._last_topk = None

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

    def _x(self, ids, pos):
        e = self.emb[np.asarray(ids)].astype(np.float32) * self.scale
        return (e + self.pos[pos + self.pos_off])[:, None, :]

    def _run(self, x, past, cross, xw=None):
        feed = {"x": x, **past, **cross}
        if self.extra_rows:
            feed["xw"] = xw
        res = dict(zip(self.out_names, self.s_step.run(self.out_names, feed)))
        newpast = {self.kv_out[k]: v for k, v in res.items() if k in self.kv_out}
        self._last_topk = res.get("topk_ids")
        return res["ids"][:, 0], newpast

    def translate(self, text, langs=TARGETS, return_stats=False, on_step=None):
        t0 = time.perf_counter()
        src = self.src_ids(text)
        S = len(src)
        enc_in = (self.emb[np.asarray(src)].astype(np.float32) * self.scale)[None]
        cross1 = dict(zip(self.cnames, self.s_enc.run(None, {"emb": enc_in})))
        t_enc = time.perf_counter()
        # dynamic shortlist: the source's own tokens that the static set lacks become extra
        # output rows for this segment (tied embeddings: output row = input embedding row)
        xw, extra = None, np.zeros(0, np.int64)
        if self.extra_rows:
            kept = set(self.keep.tolist()) if not hasattr(self, "_keepset") else self._keepset
            self._keepset = kept
            extra = np.asarray(sorted({i for i in src[1:-1] if i not in kept}), np.int64)
            if len(extra) == 0:
                extra = np.asarray([self.eos], np.int64)     # graph needs E >= 1; eos is in the set anyway
            xw = np.ascontiguousarray(self.emb[extra].astype(np.float32).T)
        idmap = np.concatenate([self.keep, extra])
        L, H, dh = self.L, self.H, self.dh
        empty = np.zeros((1, H, 0, dh), np.float32)
        past = {f"p{kv}{i}": empty for i in range(L) for kv in "kv"}
        _, past = self._run(self._x([self.start], 0), past, cross1, xw)
        B = len(langs)
        past = {k: np.repeat(v, B, axis=0) for k, v in past.items()}
        cross = {k: np.repeat(v, B, axis=0) for k, v in cross1.items()}
        cur = [self.tok2id[l] for l in langs]
        rows = list(range(B))
        outs = [[] for _ in range(B)]
        caps = [min(self.max_len, int(self.ratio.get(l, self.default_ratio) * S) + 8) for l in langs]
        finish, why = [None] * B, [None] * B
        pos, steps = 1, 0
        while rows:
            nxt_k, past = self._run(self._x(cur, pos), past, cross, xw)
            nxt = idmap[nxt_k]
            if self.collector is not None and self._last_topk is not None:
                for j, r in enumerate(rows):
                    self.collector.setdefault(langs[r], {})
                    c = self.collector[langs[r]]
                    for t in idmap[self._last_topk[j, 0]].tolist():
                        c[t] = c.get(t, 0) + 1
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
                past = {k: v[alive] for k, v in past.items()}
                cross = {k: v[alive] for k, v in cross.items()}
                nxt = nxt[alive]
            cur = [int(t) for t in nxt]
        now = time.perf_counter()
        result = {l: self.detok(outs[i]) for i, l in enumerate(langs)}
        self.last_stats = {"loaded": self.loaded, "wall_s": now - t0, "enc_s": t_enc - t0, "steps": steps, "src_tokens": S,
                           "tgt_tokens": {l: len(outs[i]) for i, l in enumerate(langs)},
                           "finish_s": {l: finish[i] for i, l in enumerate(langs)},
                           "stop": {l: why[i] for i, l in enumerate(langs)}}
        return (result, self.last_stats) if return_stats else result

    def translate_many(self, texts, lang, batch_size=None):
        return [self.translate(t, [lang])[lang] for t in texts]
