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
import unicodedata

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
        self.has_context = bool(meta.get("context"))
        self.topk = int(meta.get("topk", 0))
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
        p = self.pos[np.asarray(pos) + self.pos_off]
        return (e + p)[:, None, :]

    def _run(self, x, past, cross, xw=None, attn_bias=None):
        feed = {"x": x, **past, **cross}
        if self.extra_rows:
            feed["xw"] = xw
        if self.has_context:
            if attn_bias is None:
                B, T = x.shape[0], x.shape[1]
                t1 = past["pk0"].shape[2] + T
                attn_bias = np.zeros((B, 1, T, t1), np.float32)
            feed["attn_bias"] = attn_bias
        res = dict(zip(self.out_names, self.s_step.run(self.out_names, feed)))
        newpast = {self.kv_out[k]: v for k, v in res.items() if k in self.kv_out}
        self._last_topk = res.get("topk_ids")
        return res["ids"][:, 0], newpast

    def _encode(self, text):
        src = self.src_ids(text)
        enc_in = (self.emb[np.asarray(src)].astype(np.float32) * self.scale)[None]
        cross1 = dict(zip(self.cnames, self.s_enc.run(None, {"emb": enc_in})))
        xw, extra = None, np.zeros(0, np.int64)
        if self.extra_rows:
            kept = set(self.keep.tolist()) if not hasattr(self, "_keepset") else self._keepset
            self._keepset = kept
            extra = np.asarray(sorted({i for i in src[1:-1] if i not in kept}), np.int64)
            if len(extra) == 0:
                extra = np.asarray([self.eos], np.int64)     # graph needs E >= 1; eos is in the set anyway
            xw = np.ascontiguousarray(self.emb[extra].astype(np.float32).T)
        idmap = np.concatenate([self.keep, extra])
        return src, cross1, xw, idmap

    def _is_special(self, tid):
        if not hasattr(self, "_special"):
            self._special = {i for i, t in enumerate(self.id2tok)
                             if (t.startswith("<") and t.endswith(">"))
                             or re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", t)}
        return tid in self._special

    def _has_content(self, text):
        return any(unicodedata.category(ch)[0] in ("L", "N") for ch in text)

    def _is_valid_start_tok(self, tid):
        """True if tid is neither EOS, special, blank, nor pure punctuation (safe step-0 start)."""
        if tid == self.eos or self._is_special(tid):
            return False
        tok = self.id2tok[tid].lstrip("▁")
        if not tok:
            return False
        return any(unicodedata.category(ch)[0] in ("L", "N", "M") for ch in tok)

    def _strip_mid_punct(self, tok_ids):
        """Strip a trailing hallucinated sentence-ending punctuation token on mid-sentence clauses."""
        if len(tok_ids) <= 1:
            return list(tok_ids)
        tok = self.id2tok[tok_ids[-1]].lstrip("▁")
        if tok and all(ch in ".!?…।॥။།༎۔" for ch in tok):
            return list(tok_ids[:-1])
        return list(tok_ids)

    def translate(self, text, langs=TARGETS, return_stats=False, on_step=None,
                  prev_src=None, prev_tgt=None, ban_eos_step0=True, strip_mid_punct=True):
        langs = list(langs)
        use_ctx = bool(self.has_context and prev_src and prev_tgt)
        if use_ctx:
            ctx_langs = [l for l in langs if prev_tgt.get(l)]
            noc_langs = [l for l in langs if not prev_tgt.get(l)]
            if not ctx_langs:
                use_ctx = False
            elif noc_langs:
                # Rare split: some languages lacked valid context (e.g. loop/cap on prev seg)
                res_c, st_c = self.translate(text, ctx_langs, return_stats=True, on_step=on_step,
                                             prev_src=prev_src, prev_tgt=prev_tgt,
                                             ban_eos_step0=ban_eos_step0, strip_mid_punct=strip_mid_punct)
                res_n, st_n = self.translate(text, noc_langs, return_stats=True, on_step=on_step)
                res = {l: (res_c[l] if l in res_c else res_n[l]) for l in langs}
                st = {
                    "loaded": self.loaded,
                    "wall_s": st_c["wall_s"] + st_n["wall_s"],
                    "enc_s": st_c["enc_s"] + st_n["enc_s"],
                    "prefill_s": st_c.get("prefill_s", 0.0),
                    "prefill_T": st_c.get("prefill_T", 0),
                    "steps": st_c["steps"] + st_n["steps"],
                    "src_tokens": st_c["src_tokens"],
                    "tgt_tokens": {**st_c["tgt_tokens"], **st_n["tgt_tokens"]},
                    "tgt_ids": {**st_c["tgt_ids"], **st_n["tgt_ids"]},
                    "finish_s": {**st_c["finish_s"], **st_n["finish_s"]},
                    "stop": {**st_c["stop"], **st_n["stop"]},
                    "eos_banned": st_c.get("eos_banned", 0),
                    "ctx_fallback": st_c.get("ctx_fallback", 0),
                }
                self.last_stats = st
                return (res, st) if return_stats else res

        t0 = time.perf_counter()
        full_src = f"{prev_src} {text}".strip() if use_ctx else text
        src, cross1, xw, idmap = self._encode(full_src)
        S = len(src)
        S_cur = len(self.src_ids(text)) if use_ctx else S
        t_enc = time.perf_counter()

        L, H, dh = self.L, self.H, self.dh
        B = len(langs)
        caps = [min(self.max_len, int(self.ratio.get(l, self.default_ratio) * S_cur) + 8) for l in langs]
        outs = [[] for _ in range(B)]
        finish, why = [None] * B, [None] * B
        notified = [False] * B
        rows = list(range(B))
        eos_banned = 0
        ctx_fallback = 0
        prefill_s = 0.0
        prefill_T = 0
        steps = 0

        if use_ctx:
            prev_is_sent = bool(re.search(r"[.?!…]+[\"')\]]*$", prev_src.strip()))
            seqs = []
            for l in langs:
                pt = list(prev_tgt[l])
                if strip_mid_punct and not prev_is_sent:
                    pt = self._strip_mid_punct(pt)
                seqs.append([self.start, self.tok2id[l]] + pt)
            T = max(len(s) for s in seqs)
            prefill_T = T
            d = self.emb.shape[1]
            x_pre = np.zeros((B, T, d), np.float32)
            bias_pre = np.broadcast_to(
                np.triu(np.full((T, T), -1e9, np.float32), k=1), (B, 1, T, T)
            ).copy()
            pads = np.zeros(B, np.int64)
            pos = np.zeros(B, np.int64)
            for i, seq in enumerate(seqs):
                li = len(seq)
                pi = T - li
                pads[i] = pi
                pos[i] = li
                x_pre[i, pi:, :] = (self.emb[np.asarray(seq)].astype(np.float32) * self.scale
                                    + self.pos[np.arange(li) + self.pos_off])
                if pi > 0:
                    bias_pre[i, 0, pi:, :pi] = -1e9
            empty_B = np.zeros((B, H, 0, dh), np.float32)
            past = {f"p{kv}{i}": empty_B for i in range(L) for kv in "kv"}
            cross = {k: np.repeat(v, B, axis=0) for k, v in cross1.items()}
            t_p0 = time.perf_counter()
            nxt_k, past = self._run(x_pre, past, cross, xw, attn_bias=bias_pre)
            prefill_s = time.perf_counter() - t_p0
            nxt = idmap[nxt_k].copy()
            if ban_eos_step0 and self._last_topk is not None and self._last_topk.shape[-1] >= 2:
                K = self._last_topk.shape[-1]
                for j in range(B):
                    if not self._is_valid_start_tok(int(nxt[j])):
                        for c in range(1, K):
                            cand = int(idmap[int(self._last_topk[j, 0, c])])
                            if self._is_valid_start_tok(cand):
                                nxt[j] = cand
                                eos_banned += 1
                                break
            steps += 1
            now = time.perf_counter()
            alive = []
            for j, r in enumerate(rows):
                tid = int(nxt[j])
                done = None
                if tid == self.eos:
                    done = "eos"
                else:
                    outs[r].append(tid)
                    if len(outs[r]) >= caps[r]:
                        done = "cap"
                if done:
                    finish[r], why[r] = now - t0, done
                else:
                    alive.append(j)
                if on_step and not done:
                    on_step(langs[r], outs[r], False)
            if len(alive) < len(rows):
                rows = [rows[j] for j in alive]
                if rows:
                    past = {k: v[alive] for k, v in past.items()}
                    cross = {k: v[alive] for k, v in cross.items()}
                    pads = pads[alive]
                    pos = pos[alive]
                    nxt = nxt[alive]
            cur = [int(t) for t in nxt] if rows else []
        else:
            empty = np.zeros((1, H, 0, dh), np.float32)
            past = {f"p{kv}{i}": empty for i in range(L) for kv in "kv"}
            _, past = self._run(self._x([self.start], 0), past, cross1, xw)
            past = {k: np.repeat(v, B, axis=0) for k, v in past.items()}
            cross = {k: np.repeat(v, B, axis=0) for k, v in cross1.items()}
            cur = [self.tok2id[l] for l in langs]
            pads = np.zeros(B, np.int64)
            pos = np.ones(B, np.int64)

        fallback_rows = []
        while rows:
            bias_step = None
            if self.has_context:
                t1 = past["pk0"].shape[2] + 1
                bias_step = np.zeros((len(rows), 1, 1, t1), np.float32)
                if use_ctx:
                    for j in range(len(rows)):
                        if pads[j] > 0:
                            bias_step[j, 0, 0, :pads[j]] = -1e9
            nxt_k, past = self._run(self._x(cur, pos), past, cross, xw, attn_bias=bias_step)
            nxt = idmap[nxt_k]
            if self.collector is not None and self._last_topk is not None:
                for j, r in enumerate(rows):
                    self.collector.setdefault(langs[r], {})
                    c = self.collector[langs[r]]
                    for t in idmap[self._last_topk[j, 0]].tolist():
                        c[t] = c.get(t, 0) + 1
            steps += 1
            pos = pos + 1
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
                    if use_ctx and not self._has_content(self.detok(outs[r])):
                        fallback_rows.append(r)
                    else:
                        finish[r], why[r] = now - t0, done
                        notified[r] = True
                        if on_step:
                            on_step(langs[r], outs[r], True)
                else:
                    alive.append(j)
                    if on_step:
                        on_step(langs[r], outs[r], False)
            if len(alive) < len(rows):
                rows = [rows[j] for j in alive]
                if not rows:
                    break
                past = {k: v[alive] for k, v in past.items()}
                cross = {k: v[alive] for k, v in cross.items()}
                pads = pads[alive]
                pos = pos[alive]
                nxt = nxt[alive]
            cur = [int(t) for t in nxt]

        if use_ctx:
            for r in range(B):
                if not notified[r] and r not in fallback_rows:
                    if not self._has_content(self.detok(outs[r])):
                        fallback_rows.append(r)
                    else:
                        notified[r] = True
                        if on_step:
                            on_step(langs[r], outs[r], True)
            if fallback_rows:
                ctx_fallback = len(fallback_rows)
                fb_langs = [langs[r] for r in fallback_rows]
                _, fb_st = self.translate(text, fb_langs, return_stats=True, on_step=on_step)
                now = time.perf_counter()
                for r in fallback_rows:
                    l = langs[r]
                    outs[r] = fb_st["tgt_ids"][l]
                    finish[r] = now - t0
                    why[r] = "ctx_fb:" + str(fb_st["stop"][l])
                    notified[r] = True

        now = time.perf_counter()
        result = {l: self.detok(outs[i]) for i, l in enumerate(langs)}
        self.last_stats = {"loaded": self.loaded, "wall_s": now - t0, "enc_s": t_enc - t0,
                           "prefill_s": prefill_s, "prefill_T": prefill_T, "steps": steps,
                           "src_tokens": S,
                           "tgt_tokens": {l: len(outs[i]) for i, l in enumerate(langs)},
                           "tgt_ids": {l: list(outs[i]) for i, l in enumerate(langs)},
                           "finish_s": {l: finish[i] for i, l in enumerate(langs)},
                           "stop": {l: why[i] for i, l in enumerate(langs)},
                           "eos_banned": eos_banned, "ctx_fallback": ctx_fallback}
        return (result, self.last_stats) if return_stats else result

    def translate_many(self, texts, lang, batch_size=None):
        return [self.translate(t, [lang])[lang] for t in texts]
