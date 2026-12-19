"""NLLB-200 export v2: fewer, larger ops per decode step (per-op overhead dominated v1).

Changes versus export_nllb_onnx.py (v1), each aimed at a measured cost:
  * per-layer KV inputs/outputs (pk0..pk11, pv0..pv11): no Split of a stacked cache and no
    re-stacking each step (v1: Split + Concat ~10 ms/step on the proxy)
  * the output projection and ArgMax live inside the decoder graph: the step returns int64 ids
    (and the max logit) instead of copying B x V float logits to Python every step
  * the encoder and the cross-attention K/V projection are one graph ("encode")
  * a single decoder session -> a single intra-op thread pool, so thread spinning cannot fight
    a second pool (v1 had dec + head pools spinning together)

Graphs:
  encode.onnx  emb[1,S,d]  -> ck0..ck{L-1}[1,H,S,dh], cv0..cv{L-1}[1,H,S,dh]
  step.onnx    x[B,T,d], pos0, pk0..,pv0..[B,H,t,dh], ck0..,cv0..[1,H,S,dh]
               -> ids[B,T] (argmax over the kept vocabulary, as kept-index), best[B,T],
                  nk0..,nv0..[B,H,t+T,dh]
usage: python export_nllb_onnx_v2.py HF_DIR OUT_DIR [--keep KEEP_IDS_JSON]
"""
import argparse
import json
import math
import os
import shutil

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class Encode(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.enc = m.model.encoder
        self.layers = m.model.decoder.layers
        c = m.config
        self.H, self.dh = c.decoder_attention_heads, c.d_model // c.decoder_attention_heads

    def forward(self, emb):
        S = emb.shape[1]
        mask = torch.ones(emb.shape[:2], dtype=torch.int64)
        h = self.enc(inputs_embeds=emb, attention_mask=mask).last_hidden_state
        out = []
        for layer in self.layers:
            a = layer.encoder_attn
            out.append(a.k_proj(h).view(1, S, self.H, self.dh).transpose(1, 2))
        for layer in self.layers:
            a = layer.encoder_attn
            out.append(a.v_proj(h).view(1, S, self.H, self.dh).transpose(1, 2))
        return tuple(out)


class Step(nn.Module):
    def __init__(self, m, keep):
        super().__init__()
        d = m.model.decoder
        c = m.config
        self.pos = d.embed_positions
        self.pad = c.pad_token_id
        self.layers = d.layers
        self.ln = d.layer_norm
        self.L = len(d.layers)
        self.H, self.dh = c.decoder_attention_heads, c.d_model // c.decoder_attention_heads
        self.scaling = self.dh ** -0.5
        W = m.get_output_embeddings().weight.detach()[torch.tensor(keep)]
        self.head = nn.Linear(W.shape[1], W.shape[0], bias=False)
        self.head.weight.data.copy_(W)

    def forward(self, x, pos0, *kv):
        L = self.L
        pk, pv, ck, cv = kv[:L], kv[L:2 * L], kv[2 * L:3 * L], kv[3 * L:]
        B, T = x.shape[0], x.shape[1]
        pidx = torch.arange(T, dtype=torch.int64) + pos0 + self.pad + 1
        x = x + self.pos.weights.index_select(0, pidx).unsqueeze(0).to(x.dtype)
        t = pk[0].shape[2]
        i = torch.arange(T).unsqueeze(1)
        j = torch.arange(t + T).unsqueeze(0)
        mask = torch.where(j <= i + t, 0.0, float("-inf")).to(x.dtype)
        nks, nvs = [], []
        for li, layer in enumerate(self.layers):
            r = x
            h = layer.self_attn_layer_norm(x)
            a = layer.self_attn
            q = (a.q_proj(h) * self.scaling).view(B, T, self.H, self.dh).transpose(1, 2)
            k = a.k_proj(h).view(B, T, self.H, self.dh).transpose(1, 2)
            v = a.v_proj(h).view(B, T, self.H, self.dh).transpose(1, 2)
            K = torch.cat([pk[li], k], dim=2)
            V = torch.cat([pv[li], v], dim=2)
            nks.append(K)
            nvs.append(V)
            w = torch.softmax(q @ K.transpose(-1, -2) + mask, dim=-1)
            x = r + a.out_proj((w @ V).transpose(1, 2).reshape(B, T, self.H * self.dh))
            r = x
            h = layer.encoder_attn_layer_norm(x)
            a = layer.encoder_attn
            q = (a.q_proj(h) * self.scaling).view(B, T, self.H, self.dh).transpose(1, 2)
            w = torch.softmax(q @ ck[li].transpose(-1, -2), dim=-1)
            x = r + a.out_proj((w @ cv[li]).transpose(1, 2).reshape(B, T, self.H * self.dh))
            r = x
            x = r + layer.fc2(torch.relu(layer.fc1(layer.final_layer_norm(x))))
        logits = self.head(self.ln(x))
        best, ids = torch.max(logits, dim=-1)
        return (ids, best) + tuple(nks) + tuple(nvs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--keep", default=None)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    m = AutoModelForSeq2SeqLM.from_pretrained(a.hf_dir, torch_dtype=torch.float32).eval()
    c = m.config
    L, H, d = c.decoder_layers, c.decoder_attention_heads, c.d_model
    dh = d // H
    V = c.vocab_size
    keep = json.load(open(a.keep)) if a.keep else list(range(V))
    S, B, t, T = 7, 3, 4, 1
    kn = [f"ck{i}" for i in range(L)] + [f"cv{i}" for i in range(L)]
    with torch.no_grad():
        emb = torch.randn(1, S, d) * 0.5
        torch.onnx.export(Encode(m), (emb,), os.path.join(a.out_dir, "encode.onnx"),
                          input_names=["emb"], output_names=kn,
                          dynamic_axes={"emb": {1: "S"}, **{n: {2: "S"} for n in kn}},
                          opset_version=a.opset, dynamo=False)
        cross = Encode(m)(emb)
        x = torch.randn(B, T, d) * 0.5
        pos0 = torch.tensor(t, dtype=torch.int64)
        past = [torch.randn(B, H, t, dh) * 0.1 for _ in range(2 * L)]
        pn = [f"pk{i}" for i in range(L)] + [f"pv{i}" for i in range(L)]
        nn_ = [f"nk{i}" for i in range(L)] + [f"nv{i}" for i in range(L)]
        dyn = {"x": {0: "B", 1: "T"}, "ids": {0: "B", 1: "T"}, "best": {0: "B", 1: "T"}}
        dyn.update({n: {0: "B", 2: "t"} for n in pn})
        dyn.update({n: {0: "B", 2: "tT"} for n in nn_})
        dyn.update({n: {2: "S"} for n in kn})
        torch.onnx.export(Step(m, keep), (x, pos0, *past, *cross), os.path.join(a.out_dir, "step.onnx"),
                          input_names=["x", "pos0"] + pn + kn, output_names=["ids", "best"] + nn_,
                          dynamic_axes=dyn, opset_version=a.opset, dynamo=False)
        np.save(os.path.join(a.out_dir, "embed_f16.npy"),
                m.get_input_embeddings().weight.detach().numpy().astype(np.float16))
    json.dump(keep, open(os.path.join(a.out_dir, "keep_ids.json"), "w"))
    tok = AutoTokenizer.from_pretrained(a.hf_dir)
    names = tok.convert_ids_to_tokens(list(range(V)))
    names = [n if n is not None else f"<extra_{i}>" for i, n in enumerate(names)]
    json.dump(names, open(os.path.join(a.out_dir, "vocab.json"), "w", encoding="utf-8"), ensure_ascii=False)
    shutil.copy(os.path.join(a.hf_dir, "sentencepiece.bpe.model"), a.out_dir)
    scale = math.sqrt(d) if getattr(c, "scale_embedding", False) else 1.0
    json.dump({"format": 2, "L": L, "H": H, "d": d, "dh": dh, "pad": c.pad_token_id,
               "eos": c.eos_token_id, "decoder_start": c.decoder_start_token_id,
               "embed_scale": scale, "vocab": V, "kept": len(keep), "hf_dir": a.hf_dir},
              open(os.path.join(a.out_dir, "meta.json"), "w"), indent=1)
    print("exported v2", a.out_dir, "kept", len(keep), "of", V)


if __name__ == "__main__":
    main()
