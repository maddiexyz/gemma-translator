"""Hand-built NLLB decoder step graph (format 3) with fused ONNX Runtime contrib ops.

v2 (torch-traced) runs ~570 small ops per decode step; per-op dispatch overhead, not weight
bandwidth, dominated its step time. v3 writes the step graph directly from the HF weights:

  per layer:  LayerNorm -> MatMul(W_qkv fused, 1024x3072) + bias -> Split -> MultiHeadAttention
              (com.microsoft; self-attn with past/present KV, causal by construction for T=1)
              -> MatMul(o) + bias -> Add(residual)
              LayerNorm -> MatMul(q_cross) + bias -> MultiHeadAttention(cross, K/V given as
              BNSH tensors computed once per segment) -> MatMul(o) + bias -> Add
              LayerNorm -> MatMul(fc1)+bias -> Relu -> MatMul(fc2)+bias -> Add
  end:        LayerNorm -> MatMul(head, trimmed vocab) -> ArgMax / ReduceMax

Inputs:  x[B,1,d] (token embedding * scale + sinusoidal position, computed by the runtime),
         pk{i}, pv{i} [B,H,t,dh], ck{i}, cv{i} [B,H,S,dh] (tiled to B once per segment)
Outputs: ids[B,1] (index into keep_ids), best[B,1], nk{i}, nv{i} [B,H,t+1,dh]
The encoder graph (encode.onnx) and embeddings are reused from a v2 export directory.

usage: python build_nllb_step_v3.py HF_DIR V2_DIR OUT_DIR [--keep KEEP_IDS_JSON]
"""
import argparse
import json
import os
import shutil

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from transformers import AutoModelForSeq2SeqLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("v2_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--keep", default=None)
    ap.add_argument("--topk", type=int, default=0,
                    help="also output topk_ids[B,1,K] (vocabulary-coverage collection only)")
    ap.add_argument("--extra_rows", action="store_true",
                    help="add input xw[d,E]: per-segment extra output rows (e.g. the source's own "
                         "tokens, so names/numbers can be copied even if outside the static set)")
    ap.add_argument("--context", action="store_true",
                    help="dynamic T>=1 input with attn_bias[B,1,T,t1] for batched prefix prefill, "
                         "Gather(-1) before lm_head, and TopK(k>=4) output for step-0 EOS/punct skipping")
    a = ap.parse_args()
    if a.context and a.topk < 4:
        a.topk = 4
    os.makedirs(a.out_dir, exist_ok=True)
    m = AutoModelForSeq2SeqLM.from_pretrained(a.hf_dir, dtype=torch.float32).eval()
    c = m.config
    L, H, d = c.decoder_layers, c.decoder_attention_heads, c.d_model
    dh = d // H
    eps = 1e-5
    V = c.vocab_size
    keep = json.load(open(a.keep)) if a.keep else list(range(V))
    dec = m.model.decoder
    inits, nodes = [], []

    def W(name, arr):
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr.astype(np.float32)), name))
        return name

    def lin(x, name, weight, bias, out):
        """x @ weight.T + bias (weight in torch [out,in] layout)."""
        w = W(f"{name}.w", weight.detach().numpy().T)
        mm = f"{name}.mm"
        nodes.append(helper.make_node("MatMul", [x, w], [mm], name=f"{name}.MatMul"))
        if bias is not None:
            b = W(f"{name}.b", bias.detach().numpy())
            nodes.append(helper.make_node("Add", [mm, b], [out], name=f"{name}.Add"))
        else:
            nodes.append(helper.make_node("Identity", [mm], [out], name=f"{name}.Id"))
        return out

    def ln(x, name, mod, out):
        g, b = W(f"{name}.g", mod.weight.detach().numpy()), W(f"{name}.beta", mod.bias.detach().numpy())
        nodes.append(helper.make_node("LayerNormalization", [x, g, b], [out], axis=-1, epsilon=eps,
                                      name=f"{name}.LN"))
        return out

    x = "x"
    T_dim = "T" if a.context else 1
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", T_dim, d])]
    if a.context:
        inputs.append(helper.make_tensor_value_info("attn_bias", TensorProto.FLOAT, ["B", 1, "T", "t1"]))
    outputs = [helper.make_tensor_value_info("ids", TensorProto.INT64, ["B", 1]),
               helper.make_tensor_value_info("best", TensorProto.FLOAT, ["B", 1])]
    inits.append(numpy_helper.from_array(np.array([d, d, d], np.int64), "split3"))
    for i, layer in enumerate(dec.layers):
        for nm, shape in ((f"pk{i}", ["B", H, "t", dh]), (f"pv{i}", ["B", H, "t", dh]),
                          (f"ck{i}", ["B", H, "S", dh]), (f"cv{i}", ["B", H, "S", dh])):
            inputs.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, shape))
        outputs += [helper.make_tensor_value_info(f"nk{i}", TensorProto.FLOAT, ["B", H, "t1", dh]),
                    helper.make_tensor_value_info(f"nv{i}", TensorProto.FLOAT, ["B", H, "t1", dh])]
        p = f"L{i}"
        sa = layer.self_attn
        h = ln(x, f"{p}.sa_ln", layer.self_attn_layer_norm, f"{p}.h1")
        wqkv = torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], 0)
        bqkv = torch.cat([sa.q_proj.bias, sa.k_proj.bias, sa.v_proj.bias], 0)
        qkv = lin(h, f"{p}.qkv", wqkv, bqkv, f"{p}.qkv_out")
        nodes.append(helper.make_node("Split", [qkv, "split3"], [f"{p}.q", f"{p}.k", f"{p}.v"], axis=-1,
                                      name=f"{p}.split"))
        mha_in = [f"{p}.q", f"{p}.k", f"{p}.v", "", "", "attn_bias" if a.context else "", f"pk{i}", f"pv{i}"]
        nodes.append(helper.make_node("MultiHeadAttention",
                                      mha_in,
                                      [f"{p}.sa", f"nk{i}", f"nv{i}"], domain="com.microsoft",
                                      num_heads=H, name=f"{p}.sa_mha"))
        o = lin(f"{p}.sa", f"{p}.sa_o", sa.out_proj.weight, sa.out_proj.bias, f"{p}.sa_o_out")
        nodes.append(helper.make_node("Add", [x, o], [f"{p}.r1"], name=f"{p}.res1"))
        x = f"{p}.r1"
        ca = layer.encoder_attn
        h = ln(x, f"{p}.ca_ln", layer.encoder_attn_layer_norm, f"{p}.h2")
        q = lin(h, f"{p}.cq", ca.q_proj.weight, ca.q_proj.bias, f"{p}.cq_out")
        nodes.append(helper.make_node("MultiHeadAttention", [q, f"ck{i}", f"cv{i}"], [f"{p}.ca"],
                                      domain="com.microsoft", num_heads=H, name=f"{p}.ca_mha"))
        o = lin(f"{p}.ca", f"{p}.ca_o", ca.out_proj.weight, ca.out_proj.bias, f"{p}.ca_o_out")
        nodes.append(helper.make_node("Add", [x, o], [f"{p}.r2"], name=f"{p}.res2"))
        x = f"{p}.r2"
        h = ln(x, f"{p}.ff_ln", layer.final_layer_norm, f"{p}.h3")
        f1 = lin(h, f"{p}.fc1", layer.fc1.weight, layer.fc1.bias, f"{p}.fc1_out")
        nodes.append(helper.make_node("Relu", [f1], [f"{p}.relu"], name=f"{p}.relu"))
        f2 = lin(f"{p}.relu", f"{p}.fc2", layer.fc2.weight, layer.fc2.bias, f"{p}.fc2_out")
        nodes.append(helper.make_node("Add", [x, f2], [f"{p}.r3"], name=f"{p}.res3"))
        x = f"{p}.r3"
    if a.context:
        inits.append(numpy_helper.from_array(np.array([-1], np.int64), "last_idx"))
        nodes.append(helper.make_node("Gather", [x, "last_idx"], ["x_last"], axis=1, name="take_last"))
        x = "x_last"
    h = ln(x, "final_ln", dec.layer_norm, "hf")
    Wh = m.get_output_embeddings().weight.detach()[torch.tensor(keep)]
    lin(h, "head", Wh, None, "logits_s")
    if a.extra_rows:
        inputs.append(helper.make_tensor_value_info("xw", TensorProto.FLOAT, [d, "E"]))
        nodes.append(helper.make_node("MatMul", ["hf", "xw"], ["logits_x"], name="head_extra"))
        nodes.append(helper.make_node("Concat", ["logits_s", "logits_x"], ["logits"], axis=-1, name="head_cat"))
    else:
        nodes.append(helper.make_node("Identity", ["logits_s"], ["logits"], name="head_id"))
    if a.topk:
        inits.append(numpy_helper.from_array(np.array([a.topk], np.int64), "topk_k"))
        nodes.append(helper.make_node("TopK", ["logits", "topk_k"], ["topk_v", "topk_ids"], axis=-1,
                                      largest=1, sorted=1, name="topk"))
        outputs.append(helper.make_tensor_value_info("topk_ids", TensorProto.INT64, ["B", 1, a.topk]))
        inits.append(numpy_helper.from_array(np.array(0, np.int64), "idx0"))
        nodes.append(helper.make_node("Gather", ["topk_ids", "idx0"], ["ids"], axis=-1, name="ids_top1"))
        nodes.append(helper.make_node("Gather", ["topk_v", "idx0"], ["best"], axis=-1, name="best_top1"))
    else:
        nodes.append(helper.make_node("ArgMax", ["logits"], ["ids3"], axis=-1, keepdims=0, name="argmax"))
        nodes.append(helper.make_node("ReduceMax", ["logits"], ["best3"], axes=[-1], keepdims=0, name="rmax"))
        nodes.append(helper.make_node("Identity", ["ids3"], ["ids"], name="ids_id"))
        nodes.append(helper.make_node("Identity", ["best3"], ["best"], name="best_id"))
    g = helper.make_graph(nodes, "nllb_step_v3", inputs, outputs, inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17),
                                                helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 9
    out = os.path.join(a.out_dir, "step.onnx")
    onnx.save(model, out, save_as_external_data=True, location="step.onnx.data")
    for f in ("encode.onnx", "encode.onnx.data", "encode.int8.onnx", "encode.int8.onnx.data",
              "embed_f16.npy", "vocab.json", "sentencepiece.bpe.model"):
        src = os.path.join(a.v2_dir, f)
        if os.path.exists(src):
            shutil.copy(src, a.out_dir)
    # sinusoidal position table rows, indexed by position + padding_idx + 1 (fairseq convention)
    np.save(os.path.join(a.out_dir, "pos_f32.npy"), dec.embed_positions.weights.detach().numpy().astype(np.float32))
    json.dump(keep, open(os.path.join(a.out_dir, "keep_ids.json"), "w"))
    meta = json.load(open(os.path.join(a.v2_dir, "meta.json")))
    meta.update({"format": 3, "kept": len(keep), "pos_offset": c.pad_token_id + 1,
                 "extra_rows": bool(a.extra_rows), "context": bool(a.context), "topk": int(a.topk)})
    json.dump(meta, open(os.path.join(a.out_dir, "meta.json"), "w"), indent=1)
    print("built v3 step graph:", out, "nodes", len(nodes), "kept", len(keep), "context", bool(a.context))


if __name__ == "__main__":
    main()
