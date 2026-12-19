"""Make the Piper voices deterministic and streamable:
   <voice>.onnx -> <voice>.enc.onnx + <voice>.dec.onnx  (+ <voice>.enc.int8.onnx, <voice>.dec.int8.onnx)

1. Seeded noise. A Piper voice graph draws its noise with two RandomNormalLike ops: one for the
   stochastic duration predictor ([1,2,T]) and one for the prior sample ([1,C,F]). Each is replaced
   by Slice(noise_k, starts=0, ends=Shape(X)) where noise_dp [1,2,Ndp] and noise_z [1,C,Nz] become
   graph inputs (fed by s2st.tts.noise_buffers from a seed). Weights and all other nodes are
   unchanged, the noise_scale / noise_w multiplications stay where they were.
2. Split. piper_tts.split_voice_for_streaming.split_model() cuts the graph at the decoder input
   (input of dec.conv_pre): encoder (ids -> latent z) and decoder (z [, sid] -> audio), the same
   layout libpiper 1.9 streams with. The decoder can then run on overlapping windows of z.
3. int8. onnxruntime quantize_dynamic (QUInt8 weights, default op set, MatMulConstBOnly) of both
   parts, so the ARM int8 path can be measured later (on x86 int8 Piper was reported slower).

Checks per voice on 3 FLORES-200 dev sentences of its language (piper-tts phonemization):
  - noise off (noise_scale = noise_w = 0): original graph vs enc->dec, same length + waveform corr
  - default scales: two enc->dec runs are identical (determinism)
  - chunked decode (32-frame windows, 16-frame overlap) vs whole decode, max abs difference
  - int8 vs fp32 (noise off): length and waveform corr
Writes /data/models/tts/piper_prepare.json (files, sha256, sizes, checks).

usage: python tts/prepare_piper.py [voice_key ...]   (default: all voices in s2st.tts.PIPER_KEYS)
"""
import hashlib
import json
import logging
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from s2st.tts import PIPER_KEYS, noise_buffers, HOP  # noqa: E402

TTS_ROOT = os.environ.get("TTS_MODEL_DIR", "/data/models/tts")
FLORES = "/data/eval/flores200/dev"
SEED = 1234


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_deterministic(model):
    g = model.graph
    rnd = [n for n in g.node if n.op_type == "RandomNormalLike"]
    if len(rnd) != 2:
        raise ValueError(f"expected 2 RandomNormalLike nodes, found {len(rnd)}")
    dp = [n for n in rnd if "/dp/" in n.name or n.name == "node_randn"]
    dp_node = dp[0] if len(dp) == 1 else rnd[0]          # topological order: SDP noise comes first
    z_node = rnd[1] if dp_node is rnd[0] else rnd[0]
    g.input.append(helper.make_tensor_value_info("noise_dp", TensorProto.FLOAT, [1, 2, "Ndp"]))
    g.input.append(helper.make_tensor_value_info("noise_z", TensorProto.FLOAT, [1, "C", "Nz"]))
    g.initializer.append(numpy_helper.from_array(np.zeros(3, np.int64), "det_noise_starts"))
    g.initializer.append(numpy_helper.from_array(np.arange(3, dtype=np.int64), "det_noise_axes"))
    nodes = []
    info = {}
    for n in g.node:
        if n is not dp_node and n is not z_node:
            nodes.append(n)
            continue
        src = "noise_dp" if n is dp_node else "noise_z"
        x, y = n.input[0], n.output[0]
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        mean, scale = float(attrs.get("mean", 0.0)), float(attrs.get("scale", 1.0))
        dtype = attrs.get("dtype", TensorProto.FLOAT)
        if dtype != TensorProto.FLOAT:
            raise ValueError(f"{n.name}: dtype {dtype} not float")
        shp = f"{y}__det_shape"
        nodes.append(helper.make_node("Shape", [x], [shp], name=f"{n.name}__det_shape"))
        out = y if (mean == 0.0 and scale == 1.0) else f"{y}__det_raw"
        nodes.append(helper.make_node("Slice", [src, "det_noise_starts", shp, "det_noise_axes"], [out],
                                      name=f"{n.name}__det_slice"))
        if out != y:
            g.initializer.append(numpy_helper.from_array(np.array(scale, np.float32), f"{y}__det_scale"))
            g.initializer.append(numpy_helper.from_array(np.array(mean, np.float32), f"{y}__det_mean"))
            nodes.append(helper.make_node("Mul", [out, f"{y}__det_scale"], [f"{y}__det_scaled"]))
            nodes.append(helper.make_node("Add", [f"{y}__det_scaled", f"{y}__det_mean"], [y]))
        info[src] = n.name
    del g.node[:]
    g.node.extend(nodes)
    return info


def find_latent(model):
    for n in model.graph.node:
        if n.op_type != "Conv":
            continue
        if ("conv_pre" in n.name and n.name.startswith("/dec/")) or any(
                i.startswith("dec.conv_pre") for i in n.input[1:]):
            return n.input[0]
    raise ValueError("decoder input (dec.conv_pre) not found")


def pick_sentences(lang, k=3):
    lines = [l.rstrip("\n") for l in open(os.path.join(FLORES, f"{lang}.dev"), encoding="utf-8")]
    order = sorted(range(len(lines)), key=lambda i: (len(lines[i]), i))
    return [(order[int(len(order) * q)], lines[order[int(len(order) * q)]]) for q in (0.10, 0.25, 0.40)][:k]


def corr(a, b):
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    if n == 0 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def check_voice(lang, key, paths):
    import onnxruntime as ort
    from piper_tts.config import PiperConfig
    from piper_tts.voice import PiperVoice
    cfg = PiperConfig.from_dict(json.load(open(paths["config"], encoding="utf-8")))
    pv = PiperVoice(session=None, config=cfg)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    S = lambda p: ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    full, enc, dec = S(paths["onnx"]), S(paths["enc"]), S(paths["dec"])
    enc8, dec8 = S(paths["enc8"]), S(paths["dec8"])
    multi = cfg.num_speakers > 1
    sid = np.array([cfg.default_speaker_id], np.int64)
    ndp, nz = noise_buffers(SEED, 2, 4096), noise_buffers(SEED + 1, 192, 8192)

    def feed(names, ids, scales):
        f = {"input": np.asarray(ids, np.int64)[None], "input_lengths": np.array([len(ids)], np.int64),
             "scales": np.asarray(scales, np.float32), "noise_dp": ndp, "noise_z": nz}
        if multi:
            f["sid"] = sid
        return {k: v for k, v in f.items() if k in names}

    en = {i.name for i in enc.get_inputs()}
    fn = {i.name for i in full.get_inputs()}
    dn = {i.name for i in dec.get_inputs()}

    def run_split(e, d, ids, scales):
        z = e.run(None, feed(en, ids, scales))[0]
        df = {"z": z}
        if "sid" in dn:
            df["sid"] = sid
        return d.run(None, df)[0].reshape(-1), z

    def chunked(d, z, chunk=32, overlap=16):
        F, out, start = z.shape[2], [], 0
        while start < F:
            stop = min(F, start + chunk)
            lo, hi = max(0, start - overlap), min(F, stop + overlap)
            df = {"z": np.ascontiguousarray(z[:, :, lo:hi])}
            if "sid" in dn:
                df["sid"] = sid
            a = d.run(None, df)[0].reshape(-1)
            out.append(a[(start - lo) * HOP:(stop - lo) * HOP])
            start = stop
        return np.concatenate(out)

    cases = []
    ls = cfg.length_scale
    for idx, text in pick_sentences(lang):
        ph = [p for sent in pv.phonemize(text) for p in sent]
        ids = pv.phonemes_to_ids(ph)
        off = [0.0, ls, 0.0]
        dflt = [cfg.noise_scale, ls, cfg.noise_w_scale]
        a_full = full.run(None, feed(fn, ids, off))[0].reshape(-1)
        a_split, _ = run_split(enc, dec, ids, off)
        r1, z1 = run_split(enc, dec, ids, dflt)
        r2, _ = run_split(enc, dec, ids, dflt)
        a_ch = chunked(dec, z1)
        a8, _ = run_split(enc8, dec8, ids, off)
        a8d, _ = run_split(enc, dec8, ids, off)
        ent = {"flores_dev_idx": idx, "chars": len(text), "phoneme_ids": len(ids),
               "noise_off_full_vs_split": {"len_full": len(a_full), "len_split": len(a_split),
                                           "corr": corr(a_full, a_split),
                                           "max_abs_diff": float(np.abs(a_full - a_split).max()) if len(a_full) == len(a_split) else None},
               "seeded_repeat_identical": bool(np.array_equal(r1, r2)),
               "seeded_audio_s": round(len(r1) / cfg.sample_rate, 3),
               "chunked_vs_whole_max_abs_diff": float(np.abs(a_ch - r1).max()) if len(a_ch) == len(r1) else None,
               "int8_vs_fp32_noise_off": {"same_len": len(a8) == len(a_split), "corr": corr(a8, a_split)},
               "int8dec_vs_fp32_noise_off": {"same_len": len(a8d) == len(a_split), "corr": corr(a8d, a_split)}}
        cases.append(ent)
    return cases


def quantize(src, dst):
    """quantize_dynamic; if some Conv weights are computed in-graph (the dynamo-exported
    ur_PK-fasih voice keeps weight norm as g*v/|v| nodes) constant-fold with ORT's basic,
    hardware-independent optimizations first."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    kw = dict(weight_type=QuantType.QUInt8, per_channel=False, reduce_range=False,
              extra_options={"MatMulConstBOnly": True})
    try:
        quantize_dynamic(src, dst, **kw)
        return "direct"
    except ValueError:
        tmp = dst + ".folded.onnx"
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = tmp
        ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
        quantize_dynamic(tmp, dst, **kw)
        os.remove(tmp)
        return "after ORT basic constant folding"


def main():
    logging.basicConfig(level=logging.ERROR)
    logging.getLogger().setLevel(logging.ERROR)
    from piper_tts.split_voice_for_streaming import split_model
    want = set(sys.argv[1:])
    rep_p = os.path.join(TTS_ROOT, "piper_prepare.json")
    rep = json.load(open(rep_p, encoding="utf-8")) if os.path.exists(rep_p) else {}
    for lang, keys in PIPER_KEYS.items():
        for key in keys:
            if want and key not in want:
                continue
            d = os.path.join(TTS_ROOT, lang)
            paths = {"onnx": os.path.join(d, f"{key}.onnx"), "config": os.path.join(d, f"{key}.onnx.json"),
                     "enc": os.path.join(d, f"{key}.enc.onnx"), "dec": os.path.join(d, f"{key}.dec.onnx"),
                     "enc8": os.path.join(d, f"{key}.enc.int8.onnx"), "dec8": os.path.join(d, f"{key}.dec.int8.onnx")}
            model = onnx.load(paths["onnx"])
            info = make_deterministic(model)
            latent = find_latent(model)
            encoder, decoder = split_model(model, latent)
            onnx.save(encoder, paths["enc"])
            onnx.save(decoder, paths["dec"])
            qhow = {part: quantize(paths[part], paths[part + "8"]) for part in ("enc", "dec")}
            cases = check_voice(lang, key, paths)
            files = {}
            for k in ("enc", "dec", "enc8", "dec8"):
                files[os.path.basename(paths[k])] = {"size": os.path.getsize(paths[k]), "sha256": sha256(paths[k])}
            rep[key] = {"lang": lang, "source_onnx_sha256": sha256(paths["onnx"]), "replaced_random_nodes": info,
                        "latent_tensor": latent, "files": files, "seed_used_in_checks": SEED,
                        "quantization": {"weight_type": "QUInt8", "per_channel": False, "reduce_range": False,
                                         "extra_options": {"MatMulConstBOnly": True}, "how": qhow},
                        "checks": cases}
            json.dump(rep, open(rep_p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            c = cases[0]
            print(f"{key}: split ok; noise-off corr {c['noise_off_full_vs_split']['corr']}, "
                  f"maxdiff {c['noise_off_full_vs_split']['max_abs_diff']}, repeat {c['seeded_repeat_identical']}, "
                  f"chunk diff {c['chunked_vs_whole_max_abs_diff']}, int8 corr {c['int8_vs_fp32_noise_off']['corr']}",
                  flush=True)


if __name__ == "__main__":
    main()
