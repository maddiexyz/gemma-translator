"""Why do x86 and arm64 NLLB int8 outputs differ? Sensitivity of the dynamic-int8 encoder to
float rounding, measured on ONE platform (x86) and compared with the cross-platform difference.

For the 3 FLORES dev sentences of arm/functional_check.py (mt check) it computes the encoder
cross K/V (24 arrays [1,16,S,64] per sentence) with
  int8        encode.int8.onnx, ORT_ENABLE_ALL, 4 threads           (= the x86 functional run)
  int8_basic  same graph, ORT_ENABLE_BASIC (no MatMulIntegerToFloat / DynamicQuantizeMatMul
              fusion: same math, different float operation order)
  int8_eps7   int8 with the input embeddings multiplied by (1 + 1e-7 * N(0,1)) (seed 0), i.e. a
              perturbation at float32 rounding level
  fp32        encode.onnx (no quantization), the numerical reference
and loads the arm64 (QEMU cortex-a76) arrays saved by the functional run
(/data/arm_check/<arm-tag>/mt_cross_<i>.npz). Reports, for every pair, the correlation and the
relative RMS difference over all elements. No timings.

usage: python arm/mt_numerics.py [--arm-tag arm64-a76] [--x86-tag x86]
       python arm/mt_numerics.py --tts      # the same control for the MMS int8 HiFi-GAN decoders:
            the x86 latent z is perturbed at float32 rounding level (z * (1 + 1e-7 N(0,1)), seed
            0) before the int8 decoder; SNR of perturbed vs unperturbed x86 audio is compared with
            the SNR of arm64 vs x86 audio (WAVs of the functional tts check).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
NLLB_DIR = "/data/models/nllb600m-v2"
FLORES_DEV = "/data/eval/flores200/dev"


def stats(a, b):
    a = np.concatenate([x.ravel() for x in a]).astype(np.float64)
    b = np.concatenate([x.ravel() for x in b]).astype(np.float64)
    d = a - b
    return {"corr": float(np.corrcoef(a, b)[0, 1]), "rel_rms": float(np.sqrt((d ** 2).mean() / (a ** 2).mean())),
            "max_abs": float(np.abs(d).max()), "bitwise_identical": bool(np.array_equal(a, b))}


def _snr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) != len(b):
        return None
    e = float(((a - b) ** 2).sum())
    return None if e == 0 else round(10 * np.log10(float((a ** 2).sum()) / e), 2)


def tts_control(a):
    import wave
    from s2st import tts as T
    texts = json.load(open("/data/tts_samples/translations.json", encoding="utf-8"))
    out = {"note": "SNR dB; None = bitwise identical", "voices": {}}
    for vid in ("mms:dzo-int8dec", "mms:zlm-int8dec", "mms:mya-int8dec", "mms:dzo", "piper:fr_FR-siwis-medium"):
        lang = T.VOICES[vid]["lang"]
        text = texts["hyp"][lang][0]
        v = T.Voice(lang, voice=vid, threads=a.threads)
        base, _ = v.synth(text)
        run = v.backend.runner
        orig = run.decode
        rng = np.random.default_rng(0)

        def pert(z, sid=None):
            return orig((z * (1 + 1e-7 * rng.standard_normal(z.shape))).astype(np.float32), sid)
        run.decode = pert
        p, _ = v.synth(text)
        run.decode = orig
        r = {"x86_vs_x86_perturbed_z": _snr(base, p)}
        for tag in (a.x86_tag, a.arm_tag):
            f = f"/data/arm_check/{tag}/tts/{vid.replace(':', '_')}.wav"
            if os.path.exists(f):
                with wave.open(f) as w:
                    x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
                r[f"x86_vs_{tag}_wav"] = _snr(base, x)
        out["voices"][vid] = r
        print(vid, r, flush=True)
    p = os.path.join(HERE, "results", "tts_numerics.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-tag", default="arm64-a76")
    ap.add_argument("--x86-tag", default="x86")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tts", action="store_true")
    a = ap.parse_args()
    if a.tts:
        return tts_control(a)
    import onnxruntime as ort
    from s2st.mt_nllb_ort2 import NLLBMultiORT2
    mt = NLLBMultiORT2(model_dir=NLLB_DIR, threads=a.threads, variant=".int8")

    def sess(name, level):
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        so.graph_optimization_level = level
        return ort.InferenceSession(os.path.join(NLLB_DIR, name), so, providers=["CPUExecutionProvider"])
    s_basic = sess("encode.int8.onnx", ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)
    s_fp32 = sess("encode.onnx", ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    eng = [ln.rstrip("\n") for ln in open(os.path.join(FLORES_DEV, "eng_Latn.dev"), encoding="utf-8")][:3]
    rng = np.random.default_rng(0)
    out = {"sentences": [], "note": "corr / rel_rms over all 24 cross K/V arrays of the sentence"}
    agg = {}
    for i, s in enumerate(eng):
        emb = mt._embed(mt.src_ids(s))[None]
        v = {"int8": mt.s_enc.run(None, {"emb": emb}),
             "int8_basic": s_basic.run(None, {"emb": emb}),
             "int8_eps7": mt.s_enc.run(None, {"emb": (emb * (1 + 1e-7 * rng.standard_normal(emb.shape))).astype(np.float32)}),
             "fp32": s_fp32.run(None, {"emb": emb})}
        for tag, key in ((a.x86_tag, "x86_functional_run"), (a.arm_tag, "arm64")):
            p = f"/data/arm_check/{tag}/mt_cross_{i}.npz"
            if os.path.exists(p):
                z = np.load(p)
                v[key] = [z[k] for k in z.files]
        keys = list(v)
        pairs = {}
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                st = stats(v[keys[x]], v[keys[y]])
                pairs[f"{keys[x]} vs {keys[y]}"] = st
                agg.setdefault(f"{keys[x]} vs {keys[y]}", []).append(st)
        out["sentences"].append({"i": i, "pairs": pairs})
    out["summary"] = {k: {"corr_min": min(s["corr"] for s in v), "rel_rms_max": max(s["rel_rms"] for s in v),
                          "bitwise_identical_all": all(s["bitwise_identical"] for s in v)} for k, v in agg.items()}
    p = os.path.join(HERE, "results", "mt_numerics.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    for k, s in out["summary"].items():
        print(f"{k:<40} corr_min {s['corr_min']:.6f}  rel_rms_max {s['rel_rms_max']:.4%}  identical {s['bitwise_identical_all']}")
    print("wrote", p)


if __name__ == "__main__":
    main()
