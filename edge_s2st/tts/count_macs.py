"""Count the multiply-accumulates (MACs) each neural voice needs per second of audio, from the
real graphs: one run of enc.onnx -> dec.onnx with ORT node profiling (graph optimizations off, so
node types stay standard ONNX) gives every node's input/output shapes; MACs are summed for
Conv / ConvInteger (prod(Y) * Cin/g * k), ConvTranspose (prod(X) * Cout/g * k) and
MatMul / MatMulInteger / Gemm (prod(Y) * K). Profiler timings are ignored (this is not a speed
measurement). Elementwise ops are not counted.

The floor it gives: a voice that needs M MACs per audio second cannot run faster than
M / (MAC/s peak) core-seconds per audio second. Pi 5 peaks from research/pi5_hw.md section 1.5:
FP32 FMA 2 pipes x 4 lanes x 2.4 GHz = 19.2 GMAC/s per core (76.8 for 4 cores); INT8 SDOT
16 MACs x 2 per cycle x 2.4 GHz = 76.8 GMAC/s per core if 2 SDOT/cycle (38.4 if 1/cycle).

Writes edge_s2st/tts/compute.json.
usage: python tts/count_macs.py
"""
import glob
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from s2st.tts import FAST, PRIMARY, VOICES, MODEL_ROOT, Voice, noise_buffers  # noqa: E402

TEXTS = "/data/tts_samples/bench_texts.json"
PEAK_FP32_MAC_PER_CORE = 19.2e9
PEAK_INT8_MAC_PER_CORE = (38.4e9, 76.8e9)
CONV = {"Conv", "ConvInteger"}
MATMUL = {"MatMul", "MatMulInteger", "Gemm"}


def shapes(lst):
    out = []
    for d in lst or []:
        (dtype, shp), = d.items()
        out.append((dtype, shp))
    return out


def macs_from_profile(path):
    ev = json.load(open(path))
    tot, by_op, n = 0, {}, 0
    for e in ev:
        a = e.get("args") or {}
        op = a.get("op_name")
        if e.get("cat") != "Node" or not op or not e.get("name", "").endswith("_kernel_time"):
            continue
        ins, outs = shapes(a.get("input_type_shape")), shapes(a.get("output_type_shape"))
        m = 0
        if op in CONV and len(ins) >= 2 and outs:
            w = ins[1][1]
            m = int(np.prod(outs[0][1])) * int(np.prod(w[1:]))
        elif op == "ConvTranspose" and len(ins) >= 2:
            w = ins[1][1]
            m = int(np.prod(ins[0][1])) * int(np.prod(w[1:]))
        elif op in MATMUL and len(ins) >= 2 and outs:
            k = ins[0][1][-1] if op != "Gemm" else ins[0][1][-1]
            m = int(np.prod(outs[0][1])) * int(k)
        if m:
            tot += m
            by_op[op] = by_op.get(op, 0) + m
            n += 1
    return tot, by_op, n


def profiled(path, feed):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.enable_profiling = True
    so.intra_op_num_threads = 4
    so.profile_file_prefix = os.path.join(tempfile.mkdtemp(), "p")
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    names = {i.name for i in s.get_inputs()}
    out = s.run(None, {k: v for k, v in feed.items() if k in names})
    prof = s.end_profiling()
    m = macs_from_profile(prof)
    os.remove(prof)
    return out, m


def main():
    texts = json.load(open(TEXTS, encoding="utf-8"))["hyp"]
    want = list(dict.fromkeys(list(PRIMARY.values()) + list(FAST.values())))
    res = {"method": __doc__.split("\n\n")[0], "peaks_from": "research/pi5_hw.md 1.5",
           "pi5_fp32_mac_per_s_per_core": PEAK_FP32_MAC_PER_CORE,
           "pi5_int8_mac_per_s_per_core_1_or_2_sdot_per_cycle": PEAK_INT8_MAC_PER_CORE, "voices": {}}
    for vid in want:
        spec = VOICES[vid]
        if spec["engine"] not in ("piper", "mms"):
            continue
        v = Voice(spec["lang"], voice=vid, threads=4)
        b = v.backend
        text = texts[spec["lang"]][0]
        ids = (b.text_to_ids(text))[0]
        sc = np.asarray(b.scales, np.float32)
        feed = {"input": np.asarray(ids, np.int64)[None], "input_lengths": np.array([len(ids)], np.int64),
                "scales": sc, "noise_dp": noise_buffers(0, 2, max(len(ids), 1024)),
                "noise_z": noise_buffers(1, b.runner.channels, 8192)}
        if getattr(b, "sid", None) is not None:
            feed["sid"] = np.array([b.sid], np.int64)
        root = MODEL_ROOT
        (z, *_), (m_enc, op_enc, n_enc) = profiled(os.path.join(root, spec["enc"]), feed)
        dfeed = {"z": z}
        if "sid" in feed:
            dfeed["sid"] = feed["sid"]
        (audio,), (m_dec, op_dec, n_dec) = profiled(os.path.join(root, spec["dec"]), dfeed)
        secs = audio.size / v.sample_rate
        frames = z.shape[2]
        r = {"lang": spec["lang"], "sample_rate": v.sample_rate, "tokens": len(ids), "frames": int(frames),
             "audio_s": round(secs, 3),
             "enc_macs": m_enc, "dec_macs": m_dec, "dec_macs_per_frame": round(m_dec / frames),
             "macs_per_audio_s": round((m_enc + m_dec) / secs), "dec_share": round(m_dec / (m_enc + m_dec), 4),
             "enc_ops": op_enc, "dec_ops": op_dec,
             "floor_core_s_per_audio_s_fp32_peak": round((m_enc + m_dec) / secs / PEAK_FP32_MAC_PER_CORE, 4)}
        res["voices"][vid] = r
        print(f"{vid:34s} {r['macs_per_audio_s'] / 1e9:7.2f} GMAC/audio-s  dec {r['dec_share']:.3f}  "
              f"floor {r['floor_core_s_per_audio_s_fp32_peak']:.3f} core-s/audio-s at FP32 peak", flush=True)
    json.dump(res, open(os.path.join(HERE, "compute.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote tts/compute.json")


if __name__ == "__main__":
    main()
