"""Functional checks of the edge_s2st runtime on one platform (NOT a benchmark: no timings are
recorded; under QEMU they would be meaningless anyway).

Run the same command in edge-s2st:arm64 (linux/arm64 under QEMU, -e QEMU_CPU=cortex-a76) and in
the x86 images (edge-s2st:asr = edge-s2st:dev + moonshine-voice), then diff with arm/compare.py.
arm/run_checks.sh has the exact docker commands.

  python arm/functional_check.py --tag arm64-a76 --checks cpu,mt,tts,asr,kernels

Checks
  cpu      what the process sees: /proc/cpuinfo (first CPU), AT_HWCAP/AT_HWCAP2 decoded with the
           Linux arm64 bit names and cross-checked against the Features line, the Pi 5 feature
           list from research/pi5_hw.md, ONNX Runtime version / build info / EP devices, a
           VERBOSE-log session creation (every log line about the CPU), the ONNX Runtime
           versions bundled inside sherpa-onnx and moonshine-voice (OrtGetApiBase via ctypes).
  mt       NLLBMultiORT2(/data/models/nllb600m-v2, variant .int8, threads 4) translates the first
           3 FLORES-200 dev sentences into the 10 targets. Recorded per sentence and language:
           output token ids, text, stop reason, and per decode step the argmax id and its logit
           ('best' output of the step graph). Encoder cross K/V saved to RAW/mt_cross_<i>.npz.
           --mt-engine ort3 --mt-dir /data/models/nllb600m-v3t --mt-variant .int8|.int4 runs the engine
           and model of s2st/device.py / deploy/pi/pi5_config.json instead (-> mt_ort3_<dir>_<variant>.json).
  tts      every voice in s2st.tts PRIMARY and FAST (deduplicated) synthesizes one sentence: the
           cached NLLB translation of "Good morning, and welcome to the conference."
           (/data/tts_samples/translations.json, made on x86, so both platforms get the same
           text). WAVs to RAW/tts/<voice>.wav. --espeak adds the espeak-ng CLI voices.
  asr      every model in s2st.asr.MODELS decodes one FLEURS en_us test clip
           (17824557748066874904.wav, 11.9 s, every model had 0-1 word errors on it in the x86
           sanity run), fed as in bench/asr_eval.py: 0.5 s zeros + clip + 1.0 s zeros in 100 ms
           pieces, then finish(). Models are loaded one at a time.
  kernels  raw outputs of three graphs whose kernels ONNX Runtime picks from the CPU features,
           for a cross-CPU-model diff (run with QEMU_CPU=cortex-a76 / cortex-a72 / max):
           NLLB encode.int8 (DynamicQuantizeMatMul/MatMulInteger, integer GEMM), the first
           NLLB decoder step, and three chunks of the Nemotron INT4 encoder (MatMulNBits,
           accuracy_level 4 = int8-activation path). Saved to RAW/kernels.npz.

Outputs: arm/results/<tag>/<check>.json (in the repo) and RAW = /data/arm_check/<tag>/ (arrays,
WAVs; on the data volume, not in the repo).
"""
import argparse
import ctypes
import gc
import glob
import json
import os
import platform
import re
import subprocess
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)

NLLB_DIR = "/data/models/nllb600m-v2"
FLORES_DEV = "/data/eval/flores200/dev"
FLEURS_DIR = "/data/eval/fleurs_en_us"
CLIP = "17824557748066874904.wav"
TTS_TEXTS = "/data/tts_samples/translations.json"
SR = 16000

# research/pi5_hw.md section 1.2: /proc/cpuinfo Features of a Raspberry Pi 5 (BCM2712, A76 r4p1)
PI5_FEATURES = "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp".split()
PI5_MIDR = {"CPU implementer": "0x41", "CPU variant": "0x4", "CPU part": "0xd0b", "CPU revision": "1"}

# Linux arch/arm64/include/uapi/asm/hwcap.h, AT_HWCAP bits 0..31 and AT_HWCAP2 bits 0..30.
# Bits beyond these lists are reported as bit<N>. The decode is cross-checked against the
# kernel's (here: QEMU's) Features line in check_cpu.
HWCAP_NAMES = ["fp", "asimd", "evtstrm", "aes", "pmull", "sha1", "sha2", "crc32", "atomics", "fphp",
               "asimdhp", "cpuid", "asimdrdm", "jscvt", "fcma", "lrcpc", "dcpop", "sha3", "sm3", "sm4",
               "asimddp", "sha512", "sve", "asimdfhm", "dit", "uscat", "ilrcpc", "flagm", "ssbs", "sb",
               "paca", "pacg"]
HWCAP2_NAMES = ["dcpodp", "sve2", "sveaes", "svepmull", "svebitperm", "svesha3", "svesm4", "flagm2",
                "frint", "svei8mm", "svef32mm", "svef64mm", "svebf16", "i8mm", "bf16", "dgh", "rng", "bti",
                "mte", "ecv", "afp", "rpres", "mte3", "sme", "smei16i64", "smef64f64", "smei8i32",
                "smef16f32", "smeb16f32", "smef32f32", "smefa64"]
X86_FLAGS = ["sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512_vnni",
             "avx_vnni", "avx512_bf16", "avx512_fp16", "amx_tile", "amx_int8", "amx_bf16"]
CPU_LOG_RE = re.compile(r"cpu|cpuinfo|vendor|neon|dot|i8mm|sve|sme|kleidi|mlas|arm|fp16|bf16|avx|vnni|"
                        r"uarch|hybrid|core", re.I)


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    print("wrote", path, flush=True)


def platform_header(tag):
    d = {"tag": tag, "machine": platform.machine(), "QEMU_CPU": os.environ.get("QEMU_CPU"),
         "python": platform.python_version()}
    try:
        import onnxruntime as ort
        d["onnxruntime"] = ort.__version__
    except Exception as e:  # pragma: no cover
        d["onnxruntime"] = f"import failed: {e}"
    return d


# ------------------------------------------------------------------------------------------------ cpu
def _bits(v, names):
    out = []
    for b in range(64):
        if v >> b & 1:
            out.append(names[b] if b < len(names) else f"bit{b}")
    return out


KERNEL_NEEDLES = [b"kleidiai", b"neon_dotprod", b"neon_i8mm", b"sme2", b"qsi8d32p4x4_qai4c32p4x4_8x4_neon_dotprod",
                  b"qai8dxp4x4_qsi4c32p4x4_16x4_neon_dotprod", b"Failed to initialize PyTorch cpuinfo"]


def _scan_strings(path, needles, block=1 << 22):
    """Occurrence counts of byte strings in a binary file (chunked, overlap-safe)."""
    cnt = {n.decode(): 0 for n in needles}
    keep = max(len(n) for n in needles) - 1
    tail = b""
    with open(path, "rb") as f:
        while True:
            blk = f.read(block)
            if not blk:
                break
            buf = tail + blk
            for n in needles:
                # count matches that end inside the new block only
                start = 0
                while True:
                    i = buf.find(n, start)
                    if i < 0:
                        break
                    if i + len(n) > len(tail):
                        cnt[n.decode()] += 1
                    start = i + 1
            tail = buf[-keep:] if keep else b""
    return cnt


def _cpuinfo_first():
    txt = open("/proc/cpuinfo", encoding="utf-8", errors="replace").read()
    first = {}
    for ln in txt.split("\n\n")[0].splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            first[k.strip()] = v.strip()
    n = sum(1 for ln in txt.splitlines() if re.match(r"processor\s*:", ln))
    return first, n


def _ort_lib_version(path):
    """OrtGetApiBase()->GetVersionString() of an ONNX Runtime shared library."""
    lib = ctypes.CDLL(path)
    lib.OrtGetApiBase.restype = ctypes.POINTER(ctypes.c_void_p * 2)
    base = lib.OrtGetApiBase().contents
    return ctypes.CFUNCTYPE(ctypes.c_char_p)(base[1])().decode()


VERBOSE_SNIPPET = r"""
import sys, onnxruntime as ort
ort.set_default_logger_severity(0)
so = ort.SessionOptions(); so.log_severity_level = 0; so.log_verbosity_level = 1
so.intra_op_num_threads = 2
s = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"])
print("session ok", [i.name for i in s.get_inputs()])
"""

LIBVER_SNIPPET = r"""
import ctypes, sys, json
out = {}
for p in sys.argv[1:]:
    try:
        lib = ctypes.CDLL(p)
        lib.OrtGetApiBase.restype = ctypes.POINTER(ctypes.c_void_p * 2)
        base = lib.OrtGetApiBase().contents
        out[p] = ctypes.CFUNCTYPE(ctypes.c_char_p)(base[1])().decode()
    except Exception as e:
        out[p] = "error: %r" % (e,)
print(json.dumps(out))
"""

SHERPA_SNIPPET = r"""
import sys
sys.path.insert(0, sys.argv[1])
from s2st.asr import StreamingASR
a = StreamingASR("zipformer-20m", threads=2, debug=True)
print("sherpa recognizer ok", a.files)
"""


def check_cpu(tag, out_dir, raw_dir):
    res = platform_header(tag)
    first, nproc = _cpuinfo_first()
    res["cpuinfo_processors"] = nproc
    res["sched_affinity_cpus"] = len(os.sched_getaffinity(0))
    if platform.machine() == "aarch64":
        res["cpuinfo_first"] = {k: first.get(k) for k in ("model name", "Features", "CPU implementer",
                                                          "CPU architecture", "CPU variant", "CPU part",
                                                          "CPU revision")}
        feats = (first.get("Features") or "").split()
        libc = ctypes.CDLL(None)
        libc.getauxval.restype = ctypes.c_ulong
        libc.getauxval.argtypes = [ctypes.c_ulong]
        h1, h2 = libc.getauxval(16), libc.getauxval(26)        # AT_HWCAP, AT_HWCAP2
        dec = _bits(h1, HWCAP_NAMES) + _bits(h2, HWCAP2_NAMES)
        res["hwcap"] = {"AT_HWCAP": hex(h1), "AT_HWCAP2": hex(h2), "decoded": dec,
                        "decoded_equals_cpuinfo_features": sorted(dec) == sorted(feats)}
        res["vs_pi5"] = {"pi5_features": PI5_FEATURES,
                         "missing_vs_pi5": [f for f in PI5_FEATURES if f not in feats],
                         "extra_vs_pi5": [f for f in feats if f not in PI5_FEATURES],
                         "midr_matches_pi5_a76_r4p1": all(first.get(k) == v for k, v in PI5_MIDR.items()),
                         "has": {f: f in feats for f in ("asimddp", "fphp", "asimdhp", "i8mm", "bf16", "sve",
                                                         "sve2", "sme", "sme2", "asimdfhm")}}
    else:
        flags = set((first.get("flags") or "").split())
        res["cpuinfo_first"] = {"model name": first.get("model name"),
                                "flags_relevant": {f: f in flags for f in X86_FLAGS}}

    import onnxruntime as ort
    o = {"version": ort.__version__, "providers": ort.get_available_providers(), "device": ort.get_device()}
    if hasattr(ort, "get_build_info"):
        try:
            o["build_info"] = ort.get_build_info()
        except Exception as e:
            o["build_info"] = f"error: {e}"
    if hasattr(ort, "get_ep_devices"):
        devs = []
        try:
            for d in ort.get_ep_devices():
                e = {"ep_name": getattr(d, "ep_name", None), "ep_vendor": getattr(d, "ep_vendor", None)}
                for k in ("ep_metadata", "ep_options"):
                    try:
                        e[k] = dict(getattr(d, k))
                    except Exception:
                        e[k] = str(getattr(d, k, None))
                hw = getattr(d, "device", None)
                if hw is not None:
                    e["device"] = {}
                    for k in ("type", "vendor", "vendor_id", "device_id"):
                        v = getattr(hw, k, None)
                        e["device"][k] = v if isinstance(v, (int, str, type(None))) else str(v)
                    try:
                        e["device"]["metadata"] = dict(hw.metadata)
                    except Exception:
                        e["device"]["metadata"] = str(getattr(hw, "metadata", None))
                devs.append(e)
        except Exception as ex:
            devs = f"error: {ex}"
        o["ep_devices"] = devs
    res["onnxruntime_py"] = o

    # VERBOSE log of a session creation (a small real model: the zipformer-20m joiner)
    model = sorted(glob.glob("/data/models/asr/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/joiner*.onnx"))
    if model:
        r = subprocess.run([sys.executable, "-c", VERBOSE_SNIPPET, model[0]], capture_output=True, text=True)
        log = (r.stdout + r.stderr).splitlines()
        with open(os.path.join(raw_dir, "ort_verbose_session.log"), "w", encoding="utf-8") as f:
            f.write("\n".join(log))
        res["ort_verbose_session"] = {"model": model[0], "returncode": r.returncode, "log_lines": len(log),
                                      "warning_or_error_lines": [ln for ln in log if "[W:" in ln or "[E:" in ln],
                                      "cpuinfo_init_failed_warning": any("Failed to initialize PyTorch cpuinfo" in ln
                                                                         for ln in log),
                                      "cpu_related_lines": [ln for ln in log if CPU_LOG_RE.search(ln)][:80],
                                      "full_log": os.path.join(raw_dir, "ort_verbose_session.log")}

    # ONNX Runtime builds bundled by sherpa-onnx and moonshine-voice: every shared library in
    # their package folders that exports OrtGetApiBase, with its GetVersionString()
    import onnxruntime as _o
    site = os.path.dirname(os.path.dirname(_o.__file__))
    libs = sorted(p for pat in ("sherpa*", "moonshine*") for p in glob.glob(os.path.join(site, pat, "**", "*.so*"),
                                                                           recursive=True)
                  if os.path.isfile(p) and "providers_shared" not in p)
    r = subprocess.run([sys.executable, "-c", LIBVER_SNIPPET] + libs, capture_output=True, text=True)
    try:
        allv = json.loads(r.stdout.strip().splitlines()[-1]) if libs else {}
        res["bundled_ort_versions"] = {os.path.relpath(p, site): v for p, v in allv.items()
                                       if not str(v).startswith("error")}
        res["bundled_libs_without_ort_api"] = sorted(os.path.relpath(p, site) for p, v in allv.items()
                                                     if str(v).startswith("error"))
    except Exception:
        res["bundled_ort_versions"] = {"error": (r.stdout + r.stderr)[-2000:]}

    # Which ARM kernel families are compiled into each ORT binary (byte-string scan; names of
    # KleidiAI micro-kernels survive in the binaries as strings when they are built in)
    bins = sorted(set(glob.glob(os.path.join(os.path.dirname(_o.__file__), "capi", "*.so*")) +
                      [p for p in libs if "onnxruntime" in os.path.basename(p) or "moonshine.so" in p]))
    res["ort_binary_kernel_strings"] = {os.path.relpath(p, site): _scan_strings(p, KERNEL_NEEDLES) for p in bins
                                        if "providers_shared" not in p}

    # sherpa-onnx recognizer creation with debug=True: what it prints (model meta, config, warnings)
    r = subprocess.run([sys.executable, "-c", SHERPA_SNIPPET, PROJECT], capture_output=True, text=True)
    log = (r.stdout + r.stderr).splitlines()
    with open(os.path.join(raw_dir, "sherpa_debug.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    res["sherpa_debug"] = {"returncode": r.returncode, "log_lines": len(log),
                           "cpu_related_lines": [ln for ln in log if CPU_LOG_RE.search(ln)][:60],
                           "full_log": os.path.join(raw_dir, "sherpa_debug.log")}
    versions = {}
    for mod in ("numpy", "sherpa_onnx", "sentencepiece", "soundfile", "soxr", "aiohttp", "psutil",
                "moonshine_voice", "sounddevice"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "?")
        except Exception as e:
            versions[mod] = f"import failed: {type(e).__name__}: {e}"
    try:
        from importlib.metadata import version
        versions["piper-tts"] = version("piper-tts")
        versions["moonshine-voice"] = version("moonshine-voice")
    except Exception as e:
        versions["piper-tts"] = f"? {e}"
    r = subprocess.run(["espeak-ng", "--version"], capture_output=True, text=True)
    versions["espeak-ng"] = r.stdout.strip()
    res["versions"] = versions
    dump(os.path.join(out_dir, "cpu.json"), res)


# ------------------------------------------------------------------------------------------------ mt
class StepRecorder:
    """Wraps the NLLB step session: keeps (argmax kept-index ids, best logit) of every call."""

    def __init__(self, sess):
        self.sess, self.ids, self.best = sess, [], []

    def run(self, names, feed):
        res = self.sess.run(names, feed)
        self.ids.append(np.asarray(res[0])[:, 0].copy())
        self.best.append(np.asarray(res[1])[:, 0].astype(np.float64).copy())
        return res

    def __getattr__(self, k):
        return getattr(self.sess, k)


class EncRecorder:
    def __init__(self, sess):
        self.sess, self.last = sess, None

    def run(self, names, feed):
        res = self.sess.run(names, feed)
        self.last = [np.asarray(a).copy() for a in res]
        return res

    def __getattr__(self, k):
        return getattr(self.sess, k)


def mt_name(engine="ort2", model_dir=NLLB_DIR, variant=".int8"):
    """Result name of an mt run: 'mt' for the task's configuration (ort2, nllb600m-v2, .int8)."""
    if (engine, model_dir, variant) == ("ort2", NLLB_DIR, ".int8"):
        return "mt"
    return f"mt_{engine}_{os.path.basename(model_dir.rstrip('/'))}{variant.replace('.', '_')}"


def check_mt(tag, out_dir, raw_dir, n=3, threads=4, opt_level="all", engine="ort2", model_dir=NLLB_DIR,
             variant=".int8"):
    """opt_level='basic' rebuilds both sessions with ORT_ENABLE_BASIC (same graph and weights, no
    DynamicQuantizeMatMul/MatMulIntegerToFloat fusion): a same-platform control for how much a
    change of float operation order alone moves the int8 outputs. engine='ort3' runs
    s2st.mt_nllb_ort3.NLLBMultiORT3 (the engine s2st/device.py uses) on a format-3 directory, e.g.
    /data/models/nllb600m-v3t with variant .int8 or .int4 (step graph; the encoder stays .int8)."""
    import onnxruntime as ort
    from s2st.mt_nllb_ort2 import TARGETS, NLLBMultiORT2
    eng = [ln.rstrip("\n") for ln in open(os.path.join(FLORES_DEV, "eng_Latn.dev"), encoding="utf-8")][:n]
    name = mt_name(engine, model_dir, variant)
    res = platform_header(tag)
    res.update(engine=engine, model_dir=model_dir, variant=variant, threads=threads, langs=TARGETS,
               graph_optimization=opt_level, source=f"{FLORES_DEV}/eng_Latn.dev lines 0..{n - 1}", sentences=[])
    if engine == "ort3":
        from s2st.mt_nllb_ort3 import NLLBMultiORT3
        mt = NLLBMultiORT3(model_dir, threads=threads, variant=variant)
    else:
        mt = NLLBMultiORT2(model_dir=model_dir, threads=threads, variant=variant)
    if opt_level != "all":
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = {"basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                                       "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED}[opt_level]
        so.add_session_config_entry("session.intra_op.allow_spinning", "1")
        mt.s_enc = ort.InferenceSession(os.path.join(model_dir, "encode.int8.onnx"), so, providers=["CPUExecutionProvider"])
        mt.s_step = ort.InferenceSession(os.path.join(model_dir, f"step{variant}.onnx"), so,
                                         providers=["CPUExecutionProvider"])
    rec, enc = StepRecorder(mt.s_step), EncRecorder(mt.s_enc)
    mt.s_step, mt.s_enc = rec, enc
    for i, s in enumerate(eng):
        rec.ids, rec.best = [], []
        per = {l: {"steps": []} for l in TARGETS}
        st = {"call": None, "j": 0}

        def on_step(lang, ids, done):
            c = len(rec.ids) - 1
            if c != st["call"]:
                st["call"], st["j"] = c, 0
            j = st["j"]
            st["j"] += 1
            per[lang]["steps"].append([int(rec.ids[c][j]), float(rec.best[c][j])])
            if done:
                per[lang]["ids"] = [int(t) for t in ids]

        out, stats = mt.translate(s, langs=TARGETS, return_stats=True, on_step=on_step)
        for l in TARGETS:
            per[l]["text"] = out[l]
            per[l]["stop"] = stats["stop"][l]
            per[l]["n_tokens"] = len(per[l].get("ids", []))
        cross_name = "mt_cross" if name == "mt" else f"{name}_cross"
        np.savez_compressed(os.path.join(raw_dir, f"{cross_name}_{i}.npz"), *enc.last)
        res["sentences"].append({"i": i, "src": s, "src_ids": [int(t) for t in mt.src_ids(s)],
                                 "start_step": {"id": int(rec.ids[0][0]), "best": float(rec.best[0][0])},
                                 "decode_steps": stats["steps"], "out": per})
        print(f"[mt] sentence {i}: " + " | ".join(f"{l}:{per[l]['n_tokens']}" for l in TARGETS), flush=True)
    dump(os.path.join(out_dir, f"{name}.json"), res)


# ------------------------------------------------------------------------------------------------ tts
def audio_stats(a, sr):
    x = np.asarray(a, np.float64) / 32768.0
    if not len(x):
        return {"samples": 0, "seconds": 0.0, "peak": 0.0, "rms": 0.0, "nonsilent_frac": 0.0}
    fl = max(1, int(0.02 * sr))
    nf = len(x) // fl
    fr = x[:nf * fl].reshape(nf, fl) if nf else x[None]
    rms_f = np.sqrt((fr ** 2).mean(axis=1))
    return {"samples": int(len(x)), "seconds": round(len(x) / sr, 4), "peak": round(float(np.abs(x).max()), 4),
            "rms": round(float(np.sqrt((x ** 2).mean())), 5), "nonsilent_frac": round(float((rms_f > 0.01).mean()), 3)}


def check_tts(tag, out_dir, raw_dir, threads=4, espeak=False):
    from s2st import tts as T
    texts = json.load(open(TTS_TEXTS, encoding="utf-8"))
    res = platform_header(tag)
    res.update(threads=threads, text_source=f"{TTS_TEXTS} hyp[lang][0] (NLLB int8 on x86 of: {texts['eng'][0]!r})",
               voices=[])
    todo = []
    for variant, table in (("primary", T.PRIMARY), ("fast", T.FAST)) + ((("espeak", T.ESPEAK_VOICE),) if espeak else ()):
        for lang, vid in table.items():
            hit = next((t for t in todo if t["voice"] == vid), None)
            if hit:
                hit["variants"].append(variant)
            else:
                todo.append({"lang": lang, "voice": vid, "variants": [variant]})
    os.makedirs(os.path.join(raw_dir, "tts"), exist_ok=True)
    for t in todo:
        text = texts["hyp"][t["lang"]][0]
        r = dict(t, text=text)
        try:
            v = T.Voice(t["lang"], voice=t["voice"], threads=threads)
            a, sr = v.synth(text)
            r.update(ok=bool(len(a)) and float(np.abs(a).max()) > 0, sample_rate=sr, **audio_stats(a, sr),
                     engine=v.engine, info=v.info)
            mp = getattr(v.backend, "missing_phonemes", None) or getattr(v.backend, "missing_chars", None)
            if mp:
                r["missing_symbols"] = mp
            if getattr(v.backend, "latin_runs", 0):
                r["latin_runs_espeak"] = v.backend.latin_runs
            wav = os.path.join(raw_dir, "tts", t["voice"].replace(":", "_") + ".wav")
            T.write_wav(wav, a, sr)
            r["wav"] = wav
            del v
        except Exception as e:
            r.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
        gc.collect()
        print(f"[tts] {t['voice']:<36} {'OK ' if r.get('ok') else 'FAIL'} {r.get('seconds', '')}", flush=True)
        res["voices"].append(r)
    res["n_ok"] = sum(1 for r in res["voices"] if r.get("ok"))
    res["n"] = len(res["voices"])
    dump(os.path.join(out_dir, "tts.json"), res)


# ------------------------------------------------------------------------------------------------ asr
def _norm_words(s):
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("-", " ")).split()


def _edits(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def load_clip():
    import soundfile as sf
    ref = None
    for ln in open(os.path.join(FLEURS_DIR, "index.jsonl"), encoding="utf-8"):
        d = json.loads(ln)
        if d["wav"] == CLIP:
            ref = d
            break
    x, sr = sf.read(os.path.join(FLEURS_DIR, "wav", CLIP), dtype="float32", always_2d=True)
    assert sr == SR, sr
    return x.mean(axis=1).astype(np.float32), ref


def check_asr(tag, out_dir, raw_dir, models=None, threads=4, lead_s=0.5, tail_s=1.0, chunk_ms=100):
    from s2st.asr import MODELS, StreamingASR
    x, ref = load_clip()
    audio = np.concatenate([np.zeros(int(lead_s * SR), np.float32), x, np.zeros(int(tail_s * SR), np.float32)])
    chunk = int(chunk_ms * SR / 1000)
    names = models or list(MODELS)
    path = os.path.join(out_dir, "asr.json")
    res = platform_header(tag)
    if models and os.path.exists(path):        # partial re-run: keep the other models' entries
        old = json.load(open(path, encoding="utf-8"))
        if old.get("tag") == tag:
            res = old
    res.update(clip=os.path.join(FLEURS_DIR, "wav", CLIP), clip_seconds=round(len(x) / SR, 3),
               clip_peak=round(float(np.abs(x).max()), 4), reference=ref["text"] if ref else None,
               feed={"lead_s": lead_s, "tail_s": tail_s, "chunk_ms": chunk_ms, "agc": False}, threads=threads)
    res.setdefault("models", {})
    for name in names:
        r = {"kind": MODELS[name]["kind"]}
        try:
            asr = StreamingASR(name, threads=threads)
            ev = []
            for k in range(0, len(audio), chunk):
                ev += asr.accept(audio[k:k + chunk])
            ev += asr.finish()
            finals = [e for e in ev if e["type"] == "final"]
            text = " ".join(e["text"] for e in finals).strip()
            words = [w for e in finals for w in (e.get("words") or [])]
            hw, rw = _norm_words(text), _norm_words(ref["text"]) if ref else []
            r.update(ok=bool(text), text=text, n_partials=sum(e["type"] == "partial" for e in ev),
                     n_finals=len(finals), final_t_audio=[e["t_audio"] for e in finals],
                     words=words or None, word_errors_vs_ref=_edits(rw, hw) if rw else None, ref_words=len(rw),
                     info=asr.info(), files=getattr(asr, "files", None) or getattr(asr, "dir", None))
            del asr
        except Exception as e:
            r.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
        gc.collect()
        print(f"[asr] {name:<22} {'OK ' if r.get('ok') else 'FAIL'} errs={r.get('word_errors_vs_ref')} "
              f"| {r.get('text') or r.get('error')}", flush=True)
        res["models"][name] = r
        dump(path, res)


# ------------------------------------------------------------------------------------------------ kernels
def check_kernels(tag, out_dir, raw_dir, threads=4):
    """Raw outputs of graphs whose ORT kernels depend on CPU features (for a cross-CPU diff)."""
    import onnxruntime as ort
    from s2st.mt_nllb_ort2 import NLLBMultiORT2
    arrays, res = {}, platform_header(tag)
    eng = open(os.path.join(FLORES_DEV, "eng_Latn.dev"), encoding="utf-8").readline().rstrip("\n")
    mt = NLLBMultiORT2(model_dir=NLLB_DIR, threads=threads, variant=".int8")
    src = mt.src_ids(eng)
    cross = mt.s_enc.run(None, {"emb": mt._embed(src)[None]})
    for k, a in enumerate(cross):
        arrays[f"nllb_cross_{k}"] = a
    feed = {"x": mt._embed([mt.start])[None], "pos0": np.array(0, np.int64)}
    feed.update(zip(mt.ck_names + mt.cv_names, cross))
    empty = np.zeros((1, mt.H, 0, mt.dh), np.float32)
    for nm in mt.pk_names + mt.pv_names:
        feed[nm] = empty
    step = mt.s_step.run(mt.out_names, feed)
    arrays["nllb_step0_best"], arrays["nllb_step0_ids"] = step[1], step[0]
    ops = {}
    for g in ("encode.int8.onnx", "step.int8.onnx"):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.optimized_model_filepath = os.path.join(raw_dir, "opt_" + g)
        so.intra_op_num_threads = 1
        ort.InferenceSession(os.path.join(NLLB_DIR, g), so, providers=["CPUExecutionProvider"])
        ops[g] = _op_histogram(so.optimized_model_filepath)
        for f in glob.glob(so.optimized_model_filepath + "*"):
            os.remove(f)
    res["nllb_optimized_op_types"] = ops
    del mt
    gc.collect()

    from s2st.asr import StreamingASR
    asr = StreamingASR("nemotron-int4", threads=threads)
    rec = EncRecorder(asr.encoder)
    outs = []
    orig_run = rec.run

    def run(names, feed):
        r = orig_run(names, feed)
        if len(outs) < 3:
            outs.append(np.asarray(r[0]).copy())
        return r
    rec.run = run
    asr.encoder = rec
    x, _ = load_clip()
    audio = np.concatenate([np.zeros(int(0.5 * SR), np.float32), x])
    k = 0
    while len(outs) < 3 and k < len(audio):
        asr.accept(audio[k:k + 1600])
        k += 1600
    for i, a in enumerate(outs):
        arrays[f"int4_enc_{i}"] = a
    res["int4_dir"] = asr.dir
    res["int4_encoder_op_types"] = _op_histogram_session(asr.dir, "encoder.onnx")
    np.savez_compressed(os.path.join(raw_dir, "kernels.npz"), **arrays)
    res["arrays"] = {k: list(v.shape) for k, v in arrays.items()}
    res["raw"] = os.path.join(raw_dir, "kernels.npz")
    dump(os.path.join(out_dir, "kernels.json"), res)


def _op_histogram(path):
    """Op types of a saved (optimized) ONNX model, read without the onnx package: the protobuf
    is parsed just enough to count NodeProto.op_type strings (field 4 of NodeProto)."""
    try:
        import onnx  # noqa: F401  (x86 dev image only)
        m = onnx.load(path, load_external_data=False)
        hist = {}
        for n in m.graph.node:
            key = f"{n.domain + ':' if n.domain else ''}{n.op_type}"
            hist[key] = hist.get(key, 0) + 1
        return dict(sorted(hist.items()))
    except ImportError:
        return _op_histogram_raw(path)


def _varint(b, i):
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return v, i


def _fields(b, i, end):
    while i < end:
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            _, i = _varint(b, i)
            yield f, wt, None
        elif wt == 1:
            i += 8
        elif wt == 2:
            ln, i = _varint(b, i)
            yield f, wt, (i, i + ln)
            i += ln
        elif wt == 5:
            i += 4
        else:
            raise ValueError(f"wire type {wt}")


def _op_histogram_raw(path):
    b = open(path, "rb").read()
    hist = {}
    for f, wt, span in _fields(b, 0, len(b)):
        if f != 7 or wt != 2:                      # ModelProto.graph
            continue
        for g, gwt, gspan in _fields(b, span[0], span[1]):
            if g != 1 or gwt != 2:                 # GraphProto.node
                continue
            op, dom = None, ""
            for h, hwt, hspan in _fields(b, gspan[0], gspan[1]):
                if h == 4 and hwt == 2:
                    op = b[hspan[0]:hspan[1]].decode()
                elif h == 7 and hwt == 2:
                    dom = b[hspan[0]:hspan[1]].decode()
            key = f"{dom + ':' if dom else ''}{op}"
            hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items()))


def _op_histogram_session(d, name):
    try:
        return _op_histogram(os.path.join(d, name))
    except Exception as e:
        return f"error: {e}"


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="e.g. arm64-a76, x86")
    ap.add_argument("--checks", default="cpu,mt,tts,asr,kernels")
    ap.add_argument("--asr-models", default=None, help="comma list (default: all of s2st.asr.MODELS)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--espeak", action="store_true", help="tts: also the espeak-ng CLI voices")
    ap.add_argument("--mt-engine", default="ort2", choices=["ort2", "ort3"])
    ap.add_argument("--mt-dir", default=NLLB_DIR)
    ap.add_argument("--mt-variant", default=".int8", help="step graph variant (.int8, .int4, '')")
    ap.add_argument("--mt-opt-level", default="all", choices=["all", "extended", "basic"],
                    help="mt: ORT graph optimization level (control experiment; the engine uses all)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--raw", default="/data/arm_check")
    a = ap.parse_args()
    out_dir, raw_dir = os.path.join(a.out, a.tag), os.path.join(a.raw, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    for c in a.checks.split(","):
        print(f"=== {c} ({a.tag}, machine {platform.machine()}, QEMU_CPU={os.environ.get('QEMU_CPU')})", flush=True)
        if c == "cpu":
            check_cpu(a.tag, out_dir, raw_dir)
        elif c == "mt":
            check_mt(a.tag, out_dir, raw_dir, threads=a.threads, opt_level=a.mt_opt_level, engine=a.mt_engine,
                     model_dir=a.mt_dir, variant=a.mt_variant)
        elif c == "tts":
            check_tts(a.tag, out_dir, raw_dir, threads=a.threads, espeak=a.espeak)
        elif c == "asr":
            check_asr(a.tag, out_dir, raw_dir, models=a.asr_models.split(",") if a.asr_models else None,
                      threads=a.threads)
        elif c == "kernels":
            check_kernels(a.tag, out_dir, raw_dir, threads=a.threads)
        else:
            raise SystemExit(f"unknown check {c}")


if __name__ == "__main__":
    main()
