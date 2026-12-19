"""Diff the functional-check results of two platforms (arm/functional_check.py outputs).

  python arm/compare.py --a x86 --b arm64-a76                      # mt, tts, asr, cpu summary
  python arm/compare.py --kernels arm64-a76,arm64-a72,arm64-max,x86 # cross-CPU-model raw outputs

Reads arm/results/<tag>/*.json and the raw arrays / WAVs in /data/arm_check/<tag>/ (so run it in
a container with the edge-s2st volume at /data). Writes arm/results/compare_<a>_vs_<b>.json or
arm/results/kernels_compare.json and prints a summary. No timings anywhere.
"""
import argparse
import json
import os
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
RAW = "/data/arm_check"
VOCAB = "/data/models/nllb600m-v2/vocab.json"


def load(tag, check):
    p = os.path.join(RES, tag, f"{check}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def arr_diff(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "same_shape": False}
    d = np.abs(a - b)
    den = float(np.abs(a).max()) or 1.0
    fa, fb = a.ravel(), b.ravel()
    corr = float(np.corrcoef(fa, fb)[0, 1]) if fa.std() > 0 and fb.std() > 0 else None
    ms = float((a ** 2).mean())
    return {"bitwise_identical": bool(np.array_equal(a, b)), "max_abs_diff": float(d.max()),
            "rel_rms": float(np.sqrt((d ** 2).mean() / ms)) if ms > 0 else None,
            "mean_abs_diff": float(d.mean()), "max_abs_diff_rel_to_max_abs": float(d.max()) / den,
            "frac_elements_differing": float((d > 0).mean()), "corr": corr}


def read_wav(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64), w.getframerate()


# ------------------------------------------------------------------------------------------------ mt
def compare_mt(a, b, ta, tb, name="mt"):
    cross = "mt_cross" if name == "mt" else f"{name}_cross"
    id2tok = json.load(open(VOCAB, encoding="utf-8")) if os.path.exists(VOCAB) else None
    out = {"identical": 0, "different": 0, "total": 0, "src_ids_identical": True, "items": [],
           "differences": []}
    best_d = []
    for sa, sb in zip(a["sentences"], b["sentences"]):
        if sa["src_ids"] != sb["src_ids"]:
            out["src_ids_identical"] = False
        enc = None
        pa, pb = os.path.join(RAW, ta, f"{cross}_{sa['i']}.npz"), os.path.join(RAW, tb, f"{cross}_{sb['i']}.npz")
        if os.path.exists(pa) and os.path.exists(pb):
            za, zb = np.load(pa), np.load(pb)
            ds = [arr_diff(za[k], zb[k]) for k in za.files]
            enc = {"arrays": len(ds), "bitwise_identical": all(d.get("bitwise_identical") for d in ds),
                   "max_abs_diff": max(d["max_abs_diff"] for d in ds),
                   "max_rel": max(d["max_abs_diff_rel_to_max_abs"] for d in ds),
                   "min_corr": min(d["corr"] for d in ds if d["corr"] is not None)}
        out["items"].append({"i": sa["i"], "encoder_cross_kv": enc,
                             "start_step_best_diff": abs(sa["start_step"]["best"] - sb["start_step"]["best"])})
        for lang, oa in sa["out"].items():
            ob = sb["out"][lang]
            out["total"] += 1
            ia, ib = oa.get("ids", []), ob.get("ids", [])
            # per-step logit agreement over the common token prefix
            n = 0
            for (ka, va), (kb, vb) in zip(oa["steps"], ob["steps"]):
                best_d.append(abs(va - vb))
                if ka != kb:
                    break
                n += 1
            if ia == ib:
                out["identical"] += 1
                continue
            out["different"] += 1
            d = next((k for k in range(min(len(ia), len(ib))) if ia[k] != ib[k]), min(len(ia), len(ib)))
            sa_d = oa["steps"][d] if d < len(oa["steps"]) else None
            sb_d = ob["steps"][d] if d < len(ob["steps"]) else None
            piece = (lambda ids: [id2tok[t] for t in ids]) if id2tok else (lambda ids: ids)
            out["differences"].append({
                "sentence": sa["i"], "lang": lang, "first_divergent_token": d,
                "len_a": len(ia), "len_b": len(ib), "stop_a": oa["stop"], "stop_b": ob["stop"],
                "context_pieces": piece(ia[max(0, d - 3):d]),
                "a_next_pieces": piece(ia[d:d + 4]), "b_next_pieces": piece(ib[d:d + 4]),
                "best_logit_at_divergence_a": sa_d[1] if sa_d else None,
                "best_logit_at_divergence_b": sb_d[1] if sb_d else None,
                "tokens_equal_after_divergence": sum(x == y for x, y in zip(ia[d:], ib[d:])),
                "text_a": oa["text"], "text_b": ob["text"]})
    if best_d:
        bd = np.asarray(best_d)
        out["best_logit_abs_diff_on_common_prefix"] = {"n_steps": int(len(bd)), "max": float(bd.max()),
                                                       "median": float(np.median(bd)), "p99": float(np.quantile(bd, 0.99))}
    return out


# ------------------------------------------------------------------------------------------------ tts
def compare_tts(a, b, ta, tb):
    vb = {v["voice"]: v for v in b["voices"]}
    out = {"voices": [], "ok_a": a.get("n_ok"), "ok_b": b.get("n_ok"), "n": a.get("n")}
    for va in a["voices"]:
        r = {"voice": va["voice"], "lang": va["lang"], "variants": va["variants"], "ok_a": va.get("ok"),
             "ok_b": vb.get(va["voice"], {}).get("ok")}
        wb = vb.get(va["voice"])
        if va.get("ok") and wb and wb.get("ok"):
            xa, sra = read_wav(va["wav"].replace(f"/{ta}/", f"/{ta}/"))
            xb, srb = read_wav(wb["wav"])
            r.update(sr=sra, samples_a=len(xa), samples_b=len(xb), same_length=len(xa) == len(xb),
                     seconds_a=round(len(xa) / sra, 3), seconds_b=round(len(xb) / srb, 3))
            n = min(len(xa), len(xb))
            if n:
                e = xa[:n] - xb[:n]
                r["bitwise_identical"] = bool(len(xa) == len(xb) and not np.any(e))
                r["max_abs_diff_int16"] = int(np.abs(e).max())
                r["corr"] = float(np.corrcoef(xa[:n], xb[:n])[0, 1]) if xa[:n].std() > 0 and xb[:n].std() > 0 else None
                pe = float((e ** 2).sum())
                r["snr_db"] = None if pe == 0 else round(10 * np.log10(float((xa[:n] ** 2).sum()) / pe), 2)
        out["voices"].append(r)
    return out


# ------------------------------------------------------------------------------------------------ asr
def compare_asr(a, b):
    out = {"models": {}}
    for name, ra in a["models"].items():
        rb = b["models"].get(name, {})
        r = {"ok_a": ra.get("ok"), "ok_b": rb.get("ok"), "text_identical": ra.get("text") == rb.get("text"),
             "errors_a": ra.get("word_errors_vs_ref"), "errors_b": rb.get("word_errors_vs_ref"),
             "n_partials_a": ra.get("n_partials"), "n_partials_b": rb.get("n_partials")}
        wa, wb = ra.get("words") or [], rb.get("words") or []
        if wa and wb:
            r["word_times_identical"] = [(w["w"], w["t_start"], w["t_end"]) for w in wa] == \
                                        [(w["w"], w["t_start"], w["t_end"]) for w in wb]
        if not r["text_identical"]:
            r["text_a"], r["text_b"] = ra.get("text"), rb.get("text")
        if not rb.get("ok"):
            r["error_b"] = rb.get("error")
        out["models"][name] = r
    out["n_text_identical"] = sum(1 for r in out["models"].values() if r["text_identical"])
    out["n"] = len(out["models"])
    return out


# ------------------------------------------------------------------------------------------------ kernels
def compare_kernels(tags):
    z = {t: np.load(os.path.join(RAW, t, "kernels.npz")) for t in tags
         if os.path.exists(os.path.join(RAW, t, "kernels.npz"))}
    ref = tags[0]
    out = {"reference": ref, "tags": list(z), "pairs": {}}
    groups = {"nllb_encoder_int8": lambda k: k.startswith("nllb_cross_"),
              "nllb_step0": lambda k: k == "nllb_step0_best",
              "nemotron_int4_encoder": lambda k: k.startswith("int4_enc_")}
    for t in z:
        if t == ref:
            continue
        pr = {}
        for g, sel in groups.items():
            keys = [k for k in z[ref].files if sel(k)]
            ds = [arr_diff(z[ref][k], z[t][k]) for k in keys if k in z[t].files]
            if not ds:
                continue
            pr[g] = {"arrays": len(ds), "bitwise_identical": all(d.get("bitwise_identical") for d in ds),
                     "max_abs_diff": max(d["max_abs_diff"] for d in ds),
                     "max_rel": max(d["max_abs_diff_rel_to_max_abs"] for d in ds),
                     "rel_rms_max": max((d["rel_rms"] for d in ds if d["rel_rms"] is not None), default=None),
                     "corr_min": min((d["corr"] for d in ds if d["corr"] is not None), default=None),
                     "frac_elements_differing": max(d["frac_elements_differing"] for d in ds)}
        if "nllb_step0_ids" in z[t].files:
            pr["nllb_step0_argmax_identical"] = bool(np.array_equal(z[ref]["nllb_step0_ids"], z[t]["nllb_step0_ids"]))
        out["pairs"][f"{ref}_vs_{t}"] = pr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="x86")
    ap.add_argument("--b", default="arm64-a76")
    ap.add_argument("--kernels", default=None, help="comma list of tags, first = reference")
    ap.add_argument("--mt-name", default="mt", help="mt result name, e.g. mt_ort3_nllb600m-v3t_int8")
    ap.add_argument("--checks", default="mt,tts,asr")
    a = ap.parse_args()
    if a.kernels:
        res = compare_kernels(a.kernels.split(","))
        p = os.path.join(RES, "kernels_compare.json")
        json.dump(res, open(p, "w", encoding="utf-8"), indent=1)
        print(json.dumps(res, indent=1))
        print("wrote", p)
        return
    res = {"a": a.a, "b": a.b}
    ca, cb = load(a.a, "cpu"), load(a.b, "cpu")
    if ca and cb:
        res["cpu"] = {"a": {k: ca.get(k) for k in ("machine", "QEMU_CPU", "onnxruntime", "bundled_ort_versions")},
                      "b": {k: cb.get(k) for k in ("machine", "QEMU_CPU", "onnxruntime", "bundled_ort_versions",
                                                   "vs_pi5", "hwcap")}}
    checks = a.checks.split(",")
    if "mt" in checks:
        x, y = load(a.a, a.mt_name), load(a.b, a.mt_name)
        if x and y:
            res["mt"] = compare_mt(x, y, a.a, a.b, a.mt_name)
            res["mt"]["name"] = a.mt_name
    for check, fn in (("tts", compare_tts), ("asr", compare_asr)):
        x, y = load(a.a, check), load(a.b, check)
        if check in checks and x and y:
            res[check] = fn(x, y, a.a, a.b) if check != "asr" else fn(x, y)
    suffix = "" if a.mt_name == "mt" else f"_{a.mt_name}"
    p = os.path.join(RES, f"compare_{a.a}_vs_{a.b}{suffix}.json")
    json.dump(res, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if "mt" in res:
        m = res["mt"]
        print(f"MT: {m['identical']}/{m['total']} identical token sequences, {m['different']} different; "
              f"src ids identical: {m['src_ids_identical']}")
        print("   per-step best-logit |diff| on common prefix:", m.get("best_logit_abs_diff_on_common_prefix"))
        for it in m["items"]:
            print("   sentence", it["i"], "encoder cross K/V:", it["encoder_cross_kv"])
        for d in m["differences"]:
            print(f"   s{d['sentence']} {d['lang']}: diverge at token {d['first_divergent_token']} "
                  f"({d['a_next_pieces']} vs {d['b_next_pieces']}), best logits "
                  f"{d['best_logit_at_divergence_a']} vs {d['best_logit_at_divergence_b']}\n      A: {d['text_a']}\n      B: {d['text_b']}")
    if "tts" in res:
        t = res["tts"]
        print(f"TTS: ok {t['ok_a']}/{t['n']} vs {t['ok_b']}/{t['n']}")
        for v in t["voices"]:
            print(f"   {v['voice']:<36} ok {v['ok_a']}/{v['ok_b']} len {v.get('samples_a')}/{v.get('samples_b')} "
                  f"identical {v.get('bitwise_identical')} corr {v.get('corr')} snr {v.get('snr_db')} maxdiff {v.get('max_abs_diff_int16')}")
    if "asr" in res:
        s = res["asr"]
        print(f"ASR: {s['n_text_identical']}/{s['n']} identical texts")
        for k, v in s["models"].items():
            print(f"   {k:<22} ok {v['ok_a']}/{v['ok_b']} same_text {v['text_identical']} "
                  f"same_word_times {v.get('word_times_identical')} errs {v['errors_a']}/{v['errors_b']}")
            if not v["text_identical"]:
                print(f"      A: {v.get('text_a')}\n      B: {v.get('text_b')}")
    print("wrote", p)


if __name__ == "__main__":
    main()
