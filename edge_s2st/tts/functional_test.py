"""Functional test + character/phoneme coverage for the TTS stage (no timing measured here).

1. Translate 3 English sentences with NLLBMultiORT2 (int8) into the 10 targets, synthesize each
   with the primary, fast and espeak voice of the language, write WAVs to
   /data/tts_samples/<lang>/<variant>_<i>.wav and report duration, RMS, peak and the fraction of
   non-silent 20 ms frames.
2. Coverage, on FLORES-200 dev references (997 lines) and NLLB outputs for FLORES dev sentences:
   - MMS voices: characters missing from the voice vocab (dropped by the tokenizer), raw and after
     s2st.tts.mms_prenormalize (number spelling + out-of-vocab character rescue)
   - Piper voices: espeak-ng voice availability, espeak phonemes missing from the voice's
     phoneme_id_map, and how often espeak switches to another language's rules ("(en)" flags)
   - espeak CLI voices: availability
Writes /data/tts_samples/functional_report.json and edge_s2st/tts/coverage.json; caches the
translations in /data/tts_samples/translations.json and /data/tts_samples/nllb_flores_dev.json
(the latter is also the fixed text set of bench/tts_speed.py).

usage: python tts/functional_test.py [--n-flores 100] [--threads 4]
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
from s2st.tts import (ESPEAK, MMS_ISO, MMS_LATIN_FOREIGN, PIPER_KEYS, TARGETS, MMSFrontend, Voice,  # noqa: E402
                      mms_prenormalize, split_sentences, write_wav, MODEL_ROOT, _LATIN_RUN)

OUT = "/data/tts_samples"
FLORES = "/data/eval/flores200/dev"
NLLB_DIR = "/data/models/nllb600m-v2"
ENGLISH = [
    "Good morning, and welcome to the conference.",
    "Our next speaker will talk about clean water for 2,500 villages.",
    "Please ask your questions at the end of the session.",
]


def nllb(threads):
    from s2st.mt_nllb_ort2 import NLLBMultiORT2
    return NLLBMultiORT2(model_dir=NLLB_DIR, threads=threads, variant=".int8")


def cached_translations(path, sentences, threads, meta):
    if os.path.exists(path):
        d = json.load(open(path, encoding="utf-8"))
        if d.get("eng") == sentences:
            return d
    mt = nllb(threads)
    hyp = {l: [] for l in TARGETS}
    for i, s in enumerate(sentences):
        out = mt.translate(s, langs=TARGETS)
        for l in TARGETS:
            hyp[l].append(out[l])
        if (i + 1) % 10 == 0:
            print(f"  translated {i + 1}/{len(sentences)}", flush=True)
    d = dict(meta, eng=sentences, hyp=hyp, mt={"class": "s2st.mt_nllb_ort2.NLLBMultiORT2", "model_dir": NLLB_DIR,
                                               "variant": ".int8", "decoding": "greedy"})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(d, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return d


def flores_dev_set(n):
    eng = [l.rstrip("\n") for l in open(os.path.join(FLORES, "eng_Latn.dev"), encoding="utf-8")]
    return list(range(n)), [eng[i] for i in range(n)]


def audio_stats(a, sr):
    x = a.astype(np.float64) / 32768.0
    if len(x) == 0:
        return {"seconds": 0.0, "rms": 0.0, "peak": 0.0, "nonsilent_frac": 0.0}
    fl = max(1, int(0.02 * sr))
    nf = len(x) // fl
    fr = x[:nf * fl].reshape(nf, fl) if nf else x[None]
    frms = np.sqrt((fr ** 2).mean(axis=1))
    return {"seconds": round(len(x) / sr, 3), "rms": round(float(np.sqrt((x ** 2).mean())), 4),
            "peak": round(float(np.abs(x).max()), 4), "nonsilent_frac": round(float((frms > 0.01).mean()), 3)}


def mms_coverage(lang, iso, texts):
    fe = MMSFrontend(os.path.join(MODEL_ROOT, lang, f"mms-{iso}"))
    out = {}
    for name, lines in texts.items():
        raw, after, total, digits = Counter(), Counter(), 0, 0
        lines_raw_loss, latin_spoken, latin_lines = 0, 0, 0
        for t in lines:
            n = fe.normalize_text(t) if fe.normalize else t
            total += sum(1 for c in n if not c.isspace())
            digits += sum(1 for c in t if c.isdigit())
            miss = [c for c in n if c not in fe.encoder and not c.isspace()]
            raw.update(miss)
            lines_raw_loss += bool([c for c in miss if not unicodedata.category(c).startswith(("P", "S", "Z"))])
            rest = t
            if iso in MMS_LATIN_FOREIGN:          # Latin runs are spoken by espeak-ng English (mms_latin='espeak')
                k = sum(ch.isalpha() for m in _LATIN_RUN.finditer(t) for ch in m.group(0))
                latin_spoken += k
                latin_lines += bool(k)
                rest = _LATIN_RUN.sub(" ", t)
            p = mms_prenormalize(iso, rest, fe)
            n2 = fe.normalize_text(p) if fe.normalize else p
            after.update(c for c in n2 if c not in fe.encoder and not c.isspace())

        def fmt(cnt):
            return [{"char": c, "U+": f"{ord(c):04X}", "name": unicodedata.name(c, "?"),
                     "category": unicodedata.category(c), "count": k} for c, k in cnt.most_common()]
        letters = lambda cnt: sum(k for c, k in cnt.items() if not unicodedata.category(c).startswith(("P", "S", "Z")))
        out[name] = {"lines": len(lines), "nonspace_chars": total, "digits_in_text": digits,
                     "dropped_raw_total": sum(raw.values()), "dropped_raw_letters_marks_digits": letters(raw),
                     "lines_losing_letters_marks_digits_raw": lines_raw_loss,
                     "latin_letters_spoken_by_espeak_fallback": latin_spoken,
                     "lines_with_latin_runs": latin_lines,
                     "dropped_after_prenormalize_total": sum(after.values()),
                     "dropped_after_prenormalize_letters_marks_digits": letters(after),
                     "missing_raw": fmt(raw), "missing_after_prenormalize": fmt(after)}
    return {"vocab_size": len(fe.encoder), "blank_token": fe.blank, "texts": out}


def piper_coverage(lang, key, texts):
    from piper_tts import espeakbridge
    from piper_tts.config import PiperConfig
    from piper_tts.phonemize_espeak import ESPEAK_DATA_DIR, ESPEAK_LOCK
    from piper_tts.voice import PiperVoice
    cfg = PiperConfig.from_dict(json.load(open(os.path.join(MODEL_ROOT, lang, f"{key}.onnx.json"), encoding="utf-8")))
    pv = PiperVoice(session=None, config=cfg)
    pv.phonemize("a")                                   # initializes the bundled espeak-ng
    ok = True
    try:
        with ESPEAK_LOCK:
            espeakbridge.set_voice(cfg.espeak_voice)
    except Exception:
        ok = False
    out = {"espeak_voice": cfg.espeak_voice, "phoneme_type": cfg.phoneme_type.value, "espeak_voice_available": ok,
           "espeak_data": str(ESPEAK_DATA_DIR), "texts": {}}
    for name, lines in texts.items():
        miss, nph, switches, sw_lines = Counter(), 0, Counter(), 0
        for t in lines:
            for sent in pv.phonemize(t):
                nph += len(sent)
                miss.update(p for p in sent if p not in cfg.phoneme_id_map)
            with ESPEAK_LOCK:
                espeakbridge.set_voice(cfg.espeak_voice)
                clauses = espeakbridge.get_phonemes(t)
            flags = [f for ph, _, _ in clauses for f in re.findall(r"\(([a-z][a-z-]*)\)", ph)]
            switches.update(flags)
            sw_lines += bool(flags)
        out["texts"][name] = {"lines": len(lines), "phonemes": nph, "missing_phonemes_total": sum(miss.values()),
                              "missing_phonemes": [{"phoneme": p, "U+": " ".join(f"{ord(c):04X}" for c in p),
                                                    "count": k} for p, k in miss.most_common()],
                              "language_switch_flags": dict(switches.most_common()),
                              "lines_with_language_switch": sw_lines}
    return out


def espeak_cli_available():
    import subprocess
    r = subprocess.run(["espeak-ng", "--voices"], capture_output=True, text=True).stdout
    names = {ln.split()[1] for ln in r.splitlines()[1:] if len(ln.split()) > 1}
    return {l: {"voice": ESPEAK.get(l), "available": ESPEAK.get(l) in names} for l in TARGETS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-flores", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tr = cached_translations(os.path.join(OUT, "translations.json"), ENGLISH, args.threads, {"what": "functional test sentences"})
    idx, eng = flores_dev_set(args.n_flores)
    fl = cached_translations(os.path.join(OUT, "nllb_flores_dev.json"), eng, args.threads,
                             {"what": "NLLB int8 outputs for FLORES-200 dev sentences", "flores_dev_idx": idx})
    report = {"english": ENGLISH, "translations": tr["hyp"], "synthesis": {}, "coverage": {}}

    # 1. synthesis
    for lang in TARGETS:
        report["synthesis"][lang] = {}
        for variant in ("primary", "fast", "espeak"):
            try:
                v = Voice(lang, variant, threads=args.threads)
            except ValueError as e:
                report["synthesis"][lang][variant] = {"error": str(e)}
                continue
            items = []
            for i, text in enumerate(tr["hyp"][lang]):
                a, sr = v.synth(text)
                p = os.path.join(OUT, lang, f"{variant}_{i}.wav")
                write_wav(p, a, sr)
                items.append(dict(audio_stats(a, sr), text=text, wav=p, sentences=len(split_sentences(text))))
            ent = {"voice": v.voice_id, "info": v.info, "items": items}
            if v.engine == "mms":
                ent["chars_dropped"] = dict(v.backend.missing_chars)
            if v.engine == "piper":
                ent["phonemes_missing"] = dict(v.backend.missing_phonemes)
            report["synthesis"][lang][variant] = ent
            print(lang, variant, v.voice_id, [(it["seconds"], it["rms"], it["nonsilent_frac"]) for it in items], flush=True)

    # 2. coverage
    texts_for = lambda lang: {
        "flores_dev_refs": [l.rstrip("\n") for l in open(os.path.join(FLORES, f"{lang}.dev"), encoding="utf-8")],
        f"nllb_int8_flores_dev_first{len(idx)}": fl["hyp"][lang],
        "nllb_int8_test_sentences": tr["hyp"][lang]}
    cov = {"mms": {}, "piper": {}, "espeak_cli": espeak_cli_available()}
    for lang, iso in MMS_ISO.items():
        cov["mms"][iso] = mms_coverage(lang, iso, texts_for(lang))
        t = cov["mms"][iso]["texts"]
        print("mms", iso, {k: (v["dropped_raw_letters_marks_digits"], v["dropped_after_prenormalize_letters_marks_digits"],
                               v["nonspace_chars"]) for k, v in t.items()}, flush=True)
    for lang, keys in PIPER_KEYS.items():
        for key in keys:
            cov["piper"][key] = piper_coverage(lang, key, texts_for(lang))
            t = cov["piper"][key]["texts"]
            print("piper", key, cov["piper"][key]["espeak_voice_available"],
                  {k: (v["missing_phonemes_total"], v["phonemes"], v["lines_with_language_switch"]) for k, v in t.items()},
                  flush=True)
    report["coverage"] = cov
    json.dump(report, open(os.path.join(OUT, "functional_report.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    json.dump(cov, open(os.path.join(HERE, "coverage.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", os.path.join(OUT, "functional_report.json"), "and tts/coverage.json")


if __name__ == "__main__":
    main()
