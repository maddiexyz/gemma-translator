"""Fetch the TTS voices for the ten target languages into /data/models/tts/<nllb_lang>/.

Piper voices come from the Hugging Face repo rhasspy/piper-voices, pinned to the commit that is
`main` at fetch time. Every file is checked against voices.json (size, md5) and against the
Hugging Face LFS sha256, then hard-linked (or copied) from the HF cache (/data/hf) into a flat
per-language directory. MODEL_CARD files are stored as <voice>.MODEL_CARD.

MMS-TTS checkpoints (facebook/mms-tts-dzo, -mya, -zlm) are only downloaded here (into the HF
cache); tools/export_mms_onnx.py turns them into ONNX under /data/models/tts/<lang>/mms-<iso>/.

Writes /data/models/tts/fetch_manifest.json (ids, revisions, per-file last commit, sha256, sizes,
sample rates, licences). tools/export_mms_onnx.py and tools/make_tts_manifest (this file with
--manifest) merge it into edge_s2st/tts/MANIFEST.json.

usage: python tools/fetch_tts.py            # fetch everything (idempotent)
       python tools/fetch_tts.py --manifest # only rebuild edge_s2st/tts/MANIFEST.json
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

TTS_ROOT = os.environ.get("TTS_MODEL_DIR", "/data/models/tts")
PIPER_REPO = "rhasspy/piper-voices"
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
MANIFEST_OUT = os.path.join(PROJECT, "tts", "MANIFEST.json")

# NLLB language code -> Piper voice keys (as in voices.json)
PIPER_VOICES = {
    "npi_Deva": ["ne_NP-chitwan-medium", "ne_NP-google-x_low"],
    "urd_Arab": ["ur_PK-fasih-medium"],
    "afr_Latn": ["af_ZA-google-medium"],
    "swh_Latn": ["sw_CD-lanfrica-medium"],
    "fra_Latn": ["fr_FR-siwis-medium", "fr_FR-siwis-low"],
    "sin_Sinh": ["si_LK-google-medium"],
    "vie_Latn": ["vi_VN-vais1000-medium", "vi_VN-25hours_single-low"],
}
# NLLB language code -> (MMS iso code, HF repo)
MMS_MODELS = {
    "dzo_Tibt": ("dzo", "facebook/mms-tts-dzo"),
    "mya_Mymr": ("mya", "facebook/mms-tts-mya"),
    "zsm_Latn": ("zlm", "facebook/mms-tts-zlm"),
}
MMS_FILES = ["config.json", "vocab.json", "tokenizer_config.json", "special_tokens_map.json",
             "README.md", "model.safetensors", "pytorch_model.bin"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def link_or_copy(src, dst):
    src = os.path.realpath(src)
    if os.path.exists(dst):
        if os.path.getsize(dst) == os.path.getsize(src) and sha256(dst) == sha256(src):
            return
        os.remove(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def last_commits(api, repo, paths, revision):
    out = {}
    try:
        for info in api.get_paths_info(repo, paths, revision=revision, expand=True):
            lc = getattr(info, "last_commit", None)
            if lc is not None:
                out[info.path] = {"oid": lc.oid, "title": lc.title,
                                  "date": lc.date.isoformat() if lc.date else None}
    except Exception as e:  # informational only
        print("  last-commit lookup failed:", e, flush=True)
    return out


def card_fields(text):
    """Pull the bullet fields ('* Key: value') out of a Piper MODEL_CARD, plus a YAML front-matter
    'license:' and a '## License' section (the ur_PK-fasih card uses those instead)."""
    fields = {}
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            m = re.match(r"license\s*:\s*(\S.*)$", line.strip())
            if m:
                fields.setdefault("license", []).append(m.group(1).strip() + " (card front matter)")
    for i, line in enumerate(lines):
        m = re.match(r"\s*[*-]\s*([A-Za-z][A-Za-z _/-]*?)\s*:\s*(.+)$", line)
        if m:
            fields.setdefault(m.group(1).strip().lower(), []).append(m.group(2).strip())
        if re.match(r"#+\s*licen[cs]e\s*$", line.strip(), re.I):
            body = [l.strip() for l in lines[i + 1:i + 4] if l.strip() and not l.startswith("#")]
            if body:
                fields.setdefault("license", []).append(body[0] + " (card License section)")
    return fields


def fetch_piper(api, man):
    info = api.model_info(PIPER_REPO, files_metadata=True)
    rev = info.sha
    lfs = {s.rfilename: s for s in info.siblings}
    vj_path = hf_hub_download(PIPER_REPO, "voices.json", revision=rev)
    voices = json.load(open(vj_path, encoding="utf-8"))
    man["piper_repo"] = {"repo": PIPER_REPO, "revision": rev, "voices_json_sha256": sha256(vj_path),
                         "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    for lang, keys in PIPER_VOICES.items():
        for key in keys:
            v = voices[key]
            files = v["files"]
            commits = last_commits(api, PIPER_REPO, list(files), rev)
            ent = {"engine": "piper", "lang": lang, "voice_key": key, "repo": PIPER_REPO,
                   "revision": rev, "language": v.get("language"), "quality": v.get("quality"),
                   "num_speakers": v.get("num_speakers"), "speaker_id_map": v.get("speaker_id_map"),
                   "files": {}}
            for path, meta in files.items():
                local = hf_hub_download(PIPER_REPO, path, revision=rev)
                size = os.path.getsize(local)
                ok_md5 = (md5(local) == meta.get("md5_digest")) if meta.get("md5_digest") else None
                ok_size = size == meta.get("size_bytes") if meta.get("size_bytes") else None
                base = os.path.basename(path)
                if base == "MODEL_CARD":
                    base = f"{key}.MODEL_CARD"
                dst = os.path.join(TTS_ROOT, lang, base)
                link_or_copy(local, dst)
                digest = sha256(dst)
                sib = lfs.get(path)
                hf_sha = sib.lfs.sha256 if (sib is not None and sib.lfs is not None) else None
                if hf_sha is not None and hf_sha != digest:
                    raise RuntimeError(f"sha256 mismatch for {path}: {digest} vs HF {hf_sha}")
                if ok_md5 is False or ok_size is False:
                    raise RuntimeError(f"voices.json md5/size mismatch for {path}")
                ent["files"][base] = {"hf_path": path, "local": os.path.relpath(dst, TTS_ROOT),
                                      "size": size, "sha256": digest, "md5": md5(dst),
                                      "md5_matches_voices_json": ok_md5,
                                      "sha256_matches_hf_lfs": (hf_sha == digest) if hf_sha else None,
                                      "last_commit": commits.get(path)}
                if base.endswith(".onnx.json"):
                    cfg = json.load(open(dst, encoding="utf-8"))
                    ent["sample_rate"] = cfg["audio"]["sample_rate"]
                    ent["espeak_voice"] = cfg.get("espeak", {}).get("voice")
                    ent["phoneme_type"] = cfg.get("phoneme_type", "espeak")
                    ent["piper_version"] = cfg.get("piper_version")
                    ent["inference"] = cfg.get("inference")
                    ent["num_symbols"] = cfg.get("num_symbols")
                    ent["default_speaker_id"] = cfg.get("default_speaker_id", 0)
                if base.endswith("MODEL_CARD"):
                    text = open(dst, encoding="utf-8").read()
                    f = card_fields(text)
                    ent["license"] = "; ".join(f.get("license", [])) or None
                    ent["dataset_url"] = "; ".join(f.get("url", [])) or None
                    ent["model_card_fields"] = f
            man["voices"][f"piper:{key}"] = ent
            print(f"piper {key}: {ent.get('sample_rate')} Hz, licence {ent.get('license')}", flush=True)


def fetch_mms(api, man):
    for lang, (iso, repo) in MMS_MODELS.items():
        info = api.model_info(repo, files_metadata=True)
        rev = info.sha
        names = {s.rfilename: s for s in info.siblings}
        want = [f for f in MMS_FILES if f in names]
        if "model.safetensors" in want and "pytorch_model.bin" in want:
            want.remove("pytorch_model.bin")
        path = snapshot_download(repo, revision=rev, allow_patterns=want)
        card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
        lic = None
        if card is not None:
            lic = card.get("license") if hasattr(card, "get") else getattr(card, "license", None)
        files = {}
        for f in want:
            p = os.path.join(path, f)
            d = sha256(p)
            sib = names[f]
            hf_sha = sib.lfs.sha256 if sib.lfs is not None else None
            if hf_sha is not None and hf_sha != d:
                raise RuntimeError(f"sha256 mismatch for {repo}/{f}")
            files[f] = {"size": os.path.getsize(p), "sha256": d,
                        "sha256_matches_hf_lfs": (hf_sha == d) if hf_sha else None}
        tok = json.load(open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8"))
        cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))
        man["mms_sources"][iso] = {
            "lang": lang, "repo": repo, "revision": rev, "hf_snapshot": path,
            "last_modified": info.last_modified.isoformat() if info.last_modified else None,
            "license": lic, "is_uroman": tok.get("is_uroman"), "add_blank": tok.get("add_blank"),
            "normalize": tok.get("normalize"), "phonemize": tok.get("phonemize"),
            "language": tok.get("language"), "sampling_rate": cfg.get("sampling_rate"),
            "vocab_size": cfg.get("vocab_size"), "files": files,
            "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        print(f"mms {iso}: rev {rev[:10]} licence {lic} is_uroman {tok.get('is_uroman')} "
              f"sr {cfg.get('sampling_rate')}", flush=True)


def tool_versions():
    out = {}
    for mod in ("piper_tts", "onnxruntime", "onnx", "torch", "transformers", "huggingface_hub", "numpy"):
        try:
            from importlib.metadata import version
            out[mod] = version(mod.replace("_", "-")) if mod != "piper_tts" else version("piper-tts")
        except Exception:
            out[mod] = None
    try:
        out["espeak-ng (CLI)"] = subprocess.run(["espeak-ng", "--version"], capture_output=True,
                                                text=True).stdout.strip()
    except Exception:
        out["espeak-ng (CLI)"] = None
    return out


def build_manifest():
    """Merge fetch_manifest.json + piper_prepare.json + mms_export.json into edge_s2st/tts/MANIFEST.json."""
    fm = json.load(open(os.path.join(TTS_ROOT, "fetch_manifest.json"), encoding="utf-8"))
    ex_p = os.path.join(TTS_ROOT, "mms_export.json")
    ex = json.load(open(ex_p, encoding="utf-8")) if os.path.exists(ex_p) else {}
    pp_p = os.path.join(TTS_ROOT, "piper_prepare.json")
    pp = json.load(open(pp_p, encoding="utf-8")) if os.path.exists(pp_p) else {}
    out = {"model_root": TTS_ROOT,
           "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "notes": ["sha256/size of every file as stored under model_root; Piper originals also match "
                     "voices.json md5 and the Hugging Face LFS sha256",
                     "piper:<voice> runs <voice>.enc.onnx + <voice>.dec.onnx made by tts/prepare_piper.py "
                     "(seeded-noise inputs, split at the decoder input); the original .onnx is kept for provenance",
                     "mms:<iso> = fp32, mms:<iso>-int8 = int8 encoder+decoder, mms:<iso>-int8dec = fp32 encoder + "
                     "int8 decoder (tools/export_mms_onnx.py)",
                     "licences: Piper per MODEL_CARD (field 'license'); MMS cc-by-nc-4.0 (non-commercial)"],
           "tools": fm.get("tools"), "piper_repo": fm.get("piper_repo"), "voices": {}}
    for vid, ent in fm["voices"].items():
        e = dict(ent)
        e.pop("model_card_fields", None)
        prep = pp.get(ent["voice_key"])
        if prep:
            fp32 = {k: v for k, v in prep["files"].items() if ".int8." not in k}
            q8 = {k: v for k, v in prep["files"].items() if ".int8." in k}
            e["runtime_files"] = fp32
            e["prepare"] = {k: v for k, v in prep.items() if k not in ("files", "checks")}
            e["prepare_checks"] = prep.get("checks")
            out["voices"][vid] = e
            q = {k: e[k] for k in ("engine", "lang", "voice_key", "repo", "revision", "sample_rate", "license",
                                   "espeak_voice", "num_speakers") if k in e}
            q.update(precision="int8", runtime_files=q8, derived_from=vid,
                     quantization=prep.get("quantization"))
            out["voices"][f"{vid}-int8"] = q
            qd = dict(q, precision="int8dec (fp32 encoder + int8 decoder)",
                      runtime_files={k: v for k, v in prep["files"].items()
                                     if k.endswith(".enc.onnx") or k.endswith(".dec.int8.onnx")})
            out["voices"][f"{vid}-int8dec"] = qd
        else:
            out["voices"][vid] = e
    for iso, src in fm.get("mms_sources", {}).items():
        for variant, ve in ex.get(iso, {}).get("variants", {}).items():
            vid = f"mms:{iso}" if variant == "fp32" else f"mms:{iso}-{variant}"
            out["voices"][vid] = {
                "engine": "mms", "lang": src["lang"], "iso": iso, "variant": variant,
                "repo": src["repo"], "revision": src["revision"], "license": src["license"],
                "sample_rate": src["sampling_rate"], "is_uroman": src["is_uroman"],
                "source_files": src["files"], "dir": ex[iso]["dir"], "runtime_files": ve["files"],
                "frontend_files": ex[iso].get("frontend_files"),
                "export": {k: v for k, v in ex[iso].items() if k not in ("variants", "dir", "verification",
                                                                         "frontend_files")}}
        if iso in ex:
            out.setdefault("mms_verification", {})[iso] = ex[iso].get("verification")
        else:
            out["voices"][f"mms:{iso}"] = {"engine": "mms", "lang": src["lang"], "iso": iso,
                                           "repo": src["repo"], "revision": src["revision"],
                                           "license": src["license"], "sample_rate": src["sampling_rate"],
                                           "status": "downloaded, not exported"}
    out["espeak"] = fm.get("espeak")
    os.makedirs(os.path.dirname(MANIFEST_OUT), exist_ok=True)
    json.dump(out, open(MANIFEST_OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", MANIFEST_OUT, len(out["voices"]), "voices", flush=True)


def espeak_info():
    """espeak-ng voices used by the 'espeak' backend (system CLI) and by Piper (bundled data)."""
    want = {"npi_Deva": "ne", "urd_Arab": "ur", "afr_Latn": "af", "swh_Latn": "sw", "fra_Latn": "fr-fr",
            "zsm_Latn": "ms", "mya_Mymr": "my", "sin_Sinh": "si", "vie_Latn": "vi", "dzo_Tibt": None}
    r = subprocess.run(["espeak-ng", "--voices"], capture_output=True, text=True).stdout
    avail = {ln.split()[1] for ln in r.splitlines()[1:] if len(ln.split()) > 1}
    return {"cli_version": subprocess.run(["espeak-ng", "--version"], capture_output=True,
                                          text=True).stdout.strip(),
            "voices": {l: {"voice": v, "available": (v in avail) if v else False} for l, v in want.items()},
            "license": "GPL-3.0-or-later (espeak-ng)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="store_true", help="only rebuild edge_s2st/tts/MANIFEST.json")
    args = ap.parse_args()
    if args.manifest:
        build_manifest()
        return
    os.makedirs(TTS_ROOT, exist_ok=True)
    api = HfApi()
    man_p = os.path.join(TTS_ROOT, "fetch_manifest.json")
    man = {"voices": {}, "mms_sources": {}}
    fetch_piper(api, man)
    fetch_mms(api, man)
    man["tools"] = tool_versions()
    man["espeak"] = espeak_info()
    json.dump(man, open(man_p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", man_p, flush=True)
    build_manifest()


if __name__ == "__main__":
    sys.exit(main())
