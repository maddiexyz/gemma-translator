"""Fetch the streaming English ASR candidates into /data/models/asr and write
edge_s2st/asr/MANIFEST.json (asset names, sizes, sha256, licences, chunk settings).

usage (image edge-s2st:asr, docker/Dockerfile.asr; project at /work, volume edge-s2st at /data,
gemma-data at /gd read-only):
  python tools/fetch_asr.py                       # everything
  python tools/fetch_asr.py --only nemotron-560,zipformer-20m
  python tools/fetch_asr.py --manifest-only       # re-hash what is on disk, rewrite MANIFEST.json
  python tools/fetch_asr.py --annotate            # only rewrite the per-model 'settings' blocks
  python tools/fetch_asr.py --int4-from-hf        # copy the incumbent INT4 Nemotron from HF
                                                  # (when the gemma-data volume is not mounted)
Moonshine needs the official runtime moonshine-voice==0.1.6: it is in edge-s2st:asr; in
edge-s2st:dev pass --pip-moonshine. lbzip2 (in edge-s2st:asr) unpacks the archives on all cores;
without it python's tarfile is used.

Sources
* sherpa-onnx GitHub release "asr-models" (github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models):
  tarballs. Size, upload time and GitHub's own sha256 digest of each asset come from the REST
  API (cached in /data/models/asr/_github_asr_models_assets.json; falls back to the
  expanded_assets HTML page, which has sizes in MiB only and no digest). Every tarball is hashed
  while downloading and checked against the digest when one exists.
* Moonshine v2 streaming (Tiny/Small): sherpa-onnx 2.0.4 has no streaming Moonshine (its
  OnlineModelConfig has transducer/paraformer/wenet_ctc/zipformer2_ctc/nemo_ctc/t_one_ctc/kaldi
  only, and the release's Moonshine assets are the v1 non-streaming tiny/base). So the official
  moonshine-voice runtime is used; its native catalog gives the URLs, sizes and CRC32C of the
  .ort files (download.moonshine.ai), which its downloader verifies; we add sha256.
* Incumbent Nemotron INT4 ONNX: huggingface.co/Garnet-Owl/nemo-voice-typing-asr revision
  c5d3f9b11ddaf05ccd4b93e376a4f3fe1d414a39, read in place from /gd (read-only), or downloaded
  with --int4-from-hf into /data/models/asr/nemotron-int4.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

ROOT = os.environ.get("ASR_MODELS", "/data/models/asr")
HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "..", "asr", "MANIFEST.json")
REPO = "k2-fsa/sherpa-onnx"
TAG = "asr-models"
DL = f"https://github.com/{REPO}/releases/download/{TAG}/"
UA = {"User-Agent": "edge-s2st-fetch/1.0", "Accept": "application/vnd.github+json"}

NV_OML = ("NVIDIA Open Model License "
          "(https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)")
NGC_TOU = ("NGC Terms of Use (https://ngc.nvidia.com/legal/terms): the NGC model card's 'Licence' section "
           "says use is covered by them unless another licence is specified; none is")
# Licences as read from the upstream model cards (HF API cardData, checked 2026-12-16; the
# revision is the card revision that was read, not necessarily the exported checkpoint).
UPSTREAM = {
    "nemotron": {"hf": "nvidia/nemotron-speech-streaming-en-0.6b",
                 "card_revision": "ebe59e5a817142986528bbbee5dba8db7b38ed50", "license": NV_OML},
    "parakeet-unified": {"hf": "nvidia/parakeet-unified-en-0.6b",
                         "card_revision": "fe53cd885760c96b6a5f51a0bfd362cb4584a98b", "license": NV_OML},
    # The sherpa FastConformer exports name these NGC single-latency checkpoints in their ONNX
    # metadata (url), NOT the HF ..._streaming_multi checkpoint (CC-BY-4.0).
    "fastconformer-80": {"ngc": "nvidia/nemo/stt_en_fastconformer_hybrid_large_streaming_80ms",
                         "ngc_version": "1.20.0", "license": NGC_TOU},
    "fastconformer-480": {"ngc": "nvidia/nemo/stt_en_fastconformer_hybrid_large_streaming_480ms",
                          "ngc_version": "1.20.0", "license": NGC_TOU},
    "zipformer-20m": {"hf": "csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 (HF mirror of "
                            "the same export)",
                      "card_revision": "d42f2d9f7ca24806fb667456a18a9f1b60f70d16", "license": "Apache-2.0",
                      "trained_checkpoint": "desh2608/icefall-asr-librispeech-pruned-transducer-stateless7-"
                                            "streaming-small @ be162ecc09bade73063a671fad9d18220149d25b "
                                            "(Apache-2.0; LibriSpeech only), per the export README"},
    "moonshine-tiny": {"hf": "moonshine-ai/moonshine-streaming-tiny",
                       "card_revision": "f8e9dfd8c562c257c151a907b7b7f2fe8ff8511a", "license": "MIT"},
    "moonshine-small": {"hf": "moonshine-ai/moonshine-streaming-small",
                        "card_revision": "2c036506f23a09c18df5a50057599ba6d9280999", "license": "MIT"},
    "nemotron-int4": {"hf": "Garnet-Owl/nemo-voice-typing-asr",
                      "card_revision": "c5d3f9b11ddaf05ccd4b93e376a4f3fe1d414a39",
                      "license": NV_OML + " for the weights; packaging (Microsoft) MIT per the repo "
                                          "LICENSE; bundled Silero VAD MIT"},
}

# name -> sherpa-onnx asset. Chunk/latency facts are filled in from the ONNX metadata at fetch
# time (see _sherpa_meta) and checked against the names.
SHERPA = {
    "nemotron-560": ("nemotron", "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2"),
    "nemotron-160": ("nemotron", "sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2"),
    "parakeet-unified-560": ("parakeet-unified",
                             "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms.tar.bz2"),
    "parakeet-unified-240": ("parakeet-unified",
                             "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-240ms.tar.bz2"),
    "fastconformer-80": ("fastconformer-80",
                         "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8.tar.bz2"),
    "fastconformer-480": ("fastconformer-480",
                          "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-480ms-int8.tar.bz2"),
    "zipformer-20m": ("zipformer-20m", "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2"),
    # CTC head of the same 80 ms FastConformer checkpoint (exercises the sherpa NeMo-CTC path)
    "fastconformer-ctc-80": ("fastconformer-80",
                             "sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms-int8.tar.bz2"),
}
MOONSHINE = {"moonshine-tiny": "TINY_STREAMING", "moonshine-small": "SMALL_STREAMING"}
MOONSHINE_PIP = "moonshine-voice==0.1.6"
# sha256 of the moonshine-voice 0.1.6 wheels as listed by https://pypi.org/pypi/moonshine-voice/json
# (read 2026-12-16); the x86_64 one is what edge-s2st:asr installs, an aarch64 one goes on the Pi.
MOONSHINE_WHEELS = {
    "moonshine_voice-0.1.6-py3-none-manylinux_2_34_x86_64.whl":
        (20020861, "04e438f393af3f963ac7988204f379d04a9c8949801595cab4bd68a7ceedf6c7"),
    "moonshine_voice-0.1.6-py3-none-manylinux_2_31_aarch64.whl":
        (18607530, "16589b0e86e4a66fbbb7bb1429deaa56a47f33fdc1cd0aef4b781ccbf49c95df"),
    "moonshine_voice-0.1.6-py3-none-manylinux_2_34_aarch64.whl":
        (18744603, "41bfd82ca61f1878e4681c25cf1a6c8f2692a14c2ca88a6840ffa00c452891fe"),
}
# What docker/Dockerfile.asr adds to edge-s2st:dev (pip download of the same pins, 2026-12-16).
IMAGE_ASR_WHEELS = {
    "moonshine_voice-0.1.6-py3-none-manylinux_2_34_x86_64.whl":
        (20020861, "04e438f393af3f963ac7988204f379d04a9c8949801595cab4bd68a7ceedf6c7"),
    "google_crc32c-1.9.1-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.whl":
        (38321, "07f444a92e0f75dda21fa73f3e4489c5690370cb5e0300190adab50ec65409a9"),
    "platformdirs-4.15.1-py3-none-any.whl": (95574, "0240841bd188c9faa801d410c660650f3996f9e88c630ac94a3e7d9649f0b630"),
    "sounddevice-0.5.6-py3-none-any.whl": (32793, "de099612311ad81e55d31ccbd83f43ea6bf4d87b48f9b6ea55a1fbcde0eee4e0"),
}
INT4_REPO, INT4_REV = "Garnet-Owl/nemo-voice-typing-asr", "c5d3f9b11ddaf05ccd4b93e376a4f3fe1d414a39"
INT4_GD = ("/gd/.cache/huggingface/hub/models--Garnet-Owl--nemo-voice-typing-asr/snapshots/" + INT4_REV)
INT4_FILES = ["encoder.onnx", "encoder.onnx.data", "decoder.onnx", "decoder.onnx.data", "joint.onnx",
              "joint.onnx.data", "vocab.txt", "tokenizer.json", "silero_vad.onnx", "genai_config.json",
              "config.json", "audio_processor_config.json", "README.md", "LICENSE", "NOTICES"]


def sha256(p, bs=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def files_of(d):
    out = {}
    for base, _, names in os.walk(d):
        for n in sorted(names):
            p = os.path.join(base, n)
            out[os.path.relpath(p, d)] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    return dict(sorted(out.items()))


def _get(url, accept_json=True):
    req = urllib.request.Request(url, headers=UA if accept_json else {"User-Agent": UA["User-Agent"]})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def github_assets(refresh=False):
    """{asset name: {bytes, digest, updated_at, url}} for the asr-models release."""
    cache = os.path.join(ROOT, "_github_asr_models_assets.json")
    if os.path.exists(cache) and not refresh:
        return json.load(open(cache))
    out = {}
    try:
        rel = json.loads(_get(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"))
        page = 1
        while True:
            batch = json.loads(_get(f"https://api.github.com/repos/{REPO}/releases/{rel['id']}/assets"
                                    f"?per_page=100&page={page}"))
            if not batch:
                break
            for a in batch:
                out[a["name"]] = {"bytes": a["size"], "digest": a.get("digest"),
                                  "updated_at": a.get("updated_at"), "created_at": a.get("created_at"),
                                  "url": a["browser_download_url"], "source": "github REST API"}
            page += 1
    except Exception as e:  # rate limit etc.: names + MiB sizes from the HTML page
        print(f"GitHub API failed ({e}); using the expanded_assets page (no digests)", flush=True)
        html = _get(f"https://github.com/{REPO}/releases/expanded_assets/{TAG}", False).decode("utf-8", "replace")
        for name in sorted(set(re.findall(rf"releases/download/{TAG}/([^\"?#]+)", html))):
            out[name] = {"bytes": None, "digest": None, "url": DL + name, "source": "expanded_assets HTML"}
    os.makedirs(ROOT, exist_ok=True)
    json.dump(out, open(cache, "w"), indent=1)
    return out


def download(url, dest, expect_bytes=None):
    """Stream url -> dest, return sha256. Retries 3 times."""
    for attempt in range(3):
        try:
            h = hashlib.sha256()
            n = 0
            req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    h.update(b)
                    n += len(b)
            if expect_bytes is not None and n != expect_bytes:
                raise IOError(f"size {n} != expected {expect_bytes}")
            os.replace(dest + ".part", dest)
            print(f"  downloaded {n / 2**20:.1f} MiB in {time.time() - t0:.0f}s", flush=True)
            return h.hexdigest()
        except Exception as e:
            print(f"  download attempt {attempt + 1} failed: {e}", flush=True)
            time.sleep(5)
    raise SystemExit(f"cannot download {url}")


def extract(tb, stem):
    """Unpack tb into a fresh scratch dir (lbzip2 on all cores when present, else python's
    tarfile in one streaming pass), check it holds exactly <stem>/, move that into ROOT."""
    tmp = os.path.join(ROOT, "_dl", "x_" + stem)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    t0 = time.time()
    if shutil.which("lbzip2"):
        subprocess.run(["tar", "--use-compress-program=lbzip2", "--no-same-owner", "-xf", tb, "-C", tmp],
                       check=True)
    else:
        with tarfile.open(tb, "r|bz2", bufsize=1 << 20) as t:
            for m in t:
                t.extract(m, tmp, filter="data")
    tops = os.listdir(tmp)
    if tops != [stem]:
        raise SystemExit(f"unexpected tarball layout {tops}")
    os.replace(os.path.join(tmp, stem), os.path.join(ROOT, stem))
    os.rmdir(tmp)
    print(f"  extracted in {time.time() - t0:.0f}s", flush=True)


def _onnx_meta(path):
    """metadata_props + input/output shapes of an ONNX file (weights not kept)."""
    try:
        import onnx
        m = onnx.load(path, load_external_data=False)
    except Exception as e:
        return {"error": str(e)}

    def shp(v):
        return [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
    return {"metadata": {p.key: p.value for p in m.metadata_props},
            "inputs": {i.name: shp(i) for i in m.graph.input},
            "outputs": {o.name: shp(o) for o in m.graph.output},
            "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import],
            "ops": sorted({n.op_type for n in m.graph.node})}


def _tokens_info(path):
    toks = [l.rsplit(" ", 1)[0] if " " in l.strip() else l.strip()
            for l in open(path, encoding="utf-8") if l.strip()]
    upper = sum(1 for t in toks if re.search(r"[A-Z]", t))
    lower = sum(1 for t in toks if re.search(r"[a-z]", t))
    punct = sorted({c for t in toks for c in t if c in ".,?!"})
    return {"n_tokens": len(toks), "tokens_with_upper": upper, "tokens_with_lower": lower,
            "punct_chars_in_vocab": "".join(punct),
            "cased": upper > 10 and lower > 10, "has_punct": bool(punct)}


def fetch_sherpa(name, assets, force=False):
    fam, asset = SHERPA[name]
    stem = asset[:-len(".tar.bz2")]
    dest_dir = os.path.join(ROOT, stem)
    info = assets.get(asset)
    if info is None:
        raise SystemExit(f"{asset} is not in the {TAG} release")
    rec = {"name": name, "kind": "sherpa-onnx", "release": f"https://github.com/{REPO}/releases/tag/{TAG}",
           "asset": asset, "asset_bytes": info.get("bytes"), "asset_digest_github": info.get("digest"),
           "asset_uploaded": info.get("updated_at") or info.get("created_at"),
           "url": info.get("url") or DL + asset, "dir": dest_dir, "upstream": UPSTREAM[fam]}
    if force and os.path.isdir(dest_dir):
        shutil.rmtree(dest_dir)
    rec["_tarball"] = None
    if not os.path.isdir(dest_dir):
        os.makedirs(os.path.join(ROOT, "_dl"), exist_ok=True)
        tb = os.path.join(ROOT, "_dl", asset)
        print(f"{name}: {asset}", flush=True)
        digest = download(rec["url"], tb, info.get("bytes"))
        gh = (info.get("digest") or "").replace("sha256:", "")
        if gh and gh != digest:
            raise SystemExit(f"sha256 mismatch for {asset}: got {digest}, GitHub says {gh}")
        rec["asset_sha256"] = digest
        rec["asset_sha256_matches_github_digest"] = (gh == digest) if gh else "no GitHub digest for this asset"
        extract(tb, stem)
        rec["_tarball"] = tb          # deleted by main() once the manifest has its sha256
    else:
        print(f"{name}: present ({dest_dir})", flush=True)
        old = _old_manifest().get("models", {}).get(name, {})
        for k in ("asset_sha256", "asset_sha256_matches_github_digest"):
            if k in old:
                rec[k] = old[k]
    rec["files"] = files_of(dest_dir)
    readme = os.path.join(dest_dir, "README.md")
    if os.path.exists(readme):
        rec["readme"] = open(readme, encoding="utf-8", errors="replace").read()[:1500]
    enc = [f for f in rec["files"] if os.path.basename(f).startswith(("encoder", "model")) and f.endswith(".onnx")]
    if enc:
        enc = sorted(enc, key=lambda f: (".int8." not in f, f))[0]
        rec["encoder_onnx"] = _onnx_meta(os.path.join(dest_dir, enc))
        rec["encoder_onnx"]["file"] = enc
    tok = os.path.join(dest_dir, "tokens.txt")
    if os.path.exists(tok):
        rec["tokens"] = _tokens_info(tok)
    return rec


def fetch_moonshine(name, pip=False):
    try:
        import moonshine_voice  # noqa: F401
    except ImportError:
        if not pip:
            raise SystemExit("moonshine-voice is not installed (pass --pip-moonshine)")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", MOONSHINE_PIP], check=True)
    import importlib.metadata as md
    from moonshine_voice import download as mdl
    from moonshine_voice.moonshine_api import ModelArch
    arch = getattr(ModelArch, MOONSHINE[name])
    cache = os.path.join(ROOT, "moonshine")
    info = mdl.find_model_info("en", arch)
    group = mdl._primary_stt_group(info)          # URLs, sizes, CRC32C from the native catalog
    path, _ = mdl.download_model_from_info(info, cache_root=cache)
    files = files_of(path)
    return {"name": name, "kind": "moonshine-voice", "runtime": f"moonshine-voice {md.version('moonshine-voice')} "
            "(pip, MIT; bundles its own ONNX Runtime)", "model_arch": MOONSHINE[name],
            "catalog_download_url": info.get("download_url"), "dir": path,
            "catalog_files": group.get("files"), "files": files, "upstream": UPSTREAM[name]}


def fetch_int4(from_hf=False):
    src = INT4_GD
    if from_hf or not os.path.isdir(src):
        from huggingface_hub import hf_hub_download
        src = os.path.join(ROOT, "nemotron-int4")
        os.makedirs(src, exist_ok=True)
        for f in INT4_FILES:
            p = hf_hub_download(INT4_REPO, f, revision=INT4_REV)
            if not os.path.exists(os.path.join(src, f)):
                shutil.copyfile(p, os.path.join(src, f))
    files = {f: {"bytes": os.path.getsize(os.path.join(src, f)), "sha256": sha256(os.path.join(src, f))}
             for f in INT4_FILES if os.path.exists(os.path.join(src, f))}
    enc = _onnx_meta(os.path.join(src, "encoder.onnx"))
    # which MatMul kernels the export uses (accuracy_level matters on ARM, see research/asr_edge.md)
    try:
        import onnx
        m = onnx.load(os.path.join(src, "encoder.onnx"), load_external_data=False)
        mm = [n for n in m.graph.node if n.op_type == "MatMulNBits"]
        lv = {}
        for n in mm:
            a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
            key = f"bits={a.get('bits')},block_size={a.get('block_size')},accuracy_level={a.get('accuracy_level', 'unset')}"
            lv[key] = lv.get(key, 0) + 1
        enc["matmulnbits"] = lv
    except Exception as e:
        enc["matmulnbits_error"] = str(e)
    return {"name": "nemotron-int4", "kind": "nemotron-int4-onnx", "hf": INT4_REPO, "revision": INT4_REV,
            "dir": src, "files": files, "encoder_onnx": enc, "upstream": UPSTREAM["nemotron-int4"]}


def _old_manifest():
    return json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}


def annotate(man):
    """Add per-model 'settings' (chunk / latency / punctuation) from s2st/asr.py's registry and
    check them against the export metadata recorded at fetch time."""
    sys.path.insert(0, os.path.join(HERE, ".."))
    from s2st.asr import MODELS as REG
    for n, rec in man.get("models", {}).items():
        spec = REG.get(n)
        if spec is None:
            continue
        md = (rec.get("encoder_onnx") or {}).get("metadata", {})
        c, la = spec["chunk_s"], spec["lookahead_s"]
        s = {"runtime": spec["kind"], "chunk_s": c, "lookahead_s": la, "algo_latency_s": round(c + la, 4),
             "has_punct": spec["has_punct"], "cased": spec["cased"],
             "meaning": "chunk_s = audio per model step (output stride); lookahead_s = audio needed beyond "
                        "the chunk before it can be decoded; algo_latency_s = chunk_s + lookahead_s = worst-case "
                        "wait for a word at a chunk start, compute excluded"}
        if "chunk_shift" in md:
            w, sh = int(md["window_size"]), int(md["chunk_shift"])
            assert abs(sh * 0.01 - c) < 1e-6, (n, sh, c)
            s["streaming"] = "cache-aware (attention + conv caches; every frame encoded once)"
            s["from_metadata"] = (f"chunk_shift={sh} x 10 ms feature frames; window_size={w}: the {w - sh} extra "
                                  "frames are the pre-encode cache (past context), not lookahead")
        elif md.get("buffered_streaming") == "1":
            L, C, R = (int(md[k]) for k in ("left_feature_frames", "chunk_feature_frames", "right_feature_frames"))
            assert abs(C * 0.01 - c) < 1e-6 and abs(R * 0.01 - la) < 1e-6, (n, C, R)
            s["streaming"] = "BUFFERED: no caches; every step re-encodes left context + chunk + right context"
            s["from_metadata"] = f"left/chunk/right feature frames = {L}/{C}/{R} x 10 ms ({md.get('comment')})"
            s["encoder_audio_per_step_s"] = (L + C + R) / 100
            s["encoder_recompute_factor"] = round((L + C + R) / C, 2)
        elif md.get("model_type") == "zipformer":
            dl, T = int(md["decode_chunk_len"]), int(md["T"])
            assert abs(dl * 0.01 - c) < 1e-6 and abs((T - dl) * 0.01 - la) < 1e-6, (n, dl, T)
            s["streaming"] = "cache-aware streaming Zipformer"
            s["from_metadata"] = (f"decode_chunk_len={dl} x 10 ms; T={T}: {T - dl} feature frames needed beyond "
                                  "the chunk (frontend context)")
        elif spec["kind"] == "moonshine":
            s["streaming"] = ("sliding-window encoder (windows 16 left / 4 right frames of 20 ms in the first two "
                              "and last two layers, arXiv 2602.12241); the decoder re-decodes the open line at "
                              "every update (chunk_s = update interval, set in s2st/asr.py), so partial text can "
                              "be revised; lines end by the library's VAD")
            s["from_metadata"] = ("streaming_config.json total_lookahead=16, frame_len=80 samples; lookahead_s "
                                  "0.08 is the paper's algorithmic lookahead (its conservative bound for finalized "
                                  "encoder states is 0.32 s)")
        elif spec["kind"] == "int4":
            s["streaming"] = "cache-aware, att_context [70,6] (560 ms chunks: 9 cached + 56 new mel frames)"
            s["from_metadata"] = ("genai_config.json chunk_samples=8960, pre_encode_cache_size=9; lookahead_s = "
                                  "the 40 samples (HALF-HOP) of the last mel window beyond the chunk")
        tok = rec.get("tokens")
        if tok is not None:
            assert tok["has_punct"] == spec["has_punct"] and tok["cased"] == spec["cased"], (n, tok)
            s["punct_case_source"] = "tokens.txt (punctuation chars and cased pieces in the vocabulary)"
        else:
            s["punct_case_source"] = "model card / observed output"
        rec["settings"] = s
    man["runtimes"] = {
        "sherpa-onnx": {"version": "2.0.4 (pip, in edge-s2st:dev)", "license": "Apache-2.0",
                        "used_by": [n for n in REG if REG[n]["kind"] == "sherpa"]},
        "onnxruntime": {"version": "1.32.0 (pip, in edge-s2st:dev)", "license": "MIT", "used_by": ["nemotron-int4"]},
        "moonshine-voice": {"version": "0.1.6", "license": "MIT", "image": "edge-s2st:asr (docker/Dockerfile.asr)",
                            "note": "bundles its own libonnxruntime; threads: MOONSHINE_ORT_SINGLE_THREAD=1 or ORT default",
                            "pypi_wheels": {k: {"bytes": b, "sha256": h} for k, (b, h) in MOONSHINE_WHEELS.items()},
                            "used_by": [n for n in REG if REG[n]["kind"] == "moonshine"]},
        "edge-s2st:asr image additions": {
            "dockerfile": "edge_s2st/docker/Dockerfile.asr", "apt": ["lbzip2 2.5-4", "bzip2 1.0.8-6"],
            "pip_wheels": {k: {"bytes": b, "sha256": h} for k, (b, h) in IMAGE_ASR_WHEELS.items()}},
    }
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of model names")
    ap.add_argument("--force", action="store_true", help="re-download sherpa models that exist")
    ap.add_argument("--refresh-assets", action="store_true")
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--annotate", action="store_true", help="only (re)write the per-model settings blocks")
    ap.add_argument("--pip-moonshine", action="store_true")
    ap.add_argument("--int4-from-hf", action="store_true")
    a = ap.parse_args()
    if a.annotate:
        man = annotate(_old_manifest())
        json.dump(man, open(MANIFEST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print("annotated", os.path.normpath(MANIFEST))
        return
    names = list(SHERPA) + list(MOONSHINE) + ["nemotron-int4"]
    want = [n for n in a.only.split(",") if n] or names
    bad = [n for n in want if n not in names]
    if bad:
        raise SystemExit(f"unknown models {bad}; known: {names}")
    os.makedirs(ROOT, exist_ok=True)
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    man = _old_manifest()
    man.setdefault("models", {})
    assets = github_assets(a.refresh_assets) if any(n in SHERPA for n in want) else {}
    for n in want:
        if a.manifest_only and n in SHERPA and not os.path.isdir(os.path.join(ROOT, SHERPA[n][1][:-8])):
            continue
        if n in SHERPA:
            rec = fetch_sherpa(n, assets, a.force)
        elif n in MOONSHINE:
            rec = fetch_moonshine(n, a.pip_moonshine)
        else:
            rec = fetch_int4(a.int4_from_hf)
        old = man["models"].get(n, {})
        for k in ("chunk_s", "lookahead_s", "has_punct", "cased", "notes"):   # hand-written fields survive
            if k in old and k not in rec:
                rec[k] = old[k]
        tarball = rec.pop("_tarball", None)
        man["models"][n] = rec
        json.dump(man, open(MANIFEST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        if tarball:
            os.remove(tarball)
        print(f"  {n}: {sum(f['bytes'] for f in rec['files'].values()) / 2**20:.1f} MiB on disk", flush=True)
    man["generated"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    man["root"] = ROOT
    man = annotate(man)
    json.dump(man, open(MANIFEST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", os.path.normpath(MANIFEST))


if __name__ == "__main__":
    main()
