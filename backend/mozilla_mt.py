"""English -> X machine translation with Mozilla's Firefox Translations models.

The models are the ones Firefox ships for its offline page translation:
small Marian transformers (~32 MB int8 + 4 MB shortlist + 0.8 MB vocab per
language pair), run with the Bergamot translator (browsermt/bergamot-translator,
built into the Docker image as the `bergamot` Python module). One pair is
loaded at a time, so picking a target language only costs that pair's memory.

Files come from Firefox's public Remote Settings collection
(translations-models): for each pair we take the newest release-channel
version, verify each file's SHA-256 against the record and cache it under
MOZILLA_MT_DIR (default ~/.cache/mozilla-mt/<pair>/<version>/).

Models are licensed MPL-2.0 (github.com/mozilla/firefox-translations-models).
"""

import hashlib
import json
import os
import re
import threading
import time
import urllib.request

RECORDS_URL = (
    "https://firefox.settings.services.mozilla.com/v1/buckets/main/"
    "collections/translations-models/records"
)
ATTACHMENTS_URL = "https://firefox-settings-attachments.cdn.mozilla.net/"
CACHE_DIR = os.environ.get(
    "MOZILLA_MT_DIR", os.path.join(os.path.expanduser("~"), ".cache", "mozilla-mt")
)
# English -> these targets. Firefox has many more pairs; these are the ones
# the UI offers (and that have fast Piper voices for speech output).
LANGS = ("de", "es", "fr")
THREADS = int(os.environ.get("MOZILLA_MT_THREADS", "1"))

_FILE_TYPES = ("model", "vocab", "lex")

# Firefox's own decoding settings for these models (greedy, int8 shortlist).
_CONFIG = """\
models: [{model}]
vocabs: [{vocab}, {vocab}]
shortlist: [{lex}, false]
beam-size: 1
normalize: 1.0
word-penalty: 0
max-length-break: 128
mini-batch-words: 1024
workspace: 128
max-length-factor: 2.0
skip-cost: true
cpu-threads: 0
quiet: true
quiet-translation: true
gemm-precision: int8shiftAlphaAll
alignment: soft
"""


def _version_key(v):
    return tuple(int(x) for x in re.findall(r"\d+", v))


def _release_files(records, src, dst):
    """{fileType: record} of the newest release-channel version of src->dst."""
    rows = [
        r for r in records
        if r.get("fromLang") == src and r.get("toLang") == dst
        and not (r.get("filter_expression") or "").strip()   # all channels/OSes
        and re.fullmatch(r"\d+(\.\d+)*", r.get("version", ""))  # no alphas
    ]
    for version in sorted({r["version"] for r in rows}, key=_version_key, reverse=True):
        files = {r["fileType"]: r for r in rows if r["version"] == version}
        if all(t in files for t in _FILE_TYPES):
            return version, files
    raise RuntimeError(f"No Firefox translation model for {src}->{dst}")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _cached(pair_dir):
    """(version, {fileType: path}) of an already downloaded pair, or None."""
    if not os.path.isdir(pair_dir):
        return None
    for version in sorted(os.listdir(pair_dir), key=_version_key, reverse=True):
        meta = os.path.join(pair_dir, version, "files.json")
        if os.path.exists(meta):
            with open(meta) as f:
                names = json.load(f)
            paths = {t: os.path.join(pair_dir, version, n) for t, n in names.items()}
            if all(os.path.exists(p) for p in paths.values()):
                return version, paths
    return None


def download(dst, src="en"):
    """Fetch (or reuse) the files for src->dst; returns (version, {type: path})."""
    pair_dir = os.path.join(CACHE_DIR, f"{src}{dst}")
    hit = _cached(pair_dir)
    if hit:
        return hit
    with urllib.request.urlopen(RECORDS_URL, timeout=60) as resp:
        records = json.load(resp)["data"]
    version, files = _release_files(records, src, dst)
    vdir = os.path.join(pair_dir, version)
    os.makedirs(vdir, exist_ok=True)
    names = {}
    for ftype, rec in files.items():
        att = rec["attachment"]
        path = os.path.join(vdir, att["filename"])
        if not (os.path.exists(path) and _sha256(path) == att["hash"]):
            print(f"[MozMT] downloading {att['filename']} ({att['size'] / 1e6:.1f} MB)", flush=True)
            tmp = path + ".part"
            urllib.request.urlretrieve(ATTACHMENTS_URL + att["location"], tmp)
            if _sha256(tmp) != att["hash"]:
                os.remove(tmp)
                raise RuntimeError(f"Checksum mismatch for {att['filename']}")
            os.replace(tmp, path)
        names[ftype] = att["filename"]
    with open(os.path.join(vdir, "files.json"), "w") as f:
        json.dump(names, f)
    return version, {t: os.path.join(vdir, n) for t, n in names.items()}


class MozillaTranslator:
    """Holds one loaded language pair; loading another replaces it."""

    def __init__(self, threads=THREADS):
        import bergamot

        self._bergamot = bergamot
        self._threads = max(1, threads)
        self._options = bergamot.ResponseOptions(
            alignment=False, qualityScores=False, HTML=False
        )
        self._lock = threading.Lock()
        self._pair = None
        self._service = None
        self._model = None

    def load(self, dst, src="en"):
        if dst not in LANGS:
            raise ValueError(f"Mozilla MT supports en -> {', '.join(LANGS)}, not {dst}")
        with self._lock:
            if self._pair == (src, dst):
                return
            t0 = time.monotonic()
            version, paths = download(dst, src)
            config = _CONFIG.format(**paths)
            # A Service keeps every model it has run alive (~185 MB each), so
            # switching pairs replaces the whole Service to free the old one.
            self._model = self._service = None
            self._service = self._bergamot.Service(
                self._bergamot.ServiceConfig(numWorkers=self._threads, logLevel="off")
            )
            self._model = self._service.modelFromConfig(config)
            # The first translation is ~180 ms slower; pay it here, not live.
            self._service.translate(
                self._model, self._bergamot.VectorString(["Hello."]), self._options
            )
            self._pair = (src, dst)
            print(f"[MozMT] loaded {src}->{dst} v{version} in "
                  f"{(time.monotonic() - t0) * 1000:.0f} ms", flush=True)

    def translate(self, text, dst, src="en"):
        text = (text or "").strip()
        if not text:
            return ""
        self.load(dst, src)
        with self._lock:
            out = self._service.translate(
                self._model, self._bergamot.VectorString([text]), self._options
            )
        return out[0].target.text.strip()


if __name__ == "__main__":  # python mozilla_mt.py [de es fr]  -> prefetch
    import sys

    for lang in sys.argv[1:] or LANGS:
        v, p = download(lang)
        print(lang, v, p)
