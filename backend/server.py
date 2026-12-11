# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Headless realtime translation backend.

English speech in, German / Spanish / French text and speech out:

    Whisper small.en (faster-whisper int8, vocabulary as hotwords)
      -> Mozilla Firefox Translations models (Bergamot, mozilla_mt.py)
      -> Piper voices (via moonshine-voice)

The pipeline runs over the WebSocket in realtime.py (port 3001). This HTTP
server (port 3000) only answers /health.
"""

import http.server
import io
import json
import os
import socket
import socketserver
import ssl
import threading
import wave
from collections import OrderedDict

import numpy as np

PORT = 3000
REALTIME_PORT = int(os.environ.get("REALTIME_PORT", "3001"))

SOURCE_LANG = "en"
WHISPER_MODEL = "small.en"
WHISPER_THREADS = int(os.environ.get("WHISPER_THREADS", min(4, os.cpu_count() or 4)))

# Target language -> (moonshine-voice language, Piper voice). Piper runs at
# ~0.04x real time on CPU (~0.13 s per sentence).
TTS_VOICES = {
    "de": ("de-de", "piper_de_DE-thorsten-medium"),
    "es": ("es-es", "piper_es_MX-ald-medium"),
    "fr": ("fr-fr", "piper_fr_FR-siwis-medium"),
}
MAX_TTS_VOICES = 2

# STT and TTS calls are serialized per engine. RLock: callers hold the lock
# across get_*() + inference, and get_*() re-acquires it on the same thread.
_stt_lock = threading.RLock()
_tts_lock = threading.RLock()
_whisper = None
_tts_engines = OrderedDict()  # target language -> TextToSpeech
_mozilla_mt = None
_mozilla_mt_lock = threading.Lock()


def _load_dictionary():
    """Default vocabulary (expected names, places, jargon) passed to Whisper
    as hotwords when the client sends none. From STT_DICTIONARY
    (comma-separated) and/or STT_DICTIONARY_FILE (one term per line, #
    comments)."""
    terms = [t.strip() for t in os.environ.get("STT_DICTIONARY", "").split(",")]
    path = os.environ.get("STT_DICTIONARY_FILE")
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            terms += [l.split("#", 1)[0].strip() for l in f]
    seen, out = set(), []
    for t in terms:
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


STT_DICTIONARY = _load_dictionary()


# ---- Speech recognition: Whisper small.en -------------------------------

def get_whisper():
    """Cached faster-whisper model (Systran CTranslate2 conversion,
    downloaded to the Hugging Face cache on first use)."""
    global _whisper
    with _stt_lock:
        if _whisper is None:
            from faster_whisper import WhisperModel
            print(f"[STT] Loading Whisper {WHISPER_MODEL} (faster-whisper int8, "
                  f"{WHISPER_THREADS} threads)...", flush=True)
            _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8",
                                    cpu_threads=WHISPER_THREADS)
        return _whisper


def transcribe(audio, dictionary):
    """16 kHz mono float32 audio of one utterance -> English text.

    Greedy, one window, no timestamps: one utterance = one call. The
    vocabulary goes in as hotwords (prompt tokens); on the Indian-English
    benchmark this cut errors on those words from 33.9% to 18.6%."""
    with _stt_lock:
        segs, _ = get_whisper().transcribe(
            np.asarray(audio, dtype=np.float32), language=SOURCE_LANG, beam_size=1,
            without_timestamps=True, condition_on_previous_text=False, vad_filter=False,
            hotwords=", ".join(dictionary) if dictionary else None)
        return " ".join(s.text.strip() for s in segs).strip()


# ---- Translation: Mozilla Firefox Translations models -------------------

def get_mozilla_mt():
    global _mozilla_mt
    with _mozilla_mt_lock:
        if _mozilla_mt is None:
            from mozilla_mt import MozillaTranslator
            _mozilla_mt = MozillaTranslator()
        return _mozilla_mt


def translate(text, dst):
    return get_mozilla_mt().translate(text, dst, SOURCE_LANG)


def load_translation(dst):
    get_mozilla_mt().load(dst, SOURCE_LANG)


# ---- Speech output: Piper ------------------------------------------------

def get_tts_engine(language):
    if language not in TTS_VOICES:
        raise ValueError(f"No voice for '{language}' (supported: {', '.join(TTS_VOICES)})")
    with _tts_lock:
        if language in _tts_engines:
            _tts_engines.move_to_end(language)
            return _tts_engines[language]
        from moonshine_voice import TextToSpeech
        moon_lang, voice = TTS_VOICES[language]
        print(f"[TTS] Loading {voice}...", flush=True)
        if len(_tts_engines) >= MAX_TTS_VOICES:
            old, _ = _tts_engines.popitem(last=False)
            print(f"[TTS] Evicting voice for {old}", flush=True)
        # load() downloads the voice on first use (~/.cache/moonshine_voice).
        engine = TextToSpeech().language(moon_lang).voice(voice)
        engine.load()
        _tts_engines[language] = engine
        return engine


def synthesize_wav(text, language):
    """Synthesize text with the language's Piper voice -> 16-bit PCM WAV bytes."""
    with _tts_lock:
        audio, sample_rate = get_tts_engine(language).synthesize(text)
    pcm16 = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()


# ---- HTTP: /health -------------------------------------------------------

class HealthHandler(http.server.BaseHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?", 1)[0] not in ("/", "/health"):
            self.send_response(404)
            self.end_headers()
            return
        from mozilla_mt import LANGS
        body = json.dumps({
            "service": "realtime translator backend",
            "status": "ok",
            "realtime_ws_port": REALTIME_PORT,
            "source_lang": SOURCE_LANG,
            "target_langs": sorted(LANGS),
            "stt": f"whisper {WHISPER_MODEL}",
            "stt_dictionary_terms": len(STT_DICTIONARY),
            "mt": "mozilla",
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    local_ip = "localhost"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # no traffic: picks the LAN interface
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass

    use_ssl = os.path.exists("cert.pem") and os.path.exists("key.pem")

    def _make_ssl_context():
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile="cert.pem", keyfile="key.pem")
        return context

    from realtime import start_realtime_server
    start_realtime_server(
        REALTIME_PORT,
        {
            "transcribe": transcribe,
            "load_stt": get_whisper,
            "stt_dictionary": STT_DICTIONARY,
            "translate": translate,
            "load_translation": load_translation,
            "synthesize_wav": synthesize_wav,
            "source_lang": SOURCE_LANG,
        },
        ssl_context=_make_ssl_context() if use_ssl else None,
    )

    with socketserver.ThreadingTCPServer(("", PORT), HealthHandler) as httpd:
        if use_ssl:
            httpd.socket = _make_ssl_context().wrap_socket(httpd.socket, server_side=True)
        http_proto, ws_proto = ("https", "wss") if use_ssl else ("http", "ws")
        print("===========================================================")
        print(f"Realtime translator backend: {http_proto}://localhost:{PORT}/health")
        if local_ip != "localhost":
            print(f"Local network: {http_proto}://{local_ip}:{PORT}")
        print(f"Realtime WebSocket: {ws_proto}://localhost:{REALTIME_PORT}")
        print("===========================================================")

        def _prewarm():
            try:
                print("[Prewarm] Loading Whisper into memory...", flush=True)
                get_whisper()
                print("[Prewarm] Done.", flush=True)
            except Exception as e:
                print(f"[Prewarm Error] {e}", flush=True)

        threading.Thread(target=_prewarm, daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")
