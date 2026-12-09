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

import http.server
import socketserver
import urllib.request
import urllib.error
import urllib.parse
import os
import base64
import io
import json
import numpy as np
import wave
import traceback
import socket
import ssl
import time

import threading
from collections import OrderedDict

# Multilingual STT via Moonshine.
# Language is fixed at recognizer construction, so we lazily build (and cache) one
# recognizer per language actually used.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUPPORTED_STT_LANGS = {"en", "ar", "es", "ja", "zh", "ko"}
# Languages accepted as *spoken input* (batch /api/stt and realtime). English
# only by default: it is the one language with a streaming Moonshine model.
# The others use non-streaming models that re-decode the whole line on every
# update (~1.3 s per 3 s line), too slow for realtime translation. All six
# languages remain available as translation *targets*. To re-enable more
# inputs: STT_INPUT_LANGS=en,es (the frontend's source list must match).
INPUT_LANGS = {
    l.strip() for l in os.environ.get("STT_INPUT_LANGS", "en").split(",")
} & SUPPORTED_STT_LANGS or {"en"}
MAX_MODELS = 2
_stt_recognizers = OrderedDict()  # language -> recognizer
# RLock (reentrant): handle_stt holds the lock across get_stt_recognizer() + inference,
# and get_stt_recognizer() re-acquires it on the same thread. A plain Lock() self-deadlocks.
_stt_lock = threading.RLock()

# Multilingual TTS via moonshine-voice (Kokoro / Piper backed). Language is fixed at
# TextToSpeech construction, so we lazily build (and cache) one engine per language used.
# Maps our UI language codes -> moonshine-voice language codes.
TTS_LANG_MAP = {
    "ar": "ar-msa",
    "en": "en-us",
    "de": "de-de",
    "es": "es-es",
    "fr": "fr-fr",
    "ja": "ja-jp",
    "zh": "zh-hans",
    "ko": "ko-kr",
}
# Optional per-language voice override (moonshine-voice voice IDs). Languages not
# listed here use moonshine's default voice for that language.
TTS_VOICE_MAP = {
    "zh": "kokoro_zf_xiaoxiao",  # 晓晓 — soft, gentle female Mandarin
    "de": "piper_de_DE-thorsten-medium",
    "fr": "piper_fr_FR-siwis-medium",
}
_tts_engines = OrderedDict()  # (lang-code, voice) -> TextToSpeech
# RLock (reentrant): handle_tts holds the lock across get_tts_engine() + synthesis,
# and get_tts_engine() re-acquires it on the same thread. A plain Lock() self-deadlocks.
_tts_lock = threading.RLock()

def get_tts_engine(language="en", voice=None):
    """Cached TextToSpeech engine. ``voice`` overrides TTS_VOICE_MAP (used by
    realtime mode to pick fast Piper voices); engines are cached per (lang, voice)."""
    if language not in TTS_LANG_MAP:
        language = "en"
    voice = voice or TTS_VOICE_MAP.get(language)
    key = (language, voice)
    with _tts_lock:
        if key in _tts_engines:
            _tts_engines.move_to_end(key)
            return _tts_engines[key]
        from moonshine_voice import TextToSpeech
        moon_lang = TTS_LANG_MAP[language]
        print(f"[TTS] Loading moonshine-voice (lang={language} -> {moon_lang}, voice={voice or 'default'})...")
        if len(_tts_engines) >= MAX_MODELS:
            oldest_key, oldest_engine = _tts_engines.popitem(last=False)
            print(f"[TTS] Evicting model for {oldest_key}")
            del oldest_engine
        # moonshine-voice >= 0.1 builder API; load() downloads the voice's
        # assets on first use (cached under ~/.cache/moonshine_voice).
        engine = TextToSpeech().language(moon_lang)
        if voice:
            engine = engine.voice(voice)
        engine.load()
        _tts_engines[key] = engine
        return engine

# English streaming model size, swappable in place (same Moonshine streaming
# API). Moonshine's published end-of-phrase -> final-text latency on a Pi 5:
# medium 802 ms (6.65% WER), small 527 ms (7.84%), tiny 237 ms (12.0%).
# Medium is the default; use small on a Pi if finalization lags.
STT_EN_MODELS = {
    "tiny": "TINY_STREAMING",
    "small": "SMALL_STREAMING",
    "medium": "MEDIUM_STREAMING",
}
STT_EN_MODEL = os.environ.get("STT_EN_MODEL", "medium").strip().lower()
if STT_EN_MODEL not in STT_EN_MODELS:
    print(f"[STT] Unknown STT_EN_MODEL={STT_EN_MODEL!r}; using medium")
    STT_EN_MODEL = "medium"


# Speech-to-text engine. "moonshine" (default): Moonshine v2 streaming models
# via moonshine-voice. "qwen3": Qwen3-ASR-0.6B via antirez/qwen-asr (C),
# best measured on Indian-accented English, supports a dictionary prompt
# (see qwen3_asr.py), but ~2 s of CPU per sentence: too slow for realtime on
# CPU. "whisper": Whisper small.en via faster-whisper (CTranslate2 int8), the
# realtime-capable pick for Indian English, with the dictionary as hotwords.
# "whistle" (proof of concept): Cactus Whistle via
# cactus-compute, a 16.9 MB model transcribing each pause-delimited utterance
# in one batch call (see realtime.py SpeechSegmenter). On 4 cores Whistle had
# ~medium accuracy at ~1/15 of the CPU (backend/tools/bench_stt.py).
STT_ENGINE = os.environ.get("STT_ENGINE", "moonshine").strip().lower()
if STT_ENGINE not in ("moonshine", "whistle", "qwen3", "whisper"):
    print(f"[STT] Unknown STT_ENGINE={STT_ENGINE!r}; using moonshine")
    STT_ENGINE = "moonshine"
_whistle = None
_qwen3 = None
_whisper = None

# Translation engines. "gemma" (default): the LLM behind litert-lm (the
# frontend calls it via /proxy; realtime.py streams it). "mozilla": Firefox
# Translations models (mozilla_mt.py), en -> de/es/fr only, chosen per
# request by the UI; ~37 MB per language pair, one pair loaded at a time.
_mozilla_mt = None
_mozilla_mt_lock = threading.Lock()


def get_mozilla_mt():
    global _mozilla_mt
    with _mozilla_mt_lock:
        if _mozilla_mt is None:
            from mozilla_mt import MozillaTranslator
            _mozilla_mt = MozillaTranslator()
        return _mozilla_mt


def mozilla_translate(text, dst, src="en"):
    return get_mozilla_mt().translate(text, dst, src)


def mozilla_load(dst, src="en"):
    get_mozilla_mt().load(dst, src)


def mozilla_langs():
    try:
        from mozilla_mt import LANGS
        import bergamot  # noqa: F401  (engine present in this build?)
        return list(LANGS)
    except Exception:
        return []


def get_whisper():
    """Cached faster-whisper model (WHISPER_MODEL, default small.en: Systran
    CTranslate2 conversion, downloaded to the HF cache on first use)."""
    global _whisper
    with _stt_lock:
        if _whisper is None:
            from faster_whisper import WhisperModel
            name = os.environ.get("WHISPER_MODEL", "small.en")
            threads = int(os.environ.get("WHISPER_THREADS", min(4, os.cpu_count() or 4)))
            print(f"[STT] Loading Whisper {name} (faster-whisper int8, {threads} threads)...", flush=True)
            _whisper = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=threads)
        return _whisper


def _load_dictionary():
    """Default STT dictionary: expected names/places/jargon that the engine
    should prefer (Qwen3 system prompt, Whistle keywords). From
    STT_DICTIONARY (comma-separated) and/or STT_DICTIONARY_FILE (one term per
    line, # comments). A client can also send its own list per session."""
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


def get_qwen3():
    """Cached Qwen3-ASR-0.6B (C engine); downloads weights on first use."""
    global _qwen3
    with _stt_lock:
        if _qwen3 is None:
            from qwen3_asr import Qwen3ASR
            threads = int(os.environ.get("QWEN3_THREADS", min(4, os.cpu_count() or 4)))
            print(f"[STT] Loading Qwen3-ASR-0.6B (C engine, {threads} threads)...", flush=True)
            _qwen3 = Qwen3ASR(threads=threads)
        return _qwen3


def get_segment_transcriber():
    """For segment-based engines: fn(audio, language, dictionary) -> text."""
    if STT_ENGINE == "qwen3":
        q = get_qwen3()
        return lambda audio, language, dictionary: q.transcribe(audio, language, dictionary)
    if STT_ENGINE == "whisper":
        m = get_whisper()

        def run(audio, language, dictionary):
            # Greedy, one window, no timestamps: one segment = one sentence.
            # The dictionary goes in as hotwords (prompt tokens); in the
            # Indian English benchmark this halved errors on those words.
            segs, _ = m.transcribe(
                np.asarray(audio, dtype=np.float32), language=language, beam_size=1,
                without_timestamps=True, condition_on_previous_text=False, vad_filter=False,
                hotwords=", ".join(dictionary) if dictionary else None)
            return " ".join(s.text.strip() for s in segs).strip()
        return run
    w = get_whistle()
    return lambda audio, language, dictionary: w.transcribe(
        audio, language=language, keywords=dictionary or None)["text"].strip()


def get_whistle():
    """Cached Cactus Whistle model (downloads engine + weights on first use)."""
    global _whistle
    with _stt_lock:
        if _whistle is None:
            # cactus-compute sends anonymous usage counts unless disabled; this
            # is an offline appliance, so default it off.
            os.environ.setdefault("CACTUS_TELEMETRY", "0")
            import cactus
            threads = int(os.environ.get("WHISTLE_THREADS", min(4, os.cpu_count() or 4)))
            cactus.set_threads(threads)
            print(f"[STT] Loading Cactus Whistle ({threads} threads)...", flush=True)
            _whistle = cactus.Whistle()
        return _whistle


def get_stt_recognizer(language="en"):
    if language not in SUPPORTED_STT_LANGS:
        language = "en"
    with _stt_lock:
        if language in _stt_recognizers:
            _stt_recognizers.move_to_end(language)
            return _stt_recognizers[language]
        from moonshine_voice import ModelArch, get_model_for_language, Transcriber
        print(f"[STT] Loading Moonshine STT (lang={language}"
              f"{', ' + STT_EN_MODEL + ' streaming' if language == 'en' else ''})...")
        if len(_stt_recognizers) >= MAX_MODELS:
            oldest_lang, oldest_recognizer = _stt_recognizers.popitem(last=False)
            print(f"[STT] Evicting model for {oldest_lang}")
            del oldest_recognizer
        if language == "en":
            model_path, model_arch = get_model_for_language(
                language, wanted_model_arch=getattr(ModelArch, STT_EN_MODELS[STT_EN_MODEL]))
        else:
            model_path, model_arch = get_model_for_language(language)
        _stt_recognizers[language] = Transcriber(model_path=model_path, model_arch=model_arch)
        return _stt_recognizers[language]


def synthesize_wav(text, language="en", voice=None):
    """Synthesize text with moonshine-voice and return 16-bit PCM WAV bytes."""
    with _tts_lock:
        engine = get_tts_engine(language, voice)
        audio, sample_rate = engine.synthesize(text)

    # moonshine-voice returns mono float samples in [-1, 1]; encode to 16-bit PCM WAV.
    samples = np.asarray(audio, dtype=np.float32)
    samples = np.clip(samples, -1.0, 1.0)
    pcm16 = (samples * 32767.0).astype('<i2')

    with io.BytesIO() as buf:
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()


PORT = 3000
# WebSocket port for realtime streaming translation (backend/realtime.py).
REALTIME_PORT = int(os.environ.get("REALTIME_PORT", "3001"))

class ProxyHTTPRequestHandler(http.server.BaseHTTPRequestHandler):
    def end_headers(self):
        # Add CORS headers
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS, PUT, DELETE')
        self.send_header('Access-Control-Allow-Headers', 'X-Requested-With, Content-Type, x-target-url, authorization')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def handle_proxy(self):
        # Parse query parameter "url"
        parsed_path = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed_path.query)
        target_url = query.get('url', [None])[0]

        if not target_url:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'Error: Missing "url" query parameter.')
            return

        # Restrict target URL to local LLM endpoint (http/https localhost/127.0.0.1)
        parsed_target = urllib.parse.urlparse(target_url)
        if parsed_target.scheme not in ('http', 'https') or parsed_target.hostname not in ('localhost', '127.0.0.1') or parsed_target.port not in (9379, None):
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b'Forbidden: Proxy target must be localhost:9379')
            return

        print(f"[Proxy] Routing {self.command} request to: {target_url}")
        
        # Read request body if method is POST/PUT/PATCH
        body = None
        if self.command in ['POST', 'PUT', 'PATCH']:
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)

        # Build request to target url
        req = urllib.request.Request(
            target_url,
            data=body,
            method=self.command
        )

        # Forward headers (Content-Type, Authorization, etc.)
        for key, val in self.headers.items():
            if key.lower() not in ['host', 'connection', 'content-length', 'x-target-url']:
                req.add_header(key, val)

        try:
            with urllib.request.urlopen(req, timeout=300) as response:
                res_body = response.read()
                self.send_response(response.status)
                # Forward response headers
                for key, val in response.headers.items():
                    if key.lower() not in ['content-length', 'connection']:
                        self.send_header(key, val)
                self.end_headers()
                self.wfile.write(res_body)
        except urllib.error.HTTPError as e:
            print(f"[Proxy Error] HTTP Error {e.code}: {e.reason}")
            try:
                res_body = e.read()
            except Exception:
                res_body = str(e).encode('utf-8')
            self.send_response(e.code)
            self.end_headers()
            self.wfile.write(res_body)
        except Exception as e:
            print(f"[Proxy Error] Exception: {e}")
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(e).encode('utf-8'))

    def handle_tts(self):
        parsed_path = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed_path.query)
        text = query.get('text', [None])[0]
        lang = query.get('lang', ['en'])[0]

        if not text:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'Error: Missing "text" parameter.')
            return

        print(f"[TTS] Synthesizing with moonshine-voice: {text[:50]}... (lang: {lang})")

        try:
            wav_bytes = synthesize_wav(text, lang)

            self.send_response(200)
            self.send_header('Content-Type', 'audio/wav')
            self.send_header('Content-Length', str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)
        except Exception as e:
            traceback.print_exc()
            print(f"[TTS Error] Exception: {e}")
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(e).encode('utf-8'))

    def handle_stt(self):
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            
            if not body:
                raise ValueError("No body data")
                
            data = json.loads(body.decode('utf-8'))
            audio_b64 = data.get('audio_base64')
            if not audio_b64:
                raise ValueError("Missing audio_base64 parameter")

            language = data.get('language', 'en')
            if language not in INPUT_LANGS:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(
                    f"Speech input in '{language}' is disabled "
                    f"(STT_INPUT_LANGS={','.join(sorted(INPUT_LANGS))})".encode('utf-8'))
                return
            raw_data = base64.b64decode(audio_b64)
            
            # The browser sends a raw Float32Array buffer
            audio_np = np.frombuffer(raw_data, dtype=np.float32)

            with _stt_lock:
                if STT_ENGINE in ("whistle", "qwen3", "whisper"):
                    dictionary = data.get('dictionary') or STT_DICTIONARY
                    text = get_segment_transcriber()(audio_np, language, dictionary)
                else:
                    recognizer = get_stt_recognizer(language)
                    transcript = recognizer.transcribe_without_streaming(audio_np, 16000)
                    text = " ".join([line.text for line in transcript.lines])
            print(f"[STT] Transcribed: {text}")

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"text": text}).encode('utf-8'))
        except Exception as e:
            traceback.print_exc()
            print(f"[STT Error] Exception: {e}")
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(e).encode('utf-8'))

    def handle_volume(self):
        client_ip = self.client_address[0]
        if client_ip not in ('127.0.0.1', '::1', 'localhost'):
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b'Forbidden: Volume control is only accessible locally')
            return

        try:
            content_length = int(self.headers.get('Content-Length', 0))
            if content_length > 0:
                body = self.rfile.read(content_length)
                data = json.loads(body.decode('utf-8')) if body else {}
                action = data.get('action')
            else:
                action = "get"
            
            import subprocess
            import re
            
            # PipeWire/wpctl needs XDG_RUNTIME_DIR to find its socket.
            # The server process may not have it set (e.g. when launched by systemd).
            env = os.environ.copy()
            if 'XDG_RUNTIME_DIR' not in env:
                uid = os.getuid()
                env['XDG_RUNTIME_DIR'] = f'/run/user/{uid}'
            
            def get_vol():
                # Try wpctl (PipeWire) first - outputs "Volume: 0.75"
                try:
                    out = subprocess.check_output(
                        ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"],
                        text=True, timeout=2, env=env
                    )
                    m = re.search(r'Volume:\s+([0-9.]+)', out)
                    if m:
                        return round(float(m.group(1)) * 100)
                except Exception:
                    pass
                # Try pactl (PulseAudio)
                try:
                    out = subprocess.check_output(
                        ["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
                        text=True, timeout=2, env=env
                    )
                    m = re.search(r'(\d+)%', out)
                    if m:
                        return int(m.group(1))
                except Exception:
                    pass
                # Try amixer
                try:
                    out = subprocess.check_output(
                        ["amixer", "sget", "Master"],
                        text=True, timeout=2, env=env
                    )
                    m = re.search(r'\[(\d+)%\]', out)
                    if m:
                        return int(m.group(1))
                except Exception:
                    pass
                return None

            def set_vol(direction):
                # Try wpctl first
                try:
                    arg = "5%+" if direction == "up" else "5%-"
                    subprocess.run(
                        ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", arg],
                        check=True, timeout=2, env=env,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    return True
                except Exception:
                    pass
                # Try pactl
                try:
                    arg = "+5%" if direction == "up" else "-5%"
                    subprocess.run(
                        ["pactl", "set-sink-volume", "@DEFAULT_SINK@", arg],
                        check=True, timeout=2, env=env,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    return True
                except Exception:
                    pass
                # Try amixer
                try:
                    arg = "5%+" if direction == "up" else "5%-"
                    subprocess.run(
                        ["amixer", "sset", "Master", arg],
                        check=True, timeout=2, env=env,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    return True
                except Exception:
                    pass
                return False

            success = False
            if action in ("up", "down"):
                success = set_vol(action)
            elif action == "get":
                success = True

            if success:
                current_vol = get_vol()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok", "volume": current_vol}).encode('utf-8'))
            else:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'Failed to change system volume')
        except Exception as e:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(e).encode('utf-8'))

    def handle_translate(self):
        """POST {text, dst, src?} -> {translation, ms} (Mozilla engine; Gemma
        translations go through /proxy to the LLM)."""
        try:
            n = int(self.headers.get('Content-Length', 0))
            req = json.loads(self.rfile.read(n) or b'{}')
            text, dst = req.get('text', ''), req.get('dst', '')
            src = req.get('src', 'en')
            t0 = time.monotonic()
            out = mozilla_translate(text, dst, src)
            body = json.dumps({
                "translation": out, "ms": int((time.monotonic() - t0) * 1000),
            }, ensure_ascii=False).encode('utf-8')
            self.send_response(200)
        except ValueError as e:
            body = json.dumps({"error": str(e)}).encode('utf-8')
            self.send_response(400)
        except Exception as e:
            traceback.print_exc()
            body = json.dumps({"error": str(e)}).encode('utf-8')
            self.send_response(500)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_status_json(self):
        body = json.dumps({
            "service": "gemma-translator backend",
            "status": "ok",
            "realtime_ws_port": REALTIME_PORT,
            "input_langs": sorted(INPUT_LANGS),
            "tts_langs": sorted(TTS_LANG_MAP),
            "stt_engine": STT_ENGINE,
            "stt_en_model": STT_EN_MODEL if STT_ENGINE == "moonshine" else None,
            "stt_dictionary_terms": len(STT_DICTIONARY),
            "mt_engines": ["gemma"] + (["mozilla"] if mozilla_langs() else []),
            "mozilla_mt_langs": mozilla_langs(),
        }).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.startswith('/proxy'):
            self.handle_proxy()
            return
        if self.path.startswith('/api/stt'):
            self.handle_stt()
            return
        if self.path.startswith('/api/volume'):
            self.handle_volume()
            return
        if self.path.startswith('/api/translate'):
            self.handle_translate()
            return

        self.send_response(404)
        self.end_headers()

    def do_GET(self):
        if self.path.startswith('/proxy'):
            self.handle_proxy()
            return

        if self.path.startswith('/api/tts'):
            self.handle_tts()
            return
            
        if self.path.startswith('/api/volume'):
            self.handle_volume()
            return

        if self.path.split('?', 1)[0] == '/health':
            self.send_status_json()
            return

        # Clean path to serve static files (strip any ?query cache-buster)
        url_path = self.path.split('?', 1)[0]
        if url_path == '/':
            url_path = '/index.html'

        dist_dir = os.path.realpath(os.path.join(BASE_DIR, '..', 'frontend', 'dist'))
        if not os.path.exists(dist_dir):
            dist_dir = os.path.realpath(os.path.join(BASE_DIR, 'dist'))
        if not os.path.exists(dist_dir):
            # Headless (e.g. the Docker image): no UI here. The frontend runs
            # elsewhere and talks to the API/WebSocket; answer / with status.
            if url_path == '/index.html':
                self.send_status_json()
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'No UI is served by this backend (headless)')
            return

        filename = url_path.lstrip('/')
        filepath = os.path.realpath(os.path.join(dist_dir, filename))
        
        # Check if the file is within dist directory
        if not filepath.startswith(dist_dir + os.sep) and filepath != dist_dir:
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b'Forbidden')
            return

        if not os.path.exists(filepath) or os.path.isdir(filepath):
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'File not found')
            return

        # Determine MIME type
        ext = os.path.splitext(filepath)[1].lower()
        mime_types = {
            '.html': 'text/html',
            '.css': 'text/css',
            '.js': 'application/javascript',
            '.json': 'application/json',
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.gif': 'image/gif',
            '.svg': 'image/svg+xml',
            '.ico': 'image/x-icon',
        }
        content_type = mime_types.get(ext, 'application/octet-stream')

        # Read and serve file
        try:
            with open(filepath, 'rb') as f:
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.end_headers()
                self.wfile.write(f.read())
        except Exception as e:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(e).encode('utf-8'))

if __name__ == '__main__':
    # Allow port reuse
    socketserver.TCPServer.allow_reuse_address = True
    local_ip = "localhost"
    try:
        # Create a dummy socket to find local network IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass

    use_ssl = os.path.exists('cert.pem') and os.path.exists('key.pem')

    def _make_ssl_context():
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile='cert.pem', keyfile='key.pem')
        return context

    # Realtime WebSocket server (own thread + asyncio loop), sharing the
    # cached STT/TTS models and their locks with the HTTP handlers.
    from realtime import start_realtime_server
    start_realtime_server(
        REALTIME_PORT,
        {
            "get_stt_recognizer": get_stt_recognizer,
            "stt_lock": _stt_lock,
            "stt_engine": STT_ENGINE,
            "get_whistle": get_whistle,
            "get_segment_transcriber": get_segment_transcriber,
            "stt_dictionary": STT_DICTIONARY,
            "input_langs": INPUT_LANGS,
            "synthesize_wav": synthesize_wav,
            "mozilla_translate": mozilla_translate,
            "mozilla_load": mozilla_load,
        },
        ssl_context=_make_ssl_context() if use_ssl else None,
    )

    with socketserver.ThreadingTCPServer(("", PORT), ProxyHTTPRequestHandler) as httpd:
        if use_ssl:
            httpd.socket = _make_ssl_context().wrap_socket(httpd.socket, server_side=True)

        protocol = "https" if use_ssl else "http"
        print(f"===========================================================")
        print(f"Gemma translator backend running at:")
        print(f"👉 {protocol}://localhost:{PORT}")
        if local_ip != "localhost":
            print(f"👉 {protocol}://{local_ip}:{PORT} (Local Network)")
        print(f"Realtime WebSocket: {'wss' if use_ssl else 'ws'}://localhost:{REALTIME_PORT}")
        print(f"===========================================================")
        def _prewarm_models():
            try:
                # English is the input language; target TTS voices are loaded
                # when the UI picks a target (realtime "prepare").
                print(f"[Prewarm] Loading English STT ({STT_ENGINE}) into memory...", flush=True)
                if STT_ENGINE in ("whistle", "qwen3", "whisper"):
                    get_segment_transcriber()
                else:
                    get_stt_recognizer("en")
                print("[Prewarm] Models pre-warmed successfully.", flush=True)
            except Exception as e:
                print(f"[Prewarm Error] {e}", flush=True)

        threading.Thread(target=_prewarm_models, daemon=True).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")
