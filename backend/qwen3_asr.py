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

"""Qwen3-ASR-0.6B speech-to-text via antirez/qwen-asr (pure C) and ctypes.

Used by STT_ENGINE=qwen3. Picked for Indian-accented English: on the Voice
Arena Monsoon en-IN set (conversational Indian English) it measured far below
Moonshine / Whisper-small / Whistle WER (backend/tools/bench_indic.py).

The C engine memory-maps the BF16 safetensors weights and runs on OpenBLAS;
on 4 x86 cores it transcribes at ~0.3x realtime. A "dictionary" of expected
terms (names, places, jargon) is injected as the model's system prompt.
The prompt encoding is cached until it changes, so a fixed dictionary costs
nothing after the first utterance. Biasing is soft: it nudges spelling and
word choice, it does not force output.

The library is built in the Docker image (see Dockerfile, stage qwen-asr);
weights download from Qwen/Qwen3-ASR-0.6B on first use.
"""

import ctypes
import os
import threading

import numpy as np

QWEN_ASR_LIB = os.environ.get("QWEN_ASR_LIB", "/opt/qwen-asr/libqwen_asr.so")
QWEN_ASR_REPO = os.environ.get("QWEN_ASR_REPO", "Qwen/Qwen3-ASR-0.6B")
QWEN_ASR_FILES = ["config.json", "generation_config.json", "model.safetensors", "vocab.json", "merges.txt"]

# Language names the C engine expects for --language / force_language.
LANGUAGE_NAMES = {
    "en": "English", "es": "Spanish", "ar": "Arabic", "ja": "Japanese",
    "zh": "Chinese", "ko": "Korean", "hi": "Hindi", "de": "German", "fr": "French",
}


def model_dir():
    """Local directory of the weights; downloaded once (cached under HOME)."""
    d = os.environ.get("QWEN_ASR_MODEL_DIR")
    if d:
        return d
    from huggingface_hub import snapshot_download
    target = os.path.join(os.path.expanduser("~"), ".cache", "qwen3-asr", QWEN_ASR_REPO.split("/")[-1])
    return snapshot_download(QWEN_ASR_REPO, local_dir=target, allow_patterns=QWEN_ASR_FILES)


def format_dictionary(terms):
    """System prompt for a list of expected terms ("" = no biasing)."""
    terms = [t.strip() for t in (terms or []) if t and t.strip()]
    if not terms:
        return ""
    # Wording follows the engine's README ("Preserve spelling: ...").
    return "Preserve spelling: " + ", ".join(terms)


class Qwen3ASR:
    """One loaded model. Not re-entrant: calls are serialized by a lock."""

    def __init__(self, threads=4, model_path=None):
        L = ctypes.CDLL(QWEN_ASR_LIB)
        L.qwen_load.restype = ctypes.c_void_p
        L.qwen_load.argtypes = [ctypes.c_char_p]
        L.qwen_free.argtypes = [ctypes.c_void_p]
        L.qwen_set_threads.argtypes = [ctypes.c_int]
        L.qwen_set_prompt.restype = ctypes.c_int
        L.qwen_set_prompt.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.qwen_set_force_language.restype = ctypes.c_int
        L.qwen_set_force_language.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.qwen_transcribe_audio.restype = ctypes.c_void_p
        L.qwen_transcribe_audio.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._libc = ctypes.CDLL(None)
        self._libc.free.argtypes = [ctypes.c_void_p]
        self._L = L
        self._lock = threading.Lock()
        L.qwen_set_threads(int(threads))
        path = model_path or model_dir()
        self._ctx = L.qwen_load(path.encode())
        if not self._ctx:
            raise RuntimeError(f"qwen_load failed for {path}")
        self._prompt = None
        self._language = None

    def transcribe(self, audio, language="en", dictionary=None):
        """16 kHz mono float samples -> text. dictionary: list of expected terms."""
        prompt = format_dictionary(dictionary)
        lang = LANGUAGE_NAMES.get(language, language or "")
        a = np.ascontiguousarray(audio, dtype=np.float32)
        with self._lock:
            # Only touch the prompt/language when they change: the engine
            # caches the encoded prompt and resets that cache on every set.
            if prompt != self._prompt:
                self._L.qwen_set_prompt(self._ctx, prompt.encode())
                self._prompt = prompt
            if lang != self._language:
                self._L.qwen_set_force_language(self._ctx, lang.encode())
                self._language = lang
            ptr = self._L.qwen_transcribe_audio(
                self._ctx, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(a))
            if not ptr:
                return ""
            try:
                return ctypes.string_at(ptr).decode("utf-8", "replace").strip()
            finally:
                self._libc.free(ptr)

    def close(self):
        if self._ctx:
            self._L.qwen_free(self._ctx)
            self._ctx = None
