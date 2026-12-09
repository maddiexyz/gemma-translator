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

"""Realtime (streaming) translation over WebSocket.

Pipeline per push-to-talk session, all stages overlapping:

    mic frames (binary, Float32 16 kHz mono)
      -> Moonshine streaming STT  (partial text + "line completed" on pauses)
      -> translation: Gemma via litert-lm, stream=true (token deltas per
         completed line), or Mozilla's Firefox Translations models ("mt":
         "mozilla"; en -> de/es/fr, one ~10 ms call per line)
      -> moonshine-voice TTS  (one WAV per translated sentence)

Protocol (JSON text frames unless noted):

  client -> server
    {"type": "prepare", "src": "en", "dst": "es", "tts": true, "model": "gemma4-e2b",
     "mt": "gemma"}
                preload STT for src and the TTS voice for dst, and warm the
                translation engine ("mt": "gemma" | "mozilla"; default gemma)
                (send on connect and whenever the target changes) so the first
                utterance isn't stuck behind a model load; answered with "prepared"
    {"type": "start", "session": "<id>", "src": "en", "dst": "es",
     "srcName": "English", "dstName": "Spanish", "tts": true,
     "model": "gemma4-e2b", "mt": "gemma", "dictionary": ["Rajesh", "Kanpur"]}
                "dictionary" (optional): expected terms for segment engines
                (qwen3 system prompt / whistle keywords); default: the
                backend's STT_DICTIONARY
    <binary>  raw little-endian Float32 PCM, 16 kHz mono, any length
    {"type": "stop", "session": "<id>"}

  server -> client (every message carries "session")
    ready                       STT stream is live
    partial      {line, text}   in-progress transcript of the current line
    final        {line, text, audioStart, audioEnd}   line completed (speaker paused /
                                stop); times in seconds of the session's audio
    mt_delta     {seg, lines, text}           next translated token(s)
    translation  {seg, lines, text, mtMs}     full translation of a segment
    tts          {seg, audio, ttsMs, seq}     base64 WAV for one sentence

  A "segment" is one or more completed lines translated together: if the LLM
  falls behind, every line waiting in the queue is merged into one request so
  latency recovers instead of snowballing.
    error        {message}      (e.g. "start" with a src not in STT_INPUT_LANGS)
    done                        every queued line translated and spoken
"""

import asyncio
import base64
import json
import os
import queue
import re
import threading
import time
import traceback
import urllib.request

import numpy as np

LLM_URL = os.environ.get("LITERT_URL", "http://127.0.0.1:9379/v1/chat/completions")
SAMPLE_RATE = 16000
# STT update scheduling. Moonshine only discovers that a line is complete
# (and emits partial text) when we ask it to update the transcript, and the
# cost of an update depends on the model:
#  - streaming archs (English: medium-streaming) are incremental and cheap,
#    so we simply update every STREAMING_UPDATE_INTERVAL seconds;
#  - non-streaming archs (the other languages: base/tiny) re-decode the whole
#    in-progress line on every update (~1.3 s for a 3 s Spanish line on a
#    desktop CPU), so frequent updates fall behind real time. For those we
#    update when a cheap energy detector sees the speaker pause (to finalize
#    lines promptly) and only occasionally while they are still talking.
STREAMING_UPDATE_INTERVAL = float(os.environ.get("RT_STT_UPDATE_INTERVAL", "0.3"))
PARTIAL_UPDATE_INTERVAL = float(os.environ.get("RT_STT_PARTIAL_INTERVAL", "3.0"))
PAUSE_TRIGGERS = (0.5, 1.0)  # seconds of trailing silence that trigger an update
DEBUG = os.environ.get("RT_DEBUG") == "1"

# Segment-based engines (STT_ENGINE=qwen3 or whistle): neither streams
# cheaply (Whistle's stream API slows as the stream grows; Qwen3-ASR is an
# encoder + LLM decoder), but both transcribe a short utterance in one fast
# batch call. So utterances are cut at pauses (SpeechSegmenter) and each one
# is transcribed once, with occasional self-paced partial passes.
def _env(name, old, default):  # RT_SEGMENT_* (RT_WHISTLE_* kept as aliases)
    return float(os.environ.get(name, os.environ.get(old, default)))
WHISTLE_PAUSE_S = _env("RT_SEGMENT_PAUSE", "RT_WHISTLE_PAUSE", "0.45")              # silence that ends a line
WHISTLE_MAX_SEGMENT_S = _env("RT_SEGMENT_MAX", "RT_WHISTLE_MAX_SEGMENT", "8")       # force a cut in long speech
WHISTLE_PARTIAL_S = _env("RT_SEGMENT_PARTIAL", "RT_WHISTLE_PARTIAL", "1.0")         # partial text cadence (0 = off)
SEGMENT_ENGINES = ("whistle", "qwen3", "whisper")
# Optionally give the LLM the previous N source lines as context. Off by
# default: with gemma4-e2b it measurably leaks context into the output (it
# re-translates the previous line), and standalone fragments translate fine.
# If enabled, context goes in the system prompt, because litert-lm prefills
# multi-turn chat history very slowly (+2.5 s measured for two prior turns).
CONTEXT_LINES = int(os.environ.get("RT_CONTEXT_LINES", "0"))

# Fast Piper voices for realtime speech output. Kokoro (the batch-mode
# default) synthesizes at ~0.8x realtime on CPU, Piper at ~0.04x, which is
# what keeps speech output inside a 2-3 s budget. Japanese has no Piper
# voice, so it stays on Kokoro (slower). Arabic/Korean defaults are Piper.
REALTIME_TTS_VOICES = {
    "en": "piper_en_US-amy-medium",
    "es": "piper_es_MX-ald-medium",
    "de": "piper_de_DE-thorsten-medium",
    "fr": "piper_fr_FR-siwis-medium",
    "zh": "piper_zh_CN-huayan-medium",
}
# Translation engines a client may pick per session ("mt" in start/prepare).
# gemma: the LLM, streamed clause by clause. mozilla: Firefox Translations
# models (mozilla_mt.py; en -> de/es/fr), one ~10 ms call per line.
MT_ENGINES = ("gemma", "mozilla")

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s*")
# Clause boundaries at which a partially generated translation is handed to
# TTS while the LLM keeps generating (so long lines start speaking early).
_CLAUSE_END = re.compile(r"[.!?;:,،؟](?=\s|$)|[。！？；：，、]")
# Don't speak tiny fragments: wait for at least this many characters.
MIN_TTS_CHARS = 24


def split_sentences(text, limit=180):
    """Split into sentence-sized TTS chunks (<= ~limit chars, word-safe)."""
    out = []
    for sent in _SENTENCE_SPLIT.split(text):
        sent = sent.strip()
        while len(sent) > limit:
            cut = sent.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            out.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if sent:
            out.append(sent)
    return out


class PauseDetector:
    """Tiny energy-based voice activity tracker (20 ms frames, adaptive floor).

    Only used to *schedule* Moonshine updates; Moonshine's own VAD still
    decides where lines start and end, so misjudging a frame only costs a
    slightly early or late update, never a wrong transcript.
    """

    FRAME = 320  # 20 ms at 16 kHz

    def __init__(self):
        self.noise = 0.005
        self.silence = 0.0          # seconds since the last voiced frame
        self.speech_pending = False  # voiced audio not yet finalized into a line

    def feed(self, audio):
        """Returns True if, somewhere in this audio, a pause after speech
        crossed one of PAUSE_TRIGGERS. Checked per frame (not just at the end)
        because a slow STT update means audio arrives in big batches, and a
        pause in the middle of a batch must still trigger an update."""
        crossed = False
        n = len(audio) // self.FRAME
        if n == 0:
            return False
        frames = audio[: n * self.FRAME].reshape(n, self.FRAME)
        step = self.FRAME / SAMPLE_RATE
        for rms in np.sqrt(np.mean(frames * frames, axis=1)):
            if rms > max(0.01, self.noise * 3.0):
                self.silence = 0.0
                self.speech_pending = True
            else:
                before = self.silence
                self.silence += step
                if self.speech_pending and any(before < th <= self.silence for th in PAUSE_TRIGGERS):
                    crossed = True
            # floor follows quiet frames quickly, loud frames very slowly
            k = 0.05 if rms < self.noise else 0.0005
            self.noise += k * (rms - self.noise)
        return crossed


class SpeechSegmenter:
    """Cuts a 16 kHz stream into utterances for batch STT (Whistle).

    Same energy heuristic as PauseDetector (20 ms frames, adaptive noise
    floor), but it keeps the audio and reports where each utterance ends: a
    pause of WHISTLE_PAUSE_S after speech, or a forced cut at the quietest
    recent frame once a segment reaches WHISTLE_MAX_SEGMENT_S.
    """

    FRAME = 320
    PAD = 8        # frames (160 ms) kept after the last voiced frame
    LEAD = 15      # frames (300 ms) of leading silence kept before speech
    MIN_VOICED = 10  # frames (200 ms) of speech before a segment counts

    def __init__(self):
        self.buf = np.zeros(0, dtype=np.float32)  # audio since the last cut
        self.offset = 0          # absolute sample index of buf[0]
        self.voiced = []         # per framed frame in buf: (rms, is_voiced)
        self.tail = np.zeros(0, dtype=np.float32)  # < 1 frame, not yet framed
        self.noise = 0.005
        self.silence = 0     # frames since the last voiced frame
        self.n_voiced = 0    # voiced frames in buf
        self.last_voiced = 0  # frame index just after the last voiced frame

    def _cut(self, k):
        """Emit buf[:k frames]; keep the rest."""
        end = min(k, self.last_voiced + self.PAD)
        seg = self.buf[: end * self.FRAME]
        audio_end = (self.offset + self.last_voiced * self.FRAME) / SAMPLE_RATE
        first = next((i for i, (_, v) in enumerate(self.voiced[:k]) if v), 0)
        audio_start = (self.offset + first * self.FRAME) / SAMPLE_RATE
        self.buf = self.buf[k * self.FRAME:]
        self.voiced = self.voiced[k:]
        self.offset += k * self.FRAME
        self.n_voiced = sum(v for _, v in self.voiced)
        self.last_voiced = max((i + 1 for i, (_, v) in enumerate(self.voiced) if v), default=0)
        return seg, audio_end, audio_start

    def feed(self, audio):
        """Add audio; return a list of finished (segment, audio_end_seconds)."""
        out = []
        data = np.concatenate([self.tail, audio])
        n = len(data) // self.FRAME
        self.tail = data[n * self.FRAME:]
        frames = data[: n * self.FRAME]
        self.buf = np.concatenate([self.buf, frames])
        for r in np.sqrt(np.mean(frames.reshape(n, self.FRAME) ** 2, axis=1)) if n else []:
            v = bool(r > max(0.01, self.noise * 3.0))
            self.noise += (0.05 if r < self.noise else 0.0005) * (r - self.noise)
            self.voiced.append((float(r), v))
            j = len(self.voiced)  # frames framed so far in buf
            if v:
                self.silence = 0
                self.n_voiced += 1
                self.last_voiced = j
            else:
                self.silence += 1
            if self.n_voiced >= self.MIN_VOICED and self.silence * 0.02 >= WHISTLE_PAUSE_S:
                out.append(self._cut(j))
                self.silence = 0
            elif self.n_voiced >= self.MIN_VOICED and j * 0.02 >= WHISTLE_MAX_SEGMENT_S:
                # cut at the quietest frame of the last second
                lo = max(1, j - 50)
                k = lo + int(np.argmin([rv for rv, _ in self.voiced[lo:j]]))
                self.last_voiced = min(self.last_voiced, k)
                out.append(self._cut(k))
            elif self.n_voiced == 0 and j > self.LEAD:
                drop = j - self.LEAD  # no speech yet: keep only a short lead-in
                self.buf = self.buf[drop * self.FRAME:]
                self.voiced = self.voiced[drop:]
                self.offset += drop * self.FRAME
                self.last_voiced = 0
        return out

    def current(self):
        """The utterance in progress (for partial text), or None."""
        if self.n_voiced < self.MIN_VOICED:
            return None
        return self.buf[: (self.last_voiced + self.PAD) * self.FRAME]

    def flush(self):
        """End of stream: the unfinished utterance, if it has speech."""
        if self.n_voiced < self.MIN_VOICED:
            return None
        return self._cut(len(self.voiced))


def build_messages(src_name, dst_name, text, context):
    system = (
        f"You are a live speech interpreter. Translate the user's {src_name} "
        f"speech into natural {dst_name}. Each message is a fragment of a live "
        f"transcript and may be an incomplete sentence; translate it as-is "
        f"without completing it. Output ONLY the {dst_name} translation: no "
        f"quotes, no notes, no explanations, no JSON."
    )
    recent = " ".join(context[-CONTEXT_LINES:]) if CONTEXT_LINES > 0 else ""
    if recent:
        system += (
            f'\n\nFor context only (already translated, do not repeat it), '
            f'the speaker just said: "{recent}"'
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]


def llm_stream(messages, model):
    """Blocking generator yielding content deltas from an OpenAI-style SSE stream."""
    body = json.dumps({"model": model, "messages": messages, "stream": True}).encode()
    req = urllib.request.Request(
        LLM_URL, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            for choice in chunk.get("choices", []):
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    yield delta


class Session:
    """One push-to-talk utterance: owns an STT stream plus MT and TTS workers."""

    def __init__(self, ws, loop, deps, msg):
        self.ws = ws
        self.loop = loop
        self.deps = deps
        self.id = str(msg.get("session", ""))
        self.src = msg.get("src", "en")
        self.dst = msg.get("dst", "es")
        self.src_name = msg.get("srcName", self.src)
        self.dst_name = msg.get("dstName", self.dst)
        self.tts_enabled = bool(msg.get("tts", True))
        self.model = msg.get("model") or "gemma4-e2b"
        self.mt = msg.get("mt") if msg.get("mt") in MT_ENGINES else "gemma"
        # Expected terms for segment engines: the client's list, else the
        # backend default (STT_DICTIONARY / STT_DICTIONARY_FILE).
        d = msg.get("dictionary")
        if isinstance(d, str):
            d = [t for t in d.replace("\n", ",").split(",")]
        d = [str(t).strip() for t in (d or []) if str(t).strip()][:200]
        self.dictionary = d or list(deps.get("stt_dictionary") or [])

        self.audio_q = queue.Queue()
        self.mt_q = asyncio.Queue()
        self.tts_q = asyncio.Queue()
        self.stt_done = asyncio.Event()
        self.context = []  # recent source lines, for the LLM prompt
        self.seg = 0
        self.tts_seq = 0
        self.tts_voice = REALTIME_TTS_VOICES.get(self.dst)
        self.closed = False
        self.tasks = []
        self._line_completed = False
        self._finalized = set()

    # ---- outbound -------------------------------------------------------
    async def send(self, type_, **fields):
        if self.closed:
            return
        fields.update(type=type_, session=self.id)
        try:
            await self.ws.send(json.dumps(fields, ensure_ascii=False))
        except Exception:
            self.closed = True

    def send_threadsafe(self, type_, **fields):
        asyncio.run_coroutine_threadsafe(self.send(type_, **fields), self.loop)

    # ---- lifecycle ------------------------------------------------------
    def start(self):
        worker = self._segment_worker if self.deps.get("stt_engine") in SEGMENT_ENGINES else self._stt_worker
        threading.Thread(target=worker, daemon=True).start()
        if self.tts_enabled:
            # Load the TTS voice now, while the user is still talking, so the
            # first sentence doesn't pay the model-load cost.
            self.loop.run_in_executor(None, self._warm_tts)
        self.tasks = [
            asyncio.create_task(self._mt_worker()),
            asyncio.create_task(self._tts_worker()),
        ]

    def feed(self, data: bytes):
        if len(data) % 4:
            data = data[: len(data) - len(data) % 4]
        if data:
            self.audio_q.put(np.frombuffer(data, dtype="<f4").copy())

    async def finish(self):
        """Flush STT, wait for every line to be translated/spoken, then 'done'."""
        self.audio_q.put(None)
        try:
            await self.stt_done.wait()
            await self.mt_q.join()
            await self.tts_q.join()
            await self.send("done")
        finally:  # also on cancel (client disconnected mid-finish)
            self.abort()

    def abort(self):
        self.audio_q.put(None)
        for t in self.tasks:
            t.cancel()
        self.closed = True

    # ---- STT (dedicated thread: Moonshine calls are blocking) -----------
    def _stt_worker(self):
        get_recognizer, stt_lock = self.deps["get_stt_recognizer"], self.deps["stt_lock"]
        stream = None
        try:
            recognizer = get_recognizer(self.src)
            arch = getattr(recognizer, "_model_arch", None)
            streaming = "STREAMING" in str(getattr(arch, "name", arch)).upper()
            with stt_lock:
                # Huge interval: add_audio never updates on its own; we decide when.
                stream = recognizer.create_stream(update_interval=1e9)
                stream.add_listener(self._on_stt_event)
                stream.start()
            self.send_threadsafe("ready")
            print(f"[RT {self.id}] STT {self.src} arch={getattr(arch, 'name', arch)} "
                  f"({'streaming' if streaming else 'pause-triggered'} updates)", flush=True)

            pause = PauseDetector()
            audio_t = 0.0        # seconds of audio received
            last_update = 0.0    # audio time of the last update
            last_cost = 0.0      # wall seconds the last update took

            while True:
                chunk = self.audio_q.get()
                if chunk is None:
                    break
                # Coalesce any backlog so a slow update doesn't snowball.
                parts = [chunk]
                stop = False
                while True:
                    try:
                        nxt = self.audio_q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        stop = True
                        break
                    parts.append(nxt)
                audio = np.concatenate(parts) if len(parts) > 1 else chunk
                audio_t += len(audio) / SAMPLE_RATE
                paused = pause.feed(audio)
                with stt_lock:
                    stream.add_audio(audio, SAMPLE_RATE)
                if stop:
                    break

                since = audio_t - last_update
                if streaming:
                    due = since >= STREAMING_UPDATE_INTERVAL
                else:
                    # Pause -> update now to finalize the line. Otherwise a
                    # periodic update (partials, and a safety net if the energy
                    # detector misjudges the mic), self-paced to the model's speed.
                    due = paused or since >= max(PARTIAL_UPDATE_INTERVAL, 3 * last_cost)
                if due:
                    t0 = time.monotonic()
                    self._line_completed = False
                    with stt_lock:
                        stream.update_transcription()
                    last_cost = time.monotonic() - t0
                    last_update = audio_t
                    if DEBUG:
                        print(f"[RT {self.id}] update @{audio_t:.2f}s silence={pause.silence:.2f} "
                              f"cost={last_cost:.2f}s completed={self._line_completed}", flush=True)
                    if self._line_completed and pause.silence > 0:
                        pause.speech_pending = False
            with stt_lock:
                stream.stop()  # transcribes the tail and emits LineCompleted
        except Exception as e:
            traceback.print_exc()
            self.send_threadsafe("error", message=f"STT: {e}")
        finally:
            if stream is not None:
                with stt_lock:
                    stream.close()
            self.loop.call_soon_threadsafe(self.stt_done.set)

    def _segment_worker(self):
        """STT with a batch engine (Qwen3-ASR / Whistle): segment at pauses,
        transcribe each utterance once, with the session's dictionary."""
        stt_lock = self.deps["stt_lock"]
        try:
            transcribe = self.deps["get_segment_transcriber"]()
            engine = self.deps.get("stt_engine")
            self.send_threadsafe("ready")
            print(f"[RT {self.id}] STT {engine} (pause-segmented batch, "
                  f"{len(self.dictionary)} dictionary terms)", flush=True)
            seg = SpeechSegmenter()
            line_no = 0
            audio_t = last_partial = partial_cost = 0.0

            def run(audio):
                with stt_lock:
                    return transcribe(audio, self.src, self.dictionary)

            def final(audio, audio_end, audio_start):
                nonlocal line_no
                t0 = time.monotonic()
                text = run(audio)
                line_id = f"w{line_no}"
                line_no += 1
                if DEBUG:
                    print(f"[RT {self.id}] {engine} final {len(audio)/SAMPLE_RATE:.1f}s audio "
                          f"in {time.monotonic()-t0:.2f}s: {text}", flush=True)
                if text:
                    print(f"[RT {self.id}] final: {text}", flush=True)
                    self.send_threadsafe("final", line=line_id, text=text,
                                         audioStart=round(audio_start, 3), audioEnd=round(audio_end, 3))
                    self.loop.call_soon_threadsafe(
                        self.mt_q.put_nowait, (line_id, text, time.monotonic()))

            while True:
                chunk = self.audio_q.get()
                if chunk is None:
                    break
                parts, stop = [chunk], False
                while True:  # coalesce backlog
                    try:
                        nxt = self.audio_q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        stop = True
                        break
                    parts.append(nxt)
                audio = np.concatenate(parts) if len(parts) > 1 else chunk
                audio_t += len(audio) / SAMPLE_RATE
                for seg_audio, audio_end, audio_start in seg.feed(audio):
                    final(seg_audio, audio_end, audio_start)
                    last_partial = audio_t
                if stop:
                    break
                # Live partial text for the utterance in progress, self-paced
                # so it never takes more than ~1/4 of the CPU time.
                cur = seg.current()
                if (WHISTLE_PARTIAL_S > 0 and cur is not None
                        and audio_t - last_partial >= max(WHISTLE_PARTIAL_S, 4 * partial_cost)):
                    t0 = time.monotonic()
                    text = run(cur)
                    partial_cost = time.monotonic() - t0
                    last_partial = audio_t
                    if text:
                        self.send_threadsafe("partial", line=f"w{line_no}", text=text)
            tail = seg.flush()
            if tail is not None:
                final(*tail)
        except Exception as e:
            traceback.print_exc()
            self.send_threadsafe("error", message=f"STT: {e}")
        finally:
            self.loop.call_soon_threadsafe(self.stt_done.set)

    def _on_stt_event(self, event):
        from moonshine_voice.transcriber import LineCompleted, LineTextChanged

        line = getattr(event, "line", None)
        if line is None:
            return
        text = (line.text or "").strip()
        line_id = str(line.line_id)
        if isinstance(event, LineCompleted):
            self._line_completed = True
            if line_id in self._finalized:  # stop() can re-report the last line
                return
            self._finalized.add(line_id)
            if text:
                print(f"[RT {self.id}] final: {text}", flush=True)
                # audioEnd: where the line ends in the session's audio
                # timeline (seconds), so clients can measure true latency.
                self.send_threadsafe(
                    "final", line=line_id, text=text,
                    audioStart=round(line.start_time, 3),
                    audioEnd=round(line.start_time + line.duration, 3),
                )
                self.loop.call_soon_threadsafe(
                    self.mt_q.put_nowait, (line_id, text, time.monotonic())
                )
        elif isinstance(event, LineTextChanged) and not line.is_complete and text:
            self.send_threadsafe("partial", line=line_id, text=text)

    # ---- MT (async task; LLM HTTP stream runs in a thread) --------------
    async def _mt_worker(self):
        while True:
            items = [await self.mt_q.get()]
            # Merge any backlog into one request (see "segment" in the docstring).
            while not self.mt_q.empty():
                items.append(self.mt_q.get_nowait())
            line_ids = [i[0] for i in items]
            text = " ".join(i[1] for i in items)
            t_final = items[-1][2]
            self.seg += 1
            seg = self.seg
            try:
                translation = await self._translate(seg, line_ids, text, t_final)
                mt_ms = int((time.monotonic() - t_final) * 1000)
                print(f"[RT {self.id}] mt {mt_ms}ms ({len(items)} line(s)): {translation}", flush=True)
                await self.send(
                    "translation", seg=seg, lines=line_ids, text=translation, mtMs=mt_ms
                )
                self.context.append(text)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                traceback.print_exc()
                await self.send("error", message=f"Translation: {e}")
            finally:
                for _ in items:
                    self.mt_q.task_done()

    async def _translate(self, seg, line_ids, text, t_final):
        if self.mt == "mozilla":
            return await self._translate_mozilla(seg, line_ids, text, t_final)
        return await self._translate_llm(seg, line_ids, text, t_final)

    async def _translate_mozilla(self, seg, line_ids, text, t_final):
        """One blocking Bergamot call (~10 ms per line); no streaming needed."""
        out = await self.loop.run_in_executor(
            None, self.deps["mozilla_translate"], text, self.dst, self.src
        )
        await self.send("mt_delta", seg=seg, lines=line_ids, text=out)
        if out and self.tts_enabled:
            for sent in split_sentences(out):
                self.tts_q.put_nowait((seg, sent, t_final))
        return out

    async def _translate_llm(self, seg, line_ids, text, t_final):
        """Stream the LLM translation to the client, and hand each completed
        clause to TTS as soon as it is generated."""
        bridge = asyncio.Queue()
        messages = build_messages(self.src_name, self.dst_name, text, self.context)

        def work():
            try:
                for delta in llm_stream(messages, self.model):
                    self.loop.call_soon_threadsafe(bridge.put_nowait, ("d", delta))
                self.loop.call_soon_threadsafe(bridge.put_nowait, ("end", None))
            except Exception as e:  # surfaced to the async side
                self.loop.call_soon_threadsafe(bridge.put_nowait, ("err", e))

        def speak(chunk):
            chunk = chunk.strip().strip('"').strip()
            if chunk and self.tts_enabled:
                for sent in split_sentences(chunk):
                    self.tts_q.put_nowait((seg, sent, t_final))

        self.loop.run_in_executor(None, work)
        out = ""
        spoken = 0  # chars of `out` already queued for TTS
        while True:
            kind, val = await bridge.get()
            if kind == "d":
                out += val
                await self.send("mt_delta", seg=seg, lines=line_ids, text=val)
                # Last clause boundary that leaves a big-enough chunk.
                cut = None
                for mm in _CLAUSE_END.finditer(out, spoken):
                    if mm.end() - spoken >= MIN_TTS_CHARS:
                        cut = mm.end()
                if cut is not None:
                    speak(out[spoken:cut])
                    spoken = cut
            elif kind == "err":
                raise val
            else:
                speak(out[spoken:])
                return out.strip().strip('"').strip()

    def _warm_tts(self):
        try:
            self._synthesize("ok")
        except Exception:
            traceback.print_exc()

    def _synthesize(self, text):
        synth = self.deps["synthesize_wav"]
        if self.tts_voice:
            try:
                return synth(text, self.dst, self.tts_voice)
            except Exception as e:
                # e.g. offline and the Piper voice was never downloaded
                print(f"[RT] voice {self.tts_voice} unavailable ({e}); using default", flush=True)
                self.tts_voice = None
        return synth(text, self.dst)

    async def _tts_worker(self):
        while True:
            seg, sent, t_final = await self.tts_q.get()
            try:
                wav = await self.loop.run_in_executor(None, self._synthesize, sent)
                tts_ms = int((time.monotonic() - t_final) * 1000)
                self.tts_seq += 1
                await self.send(
                    "tts",
                    seg=seg,
                    seq=self.tts_seq,
                    ttsMs=tts_ms,
                    audio=base64.b64encode(wav).decode("ascii"),
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                traceback.print_exc()
                await self.send("error", message=f"TTS: {e}")
            finally:
                self.tts_q.task_done()


_llm_warm = threading.Event()


def _prepare(deps, src, dst, tts, model="gemma4-e2b", mt="gemma"):
    """Load the STT recognizer for src and the TTS voice for dst, and warm up
    the translation engine: the LLM once per process (its first request is
    ~3 s slower), or the Mozilla model for src->dst (blocking)."""
    if mt == "mozilla":
        try:
            deps["mozilla_load"](dst, src)
        except Exception:
            traceback.print_exc()
    elif not _llm_warm.is_set():
        try:
            for _ in llm_stream([{"role": "user", "content": "Say OK."}], model):
                pass
            _llm_warm.set()
        except Exception as e:
            print(f"[RT] LLM warmup failed: {e}", flush=True)
    if src in deps["input_langs"]:
        try:
            if deps.get("stt_engine") in SEGMENT_ENGINES:
                deps["get_segment_transcriber"]()
            else:
                deps["get_stt_recognizer"](src)
        except Exception:
            traceback.print_exc()
    if not tts or not dst:
        return
    voice = REALTIME_TTS_VOICES.get(dst)
    try:
        deps["synthesize_wav"]("ok", dst, voice)
    except Exception:
        if voice:  # fall back to the default voice, as Session does
            try:
                deps["synthesize_wav"]("ok", dst)
            except Exception:
                traceback.print_exc()


async def _handler(ws, deps):
    loop = asyncio.get_running_loop()
    session = None
    finishing = set()
    print(f"[RT] client connected: {ws.remote_address}", flush=True)
    try:
        async for msg in ws:
            if isinstance(msg, (bytes, bytearray)):
                if session is not None:
                    session.feed(bytes(msg))
                continue
            try:
                m = json.loads(msg)
            except json.JSONDecodeError:
                continue
            kind = m.get("type")
            if kind == "start":
                if session is not None:  # start without stop: drop the old one
                    session.abort()
                    session = None
                src = m.get("src", "en")
                if src not in deps["input_langs"]:
                    await ws.send(json.dumps({
                        "type": "error", "session": str(m.get("session", "")),
                        "message": f"Speech input in '{src}' is disabled "
                                   f"(STT_INPUT_LANGS={','.join(sorted(deps['input_langs']))})",
                    }))
                    continue
                session = Session(ws, loop, deps, m)
                print(f"[RT] start {session.id}: {session.src} -> {session.dst} ({session.mt})", flush=True)
                session.start()
            elif kind == "stop" and session is not None:
                # Finish in the background so the next "start" isn't blocked
                # while the previous utterance's last line is still translating.
                task = asyncio.create_task(session.finish())
                finishing.add(task)
                task.add_done_callback(finishing.discard)
                session = None
            elif kind == "prepare":
                src, dst = str(m.get("src", "en")), str(m.get("dst", ""))
                tts = bool(m.get("tts", True))
                model = m.get("model") or "gemma4-e2b"
                mt = m.get("mt") if m.get("mt") in MT_ENGINES else "gemma"

                async def prepare(src=src, dst=dst, tts=tts, model=model, mt=mt):
                    t0 = time.monotonic()
                    await loop.run_in_executor(None, _prepare, deps, src, dst, tts, model, mt)
                    ms = int((time.monotonic() - t0) * 1000)
                    print(f"[RT] prepared {src} -> {dst} ({mt}) in {ms}ms", flush=True)
                    try:
                        await ws.send(json.dumps({"type": "prepared", "src": src, "dst": dst, "ms": ms}))
                    except Exception:
                        pass

                asyncio.create_task(prepare())
            elif kind == "ping":
                await ws.send(json.dumps({"type": "pong"}))
    except Exception as e:
        print(f"[RT] connection error: {e}", flush=True)
    finally:
        if session is not None:
            session.abort()
        for task in finishing:
            task.cancel()
        print("[RT] client disconnected", flush=True)


def start_realtime_server(port, deps, ssl_context=None):
    """Run the WebSocket server on its own thread + event loop."""
    from websockets.asyncio.server import serve

    async def main():
        async with serve(
            lambda ws: _handler(ws, deps),
            "",
            port,
            ssl=ssl_context,
            max_size=None,
            ping_interval=20,
        ):
            await asyncio.Future()

    def run():
        try:
            asyncio.run(main())
        except Exception:
            traceback.print_exc()

    t = threading.Thread(target=run, daemon=True, name="realtime-ws")
    t.start()
    return t
