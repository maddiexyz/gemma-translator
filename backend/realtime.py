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
      -> SpeechSegmenter: cut at pauses (0.45 s) or after 8 s of speech
      -> Whisper small.en, once per utterance, vocabulary as hotwords
         (plus a self-paced partial pass about once a second)
      -> Mozilla translation, one ~10 ms call per utterance
      -> Piper TTS, one WAV per translated sentence

Protocol (JSON text frames unless noted):

  client -> server
    {"type": "prepare", "dst": "es", "tts": true}
                load Whisper, the en -> dst translation model and the dst
                voice (send on connect and whenever the target changes) so
                the first utterance isn't stuck behind a model load;
                answered with "prepared"
    {"type": "start", "session": "<id>", "dst": "es", "tts": true,
     "dictionary": ["Rajesh", "Kanpur"]}
                "dictionary" (optional): expected terms, passed to Whisper as
                hotwords; default: the backend's STT_DICTIONARY
    <binary>  raw little-endian Float32 PCM, 16 kHz mono, any length
    {"type": "stop", "session": "<id>"}
    {"type": "ping"}            answered with "pong"

  server -> client (every message carries "session")
    ready                       STT stream is live
    partial      {line, text}   in-progress transcript of the current utterance
    final        {line, text, audioStart, audioEnd}   utterance completed
                                (speaker paused / stop); times in seconds of
                                the session's audio
    translation  {seg, lines, text, mtMs}     translation of a segment
    tts          {seg, audio, ttsMs, seq}     base64 WAV for one sentence
    error        {message}
    done                        every queued line translated and spoken

  A "segment" is one or more completed lines translated together: if
  translation falls behind, every waiting line is merged into one request so
  latency recovers instead of snowballing.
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

import numpy as np

SAMPLE_RATE = 16000
DEBUG = os.environ.get("RT_DEBUG") == "1"
PAUSE_S = float(os.environ.get("RT_SEGMENT_PAUSE", "0.45"))        # silence that ends an utterance
MAX_SEGMENT_S = float(os.environ.get("RT_SEGMENT_MAX", "8"))       # force a cut in long speech
PARTIAL_S = float(os.environ.get("RT_SEGMENT_PARTIAL", "1.0"))     # partial text cadence (0 = off)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s*")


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


class SpeechSegmenter:
    """Cuts a 16 kHz stream into utterances for Whisper.

    Energy heuristic on 20 ms frames with an adaptive noise floor. It keeps
    the audio and reports where each utterance ends: a pause of PAUSE_S after
    speech, or a forced cut at the quietest frame of the last second once an
    utterance reaches MAX_SEGMENT_S.
    """

    FRAME = 320      # 20 ms
    PAD = 8          # frames (160 ms) kept after the last voiced frame
    LEAD = 15        # frames (300 ms) of leading silence kept before speech
    MIN_VOICED = 10  # frames (200 ms) of speech before an utterance counts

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
        """Add audio; return a list of finished (utterance, audio_end, audio_start)."""
        out = []
        data = np.concatenate([self.tail, audio])
        n = len(data) // self.FRAME
        self.tail = data[n * self.FRAME:]
        frames = data[: n * self.FRAME]
        self.buf = np.concatenate([self.buf, frames])
        for r in np.sqrt(np.mean(frames.reshape(n, self.FRAME) ** 2, axis=1)) if n else []:
            v = bool(r > max(0.01, self.noise * 3.0))
            # floor follows quiet frames quickly, loud frames very slowly
            self.noise += (0.05 if r < self.noise else 0.0005) * (r - self.noise)
            self.voiced.append((float(r), v))
            j = len(self.voiced)  # frames framed so far in buf
            if v:
                self.silence = 0
                self.n_voiced += 1
                self.last_voiced = j
            else:
                self.silence += 1
            if self.n_voiced >= self.MIN_VOICED and self.silence * 0.02 >= PAUSE_S:
                out.append(self._cut(j))
                self.silence = 0
            elif self.n_voiced >= self.MIN_VOICED and j * 0.02 >= MAX_SEGMENT_S:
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


class Session:
    """One push-to-talk utterance: owns an STT thread plus MT and TTS workers."""

    def __init__(self, ws, loop, deps, msg):
        self.ws = ws
        self.loop = loop
        self.deps = deps
        self.id = str(msg.get("session", ""))
        self.dst = msg.get("dst", "es")
        self.tts_enabled = bool(msg.get("tts", True))
        # Expected terms: the client's list, else the backend default.
        d = msg.get("dictionary")
        if isinstance(d, str):
            d = d.replace("\n", ",").split(",")
        d = [str(t).strip() for t in (d or []) if str(t).strip()][:200]
        self.dictionary = d or list(deps.get("stt_dictionary") or [])

        self.audio_q = queue.Queue()
        self.mt_q = asyncio.Queue()
        self.tts_q = asyncio.Queue()
        self.stt_done = asyncio.Event()
        self.seg = 0
        self.tts_seq = 0
        self.closed = False
        self.tasks = []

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
        threading.Thread(target=self._stt_worker, daemon=True).start()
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

    # ---- STT (dedicated thread: Whisper calls are blocking) -------------
    def _stt_worker(self):
        transcribe = self.deps["transcribe"]
        try:
            self.send_threadsafe("ready")
            print(f"[RT {self.id}] STT whisper ({len(self.dictionary)} dictionary terms)", flush=True)
            seg = SpeechSegmenter()
            line_no = 0
            audio_t = last_partial = partial_cost = 0.0

            def final(audio, audio_end, audio_start):
                nonlocal line_no
                t0 = time.monotonic()
                text = transcribe(audio, self.dictionary)
                line_id = f"w{line_no}"
                line_no += 1
                if DEBUG:
                    print(f"[RT {self.id}] final {len(audio)/SAMPLE_RATE:.1f}s audio "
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
                while True:  # coalesce backlog so a slow call doesn't snowball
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
                if (PARTIAL_S > 0 and cur is not None
                        and audio_t - last_partial >= max(PARTIAL_S, 4 * partial_cost)):
                    t0 = time.monotonic()
                    text = transcribe(cur, self.dictionary)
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

    # ---- MT (async task; Bergamot runs in the executor) -----------------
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
                translation = await self.loop.run_in_executor(
                    None, self.deps["translate"], text, self.dst)
                mt_ms = int((time.monotonic() - t_final) * 1000)
                print(f"[RT {self.id}] mt {mt_ms}ms ({len(items)} line(s)): {translation}", flush=True)
                await self.send("translation", seg=seg, lines=line_ids, text=translation, mtMs=mt_ms)
                if translation and self.tts_enabled:
                    for sent in split_sentences(translation):
                        self.tts_q.put_nowait((seg, sent, t_final))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                traceback.print_exc()
                await self.send("error", message=f"Translation: {e}")
            finally:
                for _ in items:
                    self.mt_q.task_done()

    # ---- TTS ------------------------------------------------------------
    async def _tts_worker(self):
        while True:
            seg, sent, t_final = await self.tts_q.get()
            try:
                wav = await self.loop.run_in_executor(
                    None, self.deps["synthesize_wav"], sent, self.dst)
                tts_ms = int((time.monotonic() - t_final) * 1000)
                self.tts_seq += 1
                await self.send(
                    "tts", seg=seg, seq=self.tts_seq, ttsMs=tts_ms,
                    audio=base64.b64encode(wav).decode("ascii"),
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                traceback.print_exc()
                await self.send("error", message=f"TTS: {e}")
            finally:
                self.tts_q.task_done()


def _prepare(deps, dst, tts):
    """Load Whisper, the en -> dst translation model and the dst voice."""
    for step in (
        lambda: deps["load_translation"](dst),
        deps["load_stt"],
        lambda: deps["synthesize_wav"]("ok", dst) if tts else None,
    ):
        try:
            step()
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
                src = m.get("src", deps["source_lang"])
                if src != deps["source_lang"]:
                    await ws.send(json.dumps({
                        "type": "error", "session": str(m.get("session", "")),
                        "message": f"Speech input must be '{deps['source_lang']}', not '{src}'",
                    }))
                    continue
                session = Session(ws, loop, deps, m)
                print(f"[RT] start {session.id}: en -> {session.dst}", flush=True)
                session.start()
            elif kind == "stop" and session is not None:
                # Finish in the background so the next "start" isn't blocked
                # while the previous utterance's last line is still translating.
                task = asyncio.create_task(session.finish())
                finishing.add(task)
                task.add_done_callback(finishing.discard)
                session = None
            elif kind == "prepare":
                dst, tts = str(m.get("dst", "")), bool(m.get("tts", True))

                async def prepare(dst=dst, tts=tts):
                    t0 = time.monotonic()
                    await loop.run_in_executor(None, _prepare, deps, dst, tts)
                    ms = int((time.monotonic() - t0) * 1000)
                    print(f"[RT] prepared en -> {dst} in {ms}ms", flush=True)
                    try:
                        await ws.send(json.dumps({"type": "prepared", "dst": dst, "ms": ms}))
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
