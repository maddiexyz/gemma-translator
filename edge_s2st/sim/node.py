"""A listener node: joins the hub's language group, synthesizes each segment with ONE loaded voice
and plays it in real time. Used in the containerized simulation (stand-in for a Cubie A7Z) and,
unchanged, on a real board.

    python sim/node.py --lang swh_Latn [--voice piper:sw_CD-lanfrica-medium] [--threads 2]
                       [--stream grow128|s32|whole] [--buffer-s 1.0] [--max-late-s 6.0]
                       [--hub IP] [--net-mode mcast|ucast] [--audio sim|aplay] [--ui none|status|curses]
                       [--log node.jsonl] [--duration S] [--mock TIMINGS.json] [--web PORT]

Audio output: "sim" is a software real-time playback clock (no sound card needed; underruns are
computed from when each chunk was ready); "aplay" additionally pipes the PCM to `aplay` (ALSA; on a
board the I2S/USB DAC; set APLAY_DEVICE). Playback rule: each segment waits until `buffer_s` seconds
of its audio exist (or its synthesis has finished), then plays back to back; an underrun is any
moment the playhead reaches audio that is not synthesized yet.
--web PORT (demo, sim/run_demo.sh): the web page stands in for the board's screen, speaker and
language knob. It serves the listener web app on PORT: the text as it arrives and the audio chunks as
they are synthesized (the browser plays them). Picking a language on that page switches THE NODE
(switch_lang: leave the old group, load that language's voice, join its group); last pick wins.
Skip rule: a segment whose playback could not start within `max_late_s` of its arrival is skipped.
--mock replaces the voice with a timing model (sleeps instead of computing) for scale tests.

Interfaces for the separately built hardware:
  * control: JSON datagrams to 127.0.0.1:CONTROL_PORT  {"cmd":"status"} | {"cmd":"lang","lang":..} |
    {"cmd":"volume","value":0..1} ; replies with the status JSON.
  * status/UI: NodeUI.update(status) - "status" writes /tmp/node_status.json each second,
    "curses" draws a text screen (needs a tty), "none" does nothing.
"""
import argparse
import collections
import json
import os
import queue
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from s2st.net import TARGETS, NodeNet  # noqa: E402

CONTROL_PORT = 5390


def proc_status():
    d = {}
    try:
        for line in open("/proc/self/status"):
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmHWM"):
                d[k] = int(v.split()[0]) / 1024.0
    except OSError:
        pass
    return d


def cg_mb(name):
    try:
        v = open(f"/sys/fs/cgroup/{name}").read().strip()
        return int(v) / 2 ** 20 if v.isdigit() else None
    except OSError:
        return None


class JsonLog:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8") if path else None
        self.lock = threading.Lock()

    def __call__(self, **ev):
        ev.setdefault("wall", time.time())
        if self.f:
            with self.lock:
                self.f.write(json.dumps(ev, ensure_ascii=False) + "\n")
                self.f.flush()


# ---------------------------------------------------------------------------------------------------
class NodeUI:
    def __init__(self, kind):
        self.kind, self.scr = kind, None
        if kind == "curses":
            import curses
            self.curses = curses
            self.scr = curses.initscr()

    def update(self, st):
        if self.kind == "status":
            tmp = "/tmp/node_status.json.tmp"
            json.dump(st, open(tmp, "w"))
            os.replace(tmp, "/tmp/node_status.json")
        elif self.kind == "curses" and self.scr is not None:
            s = self.scr
            s.erase()
            s.addstr(0, 0, f"{st['lang']}  voice {st['voice']}  link {st['link']}")
            s.addstr(1, 0, f"segments {st['segments']}  skipped {st['skipped']}  lost {st['lost']}")
            s.addstr(2, 0, f"backlog {st['backlog_s']:.1f} s  underruns {st['underruns']}")
            s.addstr(3, 0, (st.get("last_text") or "")[:70])
            s.refresh()

    def close(self):
        if self.scr is not None:
            self.curses.endwin()


class Player:
    """Real-time playback clock. add_chunk(seg, n_samples, sr, t_ready) as chunks become ready;
    end_segment(seg) when its synthesis is done. Underruns are derived from the ready times."""

    def __init__(self, buffer_s, aplay=None):
        self.buffer_s, self.aplay = buffer_s, aplay
        self.play_until = 0.0          # wall time when everything scheduled so far has played
        self.cur = None
        self.underruns = 0
        self.underrun_s = 0.0
        self.lock = threading.Lock()

    def begin_segment(self, seg):
        self.cur = {"seg": seg, "chunks": [], "start": None, "dur": 0.0, "underruns": 0, "underrun_s": 0.0}

    def add_chunk(self, pcm, sr, t_ready):
        c = self.cur
        dur = len(pcm) / sr
        c["chunks"].append((t_ready, dur))
        if self.aplay is not None:
            try:
                self.aplay.stdin.write(pcm.tobytes())
            except (BrokenPipeError, OSError):
                self.aplay = None
        with self.lock:
            if c["start"] is None:
                buffered = sum(d for _, d in c["chunks"])
                if buffered >= self.buffer_s:
                    self._start(t_ready)
            else:
                self._append(t_ready, dur)

    def _start(self, t_ready):
        c = self.cur
        c["start"] = max(t_ready, self.play_until)
        self.play_until = c["start"]
        for _, d in c["chunks"]:
            self.play_until += d
        c["dur"] = sum(d for _, d in c["chunks"])

    def _append(self, t_ready, dur):
        c = self.cur
        if t_ready > self.play_until:           # playhead ran dry: underrun
            gap = t_ready - self.play_until
            c["underruns"] += 1
            c["underrun_s"] += gap
            self.underruns += 1
            self.underrun_s += gap
            self.play_until = t_ready
        self.play_until += dur
        c["dur"] += dur

    def end_segment(self, t_done):
        with self.lock:
            if self.cur["start"] is None and self.cur["chunks"]:
                self._start(max(t_done, self.cur["chunks"][-1][0]))
            c, self.cur = self.cur, None
        return c

    def backlog(self, now=None):
        return max(0.0, self.play_until - (now or time.time()))


# ---------------------------------------------------------------------------------------------------
class MockVoice:
    """Timing model of a voice: per-language seconds of audio per character, and first-chunk /
    total synthesis time = a + b * audio_s, fitted from real runs (sim/fit_timings.py). Sleeps."""

    def __init__(self, timings, voice_id, lang):
        t = json.load(open(timings))[voice_id]
        self.sec_per_char, self.first, self.total = t["audio_s_per_char"], t["first_audio"], t["synth_wall"]
        self.sample_rate, self.voice_id, self.lang, self.engine = 16000, voice_id, lang, "mock"

    def chunks(self, text, scale=None):
        import numpy as np
        audio_s = max(0.2, len(text) * self.sec_per_char * (scale or 1.0))
        t_first = self.first["a"] + self.first["b"] * audio_s
        t_total = max(t_first, self.total["a"] + self.total["b"] * audio_s)
        n = max(1, int(audio_s / 1.5))
        t0 = time.time()
        for i in range(n):
            due = t0 + t_first + (t_total - t_first) * (i / max(1, n - 1) if n > 1 else 1.0)
            time.sleep(max(0.0, due - time.time()))
            yield np.zeros(int(self.sample_rate * audio_s / n), np.int16)


class TraceFeeder:
    """Stands in for NodeNet on a board without a hub: replays a recorded text trace
    (sim/make_traces.py: [{"t": offset_s, "seg": id, "x": text, "e": src_end_offset_s}, ...]) in real time."""

    def __init__(self, path, lang, on_segment, speed=1.0):
        d = json.load(open(path, encoding="utf-8"))
        self.items = d["langs"][lang] if "langs" in d else d
        self.on_segment, self.speed = on_segment, speed
        self.delay, self.repair_lat, self.n = [], [], 0
        self.stop_ev = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="trace").start()
        return self

    def _run(self):
        t0 = time.time()
        for i, it in enumerate(self.items):
            due = t0 + it["t"] / self.speed
            if self.stop_ev.wait(max(0.0, due - time.time())):
                return
            now = time.time()
            self.n += 1
            self.on_segment({"q": i + 1, "s": it.get("seg"), "x": it["x"], "t_send": now, "t_recv": now, "t_deliver": now,
                             "via": "trace", "e": t0 + it.get("e", it["t"]) / self.speed, "n": 1})

    def close(self):
        self.stop_ev.set()

    def snapshot(self):
        return {"stats": {"delivered": self.n}, "latest": self.n, "missing": 0, "cpu_s": 0.0, "mode": "trace"}


try:
    from server.channels import CHANNELS as _CHANNELS
    _CH_NAME = {c[0]: c[1] for c in _CHANNELS}
except Exception:  # noqa: BLE001 - names are cosmetic
    _CH_NAME = {}


def release_memory():
    """After dropping a voice: collect it and hand freed heap pages back to the OS (glibc)."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def web_seg(m):
    """Segment id for the web app: the hub's segment id (starts at 0), else the per-language seq."""
    return m["s"] if m.get("s") is not None else m["q"]


class Node:
    def __init__(self, a):
        self.a = a
        self.log = JsonLog(a.log)
        self.node_id = a.node_id or socket.gethostname()
        self.q = queue.Queue()
        self.stats = collections.Counter()
        self.state = "idle"
        self.state_cpu = collections.Counter()
        self.state_wall = collections.Counter()
        self.audio_s_total = 0.0
        self.last_text = ""
        self.volume = 1.0
        self.stop_ev = threading.Event()
        self.switch_lock = threading.Lock()     # one language switch at a time
        self.synth_lock = threading.Lock()      # held while a segment is synthesized with self.voice
        self.abort = threading.Event()          # cut the current segment short (language switch)
        self.ui = NodeUI(a.ui)
        aplay = None
        if a.audio == "aplay":
            import subprocess
            aplay = subprocess.Popen(["aplay", "-q", "-D", os.environ.get("APLAY_DEVICE", "default"), "-t", "raw",
                                      "-f", "S16_LE", "-r", "22050", "-c", "1"], stdin=subprocess.PIPE)
        self.player = Player(a.buffer_s, aplay)
        m = proc_status()
        self.log(ev="node_boot", node=self.node_id, rss_mb=round(m.get("VmRSS", 0), 1), cg_mb=cg_mb("memory.current"),
                 args=vars(a))
        self.web = None
        if a.web:
            from server import BroadcastServer
            self.web = BroadcastServer(port=a.web, name=f"Node {self.node_id}").start()
        self.voice = None
        self.aud_segs = {}
        if getattr(a, "receive_mode", "auto") != "audio":
            self._load_voice(a.lang, a.voice)
        else:
            # Audio-only node: no local Piper/MMS voice loaded (~55 MB RAM total). Warm up Opus decoder.
            import io, numpy as np, soundfile as sf
            buf = io.BytesIO()
            sf.write(buf, np.zeros(4800, np.float32), 48000, format="OGG", subtype="OPUS")
            sf.read(io.BytesIO(buf.getvalue()), dtype="int16")
            self.log(ev="voice_loaded", lang=a.lang, voice="opus_decoder", load_s=0.0, cpu_s=0.0)
        if a.trace:
            self.net = TraceFeeder(a.trace, a.lang, self._on_segment, a.trace_speed).start()
        else:
            self.net = NodeNet(a.lang, self.node_id, self._on_segment, mode=a.net_mode,
                               hub=(a.hub, 5399) if a.hub else None, nack=not a.no_nack, log=self.log,
                               static_group=getattr(a, "static_group", False)).start()

    # --- voice ------------------------------------------------------------------------------------
    def _load_voice(self, lang, voice_id):
        t0, c0 = time.time(), time.process_time()
        if self.a.mock:
            self.voice = MockVoice(self.a.mock, voice_id, lang)
            self.chunker = self.voice.chunks
        else:
            from s2st import tts
            fc, ch, gr = {"grow128": (None, None, None), "s32": (32, 32, False), "jump128": (32, 128, False)}.get(
                self.a.stream, (None, None, None))
            self.voice = tts.Voice(lang, voice=voice_id, threads=self.a.threads)
            be = self.voice.backend
            if self.a.stream == "whole":
                self.chunker = lambda text, scale=None: [self.voice._sentence(text, scale)]
            else:
                def chunker(text, scale=None, be=be):
                    for p in be.chunks(text, length_scale=scale, chunk=ch, overlap=None, first_chunk=fc, grow=gr):
                        yield tts._to_int16(p, normalize=False)
                self.chunker = chunker
            # warm-up so the first real segment does not pay one-time costs
            for _ in self.chunker("1"):
                pass
        m = proc_status()
        self.log(ev="voice_loaded", lang=lang, voice=self.voice.voice_id if hasattr(self.voice, "voice_id") else voice_id,
                 load_s=round(time.time() - t0, 3), cpu_s=round(time.process_time() - c0, 3),
                 rss_mb=round(m.get("VmRSS", 0), 1), hwm_mb=round(m.get("VmHWM", 0), 1), cg_mb=cg_mb("memory.current"))

    # --- receive -> synthesize -> play -----------------------------------------------------------
    def _on_segment(self, m):
        if m.get("l", self.a.lang) != self.a.lang:      # late delivery from the group we just left
            return
        self.stats["received"] += 1
        self.q.put(m)
        if self.web is not None:
            self.web.publish_text(self.a.lang, web_seg(m), m["x"], True, m.get("e"))
        self.log(ev="seg_rx", q=m["q"], seg=m.get("s"), t_send=m.get("t_send"), t_recv=m.get("t_recv"),
                 t_deliver=m.get("t_deliver"), via=m.get("via"), chars=len(m["x"]), backlog_s=round(self.player.backlog(), 3))

    def _tts_loop(self):
        while not self.stop_ev.is_set():
            try:
                m = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            with self.synth_lock:
                if m.get("l", self.a.lang) == self.a.lang:
                    self._speak(m)

    def _speak_audio_pkt(self, m, pkt):
        import base64
        from s2st.audio_cast import decode_opus_chunk

        kind = pkt.get("k")
        seg_id = pkt.get("seg")
        if kind == "aud":
            raw = base64.b64decode(pkt["b64"])
            self.state = "decode"
            pcm, sr, dec_w, dec_c = decode_opus_chunk(raw)
            t_ready = time.time()
            self.state = "idle"
            dur_s = len(pcm) / float(sr) if sr else 0.0
            st = self.aud_segs.get(seg_id)
            if st is None:
                self.player.begin_segment(seg_id)
                st = {"t_arr0": m.get("t_recv", t_ready), "dec0_ms": dec_w * 1000.0,
                      "dec_total_ms": 0.0, "dec_cpu_s": 0.0, "audio_s": 0.0, "chunks": 0, "bytes": 0}
                self.aud_segs[seg_id] = st
            st["dec_total_ms"] += dec_w * 1000.0
            st["dec_cpu_s"] += dec_c
            st["audio_s"] += dur_s
            st["chunks"] += 1
            st["bytes"] += len(raw)
            self.audio_s_total += dur_s
            self.player.add_chunk(pcm, sr, t_ready)
            if self.web is not None:
                self.web.publish_audio(self.a.lang, seg_id, pcm, sr, m.get("e"), False)
            if pkt.get("eos"):
                self._finish_audio_seg(seg_id, m, t_ready)
        elif kind == "aud_eos":
            self._finish_audio_seg(seg_id, m, time.time())

    def _finish_audio_seg(self, seg_id, m, t_done):
        st = self.aud_segs.pop(seg_id, None)
        if st is None:
            return
        if self.web is not None:
            self.web.publish_audio(self.a.lang, seg_id, b"", 0, m.get("e"), True)
        seg = self.player.end_segment(t_done)
        self.stats["spoken"] += 1
        self.log(ev="seg_aud", q=m["q"], seg=seg_id, chunks=st["chunks"], audio_s=round(st["audio_s"], 3),
                 opus_bytes=st["bytes"], dec0_ms=round(st["dec0_ms"], 3), dec_total_ms=round(st["dec_total_ms"], 3),
                 cpu_s=round(st["dec_cpu_s"], 5),
                 arrival_to_audio_s=round(((seg["start"] or t_done) - st["t_arr0"]), 4) if seg else 0.0,
                 underruns=seg["underruns"] if seg else 0,
                 underrun_s=round(seg["underrun_s"], 4) if seg else 0.0)

    def _speak(self, m):
        from s2st.audio_cast import parse_audio_packet
        pkt = parse_audio_packet(m.get("x", ""))
        if pkt is not None:
            self._speak_audio_pkt(m, pkt)
            return
        if self.voice is None:
            return
        now = time.time()
        start_est = max(now, self.player.play_until)
        late = start_est - m["t_recv"]
        if late > self.a.max_late_s:
            self.stats["skipped"] += 1
            self.log(ev="seg_skip", q=m["q"], seg=m.get("s"), late_s=round(late, 3), queue=self.q.qsize())
            if self.web is not None:
                self.web.publish_notice("skip", f"Skipped a sentence: this node fell {late:.1f} s behind.",
                                        langs=[self.a.lang])
            return
        scale = self.a.fast_scale if late > self.a.rate_late_s else None    # behind: speak faster
        if scale:
            self.stats["sped_up"] += 1
        self.state = "synth"
        lang, sid = self.a.lang, web_seg(m)
        c0, t0 = time.process_time(), time.time()
        self.player.begin_segment(m["q"])
        first = None
        n_samples, sr = 0, self.voice.sample_rate
        for pcm in self.chunker(m["x"], scale):
            if self.abort.is_set():
                break
            t = time.time()
            if first is None:
                first = t
            n_samples += len(pcm)
            self.player.add_chunk(pcm, sr, t)
            if self.web is not None:
                self.web.publish_audio(lang, sid, pcm, sr, m.get("e"), False)
        if self.web is not None:
            self.web.publish_audio(lang, sid, b"", 0, m.get("e"), True)
        t_done = time.time()
        seg = self.player.end_segment(t_done)
        cpu = time.process_time() - c0
        self.state = "idle"
        audio_s = n_samples / sr if sr else 0.0
        self.audio_s_total += audio_s
        self.stats["spoken"] += 1
        self.last_text = m["x"]
        self.log(ev="seg_tts", q=m["q"], seg=m.get("s"), chars=len(m["x"]), t_recv=m["t_recv"], t_send=m.get("t_send"),
                 t_src_end=m.get("e"), t_synth0=t0, t_first_chunk=first, t_synth_done=t_done,
                 play_start=seg["start"], play_end=(seg["start"] or t_done) + seg["dur"], audio_s=round(audio_s, 3),
                 synth_s=round(t_done - t0, 4), cpu_s=round(cpu, 4), rtf=round((t_done - t0) / audio_s, 4) if audio_s else None,
                 underruns=seg["underruns"], underrun_s=round(seg["underrun_s"], 4), chunks=len(seg["chunks"]),
                 arrival_to_audio_s=round((seg["start"] or t_done) - m["t_recv"], 4), queue=self.q.qsize(),
                 late_s=round(late, 3), scale=scale)

    # --- language switch: the board's language knob (in the demo, the web page's picker) ----------
    def switch_lang(self, lang, voice=None, why="control"):
        with self.switch_lock:
            if lang == self.a.lang or lang not in TARGETS:
                return False
            old, t0 = self.a.lang, time.time()
            name = lambda l: _CH_NAME.get(l, l)
            self.log(ev="lang_switch_start", old=old, new=lang, why=why)
            if self.web is not None:
                self.web.publish_notice("switch", f"Switching this node to {name(lang)}: loading the voice...", langs=[lang])
                self.web.publish_notice("switch", f"This node switched to {name(lang)}.", langs=[old])
            self.net.close()                        # leave the old language's group
            self.abort.set()                        # stop the segment being synthesized
            with self.synth_lock:
                self.a.lang = lang
                if voice is None and not self.a.mock:
                    from s2st.tts import PRIMARY
                    voice = PRIMARY[lang]
                self.a.voice = voice
                while True:                         # queued text of the old language
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        break
                self.player.play_until = 0.0         # the page drops the old language's audio
                self.voice = self.chunker = None    # free the old voice before loading the new one
                release_memory()
                self._load_voice(lang, voice)
                self.abort.clear()
            self.net = NodeNet(lang, self.node_id, self._on_segment, mode=self.a.net_mode,
                               hub=(self.a.hub, 5399) if self.a.hub else None, nack=not self.a.no_nack,
                               log=self.log).start()
            dt = time.time() - t0
            self.log(ev="lang_switch", old=old, new=lang, why=why, switch_s=round(dt, 3))
            if self.web is not None:
                self.web.publish_notice("switch", f"{name(lang)} voice ready ({dt:.1f} s).", langs=[lang])
            return True

    def _web_follow_loop(self):
        """Demo: a listener page that joins a channel (connects with ?lang=, or picks a language)
        turns the node's knob to that language. Last pick wins."""
        prev = {}
        while not self.stop_ev.wait(0.3):
            try:
                counts = self.web.listener_counts()
            except Exception:
                continue
            rose = [l for l, n in counts.items() if l in TARGETS and n > prev.get(l, 0) and l != self.a.lang]
            prev = counts
            if rose:
                try:
                    self.switch_lang(rose[-1], why="web")
                except Exception as e:     # keep the node alive; report on the page and in the log
                    self.log(ev="lang_switch_error", new=rose[-1], err=repr(e))
                    self.web.publish_notice("switch", f"Could not switch to {rose[-1]}: {e}", langs=[rose[-1]])

    def status(self):
        n = self.net.snapshot()
        return {"node": self.node_id, "lang": self.a.lang, "voice": self.a.voice, "link": "up" if n["latest"] else "waiting",
                "segments": self.stats["spoken"], "skipped": self.stats["skipped"], "lost": n["stats"].get("lost", 0),
                "backlog_s": self.player.backlog(), "underruns": self.player.underruns, "queue": self.q.qsize(),
                "last_text": self.last_text, "volume": self.volume}

    def _control_loop(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", CONTROL_PORT))
        s.settimeout(0.5)
        while not self.stop_ev.is_set():
            try:
                b, addr = s.recvfrom(4096)
                m = json.loads(b)
            except (socket.timeout, ValueError):
                continue
            if m.get("cmd") == "volume":
                self.volume = float(m.get("value", 1.0))
            elif m.get("cmd") == "lang" and m.get("lang") and m["lang"] != self.a.lang:
                self.switch_lang(m["lang"], m.get("voice"), why="control")
            s.sendto(json.dumps(self.status()).encode(), addr)

    def _sample_loop(self):
        last_t, last_c = time.time(), sum(os.times()[:2])
        while not self.stop_ev.wait(1.0):
            now, c = time.time(), sum(os.times()[:2])
            st = self.state if self.state == "synth" else ("receiving" if self.net.snapshot()["latest"] else "idle")
            self.state_cpu[st] += c - last_c
            self.state_wall[st] += now - last_t
            m = proc_status()
            self.log(ev="res", rss_mb=round(m.get("VmRSS", 0), 1), hwm_mb=round(m.get("VmHWM", 0), 1),
                     cg_mb=cg_mb("memory.current"), cpu_pct=round(100 * (c - last_c) / max(1e-6, now - last_t), 1),
                     state=st, backlog_s=round(self.player.backlog(now), 3), queue=self.q.qsize())
            try:
                self.ui.update(self.status())
            except Exception:
                pass
            last_t, last_c = now, c

    def run(self):
        import signal
        signal.signal(signal.SIGTERM, lambda *_: self.stop_ev.set())     # docker stop -> clean end record
        loops = [self._tts_loop, self._sample_loop, self._control_loop]
        if self.web is not None:
            loops.append(self._web_follow_loop)
        ths = [threading.Thread(target=f, daemon=True) for f in loops]
        for t in ths:
            t.start()
        t_end = time.time() + self.a.duration if self.a.duration else None
        try:
            while not self.stop_ev.is_set() and (t_end is None or time.time() < t_end):
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        self.stop_ev.set()
        time.sleep(0.3)
        m = proc_status()
        self.log(ev="node_end", net=self.net.snapshot(), stats=dict(self.stats), underruns=self.player.underruns,
                 underrun_s=round(self.player.underrun_s, 3), audio_s=round(self.audio_s_total, 2),
                 cpu_s=round(sum(os.times()[:2]), 2), hwm_mb=round(m.get("VmHWM", 0), 1), cg_peak_mb=cg_mb("memory.peak"),
                 state_cpu_s={k: round(v, 2) for k, v in self.state_cpu.items()},
                 state_wall_s={k: round(v, 1) for k, v in self.state_wall.items()},
                 delay=self.net.delay, repair_lat=self.net.repair_lat)
        self.ui.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--voice", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stream", default="grow128", choices=["grow128", "s32", "jump128", "whole"])
    ap.add_argument("--buffer-s", type=float, default=1.0)
    ap.add_argument("--max-late-s", type=float, default=6.0, help="skip a segment that would start later than this")
    ap.add_argument("--rate-late-s", type=float, default=2.5, help="above this predicted lateness, speak faster")
    ap.add_argument("--fast-scale", type=float, default=0.8, help="length scale when late (0.8 = 1.25x speed)")
    ap.add_argument("--hub", default=os.environ.get("HUB_IP"))
    ap.add_argument("--net-mode", default=None, choices=[None, "mcast", "ucast"])
    ap.add_argument("--receive-mode", default="auto", choices=["auto", "text", "audio"],
                    help="audio = skip loading local TTS voice and decode hub OGG/Opus chunks only")
    ap.add_argument("--static-group", action="store_true",
                    help="join the language's permanent CANONICAL_GROUPS multicast address immediately on boot")
    ap.add_argument("--no-nack", action="store_true")
    ap.add_argument("--audio", default="sim", choices=["sim", "aplay"])
    ap.add_argument("--ui", default="status", choices=["none", "status", "curses"])
    ap.add_argument("--log", default=None)
    ap.add_argument("--node-id", default=None)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--mock", default=None, help="timing-model JSON (sim/fit_timings.py) instead of a real voice")
    ap.add_argument("--trace", default=None, help="text trace JSON (sim/make_traces.py) instead of the network")
    ap.add_argument("--trace-speed", type=float, default=1.0)
    ap.add_argument("--web", type=int, default=0, help="demo: serve the listener web app on this port")
    a = ap.parse_args()
    if a.voice is None and not a.mock and a.receive_mode != "audio":
        from s2st.tts import PRIMARY
        a.voice = PRIMARY[a.lang]
    Node(a).run()


if __name__ == "__main__":
    main()
