"""Minimal optional web-demo listener server for phones/browsers on the Pi Wi-Fi AP.

Enabled ONLY when launched with `--web-demo` / `--web-demo-port <port>` (off by default).
Connect an iPhone/phone to the Pi's Wi-Fi (`S2ST-Translate`) and open `http://10.42.0.1:8080/`:
  - Pick any active broadcast language.
  - When hub is in TEXT mode: prints live translated text.
  - When hub is in AUDIO mode: plays live synthesized speech via Web Audio API (native iOS Safari).
"""
import asyncio
import json
import struct
import threading
from typing import Dict, List, Optional

import numpy as np
from aiohttp import WSMsgType, web

_LANG_NAMES = {
    "npi_Deva": ("Nepali", "NE", False),
    "dzo_Tibt": ("Dzongkha", "DZ", False),
    "urd_Arab": ("Urdu", "UR", True),
    "afr_Latn": ("Afrikaans", "AF", False),
    "swh_Latn": ("Swahili", "SW", False),
    "fra_Latn": ("French", "FR", False),
    "zsm_Latn": ("Malay", "MS", False),
    "mya_Mymr": ("Burmese", "MY", False),
    "sin_Sinh": ("Sinhala", "SI", False),
    "vie_Latn": ("Vietnamese", "VI", False),
}

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>S2ST Live</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0; padding: 14px; font-family: -apple-system, BlinkMacSystemFont, sans-serif;
    background: #0d121a; color: #e6edf3; min-height: 100dvh; display: flex; flex-direction: column; gap: 12px;
  }
  header { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  h1 { margin: 0; font-size: 18px; letter-spacing: 0.5px; }
  .pill {
    font-size: 12px; font-weight: 700; padding: 5px 10px; border-radius: 999px;
    background: #1f2b3d; color: #b8c7dc;
  }
  .pill.live { background: #196339; color: #eafff2; }
  .pill.load { background: #7d5312; color: #fff4d6; }
  #langs { display: flex; flex-wrap: wrap; gap: 8px; }
  .lang-btn {
    border: 1px solid #2b3a54; background: #151d2b; color: #c7d4e6;
    border-radius: 10px; padding: 10px 14px; font-size: 15px; font-weight: 600; cursor: pointer;
  }
  .lang-btn.active { background: #1f5ca8; border-color: #79c0ff; color: #fff; }
  #text-view {
    flex: 1; background: #121925; border: 1px solid #26344a; border-radius: 12px;
    padding: 14px; overflow-y: auto; display: none; flex-direction: column; gap: 12px;
  }
  .line {
    font-size: 20px; line-height: 1.45; padding-bottom: 10px; border-bottom: 1px solid #1e2a3d;
  }
  .line:last-child { border-bottom: none; }
  .rtl { direction: rtl; text-align: right; }
  #audio-view {
    flex: 1; background: #121925; border: 1px solid #26344a; border-radius: 12px;
    padding: 24px 16px; display: none; flex-direction: column; align-items: center; justify-content: center; gap: 16px;
    text-align: center;
  }
  #audio-btn {
    width: 100%; max-width: 280px; padding: 18px 20px; border-radius: 14px; border: none;
    background: #1a6e3e; color: #fff; font-size: 18px; font-weight: 700; cursor: pointer;
  }
  #audio-btn.muted { background: #2d3b52; color: #c7d4e6; }
  #audio-status { font-size: 14px; color: #93a7c4; }
  .empty { color: #7f92ae; font-size: 15px; text-align: center; margin: auto; }
</style>
</head>
<body>
  <header>
    <h1>S2ST Demo</h1>
    <span id="status" class="pill">CONNECTING</span>
  </header>
  <div id="langs"></div>
  <div id="text-view"><div class="empty">Waiting for translation...</div></div>
  <div id="audio-view">
    <button id="audio-btn">Tap to Listen</button>
    <div id="audio-status">Audio mode — tap once to enable sound</div>
  </div>
<script>
(() => {
  const statusEl = document.getElementById('status');
  const langsEl = document.getElementById('langs');
  const textView = document.getElementById('text-view');
  const audioView = document.getElementById('audio-view');
  const audioBtn = document.getElementById('audio-btn');
  const audioStatus = document.getElementById('audio-status');

  let ws = null;
  let state = { status: 'READY', mode: 'text', langs: [] };
  let selected = null;
  let actx = null;
  let audioEnabled = false;
  let nextPlay = 0;

  function renderLangs() {
    langsEl.innerHTML = '';
    const codes = state.langs.map(l => l.code);
    if (!selected || !codes.includes(selected)) {
      selected = codes.length ? codes[0] : null;
      if (selected && ws && ws.readyState === 1) {
        ws.send(JSON.stringify({ k: 'tune', lang: selected }));
      }
    }
    state.langs.forEach(l => {
      const b = document.createElement('button');
      b.className = 'lang-btn' + (l.code === selected ? ' active' : '');
      b.textContent = l.name;
      b.onclick = () => {
        selected = l.code;
        nextPlay = 0;
        textView.innerHTML = '<div class="empty">Listening for ' + l.name + '...</div>';
        renderLangs();
        if (ws && ws.readyState === 1) {
          ws.send(JSON.stringify({ k: 'tune', lang: selected }));
        }
      };
      langsEl.appendChild(b);
    });
  }

  function renderMode() {
    const modeTag = (state.mode || 'text').toUpperCase();
    statusEl.textContent = state.status === 'LIVE' ? ('LIVE · ' + modeTag) : state.status;
    statusEl.className = 'pill' + (state.status === 'LIVE' ? ' live' : (state.status === 'LOADING' ? ' load' : ''));
    if (state.mode === 'audio') {
      textView.style.display = 'none';
      audioView.style.display = 'flex';
      updateAudioBtn();
    } else {
      audioView.style.display = 'none';
      textView.style.display = 'flex';
    }
  }

  function updateAudioBtn() {
    const cur = state.langs.find(l => l.code === selected);
    const lname = cur ? cur.name : '';
    if (!audioEnabled) {
      audioBtn.textContent = 'Tap to Listen' + (lname ? ' (' + lname + ')' : '');
      audioBtn.className = '';
      audioStatus.textContent = 'Tap once to unlock audio on your phone';
    } else {
      audioBtn.textContent = 'Listening' + (lname ? ' · ' + lname : '') + ' (Tap to Mute)';
      audioBtn.className = 'muted';
      audioStatus.textContent = state.status === 'LIVE' ? 'Receiving live audio stream' : 'Waiting for hub to go live...';
    }
  }

  audioBtn.onclick = async () => {
    if (!actx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      actx = new AC();
    }
    if (actx.state === 'suspended') {
      await actx.resume();
    }
    audioEnabled = !audioEnabled;
    nextPlay = 0;
    updateAudioBtn();
  };

  function playPcmFrame(buf) {
    if (!audioEnabled || !actx || buf.byteLength <= 4) return;
    const view = new DataView(buf);
    const sr = view.getUint32(0, true);
    const n = (buf.byteLength - 4) >> 1;
    if (!sr || n <= 0) return;
    const f32 = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      f32[i] = view.getInt16(4 + i * 2, true) / 32768.0;
    }
    const ab = actx.createBuffer(1, n, sr);
    ab.copyToChannel(f32, 0);
    const src = actx.createBufferSource();
    src.buffer = ab;
    src.connect(actx.destination);
    const now = actx.currentTime;
    if (nextPlay < now + 0.02 || nextPlay > now + 4.0) {
      nextPlay = now + 0.04;
    }
    src.start(nextPlay);
    nextPlay += ab.duration;
    audioStatus.textContent = 'Playing live audio...';
  }

  function appendText(lang, txt) {
    if (lang !== selected || !txt) return;
    const empty = textView.querySelector('.empty');
    if (empty) empty.remove();
    const div = document.createElement('div');
    const meta = state.langs.find(l => l.code === lang);
    div.className = 'line' + (meta && meta.rtl ? ' rtl' : '');
    div.textContent = txt;
    textView.appendChild(div);
    while (textView.children.length > 25) {
      textView.removeChild(textView.firstChild);
    }
    textView.scrollTop = textView.scrollHeight;
  }

  function connect() {
    const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    ws = new WebSocket(proto + location.host + '/ws');
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      if (selected) ws.send(JSON.stringify({ k: 'tune', lang: selected }));
    };
    ws.onmessage = ev => {
      if (ev.data instanceof ArrayBuffer) {
        playPcmFrame(ev.data);
        return;
      }
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.k === 'state') {
        const modeChanged = msg.mode !== state.mode;
        state = msg;
        renderLangs();
        if (modeChanged) nextPlay = 0;
        renderMode();
      } else if (msg.k === 'text') {
        appendText(msg.lang, msg.text);
      }
    };
    ws.onclose = () => {
      statusEl.textContent = 'RECONNECTING';
      statusEl.className = 'pill load';
      setTimeout(connect, 1500);
    };
  }
  connect();
})();
</script>
</body>
</html>
"""


class WebDemoServer:
    """Thread-safe minimal aiohttp WebSocket demo server running in its own daemon thread."""

    def __init__(self, port: int = 8080, host: str = "0.0.0.0") -> None:
        self.port = int(port)
        self.host = host
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._stop_ev: Optional[asyncio.Event] = None
        self._clients: Dict[web.WebSocketResponse, Optional[str]] = {}
        self._state = {"k": "state", "status": "READY", "mode": "text", "langs": []}

    def start(self) -> "WebDemoServer":
        self._thread = threading.Thread(target=self._run, daemon=True, name="web-demo")
        self._thread.start()
        self._ready.wait(timeout=5.0)
        return self

    def stop(self) -> None:
        if self._loop is not None and self._stop_ev is not None:
            try:
                self._loop.call_soon_threadsafe(self._stop_ev.set)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def set_state(self, status: str, mode: str, langs: List[str]) -> None:
        lang_objs = []
        for code in langs:
            name, short, rtl = _LANG_NAMES.get(code, (code, code[:2].upper(), False))
            lang_objs.append({"code": code, "name": name, "short": short, "rtl": rtl})
        st = {"k": "state", "status": status, "mode": mode, "langs": lang_objs}
        self._state = st
        self._dispatch(self._broadcast_json(st))

    def publish_text(self, lang: str, seg_id: int, text: str) -> None:
        if not text or not text.strip() or self._state.get("mode") != "text":
            return
        msg = json.dumps({"k": "text", "lang": lang, "seg": seg_id, "text": text}, ensure_ascii=False)
        self._dispatch(self._send_text_lang(lang, msg))

    def publish_pcm(self, lang: str, seg_id: int, pcm_f32, sr: int) -> None:
        if self._state.get("mode") != "audio":
            return
        arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        m = float(np.max(np.abs(arr)))
        if m > 1e-8:
            arr = arr * min(1.0, 0.95 / m)
        pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
        frame = struct.pack("<I", int(sr)) + pcm16.tobytes()
        self._dispatch(self._send_bin_lang(lang, frame))

    def _dispatch(self, coro) -> None:
        if self._loop is None or self._loop.is_closed():
            coro.close()
            return
        try:
            asyncio.run_coroutine_threadsafe(coro, self._loop)
        except Exception:
            coro.close()

    async def _broadcast_json(self, obj: dict) -> None:
        payload = json.dumps(obj, ensure_ascii=False)
        dead = []
        for ws in list(self._clients.keys()):
            try:
                await ws.send_str(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.pop(ws, None)

    async def _send_text_lang(self, lang: str, payload: str) -> None:
        dead = []
        for ws, tuned in list(self._clients.items()):
            if tuned != lang:
                continue
            try:
                await ws.send_str(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.pop(ws, None)

    async def _send_bin_lang(self, lang: str, frame: bytes) -> None:
        dead = []
        for ws, tuned in list(self._clients.items()):
            if tuned != lang:
                continue
            try:
                await ws.send_bytes(frame)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.pop(ws, None)

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        finally:
            self._loop.close()

    async def _serve(self) -> None:
        self._stop_ev = asyncio.Event()
        app = web.Application()

        async def index(_req):
            return web.Response(
                text=_INDEX_HTML,
                content_type="text/html",
                headers={"Cache-Control": "no-cache"},
            )

        async def ws_handler(req):
            ws = web.WebSocketResponse(heartbeat=20.0)
            await ws.prepare(req)
            default_lang = self._state["langs"][0]["code"] if self._state["langs"] else None
            self._clients[ws] = default_lang
            try:
                await ws.send_str(json.dumps(self._state, ensure_ascii=False))
                async for msg in ws:
                    if msg.type == WSMsgType.TEXT:
                        try:
                            d = json.loads(msg.data)
                            if d.get("k") == "tune" and d.get("lang"):
                                self._clients[ws] = str(d["lang"])
                        except Exception:
                            pass
            finally:
                self._clients.pop(ws, None)
            return ws

        app.router.add_get("/", index)
        app.router.add_get("/ws", ws_handler)

        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()
        self._ready.set()
        try:
            await self._stop_ev.wait()
        finally:
            for ws in list(self._clients.keys()):
                try:
                    await ws.close()
                except Exception:
                    pass
            await runner.cleanup()
