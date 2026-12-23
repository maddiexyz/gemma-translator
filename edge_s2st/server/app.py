"""The demo web app: an aiohttp application embedded in-process by s2st.hub (--web-port: /speak,
text-only captions, /demo) and by each sim/node.py (--web: the listener page for that node's
language, with its locally synthesized audio). The earlier single-box s2st.device embedded it as
the product (see HISTORY.md).

    from server import BroadcastServer
    srv = BroadcastServer(port=8080).start()        # own event-loop thread; returns at READY
    srv.publish_en(seg, "hello every", final=False, t_src_end=t_end)
    srv.publish_text("fra_Latn", seg, "Bonjour à tous", final=True, t_src_end=t_end)
    if "fra_Latn" in srv.audio_demand():
        srv.publish_audio("fra_Latn", seg, pcm16_bytes, 22050, t_src_end=t_end, last=True)
    srv.set_stats({"stages": {"asr": {"queue": 0, "p50_ms": 150, "p90_ms": 210}}})
    srv.stop()

Routes
  GET  /                 listener page (language picker, live captions, browser voice; audio when
                         this server publishes it: a node or server.demo_publisher, never the hub;
                         on a node, picking a language switches the node)
  GET  /status           status page (HTML); /status.json or /api/status for JSON (?clients=1)
  GET  /speak            speaker page (browser microphone; needs https or localhost)
  GET  /api/info         channels, codecs, speak availability
  WS   /ws/listen        listener protocol, see server/protocol.py
  WS   /ws/speak         s16le mono 16 kHz PCM -> the pipeline's speak sink (one speaker, code;
                         the hub's --input speak)
  GET  /static/...       web app, bundled fonts, vendored Opus decoder
"""
import asyncio
import ipaddress
import json
import logging
import mimetypes
import os
import secrets
import socket
import ssl
import subprocess
import threading
import time

from aiohttp import WSMsgType, web

from . import channels as C
from . import protocol as P
from .config import ServerConfig
from .hub import Hub

log = logging.getLogger("s2st.server")

_TYPES = (("font/woff2", ".woff2"), ("text/javascript", ".js"), ("application/wasm", ".wasm"))
for _t, _e in _TYPES:
    mimetypes.add_type(_t, _e)
try:  # aiohttp's FileResponse guesses with its own MimeTypes instance (no /etc/mime.types needed)
    from aiohttp import web_fileresponse as _wf
    for _t, _e in _TYPES:
        _wf.CONTENT_TYPES.add_type(_t, _e)
except (ImportError, AttributeError):
    pass

# OS connectivity probes answered in captive mode "quiet" (path -> (status, body, content type))
_PROBES = {
    "/generate_204": (204, b"", None),                     # Android / Chrome
    "/gen_204": (204, b"", None),
    "/hotspot-detect.html": (200, b"<HTML><HEAD><TITLE>Success</TITLE></HEAD><BODY>Success</BODY></HTML>",
                             "text/html"),                 # Apple
    "/library/test/success.html": (200, b"<HTML><HEAD><TITLE>Success</TITLE></HEAD><BODY>Success</BODY></HTML>",
                                   "text/html"),
    "/connecttest.txt": (200, b"Microsoft Connect Test", "text/plain"),   # Windows
    "/ncsi.txt": (200, b"Microsoft NCSI", "text/plain"),
    "/success.txt": (200, b"success\n", "text/plain"),     # Firefox
    "/check_network_status.txt": (200, b"NetworkManager is online\n", "text/plain"),
}


def _truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")


class BroadcastServer:
    """Embeddable broadcast server. All publish_* / set_* methods are thread-safe."""

    def __init__(self, cfg=None, **overrides):
        self.cfg = cfg if cfg is not None else ServerConfig.from_env_and_args(None, **overrides)
        if cfg is not None:
            for k, v in overrides.items():
                setattr(self.cfg, k, v)
        if self.cfg.send_mode == "raw" and not _raw_mode_supported():
            log.warning("aiohttp lacks the flow-control hooks raw mode needs; using send_mode=aiohttp")
            self.cfg.send_mode = "aiohttp"
        self.hub = Hub(self.cfg)
        self.speaker_code = self.cfg.speaker_code.strip() or f"{secrets.randbelow(10**6):06d}"
        self._speak_audio = None
        self._speak_state = None
        self.speaker = None
        self._n_speak = 0
        self._runner = None
        self._loop = None
        self._thread = None
        self._stopped = None
        self.urls = []

    # ---------------------------------------------------------------- publisher API (thread-safe)
    def publish_text(self, lang, seg_id, text, final, t_src_end=None, t_emit=None, **extra):
        """Caption event for one channel. final=False: partial (replaces the previous partial of
        seg_id on screen); final=True: closes seg_id. Times are epoch seconds (time.time()):
        t_src_end = when the source speech covered by this text ended, t_emit = now (default).
        seg_id None (partials only) = the utterance still being spoken that has no id yet; it is
        shown as the channel's next segment (last final's id + 1, the Segmenter's next id).
        Extra keyword fields are passed through to the JSON event (e.g. stable=<chars>)."""
        return self.hub.publish_text(lang, seg_id, text, final, t_src_end, t_emit, **extra)

    def publish_en(self, seg_id, text, final, t_src_end=None, t_emit=None, **extra):
        """English (ASR) caption event; same seg_id as the translations of that utterance."""
        return self.hub.publish_text(C.EN, seg_id, text, final, t_src_end, t_emit, **extra)

    def publish_audio(self, lang, seg_id, pcm16, sample_rate, t_src_end=None, last=False, t_emit=None):
        """Speech for one channel: int16 mono PCM (bytes-like or numpy int16/float32) at
        sample_rate. Call once per TTS chunk as soon as it exists; last=True on the final chunk of
        seg_id (an empty chunk, any sample_rate including 0, with last=True just ends the
        segment). Encoded once per codec that has subscribers, in the calling thread; returns
        quickly if nobody listens to this channel's audio (check audio_demand() first anyway, so
        TTS is not run for nobody)."""
        return self.hub.publish_audio(lang, seg_id, pcm16, sample_rate, t_src_end, last, t_emit)

    def publish_notice(self, code, text=None, langs=None, **extra):
        return self.hub.publish_notice(code, text, langs, **extra)

    def set_live(self, on):
        """Tell listeners whether the speaker is currently active."""
        return self.hub.set_live(on)

    def set_stats(self, stats):
        """Pipeline telemetry shown on /status (any JSON-serialisable dict). Recognised key:
        "stages": {name: {"queue": int, "p50_ms": float, "p90_ms": float, ...}, ...}."""
        self.hub.set_stats(stats)

    def audio_demand(self):
        """frozenset of channel ids that have at least one audio subscriber right now."""
        return self.hub.audio_demand()

    def listener_counts(self):
        """{channel id: listeners connected now}; sim/node.py --web polls it to follow the page's
        language pick."""
        return self.hub.listener_counts()

    def on_demand_change(self, callback):
        """callback(frozenset) runs on the server thread whenever audio_demand() changes."""
        self.hub.on_demand_change = callback

    def set_speak_sink(self, on_audio, on_state=None):
        """Enable /ws/speak. on_audio(pcm_bytes) gets s16le mono 16 kHz PCM (20 ms packets) on the
        server thread and must not block; on_state(live: bool, info: dict) on start/stop."""
        self._speak_audio, self._speak_state = on_audio, on_state

    # ---------------------------------------------------------------- lifecycle
    def start(self, timeout=20.0):
        """Run the server on its own event-loop thread; returns once it is listening."""
        ready, err = threading.Event(), []

        def run():
            if self.cfg.thread_nice:
                try:
                    os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), self.cfg.thread_nice)
                except (OSError, AttributeError) as e:
                    log.warning("could not set server thread nice %d: %s", self.cfg.thread_nice, e)
            loop = _new_loop(self.cfg.uvloop)
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self.start_async())
            except BaseException as e:  # noqa: BLE001 - reported to the caller
                err.append(e)
                ready.set()
                loop.close()
                return
            ready.set()
            try:
                loop.run_until_complete(self._stopped.wait())
            finally:
                loop.run_until_complete(self.stop_async())
                loop.close()

        self._thread = threading.Thread(target=run, name="s2st-server", daemon=True)
        self._thread.start()
        if not ready.wait(timeout):
            raise TimeoutError("broadcast server did not start")
        if err:
            raise err[0]
        return self

    def stop(self, timeout=10.0):
        if self._loop is not None and self._stopped is not None and self._thread is not None:
            self._loop.call_soon_threadsafe(self._stopped.set)
            self._thread.join(timeout)

    async def start_async(self):
        """Start inside an already running event loop (pipelines that are asyncio programs)."""
        self._loop = asyncio.get_running_loop()
        self._stopped = asyncio.Event()
        self.hub.attach(self._loop)
        app = self.make_app()
        self._runner = web.AppRunner(app, handle_signals=False,
                                     access_log=log if self.cfg.access_log else None)
        await self._runner.setup()
        socks = _systemd_sockets()
        if socks:
            for s in socks:
                await web.SockSite(self._runner, s).start()
                self.urls.append(f"http://(systemd socket {s.getsockname()})/")
        else:
            await web.TCPSite(self._runner, self.cfg.host, self.cfg.port, reuse_address=True,
                              backlog=512).start()
            self.urls.append(f"http://{self.cfg.host}:{self.cfg.port}/")
        if self.cfg.https_port:
            ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            crt, key = self._tls_files()
            ctx.load_cert_chain(crt, key)
            await web.TCPSite(self._runner, self.cfg.host, self.cfg.https_port, ssl_context=ctx,
                              reuse_address=True).start()
            self.urls.append(f"https://{self.cfg.host}:{self.cfg.https_port}/speak")
        log.info("READY broadcast server on %s | codecs %s | send mode %s | loop %s | speaker code %s",
                 ", ".join(self.urls), ",".join(P.CODEC_NAMES[c] for c in self.hub.codecs),
                 self.cfg.send_mode, type(self._loop).__module__, self.speaker_code)
        return self

    async def stop_async(self):
        for c in list(self.hub.clients.values()):
            self.hub._kill(c, "server_stop", code=1001)
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        for enc in self.hub.encoders:
            enc.close()

    def serve_forever(self):
        """Blocking run in the main thread (standalone use); Ctrl-C / SIGTERM stops it."""
        async def main():
            await self.start_async()
            import signal
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig, self._stopped.set)
                except (NotImplementedError, RuntimeError):
                    pass
            await self._stopped.wait()
            await self.stop_async()
        _run(main(), self.cfg.uvloop)

    # ---------------------------------------------------------------- app
    def make_app(self):
        mws = [self._mw_cache]
        if self.cfg.captive in ("portal", "quiet"):
            mws.insert(0, self._mw_captive)
        app = web.Application(middlewares=mws)
        st = self.cfg.static_dir

        def page(name):
            path = os.path.join(st, name)

            async def handler(request):
                return web.FileResponse(path)
            return handler

        async def no_content(request):
            return web.Response(status=204)

        app.router.add_get("/", page("index.html"))
        app.router.add_get("/status", self.status_page)
        app.router.add_get("/status.json", self.status_json)
        app.router.add_get("/api/status", self.status_json)
        app.router.add_get("/api/info", self.info)
        app.router.add_get("/speak", page("speak.html"))
        app.router.add_get("/ws/listen", self.ws_listen)
        app.router.add_get("/ws/speak", self.ws_speak)
        app.router.add_get("/favicon.ico", no_content)
        app.router.add_static("/static/", st, show_index=False, append_version=False)
        return app

    @web.middleware
    async def _mw_cache(self, request, handler):
        resp = await handler(request)
        p = request.path
        if p.startswith("/static/fonts/") or p.startswith("/static/vendor/"):
            resp.headers["Cache-Control"] = "public, max-age=604800"
        elif not p.startswith("/ws/"):
            resp.headers.setdefault("Cache-Control", "no-cache")
        return resp

    def _own_hosts(self):
        h = {self.cfg.portal_host.lower(), "localhost", "127.0.0.1", "::1"}
        try:
            hn = socket.gethostname().lower()
            h.update({hn, hn + ".local"})
        except OSError:
            pass
        h.update(x.strip().lower() for x in self.cfg.extra_hosts.split(",") if x.strip())
        return h

    @web.middleware
    async def _mw_captive(self, request, handler):
        host = (request.host or "").strip().lower()
        if host.startswith("["):
            host = host[1:host.find("]")]
        elif host.count(":") == 1:
            host = host.split(":", 1)[0]
        if host and host not in self._own_hosts() and not request.path.startswith("/ws/"):
            if self.cfg.captive == "quiet" and request.path in _PROBES:
                status, body, ctype = _PROBES[request.path]
                return web.Response(status=status, body=body, content_type=ctype)
            raise web.HTTPFound(f"http://{self.cfg.portal_host}/")
        return await handler(request)

    # ---------------------------------------------------------------- HTTP handlers
    async def info(self, request):
        return web.json_response({
            "name": self.cfg.name, "protocol": P.VERSION, "channels": C.info(),
            "codecs": [P.CODEC_NAMES[c] for c in self.hub.codecs], "frame_ms": self.cfg.frame_ms,
            "jitter_ms": self.cfg.client_jitter_ms, "listener_code_required": bool(self.cfg.listener_code),
            "live": self.hub.live, "t_server": time.time(),
            "speak": {"enabled": self._speak_audio is not None, "live": self.speaker is not None,
                      "https_port": self.cfg.https_port or None},
        }, dumps=lambda o: json.dumps(o, ensure_ascii=False))

    async def status_json(self, request):
        # per-listener details (addresses, user agents) only for requests from the device itself
        local = request.remote in ("127.0.0.1", "::1")
        st = self.hub.status(clients=local and _truthy(request.query.get("clients", "0")))
        st["speak"] = {"enabled": self._speak_audio is not None, "live": self.speaker is not None}
        return web.json_response(st, dumps=lambda o: json.dumps(o, ensure_ascii=False, default=str))

    async def status_page(self, request):
        if request.query.get("format") == "json" or "application/json" in request.headers.get("Accept", ""):
            return await self.status_json(request)
        return web.FileResponse(os.path.join(self.cfg.static_dir, "status.html"))

    # ---------------------------------------------------------------- listeners
    async def ws_listen(self, request):
        q = request.query
        ws = web.WebSocketResponse(heartbeat=self.cfg.heartbeat_s or None, compress=False,
                                   max_msg_size=64 * 1024, autoping=True)
        await ws.prepare(request)
        lang = C.resolve(q.get("lang", C.EN))
        err = None
        if lang is None:
            err = ("bad_lang", f"Unknown language {q.get('lang')!r}.")
        elif self.cfg.listener_code and not secrets.compare_digest(q.get("code", ""), self.cfg.listener_code):
            err = ("bad_code", "Wrong listener code.")
        elif len(self.hub.clients) >= self.cfg.max_clients:
            err = ("full", "Too many listeners. Try again later.")
        if err:
            await ws.send_json({"type": "error", "code": err[0], "message": err[1]})
            await ws.close()
            return ws
        c = self.hub.add_client(ws, request, lang, _truthy(q.get("audio", "0")),
                                self.hub.pick_codec(q.get("codec", "pcm")), _truthy(q.get("src", "0")))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        obj = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(obj, dict) and not c.closed:
                        self.hub.handle_control(c, obj)
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            self.hub.remove_client(c)
        return ws

    # ---------------------------------------------------------------- speaker (browser microphone)
    async def ws_speak(self, request):
        ws = web.WebSocketResponse(heartbeat=20, compress=False, max_msg_size=1 << 20)
        await ws.prepare(request)
        if self._speak_audio is None:
            await ws.send_json({"type": "error", "message": "This device is not taking browser microphone input."})
            await ws.close()
            return ws
        if not secrets.compare_digest(request.query.get("code", ""), self.speaker_code):
            await ws.send_json({"type": "error", "message": "Wrong speaker code."})
            await ws.close()
            return ws
        if self.speaker is not None:
            await ws.send_json({"type": "error", "message": "Another speaker is live. Try again when they stop."})
            await ws.close()
            return ws
        self._n_speak += 1
        sid = self.speaker = f"web{self._n_speak}"
        info = {"id": sid, "peer": request.remote, "t_start": time.time()}
        log.info("speaker %s connected from %s", sid, request.remote)
        self._state(True, info)
        self.hub.set_live(True)
        await ws.send_json({"type": "ready", "sample_rate": 16000, "format": "s16le"})
        n = 0
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    data = msg.data[: len(msg.data) // 2 * 2]
                    if data:
                        n += len(data)
                        try:
                            self._speak_audio(data)
                        except Exception:
                            log.exception("speak sink failed")
                elif msg.type == WSMsgType.TEXT and msg.data.strip() in ("stop", '{"type":"stop"}'):
                    break
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            self.speaker = None
            info["audio_s"] = round(n / 32000, 1)
            log.info("speaker %s disconnected (%.0f s of audio)", sid, n / 32000)
            self._state(False, info)
            self.hub.set_live(False)
            if not ws.closed:
                await ws.close()
        return ws

    def _state(self, live, info):
        if self._speak_state is not None:
            try:
                self._speak_state(live, dict(info))
            except Exception:
                log.exception("speak state callback failed")

    # ---------------------------------------------------------------- TLS (speaker page)
    def _tls_files(self):
        if self.cfg.tls_cert and self.cfg.tls_key:
            return self.cfg.tls_cert, self.cfg.tls_key
        d = self.cfg.cert_dir
        crt, key = os.path.join(d, "s2st.crt"), os.path.join(d, "s2st.key")
        if os.path.exists(crt) and os.path.exists(key):
            return crt, key
        os.makedirs(d, exist_ok=True)
        san = ["DNS:localhost", "IP:127.0.0.1"]
        for h in sorted(self._own_hosts() - {"localhost", "127.0.0.1", "::1"}):
            try:
                ipaddress.ip_address(h)
                san.append(f"IP:{h}")
            except ValueError:
                san.append(f"DNS:{h}")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-subj", "/CN=edge-s2st", "-addext", "subjectAltName=" + ",".join(san),
                        "-keyout", key, "-out", crt], check=True, capture_output=True)
        log.info("created a self-signed certificate in %s for %s", d, ", ".join(san))
        return crt, key


# -------------------------------------------------------------------- helpers
def _raw_mode_supported():
    try:
        from aiohttp.base_protocol import BaseProtocol
    except ImportError:
        return False
    return hasattr(BaseProtocol, "writing_paused") and hasattr(BaseProtocol, "_drain_helper")


def _new_loop(mode):
    if mode in ("auto", "on"):
        try:
            import uvloop
            return uvloop.new_event_loop()
        except ImportError:
            if mode == "on":
                raise
    return asyncio.new_event_loop()


def _run(coro, mode):
    loop = _new_loop(mode)
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _systemd_sockets():
    """Listening sockets passed by systemd socket activation (s2st.socket), if any."""
    try:
        if int(os.environ.get("LISTEN_PID", "0")) != os.getpid():
            return []
        n = int(os.environ.get("LISTEN_FDS", "0"))
    except ValueError:
        return []
    socks = []
    for fd in range(3, 3 + n):
        s = socket.socket(fileno=fd)
        s.setblocking(False)
        socks.append(s)
    for k in ("LISTEN_PID", "LISTEN_FDS", "LISTEN_FDNAMES"):
        os.environ.pop(k, None)
    return socks
