"""Web gateway: speaker and listener pages for browsers on the local network.

Browsers cannot open raw TCP, so this process bridges WebSockets to the hub's
existing ports inside the container; nothing else in the hub changes.

  GET  /             start page (choose Speak or Listen)
  GET  /speak        speaker page: browser microphone -> hub
  GET  /listen       listener page: pick a channel, hear the translation, read captions
  GET  /api/info     channels, whether codes are required, whether a speaker is live
  WS   /ws/speak     binary messages: s16le mono 16 kHz PCM -> 127.0.0.1:9001
                     (one speaker at a time; closing the socket ends the session)
  WS   /ws/listen?ch=fr
                     127.0.0.1:<channel port> -> text messages for H/S/E frames
                     ({"type": "hello" | "start" | "end", ...}) and binary
                     messages with the s16le PCM of A frames

Ports (publish them with docker run -p):
  WEB_HTTP_PORT  (8080)  plain HTTP. Listening works here; browsers only allow the
                         microphone on HTTPS (or localhost), so speaking needs:
  WEB_HTTPS_PORT (8443)  HTTPS with a self-signed certificate, created on first start
                         in WEB_CERT_DIR (/certs; mount a volume to keep it). Add the
                         hub's LAN address(es) to WEB_CERT_HOSTS for the certificate.
Access codes:
  WEB_SPEAKER_CODE   required to speak. If empty, a random 6-digit code is generated
                     at start and printed in the container log.
  WEB_LISTENER_CODE  optional; empty = anyone on the network can listen.
"""

import asyncio
import ipaddress
import json
import os
import secrets
import ssl
import subprocess
import time

from aiohttp import WSMsgType, web

from hub.common import HDR, env_i, pin, ports, say

PROC = "web"
STATIC = os.environ.get("WEB_STATIC", "/app/web")
IN_PORT = env_i("HUB_IN_PORT", 9001)


def labels():
    spec = os.environ.get("WEB_CHANNEL_LABELS", "fr=Français (French),de=Deutsch (German)")
    return dict(p.split("=", 1) for p in spec.split(",") if "=" in p)


class Gateway:
    def __init__(self):
        self.ports = ports()
        self.labels = labels()
        self.speaker_code = os.environ.get("WEB_SPEAKER_CODE", "").strip() or f"{secrets.randbelow(10**6):06d}"
        self.listener_code = os.environ.get("WEB_LISTENER_CODE", "").strip()
        self.speaker = None          # id of the live speaker connection
        self.listeners = {ch: 0 for ch in self.ports}
        self.n = 0

    # ---- helpers ---------------------------------------------------------
    @staticmethod
    def _ok(given, expected):
        return not expected or secrets.compare_digest(str(given or ""), expected)

    def info(self, request):
        return web.json_response({
            "channels": [{"id": ch, "label": self.labels.get(ch, ch)} for ch in self.ports],
            "listener_code_required": bool(self.listener_code),
            "speaker_live": self.speaker is not None,
            "listeners": self.listeners,
            "secure": request.secure,
            "https_port": env_i("WEB_HTTPS_PORT", 8443),
        })

    async def page(self, name):
        return web.FileResponse(os.path.join(STATIC, name))

    # ---- speaker -----------------------------------------------------------
    async def ws_speak(self, request):
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
        await ws.prepare(request)
        if not self._ok(request.query.get("code"), self.speaker_code):
            await ws.send_json({"type": "error", "message": "Wrong speaker code."})
            return await self._close(ws)
        if self.speaker is not None:
            await ws.send_json({"type": "error", "message": "Another speaker is live. Try again when they stop."})
            return await self._close(ws)
        self.n += 1
        sid = self.speaker = f"web{self.n}"
        peer = request.remote
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", IN_PORT)
        except OSError:
            self.speaker = None
            await ws.send_json({"type": "error", "message": "The hub is still loading its models. Try again shortly."})
            return await self._close(ws)
        say(PROC, f"speaker {sid} connected from {peer}")
        await ws.send_json({"type": "ready"})

        async def hub_closed():
            # The ASR never sends data; EOF means it ended or rejected the session.
            await reader.read()
            if not ws.closed:
                await ws.send_json({"type": "error", "message": "The hub closed the session "
                                    "(another speaker may be connected directly)."})
                await ws.close()

        watcher = asyncio.create_task(hub_closed())
        sent = 0
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    data = msg.data[: len(msg.data) // 2 * 2]
                    if data:
                        writer.write(data)
                        sent += len(data)
                        if writer.transport.get_write_buffer_size() > 1 << 20:
                            await writer.drain()
                elif msg.type == WSMsgType.TEXT and msg.data == "stop":
                    break
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            watcher.cancel()
            try:
                writer.close()            # ends the hub session: it flushes the last words
                await writer.wait_closed()
            except OSError:
                pass
            self.speaker = None
            say(PROC, f"speaker {sid} disconnected ({sent / 32000:.0f} s of audio)")
            if not ws.closed:
                await ws.close()
        return ws

    # ---- listeners -----------------------------------------------------------
    async def ws_listen(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        ch = request.query.get("ch", "")
        if ch not in self.ports:
            await ws.send_json({"type": "error", "message": f"Unknown channel {ch!r}."})
            return await self._close(ws)
        if not self._ok(request.query.get("code"), self.listener_code):
            await ws.send_json({"type": "error", "message": "Wrong listener code."})
            return await self._close(ws)
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", self.ports[ch])
        except OSError:
            await ws.send_json({"type": "error", "message": "This channel is not ready yet (the hub is still loading)."})
            return await self._close(ws)
        self.listeners[ch] += 1
        say(PROC, f"listener on {ch} from {request.remote} ({self.listeners[ch]} on {ch})")

        async def client_gone():
            async for msg in ws:       # listeners send nothing; this returns when they leave
                if msg.type == WSMsgType.ERROR:
                    break
            writer.close()

        gone = asyncio.create_task(client_gone())
        names = {"H": "hello", "S": "start", "E": "end"}
        try:
            while not ws.closed:
                hdr = await reader.readexactly(HDR.size)
                kind, n = HDR.unpack(hdr)
                body = await reader.readexactly(n) if n else b""
                kind = kind.decode()
                if kind == "A":
                    await ws.send_bytes(body)
                elif kind in names:
                    msg = json.loads(body)
                    msg["type"] = names[kind]
                    msg["t_gateway"] = time.time()
                    await ws.send_str(json.dumps(msg, ensure_ascii=False))
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            gone.cancel()
            writer.close()
            self.listeners[ch] -= 1
            if not ws.closed:
                await ws.close()
        return ws

    @staticmethod
    async def _close(ws):
        await ws.close()
        return ws


def ensure_cert(cert_dir):
    """Self-signed certificate for HTTPS on the LAN (kept in cert_dir)."""
    crt, key = os.path.join(cert_dir, "hub.crt"), os.path.join(cert_dir, "hub.key")
    if os.path.exists(crt) and os.path.exists(key):
        return crt, key
    os.makedirs(cert_dir, exist_ok=True)
    san = ["DNS:localhost", "IP:127.0.0.1"]
    for h in os.environ.get("WEB_CERT_HOSTS", "").split(","):
        h = h.strip()
        if not h:
            continue
        try:
            ipaddress.ip_address(h)
            san.append(f"IP:{h}")
        except ValueError:
            san.append(f"DNS:{h}")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                    "-subj", "/CN=translation-hub", "-addext", "subjectAltName=" + ",".join(san),
                    "-keyout", key, "-out", crt], check=True, capture_output=True)
    say(PROC, f"created a self-signed certificate in {cert_dir} for {', '.join(san)}")
    return crt, key


async def main():
    pin("HUB_WEB_CPUS", os.environ.get("HUB_BROKER_CPUS", "4,6"))
    g = Gateway()
    app = web.Application()
    app.router.add_get("/", lambda r: g.page("index.html"))
    app.router.add_get("/speak", lambda r: g.page("speaker.html"))
    app.router.add_get("/listen", lambda r: g.page("listener.html"))
    app.router.add_get("/api/info", g.info)
    app.router.add_get("/ws/speak", g.ws_speak)
    app.router.add_get("/ws/listen", g.ws_listen)
    app.router.add_static("/static/", STATIC, show_index=False)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    http_port, https_port = env_i("WEB_HTTP_PORT", 8080), env_i("WEB_HTTPS_PORT", 8443)
    where = []
    if http_port:
        await web.TCPSite(runner, "0.0.0.0", http_port).start()
        where.append(f"http :{http_port} (listen)")
    if https_port:
        crt, key = ensure_cert(os.environ.get("WEB_CERT_DIR", "/certs"))
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(crt, key)
        await web.TCPSite(runner, "0.0.0.0", https_port, ssl_context=ctx).start()
        where.append(f"https :{https_port} (speak + listen)")
    say(PROC, f"READY: web app on {', '.join(where)} | speaker code: {g.speaker_code} | "
              f"listener code: {'required' if g.listener_code else 'none'}")
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
