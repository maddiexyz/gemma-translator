"""Integration tests: a real BroadcastServer on a local port, aiohttp WebSocket clients.

Publishes exactly the way s2st/pipeline.py calls the publisher (positional arguments, English
partials with seg_id None, an empty b"" chunk with sample_rate 0 and last=True to end a segment).
    python -m unittest server.tests.test_integration -v
"""
import asyncio
import json
import os
import socket
import sys
import time
import unittest

import aiohttp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from server import BroadcastServer  # noqa: E402
from server import protocol as P  # noqa: E402
from server.codecs import OpusDecoder, load_opus  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


async def listen(url, until, timeout=8.0, send=None):
    """Collect (kind, obj) messages until until(msgs) is true. send: list of (after_n, dict)."""
    msgs = []
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(url, max_msg_size=0) as ws:
            t_end = time.monotonic() + timeout
            pending = list(send or [])
            while not until(msgs):
                while pending and len(msgs) >= pending[0][0]:
                    await ws.send_str(json.dumps(pending.pop(0)[1]))
                left = t_end - time.monotonic()
                if left <= 0:
                    raise AssertionError(f"timeout; got {[(k, o.get('type') if k == 't' else o[0]['seq']) for k, o in msgs]}")
                m = await asyncio.wait_for(ws.receive(), left)
                if m.type == aiohttp.WSMsgType.TEXT:
                    msgs.append(("t", json.loads(m.data)))
                elif m.type == aiohttp.WSMsgType.BINARY:
                    msgs.append(("b", P.unpack_audio(m.data)))
                else:
                    break
    return msgs


def tone(sr, secs):
    t = np.arange(int(sr * secs)) / sr
    return (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


try:
    import uvloop  # noqa: F401
    HAVE_UVLOOP = True
except ImportError:
    HAVE_UVLOOP = False


class Base(unittest.TestCase):
    mode = "raw"
    loop = "off"

    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        cls.srv = BroadcastServer(host="127.0.0.1", port=cls.port, send_mode=cls.mode, uvloop=cls.loop,
                                  heartbeat_s=0).start()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.ws = f"ws://127.0.0.1:{cls.port}/ws/listen"

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def run_async(self, coro):
        return asyncio.run(coro)


class TestPipelineShape(Base):
    def test_text_and_audio_like_the_pipeline(self):
        srv = self.srv
        seg = 5

        async def scenario():
            done = lambda m: any(k == "t" and o.get("type") == "notice" for k, o in m)  # noqa: E731
            tasks = [asyncio.ensure_future(listen(f"{self.ws}?lang={lang}&audio={a}&codec={c}&src={s}", done))
                     for lang, a, c, s in (("en", 0, "pcm", 0), ("fra_Latn", 1, "pcm", 1),
                                           ("fr", 1, "ulaw", 0), ("fra_Latn", 1, "opus,ulaw", 0),
                                           ("dzo_Tibt", 0, "pcm", 0))]
            await asyncio.sleep(0.5)
            t = time.time()
            # English: partial without a segment id, then the committed final (ids are consecutive)
            srv.publish_en(None, "Hello", False, None, time.time())
            srv.publish_en(None, "Hello every", False, None, time.time())
            srv.publish_en(seg, "Hello everyone.", True, t, time.time())
            srv.publish_text("fra_Latn", seg, "Bonjour", False, t, time.time())
            srv.publish_text("fra_Latn", seg, "Bonjour à tous.", True, t, time.time())
            srv.publish_text("dzo_Tibt", seg, "ཀུན་ལུ་", True, t, time.time())
            pcm = tone(22050, 0.5)
            srv.publish_audio("fra_Latn", seg, pcm.tobytes(), 22050, t, False)
            srv.publish_audio("fra_Latn", seg, pcm.tobytes(), 22050, t, False)
            srv.publish_audio("fra_Latn", seg, b"", 0, t, True)
            await asyncio.sleep(0.3)
            srv.publish_notice("session_end", "bye")
            return await asyncio.gather(*tasks)

        en, fr_pcm, fr_ulaw, fr_opus, dz = self.run_async(scenario())
        # EN listener: seg_id=None partials are shown as the channel's next segment (no EN final
        # yet on this server -> 0); the committed final carries the pipeline's id.
        # In "aiohttp" send mode every message is queued, so back-to-back partials of the same
        # segment may be coalesced (latest wins); raw mode writes both. Either way the last
        # partial shown is the newest one and the final follows.
        texts = [o for k, o in en if k == "t" and o["type"] == "text"]
        partials = [x for x in texts if not x["final"]]
        self.assertEqual([x["final"] for x in texts], [False] * len(partials) + [True])
        self.assertIn(len(partials), (1, 2) if self.mode == "aiohttp" else (2,))
        self.assertEqual(partials[-1]["text"], "Hello every")
        self.assertEqual(partials[-1]["rev"], 2)
        self.assertTrue(all(x["seg"] == 0 for x in partials))
        self.assertEqual(texts[-1]["seg"], seg)
        self.assertEqual(texts[-1]["fseq"], 1)
        self.assertTrue(all(x["lang"] == "en" for x in texts))
        self.assertFalse([1 for k, o in en if k == "b"], "audio sent to a text-only listener")
        # French PCM listener with src=1 gets EN text too, and 2 x 0.5 s in 200 ms frames + end marker
        fr_texts = [o for k, o in fr_pcm if k == "t" and o["type"] == "text"]
        self.assertEqual({x["lang"] for x in fr_texts}, {"en", "fra_Latn"})
        frames = [o[0] for k, o in fr_pcm if k == "b"]
        self.assertEqual([h["n_samples"] for h in frames], [4410, 4410, 2205, 4410, 4410, 2205, 0])
        self.assertEqual(frames[0]["flags"], P.FLAG_FIRST)
        self.assertEqual(frames[-1]["flags"], P.FLAG_LAST)
        self.assertTrue(all(h["sample_rate"] == 22050 for h in frames))
        self.assertEqual([h["seq"] for h in frames], list(range(frames[0]["seq"], frames[0]["seq"] + 7)))
        # same seqs for every codec
        uf = [o[0] for k, o in fr_ulaw if k == "b"]
        of = [(o[0], bytes(o[1])) for k, o in fr_opus if k == "b"]
        self.assertEqual([h["seq"] for h in uf], [h["seq"] for h in frames])
        self.assertEqual([h["seq"] for h, _ in of], [h["seq"] for h in frames])
        self.assertTrue(all(h["sample_rate"] == 16000 for h in uf))
        self.assertEqual(uf[-1]["n_samples"], 0)
        hello = next(o for k, o in fr_opus if k == "t" and o["type"] == "hello")
        if load_opus():
            self.assertEqual(hello["codec"], "opus")
            dec = OpusDecoder(24000)
            for h, p in of:
                self.assertEqual(h["sample_rate"], 24000)
                got = sum(len(dec.decode(x)) for x in P.split_opus(p, h["n_packets"]))
                self.assertEqual(got, h["n_samples"])
        # Dzongkha text survives as UTF-8
        dzt = [o for k, o in dz if k == "t" and o["type"] == "text"]
        self.assertEqual(dzt[0]["text"], "ཀུན་ལུ་")
        # completeness counters in the notice
        note = next(o for k, o in fr_pcm if k == "t" and o["type"] == "notice")
        self.assertEqual(note["seq"]["aseq"], frames[-1]["seq"])

    def test_control_messages(self):
        srv = self.srv

        async def scenario():
            def until(m):
                return sum(1 for k, o in m if k == "t" and o.get("type") == "hello") >= 2 and \
                    any(k == "t" and o.get("type") == "audio" for k, o in m)
            seen = []
            srv.on_demand_change(seen.append)
            task = asyncio.ensure_future(listen(
                f"{self.ws}?lang=sin_Sinh&audio=0", until,
                send=[(2, {"type": "ping", "t": 1.5}), (3, {"type": "set", "lang": "vi"}),
                      (5, {"type": "set", "audio": True, "codec": "ulaw"})]))
            msgs = await task
            await asyncio.sleep(0.3)
            srv.on_demand_change(None)
            return msgs, seen

        msgs, seen = self.run_async(scenario())
        types = [o.get("type") for k, o in msgs if k == "t"]
        self.assertEqual(types[:2], ["hello", "history"])
        pong = next(o for k, o in msgs if k == "t" and o.get("type") == "pong")
        self.assertEqual(pong["t"], 1.5)
        hellos = [o for k, o in msgs if k == "t" and o.get("type") == "hello"]
        self.assertEqual([h["lang"] for h in hellos], ["sin_Sinh", "vie_Latn"])
        ack = next(o for k, o in msgs if k == "t" and o.get("type") == "audio")
        self.assertEqual((ack["on"], ack["codec"]), (True, "ulaw"))
        self.assertEqual(seen, [frozenset({"vie_Latn"}), frozenset()])   # demand on, then off at disconnect

    def test_http_routes(self):
        async def scenario():
            out = {}
            async with aiohttp.ClientSession() as s:
                for path in ("/", "/status", "/speak", "/static/app.js", "/static/fonts/fonts.css",
                             "/static/fonts/NotoSerifTibetan-Regular.woff2", "/static/vendor/opus-decoder.min.js",
                             "/api/info", "/status.json"):
                    async with s.get(self.base + path) as r:
                        body = await r.read()
                        out[path] = (r.status, r.headers.get("Content-Type", ""), len(body), body[:200])
            return out
        out = self.run_async(scenario())
        for path, (st, ct, n, _) in out.items():
            self.assertEqual(st, 200, path)
            self.assertGreater(n, 0, path)
        self.assertTrue(out["/"][1].startswith("text/html"))
        self.assertTrue(out["/static/app.js"][1].startswith("text/javascript"))
        self.assertEqual(out["/static/fonts/NotoSerifTibetan-Regular.woff2"][1], "font/woff2")
        st = json.loads(self.run_async(self._get("/status.json")))
        self.assertEqual(len(st["channels"]), 11)
        self.assertIn("server", st)

    async def _get(self, path):
        async with aiohttp.ClientSession() as s:
            async with s.get(self.base + path) as r:
                return await r.read()


class TestAiohttpSendMode(TestPipelineShape):
    mode = "aiohttp"


@unittest.skipUnless(HAVE_UVLOOP, "uvloop not installed (optional)")
class TestUvloopRaw(TestPipelineShape):
    loop = "on"


class TestCaptive(unittest.TestCase):
    def test_portal_and_quiet(self):
        port = free_port()
        srv = BroadcastServer(host="127.0.0.1", port=port, captive="portal", portal_host="10.42.0.1",
                              uvloop="off").start()
        port2 = free_port()
        srv2 = BroadcastServer(host="127.0.0.1", port=port2, captive="quiet", portal_host="10.42.0.1",
                               uvloop="off").start()

        async def scenario():
            async with aiohttp.ClientSession() as s:
                r1 = await s.get(f"http://127.0.0.1:{port}/generate_204",
                                 headers={"Host": "connectivitycheck.gstatic.com"}, allow_redirects=False)
                r2 = await s.get(f"http://127.0.0.1:{port}/", headers={"Host": "10.42.0.1"}, allow_redirects=False)
                r3 = await s.get(f"http://127.0.0.1:{port2}/generate_204",
                                 headers={"Host": "connectivitycheck.gstatic.com"}, allow_redirects=False)
                r4 = await s.get(f"http://127.0.0.1:{port2}/hotspot-detect.html",
                                 headers={"Host": "captive.apple.com"}, allow_redirects=False)
                r5 = await s.get(f"http://127.0.0.1:{port2}/anything", headers={"Host": "example.com"},
                                 allow_redirects=False)
                return [(r1.status, r1.headers.get("Location")), (r2.status, None), (r3.status, None),
                        (r4.status, await r4.text()), (r5.status, r5.headers.get("Location"))]
        try:
            res = asyncio.run(scenario())
        finally:
            srv.stop()
            srv2.stop()
        self.assertEqual(res[0], (302, "http://10.42.0.1/"))
        self.assertEqual(res[1][0], 200)
        self.assertEqual(res[2][0], 204)
        self.assertEqual(res[3][0], 200)
        self.assertIn("Success", res[3][1])
        self.assertEqual(res[4], (302, "http://10.42.0.1/"))


if __name__ == "__main__":
    unittest.main()
