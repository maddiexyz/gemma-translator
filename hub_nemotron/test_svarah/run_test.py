"""Send the test clips one by one to the hub (:9001, real-time pace, 20 ms
chunks) while one recorder per output port (:9002 fr, :9003 de) logs every
frame with its arrival time. Runs in a container on the hub's Docker network,
so time.time() here and in the hub is the same VM clock.

  python run_test.py --host hub --clips /t/clips --out /t/results
"""

import argparse
import asyncio
import json
import os
import struct
import time
import wave

HDR = struct.Struct(">cI")


async def recorder(host, port, log):
    r, w = await asyncio.open_connection(host, port)
    cur = None
    try:
        while True:
            kind, n = HDR.unpack(await r.readexactly(HDR.size))
            body = await r.readexactly(n) if n else b""
            t = time.time()
            kind = kind.decode()
            if kind in "HSE":
                m = json.loads(body)
                if kind == "S":
                    cur = m["id"]
                log.append({"t": t, "kind": kind, "msg": m})
            else:
                log.append({"t": t, "kind": "A", "id": cur, "bytes": len(body)})
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.CancelledError):
        pass
    finally:
        w.close()


async def send(host, path):
    with wave.open(path) as wv:
        assert (wv.getframerate(), wv.getnchannels(), wv.getsampwidth()) == (16000, 1, 2)
        pcm = wv.readframes(wv.getnframes())
    r, w = await asyncio.open_connection(host, 9001)
    step = 320 * 2
    m0, t0 = time.monotonic(), time.time()
    for i, off in enumerate(range(0, len(pcm), step)):
        d = m0 + i * 0.02 - time.monotonic()
        if d > 0:
            await asyncio.sleep(d)
        w.write(pcm[off:off + step])
        await w.drain()
    t_end = time.time()
    w.close()
    await w.wait_closed()
    return t0, t_end, len(pcm) / 2 / 16000


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="hub")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settle", type=float, default=8.0, help="quiet seconds after a clip before the next")
    a = ap.parse_args()
    refs = json.load(open(os.path.join(a.clips, "references.json")))
    logs = {"fr": [], "de": []}
    rec = [asyncio.create_task(recorder(a.host, p, logs[ch])) for ch, p in (("fr", 9002), ("de", 9003))]
    await asyncio.sleep(1.0)
    sessions = []
    for r in refs:
        t0, t_end, dur = await send(a.host, os.path.join(a.clips, r["id"] + ".wav"))
        print(f"sent {r['id']} ({dur:.1f}s)", flush=True)
        while True:  # wait until both channels have been quiet for --settle seconds
            last = max([x["t"] for L in logs.values() for x in L] + [t_end])
            if time.time() - last >= a.settle:
                break
            await asyncio.sleep(0.5)
        sessions.append({"id": r["id"], "t0": t0, "t_send_end": t_end, "audio_s": dur,
                         "t_window_end": time.time()})
    for t in rec:
        t.cancel()
    await asyncio.gather(*rec, return_exceptions=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"sessions": sessions, "frames": logs}, open(os.path.join(a.out, "raw.json"), "w"))
    print("done", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
