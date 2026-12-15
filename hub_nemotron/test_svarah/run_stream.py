"""Send one continuous stream to :9001 at real-time pace (20 ms chunks) while
recording every frame on :9002 and :9003 with its arrival time. Runs in a
container on the hub's Docker network (same clock as the hub).

  python run_stream.py --host hub --wav /t/set30/stream.wav --out /t/runs/v2
"""

import argparse
import asyncio
import json
import os
import time
import wave

from run_test import recorder  # same recorder as the 5-clip test


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="hub")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settle", type=float, default=12.0)
    a = ap.parse_args()
    with wave.open(a.wav) as wv:
        pcm = wv.readframes(wv.getnframes())
    logs = {"fr": [], "de": []}
    rec = [asyncio.create_task(recorder(a.host, p, logs[ch])) for ch, p in (("fr", 9002), ("de", 9003))]
    await asyncio.sleep(1.0)
    r, w = await asyncio.open_connection(a.host, 9001)
    m0, t0 = time.monotonic(), time.time()
    late = 0.0
    for i, off in enumerate(range(0, len(pcm), 640)):
        d = m0 + i * 0.02 - time.monotonic()
        if d > 0:
            await asyncio.sleep(d)
        else:
            late = max(late, -d)
        w.write(pcm[off:off + 640])
        await w.drain()
    t_end = time.time()
    w.close()
    await w.wait_closed()
    print(f"sent {len(pcm)/32000:.1f} s (max send lateness {late*1000:.0f} ms)", flush=True)
    while time.time() - max([x["t"] for L in logs.values() for x in L] + [t_end]) < a.settle:
        await asyncio.sleep(0.5)
    for t in rec:
        t.cancel()
    await asyncio.gather(*rec, return_exceptions=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"t0": t0, "t_send_end": t_end, "audio_s": len(pcm) / 32000, "frames": logs},
              open(os.path.join(a.out, "raw.json"), "w"))
    print("done", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
