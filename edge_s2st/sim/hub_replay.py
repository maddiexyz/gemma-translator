"""Replay a recorded hub run (its events.jsonl) over the network: every mt_final event is published
through s2st.net.HubNet at its original offset from the run start (optionally sped up), so scale and
network-fault tests get the real text and timing without running ASR and MT again.

    python sim/hub_replay.py results/sim/hub_4g.events.jsonl --log out.jsonl [--speed 1.0]
                             [--net-mode mcast|ucast] [--repeats 3] [--start-s 0] [--dur-s 600]
Logs: net_start/net_pub (from HubNet), res every second (process CPU, RSS, send backlog), end.
"""
import argparse
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from s2st.net import HubNet, TARGETS  # noqa: E402
from sim.node import JsonLog, proc_status  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events")
    ap.add_argument("--log", required=True)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--net-mode", default="mcast", choices=["mcast", "ucast"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--repeat-gap", type=float, default=0.03)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--dur-s", type=float, default=None)
    ap.add_argument("--lead-s", type=float, default=4.0, help="beacon-only time before the first segment")
    ap.add_argument("--tail-s", type=float, default=6.0)
    a = ap.parse_args()
    ev = [json.loads(l) for l in open(a.events, encoding="utf-8")]
    t0 = next(e["t0"] for e in ev if e.get("ev") == "start")
    items = sorted(((e["wall"] - t0, e["lang"], e["seg"], e["text"], e["t_src_end"] - t0)
                    for e in ev if e.get("ev") == "mt_final"), key=lambda x: x[0])
    items = [x for x in items if x[0] >= a.start_s and (a.dur_s is None or x[0] < a.start_s + a.dur_s)]
    log = JsonLog(a.log)
    net = HubNet(langs=TARGETS, mode=a.net_mode, repeats=a.repeats, repeat_gap=a.repeat_gap, log=log).start()
    stop = threading.Event()

    def sampler():
        while not stop.wait(1.0):
            m = proc_status()
            t = os.times()
            log(ev="res", rss_mb=round(m.get("VmRSS", 0), 1), cpu_s=round(t.user + t.system, 3), net=net.snapshot())

    threading.Thread(target=sampler, daemon=True).start()
    time.sleep(a.lead_s)
    base = time.time()
    log(ev="replay_start", base=base, items=len(items), speed=a.speed, source=a.events, start_s=a.start_s)
    for off, lang, seg, text, src_end in items:
        due = base + (off - a.start_s) / a.speed
        d = due - time.time()
        if d > 0:
            time.sleep(d)
        now = time.time()
        # t_src_end re-anchored to the replay clock, so "speaker stop -> audio" stays meaningful
        net.publish_text(lang, seg, text, True, base + (src_end - a.start_s) / a.speed, now)
    time.sleep(a.tail_s)
    stop.set()
    t = os.times()
    log(ev="replay_end", net=net.snapshot(), cpu_s=round(t.user + t.system, 3), hwm_mb=proc_status().get("VmHWM"))
    net.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
