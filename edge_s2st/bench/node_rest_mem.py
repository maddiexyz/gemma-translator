"""Memory of the rest of a node (everything but the voice), measured on the x86 proxy.

Measures resident memory (VmRSS / VmHWM from /proc) of:
  A. a stand-alone receiver + curses UI process: Python 3.11, a UDP socket joined to one multicast
     group, JSON decoding, a sequence-number/dedup table, and a curses status screen, while a
     sender thread in another process pushes 300-byte JSON text messages at 10 Hz for 5 s;
  B. the same receiver + UI modules added to the voice process instead (the increment over a
     process that already imported numpy, onnxruntime and the TTS code);
  C. the ALSA output path: `aplay` (alsa-utils) playing 16-bit mono PCM fed through a pipe, the way
     a node would stream synthesized chunks, to the ALSA `null` device (no sound card here, so the
     kernel driver's DMA buffer is not included; it is small and fixed per card).
Not measured: the operating system itself (kernel, systemd, wpa_supplicant, journald), a display
driver, PipeWire/PulseAudio or BlueALSA (needed for Bluetooth output later).

Run inside edge-s2st:dev WITH a tty (docker run -t) for the curses part; aplay needs alsa-utils.
  python bench/node_rest_mem.py --out results/node/rest_mem.json
"""
import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
GROUP, PORT = "239.10.0.6", 5006


def status(pid="self"):
    out = {}
    for line in open(f"/proc/{pid}/status"):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM"):
            out[k] = round(int(v.split()[0]) / 1024.0, 1)
    return out


RECEIVER = r'''
import sys, json, os, time
def st():
    d = {}
    for line in open("/proc/self/status"):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM"):
            d[k] = round(int(v.split()[0]) / 1024.0, 1)
    return d
r = {"bare": st()}
preload = sys.argv[1] == "tts"
if preload:
    sys.path.insert(0, sys.argv[2])
    import numpy, onnxruntime
    from s2st import tts
    r["after_tts_import"] = st()
import socket, struct, select, curses, collections
r["after_rx_ui_import"] = st()
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("", int(sys.argv[4])))
s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, struct.pack("4s4s", socket.inet_aton(sys.argv[3]), socket.inet_aton("0.0.0.0")))
scr = curses.initscr()
seen, last, n, lost = collections.OrderedDict(), -1, 0, 0
t_end = time.time() + 6.0
while time.time() < t_end:
    rd, _, _ = select.select([s], [], [], 0.2)
    if rd:
        m = json.loads(s.recv(2048).decode("utf-8"))
        q = m["seq"]
        if q in seen:
            continue
        seen[q] = m["text"]
        if len(seen) > 600:
            seen.popitem(last=False)
        if last >= 0 and q > last + 1:
            lost += q - last - 1
        last, n = max(last, q), n + 1
    scr.erase()
    scr.addstr(0, 0, "lang: sw  group: %s  link: up" % sys.argv[3])
    scr.addstr(1, 0, "msgs: %d  last seq: %d  lost: %d" % (n, last, lost))
    scr.addstr(2, 0, (seen[next(reversed(seen))] if seen else "")[:70])
    scr.refresh()
curses.endwin()
r["running"] = st()
r["messages"] = n
open(sys.argv[5], "w").write(json.dumps(r))
'''


def sender(stop):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
    q = 0
    text = "Tafadhali keti chini, mkutano utaanza hivi karibuni. " * 5
    while not stop.is_set():
        msg = json.dumps({"v": 1, "lang": "swh_Latn", "seq": q, "seg": q, "t_hub": time.time(),
                          "final": True, "text": text[:240]}).encode()
        s.sendto(msg, (GROUP, PORT))
        q += 1
        time.sleep(0.1)


def receiver(kind):
    path = f"/tmp/rx_{kind}.json"
    stop = threading.Event()
    th = threading.Thread(target=sender, args=(stop,), daemon=True)
    tty = open("/dev/tty", "r+b", buffering=0)                    # curses needs a terminal even if our stdout is a file
    p = subprocess.Popen([sys.executable, "-c", RECEIVER, kind, PROJECT, GROUP, str(PORT), path],
                         stdin=tty, stdout=tty, stderr=subprocess.PIPE)
    time.sleep(2.5 if kind == "tts" else 0.8)
    th.start()
    err = p.communicate()[1]
    stop.set()
    if not os.path.exists(path):
        raise RuntimeError(f"receiver ({kind}) failed: {err.decode(errors='replace')[-800:]}")
    return json.load(open(path))


def alsa():
    import numpy as np
    sr, secs = 22050, 8
    t = np.arange(sr * secs) / sr
    pcm = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
    p = subprocess.Popen(["aplay", "-q", "-D", "null", "-t", "raw", "-f", "S16_LE", "-r", str(sr), "-c", "1"],
                         stdin=subprocess.PIPE)
    mx = 0.0
    step = sr // 10
    for i in range(0, len(pcm), step):                # feed in 100 ms chunks, like streamed TTS
        p.stdin.write(pcm[i:i + step].tobytes())
        p.stdin.flush()
        try:
            mx = max(mx, status(p.pid)["VmRSS"])
        except (OSError, KeyError):
            pass
        time.sleep(0.1)
    hwm = status(p.pid).get("VmHWM")
    p.stdin.close()
    p.wait()
    ver = subprocess.run(["aplay", "--version"], capture_output=True, text=True).stdout.strip()
    return {"aplay_version": ver, "sampled_max_rss_mb": round(mx, 1), "hwm_mb": hwm, "device": "null",
            "format": "S16_LE mono 22050 Hz, fed in 100 ms chunks"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(PROJECT, "results", "node", "rest_mem.json"))
    a = ap.parse_args()
    res = {"machine": os.uname().machine, "python": sys.version.split()[0],
           "A_standalone_receiver_ui": receiver("bare"),
           "B_receiver_ui_inside_voice_process": receiver("tts"),
           "C_alsa_aplay": alsa()}
    b = res["B_receiver_ui_inside_voice_process"]
    res["B_increment_mb"] = round(b["running"]["VmRSS"] - b["after_tts_import"]["VmRSS"], 1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
