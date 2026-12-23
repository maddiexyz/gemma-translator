"""Log the Pi 5's power and thermal state once a second while something runs, so a measurement can
be judged valid (no under-voltage or throttling during it) or labelled throttled.

    python deploy/pi/pi_monitor.py OUT.jsonl [--every 1.0]      (stop with Ctrl-C or SIGTERM)

Each line: t (epoch s), throttled (raw hex) and its decoded "now" / "since boot" flags, arm_hz,
temp_c, ext5v_v (the 5 V input at the PMIC), pmic_w (sum of V x I over the PMIC rails that report
both: board power seen by the PMIC, NOT wall power; excludes USB devices and losses before the PMIC).
Read-only: it only calls vcgencmd and never changes any setting.
"""
import json
import re
import signal
import subprocess
import sys
import time

FLAGS = {0: "undervoltage_now", 1: "freq_capped_now", 2: "throttled_now", 3: "soft_temp_limit_now",
         16: "undervoltage_occurred", 17: "freq_capped_occurred", 18: "throttled_occurred",
         19: "soft_temp_limit_occurred"}


def vc(*args):
    return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=5).stdout


def pmic():
    cur, volt = {}, {}
    for line in vc("pmic_read_adc").splitlines():
        m = re.match(r"\s*(\S+?)_([AV]) (?:current|volt)\(\d+\)=([\d.]+)", line)
        if m:
            (cur if m.group(2) == "A" else volt)[m.group(1)] = float(m.group(3))
    ext = re.search(r"EXT5V_V volt\(\d+\)=([\d.]+)", vc("pmic_read_adc", "EXT5V_V"))
    watts = sum(cur[k] * volt[k] for k in cur if k in volt)
    return (float(ext.group(1)) if ext else None), round(watts, 3)


def sample():
    thr = int(vc("get_throttled").strip().split("=")[1], 16)
    hz = int(vc("measure_clock", "arm").strip().split("=")[1])
    temp = float(re.search(r"([\d.]+)", vc("measure_temp")).group(1))
    ext, w = pmic()
    return {"t": round(time.time(), 2), "throttled": hex(thr),
            "flags": [name for bit, name in FLAGS.items() if thr >> bit & 1],
            "arm_hz": hz, "temp_c": temp, "ext5v_v": ext, "pmic_w": w}


def main():
    out, every = sys.argv[1], 1.0
    if "--every" in sys.argv:
        every = float(sys.argv[sys.argv.index("--every") + 1])
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    with open(out, "a", encoding="utf-8") as f:
        try:
            while not stop["now"]:
                t0 = time.time()
                f.write(json.dumps(sample()) + "\n")
                f.flush()
                time.sleep(max(0.0, every - (time.time() - t0)))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
