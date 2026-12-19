"""Summarize results/node/runs.jsonl (bench/node_mem.py) into results/node/summary.json + tables on stdout."""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(os.path.dirname(HERE), "results", "node")
R = [json.loads(l) for l in open(os.path.join(P, "runs.jsonl"), encoding="utf-8") if '"tag": "smoke"' not in l]
LANG = {"piper:ne_NP-chitwan-medium": "ne", "mms:dzo": "dz", "piper:ur_PK-fasih-medium": "ur",
        "piper:af_ZA-google-medium": "af", "piper:sw_CD-lanfrica-medium": "sw", "piper:fr_FR-siwis-medium": "fr",
        "mms:zlm": "ms", "mms:mya": "my", "piper:si_LK-google-medium": "si", "piper:vi_VN-vais1000-medium": "vi",
        "mms:dzo-int8dec": "dz", "mms:zlm-int8dec": "ms", "mms:mya-int8dec": "my"}
VOICES = list(LANG)
idx = {(r["tag"], r["voice"], r["text"], r["mode"]): r for r in R}


def g(tag, v, t, m, k):
    r = idx.get((tag, v, t, m))
    return None if r is None else r.get(k)


def f(x, d=0):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))


out = {"memory": {}, "fit": {}, "speed": {}, "swap": {}}
print("## Memory (MB, measured, x86; cap 1400 MB, 1 core)\n")
print("| Voice | Lang | Model files loaded, steady RSS | Peak, long whole | Peak, long streamed | Peak, short whole | Peak, short streamed | Long sentence audio (s) |")
print("|---|---|---|---|---|---|---|---|")
for v in VOICES:
    tag = "cap1400_1c"
    row = {"steady": g(tag, v, "long", "stream", "rss_steady_mb"),
           "peak_long_whole": g(tag, v, "long", "whole", "peak_rss_mb"),
           "peak_long_stream": g(tag, v, "long", "stream", "peak_rss_mb"),
           "peak_short_whole": g(tag, v, "short", "whole", "peak_rss_mb"),
           "peak_short_stream": g(tag, v, "short", "stream", "peak_rss_mb"),
           "load_hwm": g(tag, v, "long", "stream", "hwm_load_mb"),
           "long_audio_s": g(tag, v, "long", "stream", "audio_s"),
           "steady_2c": g("cap1400_2c", v, "long", "stream", "rss_steady_mb"),
           "peak_long_whole_2c": g("cap1400_2c", v, "long", "whole", "peak_rss_mb"),
           "peak_long_stream_2c": g("cap1400_2c", v, "long", "stream", "peak_rss_mb")}
    out["memory"][v] = row
    print(f"| {v} | {LANG[v]} | {f(row['steady'])} | {f(row['peak_long_whole'])} | {f(row['peak_long_stream'])} | "
          f"{f(row['peak_short_whole'])} | {f(row['peak_short_stream'])} | {f(row['long_audio_s'], 1)} |")

print("\n## Fit without swap (both core counts; ok / KILLED)\n")
print("| Voice | 380 MB long whole | 380 MB long streamed | 380 MB short (both modes) | 600 MB long whole | 600 MB rest | 1400 MB all |")
print("|---|---|---|---|---|---|---|")
for v in VOICES:
    def st(cap, t, m):
        s = {g(f"cap{cap}_{c}c", v, t, m, "status") for c in (1, 2)}
        return "ok" if s == {"ok"} else ("KILLED" if s == {"killed"} else "/".join(sorted(map(str, s))))
    cells = [st(380, "long", "whole"), st(380, "long", "stream"),
             "ok" if all(st(380, "short", m) == "ok" for m in ("whole", "stream")) else "KILLED",
             st(600, "long", "whole"),
             "ok" if all(st(600, t, m) == "ok" for t, m in (("long", "stream"), ("short", "whole"), ("short", "stream"))) else "KILLED",
             "ok" if all(st(1400, t, m) == "ok" for t in ("long", "short") for m in ("whole", "stream")) else "KILLED"]
    out["fit"][v] = cells
    print(f"| {v} | " + " | ".join(cells) + " |")

print("\n## Speed (measured on the x86 proxy, cap 1400 MB): RTF and first-audio time (s)\n")
print("| Voice | Cores | RTF long whole | RTF long streamed | First audio long whole | First audio long streamed | First audio short whole | First audio short streamed |")
print("|---|---|---|---|---|---|---|---|")
for v in VOICES:
    for c in (1, 2):
        tag = f"cap1400_{c}c"
        row = {k: g(tag, v, t, m, key) for k, t, m, key in (
            ("rtf_long_whole", "long", "whole", "rtf"), ("rtf_long_stream", "long", "stream", "rtf"),
            ("fa_long_whole", "long", "whole", "first_audio_s"), ("fa_long_stream", "long", "stream", "first_audio_s"),
            ("fa_short_whole", "short", "whole", "first_audio_s"), ("fa_short_stream", "short", "stream", "first_audio_s"),
            ("rtf_short_whole", "short", "whole", "rtf"), ("rtf_short_stream", "short", "stream", "rtf"))}
        out["speed"][f"{v}|{c}"] = row
        print(f"| {v} | {c} | {f(row['rtf_long_whole'], 3)} | {f(row['rtf_long_stream'], 3)} | {f(row['fa_long_whole'], 2)} | "
              f"{f(row['fa_long_stream'], 2)} | {f(row['fa_short_whole'], 2)} | {f(row['fa_short_stream'], 2)} |")

print("\n## Streamed runs under the caps: did RTF change? (long streamed, RTF at 380 / 600 / 1400 MB)\n")
for v in VOICES:
    for c in (1, 2):
        xs = [g(f"cap{cap}_{c}c", v, "long", "stream", "rtf") for cap in (380, 600, 1400)]
        sw = [g(f"cap{cap}_{c}c", v, "long", "stream", "sampled_max_swap_mb") for cap in (380, 600, 1400)]
        out["speed"].setdefault("capped_stream", {})[f"{v}|{c}"] = xs
        print(f"{v:30s} {c}c  rtf {xs}  swap {sw}")

print("\n## Swap rescue of killed long-whole runs (cap, cores: RTF with swap vs RTF at 1400 MB; process swap MB)\n")
for r in R:
    if r["tag"].endswith("_swap"):
        base = r["tag"][:-5]
        c = base.split("_")[1]
        ref = g(f"cap1400_{c}", r["voice"], r["text"], r["mode"], "rtf")
        out["swap"][f"{base}|{r['voice']}"] = {"rtf_swap": r.get("rtf"), "rtf_1400": ref,
                                                "swap_mb": r["sampled_max_swap_mb"], "status": r["status"]}
        print(f"{base:10s} {r['voice']:30s} {r['status']} rtf {r.get('rtf')} vs {ref}  slowdown "
              f"{(r['rtf'] / ref) if r.get('rtf') and ref else None:.2f}x  swap {r['sampled_max_swap_mb']} MB")

json.dump(out, open(os.path.join(P, "summary.json"), "w"), indent=1)

print("\n## Stream decoder window (1 core, cap 380 MB; overlap 16 frames): RTF / peak MB / first audio s\n")
print("| Voice | Text | 32 frames | 64 frames | 128 frames | Whole (cap 1400) |")
print("|---|---|---|---|---|---|")
out["window"] = {}
for v in ("mms:dzo", "mms:mya", "mms:mya-int8dec", "piper:ur_PK-fasih-medium", "piper:ne_NP-chitwan-medium"):
    for t in ("long", "short"):
        cells = []
        for tag in ("cap380_1c", "win64_cap380_1c", "win128_cap380_1c"):
            r = idx.get((tag, v, t, "stream"))
            cells.append(None if r is None else (r.get("rtf"), r.get("peak_rss_mb"), r.get("first_audio_s")))
        w = idx.get(("cap1400_1c", v, t, "whole"))
        cells.append(None if w is None else (w.get("rtf"), w.get("peak_rss_mb"), w.get("first_audio_s")))
        out["window"][f"{v}|{t}"] = cells
        print(f"| {v} | {t} | " + " | ".join("—" if c is None else f"{c[0]:.3f} / {c[1]:.0f} / {c[2]:.2f}" for c in cells) + " |")
json.dump(out, open(os.path.join(P, "summary.json"), "w"), indent=1)
