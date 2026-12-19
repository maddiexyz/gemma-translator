"""Summarize results/node/stream_default.jsonl (bench/run_stream_default.sh) -> results/node/stream_default_summary.md/.json.
All values are measured on the x86 PC except the stall rows for k > 1, which are projections (compute times scaled by k)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(os.path.dirname(HERE), "results", "node")
R = [json.loads(l) for l in open(os.path.join(P, "stream_default.jsonl"), encoding="utf-8")]
idx = {(r["tag"], r["voice"], r["text"], r["mode"]): r for r in R}
LANG = {"piper:ne_NP-chitwan-medium": "ne", "mms:dzo": "dz", "piper:ur_PK-fasih-medium": "ur",
        "piper:af_ZA-google-medium": "af", "piper:sw_CD-lanfrica-medium": "sw", "piper:fr_FR-siwis-medium": "fr",
        "mms:zlm": "ms", "mms:mya": "my", "piper:si_LK-google-medium": "si", "piper:vi_VN-vais1000-medium": "vi",
        "mms:dzo-int8dec": "dz int8", "mms:zlm-int8dec": "ms int8", "mms:mya-int8dec": "my int8"}
GROUPS = {"Piper medium (ne ur af sw fr si vi)": [v for v in LANG if v.startswith("piper")],
          "MMS fp32 (dz ms my)": ["mms:dzo", "mms:zlm", "mms:mya"],
          "MMS int8 decoder (dz ms my)": ["mms:dzo-int8dec", "mms:zlm-int8dec", "mms:mya-int8dec"]}
MODES = ["whole", "s32", "jump128", "grow128"]
lines, out = [], {"per_voice": {}, "groups": {}, "stall": {}, "fit380": {}}


def g(tag, v, t, m, k):
    r = idx.get((tag, v, t, m))
    return None if r is None or r.get("status") != "ok" else r.get(k)


def rng(xs, d=3):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    lo, hi = min(xs), max(xs)
    return f"{lo:.{d}f}" if round(lo, d) == round(hi, d) else f"{lo:.{d}f}–{hi:.{d}f}"


def p(s=""):
    lines.append(s)


p("# Streaming default: 32-frame first window, then 64, then 128-frame windows\n")
p("Measured on the x86 PC (boost on, not clock-matched; faster than any candidate node) unless marked projected.\n")
for c in (1, 2):
    tag = f"sd_cap1400_{c}c"
    p(f"## Per voice, {c} core{'s' if c > 1 else ''} (cap 1400 MB)\n")
    p("| Voice | Text | RTF one-pass | RTF s32 | RTF jump128 | RTF grow128 | grow128 ÷ one-pass | grow128 ÷ s32 | First audio one-pass | s32 | jump128 | grow128 | Peak MB one-pass | s32 | grow128 |")
    p("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v in LANG:
        for t in ("long", "short"):
            rt = {m: g(tag, v, t, m, "rtf") for m in MODES}
            fa = {m: g(tag, v, t, m, "first_audio_s") for m in MODES}
            pk = {m: g(tag, v, t, m, "peak_rss_mb") for m in MODES}
            ov_w = rt["grow128"] / rt["whole"] if rt["grow128"] and rt["whole"] else None
            ov_s = rt["grow128"] / rt["s32"] if rt["grow128"] and rt["s32"] else None
            out["per_voice"][f"{v}|{t}|{c}"] = {"rtf": rt, "first_audio": fa, "peak": pk, "grow_over_whole": ov_w, "grow_over_s32": ov_s}
            f = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"
            p(f"| {LANG[v]} | {t} | {f(rt['whole'])} | {f(rt['s32'])} | {f(rt['jump128'])} | {f(rt['grow128'])} | "
              f"{f(ov_w, 2)}× | {f(ov_s, 2)}× | {f(fa['whole'], 2)} | {f(fa['s32'], 2)} | {f(fa['jump128'], 2)} | {f(fa['grow128'], 2)} | "
              f"{f(pk['whole'], 0)} | {f(pk['s32'], 0)} | {f(pk['grow128'], 0)} |")
    p()

p("## Ranges by voice group\n")
p("| Group | Cores | Text | RTF one-pass | RTF s32 | RTF grow128 | grow128 ÷ one-pass | grow128 ÷ s32 | jump128 ÷ one-pass | First audio one-pass (s) | First audio s32 | First audio grow128 | Peak MB one-pass | Peak MB grow128 |")
p("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for gname, vs in GROUPS.items():
    for c in (1, 2):
        for t in ("long", "short"):
            tag = f"sd_cap1400_{c}c"
            col = lambda m, k: [g(tag, v, t, m, k) for v in vs]
            ratio = lambda a, b: [x / y if x and y else None for x, y in zip(col(a, "rtf"), col(b, "rtf"))]
            row = {"rtf_whole": col("whole", "rtf"), "rtf_s32": col("s32", "rtf"), "rtf_grow": col("grow128", "rtf"),
                   "grow_over_whole": ratio("grow128", "whole"), "grow_over_s32": ratio("grow128", "s32"),
                   "jump_over_whole": ratio("jump128", "whole"),
                   "fa_whole": col("whole", "first_audio_s"), "fa_s32": col("s32", "first_audio_s"), "fa_grow": col("grow128", "first_audio_s"),
                   "pk_whole": col("whole", "peak_rss_mb"), "pk_grow": col("grow128", "peak_rss_mb")}
            out["groups"][f"{gname}|{c}|{t}"] = row
            p(f"| {gname} | {c} | {t} | {rng(row['rtf_whole'])} | {rng(row['rtf_s32'])} | {rng(row['rtf_grow'])} | "
              f"{rng(row['grow_over_whole'], 2)}× | {rng(row['grow_over_s32'], 2)}× | {rng(row['jump_over_whole'], 2)}× | {rng(row['fa_whole'], 2)} | "
              f"{rng(row['fa_s32'], 2)} | {rng(row['fa_grow'], 2)} | {rng(row['pk_whole'], 0)} | {rng(row['pk_grow'], 0)} |")
p()

p("## Playback stalls (total gap seconds / number of gaps) if playback starts at first audio\n")
p("k = 1 is the measured PC timeline; k = 2.36 / 3.88 scale every compute time to the report's Pi 5 core range and k = 4.66 to an A76 at 2.0 GHz (assumed linear) — **projected**. One-pass synthesis never stalls once it starts (all audio exists), but its first audio is the whole synthesis time.\n")
p("| Group | Cores | Text | Mode | k=1 [M] | k=2.36 [P] | k=3.88 [P] | k=4.66 [P] |")
p("|---|---|---|---|---|---|---|---|")
for gname, vs in GROUPS.items():
    for c in (1, 2):
        for t in ("long", "short"):
            for m in ("s32", "jump128", "grow128"):
                tag = f"sd_cap1400_{c}c"
                cells = []
                for k in ("1.0", "2.36", "3.88", "4.66"):
                    xs = [g(tag, v, t, m, "stall_s_by_k") for v in vs]
                    xs = [x[k] for x in xs if x]
                    tot = [x[0] for x in xs]
                    cnt = [x[1] for x in xs]
                    out["stall"][f"{gname}|{c}|{t}|{m}|{k}"] = {"total_s": tot, "gaps": cnt}
                    cells.append(f"{rng(tot, 2)} s / {rng(cnt, 0)}")
                p(f"| {gname} | {c} | {t} | {m} | " + " | ".join(cells) + " |")
p()

p("## Fit at 380 MB (1 core, swap off)\n")
p("| Voice | Text | jump128 | grow128 |")
p("|---|---|---|---|")
for v in LANG:
    for t in ("long", "short"):
        cells = []
        for m in ("jump128", "grow128"):
            r = idx.get(("sd_cap380_1c", v, t, m))
            cells.append("—" if r is None else (f"ok, peak {r['peak_rss_mb']:.0f} MB" if r["status"] == "ok" else r["status"].upper()))
        out["fit380"][f"{v}|{t}"] = cells
        p(f"| {LANG[v]} | {t} | " + " | ".join(cells) + " |")

open(os.path.join(P, "stream_default_summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(out, open(os.path.join(P, "stream_default_summary.json"), "w"), indent=1)
print("\n".join(lines))
