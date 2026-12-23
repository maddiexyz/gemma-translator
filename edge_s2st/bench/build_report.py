"""Build the hub-and-node simulation report (SIM_REPORT.html, self-contained with inline SVG charts, and
SIM_REPORT.md) from the data files only. No number is typed here: every value comes from
  results/sim/table_hub.jsonl, table_node.jsonl, table_net.jsonl      (simulation runs, "simulated")
  results/projection/e2e_sim_*.json                                   (hub latency on a Pi 5, "projected")
  results/boards/*.json                                               (any number of boards: simulated / measured / projected)
  results/node/rest_mem.json, results/node/stream_default_summary.json
  sim/doc_facts.json (cited facts), tts/MANIFEST.json (voice licences), s2st/net.py (protocol constants)
Adding a board = dropping its results/boards/<name>.json in place; it gets its own column.

    python bench/build_report.py
"""
import datetime
import glob
import html
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
R = os.path.join(PROJECT, "results")
LANG_NAME = {"npi_Deva": "Nepali", "dzo_Tibt": "Dzongkha", "urd_Arab": "Urdu", "afr_Latn": "Afrikaans", "swh_Latn": "Swahili",
             "fra_Latn": "French", "zsm_Latn": "Malay", "mya_Mymr": "Burmese", "sin_Sinh": "Sinhala", "vie_Latn": "Vietnamese"}
LANGS = list(LANG_NAME)
PRIMARY = {"npi_Deva": "piper:ne_NP-chitwan-medium", "dzo_Tibt": "mms:dzo", "urd_Arab": "piper:ur_PK-fasih-medium",
           "afr_Latn": "piper:af_ZA-google-medium", "swh_Latn": "piper:sw_CD-lanfrica-medium", "fra_Latn": "piper:fr_FR-siwis-medium",
           "zsm_Latn": "mms:zlm", "mya_Mymr": "mms:mya", "sin_Sinh": "piper:si_LK-google-medium", "vie_Latn": "piper:vi_VN-vais1000-medium"}
FALLBACK = {"dzo_Tibt": ["mms:dzo-int8dec"], "zsm_Latn": ["mms:zlm-int8dec", "espeak:ms"], "mya_Mymr": ["mms:mya-int8dec", "espeak:my"],
            "npi_Deva": ["espeak:ne"], "urd_Arab": ["espeak:ur"], "afr_Latn": ["espeak:af"], "swh_Latn": ["espeak:sw"],
            "fra_Latn": ["espeak:fr-fr"], "sin_Sinh": ["espeak:si"], "vie_Latn": ["espeak:vi"]}


# --------------------------------------------------------------------------------------------- data
def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def jload(path, default=None):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else default


FACTS = jload(os.path.join(PROJECT, "sim", "doc_facts.json"), {})
HUB = jl(os.path.join(R, "sim", "table_hub.jsonl"))
NODES = jl(os.path.join(R, "sim", "table_node.jsonl"))
NET = jl(os.path.join(R, "sim", "table_net.jsonl"))
PROJ = {os.path.basename(p)[8:-5]: jload(p) for p in sorted(glob.glob(os.path.join(R, "projection", "e2e_sim_*.json")))}
REST = jload(os.path.join(R, "node", "rest_mem.json"), {})


def mt_ms_per_step(tag):
    """Mean MT decode-step wall time of one hub run (sum of mt_done wall_s / sum of steps), from its event log."""
    md = [e for e in jl(os.path.join(R, "sim", tag, "hub.events.jsonl")) if e.get("ev") == "mt_done"]
    steps = sum(e["steps"] for e in md)
    return 1000 * sum(e["wall_s"] for e in md) / steps if steps else None


def board_monitor(tag):
    """Power and thermal summary of a real-board run (deploy/pi/pi_monitor.py log in the run folder), or None."""
    m = jl(os.path.join(R, "sim", tag, "monitor.jsonl"))
    if not m:
        return None
    w = [x["pmic_w"] for x in m]
    return {"n": len(m), "minutes": (m[-1]["t"] - m[0]["t"]) / 60,
            "bad": sum(1 for x in m if any(fl.endswith("_now") for fl in x["flags"])),
            "v_min": min(x["ext5v_v"] for x in m), "t0": m[0]["temp_c"], "t_max": max(x["temp_c"] for x in m),
            "t_end": m[-1]["temp_c"], "w_p50": pct(w, 0.5), "w_max": max(w),
            "date": datetime.date.fromtimestamp(m[0]["t"]).isoformat()}
SDS = jload(os.path.join(R, "node", "stream_default_summary.json"), {})
ESPK_CRASH = jload(os.path.join(R, "node", "espeak_my_crash.json"), {})
MANIFEST = jload(os.path.join(PROJECT, "tts", "MANIFEST.json"), {})
BOARDS = []
for p in sorted(glob.glob(os.path.join(R, "boards", "*.json"))):
    b = jload(p)
    if isinstance(b, dict) and "voice" in b and "board" in b:
        BOARDS.append(b)
KIND_ORDER = {"measured": 0, "simulated": 1, "projected": 2}
BOARDS.sort(key=lambda b: (KIND_ORDER.get(b["kind"], 3), b["board"]))

ex = FACTS.get("speech_expansion", {})
NEED = {}
for L in LANGS:
    r = ex.get("ratios", {}).get(L)
    NEED[L] = round(1.0 / (r * ex.get("speech_duty", 1.0)), 2) if r else ex.get("default_ratio", 1.0)
def _defaults():
    """Protocol and node defaults, read from the code and configs (not typed here)."""
    import inspect
    import re
    from s2st import net as N
    hp = inspect.signature(N.HubNet.__init__).parameters
    np_ = inspect.signature(N.NodeNet.__init__).parameters
    src = open(os.path.join(PROJECT, "sim", "node.py"), encoding="utf-8").read()
    arg = lambda name: float(re.search(r'"--' + name + r'", type=float, default=([0-9.]+)', src).group(1))
    hub = jload(os.path.join(PROJECT, "sim", "hub_pi5.json"), {})
    texts = jload(os.path.join(R, "boards", "bench_texts.json"), {})
    import s2st.tts as T
    return {"repeats": hp["repeats"].default, "repeat_gap": hp["repeat_gap"].default, "history_s": hp["history_s"].default,
            "give_up": np_["give_up"].default, "nack_delay": np_["nack_delay"].default,
            "buffer_s": arg("buffer-s"), "max_late_s": arg("max-late-s"), "rate_late_s": arg("rate-late-s"), "fast_scale": arg("fast-scale"),
            "hub": hub, "en_words": texts.get("en_words", {}),
            "stream": (T.STREAM_FIRST, T.STREAM_CHUNK, T.STREAM_GROW)}


DEF = _defaults()
NO_RATIO = [LANG_NAME[L] for L in LANGS if L not in FACTS.get("speech_expansion", {}).get("ratios", {})]
WORDS = lambda k: f"{min(DEF['en_words'].get(k, [0]))}-{max(DEF['en_words'].get(k, [0]))}"
REST_MB = round((REST.get("A_standalone_receiver_ui", {}).get("running", {}).get("VmRSS") or 0)
                + (REST.get("C_alsa_aplay", {}).get("hwm_mb") or 0), 1)


# ------------------------------------------------------------------------------------------ helpers
def f(x, d=2, unit=""):
    if x is None:
        return "—"
    if isinstance(x, (list, tuple)):
        if len(x) == 2 and all(isinstance(v, (int, float)) for v in x):
            return f"{f(x[0], d)}–{f(x[1], d)}{unit}"
        return ", ".join(f(v, d) for v in x)
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x}{unit}"
    if isinstance(x, float):
        return f"{x:.{d}f}{unit}"
    return f"{x}{unit}"


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else None


def lo(x):
    return x[0] if isinstance(x, (list, tuple)) else x


def hi(x):
    return x[1] if isinstance(x, (list, tuple)) else x


class Doc:
    """Writes the same content to HTML and Markdown."""

    def __init__(self):
        self.h, self.m = [], []

    def h1(self, t):
        self.h.append(f"<h1>{html.escape(t)}</h1>"); self.m.append(f"# {t}\n")

    def h2(self, t, anchor=None):
        a = f' id="{anchor}"' if anchor else ""
        self.h.append(f"<h2{a}>{html.escape(t)}</h2>"); self.m.append(f"\n## {t}\n")

    def h3(self, t):
        self.h.append(f"<h3>{html.escape(t)}</h3>"); self.m.append(f"\n### {t}\n")

    def p(self, t, cls=None):
        c = f' class="{cls}"' if cls else ""
        self.h.append(f"<p{c}>{html.escape(t)}</p>"); self.m.append(f"{t}\n")

    def ul(self, items):
        self.h.append("<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in items) + "</ul>")
        self.m.append("\n".join(f"- {i}" for i in items) + "\n")

    def ol(self, items):
        self.h.append("<ol>" + "".join(f"<li>{i}</li>" for i in items) + "</ol>")
        import re
        self.m.append("\n".join(f"{k + 1}. {re.sub('<[^>]+>', '', i).replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')}"
                                for k, i in enumerate(items)) + "\n")

    def table(self, head, rows, note=None, cls=None):
        """rows: list of lists of cells; a cell is a str or (text, css_class)."""
        def cell(c, tag):
            if isinstance(c, tuple):
                inner = c[2] if len(c) > 2 else html.escape(str(c[0]))
                return f'<{tag} class="{c[1]}">{inner}</{tag}>'
            return f"<{tag}>{html.escape(str(c))}</{tag}>"
        c = f' class="{cls}"' if cls else ""
        self.h.append(f'<div class="tw"><table{c}><thead><tr>' + "".join(cell(x, "th") for x in head) + "</tr></thead><tbody>"
                      + "".join("<tr>" + "".join(cell(x, "td") for x in r) + "</tr>" for r in rows) + "</tbody></table></div>")
        txt = lambda x: str(x[0]) if isinstance(x, tuple) else str(x)
        self.m.append("| " + " | ".join(txt(x) for x in head) + " |\n|" + "---|" * len(head) + "\n"
                      + "\n".join("| " + " | ".join(txt(x).replace("|", "/") for x in r) + " |" for r in rows) + "\n")
        if note:
            self.p(note, "note")

    def raw(self, h, md=""):
        self.h.append(h)
        if md:
            self.m.append(md + "\n")

    def svg(self, svg, alt):
        self.h.append(f'<figure>{svg}<figcaption>{html.escape(alt)}</figcaption></figure>')
        self.m.append(f"*Chart in the HTML version: {alt}*\n")


# --------------------------------------------------------------------------------------------- charts
C1, C2, C3 = "var(--s1)", "var(--s2)", "var(--s3)"


def nice_ticks(vmax, n=5):
    """Round tick values from 0 to at least vmax (about n steps)."""
    import math
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    k = math.ceil(vmax / step - 1e-9)
    return [round(i * step, 10) for i in range(k + 1)], step


def tick_fmt(v, step):
    return f"{v:.0f}" if step >= 1 else (f"{v:.1f}" if step >= 0.1 else f"{v:.2f}")


def chart_dots(rows, title, unit="s", ref=None, ref_label=None, width=720):
    """rows: (label, lo_value, hi_value, kind) -> a dot (p50) and a whisker to p90 per row."""
    rows = [r for r in rows if r[1] is not None]
    if not rows:
        return ""
    lw, rh, top = 170, 26, 50
    ticks, step = nice_ticks(max(max(r[2] or r[1] for r in rows), ref or 0) * 1.05)
    vmax = ticks[-1]
    W = width - lw - 30
    x = lambda v: lw + W * v / vmax
    H = top + rh * len(rows) + 30
    s = [f'<svg viewBox="0 0 {width} {H}" role="img" aria-label="{html.escape(title)}"><text x="{lw}" y="16" class="ct">{html.escape(title)}</text>']
    for v in ticks:
        s.append(f'<line x1="{x(v):.1f}" y1="{top - 6}" x2="{x(v):.1f}" y2="{H - 26}" class="grid"/>'
                 f'<text x="{x(v):.1f}" y="{H - 10}" class="ax" text-anchor="middle">{tick_fmt(v, step)} {unit}</text>')
    if ref:
        s.append(f'<line x1="{x(ref):.1f}" y1="{top - 12}" x2="{x(ref):.1f}" y2="{H - 26}" class="ref"/>'
                 f'<text x="{x(ref) + 4:.1f}" y="{top - 16}" class="ax">{html.escape(ref_label or "")}</text>')
    for i, (lab, a, b, kind) in enumerate(rows):
        y = top + rh * i + rh / 2
        col = {"projected": C2, "measured": C3}.get(kind, C1)
        s.append(f'<text x="{lw - 8}" y="{y + 4:.1f}" class="lab" text-anchor="end">{html.escape(lab)}</text>')
        if b is not None:
            s.append(f'<line x1="{x(a):.1f}" y1="{y:.1f}" x2="{x(b):.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2"/>'
                     f'<circle cx="{x(b):.1f}" cy="{y:.1f}" r="4" fill="var(--surf)" stroke="{col}" stroke-width="2"/>')
        s.append(f'<circle cx="{x(a):.1f}" cy="{y:.1f}" r="5" fill="{col}"><title>{html.escape(lab)}: {a:.2f}'
                 f'{(" – " + format(b, ".2f")) if b is not None else ""} {unit} ({kind})</title></circle>')
    s.append("</svg>")
    return "".join(s)


def chart_lines(series, title, xlab, ylab, width=720, height=260, logx=False):
    """series: [(name, [(x, y), ...], css colour)] - direct labels at line ends."""
    pts = [p for _, ps, _ in series for p in ps if p[1] is not None]
    if not pts:
        return ""
    import math
    xs = [p[0] for p in pts]
    tx = (lambda v: math.log10(v)) if logx else (lambda v: v)
    x0, x1 = tx(min(xs)), tx(max(xs))
    yt, ystep = nice_ticks(max(p[1] for p in pts) * 1.05 or 1, 4)
    y1 = yt[-1]
    L, Rr, T, B = 60, 150, 46, 40
    X = lambda v: L + (width - L - Rr) * ((tx(v) - x0) / ((x1 - x0) or 1))
    Y = lambda v: height - B - (height - T - B) * v / y1
    s = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}"><text x="{L}" y="16" class="ct">{html.escape(title)}</text>']
    for v in yt:
        s.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{width - Rr}" y2="{Y(v):.1f}" class="grid"/>'
                 f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" class="ax" text-anchor="end">{v:g}</text>')
    xv = sorted(set(xs))
    if len(xv) > 12 and not logx:
        xt, xstep = nice_ticks(max(xv), 8)
        xv = [v for v in xt if v <= max(xs)]
    for v in xv:
        s.append(f'<text x="{X(v):.1f}" y="{height - B + 16}" class="ax" text-anchor="middle">{v:g}</text>')
    s.append(f'<text x="{(L + width - Rr) / 2:.0f}" y="{height - 6}" class="ax" text-anchor="middle">{html.escape(xlab)}</text>'
             f'<text x="{L - 6}" y="{T - 12}" class="ax" text-anchor="end">{html.escape(ylab)}</text>')
    for name, ps, col in series:
        ps = [p for p in ps if p[1] is not None]
        if not ps:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(a):.1f},{Y(b):.1f}" for i, (a, b) in enumerate(ps))
        s.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2"/>')
        dense = len(ps) > 40
        for a, b in ps:
            s.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="{6 if dense else 4}" fill="{"transparent" if dense else col}" '
                     f'stroke="{"none" if dense else "var(--surf)"}" stroke-width="2">'
                     f'<title>{html.escape(name)}: x={a:g}, y={b:.4g}</title></circle>')
        a, b = ps[-1]
        s.append(f'<text x="{X(a) + 8:.1f}" y="{Y(b) + 4:.1f}" class="lab">{html.escape(name)}</text>')
    s.append("</svg>")
    return "".join(s)


def chart_bars(rows, title, unit="", width=720):
    """rows: (label, value, css colour) horizontal bars with value labels."""
    rows = [r for r in rows if r[1] is not None]
    if not rows:
        return ""
    lw, rh, top = 230, 22, 30
    vmax = max(r[1] for r in rows) * 1.15 or 1
    W = width - lw - 60
    H = top + rh * len(rows) + 10
    s = [f'<svg viewBox="0 0 {width} {H}" role="img" aria-label="{html.escape(title)}"><text x="{lw}" y="16" class="ct">{html.escape(title)}</text>']
    for i, (lab, v, col) in enumerate(rows):
        y = top + rh * i
        w = max(1.5, W * v / vmax)
        s.append(f'<text x="{lw - 8}" y="{y + 14}" class="lab" text-anchor="end">{html.escape(lab)}</text>'
                 f'<rect x="{lw}" y="{y + 3}" width="{w:.1f}" height="{rh - 8}" rx="3" fill="{col}"><title>{html.escape(lab)}: {v:.3g}{unit}</title></rect>'
                 f'<text x="{lw + w + 6:.1f}" y="{y + 14}" class="ax">{v:.3g}{unit}</text>')
    s.append("</svg>")
    return "".join(s)


# --------------------------------------------------------------------------------------- scorecard
def board_row(b, voice, length="medium", mode="grow128"):
    """The row used for the scorecard: medium sentences (the hub's segments are at most 24 words), the default
    streaming mode (eSpeak: its only mode), the board's largest tested thread count up to 2."""
    rows = [r for r in b["voice"] if r.get("voice") == voice and r.get("length") == length and "error" not in r
            and (r.get("mode") == mode or str(voice).startswith("espeak:"))]
    if not rows:
        return None
    rows.sort(key=lambda r: (r.get("threads") or 0) if (r.get("threads") or 0) <= 2 else -1, reverse=True)
    return rows[0]


def err_rows(b, voice, length="medium"):
    """Failed cases for a voice: from the board itself, or for a projected board from the board it was scaled from."""
    src = b
    if b["kind"] == "projected" and b.get("basis_file"):
        stem = os.path.basename(str(b["basis_file"]))[:-5]
        src = next((x for x in BOARDS if x["board"] == stem), b)
    return [r for r in src["voice"] if r.get("voice") == voice and r.get("length") == length and "error" in r]


def err_text(rows):
    e, rc = rows[0].get("error") or "", rows[0].get("rc")
    if "SIGABRT" in e:
        return "crashed (SIGABRT)"
    if rc == -9:
        return "killed (SIGKILL) inside the memory limit"
    return f"failed (exit {rc})"


def verdict(rtf, need):
    if rtf is None:
        return ("not run", "na")
    if isinstance(rtf, (list, tuple)):
        if rtf[1] <= need:
            return ("✔ pass", "ok")
        if rtf[0] > need:
            return ("✘ fail", "bad")
        return ("? uncertain", "mid")
    return ("✔ pass", "ok") if rtf <= need else ("✘ fail", "bad")


def kcls(b):
    return {"projected": "proj", "measured": "meas", "simulated": "simc"}.get(b["kind"], "")


def ram_budget(b):
    if b.get("ram_budget_mb"):
        return b["ram_budget_mb"]
    mm = (b.get("sys_before") or {}).get("cgroup", {}).get("memory_max")
    if mm and mm.isdigit():
        return round(int(mm) / 2 ** 20)
    ma = ((b.get("sys_before") or {}).get("mem_mb") or {}).get("MemAvailable")
    return round(ma) if ma else None


def lang_status(b, L):
    """Best passing option for a language on board b: primary first, then fallbacks."""
    opts = [PRIMARY[L]] + FALLBACK.get(L, [])
    res = []
    for v in opts:
        if err_rows(b, v):
            res.append((v, "bad", {"crashed": err_text(err_rows(b, v))}))
            continue
        r = board_row(b, v)
        if r:
            res.append((v, verdict(r.get("rtf_p90"), NEED[L])[1], r))
    return res


# --------------------------------------------------------------------------------------------- build
def build():
    d = Doc()
    sim_hub = [r for r in HUB if r.get("label", "simulated") != "measured"]
    meas_hub = [r for r in HUB if r.get("label") == "measured"]
    real_nodes = [r for r in NODES if not r.get("mock")]
    net_scale = [r for r in NET if str(r["tag"]).startswith("scale_")]
    net_fault = [r for r in NET if str(r["tag"]).startswith("net_")]
    pc = [b for b in BOARDS if b["kind"] == "simulated"]
    meas = [b for b in BOARDS if b["kind"] == "measured"]
    projb = [b for b in BOARDS if b["kind"] == "projected"]
    d.h1("Hub-and-node translator: containerized simulation and board comparison")
    d.p("Labels used throughout: SIMULATED = measured in Docker containers on the x86 development PC (i7-11800H, boost on, "
        "not clock-matched); MEASURED = on real hardware; PROJECTED = PC numbers scaled by a stated factor range. PC container "
        "timings are never Pi 5 or Cubie A7Z speeds.", "lede")

    # ---------------------------------------------------------------- 1. summary
    d.h2("1. Summary", "summary")
    st1 = next((r for r in sim_hub if r.get("hub_mem") == "4g"), sim_hub[0] if sim_hub else None)
    pj = PROJ.get("stage1_hub4g")
    a7z = next((b for b in projb if "a7z" in b["board"]), None)
    items = [f"Simulated: {len(sim_hub)} real hub runs (ASR + segmenter + NLLB, multicast out), {len(real_nodes)} real-TTS node runs, "
             f"{len(net_scale)} scale runs and {len(net_fault)} network-fault runs with replayed hub traffic and mock nodes, and "
             f"{sum(len(b['voice']) for b in pc)} per-voice benchmark cases on the PC board stand-in."]
    items.append(f"Measured on real hardware: {len(meas)} board file(s)" + (": " + ", ".join(b["board"] for b in meas) if meas else
                 " - none yet; every board number below is simulated or projected."))
    if st1:
        items.append(f"Hub, SIMULATED (4 PC cores, {st1.get('hub_mem')} limit): speaker stop to translated text p50 "
                     f"{f(st1['text_latency_all_pairs_s']['p50'])} s, p90 {f(st1['text_latency_all_pairs_s']['p90'])} s, p99 "
                     f"{f(st1['text_latency_all_pairs_s']['p99'])} s over all sentence-language pairs; all 10 languages out by "
                     f"{f(st1['all10_published_s']['p50'])} s (p50). Peak hub memory {f(st1['rss_mb']['hwm'], 0)} MB resident "
                     f"({f(st1['cgroup_mb']['peak'], 0)} MB container peak).")
    for r in meas_hub:
        mon = board_monitor(r["tag"])
        items.append(f"Hub, MEASURED on {r.get('hub_mem')}: speaker stop to translated text p50 {f(r['text_latency_all_pairs_s']['p50'])} s, "
                     f"p90 {f(r['text_latency_all_pairs_s']['p90'])} s; all 10 by {f(r['all10_published_s']['p50'])} s (p50); "
                     f"peak memory {f(r['rss_mb']['hwm'], 0)} MB."
                     + (f" Board state during the run ({mon['n']} one-second samples): "
                        + ("no under-voltage or throttling" if not mon["bad"] else f"{mon['bad']} samples under-voltage, capped or throttled")
                        + f"; 5 V input at least {f(mon['v_min'])} V; {f(mon['t0'], 1)} -> {f(mon['t_max'], 1)} °C (peak); "
                        f"PMIC rail power median {f(mon['w_p50'], 1)} W, max {f(mon['w_max'], 1)} W (board, not wall)." if mon else ""))
        ms_pi, ms_pc = mt_ms_per_step(r["tag"]), (mt_ms_per_step(st1["tag"]) if st1 else None)
        if ms_pi and ms_pc:
            items.append(f"MT decode step, all 10 languages in one batch, same hub settings: {f(ms_pi, 1)} ms MEASURED on {r.get('hub_mem')} "
                         f"against {f(ms_pc, 1)} ms SIMULATED on the PC ({st1['tag']}): a measured Pi/PC ratio of {f(ms_pi / ms_pc)}"
                         + (f", below the {f(pj['r'])} range used for the projected Pi 5 cells" if pj and ms_pi / ms_pc < lo(pj['r']) else "")
                         + ". This is int8 MT only; the voices (fp32, different kernels) are not measured on a Pi.")
    if pj:
        items.append(f"Hub on a Pi 5, PROJECTED (trace-driven, Pi/PC ratio {f(pj['r'])}): text latency p50 "
                     f"{f(pj['pi5_low']['all_langs_p50'])}–{f(pj['pi5_high']['all_langs_p50'])} s, p90 "
                     f"{f(pj['pi5_low']['all_langs_p90'])}–{f(pj['pi5_high']['all_langs_p90'])} s; all 10 by "
                     f"{f(pj['pi5_low']['all10_p50'])}–{f(pj['pi5_high']['all10_p50'])} s (p50).")
    if a7z:
        st = {L: (lang_status(a7z, L) or [(None, "na", None)])[0][1] for L in LANGS}
        items.append(f"Node on a Cubie A7Z, PROJECTED from the PC stand-in (factor {f(a7z['k'])}): primary voices pass the keep-up "
                     f"RTF in {sum(1 for v in st.values() if v == 'ok')} of 10 languages, are uncertain in "
                     f"{sum(1 for v in st.values() if v == 'mid')} and fail in {sum(1 for v in st.values() if v == 'bad')} "
                     f"(details in the decision sheet, section 4).")
    if real_nodes:
        tags = list(dict.fromkeys(r["tag"] for r in real_nodes))
        per = ["run " + t + ": " + ", ".join(f"{LANG_NAME.get(r['lang'], r['lang'])} ({r['voice']}) "
                                             f"{100 * r['segments']['skipped'] / max(1, r['segments']['received']):.0f}%"
                                             for r in real_nodes if r["tag"] == t) for t in tags]
        items.append(f"Real-TTS nodes, SIMULATED: segments skipped because they would have started more than {DEF['max_late_s']:g} s late - "
                     + "; ".join(per)
                     + ". eSpeak synthesises in milliseconds yet still skips: translated speech is longer than the source "
                       "speech, so part of the backlog is not a compute problem.")
    nf = {r["tag"]: r for r in net_fault}
    if "net_loss05_norel" in nf and "net_loss05" in nf:
        a, b = nf["net_loss05_norel"], nf["net_loss05"]
        tot = lambda r: r["delivered"] + r["lost"]
        items.append(f"Network, SIMULATED: with 5% random loss per node and no reliability layer {100 * a['lost'] / max(1, tot(a)):.1f}% "
                     f"of segments were lost; with repeats + heartbeat + unicast repair {100 * b['lost'] / max(1, tot(b)):.2f}%.")
    for b in pc:
        if b.get("soak"):
            sk = b["soak"]
            items.append(f"Board stand-in {b['board']}, SIMULATED: {len(b['voice'])} per-voice cases; a {f(sk['duration_s'] / 60, 0)}-minute "
                         f"sustained run of {sk['voice']} kept RTF p50 at {f(sk['rtf_first10pct_p50'], 3)} -> {f(sk['rtf_last10pct_p50'], 3)} "
                         f"(first vs last 10%); the PC container has no temperature sensors, so thermals still need a real board.")
    if ESPK_CRASH.get("rows"):
        items.append(f"Finding: eSpeak NG {ESPK_CRASH['espeak_version'].split(':')[1].split()[0] if ':' in ESPK_CRASH.get('espeak_version', '') else ''} "
                     f"aborted ('buffer overflow detected') on {ESPK_CRASH['crashed']} of {ESPK_CRASH['total']} Burmese benchmark sentences "
                     f"(SIMULATED, x86 container), so eSpeak is not a safe Burmese fallback as shipped.")
    d.ul(items)

    # ---------------------------------------------------------------- 2. architecture
    d.h2("2. Architecture", "architecture")
    from s2st import net as N
    g = N.default_groups()
    d.raw(ARCH_SVG)
    d.p(f"The hub turns microphone audio into text in all ten languages and sends each language to its own UDP multicast group "
        f"({g[LANGS[0]][0]}–{g[LANGS[-1]][0]}, ports {g[LANGS[0]][1]}–{g[LANGS[-1]][1]}). A control group "
        f"({N.CONTROL[0]}:{N.CONTROL[1]}) carries the language map every {N.MAP_EVERY:g} s, so nodes need no per-site configuration. "
        f"A node loads one voice, joins one group and speaks what arrives. The hub never synthesises speech.")
    d.table(["Piece", "What it does (s2st/net.py, s2st/hub.py, sim/node.py)"], [
        ["Audio in -> ASR", f"Streaming ASR ({DEF['hub'].get('asr')}, {DEF['hub'].get('asr_threads')} threads); the segmenter commits clauses (Silero VAD, ASR endpoint, {DEF['hub'].get('seg_max_words')}-word cap)."],
        ["Translation", f"NLLB-600M ({DEF['hub'].get('mt_variant')}, custom ONNX Runtime engine) decodes all ten languages as one batch with {DEF['hub'].get('mt_threads')} threads; each language is published as soon as its row finishes."],
        ["Message", f"One JSON datagram per segment (at most {N.MAX_DGRAM} bytes; longer text is fragmented under one sequence number): language, per-language sequence number, hub epoch, send time, source end time, text."],
        ["Reliability", f"Each segment is sent {DEF['repeats']} times {DEF['repeat_gap']:g} s apart (hub defaults); a heartbeat every {N.HB_EVERY:g} s carries the latest sequence number; a node that sees a gap waits {DEF['nack_delay']:g} s, then sends a NACK by unicast to the hub (port {N.REPAIR_PORT}), which answers from {DEF['history_s']:g} s of history; delivery is in order, and a segment still missing after {DEF['give_up']:g} s is skipped."],
        ["Unicast fallback", f"If multicast is unavailable, nodes subscribe every {N.SUB_EVERY:g} s and the hub sends each datagram to each subscriber."],
        ["Node", f"Receiver -> queue -> one loaded voice (streaming: {DEF['stream'][0]}-frame first window, then {'growing to ' if DEF['stream'][2] else ''}{DEF['stream'][1]}-frame windows) -> real-time player with a {DEF['buffer_s']:g} s pre-roll; speaks {1 / DEF['fast_scale']:.2f}x faster when more than {DEF['rate_late_s']:g} s late and skips a segment that would start more than {DEF['max_late_s']:g} s late; control on 127.0.0.1 (UDP JSON), status to a file or a curses screen."],
    ])

    # ---------------------------------------------------------------- 3. metrics
    d.h2("3. Metrics", "metrics")
    d.h3("3.1 Hub per stage - SIMULATED (container, 4 physical PC cores)" + (" and MEASURED (real boards)" if meas_hub else ""))
    rows = []
    for r in sim_hub + meas_hub:
        k = r.get("label", "simulated")
        rows.append([(r["tag"], {"measured": "meas", "simulated": "simc"}.get(k, "")), k, r.get("hub_mem"), f(r["audio_s"], 0), f(r["asr"]["cpu_per_audio_s"], 3), f(r["mt"]["cpu_per_audio_s"], 3),
                     f([r["mt"]["wall_s_per_segment"]["p50"], r["mt"]["wall_s_per_segment"]["p90"]]),
                     f([r["commit_delay_audio_s"]["p50"], r["commit_delay_audio_s"]["p90"]]),
                     f([r["commit_delay_wall_s"]["p50"], r["commit_delay_wall_s"]["p90"]]),
                     f(r["rss_mb"]["hwm"], 0), f(r["cgroup_mb"]["peak"], 0), f(r["process_cores_avg"], 2)])
    d.table(["Run", "Kind", "RAM limit / board", "Audio (s)", "ASR CPU per audio-s", "MT CPU per audio-s", "MT time per segment, 10 languages p50–p90 (s)",
             "Commit delay, audio clock p50–p90 (s)", "Commit delay, wall p50–p90 (s)", "Peak RSS (MB)", "Container peak (MB)",
             "Average cores used"], rows,
            note="CPU per stage = busy time of the cores the stage is pinned to (ASR cores 0,2; MT cores 4,6). The hub is one process; "
                 "its RSS includes all models.")
    if sim_hub:
        r = sim_hub[0]
        d.h3("3.2 Speaker stop -> translated text out, per language - SIMULATED")
        rows = [[LANG_NAME[L], f(v["p50"]), f(v["p90"]), f(v["p99"]), f(v["max"])] for L, v in sorted(r["text_latency_s"].items(), key=lambda kv: LANGS.index(kv[0]))]
        rows.append(["All pairs", f(r["text_latency_all_pairs_s"]["p50"]), f(r["text_latency_all_pairs_s"]["p90"]), f(r["text_latency_all_pairs_s"]["p99"]), f(r["text_latency_all_pairs_s"]["max"])])
        rows.append(["All 10 published", f(r["all10_published_s"]["p50"]), f(r["all10_published_s"]["p90"]), f(r["all10_published_s"]["p99"]), f(r["all10_published_s"]["max"])])
        d.table(["Language", "p50 (s)", "p90 (s)", "p99 (s)", "max (s)"], rows, note=f"Run {r['tag']}; speaker stop = Silero-VAD end of each FLEURS sentence; n = {r['text_latency_all_pairs_s']['n']} sentence-language pairs.")
        d.svg(chart_dots([(LANG_NAME[L], v["p50"], v["p90"], "simulated") for L, v in sorted(r["text_latency_s"].items(), key=lambda kv: LANGS.index(kv[0]))],
                         "Speaker stop -> text out, p50 (dot) to p90 (ring) - simulated", ref=1.0, ref_label="1 s"),
              "Hub text latency per language, simulated on the PC")
    if pj:
        mh = meas_hub[0] if meas_hub else None
        d.h3("3.3 Speaker stop -> text out on a Raspberry Pi 5 - PROJECTED" + (" and MEASURED" if mh else ""))
        rows = [[LANG_NAME[L], f(pj["replay"]["per_lang"][L]["p50"]) if isinstance(pj["replay"]["per_lang"], dict) else "—",
                 f([pj["pi5_low"]["per_lang"][L]["p50"], pj["pi5_high"]["per_lang"][L]["p50"]]),
                 f([pj["pi5_low"]["per_lang"][L]["p90"], pj["pi5_high"]["per_lang"][L]["p90"]])] for L in LANGS if L in pj["pi5_low"]["per_lang"]]
        rows.append(["All pairs", f(pj["replay"]["all_langs_p50"]), f([pj["pi5_low"]["all_langs_p50"], pj["pi5_high"]["all_langs_p50"]]),
                     f([pj["pi5_low"]["all_langs_p90"], pj["pi5_high"]["all_langs_p90"]])])
        rows.append(["All 10 published", f(pj["replay"]["all10_p50"]), f([pj["pi5_low"]["all10_p50"], pj["pi5_high"]["all10_p50"]]),
                     f([pj["pi5_low"]["all10_p90"], pj["pi5_high"]["all10_p90"]])])
        if mh:
            mvals = [mh["text_latency_s"].get(L) for L in LANGS if L in pj["pi5_low"]["per_lang"]] + [mh["text_latency_all_pairs_s"], mh["all10_published_s"]]
            mcol = [(f"{f(v['p50'])} / {f(v['p90'])}" if v else "—", "meas") for v in mvals]
        d.table(["Language", "Replay of the simulated run, p50 (s)", ("Pi 5 p50 (s) PROJECTED", "proj"), ("Pi 5 p90 (s) PROJECTED", "proj")]
                + ([(f"Pi 5 p50 / p90 (s) MEASURED ({mh['tag']}, {mh.get('hub_mem')})", "meas")] if mh else []),
                [[r[0], r[1], (r[2], "proj"), (r[3], "proj")] + ([mcol[i]] if mh else []) for i, r in enumerate(rows)],
                note=f"analysis/project_e2e.py on the simulated hub run: audio-clock commits are kept, the last ASR chunk costs "
                     f"{f(pj['asr_rtf'])} x {pj['chunk_s']} s, and every MT service time is scaled by the Pi/PC ratio {f(pj['r'])} "
                     f"with the FIFO queue re-simulated. Pairs out within 1 s on the Pi 5: {100 * pj['pi5_low']['share_under_1s']:.1f}% (fast end) to {100 * pj['pi5_high']['share_under_1s']:.1f}% (slow end). "
                     f"The replay column reproduces the simulated run (self-check). Not included: Wi-Fi delivery and memory-bus contention.")
    mems = sorted({str(r.get("node_mem")) for r in real_nodes if r.get("node_mem")})
    thr = sorted({r.get("threads") for r in real_nodes if r.get("threads")})
    d.h3(f"3.4 Nodes with real TTS - SIMULATED (container: {', '.join(mems) or '?'} memory limit, {'-'.join(str(t) for t in (thr[0], thr[-1])) if thr else '?'} threads on as many PC cores)")
    rows = []
    for r in real_nodes:
        s = r["segments"]
        rows.append([r["tag"], LANG_NAME.get(r["lang"], r["lang"]), r["voice"], r.get("threads"), f(r["ram_mb"]["boot_rss"], 0),
                     f(r["ram_mb"]["after_voice_rss"], 0), f(r["ram_mb"]["steady_rss_p50"], 0), f(r["ram_mb"]["peak_hwm"], 0),
                     f(r["ram_mb"]["voice_load_s"]),
                     f"{f(r['cpu_pct_by_state'].get('idle'), 1)} / {f(r['cpu_pct_by_state'].get('synth'), 1)}" if r.get("cpu_pct_by_state") else "—",
                     f([r["arrival_to_first_audio_s"]["p50"], r["arrival_to_first_audio_s"]["p90"]]),
                     f([(r.get("speaker_stop_to_audio_s") or {}).get("p50"), (r.get("speaker_stop_to_audio_s") or {}).get("p90")]),
                     f"{s['skipped']}/{s['received']}", s.get("sped_up"), r["underruns"],
                     f([r["backlog_s"]["p50"], r["backlog_s"]["max"]], 1), f(r["cpu_s_per_audio_s"], 3)])
    d.table(["Run", "Language", "Voice", "Threads", "Idle RAM: receiver + UI (MB)", "With voice loaded (MB)", "Steady (MB)", "Peak (MB)",
             "Voice load (s)", "CPU % idle / synthesising", "Text arrival -> first audio p50–p90 (s)", "Speaker stop -> audio p50–p90 (s)",
             "Skipped", "Sped up", "Underruns", "Backlog p50 / max (s)", "CPU s per audio s"], rows,
            note=f"Underruns counted with a {DEF['buffer_s']:g} s pre-roll player. Skips happen when a segment would start more than {DEF['max_late_s']:g} s after it arrived.")
    if REST:
        d.h3("3.5 Rest of the node (receiver, UI, ALSA) - SIMULATED on x86")
        d.table(["Part", "Resident memory (MB)"], [
            ["Python interpreter, bare", f(REST["A_standalone_receiver_ui"]["bare"]["VmRSS"], 1)],
            ["Receiver + curses UI, separate process", f(REST["A_standalone_receiver_ui"]["running"]["VmRSS"], 1)],
            ["Receiver + UI inside the voice process (increment)", f(REST.get("B_increment_mb"), 1)],
            ["aplay (ALSA output, null device)", f(REST["C_alsa_aplay"]["hwm_mb"], 1)]])
    if pc:
        b = pc[0]
        d.h3(f"3.6 Per voice on the PC board stand-in ({b['board']}) - SIMULATED")
        d.p(b.get("note", ""), "note")
        rows = []
        for r in sorted([r for r in b["voice"] if "error" not in r], key=lambda r: (r["voice"], r["threads"], ["short", "medium", "long"].index(r["length"]), r["mode"])):
            rows.append([r["voice"], r["threads"], r["length"], r["mode"], f(r["load_cold_s"]), f(r["load_warm_s"]), f(r["rss_steady_mb"], 0),
                         f(r["rss_peak_synth_mb"], 0), f(r["hwm_mb"], 0), f([r["rtf_p50"], r["rtf_p90"]], 3),
                         f([r["first_audio_p50_s"], r["first_audio_p90_s"]]), f([r["full_audio_p50_s"], r["full_audio_p90_s"]]),
                         f(r["cpu_s_per_audio_s"], 3), f(r["cores_used"]), f"{r['underruns']} ({f(r['underrun_s'])} s)", f(r["max_sentences_per_min"], 1)])
        d.raw('<details><summary>Full per-voice table (' + str(len(rows)) + ' rows)</summary>')
        d.table(["Voice", "Threads", "Length", "Mode", "Load cold (s)", "Load warm (s)", "Steady RSS (MB)", "Peak while synthesising (MB)",
                 "High-water (MB)", "RTF p50–p90", "First audio p50–p90 (s)", "Full audio p50–p90 (s)", "CPU s per audio s", "Cores used",
                 "Underruns, 1 s buffer", "Max sentences / min"], rows,
                note=f"Lengths: short {WORDS('short')}, medium {WORDS('medium')}, long {WORDS('long')} English words (results/boards/bench_texts.json), translated by the shipped MT. "
                     "Modes: whole = one-pass; s32 = 32-frame windows; grow128 = 32, 64, then 128-frame windows (default).")
        d.raw("</details>")
        errs = [r for r in b["voice"] if "error" in r]
        if errs:
            groups = {}
            for r in errs:
                groups.setdefault((err_text([r]), r["length"], r["mode"]), []).append(f"{r['voice']} ({r['threads']}t)")
            ev = ((b.get("sys_after") or {}).get("cgroup") or {}).get("memory_events")
            d.p("Cases that did not finish: " + "; ".join(f"{k[1]} {k[2]}, {k[0]}: {', '.join(v)}" for k, v in groups.items())
                + (f". Container memory.events after the run: {ev}" if ev else
                   ". The container's OOM counter was not recorded in this run (added to the harness since); a SIGKILL with no other "
                   "cause inside a memory-capped container is the out-of-memory killer, as in the memory-cap test (NODE_MEMORY.md)")
                + (f". Reproduced outside the harness: espeak-ng -v my stopped with '{next(x['stderr'] for x in ESPK_CRASH['rows'] if x['returncode'])}' "
                   f"on {ESPK_CRASH['crashed']} of {ESPK_CRASH['total']} Burmese texts (" + ", ".join(f"{x['length']} #{x['index'] + 1}, {x['chars']} characters" for x in ESPK_CRASH['rows'] if x['returncode'])
                   + ") - results/node/espeak_my_crash.json" if ESPK_CRASH.get("crashed") else "") + ".", "note")
        texts = jload(os.path.join(R, "boards", "bench_texts.json"), {})
        ew = texts.get("en_words", {}).get("long", [])
        odd = []
        for L, t in (texts.get("hyp") or {}).items():
            lg = t.get("long", [])
            if len(lg) == 2 and len(ew) == 2 and lg[0] and (len(lg[1]) / len(lg[0])) < 0.65 * (ew[1] / ew[0]):
                odd.append(f"{LANG_NAME.get(L, L)} long sentence 2 is {len(lg[1])} characters against {len(lg[0])} for sentence 1, while the English "
                           f"is {ew[1]} against {ew[0]} words")
        if odd:
            d.p("Caveat on the texts: " + "; ".join(odd) + ". The translation may have dropped a clause, so that language's long-sentence "
                "numbers rest partly on a shorter text (the scorecard uses medium sentences).", "note")
        sv = [(r["voice"], r.get("rtf_p90"), C1) for r in (board_row(b, v) for v in NEURAL_ORDER()) if r]
        d.svg(chart_bars([(v, x, c) for v, x, c in sv], "RTF p90, medium sentences, default streaming, 2 threads - simulated (PC)"),
              "Per-voice real-time factor on the PC stand-in (lower is faster); keep-up limits are in the scorecard")
        if b.get("soak"):
            sk = b["soak"]
            d.h3("3.7 Sustained load (thermal soak) - " + b["kind"].upper())
            d.p(f"{sk['voice']}, {sk['threads']} threads, {f(sk['duration_s'], 0)} s, {sk['sentences']} sentences: RTF p50 {f(sk['rtf_p50'], 3)}, "
                f"first 10% {f(sk['rtf_first10pct_p50'], 3)}, last 10% {f(sk['rtf_last10pct_p50'], 3)} (drift x{f(sk['rtf_drift'], 3)}). "
                f"Temperature sensors: {'none readable in this environment' if not any(x.get('temps_c') for x in sk['log']) else 'logged'}.")
            step = max(1, len(sk["log"]) // 120)
            d.svg(chart_lines([("RTF", [(round(x["t"] / 60, 1), x["rtf"]) for x in sk["log"][::step]], C1)],
                              "RTF over the soak - " + b["kind"], "minutes", "RTF"), "RTF during the sustained-load run")
    nb = [b for b in BOARDS if b.get("node")]
    if nb:
        d.h3("3.8 Trace-driven node runs on the boards (real voice, hub traffic replayed from the simulated run)")
        rows = []
        for b in nb:
            for r in b["node"]:
                s_ = r["segments"]
                rows.append([(b["board"], kcls(b)), b["kind"], LANG_NAME.get(r["lang"], r["lang"]), r["voice"], r.get("threads"),
                             f(r["ram_mb"]["steady_rss_p50"], 0), f(r["ram_mb"]["peak_hwm"], 0), f(r["synth_rtf"]["p50"], 3), f(r["synth_rtf"]["p90"], 3),
                             f([r["arrival_to_first_chunk_s"]["p50"], r["arrival_to_first_chunk_s"]["p90"]]),
                             f([r["arrival_to_first_audio_s"]["p50"], r["arrival_to_first_audio_s"]["p90"]]),
                             f"{s_['skipped']}/{s_['received']}", s_.get("sped_up"), r["underruns"], f([r["backlog_s"]["p50"], r["backlog_s"]["max"]], 1),
                             f(r["cpu_s_per_audio_s"], 3)])
        d.table(["Board", "Kind", "Language", "Voice", "Threads", "Steady RSS (MB)", "Peak RSS (MB)", "Synthesis RTF p50", "Synthesis RTF p90",
                 "Arrival -> first chunk ready p50–p90 (s)", "Arrival -> audio starts p50–p90 (s)", "Skipped", "Sped up", "Underruns",
                 "Backlog p50 / max (s)", "CPU s per audio s"], rows,
                note=f"sim/node.py --trace: the translated segments of the simulated hub run arrive at their recorded times; the node speaks them "
                     f"with its real voice. Audio start includes waiting behind earlier speech. RSS is the process high-water mark; the container's "
                     f"memory.peak also counts page cache and is not shown. Projected boards have no node run.")
    if net_scale:
        ns = [r["n_nodes"] for r in net_scale]
        d.h3(f"3.9 Scale: {min(ns)}-{max(ns)} nodes, multicast vs unicast - SIMULATED (replayed hub, mock TTS)")
        rows = []
        for r in sorted(net_scale, key=lambda r: (r["mode"], r["n_nodes"])):
            h = r["hub"]
            dl = [v["delivery_delay_s"] for v in r["per_node"].values() if v.get("delivery_delay_s")]
            rows.append([r["mode"], r["n_nodes"], (h["net_stats"] or {}).get("dgrams"), f(h["process_cpu_pct"], 2), f(sum((h["net_thread_cpu_s"] or {}).values()), 2),
                         h["send_backlog_max"], r["delivered"], r["lost"], r["dups"],
                         f(pct([x["p50"] for x in dl], .5) * 1000 if dl else None, 2), f(max(x["p99"] for x in dl) * 1000 if dl else None, 2),
                         f"{r['skipped']}/{r['skipped'] + r['spoken']}"])
        d.table(["Mode", "Nodes", "Hub datagrams sent", "Hub process CPU %", "Hub network threads CPU (s)", "Send queue max",
                 "Delivered", "Lost", "Duplicates dropped", "First-copy delay p50 (ms)", "Worst node p99 (ms)", "Skipped (speech too long)"], rows,
                note=f"Replay of {net_scale[0].get('replay_dur_s')} s of the simulated hub run; hub container 1 CPU. Delays are container bridge delays "
                     f"(no Wi-Fi). Multicast sends each datagram once whatever the node count; unicast sends one copy per subscriber.")
        series = []
        for mode, col in (("mcast", C1), ("ucast", C2)):
            series.append((mode, [(r["n_nodes"], (r["hub"]["net_stats"] or {}).get("dgrams")) for r in sorted(net_scale, key=lambda r: r["n_nodes"]) if r["mode"] == mode], col))
        d.svg(chart_lines(series, "Datagrams the hub sends vs number of nodes - simulated", "nodes", "datagrams"), "Hub transmissions vs node count")
    if net_fault:
        nn = sorted({r["n_nodes"] for r in net_fault})
        d.h3(f"3.10 Network faults - SIMULATED ({', '.join(map(str, nn))} nodes, tc netem on the hub, iptables loss per node)")
        rows = []
        for r in net_fault:
            tot = r["delivered"] + r["lost"]
            rl = [v["repair_latency_s"] for v in r["per_node"].values() if v.get("repair_latency_s") and v["repair_latency_s"]["n"]]
            dl = [v["delivery_delay_s"] for v in r["per_node"].values() if v.get("delivery_delay_s") and v["delivery_delay_s"]["n"]]
            rows.append([r["tag"][4:], r.get("hub_netem") or "—", f(r.get("node_loss"), 2), r.get("repeats"), "on" if r.get("nack") else "off", r["mode"],
                         r.get("gaps"), r["nacks_sent"], r["repaired"], r.get("late_fill"), r["lost"], f(100 * r["lost"] / max(1, tot), 2), r["dups"],
                         f(pct([x["p50"] for x in rl], .5)), f(max((x["p90"] for x in rl), default=None)), f(max((x["max"] for x in rl), default=None)),
                         f(pct([x["p50"] for x in dl], .5) * 1000 if dl else None, 1), f(max(x["p99"] for x in dl) * 1000 if dl else None, 1)])
        d.table(["Setting", "Hub netem", "Per-node loss", "Repeats", "NACK", "Mode", "Gaps seen", "NACKs sent", "Repaired by NACK",
                 "Filled by a later copy", "Lost", "Lost %", "Duplicates", "Repair latency p50 (s)", "Repair p90, worst node (s)",
                 "Repair max (s)", "Delivery p50 (ms)", "Delivery p99, worst node (ms)"], rows,
                note="'Lost' = a segment a node never received within the 2 s give-up time (it was skipped). Gaps include heartbeat-detected tails.")
        d.svg(chart_bars([(r["tag"][4:], 100 * r["lost"] / max(1, r["delivered"] + r["lost"]), C2 if not r.get("nack") and r.get("repeats") == 1 else C1)
                          for r in net_fault], "Segments lost after the reliability layer (%) - simulated", "%"),
              "Residual loss per network setting")

    # ---------------------------------------------------------------- 4. boards
    d.h2("4. Boards", "boards")
    d.h3("4.1 Scorecard: one row per voice, one column per board")
    d.p(f"Cell = RTF p90 for medium sentences ({WORDS('medium')} English words; hub segments are at most {DEF['hub'].get('seg_max_words')}), default streaming, the board's largest "
        "tested thread count up to 2 / first audio p50 / peak RSS while synthesising, and pass/fail against the keep-up RTF the "
        "language needs (1 / (speech-length ratio x speaking share), from doc_facts.json). Projected cells are ranges, shaded and "
        "marked (P); a projected cell passes only if its slow end passes.", "note")
    head = ["Voice", "Language", "Needed RTF"] + [(f"{b['board']} ({b['kind']})", kcls(b)) for b in BOARDS]
    rows = []
    for v in NEURAL_ORDER() + ESPEAK_ORDER():
        L = VOICE_LANG(v)
        row = [v, LANG_NAME.get(L, L), f(NEED.get(L), 2)]
        for b in BOARDS:
            er = err_rows(b, v)
            if er:
                src = "" if b["kind"] != "projected" else " in the PC run it is scaled from"
                t = f"✘ {err_text(er)}{src}" + (" (P)" if b["kind"] == "projected" else "")
                row.append((t, kcls(b), f'<span class="v bad">{html.escape(t)}</span>'))
                continue
            r = board_row(b, v)
            if not r:
                row.append(("not run", "na " + kcls(b)))
                continue
            vt, vc = verdict(r.get("rtf_p90"), NEED[L])
            mark = " (P)" if b["kind"] == "projected" else ""
            nums = f"{f(r.get('rtf_p90'), 3)} / {f(r.get('first_audio_p50_s'))} s / {f(r.get('rss_peak_synth_mb'), 0)} MB"
            row.append((f"{nums}  {vt}{mark}", kcls(b), f'{html.escape(nums)}<br><span class="v {vc}">{html.escape(vt)}</span>{html.escape(mark)}'))
        rows.append(row)
    d.table(head, rows, cls="score", note="Memory in projected columns is the x86 PC value (arm64 not measured). Keep-up RTF is the "
            "fraction of real time a node may spend synthesising so it can speak a language's longer translated speech without falling "
            "behind; " + ", ".join(NO_RATIO) + f" have no measured ratio and use {FACTS.get('speech_expansion', {}).get('default_ratio')}.")
    d.h3("4.2 Decision sheet")
    rows = []
    for b in BOARDS:
        okL, midL, badL, fb = [], [], [], []
        peak = 0
        for L in LANGS:
            res = lang_status(b, L)
            if not res:
                continue
            v, st, r = res[0]
            peak = max(peak, r.get("rss_peak_synth_mb") or 0)
            {"ok": okL, "mid": midL, "bad": badL}.get(st, []).append(LANG_NAME[L])
            if st != "ok":
                alt = [x for x in res[1:] if x[1] == "ok"]
                if alt:
                    fb.append(f"{LANG_NAME[L]} -> {alt[0][0]}")
                else:
                    why = [f"{x[0]} {x[2]['crashed']}" for x in res[1:] if "crashed" in x[2]]
                    why += [f"{x[0]} too slow" for x in res[1:] if x[1] != "ok" and "crashed" not in x[2]]
                    if not any(str(v).startswith("espeak:") for v in FALLBACK.get(L, [])):
                        why.append("eSpeak NG has no voice for it")
                    fb.append(f"{LANG_NAME[L]}: none ({', '.join(why)})")
        bud = ram_budget(b)
        margin = (bud - peak - REST_MB) if bud and peak else None
        todo = {"projected": "everything: voice speed, memory on arm64, thermals, audio output, Wi-Fi",
                "simulated": "arm64 speed and memory, thermals, audio output, Wi-Fi (container on the PC)",
                "measured": ", ".join(x for x, ok in (("node run", b.get("node")), ("thermal soak", b.get("soak")),
                                                      ("temperatures", (b.get("sys_before") or {}).get("temps_c"))) if not ok) or "-"}[b["kind"]]
        rows.append([(b["board"], kcls(b)), b["kind"], ", ".join(okL) or "—", ", ".join(midL) or "—", ", ".join(badL) or "—",
                     "; ".join(fb) or "—", f(bud, 0) if bud else "—", f(peak, 0), f(margin, 0) if margin is not None else "—", todo])
    d.table(["Board", "Kind", "Pass (primary voice)", "Uncertain", "Fail", "Passing fallback for a failing language", "Node RAM budget (MB)",
             "Peak voice RSS, medium (MB)", "Margin after voice + receiver/UI/ALSA (MB)", "Still needs a real measurement"], rows,
            note=f"Receiver + UI + ALSA = {REST_MB} MB (section 3.5). Budgets: projected boards use the stated RAM after OS overhead; "
                 f"containers use their memory limit; measured boards use MemAvailable at the start of the run.")
    d.h3("4.3 Which boards, and why")
    fa, fp = FACTS.get("cubie_a7z", {}), FACTS.get("pi5", {})
    d.table(["Role", "Board", "Status", "Why (data)"], [
        ["Hub", "Raspberry Pi 5, 4 GB or more", "planned",
         f"Peak simulated hub memory {f(st1['rss_mb']['hwm'], 0) if st1 else '—'} MB rules out 2 GB; projected text latency "
         f"{f(pj['pi5_low']['all_langs_p50']) if pj else '—'}–{f(pj['pi5_high']['all_langs_p50']) if pj else '—'} s p50. CPU {fp.get('cores')}; "
         f"needs a {fp.get('supply')} supply."],
        ["Node", f"Radxa Cubie A7Z 1 GB ({fa.get('soc')})", "planned (tentative)",
         f"{fa.get('big_cores')}x {fa.get('big_core')} for the voice; projected scorecard above; {fa.get('audio')}; measured "
         f"{fa.get('power_measured_w', {}).get('full_cpu')} W at full CPU against a '{fa.get('power_rating')}' rating; {fa.get('availability')}."],
        ["Node", "Raspberry Pi Zero 2 W", "ruled out", f"{FACTS.get('pi_zero2w', {}).get('cores')}, {FACTS.get('pi_zero2w', {}).get('ram_mb')} MB: "
         "too slow for neural voices (projected column above)."],
        ["Hub", "NVIDIA Jetson Orin class", "ruled out", f"{FACTS.get('jetson', {}).get('ruled_out_because')}; its projected text floor "
         f"was {FACTS.get('jetson', {}).get('floor_p50_s')} s p50 (HISTORY.md)."],
        ["Node backup", "Radxa Zero 3W", "backup", f"{FACTS.get('radxa_zero3w', {}).get('cores')}; specs {FACTS.get('radxa_zero3w', {}).get('kind')}; projection is rough."],
        ["Reference", "Raspberry Pi 5 2 GB", "reference node", "Same CPU as the hub; the projected Pi 5 column doubles as a node reference."],
        ["Later", "Raspberry Pi CM5", "later", "Same SoC as the Pi 5, for a custom carrier board."],
        ["Undecided", "-", "open", "Node RAM size (1 vs 2 GB), A733 audio path, external access point, hub battery."],
    ])

    # ---------------------------------------------------------------- 5. BOM
    d.h2("5. Additional components for the portable system", "bom")
    ap = FACTS.get("ap_clients", {})
    d.table(["Component", "For", "Status", "Notes (prices not quoted: unverified)"], [
        ["Hub supply", "Pi 5", "undecided", f"Pi 5 needs {fp.get('supply')}; measured {f(fp.get('power_w', {}).get('inference'), 1)} W during inference (research)."],
        ["Battery + charger + protection (hub)", "hub", "undecided", "Capacity depends on the hub's measured power on battery: not measured."],
        ["Battery + charger + protection (node)", "node", "undecided", f"A7Z measured {fa.get('power_measured_w', {}).get('idle_headless')}-{fa.get('power_measured_w', {}).get('full_cpu')} W (research)."],
        ["5 V converters", "hub, node", "undecided", f"A7Z rated '{fa.get('power_rating')}' but measured {fa.get('power_measured_w', {}).get('full_cpu')} W at full CPU "
         f"(= {fa.get('power_measured_w', {}).get('full_cpu', 0) / 5:.2f} A at 5 V, above that rating): size the node converter above that, plus the DAC; exact rating undecided."],
        ["Microphone input", "hub", "undecided", "USB microphone (s2st.hub --input alsa); gain matters for ASR (HISTORY.md caveats)."],
        ["External 2.4 GHz access point + antenna", "hub", "undecided", f"Onboard Pi 5 radio: about {ap.get('pi5_default_fw')} clients (stock firmware), "
         f"{ap.get('pi5_minimal_fw')} (minimal firmware); no multicast-to-unicast in its driver."],
        ["I2S DAC or USB DAC", "node", "undecided", "A7Z has no audio jack; its I2S0 pins have no documented overlay (unverified in software)."],
        ["Earphones", "node", "undecided", "Wired; Bluetooth later shares the node radio."],
        ["Display", "node", "built separately", "Behind the node status interface (sim/node.py NodeUI)."],
        ["Buttons", "node", "built separately", "Behind the node control port (language, volume)."],
        ["Cases and cooling", "hub, node", "undecided", f"Pi 5 throttles between {fp.get('throttle_c', ['?', '?'])[0]} and {fp.get('throttle_c', ['?', '?'])[1]} °C; the A7Z has a fan header (research)."],
        ["Storage", "hub, node", "undecided", "Node holds one or all voice packs: " + f(sum(fl.get('size', 0) for v in MANIFEST.get('voices', {}).values() for n, fl in v.get('files', {}).items() if n.endswith('.onnx')) / 1e6, 0) + " MB of Piper voice files in tts/MANIFEST.json (MMS files not sized there)."],
    ])

    # ---------------------------------------------------------------- 6. risks
    d.h2("6. Risks and open questions", "risks")
    wm = FACTS.get("wifi_multicast", {})
    lost20 = nf.get("net_loss20")
    d.ul([f"Wi-Fi multicast loss: {wm.get('loss_note')} (RFC 9119). The simulation shows the reliability layer recovering random loss"
          + (f" (20% per-node loss -> {lost20['lost']} of {lost20['delivered'] + lost20['lost']} segments lost)" if lost20 else "")
          + "; real radios, power save and DTIM buffering (worst " + f(wm.get('dtim_worst_ms'), 1) + " ms with hostapd defaults) still need a field test.",
          f"Access-point client limit: about {ap.get('pi5_default_fw')} clients on the Pi 5 radio with stock firmware ({ap.get('pi5_minimal_fw')} with the minimal one) - an external AP is likely needed beyond that.",
          "A733 software maturity: Radxa images ship a 5.15 BSP kernel (Armbian 6.6 vendor kernel exists); no documented I2S overlay; ONNX Runtime thread placement on its 2+6 cores is unmeasured.",
          "Voice quality and weight: Dzongkha, Malay and Burmese use MMS (heavy, non-commercial); the lighter-voice plan is in VOICE_PLAN.md (Burmese fine-tune first, Malay after data rights, Dzongkha needs data).",
          "Speech length: translated speech is longer than the source in several languages; nodes skip segments even with instant synthesis (section 3.4).",
          f"Hub RAM: the simulated hub peaks near {f(st1['rss_mb']['hwm'], 0) if st1 else '—'} MB"
          + (f", the measured Pi 5 hub at {f(meas_hub[0]['rss_mb']['hwm'], 0)} MB" if meas_hub else "")
          + " - a 2 GB Pi 5 is out; 4 GB leaves headroom" + ("." if meas_hub else "; arm64 memory unmeasured."),
          (lambda mon: (f"Thermal limits: the Pi 5 hub without a cooler went from {f(mon['t0'], 1)} to {f(mon['t_max'], 1)} °C in a "
                        f"{f(mon['minutes'], 0)}-minute run ({'no throttling' if not mon['bad'] else 'throttled'}; the soft limit starts at 80 °C) and was "
                        "still warming: longer sessions need a cooler. No node board has run the 30-minute soak yet.")
           if mon else "Thermal limits: no real board has run the 30-minute soak yet; the container has no temperature sensors.")(
              board_monitor(meas_hub[0]["tag"]) if meas_hub else None)]
         + ([f"eSpeak NG Burmese crashes: {ESPK_CRASH['crashed']} of {ESPK_CRASH['total']} benchmark sentences aborted with a buffer-overflow check "
             "(x86 container). Burmese has no working light fallback until this is fixed or avoided (for example by splitting text), "
             "or until the Burmese Piper voice in VOICE_PLAN.md exists."] if ESPK_CRASH.get("crashed") else []))

    # ---------------------------------------------------------------- 7. licences
    d.h2("7. Licence notes", "licences")
    lic = FACTS.get("licences", {})
    d.table(["Component", "Licence", "What it means here", "Source"], [
        [lic["nllb"]["model"], lic["nllb"]["licence"], "Non-commercial: internal institute use only; get written approval; attribution required.", lic["nllb"]["source"]],
        [lic["mms"]["model"], lic["mms"]["licence"], "Non-commercial, as above.", lic["mms"]["source"]],
        [lic["nemotron"]["model"], lic["nemotron"]["licence"], "Read the licence terms before distribution.", lic["nemotron"]["source"]],
        [lic["piper"]["model"], lic["piper"]["licence"], "Obligations on distribution (source offer for GPL code shipped on devices).", lic["piper"]["source"]],
        [lic["espeak"]["model"], lic["espeak"]["licence"], "Obligations on distribution, as above.", lic["espeak"]["source"]],
    ])
    rows = []
    for vid, v in MANIFEST.get("voices", {}).items():
        if "int8" in vid:
            continue
        rows.append([vid, v.get("lang"), v.get("license") or v.get("licence") or "see MANIFEST"])
    d.table(["Voice", "Language", "Licence (tts/MANIFEST.json)"], rows)

    # ---------------------------------------------------------------- 8. next
    d.h2("8. What to measure next on real boards (in order)", "next")
    d.ol(["<b>One Cubie A7Z, per-voice and node tests</b> (replaces every projected node cell): "
          "<code>bash bench/board_bench.sh cubie-a7z-1gb --cpus 6,7 --threads 1 2</code> (check which CPU numbers are the A76 cores with <code>lscpu</code> first).",
          (lambda mon: f"<b>Pi 5 hub, real time</b>: done {mon['date'] if mon else ''} on {meas_hub[0].get('hub_mem')} (MEASURED rows in sections 1, 3.1 and 3.3; "
           "every step in PI_README.md). Still to do: repeat with the official 27 W supply and a cooler, run longer than "
           f"{f(mon['minutes'], 0) if mon else '?'} minutes for thermals, and run from a USB microphone.")(board_monitor(meas_hub[0]["tag"]))
          if meas_hub else
          "<b>Pi 5 hub, real time</b> (same models under /data as in the simulation): <code>mkdir -p results/sim/pi5_hub && python -m s2st.hub "
          "--input wav:/data/eval/streams/fleurs80/stream.wav --config sim/hub_pi5_board.json --log results/sim/pi5_hub/hub.events.jsonl</code> (the simulation's hub settings, pinned to the Pi's cores 0-1 and 2-3), then "
          "<code>python sim/analyze_run.py results/sim/pi5_hub --config '{\"label\":\"measured\",\"hub_mem\":\"pi5-8gb\"}'</code>; "
          "the row appears in section 3.1 and the summary as MEASURED, next to the projected Pi 5 latency in section 3.3.",
          f"<b>eSpeak NG Burmese on the node board</b>: run <code>espeak-ng -v my</code> on the {ESPK_CRASH.get('total', 'all')} Burmese texts in results/boards/bench_texts.json "
          "(the board benchmark does this as part of <code>--parts voice</code>); if it still aborts, try a newer eSpeak NG build or splitting at punctuation.",
          "<b>Wi-Fi multicast with real nodes</b>: hub on the Pi 5 access point, 3+ nodes running <code>python sim/node.py --lang swh_Latn --log node.jsonl</code>; compare loss, repairs and delay with section 3.10.",
          f"<b>Access-point client count</b>: join {ap.get('pi5_default_fw', 0) + 1}, then {ap.get('pi5_minimal_fw', 0) + 1} stations to the Pi 5 AP (stock vs minimal firmware), one past each reported limit.",
          "<b>Audio output on the A7Z</b>: an I2S DAC overlay or a USB DAC; <code>python sim/node.py ... --audio aplay</code> with <code>APLAY_DEVICE</code> set.",
          "<b>30-minute thermal soak on each board</b>: included in board_bench.sh (<code>--parts soak</code>), with and without the case.",
          "<b>Pi 5 as a node reference</b>: <code>bash bench/board_bench.sh pi5-8gb --threads 1 2 4</code>."])
    return d


def VOICE_LANG(v):
    from s2st.tts import VOICES
    return VOICES[v]["lang"]


def NEURAL_ORDER():
    return [PRIMARY[L] for L in LANGS] + ["mms:dzo-int8dec", "mms:zlm-int8dec", "mms:mya-int8dec"]


def ESPEAK_ORDER():
    return ["espeak:ne", "espeak:ur", "espeak:af", "espeak:sw", "espeak:fr-fr", "espeak:ms", "espeak:my", "espeak:si", "espeak:vi"]


ARCH_SVG = """<svg viewBox="0 0 900 300" role="img" aria-label="Hub and node architecture">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--ink2)"/></marker></defs>
<rect x="10" y="20" width="430" height="260" rx="10" class="box"/><text x="22" y="42" class="ct">Hub (Raspberry Pi 5) - text only</text>
<rect x="25" y="60" width="90" height="44" rx="6" class="bx2"/><text x="70" y="86" class="lab" text-anchor="middle">Mic in</text>
<rect x="135" y="60" width="110" height="44" rx="6" class="bx2"/><text x="190" y="80" class="lab" text-anchor="middle">Streaming</text><text x="190" y="96" class="lab" text-anchor="middle">ASR</text>
<rect x="265" y="60" width="160" height="44" rx="6" class="bx2"/><text x="345" y="86" class="lab" text-anchor="middle">Segmenter (clauses)</text>
<rect x="135" y="130" width="290" height="44" rx="6" class="bx2"/><text x="280" y="156" class="lab" text-anchor="middle">NLLB: 10 languages in one batch</text>
<rect x="25" y="200" width="400" height="60" rx="6" class="bx2"/><text x="225" y="222" class="lab" text-anchor="middle">Publisher: seq numbers, repeats, heartbeats,</text><text x="225" y="240" class="lab" text-anchor="middle">language map on the control group, NACK repair</text>
<line x1="115" y1="82" x2="133" y2="82" class="arw"/><line x1="245" y1="82" x2="263" y2="82" class="arw"/><line x1="345" y1="104" x2="345" y2="128" class="arw"/><line x1="280" y1="174" x2="280" y2="198" class="arw"/>
<rect x="470" y="20" width="420" height="260" rx="10" class="box"/><text x="482" y="42" class="ct">Nodes (Cubie A7Z) - one language each</text>
<text x="482" y="70" class="ax">2.4 GHz Wi-Fi: one multicast group per language</text>
<rect x="485" y="85" width="120" height="44" rx="6" class="bx2"/><text x="545" y="111" class="lab" text-anchor="middle">Receiver</text>
<rect x="625" y="85" width="120" height="44" rx="6" class="bx2"/><text x="685" y="105" class="lab" text-anchor="middle">One voice</text><text x="685" y="121" class="lab" text-anchor="middle">(streaming TTS)</text>
<rect x="765" y="85" width="110" height="44" rx="6" class="bx2"/><text x="820" y="105" class="lab" text-anchor="middle">Player</text><text x="820" y="121" class="lab" text-anchor="middle">-> DAC</text>
<line x1="605" y1="107" x2="623" y2="107" class="arw"/><line x1="745" y1="107" x2="763" y2="107" class="arw"/>
<rect x="485" y="160" width="390" height="40" rx="6" class="bx3"/><text x="680" y="185" class="lab" text-anchor="middle">Control port (language, volume) and status for display/buttons</text>
<line x1="425" y1="225" x2="483" y2="107" class="arw"/>
<line x1="485" y1="135" x2="427" y2="245" class="arw" stroke-dasharray="4 3"/>
<line x1="490" y1="228" x2="530" y2="228" class="arw"/><text x="540" y="232" class="ax">text segments by multicast (one group per language)</text>
<line x1="490" y1="256" x2="530" y2="256" class="arw" stroke-dasharray="4 3"/><text x="540" y="260" class="ax">NACK to the hub by unicast; repair copy back</text>
</svg>"""

CSS = """:root{--surf:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e6e6e6;--s1:#257de0;--s2:#f47230;--s3:#00b894;
--ok:#0aac23;--bad:#dc3c3d;--mid:#fbb315;--proj:#fdf0e8;--meas:#e6f7f2;--simc:#eef4fc}
@media (prefers-color-scheme: dark){:root{--surf:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888;
--proj:#3a2a20;--meas:#183028;--simc:#1c2838}}
body{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);background:var(--surf);max-width:1180px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.6rem}h2{margin-top:2.2rem;border-bottom:1px solid var(--grid);padding-bottom:.2rem}h3{margin-top:1.6rem}
.lede{color:var(--ink2)}.note{color:var(--ink2);font-size:.88rem}
.tw{overflow-x:auto;margin:.6rem 0}table{border-collapse:collapse;font-size:.82rem}th,td{border:1px solid var(--grid);padding:4px 7px;text-align:left;vertical-align:top}
th{background:var(--grid)}td.proj,th.proj{background:var(--proj)}td.meas,th.meas{background:var(--meas)}td.simc,th.simc{background:var(--simc)}
.v{font-weight:600}.v.ok{color:var(--ok)}.v.bad{color:var(--bad)}.v.mid{color:#b07800}td.na{color:var(--ink2)}
@media (prefers-color-scheme: dark){.v.mid{color:var(--mid)}}
figure{margin:1rem 0}figure svg{max-width:820px}figcaption{color:var(--ink2);font-size:.85rem}svg{max-width:100%;height:auto;font-family:inherit}
.ct{font-size:13px;font-weight:600;fill:var(--ink)}.ax{font-size:11px;fill:var(--ink2)}.lab{font-size:12px;fill:var(--ink)}
.grid{stroke:var(--grid);stroke-width:1}.ref{stroke:var(--ink2);stroke-dasharray:4 3}
.box{fill:none;stroke:var(--ink2)}.bx2{fill:var(--simc);stroke:var(--s1)}.bx3{fill:var(--meas);stroke:var(--s3)}.arw{stroke:var(--ink2);stroke-width:1.5;marker-end:url(#ar)}
code{font-size:.85rem}details{margin:.6rem 0}.legend span{display:inline-block;padding:2px 8px;margin-right:6px;border-radius:3px;font-size:.85rem}"""


def main():
    d = build()
    legend = ('<p class="legend"><span style="background:var(--simc)">simulated (PC container)</span>'
              '<span style="background:var(--meas)">measured (real hardware)</span>'
              '<span style="background:var(--proj)">projected (P) - scaled from the PC</span></p>')
    body = "\n".join(d.h[:2]) + legend + "\n".join(d.h[2:])
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Hub-and-node simulation report</title><style>{CSS}</style></head><body>{body}</body></html>')
    open(os.path.join(PROJECT, "SIM_REPORT.html"), "w", encoding="utf-8").write(page)
    open(os.path.join(PROJECT, "SIM_REPORT.md"), "w", encoding="utf-8").write(
        "\n".join(d.m) + "\n\n*Generated by bench/build_report.py from the data files; colours, shading and charts are in SIM_REPORT.html.*\n")
    print("wrote SIM_REPORT.html and SIM_REPORT.md;", len(BOARDS), "board files")


if __name__ == "__main__":
    main()
