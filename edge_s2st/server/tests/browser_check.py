"""Headless-browser check of the web app (Playwright + Chromium). Functional only, no timing claims.

Runs against a running demo server, e.g. in the official Playwright image sharing the server
container's network namespace (127.0.0.1 is a secure context, which the speaker page needs):
  docker run --rm --network container:es2-server-demo -v <edge_s2st>:/work -w /work \
      mcr.microsoft.com/playwright/python:v1.66.0-noble \
      python server/tests/browser_check.py --url http://127.0.0.1:8080 --out results/server/browser
The server should be server.demo_publisher with --speak-loopback --speaker-code 424242 for the
speaker-page check.

Checks
  * listener page for every channel: no JS errors, captions update, audio frames are decoded and
    scheduled (Opus through the vendored WASM decoder by default), the AudioContext runs, the
    bundled font of the script is loaded; one screenshot per language
  * codec fallbacks: mu-law when the Opus decoder cannot load, PCM via ?codec=pcm
  * language picker (11 buttons, choosing one connects), status page renders 11 channel rows
  * speaker page: fake microphone -> AudioWorklet -> /ws/speak -> loopback -> an English
    listener receives the audio
"""
import argparse
import json
import os
import sys
import time

from playwright.sync_api import sync_playwright

ARGS = ["--autoplay-policy=no-user-gesture-required", "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream"]
FONT = {"npi_Deva": "Noto Sans Devanagari", "dzo_Tibt": "Noto Serif Tibetan", "urd_Arab": "Noto Nastaliq Urdu",
        "mya_Mymr": "Noto Sans Myanmar", "sin_Sinh": "Noto Sans Sinhala"}
ALL = ["en", "npi_Deva", "dzo_Tibt", "urd_Arab", "afr_Latn", "swh_Latn", "fra_Latn", "zsm_Latn",
       "mya_Mymr", "sin_Sinh", "vie_Latn"]


def new_page(browser, errors):
    ctx = browser.new_context(viewport={"width": 412, "height": 860}, device_scale_factor=2)
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    return ctx, page


def counters(page):
    return page.evaluate("JSON.parse(JSON.stringify(window.S2ST))")


def listener(browser, url, lang, query="", block_opus=False, need_audio=True, secs=40, shot=None):
    errors = []
    ctx, page = new_page(browser, errors)
    if block_opus:
        page.route("**/opus-decoder.min.js", lambda r: r.abort())
    page.goto(f"{url}/?lang={lang}{query}")
    page.wait_for_selector("#startBtn", state="visible", timeout=15000)
    page.click("#startBtn")
    t_end = time.time() + secs
    s = counters(page)
    while time.time() < t_end:
        s = counters(page)
        if s["finals"] >= 2 and (not need_audio or s["scheduled"] >= 5):
            break
        time.sleep(0.5)
    time.sleep(0.5)
    s = counters(page)
    loaded = page.evaluate("Array.from(document.fonts).filter(f => f.status === 'loaded')"
                           ".map(f => f.family.replace(/\"/g, ''))")
    caption = page.inner_text("#captions")[:160]
    if shot:
        page.screenshot(path=shot)
    ctx.close()
    if block_opus:     # the browser logs the deliberately blocked script; that is expected here
        errors = [e for e in errors if "Failed to load resource" not in e]
    fam = FONT.get(lang)
    res = {"lang": lang, "query": query, "codec": s["codec"], "opus": s["opus"], "ctx": s["ctxState"],
           "finals": s["finals"], "partials": s["partials"], "fseq_gaps": s["fseqGaps"],
           "frames": s["frames"], "scheduled": s["scheduled"], "seq_gaps": s["seqGaps"],
           "decode_errors": s["decodeErrors"], "underruns": s["underruns"],
           "font_loaded": (fam in loaded) if fam else None, "caption_sample": caption,
           "js_errors": errors + s["errors"]}
    ok = (not res["js_errors"] and res["finals"] >= 1 and res["fseq_gaps"] == 0 and res["decode_errors"] == 0
          and (res["font_loaded"] is not False))
    if need_audio:
        ok = ok and res["frames"] > 0 and res["scheduled"] > 0 and res["ctx"] == "running" and res["seq_gaps"] == 0
    res["ok"] = bool(ok)
    return res


def picker(browser, url):
    errors = []
    ctx, page = new_page(browser, errors)
    page.goto(url + "/")
    page.wait_for_selector("#picker:not(.hidden) #grid button", timeout=15000)
    n = page.locator("#grid button").count()
    page.locator("#grid button", has_text="Dzongkha").click()
    page.wait_for_selector("#picker.hidden", state="attached", timeout=5000)
    t_end = time.time() + 20
    while time.time() < t_end and counters(page)["hellos"] < 1:
        time.sleep(0.3)
    res = {"buttons": n, "native_label": page.inner_text("#langNative"), "hellos": counters(page)["hellos"],
           "js_errors": errors}
    ctx.close()
    res["ok"] = n == 11 and res["native_label"] == "རྫོང་ཁ" and res["hellos"] >= 1 and not errors
    return res


def status_page(browser, url, shot):
    errors = []
    ctx, page = new_page(browser, errors)
    page.set_viewport_size({"width": 1200, "height": 1000})
    page.goto(url + "/status")
    page.wait_for_selector("#channels tbody tr", timeout=15000)
    time.sleep(1.5)
    rows = page.locator("#channels tbody tr").count()
    page.screenshot(path=shot, full_page=True)
    ctx.close()
    return {"rows": rows, "js_errors": errors, "ok": rows == 11 and not errors}


def speaker(browser, url, code):
    errors = []
    ctx, page = new_page(browser, errors)
    lctx, lpage = new_page(browser, errors)
    lpage.goto(f"{url}/?lang=en&codec=pcm")                     # hears the loopback on 'en'
    lpage.wait_for_selector("#startBtn", state="visible", timeout=15000)
    lpage.click("#startBtn")
    time.sleep(1.0)
    before = counters(lpage)["frames"]
    page.goto(url + "/speak")
    page.fill("#code", code)
    page.click("#startBtn")
    page.wait_for_function("document.getElementById('status').textContent.indexOf('LIVE') === 0", timeout=15000)
    time.sleep(4.0)
    status = page.inner_text("#status")
    page.click("#stopBtn")
    time.sleep(1.5)
    after = counters(lpage)
    ctx.close()
    lctx.close()
    res = {"speak_status": status, "en_frames_before": before, "en_frames_after": after["frames"],
           "en_scheduled": after["scheduled"], "js_errors": errors}
    res["ok"] = status.startswith("LIVE") and after["frames"] - before >= 10 and not errors
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default="results/server/browser")
    ap.add_argument("--langs", default=",".join(ALL))
    ap.add_argument("--speaker-code", default="424242")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {"tool": "server/tests/browser_check.py", "cases": []}
    with sync_playwright() as p:
        browser = p.chromium.launch(args=ARGS)
        report["browser"] = browser.version
        for lang in a.langs.split(","):
            r = listener(browser, a.url, lang, need_audio=(lang != "en"), shot=os.path.join(a.out, f"listener_{lang}.png"))
            report["cases"].append(r)
            print(json.dumps({k: r[k] for k in ("lang", "ok", "codec", "opus", "finals", "frames", "scheduled",
                                                "decode_errors", "font_loaded")}, ensure_ascii=False), flush=True)
        for name, kw in (("ulaw_fallback", {"block_opus": True}), ("pcm_forced", {"query": "&codec=pcm"})):
            r = listener(browser, a.url, "fra_Latn", **kw)
            r["case"] = name
            report["cases"].append(r)
            print(json.dumps({k: r.get(k) for k in ("case", "ok", "codec", "opus", "frames", "scheduled", "decode_errors")}), flush=True)
        report["picker"] = picker(browser, a.url)
        print("picker", json.dumps(report["picker"], ensure_ascii=False), flush=True)
        report["status_page"] = status_page(browser, a.url, os.path.join(a.out, "status.png"))
        print("status", json.dumps(report["status_page"]), flush=True)
        report["speaker"] = speaker(browser, a.url, a.speaker_code)
        print("speaker", json.dumps(report["speaker"]), flush=True)
        browser.close()
    report["ok"] = all(c["ok"] for c in report["cases"]) and report["picker"]["ok"] and \
        report["status_page"]["ok"] and report["speaker"]["ok"]
    with open(os.path.join(a.out, "browser_check.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print("OK" if report["ok"] else "FAILED", flush=True)
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
