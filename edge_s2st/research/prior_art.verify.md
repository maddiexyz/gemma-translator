# prior_art: adversarial verification notes

Verifier pass: 2026-12-16. I re-checked every critical finding (21) and 15 non-critical findings against primary sources where I could reach them.

Method: WebFetch on the cited primary pages, plus independent pages found by WebSearch. The StreamST report PDF was downloaded by WebFetch and its text extracted locally with `pdftotext` (stdout only).

Limits:
- The session's WebSearch budget ran out near the end of the pass, so a few negative claims ("no Pi number exists") could not be re-searched exhaustively.
- The body of Meta's blog post is rendered client-side, so neither WebFetch nor curl could load it. Its content rests on a search-engine extract (details under commercial-coverage-gap).

Status legend: **verified** = independent support for the number and its context. **corrected** = the true value differs. **refuted** = false. **unverifiable** = no support found.

## Verdict summary

| id | critical | status | one-line reason |
|---|---|---|---|
| streamst-pi5-cascade | yes | verified | Every number matches Table 3.1/4.1/4.2 of the report |
| streamst-pi-vs-x86-ratio | yes | verified | Quote found verbatim. Caveats: laptop on "balanced" profile; authors say CA−CU is not compute time |
| moonshine-pi5-latency | yes | verified | Vendor table and caveat both match. VAD-wait exclusion is implied by the definition |
| nllb-pi5-1p1s | yes | verified | The arm_ps2 README row matches: 9.2 s → 1.1 s, 25 Nov 2026, full app load |
| derived-nllb-10-targets | yes | verified | Arithmetic is right. The input was measured on 2 threads under contention |
| rtranslator-v2-speeds | yes | verified | README table and HN comment match |
| simultron-pixel7pro | yes | verified | Tables 1–3 of arXiv 2406.02133 match |
| hibiki-m-iphone | yes | verified | Matches paper Fig. 6 text and Table 2. The README has no speed number |
| sota-simul-lag-floor | yes | verified | Hibiki-Zero tables and Meta's "around two seconds" quote match |
| hibiki-zero-m2max-mlx | yes | verified | Soniqo page matches: ~75/95 ms per step, 2.7/3.9 GB |
| derived-hibiki-pi5-bandwidth | yes | verified | Arithmetic is right. 32-bit bus confirmed by secondary sources. Measured ceiling is lower still (13.78 GB/s) |
| seamless-coverage | yes | verified | M4T table rows and SeamlessStreaming card match |
| commercial-coverage-gap | yes | **corrected** | Coverage count is right, but Meta does publish a latency figure (2.7 s) |
| google-gemma-translator-pi5 | yes | verified | README, DroneBot (23 Aug 2026) and TNW (6 Aug 2026) match |
| llm-mt-pi5-speed | yes | verified | arXiv 2610.07026 and HAS_Prepper_Disk numbers match. The paper's Pi 5 is the 16 GB model |
| derived-llm-mt-budget | yes | verified | Arithmetic is right. Batched decode would raise 0.75, but first-response alone is >1 s |
| piper-pi5 | yes | verified | 10.8 s audio in 5.7 s matches; LUMO 0.7 s/reply matches |
| derived-tts-10-voices | yes | verified | Arithmetic is right. Input measured with other services running |
| whisper-pi5-slow | yes | verified | Numbers match. The MDPI paper is internally inconsistent; HAS run was under load |
| bergamot-arm-status | yes | verified | Bugs, quote and x86 numbers match. Two minor attributions are inferred |
| jetson-vs-pi5 | yes | verified | Numbers match. Caveats: Pi 5 16 GB, ASR runtime and precision unstated, so 65x is confounded |
| streamst-hallucination-stall | no | verified | Report §5.1: 224 × "route", 256-token cap, 12.77 s, 8.78 s, max 8.85 s |
| moonshine-v2-m3 | no | verified | arXiv 2602.12241 table matches |
| rtranslator-v3-models | no | verified | README line 73 and release notes (Silero VAD via Android VAD) |
| rtranslator-coverage | no | verified | README lines 111–115 |
| hibiki-zero-spec | no | verified | HF card: CC BY-NC-SA 4.0, 3B, "batched inference 3x faster than real-time", single H100 |
| seamless-unity-small | no | verified | on_device_README tables match |
| samsung-interpreter-offline | no | verified | AE page (2026-07-01) and SA page (2026-04-12) quotes match |
| lumo-pi5-assistant | no | verified | arXiv 2609.30692 Tables II/IV/VI/VII match |
| pi5-power-budget | no | verified | HAS_Prepper_Disk #6 (PMIC via `vcgencmd pmic_read_adc`) |
| moonshine-language-coverage | no | verified | Moonshine README lists match |
| timekettle-t1-claims | no | verified | PR Newswire 28 May 2025 and current page "44 Offline Language Packs" |
| argos-libretranslate-pi5 | no | verified | Matches the sources, but the LibreTranslate row is an approximate table entry with no method |
| open-source-pi-translators-unmeasured | no | verified | Thibaut-Fontaine/translater README quotes match; the other repos were not re-checked |
| meta-glasses-latency | no | **corrected** | 2.7 s comes from Meta's own blog (first-party), not only a secondary relay |
| derived-proxy-to-pi-asr-load | no | verified | Arithmetic is right. The ratio is engine-specific (CTranslate2), so this is low confidence |

---

## Critical findings: details

### streamst-pi5-cascade: VERIFIED
Source: https://raw.githubusercontent.com/fboglind/compute-aware-edge-StreamST/main/reports/report.pdf (repo https://github.com/fboglind/compute-aware-edge-StreamST). This is a course project report ("Project Report in Tiny Machine Learning, Autumn term 2026", Fredrik Boglind) and is not peer-reviewed.

Setup:
- §3.2: "Raspberry Pi 5: Model B with a quad-core ARM Cortex-A76 processor, 8 GB RAM, active cooling, and Debian 13". "Both used faster-whisper 1.2.1 and CTranslate2 4.8.2 … Four inference threads".
- Table 3.1:
  - ASR: tiny.en / base.en, ASR beam 1, temperature 0.
  - MT: opus-mt-en-de, MT beam 4, MT max output 256 tokens.
  - Compute type int8_float32; previous-text conditioning disabled.
- §3.4: six MCIF recordings, 33.63 min, 266 reference segments.

Table 4.1, Pi rows (CU / CA LongYAAL in s; RTF; WER; chrF2; COMET):

| config | CU (s) | CA (s) | RTF | WER | chrF2 | COMET |
|---|---|---|---|---|---|---|
| tiny.en / 4 s | 2.15 | 3.53 | 0.322 | 36.02% | 46.68 | 0.559 |
| tiny.en / 8 s | 4.20 | 6.04 | 0.228 | 25.61% | 50.74 | 0.626 |
| base.en / 4 s | 2.12 | 4.20 | 0.516 | 26.36% | 50.26 | 0.602 |
| base.en / 8 s | 4.28 | 7.12 | 0.350 | 22.92% | 52.28 | 0.659 |

Table 4.2: Pi "First" 5.37/9.92/6.16/10.89 s. RSS 461.9/419.5/506.1/532.2 MiB.

Thermals: "All Pi runs recorded a throttling status of 0x0"; maximum temperature 68.85 °C.

Every number in the claim matches. "420–532 MiB" rounds 419.5 to 420, which is fine.

### streamst-pi-vs-x86-ratio: VERIFIED (with interpretation caveats)
- §4.2, verbatim: "For corresponding configurations, processing on the Pi took approximately 2.99–3.88 times as long as on the laptop."
- The laptop was a ThinkPad T480s, i7-8650U, 4C/8T, 24 GB, Ubuntu 24.04.
- Laptop Table 4.1 CU/CA values are 2.19/2.59, 4.20/4.67, 2.13/2.82, 4.22/5.02. That gives CA−CU of 0.40/0.47/0.69/0.80 s; the claim's 0.40–0.80 is correct. Pi CA−CU is 1.38–2.84 s, also correct.
- RTF ratios check out (my arithmetic): 0.322/0.097 = 3.32, 0.228/0.059 = 3.86, 0.516/0.173 = 2.98, 0.350/0.100 = 3.50.

Caveats the finding omits:
1. The laptop ran with its "performance profile set to balanced" (§3.2), so it was not at full boost.
2. The authors write that CA−CU "should not … be interpreted as a direct measurement of inference time, since the metrics also differ in their timing and segment-eligibility conditions" (§3.6, §5.1). The finding's phrase "computation latency penalty" slightly over-interprets this.
3. §5.4 says the comparison is "between two practical deployment environments rather than an isolated test of hardware architecture".
4. The ratio was measured on CTranslate2 int8_float32 only, so it may not transfer to ONNX Runtime/sherpa-onnx kernels. The downstream claim that the true factor is "probably at least this large" is plausible but unproven.

### moonshine-pi5-latency: VERIFIED (vendor claim)
- Table at https://moonshine-voice.readthedocs.io/en/latest/moonshine-vs-whisper/:

| model | WER | params | R. Pi 5 latency |
|---|---|---|---|
| Moonshine Tiny Streaming | 12.00% | 34 M | 237 ms |
| Moonshine Small Streaming | 7.84% | 123 M | 527 ms |
| Moonshine Medium Streaming | 6.65% | 245 M | 802 ms |
| Whisper Tiny | 12.81% | — | 5,863 ms |
| Whisper Small | 8.59% | — | 10,397 ms |
| Whisper Large v3 | — | — | N/A |

  Medium on other platforms: MacBook Pro 59 ms, Pixel 10a 420 ms, iPad A16 174 ms.
- https://moonshine-voice.readthedocs.io/en/latest/using/benchmarks/:
  - Latency is defined as "the time between when the library determines the user has stopped talking" and delivery of the final transcript.
  - Whisper is run via faster-whisper on CPU, segmented by the Moonshine VAD.
  - The Pi 5 and Linux x86 columns "were last taken before a build-optimization fix" and so read pessimistically.
  - No Pi RAM, OS, thread count or date is given.
- "Excludes the VAD silence wait" is implied by the definition (the clock starts after the end-of-speech decision); it is not stated explicitly.
- Secondary corroboration: https://github.com/Jairik/clanka-bot/issues/2 (11 Nov 2026) relays the same numbers.

### nllb-pi5-1p1s: VERIFIED
https://github.com/dharshan188/arm_ps2:
- Model table: "NLLB-200 distilled 600M, INT8" on CTranslate2, "Translation (hi/ta ↔ en)".
- Arm optimisations row: "NLLB output restricted to the target script's tokens, 2 threads | Translation 9.2 s → 1.1 s".
- Speed rows come from "the Pi re-test of 25 Nov 2026"; measured "with the full app running (camera, 3 detectors, 2 classifiers, mic, speaker, Llama, translator, sorter)".
- The Llama component is "Llama 3.2 1B Instruct (SpinQuant INT4)" on ExecuTorch + XNNPACK.
- STT "en 0.48 s · ta 0.72 s · hi 0.85 s". "App RAM, everything loaded | 3.89 GB". Board is Pi 5 8 GB (8.06 GB).
- No beam size, sentence length or token count is given, and the effects of the vocabulary restriction and the thread change are not separated.

My note (not sourced): the speed-up from restricting output to target-script tokens will probably be smaller for Latin-script targets (fr, af, sw, ms, vi), because the Latin share of NLLB's ~256k vocabulary is large.

### derived-nllb-10-targets: VERIFIED (derived)
- 10 × 1.1 s = 11 s is correct.
- The input was measured on 2 threads while the rest of the app competed for the 4 cores, and the sentence length is unknown, so the per-target figure may be pessimistic for a dedicated device.
- Batching (CTranslate2 accepts per-example `target_prefix`) is a real option that the arithmetic ignores; the finding says so.

### rtranslator-v2-speeds: VERIFIED
README (default branch `v3.00`, https://github.com/niedev/RTranslator):

| model | baseline | RTranslator ("partial int8, with kv-cache, separated parts") |
|---|---|---|
| NLLB ("full int8, no kv-cache") | 2.5 GB, 8 s for 75 tokens | 1.3 GB, 2 s |
| Whisper ("optimized with Olive (full int8, with kv-cache)") | 1.4 GB, 1.9 s for 11 s audio | 0.9 GB, 1.6 s |

- Low-RAM mode: "0.5 GB of RAM but with an execution time of 2.1s (this mode is used for phones with less than 8 GB of RAM)".
- "at least 6GB of RAM". The phone used for the benchmark is not named.
- HN https://news.ycombinator.com/item?id=40722317, niedev, 19 Jun 2024: "With a Snapdragon 8 Plus Gen 1, I measured about 2 seconds for speech recognition of 30s of audio … for shorter durations it takes not much less than 2s … translation about 2 seconds for a text of 300 characters … scales linearly".
- 1.6/11 = 0.145 is correct.

### simultron-pixel7pro: VERIFIED
https://arxiv.org/html/2406.02133v1:
- "deployed SimulTron on a Pixel 7 Pro"; TFLite; post-training dynamic-range int8 quantisation.
- Table 3: 8–18 ms per frame, RTF 1.4x–3.1x (frame length / processing time), 148–259 MB size, 335–562 MB memory.
- Table 1 (conversational es→en): cascade 58.8, offline 57.4, k=50 (~1 s) 47.8, k=100 (~2 s) 50.0, k=150 (3 s) 51.2.
- Table 2: k=125 gives 14.6 BLEU at 1.1 s.
- Caveat: the paper is inconsistent about the MuST-C direction (text says Spanish-to-English; the caption says English-Spanish). The finding uses en→es.
- No public weights. 57.4 − 47.8 = 9.6 is correct.

### hibiki-m-iphone: VERIFIED
https://arxiv.org/html/2502.03382:
- "a 1.7B variant capable of running real-time on device", soft-distilled from Hibiki (2.7B total).
- Fig. 6 text: "Hibiki-M remains faster than real-time along a minute of inference", with "a batch size of 2 which is necessary for classifier-free guidance". No quantisation is mentioned.
- Table 2 short-form CVSS-C (LAAL / end offset): Hibiki-M 3.5 / 2.8, Hibiki 3.4 / 2.9, Seamless 2.8 / 1.4, StreamSpeech 2.8 / 1.6.
- Long-form Audio-NTREX LAAL: Hibiki-M 5.5, Hibiki 5.0, Seamless 4.2.
- README https://github.com/kyutai-labs/hibiki/blob/main/README.md: "Hibiki-M can run locally on smartphone hardware"; MLX-Swift "tested on an iPhone 16 Pro"; "very much experimental". The README has no speed numbers; the numbers come from the paper only.

### sota-simul-lag-floor: VERIFIED
https://arxiv.org/html/2602.11072, Europarl-ST short-form:

| direction | Hibiki-Zero LAAL / end offset | Seamless LAAL / end offset |
|---|---|---|
| FR→EN | 2.8 / 2.1 | 2.8 / 2.4 |
| ES→EN | 3.1 / 2.3 | 2.7 / 2.6 |
| PT→EN | 3.0 / 2.4 | 3.1 / 2.8 |
| DE→EN | 2.8 / 1.9 | 3.0 / 2.4 |

- Long-form Audio-NTREX-4L LAAL: Hibiki-Zero 6.1/5.6/6.3/5.9 s; Seamless 6.2/6.5/6.6/7.3 s.
- https://ai.meta.com/blog/seamless-communication/: SeamlessStreaming delivers "state-of-the-art results with around two seconds of latency".

### hibiki-zero-m2max-mlx: VERIFIED
https://soniqo.audio/guides/audio-translate:
- "Performance (M2 Max, MLX 4-bit)": per-step latency ~75 ms greedy, ~95 ms sampled. "At each 80 ms frame the model samples one text token plus 16 audio codes" (12.5 Hz, 16 codebooks).
- Downloads: INT4 "~2.7 GB", INT8 "~3.9 GB". No date on the page (© 2026).
- Additional data point: wall-clock for a 3.54 s French source was ~5 s greedy and ~7 s sampled, so end-to-end it is slower than real time.

### derived-hibiki-pi5-bandwidth: VERIFIED (derived; bound is tighter in practice)
- 2.7 GB × 12.5 /s = 33.75 GB/s and 4267e6 × 4 B = 17.07 GB/s are both correct.
- Official spec (https://www.raspberrypi.com/products/raspberry-pi-5/): "LPDDR4X-4267 SDRAM (1GB, 2GB, 4GB, 8GB, and 16GB)". It does not give the bus width.
- 32-bit single channel at ~17 GB/s is stated by secondary spec sites (Notebookcheck BCM2712 page, CPU-Monkey; found via search; no Broadcom datasheet is public).
- Measured sustained read on a Pi 5 is lower: 13.78 GB/s single-thread "max" kernel, 10.7 GB/s at 4 threads (https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/).
- The conclusion holds with margin. Even reading only ~1.5 GB per step (3B at 4 bit) would need 18.75 GB/s (my arithmetic).

### seamless-coverage: VERIFIED
https://github.com/facebookresearch/seamless_communication/blob/main/docs/m4t/README.md:
- afr Sp,Tx/Tx; fra Sp,Tx/Sp,Tx; mya Sp,Tx/Tx; npi Sp,Tx/Tx; swh Sp,Tx/Sp,Tx; urd Sp,Tx/Sp,Tx; vie Sp,Tx/Sp,Tx; zsm Tx/Tx.
- No sin or dzo row, and no Sinh or Tibt script anywhere in the table.

https://huggingface.co/facebook/seamless-streaming:
- "2.5B"; 101 speech-input, 96 text-output and 36 speech-output languages.
- "we do not recommend running the model on CPU".

### commercial-coverage-gap: CORRECTED
Coverage, all confirmed:
- Google Translate Live offline, per https://gadgets.beebom.com/news/google-translates-live-mode-now-works-offline-supports-more-languages (16 Sep 2026): Pixel 9/10/11; hi, fr, de, pt, it, es, id, ja, ru, sv, only into English.
- Pixel 10 Voice Translate, per https://blog.google/products/pixel/google-pixel-10-ai-features-updates/ (20 Aug 2025): "Through Tensor G5, our on-device AI translates your call in real time"; en ↔ es, de, ja, fr, hi, it, pt, sv, ru, id.
- Apple Live Translation with AirPods, per https://www.apple.com/ios/feature-availability/: zh (Mandarin Simplified/Traditional), en-GB, en-US, fr-FR, de-DE, it, ja, ko, pt-BR, es-ES. Vietnamese appears only in Live Translation in Messages.
- Samsung Interpreter, per https://www.samsung.com/sa_en/support/mobile-devices/how-to-set-up-and-use-the-interpreter-app-on-the-galaxy-s24/ (updated 12 Apr 2026; the list itself is marked "Last updated, November 2024"): 20 base languages including French (CA, FR) and Vietnamese. None of ur, ms, ne, sw, my, si, af or dz.
- Meta glasses offline: en, fr, de, it, pt, es, per Meta regional pages found via search (e.g. https://www.meta.com/gb/ai-glasses/learn/communicating-across-the-globe/). Meta's help page lists a shorter set. The cited https://www.meta.com/ai-glasses/real-time-translation/ page did not render its language list to the fetcher.
- So "max 2 of 10 (fr; Samsung adds vi)" is correct.

The error is "None publishes a latency number":
- Meta's own engineering blog, "Speaking Our Languages: A Behind-the-Scenes Look at Live Translation on AI Glasses" (https://www.meta.com/blog/live-translation-ai-glasses-deep-dive/), says the team had to "drive down latency from 5+ seconds to just 2.7 seconds" (~46%). It also quotes engineering manager Fei Wang saying there is "still noticeable latency".
- This comes from a search-engine extract; the page body is client-rendered and could not be fetched.
- An aggregator (https://hyper.ai/en/stories/291114e9c4f05f4e195f703875d8b8c4) repeats the figure and says "All of this happens on-device, without requiring an internet connection".
- Meta's careers blog (5 May 2025, https://www.metacareers.com/blog/how-ray-ban-meta-glasses-use-ai-to-bridge-language-gaps) confirms the models run locally so translation works offline.
- Google, Apple and Samsung publish no latency figure.

### google-gemma-translator-pi5: VERIFIED
- README https://github.com/google-gemma/gemma-translator: "Raspberry Pi 5 with 8GB RAM"; `gemma4-e2b` on LiteRT-LM; backend handles "Moonshine STT, moonshine-voice TTS"; Apache-2.0; two lanes, one active at a time in landscape mode; no latency figures.
- https://dronebotworkshop.com/gemma-translate/ (23 Aug 2026): "a few seconds later the translated speech comes out"; "noticeable latency". Six defaults: en, es, ja, zh, ko, ar. French is "purely as an output". Vietnamese and Ukrainian work as both input and output.
- https://thenextweb.com/news/google-gemma-translator-offline-raspberry-pi-antigravity (6 Aug 2026): prototype, no latency figures. "Aug 2026" is consistent.

### llm-mt-pi5-speed: VERIFIED
https://arxiv.org/html/2610.07026 ("Offline AI Modules…", v1, 4 Oct 2026). Pi 5 in this paper is the **16 GB** model; llama.cpp; Q4_K_M; thread count not stated (reference command uses `-t 4`).

| model | decode (tok/s) | prefill (tok/s) | first response (ms) | peak RAM |
|---|---|---|---|---|
| Gemma-4-E2B-it | 7.5 | 31.7 | 2,019 | 2,278 MB |
| Gemma-2-2b-it | 6.8 | 39.4 | 1,624 | 2,428 MB |
| Qwen2.5-3B-Instruct | 6.1 | 29.4 | 2,180 | 2,578 MB |

https://github.com/schematrix/HAS_Prepper_Disk/issues/6 (Pi 5 8 GB, 1 Nov 2026):
- Gemma 4 E2B on LiteRT-LM: "first word ~1.6 s; ~4.8 tokens/s"; average 4.3–5.7 W, peak ~8 W.
- The author notes other services were running during the tests.

### derived-llm-mt-budget: VERIFIED (derived)
- 7.5 tok/s × 1 s / 10 = 0.75 tokens per language per second is correct.
- Caveat: it assumes one shared batch-1 decode stream. Batched decode of 10 sequences is bandwidth-bound and would give higher aggregate tok/s.
- The conclusion holds regardless: measured first response (1.6–2.0 s) and prefill (29–39 tok/s) alone exceed a 1 s budget before any output tokens.

### piper-pi5: VERIFIED
- HAS_Prepper_Disk #6: Piper `tr_TR-dfki-medium`, "10.8 s of audio synthesized in 5.7 s" (my arithmetic: RTF 0.528); peak ~10 W; threads unreported; other services running.
- LUMO https://arxiv.org/html/2609.30692 (25 Sep 2026, Pi 5 8 GB) Table VI: TTS (Piper) 0.7 s per reply; reply length and voice not stated.

### derived-tts-10-voices: VERIFIED (derived)
- 10 × 0.53 = 5.3, 1/0.53 = 1.89 and 4/0.53 = 7.55 are all correct.
- The input RTF was measured under background load with an unknown thread count.

### whisper-pi5-slow: VERIFIED (with source-quality caveats)
- HAS_Prepper_Disk #6: Whisper small (faster-whisper, int8) on Turkish, "10.8 s of audio processed in 13.4 s" (my arithmetic: RTF 1.24). This is the multilingual small model, not small.en, run under background load.
- MDPI https://www.mdpi.com/2227-9709/13/2/19 (Informatics 13(2):19, 26 Jan 2026): Whisper-medium int8 "decreased from 260.6 ± 6.3 s on a Raspberry Pi 4 to 134.1 s" for 60 s of audio (my arithmetic: RTF 2.235).
  - The paper is internally inconsistent: Whisper-tiny on Pi 4 is given as both "about 27 s" and "approximately 322–356 s", and memory as both 1.2 GB and ~5 GB. Treat it as low quality.
- Independent corroboration: Moonshine's table gives faster-whisper Whisper Small at 10,397 ms per phrase on Pi 5 (pre-fix, pessimistic).
- StreamST base.en/4 s on Pi gives total RTF 0.516 including MT, which fits small (244 M) being slower than real time.

### bergamot-arm-status: VERIFIED (minor inferences flagged)
- Bug 1829798 "Activate gemmology on aarch64": FIXED, firefox115 (https://bugzilla.mozilla.org/show_bug.cgi?id=1829798).
- Bug 1926100 (https://bugzilla.mozilla.org/show_bug.cgi?id=1926100), OS Linux, hardware x86_64, CPU not given: small model 786.66 words/s with MozIntGemm vs 420.92 with the fallback.
  - The bug labels them only "Small Model" / "Large Model". Mapping these to en-ru ~20 MB / ~40 MB is an inference from the bug text.
- project-nomad #54 (https://github.com/caweis/project-nomad/issues/54), 7 Oct 2026: "Bergamot's `intgemm` backend is x86 only and the PyPI `bergamot` wheel has no aarch64 build".
  - 13 Oct 2026: a published linux/arm64 image (ghcr.io/caweis/project-nomad-translate:0.1.0) "translated a Kiwix article", with no timing.
  - That the image was built "from mozilla/translations" was not confirmed.
- Firefox Android translation is aarch64-only (Mozilla support article, via search; the direct fetch failed).
- The negative ("no Pi throughput published") could not be re-searched exhaustively because the search budget ran out.

### jetson-vs-pi5: VERIFIED (numbers), with strong comparability caveats
- arXiv 2610.07026:
  - LLM decode, Gemma-4-E2B Q4_K_M: Jetson 28.8 vs Pi 5 7.5 tok/s (3.84x).
  - Ethio-ASR 94M (Amharic): 0.047 s vs 3.05 s (64.9x). 600M: 0.478 s vs 15.23 s.
  - Jetson LLM peak VDD_IN 21.2–23.2 W (Q4_K_M), 20–24 W across all configurations. Jetson ASR 33.9–36.6 W. Pi ASR 10.1–10.6 W.
- Caveats:
  - Pi is the 16 GB model; Jetson is the Orin NX 16 GB; power mode and JetPack not stated.
  - The ASR runtime and precision are not stated; the paper's "fp16 → fp32" remark implies fp16 on Jetson vs fp32 on Pi. So 65x mixes hardware with an unoptimised CPU path.
  - No Pi LLM power figure is reported; the "~10 W" is the Pi ASR figure.
  - The paper itself says the Pi and Jetson first-response columns are not comparable.

---

## Non-critical findings checked

- **streamst-hallucination-stall: VERIFIED.** Report §5.1: "the Pi's tiny.en configuration produced 224 repetitions of the word 'route' from a four-second audio chunk … repetitive output up to its 256-token limit. Processing this chunk took 12.77 seconds, causing the next chunk to wait 8.78 seconds … maximum queue wait … 8.85 seconds." A second event: base.en/8 s, a 14.31 s step and a 6.31 s queue wait.
- **moonshine-v2-m3: VERIFIED.** https://arxiv.org/html/2602.12241v1 (12 Feb 2026), Apple M3, C++ library on ONNX Runtime CPU.
  - Latency: v2 Tiny/Small/Medium 50/148/258 ms; Whisper Tiny/Small/Large v3 289/1,940/11,286 ms.
  - Compute load: 8.03/17.97/28.95%.
  - 80 ms right context in the first and last two encoder layers. The researcher omitted the paper's conservative bound of **320 ms** of future audio before a representation is final.
  - WER: 12.01/7.84/6.65.
- **rtranslator-v3-models: VERIFIED.** README line 73 (Bergamot / Madlad 400 3B / HY-MT 1.5 1.8B). https://newreleases.io/project/github/niedev/RTranslator/release/3.0.0-beta1: Silero VAD (via Android VAD); FastText + Lingua replace MLKit; no speed or RAM figures.
- **rtranslator-coverage: VERIFIED.** README lines 111–115.
  - Main list includes French, Urdu, Vietnamese.
  - Low-quality list includes Afrikaans, and Dzongkha (only text).
  - Nepali, Swahili, Burmese, Sinhala and Malay are absent.
- **hibiki-zero-spec: VERIFIED.** https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16: "CC BY-NC-SA 4.0", 3B, {fr,es,pt,de}→en, "batched inference 3x faster than real-time … on a single H100 GPU", 12.5 Hz. The paper gives 24 kHz input and 850 h for Italian (Table 3).
- **seamless-unity-small: VERIFIED.** https://github.com/facebookresearch/seamless_communication/blob/main/docs/m4t/on_device_README.md
  - UnitY-Small 281M / 747 MB; S2T variant 235M / 481 MB; eng, fra, hin, por, spa.
  - eng-por S2TT 21.54 / S2ST 17.35; eng-spa 12.78 / 11.75; eng ASR WER 27.3; no latency figures.
- **samsung-interpreter-offline: VERIFIED.** https://www.samsung.com/ae/support/mobile-devices/galaxy-ai-languages-usage-guide/ (2026-07-01): "The Interpreter feature allows you to translate face-to-face conversations without Wi-Fi or data." "you may need to download language packs".
- **lumo-pi5-assistant: VERIFIED.** arXiv 2609.30692.
  - Vosk 0.7 s, LLM 1.8 s (TinyLlama-1.1B, 12.3 tok/s at 640 MB), Piper 0.7 s, end-to-end 3.2 s.
  - WER 6.8% (50 dB office noise).
  - Power: idle 4.2 W, ASR 6.8 W, LLM 9.0 W; temperature below 70 °C.
- **pi5-power-budget: VERIFIED.** HAS_Prepper_Disk #6, board-level PMIC (`vcgencmd pmic_read_adc`); adapter and USB excluded.
  - Idle 2.6–3.2 W; Argos ~5 W; Whisper small average ~4.6 W, peak ~9 W; Piper peak ~10 W; Gemma 4 E2B 4.3–5.7 W, peak ~8 W.
- **moonshine-language-coverage: VERIFIED.** https://github.com/moonshine-ai/moonshine
  - STT: en, es, de, zh, ja, ko, vi, tl, uk, ar.
  - TTS: en, es, ar, de, fr, hi, it, ja, ko, nl, pt, ru, tr, uk, vi, zh.
  - Legacy non-English non-streaming models remain under the non-commercial Moonshine Community License.
- **timekettle-t1-claims: VERIFIED (as vendor claims).** https://www.prnewswire.com/news-releases/timekettle-enthullt-den-neuen-t1-ai-translator-vor-das-schnellste-offline-ubersetzungsgerat-der-welt-302467246.html (28 May 2025): $299, 115 g, 4-inch 540×1080, 3–4 h, "0,2 Sekunden", 90% offline accuracy, 31 offline pairs (up from 13), "AI-Edge-Modell", SoC not named. Current page https://www.timekettle.co/pages/t1: "44 Offline Language Packs".
- **argos-libretranslate-pi5: VERIFIED (weak sources).**
  - HAS_Prepper_Disk #6: Argos en→tr ~3.3 s per sentence, ~5 W.
  - https://sumguy.com/libretranslate-local-translation/ (28 Jul 2026, updated 6 Nov 2026): table row "Raspberry Pi 5 (4-core) | en → fr | ~2s" with no method; `LT_THREADS: "4"`; "Plan for roughly 1 to 2 GB per loaded language pair", which is a planning estimate, not a measurement.
- **open-source-pi-translators-unmeasured: VERIFIED** (for https://github.com/Thibaut-Fontaine/translater only): "unproven; needs the Pi"; "nothing has been booted on a Raspberry Pi yet"; fr/en validated end to end; selftest "passes on x86 and on arm64 (under QEMU)". The other repos were not re-checked.
- **meta-glasses-latency: CORRECTED.** The 5+ s → 2.7 s figure is a first-party Meta claim in Meta's own engineering blog, not merely a secondary relay (see commercial-coverage-gap). An aggregator states the pipeline is on-device. No measurement method is given.
- **derived-proxy-to-pi-asr-load: VERIFIED (arithmetic).**
  - 8.8 × 2.99 = 26.3; 11.8 × 3.88 = 45.8; ÷ 240 = 11–19%.
  - 22.5 × 2.99 = 67.3; 22.5 × 3.88 = 87.3; ÷ 240 = 28–36%.
  - The ratio comes from CTranslate2 with the laptop on a balanced profile, so applying it to sherpa-onnx/ONNX Runtime with AVX-512 VNNI on the proxy is uncertain. Low confidence, as the researcher stated.

Not re-checked (no verdict): voxxwire-stage-breakdown, uiuc-ece445-cm5 (login-gated), windows-live-captions, sherpa-onnx-no-mt, pocketalk-cloud, vasco-offline, torre-useful-sensors, pixel10-voice-translate-latency, pixel6-interpreter-offline, apple-live-translation-ondevice.

---

## Decision-critical facts the researcher missed

1. **Measured Pi 5 memory bandwidth is well below the 17.1 GB/s theoretical figure.**
   - llama-roofline `membw` on a Pi 5 Model B Rev 1.0 (ondemand governor): read "max" kernel 13.8 / 12.6 / 10.7 GB/s at 1 / 2 / 4 threads; copy 10.3 / 8.7 / 6.5 GB/s. Sustained read ceiling 13.78 GB/s (three runs: 13.78, 13.78, 13.77).
   - Source: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/measure-bandwidth/
   - Every autoregressive decoder (NLLB, Whisper, LLM) on the Pi should be budgeted against ≤13.8 GB/s, and adding threads lowers aggregate read bandwidth.
2. **The Pi 5's Cortex-A76 has DotProd but no i8mm and no SVE.**
   - llama.cpp's CPU backend builds with `-mcpu=cortex-a76+crypto+dotprod+noi8mm+nosve`; "The Pi 5 doesn't have `i8mm` or `sve`".
   - Source: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/setup/
   - SMMLA-based int8 kernels (llama.cpp/KleidiAI i8mm paths) don't apply; only SDOT-based kernels do. A 2025–2026 Arm int8 speed-up measured on i8mm cores will not transfer to the Pi 5.
3. **The Raspberry Pi AI HAT+ 2 (Hailo-10H) is slower than the Pi CPU at LLM decode.**
   - Specs: 40 TOPS INT4, 8 GB on-board RAM. Launched 15 Jan 2026 at $130 (https://www.raspberrypi.com/news/introducing-the-raspberry-pi-ai-hat-plus-2-generative-ai-on-raspberry-pi-5/); now "Available now for $200" (https://www.raspberrypi.com/products/ai-hat-plus-2/).
   - CNX Software review, 20 Jan 2026 (https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/), decode on the Hailo-10H vs the same BCM2712 CPU (CM5, Ollama):
     - DeepSeek-R1 1.5B: 6.72 vs 9.04 tok/s
     - Qwen2 1.5B: 5.89 vs 11.29 tok/s
     - Qwen2.5-Instruct 1.5B: 6.74 vs 11.73 tok/s
     - Qwen2.5-Coder 1.5B: 8.06 vs 10.26 tok/s
     - Llama3.2 3B: 2.60 vs 4.78 tok/s
   - Power: 7.2–7.6 W (HAT on a Pi 5 2 GB) vs 10.2–10.6 W (CM5 CPU).
   - The 40 TOPS peak does not translate into decode speed, and no speech or MT encoder-decoder benchmark was published.
4. **NLLB-200-distilled-600M, the only prior-art MT covering all 10 targets, is non-commercial.**
   - License CC-BY-NC-4.0; the card says it "is a research model and is not released for production deployment"; trained on inputs ≤512 tokens.
   - Source: https://huggingface.co/facebook/nllb-200-distilled-600M
5. **In the Pi 5 StreamST study, MT rather than ASR dominated Pi compute in one configuration, and LocalAgreement nearly saturated the Pi.**
   - Supplementary Whistle-ASR cascade (Cactus Compute, Oct 2026): total Pi RTF 0.40–0.42; "Most of the measured Whistle processing time on the Pi occurred in the translation stage". The MT model was opus-mt-en-de int8, beam 4, 256-token cap.
   - A LocalAgreement-2 streaming prototype (tiny.en, 2 s updates) ran on the Pi at RTF 0.880 with a 3.38 s tail.
   - Source: report PDF §4.5, §5.3.
   - Single-target Marian MT with beam 4 is already a large share of Pi compute. Ten targets multiply it, and re-decoding streaming policies cost 2–3x more compute.
6. **Moonshine v2's streaming encoder has an algorithmic floor.** The paper gives a conservative bound of 320 ms of future audio before a representation is finalised (80 ms right context per affected layer). Source: https://arxiv.org/html/2602.12241v1. This latency is separate from compute.
7. **The only big-vendor latency figure is Meta's, for on-device glasses translation, and it is 2.7 s.**
   - Meta's blog says latency was cut from 5+ s to 2.7 s for one pair (https://www.meta.com/blog/live-translation-ai-glasses-deep-dive/, via search extract).
   - The models run locally and offline (https://www.metacareers.com/blog/how-ray-ban-meta-glasses-use-ai-to-bridge-language-gaps, 5 May 2025).
   - On-device, per https://hyper.ai/en/stories/291114e9c4f05f4e195f703875d8b8c4.
