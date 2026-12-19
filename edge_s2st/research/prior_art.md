# Prior art: offline / edge real-time speech translation (status 2026-12-16)

Dimension: what others have actually achieved on Raspberry Pi-class boards, phones and dedicated
translator devices (hardware, models, languages, measured latency, sources).

Ground rules used in these notes
- "measured" = a number someone published from a run; "vendor" = marketing/claim, not reproducible;
  "derived" = arithmetic done here (formula shown). Nothing here was measured by us.
- Board / threads / model / date are given next to every speed number where the source gives them.
  A Pi 4 number is never used as a Pi 5 number.
- Caveat on coverage: the shared WebSearch budget ran out part-way through this dimension. Everything
  below was fetched from the primary URL listed, except items explicitly marked "search snippet only".
  Not covered for that reason: iFlytek offline translators, NVIDIA Jetson/Riva speech-translation demos,
  Timekettle's per-pair offline list.

---------------------------------------------------------------------------------------------------

## 0. Bottom line (what prior art says about "10 languages, < 1 s, on a Pi 5")

1. Nobody has published sub-1 s speech-to-translated-speech for even ONE language pair on a Pi-class
   board. The best fully measured Pi 5 cascade (Whisper tiny.en/base.en + Opus-MT en-de, CTranslate2
   int8, 4 threads, fixed 4 s / 8 s chunks) reached computation-aware LongYAAL 3.53-7.12 s for one
   target, text only (no TTS), with stalls of up to 8.85 s caused by a hallucinated repetition.
2. The fastest individual stages measured on a Pi 5 are:
   - English streaming ASR: Moonshine Streaming Tiny/Small/Medium 237/527/802 ms from end of speech
     to final transcript (vendor table, older build).
   - MT: NLLB-200-distilled-600M int8 (CTranslate2) about 1.1 s per translation after restricting the
     output vocabulary and using 2 threads (busy device).
   - TTS: Piper medium voice about 0.53x real time (Turkish), or 0.7 s per reply (separate study).
   - LLM MT: Gemma-4-E2B Q4_K_M decodes 7.5 tok/s, first response about 2.0 s.
3. Phones with NPUs (Pixel Tensor G5, iPhone 15 Pro and later, Galaxy AI) do translate speech offline,
   but only for about 10-20 high-resource languages. None of the big-vendor offline speech modes covers
   more than 2 of our 10 targets (French; Samsung also has Vietnamese). None publishes a latency number.
4. End-to-end ("collapsed") S2ST that runs on a device exists only for single pairs: Google SimulTron on a
   Pixel 7 Pro (es->en) and Kyutai Hibiki-M on an iPhone 16 Pro (fr->en). With about 1 s of fixed delay
   SimulTron loses about 10 BLEU against its own offline mode. Hibiki-M's LAAL is 3.5 s.
5. Even on GPUs the best simultaneous S2ST systems have LAAL of about 2.7-3.5 s on short utterances
   (Seamless, Hibiki, Hibiki-Zero). A "< 1 s" target is only meaningful as compute latency after a
   segment endpoint, not as lag behind the speaker.
6. Language coverage: NLLB-200 is the only MT model used in prior art that covers all 10 targets,
   including Dzongkha. SeamlessM4T v2 / SeamlessStreaming has no Sinhala or Dzongkha and outputs speech
   only for fr, sw, ur and vi. Kyutai's models only translate X->English.
7. Multiplying by 10 targets is what breaks every published Pi number:
   - 10 x 1.1 s NLLB = 11 s serial (derived).
   - 10 concurrent Piper-medium voices need about 5.3x the real-time capacity of one voice (derived).
   - An LLM translator at 7.5 tok/s produces fewer than 1 token per language per second (derived).

---------------------------------------------------------------------------------------------------

## 1. Raspberry Pi-class measurements (hard numbers)

### 1.1 "Computation-aware Streaming Speech Translation on a Raspberry Pi 5" (Boglind, TinyML course report, autumn 2026)
- Repo: https://github.com/fboglind/compute-aware-edge-StreamST  (report: reports/report.pdf, raw:
  https://raw.githubusercontent.com/fboglind/compute-aware-edge-StreamST/main/reports/report.pdf).
  Text extracted from the PDF.
- Hardware: Raspberry Pi 5 Model B, 8 GB, active cooling (fan on), Debian 13, Python 3.13.5.
  Comparison laptop: ThinkPad T480s, i7-8650U (4C/8T), 24 GB, Ubuntu 24.04.
- Software: faster-whisper 1.2.1 + CTranslate2 4.8.2, 4 inference threads, effective compute type
  int8_float32, ASR beam 1 / temp 0, MT = Helsinki-NLP opus-mt-en-de with beam 4 and max 256 tokens.
  Fixed audio chunks of 4 s or 8 s, no previous-text conditioning.
- Data: 6 MCIF talks (33.63 min, 266 reference segments), English->German, 96 runs.
- Results (Table 4.1; CU/CA = computation-unaware / computation-aware LongYAAL in seconds):

| Device | ASR / chunk | chrF2 | COMET | WER % | CU (s) | CA (s) | RTF |
|---|---|---|---|---|---|---|---|
| Pi 5 | tiny.en / 4 s | 46.68 | 0.559 | 36.02 | 2.15 | 3.53 | 0.322 |
| Pi 5 | tiny.en / 8 s | 50.74 | 0.626 | 25.61 | 4.20 | 6.04 | 0.228 |
| Pi 5 | base.en / 4 s | 50.26 | 0.602 | 26.36 | 2.12 | 4.20 | 0.516 |
| Pi 5 | base.en / 8 s | 52.28 | 0.659 | 22.92 | 4.28 | 7.12 | 0.350 |
| laptop | tiny.en / 4 s | 45.53 | 0.556 | 40.91 | 2.19 | 2.59 | 0.097 |
| laptop | tiny.en / 8 s | 50.52 | 0.629 | 26.18 | 4.20 | 4.67 | 0.059 |
| laptop | base.en / 4 s | 49.92 | 0.603 | 26.95 | 2.13 | 2.82 | 0.173 |
| laptop | base.en / 8 s | 51.31 | 0.650 | 29.39 | 4.22 | 5.02 | 0.100 |

- Table 4.2 (Pi 5): mean first output from recording onset 5.37 / 9.92 / 6.16 / 10.89 s, max tail
  1.98-4.30 s, max queue wait 8.85 / 1.97 / 1.95 / 6.31 s, RSS 420-532 MiB.
- Worst stall: tiny.en produced 224 repetitions of "route" from one 4 s chunk. MT then ran to its 256-token
  cap, the chunk took 12.77 s and the next chunk waited 8.78 s (max 8.85 s across repetitions).
- "processing on the Pi took approximately 2.99-3.88 times as long as on the laptop" (same configs,
  4 threads on both machines).
- Computation adds 1.38-2.84 s of latency on the Pi (CA minus CU). On the laptop it adds 0.40-0.80 s
  (derived from the table: 2.59-2.19, 4.67-4.20, 2.82-2.13, 5.02-4.22).
- Supplement with Whistle ASR replacing Whisper (Pi 5): CA 3.91 s (4 s chunks) and 7.44 s (8 s chunks),
  RTF 0.419 / 0.401. Most of the Pi processing time was in the MT stage, not ASR.
- No thermal throttling was observed.
- Relevance: this is the only Pi 5 speech-translation study found with a proper simultaneous-latency
  metric. It covers one target language and text only (no TTS).

### 1.2 Moonshine streaming ASR on Raspberry Pi 5 (vendor table)
- Source: https://moonshine-voice.readthedocs.io/en/latest/moonshine-vs-whisper/ (table) and
  https://moonshine-voice.readthedocs.io/en/latest/using/benchmarks/ (method). The same figures are quoted
  in https://github.com/Jairik/clanka-bot/issues/2 (2026-11-11).

| Model | WER (Open ASR avg) | Params | MacBook Pro | Linux x86 | R. Pi 5 | Pixel 10a | iPad (A16) |
|---|---|---|---|---|---|---|---|
| Moonshine Medium Streaming | 6.65% | 245 M | 59 ms | 269 ms | 802 ms | 420 ms | 174 ms |
| Whisper Large v3 | 7.44% | 1.5 B | 11,286 ms | 16,919 ms | N/A | - | - |
| Moonshine Small Streaming | 7.84% | 123 M | 38 ms | 165 ms | 527 ms | 234 ms | 95 ms |
| Whisper Small | 8.59% | 244 M | 1,940 ms | 3,425 ms | 10,397 ms | - | - |
| Moonshine Tiny Streaming | 12.00% | 34 M | 18 ms | 69 ms | 237 ms | 92 ms | 37 ms |
| Whisper Tiny | 12.81% | 39 M | 277 ms | 1,141 ms | 5,863 ms | - | - |

- Latency here means the time from the library deciding the user stopped talking to the final transcript
  reaching the client (target < 200 ms). It excludes the VAD silence wait.
- Test audio: two_cities.wav. Whisper was run with faster-whisper on CPU, on phrases cut by the Moonshine
  VAD. Thread counts are not given.
- Caveat from the docs: the Linux x86 and Raspberry Pi 5 columns "were last taken before the
  build-optimization fix described in the changelog", so they are pessimistic.
- Moonshine v2 paper (arXiv 2602.12241, https://arxiv.org/html/2602.12241v1), Apple M3, own C++ library on
  ONNX Runtime CPU:
  - Response latency: v2 Tiny 50 ms, v2 Small 148 ms, v2 Medium 258 ms; Whisper Tiny 289 ms,
    Whisper Small 1,940 ms, Whisper Large v3 11,286 ms.
  - Compute load: 8.03% / 17.97% / 28.95% of audio duration.
  - Params 34 / 123 / 245 M; Open ASR WER 12.01 / 7.84 / 6.65.
  - Sliding-window encoder with 80 ms algorithmic lookahead (right window of 4 frames x 20 ms).
- Languages (GitHub README https://github.com/moonshine-ai/moonshine):
  - STT: en, es, de, zh, ja, ko, vi, tl, uk, ar.
  - moonshine-voice TTS: en, es, ar, de, fr, hi, it, ja, ko, nl, pt, ru, tr, uk, vi, zh. Of our targets
    only fr and vi have TTS.

### 1.3 NLLB-200 on a Pi 5 (dharshan188/arm_ps2 "Sorti", measured 19 and 25 Nov 2026)
- https://github.com/dharshan188/arm_ps2
- Pi 5, 8 GB. NLLB-200-distilled-600M, INT8, CTranslate2, Hindi/Tamil <-> English.
- "NLLB output restricted to the target script's tokens, 2 threads": translation 9.2 s -> 1.1 s.
  - Measured with the whole app running (camera, detectors, Llama 3.2 1B worker).
  - Beam size and sentence length are not given.
- STT typical: en 0.48 s (Moonshine), ta 0.72 s, hi 0.85 s (IndicConformer).
  Language ID: 1.12 -> 0.23 s (Whisper base INT8, run only on speech kept by the VAD).
- App RSS 3.89 GB; whole Pi 5.47-5.59 GB of 8.06 GB, no swap.
- NLLB-200 licence: CC-BY-NC-4.0 (noted in that repo).

### 1.4 Pi 5 measurements in schematrix/HAS_Prepper_Disk issue #6 (2026-11-01)
- https://github.com/schematrix/HAS_Prepper_Disk/issues/6
- Setup: Pi 5 8 GB. Board-level power read from the Pi 5 PMIC (excludes the adapter and USB/SSD).
  Idle 2.6-3.2 W.
- Argos Translate en->tr: about 3.3 s per sentence, average about 5 W. Output judged unusable for medical text.
- Gemma 4 E2B on LiteRT-LM (translation): startup about 1 s, first token about 1.6 s, about 4.8 tok/s.
  Average 4.3-5.7 W, peak about 8 W.
- Whisper small int8 (faster-whisper), Turkish: 10.8 s of audio in 13.4 s, i.e. RTF about 1.24
  (slower than real time). Average about 4.6 W, peak about 9 W.
- Whisper tiny 2.8 s and base 4.2 s (audio length not given). Both were judged insufficient for Turkish.
- Piper tr_TR-dfki-medium: 10.8 s of audio in 5.7 s, i.e. RTF about 0.53. Peak about 10 W.
  Thread count not reported.

### 1.5 LUMO offline voice assistant (arXiv 2609.30692, 2026-09-25)
- https://arxiv.org/abs/2609.30692 , https://arxiv.org/html/2609.30692
- Pi 5, 8 GB. Not translation, but the same stages.
- Stage latencies: Vosk VAD+STT 0.7 s, TinyLlama-1.1B 4-bit GGUF (GPT4All) 1.8 s at 12.3 tok/s,
  Piper TTS 0.7 s. End-to-end 3.2 s (abstract gives 2.0-4.0 s).
- Accuracy: WER 6.8% on short English utterances in low noise.
- Power: idle 4.2 W, ASR 6.8 W, LLM 9.0 W. Temperature stayed below 70 C.

### 1.6 "Offline AI Modules" (arXiv 2610.07026, 2026-10-04): Pi 5 vs Jetson Orin NX
- https://arxiv.org/abs/2610.07026 , https://arxiv.org/html/2610.07026
- Pi 5 (Tier A, 16 GB budget), Q4_K_M:

| Model | Decode | Prefill | First response | Peak RAM |
|---|---|---|---|---|
| Gemma-4-E2B-it | 7.5 tok/s | 31.7 tok/s | 2,019 ms | 2,278 MB |
| Gemma-2-2b-it | 6.8 tok/s | 39.4 tok/s | 1,624 ms | 2,428 MB |
| Qwen2.5-3B-Instruct | 6.1 tok/s | 29.4 tok/s | 2,180 ms | 2,578 MB |

- Pi 5 ASR: Ethio-ASR 94M inference mean 3.05 s (Amharic), about 10 W. Ethio-ASR 600M 15.2 s.
- Jetson Orin NX:
  - Decode 28.8 / 23.4 / 21.9 tok/s; chat TTFT about 480 ms.
  - Ethio-ASR 94M 0.047 s, 600M 0.478 s.
  - Power 21-23 W for the LLM and 34-37 W for ASR.
- Derived ratios (Orin NX vs Pi 5):
  - LLM decode 28.8/7.5 = 3.8x.
  - ASR 94M 3.05/0.047 = 65x, at roughly 2-4x the power.

### 1.7 Whisper on Pi 4 / Pi 5 (Netinant et al., MDPI Informatics 13(2):19, 2026-01-26)
- https://www.mdpi.com/2227-9709/13/2/19
- 60 s audio clips; Whisper run through CTranslate2.
- Pi 5, Whisper-medium int8: 134.1 s, i.e. RTF about 2.24 (RTF computed by the fetch tool), WER 6.8%.
- Pi 4, Whisper-medium int8: 260.6 s.
- The paper's Pi 4 tiny numbers are internally inconsistent.

### 1.8 Argos Translate / LibreTranslate on Pi
- LibreTranslate on a Pi 5 (4-core), en->fr: about 2 s per sentence, with LT_THREADS=4 suggested.
  RAM: "Plan for roughly 1 to 2 GB per loaded language pair" (each direction counts separately).
  sumguy.com, published 2026-07-28, updated 2026-11-06: https://sumguy.com/libretranslate-local-translation/
- Argos en->tr on a Pi 5: about 3.3 s per sentence (see 1.4).
- LibreTranslate community (2023-02-05): a Pi 4B with a 64-bit OS is the minimum and images are ARM64
  only. No speed numbers.
  https://community.libretranslate.com/t/run-your-own-raspberry-pi-based-translation-service-with-libretranslate/507
- Derived: 10 language pairs at 2-3.3 s per sentence = 20-33 s serial on a Pi 5. This assumes the
  per-sentence cost is similar for other pairs.

### 1.9 Bergamot (Mozilla Firefox Translations engine) on ARM / Pi
- No published Bergamot throughput on a Raspberry Pi was found.
- Firefox enabled the gemmology GEMM backend on aarch64 in Firefox 115 ("Activate gemmology on
  aarch64"; before that "Fx translation currently only uses gemmology on intel architecture").
  https://bugzilla.mozilla.org/show_bug.cgi?id=1829798
- Firefox for Android offers translation only on aarch64 devices:
  https://support.mozilla.org/kb/android-translation
- Native ARM Linux: "Bergamot's intgemm backend is x86 only and the PyPI bergamot wheel has no aarch64
  build". ARM "would need marian's ruy path".
  https://github.com/caweis/project-nomad/issues/54 (2026-10-07). On 2026-10-13 that project published a
  linux/arm64 image built from mozilla/translations that translated an article (no timing).
- x86 reference point (Firefox bug 1926100, x86_64 Linux, CPU not given):
  - Small en-ru model (~20 MB): 786.66 words/s with MozIntGemm, 420.92 words/s with the fallback IntGemm.
  - Larger (~40 MB) model on the fallback: 237.79 words/s.
  https://bugzilla.mozilla.org/show_bug.cgi?id=1926100
- RTranslator 3.0 beta moved to Bergamot models on Android (see 2.1), which shows they run on phone ARM
  CPUs, but no speed numbers were published.

### 1.10 Open-source Pi translator projects (architecture only, no hard latency)
- Google "Gemma Translator": https://github.com/google-gemma/gemma-translator (Apache-2.0, built with
  Antigravity).
  - Pi 5 8 GB. Moonshine STT + Gemma 4 E2B served by LiteRT-LM (port 9379) + moonshine-voice TTS,
    with a React kiosk UI.
  - The README has no latency numbers.
  - DroneBot Workshop (2026-08-23), https://dronebotworkshop.com/gemma-translate/: translated speech
    arrives "a few seconds" after you finish speaking. Default languages en, es, ja, zh, ko, ar; French is
    output-only; Vietnamese and Ukrainian work both ways. That article calls the model Gemma 3n E2B,
    while the README says gemma4-e2b.
  - TheNextWeb, 2026-08-06: https://thenextweb.com/news/google-gemma-translator-offline-raspberry-pi-antigravity
  - Translates one pair at a time ("lanes").
- Thibaut-Fontaine/translater: https://github.com/Thibaut-Fontaine/translater
  - Pi 5. Whisper.cpp base + NLLB-200-distilled-600M int8 with KV cache + Piper.
  - Target latency 1.6 s, status "unproven; needs the Pi". "nothing has been booted on a Raspberry Pi
    yet". Only fr/en verified; selftest run on x86 and on arm64 under QEMU.
- Khyretos/voice-translator: https://github.com/Khyretos/voice-translator
  - Vosk / Moonshine / Whisper-API ASR + Argos / LibreTranslate / LLM translation.
  - Defaults: 300 ms end-of-speech pause, 6 s max segment. No hardware or latency data.
- Adafruit "Local models for translation speech wardrobe on Pi 5": SmolLM3 translation + Piper on a
  Pi 5 8 GB, 5 output languages, no numbers.
  https://learn.adafruit.com/local-models-for-translation-speech-wardrobe-on-pi-5/overview
- Voxxwire (Jxiv preprint, March 2026; x86 Windows desktop, not a Pi):
  https://jxiv.jst.go.jp/index.php/jxiv/preprint/download/3482/8240/7661 , code https://github.com/raj20023/voxxwire
  - Silero VAD + faster-whisper (default small) + Argos + Piper.
  - Per-stage latency for a 3 s utterance (GPU / CPU): VAD 5/10 ms, silence wait 500/500 ms,
    Whisper 200/800 ms, Argos 50/80 ms, Piper 100/300 ms. About 355 ms excluding the silence wait (GPU).
  - Hardware is not named precisely, and its WER table looks generic. Low weight.
  - Useful point: the 500 ms endpointing wait dominates perceived latency.
- UIUC ECE 445 "Portable Offline Translator" (Raspberry Pi CM5 + ESP32-S3; Whisper.cpp + llama.cpp + Piper):
  - SEARCH SNIPPET ONLY (login-gated): end-to-end "within 50 seconds", 90 s falling to 38 s after
    optimisation. Unverified.
  - https://courses.grainger.illinois.edu/ece445/getfile.asp?id=24848 , https://courses.physics.illinois.edu/ece445/getfile.asp?id=24793

### 1.11 sherpa-onnx
- The sherpa-onnx feature list covers speech recognition, speech synthesis, source separation, speaker
  ID/diarization/verification, spoken LID, audio tagging, VAD, KWS, punctuation, speech enhancement and
  forced alignment. It has NO machine translation.
- Raspberry Pi appears in the README's platform list. No Pi RTF numbers are given in the README.
  https://cdn.jsdelivr.net/gh/k2-fsa/sherpa-onnx@master/README.md
- No sherpa-onnx speech-translation demo on a Pi was found.
- The closest is the Arm Learning Path "voice translation pipeline" (Apple silicon, not a Pi):
  - sherpa-onnx streaming Zipformer en (int8) + Gemma 4 E2B .litertlm (~2.6 GB, Apple GPU) +
    Supertonic 3 int8 TTS, en->es.
  - No latency numbers.
  - https://learn.arm.com/learning-paths/laptops-and-desktops/implementing-a-voice-translation-pipeline/how-to-1/

---------------------------------------------------------------------------------------------------

## 2. Phones and consumer on-device products

### 2.1 RTranslator (Android, open source) - https://github.com/niedev/RTranslator
- v2 (Whisper-Small-244M + NLLB-Distilled-600M), "partial int8, with kv-cache, separated parts" ONNX
  Runtime:
  - Whisper: 1.6 s for 11 s of audio, 0.9 GB RAM. Baseline Olive-optimised full-int8 ONNX: 1.9 s, 1.4 GB.
    Low-RAM mode (phones with < 8 GB): 0.5 GB and 2.1 s.
  - NLLB: 2 s for 75 tokens, 1.3 GB. Baseline full int8 without KV cache: 8 s, 2.5 GB.
  - Derived: Whisper RTF = 1.6/11 = 0.145.
  - The measuring phone is NOT stated in the README. Minimum is 6 GB of RAM.
- Developer on Hacker News (2024-06-19), Snapdragon 8+ Gen 1 (https://news.ycombinator.com/item?id=40722317):
  - Speech recognition about 2 s for 30 s of audio; shorter clips take "not much less than 2s".
  - NLLB about 2 s per 300 characters, scaling linearly with length.
- Anecdotes (https://github.com/niedev/RTranslator/discussions/6): "fast enough" on a Galaxy A54.
  A Mi 10 (SD865) is "quite slow".
- v3.0 beta (2026; release notes https://newreleases.io/project/github/niedev/RTranslator/release/3.0.0-beta1):
  - NLLB replaced by a choice of Mozilla Bergamot models, Madlad-400 3B, or HY-MT 1.5 1.8B.
  - Silero VAD; MLKit replaced by FastText + Lingua.
  - No speed or RAM figures for v3.
- TTS: uses the phone's system TTS (Google TTS recommended).
- Languages:
  - Main list (speech + text) includes French, Urdu, Vietnamese.
  - "Low quality" list: Afrikaans (speech + text), Dzongkha (text only).
  - Nepali, Swahili, Burmese, Sinhala and Malay are not listed.

### 2.2 Google
- Pixel 6 (2021-10-19, 9to5Google, https://9to5google.com/2021/10/19/pixel-6-live-translate/):
  - Live Translate runs on Tensor with downloaded models and works offline.
  - Assistant Interpreter Mode offline only for English, German and Japanese (48 languages online).
- Pixel 10 Voice Translate for phone calls (Google blog 2025-08-20,
  https://blog.google/products/pixel/google-pixel-10-ai-features-updates/):
  - "Through Tensor G5, our on-device AI translates your call in real time in what sounds like each
    speaker's voice."
  - English <-> es, de, ja, fr, hi, it, pt, sv, ru, id.
  - Android Authority hands-on (2025-09-19, https://www.androidauthority.com/pixel-10-voice-translate-review-3598387/):
    "not instant"; "You have to speak quite slowly and pause"; works without internet once language packs
    are downloaded. No seconds measured.
- Google Translate Live mode offline (Beebom 2026-09-16,
  https://gadgets.beebom.com/news/google-translates-live-mode-now-works-offline-supports-more-languages):
  - Pixel 9 / 10 / 11 only.
  - 10 languages, each only paired with English: hi, fr, de, pt, it, es, id, ja, ru, sv.
    Pairs of two non-English languages need data.
  - No latency claims.
- SimulTron, Google Research (arXiv 2406.02133, June 2024; https://arxiv.org/html/2406.02133v1):
  - Model: streaming Translatotron-style direct S2ST (conformer encoder, wait-k attention, streaming vocoder).
  - Deployed on a Pixel 7 Pro with TFLite and int8 dynamic-range quantisation.
  - Streaming configs: per-frame latency 8-18 ms, RTF 1.4-3.1x (frame length / processing time),
    size 148-259 MB, memory 335-562 MB.
  - Encoder int8 4 ms vs fp32 8 ms.
  - Conversational es->en BLEU: cascade 58.8, Translatotron 2 offline 55.6, SimulTron offline 57.4,
    real time k=50 (~1 s) 47.8, k=100 (~2 s) 50.0, k=150 (~3 s) 51.2.
  - MuST-C en->es: SimulTron k=125 BLEU 14.6 at 1.1 s latency, vs iTTS 13.5 at 1.8 s.
  - Derived: going from offline to ~1 s delay costs 57.4 - 47.8 = 9.6 BLEU.
  - No public weights.

### 2.3 Apple Live Translation (iOS 26, 2025)
- Requirements: iPhone 15 Pro or later, iOS 26+, Apple Intelligence on, AirPods 4 (ANC) / 5 / Pro 2 /
  Pro 3 / Max 2.
- "all processing takes place on your iPhone" once the language models are downloaded.
  https://support.apple.com/en-sg/123185 . Newsroom 2025-09: "on-device processing".
  https://www.apple.com/newsroom/2025/09/new-apple-intelligence-features-are-available-today/
- Languages (https://www.apple.com/ios/feature-availability/, fetched 2026-12-16):
  - AirPods (speech): zh-Hans, zh-Hant, en-GB, en-US, fr-FR, de-DE, it, ja, ko, pt-BR, es-ES.
  - Phone/FaceTime: about the same set.
  - Messages (text): adds da, nl, no, sv, tr, vi, etc.
  - Of our targets: French for speech; Vietnamese for text in Messages only.
- No latency number published.

### 2.4 Samsung Galaxy AI Interpreter
- Interpreter "allows you to translate face-to-face conversations without Wi-Fi or data". Language packs
  may need downloading.
  https://www.samsung.com/ae/support/mobile-devices/galaxy-ai-languages-usage-guide/ (updated 2026-07-01)
- Interpreter language list (https://www.samsung.com/sa_en/support/mobile-devices/how-to-set-up-and-use-the-interpreter-app-on-the-galaxy-s24/,
  updated 2026-04-12), 20 entries:
  - ar, id, zh (Hans/Hant), nl, en (AU/IN/UK/US), fr (CA/FR), de, hi, it, ja, ko, pl, pt (BR/PT), ro,
    ru, es (MX/ES/US), sv, th, tr, vi.
  - Of our targets: French and Vietnamese.
- No latency figures.
- One 2026 secondary report says Malay was added to Galaxy AI. It was not seen on the Interpreter list
  above (unverified).

### 2.5 Meta Ray-Ban / Oakley Meta AI glasses
- Offline live translation with downloaded packs: English, Spanish, French, Italian, Portuguese, German
  (Meta pages). Meta Ray-Ban Display: en, fr, it, es.
  https://www.meta.com/help/ai-glasses/955732293123641/ , https://www.meta.com/ai-glasses/real-time-translation/
- Latency:
  - "cut round trip latency from over five seconds down to 2.7 seconds": a company claim relayed by
    https://www.finallyoffline.com/article/ray-ban-meta-glasses-translate-in-27-seconds-now-mrbninsp
    It does not say online or offline. Low confidence.
  - A research synthesis (not a test) gives about 2-4 s:
    https://www.visiblecompute.com/blog/smart-glasses-live-translation-tested/ (2026-08-05).

### 2.6 Windows 11 Live Captions translation (Copilot+ PCs, NPU >= 40 TOPS)
- On-device. Translates 40+ languages into English and 27 into Chinese (Simplified). It does not
  translate English into our targets.
  https://support.microsoft.com/windows/b52da59c-14b8-4031-aeeb-f6a47e6055df ,
  https://blogs.windows.com/windows-insider/2024/12/18/releasing-real-time-translation-in-live-captions-to-more-copilot-pcs-in-the-dev-channel/

### 2.7 WhisperKit (Argmax; on-device ASR on Apple devices, not translation)
- 0.46 s latency, 2.2% WER (abstract). https://arxiv.org/abs/2507.10860

---------------------------------------------------------------------------------------------------

## 3. Dedicated translator devices

### 3.1 Useful Sensors (now Moonshine AI) "Torre"
- Launched October 2024. Dual-screen tablet for face-to-face English <-> Spanish subtitles.
- ASR (Moonshine) and translation run entirely on the device's CPU ("fairly beefy CPU", not named) and
  it is "completely air-gapped".
- Pilot in a school district where about 1,000 of 10,000 students are non-English speakers.
- No latency numbers.
  EE Times 2025-04-24: https://www.eetimes.com/pete-warden-speech-to-intent-is-the-missing-piece-for-ai-agents/
- Pete Warden 2024-10-21: "The speed of Moonshine means we can offer almost instant translations as
  people are talking"; "five times faster than Whisper on ten second audio clips".
  https://petewarden.com/2024/10/21/introducing-moonshine-the-new-state-of-the-art-for-speech-to-text/
- Text output only (subtitles); no TTS mentioned.

### 3.2 Timekettle
- NEW T1 handheld (PR Newswire 2025-05-28,
  https://www.prnewswire.com/news-releases/timekettle-enthullt-den-neuen-t1-ai-translator-vor-das-schnellste-offline-ubersetzungsgerat-der-welt-302467246.html):
  - Vendor claims: "AI edge model" with "0.2 seconds" response, 90% offline accuracy, 31 offline pairs
    (up from 13), USD 299.
  - Hardware: 115 g, 4" 540x1080 screen, 3-4 h use.
  - The SoC is not disclosed.
- Current product page: "44 Offline Language Packs", "AI edge small model", "World's Fastest Offline
  Translation Device". https://www.timekettle.co/pages/t1
- Independent views (SEARCH SNIPPET ONLY):
  - The Register found offline mode "slightly sluggish" (via a secondary review site).
  - A Timekettle blog says the old T1's offline delay was > 3 s.
- W4 Pro earbuds (SEARCH SNIPPET ONLY): 13 -> 25 offline pairs, "Delay ~0.2 s" spec (vendor).
- Offline pair list not obtained, so coverage of our targets is unknown.

### 3.3 Pocketalk
- S2 / S2 Plus white paper: voice and text are sent to (unnamed) cloud translation engines; 90 voice
  languages; no offline mode described.
  https://pocketalk.com/pocketalk-s2-s2plus-white-paper
- A Pocketalk FAQ answered "No" to offline use (search snippet; the page is now disabled/404).

### 3.4 Vasco
- Offline mode only on the Vasco Translator Q1: "download your required languages before you leave",
  "optimized specifically for European languages", in-house models. No accuracy or latency numbers for
  offline mode. https://vasco-translator.com/vasco-innovations
- V4: built-in SIM, online.

---------------------------------------------------------------------------------------------------

## 4. End-to-end / simultaneous S2ST research models

### 4.1 Meta Seamless
- SeamlessStreaming:
  - 2.5B parameters.
  - 101 speech-input, 96 text-output, 36 speech-output languages.
  - The HF card advises against CPU-only inference. https://huggingface.co/facebook/seamless-streaming
  - Meta claim: "around two seconds of latency" (blog 2023-11-30). https://ai.meta.com/blog/seamless-communication/
- SeamlessM4T v2 large: 2.3B; 101 speech in, 96 text in/out, 35 speech out.
  https://huggingface.co/facebook/seamless-m4t-v2-large
- Language table (https://github.com/facebookresearch/seamless_communication/blob/main/docs/m4t/README.md):
  - afr: Sp,Tx in / Tx out
  - fra: Sp,Tx / Sp,Tx
  - mya: Sp,Tx / Tx
  - npi: Sp,Tx / Tx
  - swh: Sp,Tx / Sp,Tx
  - urd: Sp,Tx / Sp,Tx
  - vie: Sp,Tx / Sp,Tx
  - zsm: Tx / Tx
  - sin and dzo: absent
- On-device UnitY-Small (experimental, PyTorch Mobile .ptl):
  https://github.com/facebookresearch/seamless_communication/blob/main/docs/m4t/on_device_README.md
  - 281M params, 747 MB, S2ST/S2TT/ASR for eng, fra, hin, por, spa. The S2T variant is 235M / 481 MB.
  - FLEURS: eng-por S2TT BLEU 21.54, S2ST ASR-BLEU 17.35. eng-spa 12.78 / 11.75.
  - English ASR WER 27.3%.
  - No phone latency published.

### 4.2 Kyutai Hibiki family (decoder-only, Mimi codec at 12.5 Hz)
- Hibiki (2.7B) and Hibiki-M (1.7B), fr->en only. arXiv 2502.03382, https://arxiv.org/html/2502.03382
  - Hibiki-M "remains faster than real-time along a minute of inference" on an iPhone 16 Pro, at batch
    size 2 (needed for classifier-free guidance). No numeric RTF or quantisation stated in the paper.
  - README: MLX-Swift implementation "tested on an iPhone 16 Pro"; "very much experimental".
    https://github.com/kyutai-labs/hibiki/blob/main/README.md
  - Table 2:

| System | Short-form (CVSS-C) End offset / LAAL (s) | Long-form (Audio-NTREX) End offset / LAAL (s) |
|---|---|---|
| StreamSpeech | 1.6 / 2.8 | N/A |
| Seamless | 1.4 / 2.8 | 1.6 / 4.2 |
| Hibiki-M (1.7B) | 2.8 / 3.5 | 2.3 / 5.5 |
| Hibiki (2.7B) | 2.9 / 3.4 | 2.7 / 5.0 |

  - Short-form BLEU columns as printed: Seamless 37.0/33.8, Hibiki-M 37.5/33.7, Hibiki 39.2/35.5.
- Hibiki-Zero (3B; 2026-02-12; arXiv 2602.11072, https://arxiv.org/html/2602.11072)
  - fr/es/pt/de (+ it via < 1000 h adaptation, 850 h) -> en only.
  - Licence CC BY-NC-SA 4.0. "batched inference 3x faster than real-time" on one H100.
    https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16
  - Short-form Europarl-ST LAAL: Hibiki-Zero 2.8 / 3.1 / 3.0 / 2.8 s (fr/es/pt/de) vs Seamless
    2.8 / 2.7 / 3.1 / 3.0 s. End offset 1.9-2.4 s vs Seamless 2.4-2.8 s.
  - Long-form LAAL: Hibiki-Zero 5.6-6.3 s vs Seamless 6.2-7.3 s.
  - fr ASR-BLEU (short-form): 34.6 vs Seamless 32.8.
- Third-party MLX port of Hibiki-Zero 3B (Soniqo, https://soniqo.audio/guides/audio-translate):
  - Apple M2 Max, MLX 4-bit: ~75 ms per step greedy and ~95 ms sampled, against an 80 ms frame budget.
  - Download size INT4 about 2.7 GB, INT8 about 3.9 GB.
- Derived feasibility on a Pi 5 (medium confidence; the Pi spec is assumed, not verified here):
  - A 12.5 Hz autoregressive step that touches about 2.7 GB of INT4 weights needs up to
    2.7 GB x 12.5/s = 33.75 GB/s of weight reads.
  - A Pi 5 with LPDDR4X-4267 on a 32-bit bus peaks at 4267e6 x 4 B = 17.1 GB/s in theory.
  - So the model cannot run in real time on a Pi 5 even at perfect bandwidth use. This matches the
    M2 Max result, which already uses ~75 of the 80 ms budget.
  - Beyond the hardware limits, Hibiki only translates X->en, so it does not match our direction.

### 4.3 What the latency metrics mean for "< 1 s"
- LAAL / LongYAAL / end offset measure lag against the source speech timeline, including the wait
  needed to see enough source context. The state of the art is 2.7-3.5 s LAAL on short-form material even
  on GPUs (Seamless, Hibiki, Hibiki-Zero), and 3.5-7.1 s LongYAAL on a Pi 5 for a one-target text cascade.
- Vendor "sub-second" figures (Timekettle 0.2 s; Moonshine 237-802 ms) are compute time after an
  end-of-speech decision. They exclude the endpointing silence: Voxxwire uses a 500 ms silence wait and
  Khyretos a 300 ms end-of-speech pause.

---------------------------------------------------------------------------------------------------

## 5. Coverage matrix for our 10 targets (what each prior-art system can output)

Legend: S = speech output, T = text output, - = not supported, ? = unknown.

| System | fr | vi | ur | sw | af | ne | ms | my | si | dz |
|---|---|---|---|---|---|---|---|---|---|---|
| Google Translate Live offline (Pixel 9-11, 2026-09) | S | - | - | - | - | - | - | - | - | - |
| Pixel 10 Voice Translate (on-device, calls) | S | - | - | - | - | - | - | - | - | - |
| Apple Live Translation (AirPods/Phone) | S | T (Messages only) | - | - | - | - | - | - | - | - |
| Samsung Interpreter (2026-04 list) | S | S | - | - | - | - | - | - | - | - |
| Meta glasses offline | S | - | - | - | - | - | - | - | - | - |
| Windows Live Captions | - (into en/zh only) | | | | | | | | | |
| RTranslator v2 (NLLB + system TTS) | S/T | S/T | S/T | - | S/T (low q.) | - | - | - | - | T (low q.) |
| SeamlessM4T v2 / SeamlessStreaming | S/T | S/T | S/T | S/T | T | T | T | T | - | - |
| Seamless UnitY-Small (on-device) | S/T | - | - | - | - | - | - | - | - | - |
| Hibiki / Hibiki-Zero | - (X->en only) | | | | | | | | | |
| SimulTron | - (es<->en) | | | | | | | | | |
| Torre | - (en<->es) | | | | | | | | | |
| Timekettle offline (31-44 pairs) | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Moonshine TTS (used by gemma-translator) | S | S | - | - | - | - | - | - | - | - |
| NLLB-200 (MT only) | T | T | T | T | T | T | T | T | T | T |

Derived: no commercial offline speech product covers more than 2 of the 10 targets (count from the rows
above). NLLB-200 is the only prior-art MT that covers all 10.

---------------------------------------------------------------------------------------------------

## 6. Derived implications (arithmetic shown; all inputs cited above)

- D1 NLLB x 10 serial on a Pi 5: 10 x 1.1 s = 11 s. Assumes the per-language cost matches arm_ps2's
  hi/ta figure and no cross-language batching.
- D2 Argos/LibreTranslate x 10 serial on a Pi 5: 10 x (2 to 3.3) s = 20-33 s.
- D3 LLM MT budget: at 7.5 tok/s (Gemma-4-E2B Q4_K_M, Pi 5), 1 s = 7.5 output tokens in total. That is
  0.75 tokens per language for 10 languages, before the ~1.6-2.0 s first-response cost.
  So LLM translation cannot meet < 1 s for 10 targets on a Pi 5 CPU.
- D4 Piper x 10 concurrent on a Pi 5: one tr medium voice runs at RTF 0.53 with threads unreported.
  - Ten concurrent voices need 10 x 0.53 = 5.3 real-time-equivalents.
  - If 0.53 was measured on all 4 cores, capacity is 1/0.53 = 1.9 concurrent voices.
  - If it was single-threaded with perfect 4-core scaling, capacity is 4/0.53 = 7.5 voices.
  - Either way, fewer than 10.
- D5 Computation penalty on a Pi 5 (StreamST): CA - CU = 1.38-2.84 s for a single target, vs 0.40-0.80 s
  on an i7-8650U laptop.
- D6 Pi 5 vs x86 calibration (StreamST, same software, 4 threads): Pi 5 takes 2.99-3.88x the wall time
  of an i7-8650U (Kaby Lake-R). Our proxy (i7-11800H, AVX-512 VNNI) is a newer and faster core, so the
  proxy-to-Pi ratio for int8 CTranslate2 work is probably >= this. That is a judgement; no direct
  measurement was found.
  Illustration only:
  - Parakeet's 8.8-11.8 CPU-s/min on the proxy x 2.99-3.88 = 26-46 CPU-s/min on a Pi 5, i.e. 11-19% of
    240 CPU-s/min (4 cores).
  - Nemotron's 22.5 CPU-s/min x 2.99-3.88 = 67-87 CPU-s/min, i.e. 28-36%.
  - Treat these as lower bounds because of the CPU-generation gap.
- D7 Hibiki-class on a Pi 5: 33.75 GB/s of required weight reads vs 17.1 GB/s theoretical. Infeasible
  (see 4.2).
- D8 SimulTron delay penalty: 57.4 -> 47.8 BLEU = -9.6 BLEU at ~1 s fixed delay; -6.2 at ~3 s
  (57.4 -> 51.2).
- D9 Jetson Orin NX vs Pi 5 (Offline AI Modules): LLM decode 3.8x, small ASR 65x, at 21-37 W vs about
  10 W.

---------------------------------------------------------------------------------------------------

## 7. Gaps / not found
- No published Bergamot/Marian-tiny throughput on a Raspberry Pi (any model, any pair).
- No published NLLB batched-across-target-languages latency on any ARM SBC.
- No independent latency test of Timekettle, Pixel, Apple, Samsung or Meta offline translation. All are
  qualitative or vendor claims.
- No prior art for English->{Nepali, Dzongkha, Sinhala, Burmese, Swahili, Malay, Afrikaans} SPEECH output
  on any edge device.
- No sherpa-onnx speech-translation demo on a Pi.
- Not covered (search budget exhausted): iFlytek translators, NVIDIA Jetson Riva S2ST demos, Hailo-10H
  Whisper on Pi measurements, Timekettle offline pair list.

## 8. Source list (all URLs used)
- https://github.com/fboglind/compute-aware-edge-StreamST
- https://raw.githubusercontent.com/fboglind/compute-aware-edge-StreamST/main/reports/report.pdf
- https://moonshine-voice.readthedocs.io/en/latest/moonshine-vs-whisper/
- https://moonshine-voice.readthedocs.io/en/latest/using/benchmarks/
- https://github.com/Jairik/clanka-bot/issues/2
- https://arxiv.org/html/2602.12241v1
- https://github.com/moonshine-ai/moonshine
- https://github.com/dharshan188/arm_ps2
- https://github.com/schematrix/HAS_Prepper_Disk/issues/6
- https://arxiv.org/abs/2609.30692 , https://arxiv.org/html/2609.30692
- https://arxiv.org/abs/2610.07026 , https://arxiv.org/html/2610.07026
- https://www.mdpi.com/2227-9709/13/2/19
- https://sumguy.com/libretranslate-local-translation/
- https://community.libretranslate.com/t/run-your-own-raspberry-pi-based-translation-service-with-libretranslate/507
- https://bugzilla.mozilla.org/show_bug.cgi?id=1829798
- https://bugzilla.mozilla.org/show_bug.cgi?id=1926100
- https://support.mozilla.org/kb/android-translation
- https://github.com/caweis/project-nomad/issues/54
- https://github.com/google-gemma/gemma-translator
- https://dronebotworkshop.com/gemma-translate/
- https://thenextweb.com/news/google-gemma-translator-offline-raspberry-pi-antigravity
- https://github.com/Thibaut-Fontaine/translater
- https://github.com/Khyretos/voice-translator
- https://learn.adafruit.com/local-models-for-translation-speech-wardrobe-on-pi-5/overview
- https://jxiv.jst.go.jp/index.php/jxiv/preprint/download/3482/8240/7661
- https://courses.grainger.illinois.edu/ece445/getfile.asp?id=24848 (login-gated; snippet only)
- https://cdn.jsdelivr.net/gh/k2-fsa/sherpa-onnx@master/README.md
- https://learn.arm.com/learning-paths/laptops-and-desktops/implementing-a-voice-translation-pipeline/how-to-1/
- https://github.com/niedev/RTranslator
- https://github.com/niedev/RTranslator/discussions/6
- https://news.ycombinator.com/item?id=40722317
- https://newreleases.io/project/github/niedev/RTranslator/release/3.0.0-beta1
- https://9to5google.com/2021/10/19/pixel-6-live-translate/
- https://blog.google/products/pixel/google-pixel-10-ai-features-updates/
- https://www.androidauthority.com/pixel-10-voice-translate-review-3598387/
- https://gadgets.beebom.com/news/google-translates-live-mode-now-works-offline-supports-more-languages
- https://arxiv.org/html/2406.02133v1
- https://support.apple.com/en-sg/123185
- https://www.apple.com/newsroom/2025/09/new-apple-intelligence-features-are-available-today/
- https://www.apple.com/ios/feature-availability/
- https://www.samsung.com/ae/support/mobile-devices/galaxy-ai-languages-usage-guide/
- https://www.samsung.com/sa_en/support/mobile-devices/how-to-set-up-and-use-the-interpreter-app-on-the-galaxy-s24/
- https://www.meta.com/help/ai-glasses/955732293123641/
- https://www.meta.com/ai-glasses/real-time-translation/
- https://www.finallyoffline.com/article/ray-ban-meta-glasses-translate-in-27-seconds-now-mrbninsp
- https://www.visiblecompute.com/blog/smart-glasses-live-translation-tested/
- https://support.microsoft.com/windows/b52da59c-14b8-4031-aeeb-f6a47e6055df
- https://blogs.windows.com/windows-insider/2024/12/18/releasing-real-time-translation-in-live-captions-to-more-copilot-pcs-in-the-dev-channel/
- https://arxiv.org/abs/2507.10860
- https://www.eetimes.com/pete-warden-speech-to-intent-is-the-missing-piece-for-ai-agents/
- https://petewarden.com/2024/10/21/introducing-moonshine-the-new-state-of-the-art-for-speech-to-text/
- https://www.prnewswire.com/news-releases/timekettle-enthullt-den-neuen-t1-ai-translator-vor-das-schnellste-offline-ubersetzungsgerat-der-welt-302467246.html
- https://www.timekettle.co/pages/t1
- https://pocketalk.com/pocketalk-s2-s2plus-white-paper
- https://vasco-translator.com/vasco-innovations
- https://huggingface.co/facebook/seamless-streaming
- https://huggingface.co/facebook/seamless-m4t-v2-large
- https://ai.meta.com/blog/seamless-communication/
- https://github.com/facebookresearch/seamless_communication/blob/main/docs/m4t/README.md
- https://github.com/facebookresearch/seamless_communication/blob/main/docs/m4t/on_device_README.md
- https://arxiv.org/html/2502.03382
- https://github.com/kyutai-labs/hibiki/blob/main/README.md
- https://huggingface.co/kyutai/hibiki-1b-pytorch-bf16
- https://arxiv.org/html/2602.11072
- https://huggingface.co/kyutai/hibiki-zero-3b-pytorch-bf16
- https://soniqo.audio/guides/audio-translate
