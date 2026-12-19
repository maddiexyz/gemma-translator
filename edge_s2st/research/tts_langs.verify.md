# tts_langs: adversarial fact-check

Date of checks: 2026-12-16. I checked every critical finding (19) and all 13 non-critical findings against primary sources: raw JSON/config files on Hugging Face, the GitHub release API, raw repo docs, vendor pages and the arXiv PDF (text extracted locally with pdftotext). Things to know about the method:
- The shared WebSearch budget ran out late in the session. The last checks used direct fetches of known primary URLs only, with no search-engine workarounds.
- The GitHub REST API also rate-limited me late on. Where that happened I used raw.githubusercontent.com or the web pages instead.

Status key: **verified** means independently re-found; **corrected** means a sub-claim or value differs (corrected value given); **refuted**; **unverifiable**.

## Verdict summary

| id | crit | status | one-line reason |
|---|---|---|---|
| piper-coverage-2026 | Y | verified | voices.json has 193 voices; 19 target-language voices exactly as listed; no ms/my/dz; commit dates match |
| mms-coverage | Y | verified | 1,143 language rows; dzo, urd-script_*, swh, fra, zlm, mya, vie present; npi/nep/afr/sin/zsm absent; HF API gives 401 for those ids |
| mms-arch-license | Y | verified | config.json/tokenizer_config.json/HF API match: 36.29M F32, CC-BY-NC-4.0, 16 kHz, LJS generator, is_uroman false, SDP true |
| dzongkha-gap | Y | verified | no espeak/Piper/iOS/Google voice; HF community dzo TTS repos have no licence or data; CST demo "All Rights Reserved" |
| espeak-coverage | Y | verified | languages.md: "136 languages and accents"; 9/10 present; no Dzongkha/Tibetan |
| piper-rules-phonemizer | Y | verified | v1.9.0 notes + TRAINING.md match (minor: phoneme_ids is `--data.data_type`, not a phoneme_type) |
| pi4-sherpa-piper-rtf | Y | verified | sherpa RTF table, "Raspberry Pi 4 Model B Rev 1.5", numbers identical |
| pi4-full-vits-rtf | Y | verified | sherpa vits-ljs/vctk numbers identical; piper #33 high ONNX 5.307; decoder hyperparameters = MMS |
| pi4-piper-tiers-2023 | Y | verified | synesthesiam 2023-04-10, Pi 4 4 GB, threads not stated, all 12 numbers match |
| pi4-funwithagents-2026 | Y | verified | findings.md + description.md: Pi 4 Rev 1.5 at 1.5 GHz cap, 2026-10-29, median of 10; all numbers match |
| pi5-piper-forum | Y | verified | mike99mac 2025-04-14; log line matches; voice and threads not stated |
| pi5-mms-derived | Y | verified (arithmetic) | inputs and arithmetic check out; caveats on the 3x upper bound and on throttling |
| pi5-10voice-budget | Y | verified (arithmetic) | all sums re-computed; same caveats |
| piper-streaming-v19 | Y | corrected (minor) | streaming/threads text verified; aarch64 wheels were already on PyPI for 1.3.0; latest is v1.9.2 |
| int8-slower-x86 | Y | verified | KittenTTS #40 (2025-08-08) and Phoonnx card numbers match |
| ios-voices | Y | verified (caveat) | 75 entries; fr/ms/ne/vi in; ur/af/sw/my/si/dz out; but Arabic is also absent, so the list may not be a full voice inventory |
| android-voices | Y | verified | Wikipedia list (no refs in that section); 2018 dump shows ne/si/vi/fr `-local`, requiresNetwork false |
| webspeech-support | Y | verified | MDN Baseline "since September 2018"; caniuse data matches |
| piper-commercial-list | Y | corrected | lanfrica is listed as a **non-commercial dataset**, not just "See URL"; fasih chain issue; pre-retrain copies (including all sherpa packages) do not qualify |
| piper-voice-specs | N | verified | byte sizes and sample rates match voices.json / .onnx.json / MODEL_CARDs |
| piper-decoder-arch | N | verified (nuance) | legacy code matches; "low" is not an architecture option (siwis-low is x_low-sized 28 MB; gilles-low is 63 MB) |
| sherpa-prebuilt | N | corrected | af_ZA **is** prebuilt (as a Mimic3 voice); every Piper package predates the late-2026 retrains; the fasih package is v1 |
| sherpa-sentence-callback | N | verified | `max_num_sentences=1`; `--num-threads` default 1 |
| mms-quality | N | verified | Tables 8, 10, 11 of arXiv 2305.13516 match |
| urdu-fasih-quality | N | verified | MODEL_CARD: 3.3/5 vs 2.1/5, 10 sentences, one blind reviewer |
| kokoro-langs | N | verified | Apache-2.0, v1.0 2025-01-27, French only (ff_siwis B-), Pi 4 RTF 7.635/3.191 |
| heavy-multilingual-models | N | corrected | the 0.37x M4-CPU row is "Chatterbox" (Apr 2025), not Chatterbox Multilingual; the other numbers match |
| kitten-tts | N | verified | cards (17M/8 langs incl. fr; 82M/16 langs incl. sw, fr; Apache-2.0); Pi 5 RTF 0.6; Picovoice 3.1x vs 0.35x |
| burmese-options | N | verified (partial) | licences/sizes match; Phoonnx repo moved to OpenVoiceOS-Model-Exports; desktop speed claim not checked |
| sinhala-malay-extra | N | verified | licences/sizes match (chan4lk MIT 63.5 MB; dialoglk MPL-2.0; mesolitica no licence) |
| phone-wasm-vits | N | corrected | the 1.1 RTF was a **Piper** WASM demo with "VCTK voice weights" (≈ Piper en_GB-vctk-medium), not full VITS, so the derived 0.14 is wrong |
| pi5-spec | N | verified | product page quotes match (adds 512 KB L2/core, 2 MB L3, PCIe 2.0 x1, "2–3×") |

## Per-finding notes

### piper-coverage-2026: verified
- I parsed `https://huggingface.co/rhasspy/piper-voices/raw/main/voices.json`: 193 voices, 59 language families.
- Target voices (ONNX bytes):
  - af_ZA-google-medium: 76,768,179
  - fr_FR: gilles-low 63,104,526; mls-medium 76,733,750; mls_1840-low; siwis-low 28,130,791; siwis-medium 63,221,984; tom-medium 63,511,038; upmc-medium 76,753,841
  - ne_NP: chitwan-medium 63,221,984; google-medium 76,786,611; google-x_low 27,693,157
  - si_LK-google-medium: 76,772,275
  - sw_CD-lanfrica-medium: 63,221,984
  - ur_PK: aegis_female-medium 63,515,589; fasih-medium 64,832,023
  - vi_VN: 25hours_single-low; vais1000-medium; vivos-x_low 27,789,413
- No ms, my or dz family.
- Commits (`https://huggingface.co/api/models/rhasspy/piper-voices/commits/main`):
  - 2026-11-28T01:32Z "Add af_ZA, gu_IN, kn_IN, ta_IN google and ar_JO clartts voices (medium)"
  - 2026-11-28T18:46Z "Add si_LK google voice and retrained hi_IN rohan (medium)"
  - 2026-10-30 "Update Urdu voice Fasih to v2 (ur_PK male, medium) (#112)"
- Also relevant: ne_NP google was retrained 2026-11-23 (hifi_tts_92), vi_VN vais1000 regenerated 2026-11-20 and fr_FR upmc retrained 2026-11-30. See the sherpa and commercial notes.

### mms-coverage: verified
- `https://dl.fbaipublicfiles.com/mms/tts/all-tts-languages.html` has 1,144 `<p>` lines: 1 header + 1,143 languages, so "1,143-entry" is correct.
- Present: dzo (Dzongkha); urd-script_arabic, urd-script_devanagari and urd-script_latin; swh; fra; zlm (Malay); mya; vie.
- Absent: npi, nep, afr, sin, zsm, swa, msa. No row's name contains "Nepal", "Afrikaans" or "Sinhala".
- HF API (`https://huggingface.co/api/models/facebook/mms-tts-<id>`) returns 401 for npi, nep, afr, sin and zsm, and 200 for dzo, mya, zlm, swh, vie, fra and urd-script_arabic.

### mms-arch-license: verified
- `mms-tts-dzo/raw/main/config.json`: sampling_rate 16000, hidden 192, 6 layers, upsample_initial_channel 512, resblock_kernel_sizes [3,7,11], upsample_rates [8,8,2,2], use_stochastic_duration_prediction true, noise_scale 0.667, noise_scale_duration 0.8.
- These are identical to the original VITS `configs/ljs_base.json` (`https://raw.githubusercontent.com/jaywalnut310/vits/main/configs/ljs_base.json`: 22050 Hz, hop 256, 192/192/768, resblock "1", [3,7,11], [8,8,2,2], 512).
- tokenizer_config `is_uroman: false` for dzo, mya, urd-script_arabic, zlm, vie, swh and fra.
- HF API: dzo 36,288,432 F32 params; mya 36,288,240; zlm 36,283,824; all `license:cc-by-nc-4.0`.
- The sherpa page (`https://k2-fsa.github.io/sherpa/onnx/tts/mms.html`) gives the `./vits-mms.py` export, which raises "We don't support uroman!". That is fine for these targets, since all are non-uroman.
- The release has vits-mms-fra at 107.7 MB. It is the only target-language MMS package (the others are deu, eng, nan, rus, spa, tha, ukr).

### dzongkha-gap: verified
- espeak-ng languages.md has no Dzongkha or Tibetan.
- piper-voices has no dz.
- Apple's list has no Dzongkha.
- The Wikipedia Google TTS list has no Dzongkha or Tibetan.
- HF API search "dzongkha" found TTS repos with no `license` and no `datasets` in their card data:
  - The researcher's list: Norphel/dzo_female_tts_mms, etaidok/DZO_TTS_VITS, CiKells/dzo-tts, Namgyel123/DzongkhaTTS, ingye/dzo_tts_v2 (gated: manual), ingye/finetuned-mms-tts-dzo
  - Also thinley2001/finetuned-mms-tts-dzo and yelniht/Dzo_TTS_VITS
  - All use the HF VITS file layout, so they are likely MMS fine-tunes that inherit NC.
- `https://nlp.cst.edu.bt/tts/`: Griffin-Lim vocoder, © 2023, "All Rights Reserved", no download.
- Extra leads (see missed facts):
  - GovTech Bhutan "Dzongkha NLP" (`https://dnlp.tech.gov.bt/about`) has a TTS trained on DCDD data. It is a web app "for testing purposes only", with no download or licence.
  - Zorig Melong Vol. 9 (2026), CST/RUB: a Tacotron2 Dzongkha TTS trained on about 10 h of native DCDD speech, plus 1,530 DCDD TTS audio-text pairs. Public release is not stated. `https://publication.cst.edu.bt/index.php/zm/article/download/202/170/409`

### espeak-coverage: verified
`https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/docs/languages.md` says "Development version of eSpeak NG supports 136 languages and accents". Rows found: af, my, fr-be, fr, fr-ch, ms, ne, si, sw, ur, vi-vn-x-central, vi, vi-vn-x-south. There is no dz/Dzongkha/Tibetan row. Piper TRAINING.md confirms that espeak-ng phonemization is the default.

### piper-rules-phonemizer: verified
- v1.9.0 (published 2026-12-03T19:57Z) notes, from `https://api.github.com/repos/OHF-Voice/piper1-gpl/releases/tags/v1.9.0`: "Add a rule-table phonemizer for languages without a usable espeak-ng voice: isiXhosa (xh), Sesotho (st) and Setswana (tn)".
- TRAINING.md (`https://raw.githubusercontent.com/OHF-Voice/piper1-gpl/main/docs/TRAINING.md`):
  - `--data.phoneme_type rules`
  - `--data.phoneme_type text`
  - `--data.data_type phoneme_ids` (this one is a data_type, not a phoneme_type)
  - Recipe: "A Piper checkpoint (fine-tune) | under ~5 h | 2,000"
  - "On a 3090 at batch 24, budget roughly 25 s per hour of audio per epoch"
- [derived] 3 h × 25 s × 2,000 = 150,000 s = 41.7 h. That matches the researcher.
- [derived] The same doc's H100 figure is "9 s plus 4 s per hour of audio" at batch 48. For 3 h: (9 + 12) × 2,000 = 42,000 s = 11.7 h.
- A Dzongkha rule table does not exist. It would have to be written (Tibetan-script G2P), or a custom id map supplied via `phoneme_ids`.

### pi4-sherpa-piper-rtf: verified
`https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/rtf.html` says "The following table lists the RTF of pre-trained models on Raspberry Pi 4 Model B Rev 1.5". RTF at 1 / 2 / 3 / 4 threads:

| Model | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| lessac-medium | 0.774 | 0.482 | 0.390 | 0.357 |
| libritts_r-medium | 0.790 | 0.493 | 0.392 | 0.357 |
| glados | 0.812 | 0.480 | 0.391 | 0.349 |
| aishell3 (8000 Hz per vits.html) | 0.365 | 0.220 | 0.171 | 0.156 |

- [derived] 0.774 / 0.357 = 2.17x scaling on 4 threads.
- The claim that "parallel single-thread sessions beat multi-threading" assumes no contention between 4 concurrent sessions. That has not been measured (shared 2 MB L3 and DRAM on a Pi 5).
- The sherpa page does not state the clock. Later Pi 4B revisions default to a 1.8 GHz turbo: config.txt docs, `arm_boost` "increases the default turbo-mode clock from 1.5 GHz to 1.8 GHz" (`https://www.raspberrypi.com/documentation/computers/config_txt.html`).

### pi4-full-vits-rtf: verified
- Same sherpa page:
  - ljspeech: 6.057 / 3.517 / 2.535 / 2.206 (109 MB)
  - VCTK: 6.079 / 3.483 / 2.537 / 2.226 (116 MB)
- vits.html says vits-ljs is "converted from pretrained_ljspeech.pth" (Jaehyeon Kim), 22050 Hz.
- piper #33: Rpi4 ONNX High 5.307.
- The legacy `__main__.py` "high" branch sets resblock "1", (3,7,11), (8,8,2,2), 512 and (16,16,4,4). That is the same decoder as VITS-LJS and MMS.

### pi4-piper-tiers-2023: verified
`https://github.com/rhasspy/piper/issues/33`, synesthesiam, 2023-04-10: "I tested on a Raspberry Pi 4 with 4GB of RAM, and an AMD Ryzen 9 5950X". Threads not stated.

| | Low | Med | High |
|---|---|---|---|
| Pi 4 ONNX | 0.494 | 0.803 | 5.307 |
| Pi 4 PyTorch | 0.819 | 1.255 | 8.081 |
| 5950X ONNX | 0.019 | 0.030 | 0.082 |

On the Pi 4, torch was 1.13.1 (follow-up dated 2023-04-12). [derived] 0.494 / 0.803 = 0.615 and 5.307 / 0.803 = 6.61.

### pi4-funwithagents-2026: verified
- findings.md (`https://github.com/funwithagents/tts-engine/blob/main/benchmarks/results/20261029-1124_pi4-1500-nodaemon/findings.md`):

| Entry | x real time | TTFA (ms) | Peak (MB) |
|---|---|---|---|
| lessac-low | 4.02 | 797 | 368 |
| lessac-low +t2 | 2.75 | 1137 | — |
| lessac-medium | 3.10 | 943 | 413 |
| ljspeech-medium | 3.14 | 1201 | — |
| ljspeech-medium +t2 | 2.08 | 1784 | — |
| kokoro v1.0-int8 | 0.23 | 15149 | — |
| pocket english_2026-10 (100M) | 0.14 | 1315 | 1275 |

- description.md (same folder):
  - "Raspberry Pi 4 Model B Rev 1.5 (BCM2711, 4× Cortex-A72)", "capped at 1.5 GHz" (arm_freq=1500, matching the CM4)
  - ondemand governor; heatsink, then a desk fan partway through
  - Debian 13, runs on 2026-10-29, 1 warm-up + 10 measured runs, daemon stopped
- Note: 1.5 GHz is below the 1.8 GHz turbo of a stock later-revision Pi 4B. These numbers therefore understate a stock Pi 4 by up to 1.2x in clock terms [derived 1.8/1.5].
- The same table has Phonon models with TTFA of 124-326 ms and 0.81-1.33x real time. Per `https://raw.githubusercontent.com/funwithagents/tts-engine/main/docs/modules/phonon.md`, Phonon English is Apache-2.0, but the multilingual 40M models are gated, CC BY-NC 4.0, and normalize only en/fr/de/es/pt. Not useful for the gap languages.

### pi5-piper-forum: verified
- `https://community.openconversational.ai/t/progress-with-local-tts/18215`, mike99mac, 2025-04-14: "Real-time factor: 0.1480162489283225 (infer=0.462267164 sec, audio=3.1230839002267574 sec)", "real 0m0.935s", "Loaded voice in 0.418249383 second(s)". Voice and threads not stated.
- [derived] 3.1230839002267574 s × 22,050 = 68,864 samples = 269 × 256 exactly. The voice is therefore a 22.05 kHz, hop-256 Piper voice (medium or high), not a 16 kHz low/x_low voice.
- [derived] 0.32 / 0.148 = 2.16x versus funwithagents lessac-medium. The Pi 4 there was capped at 1.5 GHz, and threads differ.
- I found no other Pi 5 Piper measurement. A blog's "INT8 RTF 0.12 on Pi 5" (notes.suhaib.in) has no source, so I discarded it.

### pi5-mms-derived: verified (arithmetic)
- Re-computed:
  - 6.057 × 16000/22050 = 4.395
  - 2.206 × 0.7256 = 1.601
  - 4.395/3 = 1.465 and 4.395/2 = 2.197
  - 1.601/3 = 0.534 and 1.601/2 = 0.800
  - 4.395/0.774 = 5.68
- Inputs verified: the sherpa table; MMS = VITS-LJS hyperparameters with the same hop of 256; Pi 5 "2–3×" on the product page.
- Caveats:
  - Raspberry Pi's "2–3×" is a whole-board marketing figure. CNX's 7-zip result is "about double the performance of the previous generation". The only Pi 5 TTS point gives about 2.2x. Treat 2x as the supported end; 3x is not measured for per-core NN throughput.
  - Sustained all-core load throttles a heatsink-only Pi 5 to 1.5 GHz (−37.5% clock, see the missed facts).
  - Cross-check: the 2023 Piper high/medium ratio of 6.61 × 0.7256 gives 4.8x MMS/Piper-medium, a bit below 5.7x.

### pi5-10voice-budget: verified (arithmetic)
- Re-computed:
  - 0.774/3 = 0.258 and 0.774/2 = 0.387
  - 7 Piper voices: 1.81-2.71 cores
  - 3 MMS voices: 3 × 1.465 = 4.39 to 3 × 2.197 = 6.59
  - Total 6.2-9.3 cores
  - 10 Piper voices: 2.58-3.87 cores
  - At 16 kHz: 2.58 × 0.62 = 1.60 to 3.87 × 0.77 = 2.98
- The 0.77 is funwithagents 3.10/4.02 = 0.771; the 0.62 is 0.494/0.803.
- Same caveats as above, plus two more:
  - It assumes the translated speech is as long as the source.
  - It assumes no contention between concurrent sessions.

### piper-streaming-v19: corrected (minor)
- The v1.9.0 notes confirm:
  - "Stream audio from libpiper for voices split into an encoder and a decoder"
  - "about 4 seconds for a 6 second sentence of a high voice used by VoiceOver on an Apple M3"
  - `python3 -m piper.split_voice_for_streaming model.onnx`
  - "The first sound now comes after about 0.2 seconds regardless of the sentence length"
  - libpiper "used a single intra-op thread, which made synthesis about three times slower than the Python API"
  - It now uses "half of the hardware threads elsewhere, at most 4"
- Corrections and additions:
  - (a) GitHub release assets carry aarch64 manylinux wheels from v1.4.1 on (none for v1.4.0 or v1.3.0). But PyPI already had `piper_tts-1.3.0-...manylinux_2_17_aarch64...whl` (`https://pypi.org/pypi/piper-tts/json`).
  - (b) The latest release is v1.9.2 (2026-12-15). v1.9.1 (2026-12-11) fixed an unbounded espeak-ng phonemizer leak of "about 160 bytes per clause" in long-running processes (#421), which matters for an always-on device.
  - (c) [derived] On a 4-thread Pi 5, libpiper defaults to 2 intra-op threads per voice. Set it to 1 when running many voices in parallel.
- No Pi TTFA for split voices was found.

### int8-slower-x86: verified
- `https://github.com/KittenML/KittenTTS/issues/40`, csukuangfj, 2025-08-08, Colab CPU (model and threads not stated in that table):
  - Piper float32: 0.276 (75 MB)
  - int8: 0.523 (22 MB)
  - float16: 0.192 (38 MB)
- `https://huggingface.co/Phoonnx/vits-si-chan4lk-espeak`: "Measured on AMD Ryzen 5 7600", median of 3, 4 threads: fp32 0.022, int8 0.067. Graphs are 63.5 MB and 19.3 MB.
- [derived] Ratios: 1.89x and 3.05x.
- Nuance: the Pi 5's A76 reports fphp, asimdhp and asimddp (see missed facts), so x86 int8/fp16 behaviour may not carry over.
- Indirect ARM data: VoicePing (2026-02-15) measured VITS LJS int8 at median RTF 2.023 on an iPad Pro 3rd gen (A12X). There is no fp32 counterpart, so it says nothing about the int8 gain.

### ios-voices: verified (with caveat)
- I parsed `https://www.apple.com/ios/feature-availability/`. "Accessibility: VoiceOver, Live Speech, Read & Speak" has 75 entries.
- Includes French (Belgium, Canada, France), Malay, Nepali and Vietnamese (Vietnam). Excludes Urdu, Afrikaans, Swahili, Burmese, Sinhala and Dzongkha.
- The macOS page has the same 75-entry list.
- Caveat: Arabic is also missing from this list. Apple's regional iOS 26 pages (search snippets) list Arabic under "VoiceOver, Live Speech, Spoken Content". So this list may not be a complete inventory of iOS voices, and coverage should be confirmed on a device.

### android-voices: verified
- Wikipedia raw wikitext (`https://en.wikipedia.org/w/index.php?title=Speech_Recognition_%26_Synthesis&action=raw`), "Supported languages" section, has 0 `<ref>` tags. It lists Afrikaans (South Africa), Burmese (Myanmar), French (Canada/France), Malay (Malaysia), Nepali (Nepal), Sinhala (Sri Lanka), Swahili (Kenya), Urdu (Pakistan, India) and Vietnamese. There is no Dzongkha.
- 2018 dump (`https://raw.githubusercontent.com/Des-Nerger/TtsExperiments/master/query_of_locales_and_voices.log`): ne-np-x-nep-local, si-lk-x-sin-local, vi-vn-x-gft-local and fr-fr-x-*-local all show `requiresNetwork: false`, but also the feature `notInstalled`.
- The repo's first commit is 2018-09-27.

### webspeech-support: verified
- MDN SpeechSynthesis and SpeechSynthesisVoice.localService: "Baseline Widely available ... since September 2018".
- localService "returns a boolean value indicating whether the voice is supplied by a local speech synthesizer service (true), or a remote ... (false)".
- caniuse raw JSON (`https://raw.githubusercontent.com/Fyrd/caniuse/main/features-json/speech-synthesis.json`): and_chr 159 y; ios_saf 7.0-7.1 … 27.3 y; samsung 5.0-5.4 … 31 y; and_ff 162 y.
- caniuse note 2: Chrome "stops playback after about 15 seconds" on some desktop platforms.
- Caveat: Safari on iOS can only use iOS system voices, so the 6 languages missing from the iOS list have no voice there.

### piper-commercial-list: corrected
- `https://raw.githubusercontent.com/OHF-Voice/piper1-gpl/main/docs/COMMERCIAL_USE.md`. All nine named voices are on the list:
  - rdh table: ne_NP-chitwan-medium (CC0)
  - hifi_tts_92 table: af_ZA-google-medium (CC BY-SA 4.0), fr_FR-siwis-medium (CC BY 4.0), fr_FR-upmc-medium (CC BY-SA 4.0), ne_NP-google-medium (CC BY-SA 4.0), si_LK-google-medium (CC BY-SA 4.0), vi_VN-vais1000-medium (CC BY 4.0)
  - from-scratch table: fr_FR-mls-medium (CC BY 4.0), ne_NP-google-x_low (CC BY-SA 4.0)
- Corrections:
  1. lanfrica is listed explicitly under "Non-commercial datasets, whatever the base. Examples are hfc_female, ... lanfrica and xiao_ya". Its MODEL_CARD license line does say "See URL", but the doc classifies it as NC.
  2. The doc says: "Many voices below were retrained in late 2026 ... A copy downloaded before the retrain is the old version and does not qualify".
     - Current file dates (HF tree API `?expand=true`): ne_NP-chitwan 2026-11-09, ne_NP-google-medium 2026-11-23, vi_VN-vais1000 2026-11-20, fr_FR-siwis-medium 2026-11-09, fr_FR-upmc 2026-11-30.
     - Every sherpa-onnx package of these voices is older (2025-12-02 to 2026-07-20), so it does not qualify.
  3. ur_PK is not on the list, as the researcher said. But fasih v1's base is the old "Hindi (hi_IN) medium (Rohan) checkpoint" from rhasspy/piper-checkpoints, and the doc excludes rohan under "Licenses that restrict your customers" (IIT Madras).
     - fasih v2's data is "used with the contributor's approval", with no licence stated.
     - aegis_female's card has no dataset or training information.
     - [derived from the doc's chain rule] Urdu has no clean commercial Piper voice.
- vi_VN-vivos-x_low "License: CC BY-NC-SA 4.0" and id_ID-news_tts "by-nc-sa/4.0" are confirmed from their MODEL_CARDs.

### piper-voice-specs: verified
- Byte sizes are as above.
- `.onnx.json` sample rates:
  - fr_FR-tom-medium: 44100
  - fr_FR-gilles-low: 16000
  - vi_VN-25hours_single-low: 16000
  - en_US-lessac-low: 16000
  - ne_NP-google-medium, si_LK-google-medium, af_ZA-google-medium: 22050, with `piper_version` 1.5.0
- tom card: "Samplerate: 44,100Hz", "License: AGPLv3".
- siwis-low card: 16 kHz, "Finetuned from U.S. English Ryan voice (low quality)".
- ne google x_low card: 16 kHz, OpenSLR-43, CC-BY-SA-4.0, "Trained from scratch".

### piper-decoder-arch: verified (nuance)
- Legacy `lightning.py` defaults: resblock "2", (3,5,7), upsample (8,8,4), initial channel 256, (16,16,8), hop 256, 22050 Hz, 192/192/768, 6 layers.
- `__main__.py`: x-low sets 96/96/384; high sets resblock "1", (3,7,11), (8,8,2,2), 512, (16,16,4,4).
- Nuance: `__main__.py` has no "low" option. Low-quality voices vary: fr_FR-siwis-low is 28.1 MB (x_low-sized), while fr_FR-gilles-low and vi_VN-25hours_single-low are 63.1 MB (medium-sized, 16 kHz).

### sherpa-prebuilt: corrected
- `https://api.github.com/repos/k2-fsa/sherpa-onnx/releases/tags/tts-models` has 655 assets. These match the claim:
  - vits-piper-ne_NP-* (2026-07-20)
  - sw_CD-lanfrica (2025-12-02)
  - ur_PK-fasih-medium (2026-04-24)
  - vi_VN ×3
  - fr_FR including miro-high and tjiho-model1/2/3
  - vits-mms-fra 107.7 MB
  - int8 13.3-23.6 MB, fp16 16.5-42.1 MB, fp32 26.5-80.4 MB
- Corrections:
  - (a) **vits-mimic3-af_ZA-google-nwu_low.tar.bz2 (80.0 MB, 2024-01-14)** exists, as do vits-mimic3-ne_NP-ne-google_low (79.9 MB) and vits-mimic3-vi_VN-vais1000_low (66.8 MB). Afrikaans therefore runs in sherpa without conversion today: 6/10 languages prebuilt (af, ne, sw, ur, vi, fr), not 5/10.
  - (b) Every Piper package predates the late-2026 retrains, so these are the old lessac-chain versions. The ur_PK-fasih package (2026-04-24) is v1, rated 2.1/5, not v2 (3.3/5).
  - (c) The retrained voices carry `piper_version` 1.5.0 and "Requires Piper 1.5 or higher". Whether they convert to sherpa is unverified.
- Not packaged: si_LK, ur_PK-aegis_female, and every MMS target except fra (confirmed).

### sherpa-sentence-callback: verified
In `https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/python-api-examples/offline-tts-play.py`, line 519 sets `max_num_sentences=1`; the callback docstring says "called whenever max_num_sentences sentences have been processed"; `--num-threads` defaults to 1.

### mms-quality: verified
arXiv 2305.13516 (text extracted with pdftotext):
- §7.1: "train each model for 100K steps using eight V100-GPUs".
- Text input: letters, with uroman only for Amharic, Gumuz, Korean, Sebat Bet Gurage and Tigrinya.
- Table 8, last row (100K, MMS-lab, chars): MOS 3.58 vs natural 3.89 on MMS-lab dev.
- Table 10: in-domain CER 11.1 vs ref 9.2, MOS 3.51 vs 3.61; out-of-domain CER 11.3 vs 8.8, MOS 3.52 vs 3.33.
- Table 11: 945/1,107 (85%) systems at TTS CER ≤ 5.

### urdu-fasih-quality: verified
The MODEL_CARD says:
- "Listening check: 3.3/5 vs 2.1/5 for v1 on the same 10 Urdu sentences (blind re-scoring by the CSUN 2027 paper's Urdu reviewer)".
- About 15 h, 11,998 clips, card licence MIT.

### kokoro-langs: verified
- HF README: `license: apache-2.0`; v1.0 "2025 Jan 27"; StyleTTS 2 + ISTFTNet.
- VOICES.md: French 1F, ff_siwis grade B-, "<11 hours".
- Pi 4 sherpa kokoro-multi-lang-v1_0: 7.635 (1 thread) and 3.191 (4 threads).

### heavy-multilingual-models: corrected
- `https://5uck1ess.github.io/tts-bench/mac-default/speed.html` (Apple M4, 10-core, 16 GB; no run date):
  - Piper CPU 32.14x
  - Supertonic 3 CPU 4.81x
  - Chatterbox Turbo CPU 1.14x
  - XTTS-v2 CPU 1.43x
  - Pocket-TTS v2.1.0 CPU 7.82x
- The 0.37x CPU row is "Chatterbox ... 1.2B Apr 2025", i.e. the original Chatterbox. Chatterbox Multilingual is not in that table.
- The Chatterbox card confirms Multilingual is MIT, 0.5B, 23 languages including Malay and Swahili.
- Supertonic 3 card: OpenRAIL-M, about 99M, 31 languages including fr and vi, but not ne, dz, ur, af, sw, ms, my or si.
- Pocket 100M on the 1.5 GHz Pi 4: 0.14x (funwithagents).

### kitten-tts: verified
- HF API/cards (both created 2026-11-13, Apache-2.0):
  - kitten-tts-2-nano: "17M parameters per language model, 8 languages", languages en, de, es, it, pt, ru, hi, fr; 24 kHz
  - kitten-tts-2-mini: "82M parameters, 16 languages", including sw and fr
- Pi 5: "In C on Raspberry PI (5) ... 3 seconds to generate 5 seconds of audio"; csukuangfj: "uses all 4 Cortex A76 CPUs to get an RTF at 0.6" (Aug 2025).
- Picovoice (`https://picovoice.ai/docs/benchmark/tts/`, "AMD Ryzen 7 5700X"): Piper 0.35x vs Kitten-TTS-Nano-0.8-INT8 3.1x core-hours per audio-hour.

### burmese-options: verified (partial)
- amkyawdev/zero-onnx-myanmar: Apache-2.0, created 2026-12-07; per voice, encoder 78.3 MB + decoder 111.7 MB = 190 MB.
- 233contentisContent/mms-tts-mya-onnx: CC-BY-NC-4.0, 114.3 MB.
- Phoonnx/vits-my_mm-mms-graphemes now resolves to OpenVoiceOS-Model-Exports/vits-my_mm-mms-graphemes (114.0 MB, CC-BY-NC-4.0).
- OpenSLR-80 (`https://openslr.org/80/`): "Crowdsourced high-quality Burmese speech data set", CC BY-SA 4.0, Google, female speakers only (my_mm_female.zip, 948 MB).
- Not checked: the "0.5-1 s per sentence" desktop speed.

### sinhala-malay-extra: verified
- chan4lk/piper-tts-sinhala: MIT, si_LK-sinhala-medium.onnx 63.5 MB.
- Phoonnx int8: 19.3 MB.
- dialoglk/SinhalaVITS-TTS-M2: MPL-2.0, 997.7 MB .pth checkpoint.
- mesolitica/malay-VITS-multispeaker: no licence in card data.
- id_ID-news_tts: by-nc-sa 4.0.

### phone-wasm-vits: corrected
- `https://github.com/rhasspy/piper/issues/352` ("Generating speech locally in the web browser"), lukestanley, 2024-01-26:
  - "When testing with the VCTK voice weights, I got a real-time factor of 0.79 on my PC in Firefox"
  - "Real-time factor was 1.1 on my Android phone in Chrome"
- The demo was https://piper.wide.video, "Piper Speech Synthesizer", which uses Piper code (the wide-video/piper fork).
- Piper's only VCTK voice is en_GB-vctk-medium (medium architecture, 76,972,979 bytes, 109 speakers, per voices.json). So the measured model was almost certainly a **Piper medium** voice, not full-size VITS.
- The derived "Piper medium in-browser ≈ 0.14 RTF" is therefore unsupported. The measurement says ≈ 1.1 on that (unnamed) phone with an early-2024 WASM build.
- [derived] MMS in-browser would be about 1.1 × (6.079/0.774) × (16000/22050) ≈ 6.3 RTF.
- Native apps are much faster. VoicePing (`https://voiceping-landingpage-prod.pages.dev/en/blog/research-offline-tts-eval/`, 2026-02-15) measured Piper ryan-low 0.077 and amy-low 0.076 median RTF on a "Samsung Galaxy S10, Android 12, API 31, 4 threads" with sherpa-onnx.

### pi5-spec: verified
`https://www.raspberrypi.com/products/raspberry-pi-5/`:
- "Broadcom BCM2712 2.4GHz quad-core 64-bit Arm Cortex-A76 CPU"
- "512KB per-core L2 caches and a 2MB shared L3 cache"
- "LPDDR4X-4267 SDRAM" (1/2/4/8/16 GB)
- "up to three times faster" (also "2–3×")
- "Dual-band 802.11ac Wi-Fi"
- "5V/5A DC power via USB-C, with Power Delivery support"
- "PCIe 2.0 x1"

## Decision-critical facts the researcher missed

1. **sherpa-onnx Piper packages are pre-retrain snapshots.**
   - Package dates: ne_NP chitwan/google-medium 2026-07-20; vi_VN-vais1000 2025-12-02; fr_FR siwis-medium/upmc 2025-12-05; sw_CD-lanfrica 2025-12-02; ur_PK-fasih 2026-04-24.
   - The piper-voices files were retrained 2026-11-09 to 2026-11-30; fasih v2 is from 2026-10-30.
   - COMMERCIAL_USE.md says pre-retrain copies do "not qualify". The sherpa fasih package is v1 (2.1/5 vs 3.3/5).
   - The current voices need "Piper 1.5 or higher" (piper_version 1.5.0), and sherpa compatibility is untested.
   - Sources: sherpa release API, HF tree `?expand=true`, COMMERCIAL_USE.md, fasih MODEL_CARD.
2. **Phone-side TTS has to be a native app.**
   - In-browser Piper measured RTF 1.1 on an Android phone in Chrome and 0.79 on a PC in Firefox (2024-01-26, Piper WASM demo, likely the en_GB-vctk-medium voice).
   - Native sherpa-onnx Piper-low reaches a median RTF of 0.076-0.077 on a 2019 Galaxy S10 with 4 threads (2026-02-15).
   - A web page cannot be counted on to synthesize in real time, and MMS in the browser is hopeless (about 6 RTF, derived).
3. **Pi 5 thermal and power limits.**
   - With only a heatsink, the CPU drops "as low as 1,500 MHz from the usual 2,400 Mhz" at 85°C. The active cooler stops throttling (peak 66°C at 28°C ambient).
   - Stressing all 4 cores draws 8.8 W at the wall.
   - 7-zip is about 2x the Pi 4.
   - Every derived Pi 5 budget therefore assumes active cooling. When throttled the clock falls 37.5% [derived 1.5/2.4].
   - Source: CNX Software Pi 5 review, 2023-11-05.
4. **The Pi 5 CPU has FP16 and int8 dot-product instructions; the x86 test machines did not.**
   - The BCM2712 `/proc/cpuinfo` features include `fphp asimdhp ... asimddp`, which are ARMv8.2 FP16 arithmetic and int8 dot product (CNX review).
   - The int8-slower results were measured on x86. They are not evidence about the A76: fp16 and int8 must be benchmarked on the Pi 5 itself.
5. **Urdu has no clean commercial Piper voice.**
   - fasih v1 was fine-tuned from the old hi_IN-rohan checkpoint, which COMMERCIAL_USE.md excludes (IIT Madras licence, "Licenses that restrict your customers").
   - fasih v2's data is "used with the contributor's approval", with no licence.
   - aegis_female documents no dataset.
   - The commercial gap list becomes sw, ur, my, ms and dz.
6. **A licensed Dzongkha corpus means working with Bhutan's government.**
   - DCDD-provided Dzongkha speech (about 10 h used for a CST Tacotron2; 1,530 DCDD TTS pairs) is described in Zorig Melong Vol. 9 (2026). No public release is stated.
   - GovTech Bhutan runs an official Dzongkha TTS web app ("testing purposes only", no download or licence).
   - So no open dz corpus exists for a Piper voice; it needs a data agreement with DCDD/GovTech.
7. **Mixed clocks across the Pi 4 datasets.**
   - funwithagents capped the Pi 4 at 1.5 GHz.
   - Later Pi 4B revisions turbo to 1.8 GHz (config.txt `arm_boost`), which probably applies to the sherpa Rev 1.5 table.
   - The two Pi 4 datasets are therefore up to 1.2x apart in clock. Pi 4 to Pi 5 ratios taken from funwithagents overstate the gain over a stock Pi 4.
8. **Use piper-tts v1.9.1 or later on an always-on device.**
   - v1.9.1 fixed an unbounded espeak-ng phonemizer leak (about 160 B per clause) in long-running processes.
   - libpiper defaults to min(4, half the hardware threads), which is 2 threads per voice on a Pi 5; set it to 1 for many parallel voices.

## Sources (all fetched 2026-12-16)
- https://huggingface.co/rhasspy/piper-voices/raw/main/voices.json
- https://huggingface.co/api/models/rhasspy/piper-voices/commits/main
- https://huggingface.co/api/models/rhasspy/piper-voices/tree/main/<path>?expand=true
- https://huggingface.co/rhasspy/piper-voices/raw/main/{sw/sw_CD/lanfrica/medium, vi/vi_VN/vivos/x_low, id/id_ID/news_tts/medium, ur/ur_PK/fasih/medium, ur/ur_PK/aegis_female/medium, ne/ne_NP/chitwan/medium, fr/fr_FR/tom/medium, fr/fr_FR/siwis/low, ne/ne_NP/google/x_low}/MODEL_CARD
- https://dl.fbaipublicfiles.com/mms/tts/all-tts-languages.html
- https://huggingface.co/facebook/mms-tts-dzo/raw/main/config.json and tokenizer_config.json (dzo, mya, urd-script_arabic, zlm, vie, swh, fra)
- https://huggingface.co/api/models/facebook/mms-tts-{dzo,mya,zlm,npi,nep,afr,sin,zsm,...}
- https://raw.githubusercontent.com/jaywalnut310/vits/main/configs/ljs_base.json
- https://k2-fsa.github.io/sherpa/onnx/tts/mms.html
- https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/rtf.html
- https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html
- https://api.github.com/repos/k2-fsa/sherpa-onnx/releases/tags/tts-models
- https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/master/python-api-examples/offline-tts-play.py
- https://github.com/rhasspy/piper/issues/33
- https://raw.githubusercontent.com/rhasspy/piper/master/src/python/piper_train/vits/lightning.py
- https://github.com/rhasspy/piper/blob/master/src/python/piper_train/__main__.py
- https://github.com/funwithagents/tts-engine/blob/main/benchmarks/results/20261029-1124_pi4-1500-nodaemon/findings.md and description.md
- https://raw.githubusercontent.com/funwithagents/tts-engine/main/docs/modules/phonon.md
- https://community.openconversational.ai/t/progress-with-local-tts/18215
- https://api.github.com/repos/OHF-Voice/piper1-gpl/releases (v1.9.0, v1.9.1, v1.9.2)
- https://raw.githubusercontent.com/OHF-Voice/piper1-gpl/main/docs/TRAINING.md
- https://raw.githubusercontent.com/OHF-Voice/piper1-gpl/main/docs/COMMERCIAL_USE.md
- https://pypi.org/pypi/piper-tts/json
- https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/docs/languages.md
- https://www.apple.com/ios/feature-availability/ ; https://www.apple.com/macos/feature-availability/
- https://en.wikipedia.org/w/index.php?title=Speech_Recognition_%26_Synthesis&action=raw
- https://raw.githubusercontent.com/Des-Nerger/TtsExperiments/master/query_of_locales_and_voices.log ; https://github.com/Des-Nerger/TtsExperiments/commits/master
- https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis ; https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisVoice/localService
- https://raw.githubusercontent.com/Fyrd/caniuse/main/features-json/speech-synthesis.json
- https://github.com/KittenML/KittenTTS/issues/40
- https://huggingface.co/Phoonnx/vits-si-chan4lk-espeak
- https://www.raspberrypi.com/products/raspberry-pi-5/
- https://www.raspberrypi.com/documentation/computers/config_txt.html
- https://www.cnx-software.com/2023/11/05/raspberry-pi-5-review-raspberry-pi-os-bookworm-benchmarks-power-consumption/
- https://arxiv.org/pdf/2305.13516
- https://huggingface.co/hexgrad/Kokoro-82M (README, VOICES.md)
- https://5uck1ess.github.io/tts-bench/mac-default/speed.html
- https://huggingface.co/ResembleAI/chatterbox (README)
- https://huggingface.co/Supertone/supertonic-3
- https://huggingface.co/KittenML/kitten-tts-2-nano ; https://huggingface.co/KittenML/kitten-tts-2-mini
- https://picovoice.ai/docs/benchmark/tts/
- https://github.com/rhasspy/piper/issues/352 ; https://piper.wide.video/ ; https://github.com/wide-video/piper
- https://voiceping-landingpage-prod.pages.dev/en/blog/research-offline-tts-eval/
- https://nlp.cst.edu.bt/tts/ ; https://dnlp.tech.gov.bt/about ; https://publication.cst.edu.bt/index.php/zm/article/download/202/170/409
- https://openslr.org/80/
- HF API: amkyawdev/zero-onnx-myanmar, 233contentisContent/mms-tts-mya-onnx, Phoonnx/vits-my_mm-mms-graphemes, mesolitica/malay-VITS-multispeaker, dialoglk/SinhalaVITS-TTS-M2, chan4lk/piper-tts-sinhala, and the Dzongkha community TTS repos listed above.
