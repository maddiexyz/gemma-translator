# Offline TTS for the 10 target languages on a Raspberry Pi 5 (research notes)

Date of research: 2026-12-16. Scope: the TTS stage only (text in target language -> audio), offline, on a Pi 5 CPU, possibly
10 voices at once, plus the "let each listener's phone speak" fallback.

Rules used in these notes:
- Every speed number carries board / threads / model / date where the source gives them. "not stated" means the source does not say.
- Numbers I computed myself are marked **[derived]** with the arithmetic shown.
- "not found" means I looked and found no source.
- The web-search budget for this session ran out late in the work. Everything below comes from pages I fetched directly. A few
  remaining gaps (Android per-language offline voices for ur/af/sw/ms/my) are listed as open questions instead of being guessed.

---------------------------------------------------------------------------------------------------------------------------

## 0. Summary and what it means for the design

1. **Coverage (on-device, open models):** 9 of 10 languages have at least one neural, offline, CPU-friendly voice. **Dzongkha
   has only one: Meta MMS `facebook/mms-tts-dzo`** (CC-BY-NC 4.0, Bible-read speech, 16 kHz). eSpeak-NG has no Dzongkha (or
   Tibetan). Neither Android nor iOS has a Dzongkha voice.
2. **Piper (rhasspy/piper-voices, Dec 2026)** now covers **ne, ur, af, sw, fr, si, vi** (af_ZA and si_LK were added
   2026-11-28). It has **no voice for ms, my, dz**.
3. **MMS-TTS** covers **dzo, urd (3 scripts), swh, fra, zlm (Malay), mya, vie**. It has **no npi/nep (Nepali), no afr, no sin,
   and no zsm**. All MMS checkpoints are **CC-BY-NC 4.0**, so they are non-commercial only.
4. **The compute physics: an MMS voice costs about 5.7x a Piper-medium voice per second of audio** [derived, section 3.3]. MMS
   uses the full original-VITS HiFi-GAN decoder (512 channels, resblock 1). Piper medium/low use a 256-channel resblock-2
   decoder.
5. **All 10 on the Pi does not fit [derived]:** 7 Piper-medium voices (ne, ur, af, sw, fr, si, vi) need about 1.8-2.7 cores.
   3 MMS voices (dz, my, ms) need about 4.4-6.6 cores. That is 6.2-9.3 cores against 4 Cortex-A76 cores, before ASR and MT.
   Even with 10 Piper-architecture voices it is 2.6-3.9 cores (65-97% of the CPU).
6. **Escape hatches, in order of leverage:**
   1. **Phone-side TTS.** Send text over Wi-Fi and let each phone speak it with its system voice through the Web Speech API.
      This costs the Pi no CPU and no audio bandwidth.
      - iOS has voices for **fr, ms, ne, vi** (Apple feature-availability page).
      - Google TTS on Android lists **all except dz**. Offline local voices are verified only for **fr, ne, si, vi**
        (2018 device dump).
   2. **Phone-side Piper in the browser (WASM).** The Pi only serves the 15-77 MB model file once. Use this for languages that
      lack a system voice on the listener's phone.
   3. **Pi-side Piper only for the gaps**, plus MMS-dzo for Dzongkha.
   4. **Replace MMS with Piper-architecture student voices for dz/my/ms.** Piper 1.9 supports `phoneme_type rules|text`
      for languages with no espeak voice. This needs training data or distillation, and distilling from MMS may carry the NC
      licence.
7. **Latency.** Piper is per-sentence: the first audio comes only after the whole first sentence is synthesized.
   - Pi 4, Piper TTFA 0.8-1.2 s.
   - Pi 5 log: 0.46 s of inference for a 3.1 s utterance.
   - **piper1-gpl v1.9.0 (2026-12-03) adds encoder/decoder split streaming in libpiper:** "first sound after about 0.2 s
     regardless of sentence length". That was measured on an Apple M3; there is no Pi number.
   - sherpa-onnx gives a per-sentence callback (`max_num_sentences=1`).

---------------------------------------------------------------------------------------------------------------------------

## 1. Language -> options matrix

Legend: **C-OK** = listed as commercial-use OK in piper1-gpl `docs/COMMERCIAL_USE.md`. **NC** = non-commercial licence.
Sizes are fp32 `.onnx` bytes from `voices.json`. "sherpa pkg" = prebuilt `k2-fsa/sherpa-onnx` `tts-models` release asset
(tar.bz2 size; int8/fp16 variants exist where listed).
Pi speed for a Piper medium voice (22.05 kHz):
- Pi 4, 1 thread: RTF about 0.77-0.81 (sherpa-onnx).
- Pi 5 [derived]: RTF about 0.26-0.39 per thread.
- MMS voices: about 5.7x that [derived].

| Lang (NLLB) | Best Pi-side neural option(s) | Other offline options | Phone system TTS (offline) |
|---|---|---|---|
| **Nepali** (npi_Deva) | Piper `ne_NP-chitwan-medium` (1 spk, 22.05 kHz, 63.2 MB, CC0 data, C-OK). Piper `ne_NP-google-medium` (18 spk, 22.05 kHz, 76.8 MB, OpenSLR-43 CC-BY-SA, C-OK). Piper `ne_NP-google-x_low` (18 spk, **16 kHz, 27.7 MB**, C-OK). sherpa pkgs exist for all 3 (int8 15.0-23.6 MB). | eSpeak-NG `ne`. **No MMS** (npi/nep absent). | iOS: yes (Nepali). Android: yes, local voice `ne-np-x-nep-local` (2018 dump). |
| **Dzongkha** (dzo_Tibt) | **MMS `facebook/mms-tts-dzo` only**: VITS, 36.3M params, 16 kHz, char input (`is_uroman: false`, vocab 58), CC-BY-NC 4.0. Not prebuilt in sherpa; convert with sherpa's `vits-mms.py`. | Community fine-tunes on HF (`Norphel/dzo_female_tts_mms`, `etaidok/DZO_TTS_VITS`, `ingye/dzo_tts_v2`, `CiKells/dzo-tts`, `Namgyel123/DzongkhaTTS`...): no licence or data documented. HMM/HTS systems (DIT and NECTEC, 2008-2010; CST 2023 Griffin-Lim demo): not downloadable. **No eSpeak-NG.** | iOS: no. Android: no (Dzongkha not in the Google TTS list). |
| **Urdu** (urd_Arab) | Piper `ur_PK-fasih-medium` (MIT, 22.05 kHz, 64.8 MB, **v2 2026-10-30**; card: single-reviewer listening score 3.3/5, up from 2.1/5 for v1). Piper `ur_PK-aegis_female-medium` (MIT, 63.5 MB, no dataset documented). sherpa pkg only for fasih (int8 21.2 MB, built 2026-04-24, so before v2). | MMS `mms-tts-urd-script_arabic` (also `-script_devanagari`, `-script_latin`), CC-BY-NC. eSpeak-NG `ur`. | iOS: **no**. Android: listed (Urdu PK/IN); offline status not verified. |
| **Afrikaans** (afr_Latn) | Piper `af_ZA-google-medium` (9 spk, 22.05 kHz, 76.8 MB, OpenSLR-32 CC-BY-SA, C-OK, **added 2026-11-28**). No sherpa pkg yet; convert with the documented metadata script. | eSpeak-NG `af`. **No MMS** (afr absent). | iOS: **no**. Android: listed (af-ZA); offline status not verified. |
| **Swahili** (swh_Latn) | Piper `sw_CD-lanfrica-medium` (1 spk, 22.05 kHz, 63.2 MB; dataset licence "See URL", so **not** on the C-OK list). sherpa pkg (int8 21.1 MB). | MMS `mms-tts-swh` (NC). **KittenTTS 2 mini** (82M, 24 kHz, Apache-2.0; 16 languages incl. Swahili; no Pi speed published). Chatterbox-Multilingual (0.5B; too heavy). eSpeak-NG `sw`. | iOS: **no**. Android: listed (sw-KE); offline status not verified (2018 dump had the `sw` locale but no named voice). |
| **French** (fra_Latn) | Piper `fr_FR-siwis-medium` (CC-BY, C-OK). `fr_FR-upmc-medium` (2 spk, CC-BY-SA, C-OK). `fr_FR-mls-medium` (125 spk, C-OK). Smallest: `fr_FR-siwis-low` (**16 kHz, 28.1 MB**, but ryan-derived, so not C-OK). `fr_FR-tom-medium` is **44.1 kHz, AGPL**. Many sherpa pkgs (incl. `fr_FR-miro-high`, `tjiho-model1/2/3`). | MMS `mms-tts-fra` (sherpa `vits-mms-fra`, 107.7 MB). Kokoro `ff_siwis` (grade B-). Kitten 2 nano/mini. Pocket TTS. Supertonic 3. XTTS-v2. Chatterbox. eSpeak-NG `fr`. | iOS: yes. Android: yes (several `fr-fr-x-*-local` voices). |
| **Malay** (zsm_Latn) | **No Piper voice.** MMS `mms-tts-zlm` (Malay, char input, NC). There is no `mms-tts-zsm`. | mesolitica Malay VITS (`malay-VITS-multispeaker`, `VITS-osman`...; char input; licence not stated). Proxy hack: Piper `id_ID-news_tts-medium` (Indonesian, CC BY-NC-SA). Chatterbox (ms; too heavy). eSpeak-NG `ms`. | iOS: **yes** (Malay). Android: listed (ms-MY); offline status not verified. |
| **Burmese** (mya_Mymr) | **No Piper voice.** MMS `mms-tts-mya` (char input, `is_uroman: false`, NC; ONNX ports `233contentisContent/mms-tts-mya-onnx` (115 MB fp32) and `Phoonnx/vits-my_mm-mms-graphemes`). | Nara Mini v1 (`amkyawdev/zero-onnx-myanmar`: StyleTTS2-style, Apache-2.0, ~190 MB per voice, 24 kHz, 0.5-1 s per short sentence on an unnamed 4-thread desktop CPU, so too slow for a Pi ×10). Training data: OpenSLR-80 (Google, CC-BY-SA). eSpeak-NG `my`. | iOS: **no**. Android: listed (my-MM); offline status not verified. |
| **Sinhala** (sin_Sinh) | Piper `si_LK-google-medium` (11 spk, 22.05 kHz, 76.8 MB, OpenSLR-30 CC-BY-SA, C-OK, **added 2026-11-28**). Community Piper `chan4lk/piper-tts-sinhala` (MIT; Phoonnx int8 port 19.3 MB). | Dialog/UoM `dialoglk/SinhalaVITS-TTS-M2` (Coqui VITS, 22.05 kHz, MPL-2.0, ~100 min of data). **No MMS** (sin absent). eSpeak-NG `si`. | iOS: **no**. Android: yes, local voice `si-lk-x-sin-local` (2018 dump). |
| **Vietnamese** (vie_Latn) | Piper `vi_VN-vais1000-medium` (CC-BY 4.0, C-OK, 63.2 MB). `vi_VN-vivos-x_low` (65 spk, 16 kHz, 27.8 MB, **CC BY-NC-SA**). `vi_VN-25hours_single-low` (16 kHz, licence "Unknown"). sherpa pkgs for all 3. | MMS `mms-tts-vie` (NC). Supertonic 3 (vi). eSpeak-NG `vi` (+ central and south variants). | iOS: yes. Android: yes, local voice `vi-vn-x-gft-local` (2018 dump). |

The rest of the families:
- **Kokoro-82M** (Apache-2.0, 24 kHz): of the targets, French only (1 voice, `ff_siwis`, grade B-).
- **XTTS-v2** (CPML): French only (17 languages).
- **Chatterbox Multilingual** (MIT, 0.5B Llama backbone, 23 languages): French, Malay, Swahili.
- **Supertonic 3** (OpenRAIL-M model, ~99M params, 31 languages): French, Vietnamese.
- **Pocket TTS** (Kyutai, ~100M, CC-BY-4.0): en/fr/de/pt/it/es.
- **KittenTTS 2**:
  - Nano and Pico (8 languages: en, de, es, it, pt, ru, hi, fr) and Mini (16 languages, incl. sw and fr) are Apache-2.0
    per their HF cards.
  - The 1.7B Ternary model is under the "Stellon Labs Community License".
  - The older KittenTTS v0.x ONNX models are English only (sherpa `kitten-*-en-*`).

---------------------------------------------------------------------------------------------------------------------------

## 2. Model family details

### 2.1 Piper (OHF-Voice/piper1-gpl + rhasspy/piper-voices)

- **Voices index:** https://huggingface.co/rhasspy/piper-voices/raw/main/voices.json. I read all 268k chars (3 passes) on
  2026-12-16. Voices for the target languages:
  - `af_ZA-google-medium` (9 spk, 76,768,179 B)
  - `ne_NP-chitwan-medium` (1 spk, 63,221,984 B), `ne_NP-google-medium` (18 spk, 76,786,611 B), `ne_NP-google-x_low`
    (18 spk, 27,693,157 B)
  - `fr_FR-gilles-low` (63,104,526 B), `fr_FR-mls-medium` (125 spk, 76,733,750 B), `fr_FR-mls_1840-low` (63,104,526 B),
    `fr_FR-siwis-low` (28,130,791 B), `fr_FR-siwis-medium` (63,221,984 B), `fr_FR-tom-medium` (63,511,038 B),
    `fr_FR-upmc-medium` (2 spk, 76,753,841 B)
  - `sw_CD-lanfrica-medium` (63,221,984 B)
  - `ur_PK-aegis_female-medium` (63,515,589 B), `ur_PK-fasih-medium` (64,832,023 B)
  - `si_LK-google-medium` (11 spk, 76,772,275 B)
  - `vi_VN-25hours_single-low` (63,104,526 B), `vi_VN-vais1000-medium` (63,221,984 B), `vi_VN-vivos-x_low` (65 spk,
    27,789,413 B)
  - **No `ms`, `my` or `dz` keys exist.**
  - Language families present: af, ar, bg, bn, ca, cs, cy, da, de, el, en, es, et, eu, fa, fi, fr, gu, he, hi, hu, hy, id,
    is, it, ja, ka, kk, kn, ko, ku, lb, lt, lv, ml, mr, ne, nl, no, pl, pt, ro, ru, si, sk, sl, sq, sr, sv, sw, ta, te, th,
    tr, uk, ur, uz, vi, zh.
- **2026 changes** (HF commit history, https://huggingface.co/rhasspy/piper-voices/commits/main):
  - af_ZA-google added Nov 28; si_LK-google added Nov 28.
  - ne_NP-google retrained Nov 23; ne_NP-chitwan retrained Nov 9.
  - ur_PK fasih v2 Oct 30.
  - sw_CD-lanfrica retrained from the rdh base Nov 11; vi_VN-vais1000 regenerated Nov 20; fr_FR-upmc retrained Nov 30;
    fr_FR-siwis retrained Nov 9.
  - Bulk retrain Nov 9 (cf910fb): voices moved off the lessac base onto rdh/hifi_tts_92 bases, with defaults
    noise_scale 0.5 / noise_w 0.333.
  - Retrained cards say "Requires Piper 1.5 or higher".
- **Model cards:** `https://huggingface.co/rhasspy/piper-voices/raw/main/<lang>/<locale>/<voice>/<tier>/MODEL_CARD`
  | Voice | Data and licence | Sample rate | Training base |
  |---|---|---|---|
  | si_LK-google-medium | OpenSLR 30, CC BY-SA 4.0. espeak prenasal marks ⁿ ᵐ ᵑ mapped to n m ŋ IDs | 22.05 kHz | hifi_tts_92 base, MRD + SDP |
  | af_ZA-google-medium | OpenSLR 32, CC BY-SA 4.0, English lines filtered out | 22.05 kHz | hifi_tts_92 base |
  | ur_PK-fasih-medium | MIT. v2: ~11,998 clips (~15 h) by one speaker from `nzgnzg73/Urdu_Audio-Realistic`. v1: `mahwizzzz/UAT` | 22.05 kHz | v1 fine-tuned from hi_IN-rohan-medium; v2 trained on an Apple M4 Mac mini CPU; listening check 3.3/5 vs 2.1/5 (one reviewer, 10 sentences) |
  | ur_PK-aegis_female-medium | MIT, dataset not stated | 22.05 kHz | not stated |
  | ne_NP-chitwan-medium | OHF-Voice voice-datasets, CC0 | 22.05 kHz | rdh (nl_BE) base |
  | ne_NP-google-medium | OpenSLR 43, CC-BY-SA-4.0, 18 spk | 22.05 kHz | hifi_tts_92 base |
  | ne_NP-google-x_low | OpenSLR 43 | 16 kHz | from scratch |
  | sw_CD-lanfrica-medium | lanfrica Kiswahili TTS dataset, licence "See URL" | 22.05 kHz | rdh base |
  | vi_VN-vais1000-medium | VAIS-1000, CC BY 4.0 | 22.05 kHz | hifi_tts_92 base |
  | vi_VN-vivos-x_low | VIVOS, CC BY-NC-SA 4.0 | 16 kHz | from scratch |
  | vi_VN-25hours_single-low | InfoRe, licence "Unknown" | 16 kHz | ryan-low base |
  | fr_FR-siwis-medium | SIWIS, CC-BY 4.0 | 22.05 kHz | hifi_tts_92 base |
  | fr_FR-siwis-low | SIWIS, CC-BY 4.0 | 16 kHz | ryan base |
  | fr_FR-upmc-medium | MaryTTS upmc, CC BY-SA 4.0 | 22.05 kHz | hifi_tts_92 base |
  | fr_FR-gilles-low | Kaggle, CC0 | 16 kHz | ryan base |
  | fr_FR-tom-medium | AGPLv3 | **44.1 kHz** | not stated |
  | id_ID-news_tts-medium | CC BY-NC-SA 4.0 | 22.05 kHz | hifi_tts_92 base |
- **Quality tiers** (legacy TRAINING.md, tag 2023.11.14-2):
  - "low = 16,000 Hz sample rate, smaller voice model"
  - "medium = 22,050 Hz sample rate, smaller voice model"
  - "high = 22,050 Hz sample rate, larger voice model"
  - x_low voices are 16 kHz (cards).
- **Architecture by tier** (legacy training code, `piper_train/__main__.py` + `vits/lightning.py`):
  - The default (medium/low) is hidden 192, filter 768, 6 layers, and a decoder with resblock "2", kernels (3,5,7),
    upsample rates (8,8,4), **upsample_initial_channel 256**.
  - `x-low` sets hidden/inter 96 and filter 384, and keeps the same decoder.
  - `high` switches to resblock "1", kernels (3,7,11), upsample (8,8,2,2), **upsample_initial_channel 512**. That is the
    original VITS/HiFi-GAN-V1 decoder, the same as MMS.
  - [derived] Parameter estimates from fp32 file size (bytes/4): 63.2 MB ≈ 15.8M params; 27.7 MB ≈ 6.9M; 76.8 MB
    (multi-speaker) ≈ 19.2M.
- **piper1-gpl releases** (GitHub API, exact dates). Every release from v1.4.1 on ships manylinux **aarch64** wheels
  (`piper_tts-*-cp39-abi3-manylinux_2_17_aarch64...whl`).
  - v1.5.0 2026-07-17: adds the libpiper C++ CLI; training adds the MRD discriminator and UTMOS tracking.
  - v1.6.0 2026-07-23 and v1.6.1 2026-08-13: phonemizer additions (Hebrew via Nakdimon; g2pW via onnxruntime).
  - v1.7.0 2026-08-15: Japanese phonemizer; `piper_create_with_options()`.
  - v1.8.0 2026-09-04: Thai phonemizer.
  - **v1.9.0 2026-12-03:**
    - Package renamed to `piper_tts`.
    - **Rule-table phonemizer (`"phoneme_type": "rules"`) for languages with no usable espeak-ng voice** (xh, st, tn).
    - **libpiper streaming:** `python3 -m piper.split_voice_for_streaming model.onnx` writes encoder and decoder ONNX
      files; the decoder runs in overlapping chunks. "The first sound now comes after about 0.2 seconds regardless of the
      sentence length". Before, it was about 4 s for a 6 s sentence of a high voice on an Apple M3.
    - **libpiper now uses several intra-op threads**: "half of the hardware threads elsewhere, at most 4". The old single
      thread was "about three times slower than the Python API".
  - v1.9.1 2026-12-11: fixes an espeak-ng memory leak in long-running servers.
  - v1.9.2 2026-12-15.
- **Legacy piper C++** (`src/cpp/piper.cpp`):
  - Uses `GraphOptimizationLevel::ORT_DISABLE_ALL`, `DisableCpuMemArena`, `DisableMemPattern`.
  - `SetIntraOpNumThreads(1)` is commented out with the note "Slows down performance by ~2x". So it runs with the ORT default
    threads.
  - The RTF log times only `session.Run`; phonemization is excluded.
- **Training a missing language** (piper1-gpl docs/TRAINING.md):
  - Fine-tuning takes "about 2,000 epochs for under ~5 h of audio".
  - Per epoch, about 25 s per hour of audio on a 3090 (batch 24), or about 9 s + 4 s/h on an H100 (batch 48).
  - Phoneme types are `espeak` | `rules` | `text` | `phoneme_ids`.
  - [derived] 3 h of audio on a 3090: 75 s/epoch × 2000 = 41.7 h. On an H100: (9+12) s × 2000 = 11.7 h.
- **Commercial use** (docs/COMMERCIAL_USE.md):
  - "The Piper project grants no license over voice models."
  - Listed C-OK: ne_NP-chitwan-medium, ne_NP-google-medium, ne_NP-google-x_low, af_ZA-google-medium, fr_FR-siwis-medium,
    fr_FR-upmc-medium, fr_FR-mls-medium, vi_VN-vais1000-medium, si_LK-google-medium. hifi_tts_92-based voices need Hi-Fi TTS
    attribution.
  - Excluded: lessac- and ryan-derived voices, NC or undocumented datasets, and cards saying "See URL".
  - ur_PK, sw_CD and id_ID are not mentioned.

### 2.2 Meta MMS-TTS (facebook/mms-tts-*)

- **Language list:** https://dl.fbaipublicfiles.com/mms/tts/all-tts-languages.html has 1,143 entries / 1,107 ISO codes.
  - **Present:** dzo, urd-script_arabic, urd-script_devanagari, urd-script_latin, swh, fra, zlm, mya, vie.
  - **Absent:** npi, nep, afr, sin, zsm, swa, msa.
  - Cross-checked with the HF API (`huggingface.co/api/models?author=facebook&search=mms-tts-{a,n,s}`): no mms-tts-afr,
    no mms-tts-npi/nep, no mms-tts-sin. Model pages for those ids return 401 (missing repo).
- **Model card / config** (`mms-tts-dzo`; `mya` and `urd-script_arabic` are identical in size):
  - "36.3M params, F32", CC-BY-NC 4.0, Transformers ≥4.33 `VitsModel`.
  - Stochastic duration predictor, so output is non-deterministic and needs a fixed seed.
  - `config.json`: sampling_rate 16000, hidden 192, 6 layers, ffn 768, upsample_rates [8,8,2,2],
    **upsample_initial_channel 512**, resblock kernels [3,7,11], dilations [[1,3,5]]x3, posterior encoder 16 WaveNet layers
    (training only), vocab 58 (dzo).
  - `tokenizer_config.json`: `"is_uroman": false` for dzo, mya, urd-script_arabic, zlm, vie and swh. Input is native-script
    characters; no uroman needed.
- **Paper** (Pratap et al., arXiv 2305.13516, section 7):
  - One VITS per language. "Most of our hyperparameters are identical to the VITS model trained on LJSpeech", trained
    100K steps instead of 800K on 8 V100s.
  - Data is MMS-lab (mostly one New Testament recording per language, so a religious read-speech register with a single
    speaker).
  - Letters as input; uroman only for languages with ≥200 characters (Amharic, Gumuz, Korean, Sebat Bet Gurage, Tigrinya).
  - English ablation (Table 8): MMS-lab chars 100K gets MOS 3.58 / 3.45 / 3.34 (MMS-lab / LJS / FLEURS dev) vs natural
    3.89 / 3.96 / 3.37.
  - 61 FLEURS languages (Table 10): TTS CER 11.1 vs ref 9.2 in-domain and 11.3 vs 8.8 out-of-domain. MOS 3.51 vs 3.61
    in-domain.
  - Table 11: 85% of the 1,107 languages reach in-domain ASR CER ≤5.
- **On sherpa-onnx:**
  - Prebuilt only `vits-mms-{deu,eng,fra,nan,rus,spa,tha,ukr}` (107.7 MB tar.bz2 each, 2023-12-14).
  - The export recipe is https://k2-fsa.github.io/sherpa/onnx/tts/mms.html (`vits-mms.py`; it refuses uroman models, which
    none of ours are).

### 2.3 sherpa-onnx prebuilt TTS packages (release `tts-models`, 655 assets, queried via the GitHub API on 2026-12-16)

- `vits-piper-ne_NP-chitwan-medium` (67.2 MB; -fp16 35.9; -int8 21.2), `vits-piper-ne_NP-google-medium`
  (80.2; fp16 42.1; int8 23.6), `vits-piper-ne_NP-google-x_low` (33.2; fp16 19.7; int8 15.0). All 2026-07-20.
- `vits-piper-sw_CD-lanfrica-medium` (67.2; fp16 35.9; int8 21.1), 2025-12-02.
- `vits-piper-ur_PK-fasih-medium` (67.2; fp16 35.9; int8 21.2), 2026-04-24.
- `vits-piper-vi_VN-25hours_single-low` / `-vais1000-medium` / `-vivos-x_low` (int8 21.2 / 21.6 / 14.7 MB).
- `vits-piper-fr_FR-{gilles-low, miro-high, siwis-low, siwis-medium, tjiho-model1/2/3, tom-medium, upmc-medium}` (int8
  13.3-22.6 MB).
- `vits-mms-fra` (107.7 MB).
- **Not packaged** (convert yourself): af_ZA-google-medium, si_LK-google-medium, ur_PK-aegis_female-medium, and every MMS
  voice except fra.
- Other families: `kokoro-multi-lang-v1_0/1_1` (+int8 132-147 MB), `kitten-*-en-*` (English only), `matcha-icefall-*`
  (en, zh), `matcha-tts-fa_en-*`, `sherpa-onnx-supertonic-3-tts-int8-2026-05-11` (128.8 MB),
  `sherpa-onnx-pocket-tts(-int8)-2026-01-26`, `zipvoice` (zh-en).
- Piper -> sherpa conversion (https://k2-fsa.github.io/sherpa/onnx/tts/piper.html): a metadata script writes `tokens.txt`
  from `phoneme_id_map` and adds ONNX metadata. One `espeak-ng-data` directory serves all languages.
- **Streaming playback:** `python-api-examples/offline-tts-play.py` sets `max_num_sentences=1`. A
  `generated_audio_callback` fires per sentence and playback starts while generation continues. `--num-threads` defaults
  to 1.

### 2.4 eSpeak-NG (https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages.md, 136 languages/accents)

- **Supported:** `ne`, `ur`, `af`, `sw`, `fr` (+`fr-be`, `fr-ch`), `ms`, `my`, `si`, `vi` (+`vi-vn-x-central`,
  `vi-vn-x-south`).
- **Not supported: Dzongkha, Tibetan.**
- Uses:
  - Formant synthesis, a last-resort robotic fallback.
  - More importantly, Piper's phonemizer. **That is why there can be no espeak-based Piper Dzongkha voice.** Use
    piper1-gpl's `rules` or `text` phoneme types instead.
  - Picovoice reports ESpeak-NG at under 45 MB of memory.

### 2.5 Other families (coverage and why they lose on a Pi)

- **Kokoro-82M** (https://huggingface.co/hexgrad/Kokoro-82M):
  - Apache-2.0, 82M params, StyleTTS2 + ISTFTNet, 24 kHz. v1.0 (2025-01-27) has 8 languages / 54 voices.
  - VOICES.md: French has 1 voice, `ff_siwis`, "<11 hours", grade B-. No other targets.
  - Pi 4 (sherpa-onnx): RTF 7.635 / 4.470 / 3.430 / 3.191 at 1/2/3/4 threads (multi-lang v1_0). funwithagents Pi 4
    (2026-10-29): kokoro v1.0-int8 runs at 0.23x real time with TTFA 15,149 ms.
- **XTTS-v2** (https://huggingface.co/coqui/XTTS-v2): 17 languages, French only among the targets, CPML licence, 24 kHz.
  Apple M4 CPU: 1.43x real time (tts-bench), so not viable ×10 on a Pi.
- **Chatterbox Multilingual** (https://huggingface.co/ResembleAI/chatterbox): 23 languages incl. **French, Malay, Swahili**,
  0.5B Llama backbone, MIT. M4 CPU: Chatterbox 0.37x real time, Turbo 1.14x (tts-bench), so not viable on a Pi.
- **Supertonic 3** (https://huggingface.co/Supertone/supertonic-3): 31 languages incl. fr and vi, ~99M params, OpenRAIL-M.
  M4 CPU: 4.81x RTFx vs Piper 32.14x. [derived] That is about 6.7x Piper's compute.
- **Pocket TTS** (https://huggingface.co/kyutai/pocket-tts): 6 languages incl. French, ~100M, CC-BY-4.0, "~200ms to get
  the first audio chunk", ~6x real time on an M4 with 2 cores. funwithagents Pi 4 @1.5 GHz: the 100M model runs at **0.14x
  real time**. The English-only 2M variant runs at 1.02x with TTFA ~200 ms.
- **KittenTTS** (https://github.com/KittenML/KittenTTS):
  - KittenTTS 2: Pico 7M / Nano 17M (8 languages incl. fr), Mini 82M (16 languages incl. **sw**, fr), Ternary 1.7B
    (20+ languages). 24 kHz. Nano and Mini HF cards say Apache-2.0.
  - No Pi numbers for v2.
  - v0.1 nano on a **Pi 5**: "3 seconds to generate 5 seconds of audio" (RTF 0.6, all 4 cores, C/ORT, Aug 2025, issue #40).
  - Picovoice (Ryzen 7 5700X): Kitten Nano 0.8 INT8 core-hour ratio 3.1x vs Piper 0.35x.

### 2.6 Language-specific sources

- **Dzongkha:**
  - MMS-dzo (above).
  - HF community fine-tunes, all 36.3M or 83M VITS with empty model cards: `ingye/finetuned-mms-tts-dzo`,
    `ingye/dzo_tts_v2`, `thinley2001/finetuned-mms-tts-dzo`, `Norphel/dzo_female_tts_mms`, `yelniht/Dzo_TTS_VITS`,
    `etaidok/DZO_TTS_VITS`, `CiKells/dzo-tts`, `Namgyel123/DzongkhaTTS`.
  - CST Bhutan NLP Griffin-Lim TTS demo (https://nlp.cst.edu.bt/tts/, ©2023): no downloads, no metrics.
  - DIT Bhutan + NECTEC HMM/HTS system (2008-2010). The search-result summary gave MOS 3.19 vs natural 3.93; the PDF link
    https://tech.gov.bt/sites/default/files/OCOCOSDA2008_final.pdf now returns 404, so **low confidence**.
  - Related HF assets: Dzongkha ASR models and `caffsean/*dzongkha-to-romanized` T5 transliterators. The transliterators
    could feed a Roman-script phonemizer; this is an unvalidated idea.
- **Sinhala:**
  - Piper si_LK-google-medium.
  - `Phoonnx/vits-si-chan4lk-espeak` (from `chan4lk/piper-tts-sinhala`, MIT, 22.05 kHz, fp32 63.5 MB / int8 19.3 MB, peak
    RSS 278.8 / 242.1 MB). **x86 RTF (Ryzen 5 7600, 4 threads): fp32 0.022, int8 0.067, so int8 was 3x slower.**
  - `dialoglk/SinhalaVITS-TTS-M2` (MPL-2.0, Coqui VITS, 22.05 kHz, ~2 h single male speaker, romanizes internally).
- **Burmese:**
  - MMS-mya and its ONNX ports.
  - `amkyawdev/zero-onnx-myanmar` (Nara Mini v1, Apache-2.0, 4 voices, ~190 MB each, 24 kHz).
  - `amkyawdev/azero-vc-lite-v0.1` (the author says the audio is unintelligible).
  - OpenSLR-80 Burmese crowdsourced TTS data (Google, CC-BY-SA 4.0), usable for training a Piper `my` voice since espeak
    has `my`.
- **Malay:**
  - MMS-zlm.
  - mesolitica VITS family (`mesolitica/malay-VITS-multispeaker`: 3 speakers, char input, trained on
    `mesolitica/Malaysian-TTS`; licence not stated; runs through malaya-speech).
  - mesolitica F5-TTS models are CC-BY-NC and too heavy.

---------------------------------------------------------------------------------------------------------------------------

## 3. Speed evidence

### 3.1 Measured numbers (verbatim from sources)

| Board / CPU | Runtime, threads | Model | Result | Date | Source |
|---|---|---|---|---|---|
| Raspberry Pi 4 Model B Rev 1.5 | sherpa-onnx, 1/2/3/4 thr | vits-piper-en_US-lessac-medium (22.05 kHz, 61 MB) | RTF 0.774 / 0.482 / 0.390 / 0.357 | page ©2022-2026 | sherpa rtf.html |
| same | same | vits-piper-en_US-libritts_r-medium (904 spk, 75 MB) | RTF 0.790 / 0.493 / 0.392 / 0.357 | | sherpa |
| same | same | vits-piper-en_US-glados (22.05 kHz) | RTF 0.812 / 0.480 / 0.391 / 0.349 | | sherpa |
| same | same | **vits-ljs** (original VITS, the same generator config as MMS, 22.05 kHz, 109 MB) | **RTF 6.057 / 3.517 / 2.535 / 2.206** | | sherpa |
| same | same | vits-vctk (116 MB) | RTF 6.079 / 3.483 / 2.537 / 2.226 | | sherpa |
| same | same | vits-icefall-zh-aishell3 (8 kHz) | RTF 0.365 / 0.220 / 0.171 / 0.156 | | sherpa |
| same | same | matcha-icefall-en_US-ljspeech | RTF 0.941 / 0.561 / 0.451 / 0.411 | | sherpa |
| same | same | kokoro-multi-lang-v1_0 | RTF 7.635 / 4.470 / 3.430 / 3.191 | | sherpa |
| Raspberry Pi 4 (4 GB) | legacy Piper ONNX, threads not stated | Piper low / medium / high | RTF 0.494 / 0.803 / **5.307** (PyTorch: 0.819 / 1.255 / 8.081) | 2023-04-10 | rhasspy/piper#33 |
| Ryzen 5950X | same | low / medium / high | RTF 0.019 / 0.030 / 0.082 | 2023-04-10 | piper#33 |
| Raspberry Pi 4 @1.5 GHz, daemon stopped, median of 10 | piper, uncapped threads / 2 threads | en_US-lessac-low | 4.02x real time (TTFA 797 ms, 368 MB); 2 thr: 2.75x (TTFA 1137 ms) | 2026-10-29 | funwithagents findings.md |
| same | same | en_US-lessac-medium / ljspeech-medium | 3.10x (TTFA 943 ms, 413 MB) / 3.14x (TTFA 1201 ms); ljspeech 2 thr: 2.08x (TTFA 1784 ms) | 2026-10-29 | same |
| same | same | pocket 100M / kokoro v1.0 int8 | 0.14x / 0.23x real time | 2026-10-29 | same |
| **Raspberry Pi 5** | legacy piper log format (threads not stated; legacy default is all cores) | Piper, voice not stated | **RTF 0.148 (infer 0.462 s for 3.123 s of audio)**; wall time incl. load `real 0m0.935s` | 2025-04-14 | openconversational.ai forum |
| Raspberry Pi 5 | CKittenTTS (C, ORT), all 4 cores | KittenTTS nano v0.1 | 3 s per 5 s of audio (RTF 0.6) | 2025-08-16 | KittenTTS#40 |
| Raspberry Pi (model not stated) | Piper medium | | "1.6s of voice in a second" (RTF ≈ 0.63) | not stated | Home Assistant docs |
| Colab CPU (unspecified) | sherpa-onnx (likely), threads not stated | Piper fp32 / int8 / fp16 | RTF 0.276 / **0.523** / 0.192 (75 / 22 / 38 MB) | 2025-08-08 | KittenTTS#40 |
| Ryzen 5 7600, 4 thr | phoonnx / ORT 1.32 | Sinhala Piper (chan4lk) fp32 / int8 | RTF 0.022 / **0.067** | 2026 | Phoonnx card |
| Apple M4 (CPU) | tts-bench, warm | Piper / Kokoro / Supertonic 3 / XTTS-v2 / Chatterbox | 32.14x / 10.04x / 4.81x / 1.43x / 0.37x real time; Piper warm TTFA 208 ms | not stated | 5uck1ess tts-bench |
| Android phone, Chrome (WASM) | vits-web / onnxruntime-web | VCTK VITS (full-size) | RTF 1.1 ("a bit slower than the actual audio") | 2024-01-26 | rhasspy/piper#352 |
| Raspberry Pi 3B | ONNX | VITS | RTF 16.50 | 2022 | Nix-TTS (arXiv 2203.15643) |

Raspberry Pi 5 spec (https://www.raspberrypi.com/products/raspberry-pi-5/): "Broadcom BCM2712 2.4GHz quad-core 64-bit Arm
Cortex-A76", LPDDR4X-4267 (1/2/4/8/16 GB), "up to three times faster than the previous generation", dual-band 802.11ac
Wi-Fi, 5V/5A USB-C PD.

### 3.2 No Pi 5 number found for

- Piper by tier (x_low / low / medium / high) with a controlled thread count.
- Any MMS-TTS model on a Pi 4 or Pi 5.
- Piper int8 / fp16 on ARM.
- piper1-gpl 1.9 streaming TTFA on a Pi.
- Kitten 2 / Supertonic 3 / Pocket TTS on a Pi 5.
- Running 10 voices at once on any SBC.

### 3.3 Derived compute budget (all **[derived]**; assumption: Pi 5 per-core speed = 2-3x Pi 4 (vendor "up to 3x"; the forum Pi 5 medium-ish 0.148 vs funwithagents Pi 4 medium 0.32 gives ≈2.2x))

- **Piper medium, single thread, Pi 5:** 0.774 / (2…3) = **0.26-0.39 core-seconds per audio-second**.
- **MMS per audio-second:**
  - The generator is the same as vits-ljs (both use the LJSpeech VITS hyperparameters; see the MMS paper and config).
  - Scale to 16 kHz: 6.057 × 16000/22050 = **4.39 (Pi 4, 1 thr)**; 2.206 × 0.7256 = **1.60 (Pi 4, 4 thr)**.
  - Pi 5: **1.47-2.20 core-s/audio-s single-threaded.** At 4 threads, RTF is **0.53-0.80**, so one MMS voice alone uses
    53-80% of the whole Pi 5 just to keep up.
  - Ratio to Piper medium: 4.39 / 0.774 = **5.7x**.
- **10 languages all on the Pi** (1 audio-second per source-second per language):
  - 7 Piper-medium voices: 7 × 0.26-0.39 = 1.8-2.7 cores.
  - 3 MMS voices (dz, my, ms): 3 × 1.47-2.20 = 4.4-6.6 cores.
  - Total **6.2-9.3 cores vs 4 available: infeasible**.
- **10 Piper-architecture voices:** 10 × 0.26-0.39 = **2.6-3.9 cores = 65-97% of the Pi 5 CPU**, still before ASR and MT.
- **16 kHz voices (low/x_low) instead of medium:**
  - Measured low/medium ratio on Pi 4: 0.494/0.803 = 0.62 (piper#33) and 0.249/0.323 = 0.77 (funwithagents). The sample-rate
    ratio is 16000/22050 = 0.73, consistent with the decoder dominating the cost.
  - So 10 voices ≈ 1.6-3.0 cores (40-75%).
  - x_low shrinks only the encoder (hidden 96) and keeps the 256-channel decoder. **Hypothesis:** x_low ≈ low in speed.
    Not measured.
- **Thread scaling is poor** (Pi 4 sherpa: 1 → 4 threads gives only 0.774/0.357 = 2.17x). So N single-thread voices in
  parallel give more total throughput than 4-thread voices run one after another:
  - Pi 4: 4 × (1/0.774) = 5.2 audio-s/s vs 1/0.357 = 2.8 audio-s/s.
  - Memory-bandwidth contention when 10 sessions run at once: not measured.
- **Memory:** Piper process peak 360-413 MB on Pi 4 (funwithagents, Python). 10 separate processes ≈ 3.6-4.1 GB.
  10 voices × 63-77 MB fp32 weights ≈ 0.63-0.77 GB in one C++ process (sherpa-onnx), plus arenas.
- **Phone WASM:** full VITS (VCTK) RTF 1.1 on an Android phone. Assuming the Pi 4 cost ratio (full VITS / Piper medium =
  6.079/0.774 = 7.85) carries over, Piper medium in-browser ≈ 1.1/7.85 ≈ **0.14 RTF**, and MMS (16 kHz) ≈ 1.1 × 0.7256 ≈
  **0.80 RTF** on that phone.

---------------------------------------------------------------------------------------------------------------------------

## 4. Streaming and time-to-first-audio (TTFA)

- VITS (Piper and MMS) synthesizes a whole utterance at once. With per-sentence chunking, TTFA ≈ phonemize + synthesize the
  first sentence.
  - Pi 4: **TTFA 797-1201 ms** for Piper low/medium (funwithagents, uncapped threads, short text). Their "time to
    continuous audio" headline says Piper "starts at 0.8 to 1.2 s and stays robust".
  - Pi 5: 0.462 s of inference for 3.12 s of audio (forum).
- **piper1-gpl v1.9.0 libpiper decoder streaming:** "first sound now comes after about 0.2 seconds regardless of the
  sentence length". Measured on an Apple M3; the Pi value is not found.
  - Chunks overlap by more than the decoder receptive field, so the output equals the unsplit voice.
  - Chunk size adapts to decoder speed. Split fp16 voices are supported.
  - This is the key trick for a sub-1 s pipeline: the encoder, duration predictor and flow are cheap, and the HiFi-GAN decoder
    can be chunked.
- **sherpa-onnx:** per-sentence callback (`max_num_sentences=1`) with playback starting during generation. A long first
  sentence still delays the first audio, so split on clause punctuation upstream.
  - For Burmese (`။`), Dzongkha/Tibetan (`།`) and Urdu (`۔`), the splitter must know the native punctuation. This is an
    engineering note, not tested.
- Pocket TTS streams with a ~200 ms first chunk (Pi 4: ~200 ms for the English 2M variant), but its multilingual 100M model is
  0.14x real time on a Pi 4.

---------------------------------------------------------------------------------------------------------------------------

## 5. Phone-side fallback (listener phones synthesize locally)

- **Web Speech API `speechSynthesis`:**
  - MDN: "Baseline: Widely available... available across browsers since September 2018". `getVoices()` returns "all the
    available voices on the current device".
  - `SpeechSynthesisVoice.localService` is true for a local synthesizer and false for a remote service. Use it to reject
    network voices offline.
  - caniuse (2026-12-16): Chrome for Android 159 supported; Safari on iOS 7-27.2 and 27.3 supported; Samsung Internet 5-31
    supported; Firefox for Android 162 supported.
- **iOS** (Apple "iOS Feature Availability", section "Accessibility: VoiceOver, Live Speech, Read & Speak", fetched
  2026-12-16, 75 entries):
  - **Has French (Belgium, Canada, France), Malay, Nepali, Vietnamese (Vietnam).**
  - **Lacks Urdu, Afrikaans, Swahili, Burmese, Sinhala, Dzongkha.**
- **Android Google TTS ("Speech Services by Google" / "Speech Recognition & Synthesis")**, Wikipedia "Supported languages"
  list (uncited; page refs retrieved 2025-12-08):
  - **Lists Afrikaans (ZA), Burmese (MM), French (CA, FR), Malay (MY), Nepali (NP), Sinhala (LK), Swahili (KE), Urdu (PK,
    IN), Vietnamese (VN).**
  - **No Dzongkha.**
- **Offline (local) voice evidence on Android:**
  - The 2018-09-27 device dump (Des-Nerger/TtsExperiments) shows `ne-np-x-nep-local`, `si-lk-x-sin-local`,
    `vi-vn-x-gft-local` and several `fr-fr-x-*-local` voices (`requiresNetwork: false`), plus matching `-network` voices.
    The locale list included `sw` but no named sw voice. ur, af, ms and my did not appear (2018).
  - **Current offline status of ur/af/sw/ms/my voices: not verified.** Check on a device: Settings > Text-to-speech > Google
    > Install voice data, or check `voice.localService` in `getVoices()`.
- **Google Cloud TTS** (server-side, not on-device; static voice table grep): ur-IN (Standard, Wavenet, Chirp3-HD), af-ZA
  (Standard-A only), ms-MY, vi-VN, fr-FR. ne-NP, sw-KE, si-LK and my-MM were not found in the static page.
- **Browser Piper/VITS as a phone fallback:**
  - Feasible: sherpa-onnx has a TTS WASM build (https://k2-fsa.github.io/sherpa/onnx/tts/wasm/index.html). piper#352 lists
    the sherpa-onnx WASM module (~11.5 MB, 2024-02-08), vits-web, and piper-phonemize WASM.
  - Measured: full VITS on an Android phone in Chrome runs at RTF 1.1 (2024).
  - In 2024 an iOS OOM was reported over a public IP but not on the local network; the cause was not confirmed.

**Per-language phone coverage:**
- fr, ne, vi: iOS + Android.
- ms: iOS + Android (Android offline unverified).
- si: Android only.
- ur, af, sw, my: Android only, offline unverified.
- dz: none.

---------------------------------------------------------------------------------------------------------------------------

## 6. Licensing quick view

- **Commercial-OK Piper voices** (piper1-gpl list): ne (all 3), af_ZA-google-medium, fr_FR-siwis/upmc/mls-medium,
  vi_VN-vais1000-medium, si_LK-google-medium. CC-BY-SA voices carry attribution and share-alike; hifi_tts_92-based voices
  need Hi-Fi TTS credit.
- **MIT:** ur_PK-fasih-medium and ur_PK-aegis_female-medium (aegis has no dataset documented), chan4lk Sinhala.
- **Not on the C-OK list or NC:**
  - sw_CD-lanfrica ("See URL").
  - vi_VN-vivos-x_low (CC BY-NC-SA) and 25hours_single-low (Unknown).
  - fr_FR-siwis-low and gilles-low (ryan-derived).
  - fr_FR-tom-medium (AGPLv3).
  - id_ID-news_tts (CC BY-NC-SA).
- **MMS (dzo, mya, zlm, swh, urd, vie, fra): CC-BY-NC 4.0.** Students distilled from MMS output probably inherit NC risk.
- **Others:**
  - Kokoro Apache-2.0.
  - Kitten 2 nano/mini Apache-2.0 (HF cards); Ternary under the Stellon Labs Community License.
  - Chatterbox MIT.
  - XTTS-v2 CPML.
  - Supertonic 3 OpenRAIL-M.
  - Pocket TTS CC-BY-4.0.
  - Nara Mini v1 Apache-2.0.
  - Dialog Sinhala MPL-2.0.
- The piper1-gpl engine is GPL (repo name). Its licence text was not fetched here.

---------------------------------------------------------------------------------------------------------------------------

## 7. Candidate architectures for the TTS stage (ranked)

1. **Hybrid "text broadcast + phone TTS" first, Pi TTS only where needed.**
   - The Pi sends per-language text segments over Wi-Fi.
   - Each listener page uses `speechSynthesis` with a voice whose `lang` matches and `localService === true`.
   - If none is found, the page falls back to (a) a Pi-rendered audio stream, or (b) in-browser Piper WASM with the model
     served from the Pi.
   - Pi cost for phone-voiced languages: 0. Dzongkha always needs Pi-side (MMS) or WASM-MMS audio.
2. **Pi-side Piper bank** (sherpa-onnx C++ or libpiper 1.9):
   - One process, one ORT session per language, `intra_op_num_threads=1`, pinned to cores, per-clause synthesis.
   - Use libpiper split-decoder streaming to cut TTFA.
   - Voice picks:
     - ne_NP-google-x_low (16 kHz) or chitwan-medium
     - ur_PK-fasih-medium
     - af_ZA-google-medium
     - sw_CD-lanfrica-medium
     - fr_FR-siwis-low (16 kHz) or siwis-medium
     - si_LK-google-medium
     - vi_VN-vais1000-medium (or vivos-x_low if NC is OK)
3. **Dzongkha, Burmese, Malay:**
   - MMS ONNX (dzo, mya, zlm) only for languages that cannot go phone-side (dz for sure).
   - Plan to replace MMS with Piper-architecture voices:
     - my: train on OpenSLR-80 (espeak `my`).
     - ms: train on a permissively licensed Malay corpus, or use the phone (iOS has Malay).
     - dz: piper1-gpl `rules` / `text` phoneme type with a grapheme table, trained on a licensed corpus or (NC risk) on MMS
       outputs.
   - Gain [derived]: about 5.7x less compute per voice.
4. **Last-resort fallback:** eSpeak-NG `ms`/`my`/`sw`/`af`/`ur`/`si`/`ne`/`vi`/`fr`. Negligible CPU and robotic; no
   Dzongkha.
5. **Rejected for Pi ×10:** Kokoro, XTTS-v2, Chatterbox, Supertonic 3, Pocket-100M, Nara Mini, KittenTTS. Each costs 3-30x
   Piper per the numbers above.

---------------------------------------------------------------------------------------------------------------------------

## 8. Open questions / measurements to run on a real Pi 5

1. Single-thread RTF and TTFA on a Pi 5 for: ne_NP-google-x_low, fr_FR-siwis-low, a medium voice, and mms-tts-dzo ONNX.
   Measure fp32 vs fp16 vs int8 (int8 was 2-3x slower than fp32 on x86 in two measurements; ARM unknown) under sherpa-onnx
   and libpiper 1.9.
2. Throughput with 10 concurrent single-thread sessions on 4 A76 cores. How much do memory bandwidth and L2/L3 contention
   cost vs the ideal 4 × (1/RTF_1thr)?
3. libpiper 1.9 split-decoder streaming on a Pi 5: real first-chunk latency and underrun behaviour with 10 streams.
4. Do Piper-1.5-format voices (si_LK, af_ZA, retrained ne_NP) work in sherpa-onnx unchanged? sherpa's ne_NP packages
   (2026-07-20) predate the Nov 2026 retrains.
5. Android: are ur, af, sw, ms, my voices downloadable as local voices today? Test `getVoices()` with `localService`. Does
   Chrome Android expose all installed Google TTS voices to `speechSynthesis`? Is there a user-gesture requirement on iOS
   Safari before `speak()`? Not verified.
6. Quality: no per-language MOS or CER exists for most Piper voices (only the fasih 3.3/5 single-reviewer check) or for MMS
   on these languages. Run a CER loop (TTS -> Whisper/MMS ASR) per language, plus native listener checks. This matters most
   for dz, my, si and ur.
7. Is MMS-dzo intelligible on modern (non-Bible) Dzongkha text produced by NLLB, and how bad is the domain shift?
8. Licensing: is commercial use intended? If yes, MMS (dz, my, ms), sw_CD-lanfrica, vivos and id_ID are blocked or unclear,
   and Dzongkha has **no** commercially usable open TTS.

---------------------------------------------------------------------------------------------------------------------------

## 9. Sources (all fetched 2026-12-16 unless noted)

- Piper voices index: https://huggingface.co/rhasspy/piper-voices/raw/main/voices.json
- Piper voices commits: https://huggingface.co/rhasspy/piper-voices/commits/main
- Piper model cards: https://huggingface.co/rhasspy/piper-voices/raw/main/si/si_LK/google/medium/MODEL_CARD ;
  .../af/af_ZA/google/medium/MODEL_CARD ; .../ur/ur_PK/fasih/medium/MODEL_CARD ; .../ur/ur_PK/aegis_female/medium/MODEL_CARD ;
  .../ne/ne_NP/chitwan/medium/MODEL_CARD ; .../ne/ne_NP/google/medium/MODEL_CARD ; .../ne/ne_NP/google/x_low/MODEL_CARD ;
  .../sw/sw_CD/lanfrica/medium/MODEL_CARD ; .../vi/vi_VN/vais1000/medium/MODEL_CARD ; .../vi/vi_VN/vivos/x_low/MODEL_CARD ;
  .../vi/vi_VN/25hours_single/low/MODEL_CARD ; .../fr/fr_FR/siwis/medium/MODEL_CARD ; .../fr/fr_FR/siwis/low/MODEL_CARD ;
  .../fr/fr_FR/upmc/medium/MODEL_CARD ; .../fr/fr_FR/tom/medium/MODEL_CARD ; .../fr/fr_FR/gilles/low/MODEL_CARD ;
  .../id/id_ID/news_tts/medium/MODEL_CARD
- piper1-gpl releases: https://github.com/OHF-Voice/piper1-gpl/releases (API https://api.github.com/repos/OHF-Voice/piper1-gpl/releases)
- piper1-gpl docs: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md ;
  https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md ; https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/VOICES.md
- Legacy Piper: https://github.com/rhasspy/piper/blob/master/src/python/piper_train/__main__.py ;
  https://github.com/rhasspy/piper/blob/master/src/python/piper_train/vits/lightning.py ;
  https://github.com/rhasspy/piper/blob/master/src/cpp/piper.cpp ; https://github.com/rhasspy/piper/blob/2023.11.14-2/TRAINING.md ;
  https://github.com/rhasspy/piper/issues/33 ; https://github.com/rhasspy/piper/issues/352
- MMS: https://dl.fbaipublicfiles.com/mms/tts/all-tts-languages.html ; https://huggingface.co/facebook/mms-tts ;
  https://huggingface.co/facebook/mms-tts-dzo (+ /raw/main/config.json, /raw/main/tokenizer_config.json) ;
  https://huggingface.co/facebook/mms-tts-mya ; https://huggingface.co/facebook/mms-tts-urd-script_arabic ;
  https://huggingface.co/facebook/mms-tts-zlm ; https://huggingface.co/facebook/mms-tts-vie ; https://huggingface.co/facebook/mms-tts-swh ;
  HF API: https://huggingface.co/api/models?author=facebook&search=mms-tts-s (also -n, -a) ; paper https://arxiv.org/abs/2305.13516
- sherpa-onnx: https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models (API .../releases/tags/tts-models) ;
  https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/index.html ; https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/rtf.html ;
  https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html ; https://k2-fsa.github.io/sherpa/onnx/tts/mms.html ;
  https://k2-fsa.github.io/sherpa/onnx/tts/piper.html ; https://k2-fsa.github.io/sherpa/onnx/tts/wasm/index.html ;
  https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-tts-play.py
- eSpeak-NG: https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages.md
- Kokoro: https://huggingface.co/hexgrad/Kokoro-82M ; https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md
- Chatterbox: https://huggingface.co/ResembleAI/chatterbox
- XTTS-v2: https://huggingface.co/coqui/XTTS-v2
- Supertonic 3: https://huggingface.co/Supertone/supertonic-3
- KittenTTS: https://github.com/KittenML/KittenTTS ; https://huggingface.co/KittenML/kitten-tts-2-nano ;
  https://huggingface.co/KittenML/kitten-tts-2-mini ; https://github.com/KittenML/KittenTTS/issues/40
- Pocket TTS: https://huggingface.co/kyutai/pocket-tts
- Benchmarks: https://github.com/funwithagents/tts-engine/blob/main/benchmarks/results/20261029-1124_pi4-1500-nodaemon/findings.md ;
  https://github.com/funwithagents/tts-engine/pull/28 ; https://community.openconversational.ai/t/progress-with-local-tts/18215 ;
  https://www.home-assistant.io/voice_control/voice_remote_local_assistant/ ; https://5uck1ess.github.io/tts-bench/mac-default/speed.html ;
  https://picovoice.ai/docs/benchmark/tts/
- Unreliable (excluded from findings): https://notes.suhaib.in/docs/tech/latest/piper-vs-coqui-the-battle-for-speech-synthesis-on-the-raspberry-pi-5/
  (no method, internally inconsistent: "RTF 0.12 INT8 on Pi 5")
- Pi 5 spec: https://www.raspberrypi.com/products/raspberry-pi-5/
- Apple: https://www.apple.com/ios/feature-availability/ (section "Accessibility: VoiceOver, Live Speech, Read & Speak")
- Android: https://en.wikipedia.org/wiki/Speech_Recognition_%26_Synthesis (raw wikitext) ;
  https://github.com/Des-Nerger/TtsExperiments/blob/master/query_of_locales_and_voices.log (2018-09-27) ;
  https://support.google.com/accessibility/android/answer/6006983 ; Google Cloud TTS https://docs.cloud.google.com/text-to-speech/docs/voices
- Web Speech: https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis ;
  https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisVoice/localService ; https://caniuse.com/speech-synthesis
- Dzongkha: https://nlp.cst.edu.bt/tts/ ; https://tech.gov.bt/sites/default/files/OCOCOSDA2008_final.pdf (404 on 2026-12-16) ;
  HF: https://huggingface.co/Norphel/dzo_female_tts_mms , https://huggingface.co/etaidok/DZO_TTS_VITS ,
  https://huggingface.co/CiKells/dzo-tts , https://huggingface.co/Namgyel123/DzongkhaTTS
- Sinhala: https://huggingface.co/dialoglk/SinhalaVITS-TTS-M2 ; https://huggingface.co/Phoonnx/vits-si-chan4lk-espeak
- Burmese: https://huggingface.co/amkyawdev/zero-onnx-myanmar ; https://huggingface.co/Phoonnx/vits-my_mm-mms-graphemes ;
  https://huggingface.co/233contentisContent/mms-tts-mya-onnx ; https://openslr.org/80/
- Malay: https://huggingface.co/mesolitica/malay-VITS-multispeaker ; https://huggingface.co/mesolitica/VITS-osman
- Light vocoders: MB-iSTFT-VITS https://arxiv.org/abs/2210.15975 ("RTF 0.066 on an Intel Core i7 CPU, 4.1 times faster than
  VITS") ; Nix-TTS https://arxiv.org/abs/2203.15643 (5.23M params; 8.36x speedup on a Pi 3B vs its teacher)
