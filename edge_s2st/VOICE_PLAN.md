# Lighter, licence-clean voices for Burmese, Malay and Dzongkha: scope and plan

Date: 2026-12-18. Branch `edge-s2st`, uncommitted. Nothing here has been trained yet.

**Labels:**
- **[M]** measured on our PC.
- **[R]** from published sources that the research workflow fetched and an independent verifier re-checked; "snippet" means only a search snippet was seen.
- **[P]** projected (arithmetic on [M] or [R] inputs, stated).
- **[E]** my effort estimate (judgement, not a measurement).

The source reports, with every URL and the verifier verdicts, are in `research/voice_replacement/` (see Sources at the end).

## Why replace MMS

The three languages use Meta MMS-TTS voices today. MMS is CC-BY-NC-4.0, so it is non-commercial. It needs about 19.3 billion multiply-adds per second of audio, against 2.7–3.0 for a Piper medium voice [M, `tts/compute.json`].

On the likely node, a Radxa Cubie A7Z, MMS cannot keep up:
- **The board** [R, Radxa product brief rev 1.3]: Allwinner A733 with 2× Cortex-A76 at up to 2.0 GHz and 6× A55; LPDDR4/4x from 1 to 16 GB; no audio jack (use I2S on the 40-pin header, or USB).
- **How fast an A733 A76 core is** [R, sbc-bench]: about 1.29–1.33× slower than a Pi 5 core.
- **MMS (int8 decoder, 128-frame streaming)** [P]: RTF 2.0–3.7 on one A76 core and about 1.2–2.3 on both. A node must stay below 0.79 for Burmese and 0.92 for Malay [R, from the speech-length ratios].
- **Piper medium** [P]: 0.54–0.98 on one A76 core and 0.32–0.61 on both. That is inside every keep-up limit if both A76 cores are used.
- All A7Z speeds are projections: no Piper or VITS measurement exists for any A733 board.

So a Piper-class voice per language fixes speed and licence together. The node runtime already supports such voices without code changes:
- `s2st/tts.py` loads any Piper voice.
- The installed `piper-tts` 1.9.2 supports `phoneme_type` "text" (raw Unicode characters) and "rules", besides eSpeak phonemes [M, checked in the image].

## What is common to all three (training route) [R]

- **Tooling.** Piper training lives in `OHF-Voice/piper1-gpl` (v1.9.2, 15 Dec 2026); `rhasspy/piper` was archived on 2025-10-06. Its TRAINING.md says to warm-start from a **medium** checkpoint, even one in another language.
- **Epochs by data size.** About 2,000 epochs for fine-tunes on under ~5 h (recent voices used 0.9–4 h); 650–850 epochs for 10–15 h; training from scratch needs 15–30 h of audio.
- **GPU time per epoch** (TRAINING.md): about 25 s per audio-hour on an RTX 3090 (batch 24), or 9 s + 4 s per audio-hour on an H100 (batch 48). 8 GB GPUs are reported to work.
- **Licence-clean base checkpoints:**
  - `nl_BE-rdh-medium`: CC0, the documented default base.
  - `en_US-hifi_tts_92-medium`: CC BY 4.0 data, checkpoint repo tagged MIT, for higher-pitched speakers. Caveat: fine-tunes must reuse its vowel-cluster setting.
  - Lessac-based voices are non-commercial; don't start from them.
- **Voice licences.** Piper's docs say the GPL covers only the engine code, and that whether a trained voice is a derivative of its data is "an unsettled legal question". The cautious practice is to ship a voice under its training data's licence.
- **Distilling from MMS output is not licence-clean.** Piper's synthetic-data precedent (the Basque voices) is clean only because its teacher was Apache-2.0. An MMS teacher (CC-BY-NC) does not qualify.
- **Free GPUs:**
  - Colab free: sessions of "at most 12 hours", with GPU type and limits unpublished (official FAQ).
  - Kaggle: 2× T4 at 30 h/week with 12 h sessions, per a third-party page dated 2026-11-28. Kaggle's own docs did not render.
  - No source gives T4 training speed against a 3090. Assuming 2–4× slower [assumption], one ~3–4 h voice needs about 85–230 T4-hours, or **4–8 weeks of Kaggle quota** with resume-from-checkpoint [P].
  - A community Urdu Piper voice was trained on free Colab by rotating accounts, and its quality was reported as distorted [R]. Rotating accounts likely breaks the terms of service; I don't recommend it.
- **Cheap paid GPU.** RunPod lists an RTX 3090 at $0.50/h, H100 PCIe at $2.89/h and SXM at $4.39/h [R, fetched by the verifier].
  - A 4 h fine-tune is about 57 h on a 3090 (about $29), or about 14 h on an H100 PCIe (about $41) [P, TRAINING.md formula].
  - At these prices a paid GPU is cheaper than the engineering time spent nursing free quotas.

## Burmese (my)

**Data** [R]:

| Source | Hours | Speakers | Format | Licence | Use for TTS |
|---|---|---|---|---|---|
| **OpenSLR SLR80** (Google, LREC 2020) | **4.11 h** total (computed from file sizes; 2,530 clips) | 20 female volunteers, aged 25–35 | 48 kHz, 16-bit, rented studio, Neumann KM 184, manual QC | **CC BY-SA 4.0** (commercial use allowed, attribution, share-alike) | **Yes, as a multi-speaker fine-tune.** Best single speaker (bur_7712) has only **33.0 min**; the top 5 together about 2.0 h; the smallest 2.3 min |
| amkyawdev/zero-vc-lite (built on SLR80 + FLEURS) | 3.25 h; **2.13 h** in the clearly licensed subset | 3 male + 3 female | resampled to 24 kHz, per-clip SNR and QC flags | CC BY-SA 4.0 (the subset excludes two unlicensed speakers) | Adds one male FLEURS voice (16 kHz) |
| FLEURS my_mm | about 10 h train | many, no speaker IDs | 16 kHz | CC BY 4.0 | Multi-speaker pretraining or evaluation only |
| UCSY corpora (PBC: 1 female, 3,800 utterances; UCSYSpoof: 3 female × 4,000, about 18.5 h) | as stated | — | 16 kHz | **Not public**, no licence found | Only via an agreement with UCSY |
| Common Voice my | 0 h | — | — | — | No |
| FCBH / Bible Brain audio | — | — | — | Offline use and copying prohibited | No |

Two Hugging Face mirrors of SLR80 carry wrong licences (MIT, CC BY 4.0). The original's CC BY-SA 4.0 applies.

**Existing weights** [R]:
- No commercially usable Burmese Piper or VITS voice exists.
- `amkyawdev/zero-lite-v1` has a 6-speaker Piper preview voice (20 epochs, "not natural yet") and an Apache-2.0 Burmese Piper fine-tuning kit. The kit warm-starts from a medium checkpoint, uses a 126-symbol character/coda phoneme map that bypasses eSpeak, and includes Colab/Kaggle notebooks. Its card claims a 2,000-epoch run takes about 10–12 h on an H100 (not verified).
- F5-Myanmar-TTS is CC BY-NC and 337M parameters.

**Phonemes.** Don't use eSpeak `my`. Its maintainer wrote in 2018 that the output "is still garbled" (issue #117, still open). The rules file has about 89 rules and the dictionary holds only the numbers 0–10, and the tone and rhyme phonemes are mostly unused. Use character input (`phoneme_type` text, as MMS does) or the kit's coda map [R].

**Route: fine-tune, multi-speaker.**
- Fine-tune Piper medium from `en_US-hifi_tts_92-medium` (CC BY 4.0) or `nl_BE-rdh-medium` (CC0) on all 20 SLR80 speakers, with character input. Then choose the best-sounding speaker ID; the speakers with the most data are bur_7712, bur_5903 and bur_5362.
- The input symbol set differs from the base checkpoint's, so warm-start the decoder and vocoder rather than the text encoder. Piper exposes `vocoder_warmstart_ckpt` for this.
- **Precedent:** Piper's Nepali, Sinhala and Afrikaans "google" voices were built exactly this way from crowdsourced OpenSLR multi-speaker sets. Two of them already ship here [R].

**Expected quality.** Like our `ne_NP-google-medium` and `si_LK-google-medium` voices: intelligible, a volunteer voice rather than a studio narrator. The open risk is tone and stacked-consonant errors from character input with 4 h of data. A native listener must judge it. The SLR80 paper's own parametric voice scored MOS 3.63 [R].

**Licence of the result.** CC BY-SA 4.0, the cautious reading, with attribution to Google/OpenSLR and the base checkpoint. Commercial use is allowed.

**eSpeak fallback today.**
- The `my` voice exists, runs at RTF 0.0027 [M, PC] and is bit-identical on arm64 [M, emulated].
- Intelligibility is likely poor, but unmeasured. No intelligibility study exists for eSpeak `my` [R].
- **Update 2026-12-18:** eSpeak NG 1.52.0 aborts ("buffer overflow detected", SIGABRT) on 3 of 13 Burmese benchmark sentences (one 104-character medium sentence and both long ones) [M, x86 container; results/node/espeak_my_crash.json]. As shipped it is not a safe Burmese fallback; see SIM_REPORT.md.

**Effort:**
- GPU [P]: about 57 h on a 3090 (about $29) or about 14 h on an H100 (about $41). On Kaggle's free tier, roughly 4–8 weeks.
- Engineering [E]: 5–8 days. That covers data preparation (download 948 MB, resample to 22.05 kHz, text normalisation, character set), one training run plus a fallback run, ONNX export and split, node test, and 1–2 h with a native listener.
- **Risk: medium.** The data exists and is licence-clean; character-input quality is the unknown.

## Malay (ms)

**Data** [R]:

| Source | Hours | Speakers | Format | Licence | Use for TTS |
|---|---|---|---|---|---|
| **Malaya-Speech "News"** (+ "Wattpad"), recorded by Husein Zolkepli | **3.01 h** (+ 0.15 h) | 1 male | 44.1 kHz, "mid-end mic" | "CC BY 4.0", but stated "for research purposes" | **Yes in size. Needs written permission for commercial use.** |
| Malaya-Speech "Wikipedia" (same speaker) | 3.4 h | 1 male | 44.1 kHz, "low-end mic" | same | Lower quality |
| FLEURS ms_my | about 12 h | many | 16 kHz | CC BY 4.0 | Multi-speaker only |
| Common Voice ms | 3.6 h scripted / 6.2 h spontaneous (snippet; one page now says "removed") | 24–27 | crowd | CC0 | No |
| DRC-TTS Malay studio corpus | 10.84 h (snippet) | 3 | — | availability unknown | Ask the authors |
| Yasmin, Osman, Malaysian-TTS (mesolitica) | 99–300 h per voice | synthetic | — | **Not clean.** Azure TTS output; or F5-TTS clones from Malaysian-F5-TTS-v2, which is CC-BY-NC and includes a cloned voice of a sitting politician | No |

OpenSLR has no Malay or Indonesian set. Piper has no Malay voice [R].

**Indonesian stand-in** [R]:
- `id_ID-news_tts-medium` exists in rhasspy/piper-voices. It is one female speaker, 22.05 kHz output, fine-tuned from hifi_tts_92, using eSpeak `id` phonemes.
- Its data (INDspeech_NEWS_TTS: 2,012 sentences, recorded at 16 kHz) is **CC BY-NC-SA 4.0**, so the voice is **non-commercial**, like MMS.
- It is fine for a listening test with a Malay speaker, not for shipping.
- eSpeak's Malay voice reuses the Indonesian phoneme table, with Malay spelling rules: final -a becomes a schwa in some contexts, and final -k a glottal stop. So the stand-in can probably be switched from `id` to `ms` phonemes in its config, for a more Malaysian reading. This is untested.
- Listeners will notice accent and prosody more than vocabulary, because the translator already outputs Malay text. Malay and Indonesian share one spelling (since 1972) and are generally mutually intelligible [R].

**Phonemes.** eSpeak `ms` works for training. It is the standard Piper route, with a 233-line rules file and a 703-entry dictionary [R].

**Route: fine-tune, single speaker.**
- Fine-tune Piper medium from `hifi_tts_92` (mind the vowel-cluster caveat) or `rdh`, on 2–4 h of one Malay speaker, phonemized with eSpeak `ms`.
- Data, in order of preference:
  - **(a)** Ask Husein Zolkepli / mesolitica in writing to allow commercial use of the 3.01 h News set. This is the cheapest option, but its audio quality hasn't been checked by ear.
  - **(b)** Commission 2–3 h of net clean audio from a Malay voice talent: about 4–8 recording days at 2–3 h of session per day [P]. No source gave talent fees.
  - **(c)** A single Common Voice contributor (CC0) has a Piper precedent in the Uzbek voice, but Malay Common Voice looks too small.

**Expected quality.** A normal Piper medium single-speaker voice, like our other seven, if the recording is clean.

**Licence of the result.** (a) CC BY 4.0 with attribution, if the author confirms; (b) whatever the recording contract says.

**eSpeak fallback today.**
- The `ms` voice exists, runs at RTF 0.0032 [M, PC], has an Indonesian accent, and its rules are unchanged since 2010 [R].
- The closest intelligibility data is for original eSpeak *Indonesian*, which uses the same phoneme table: 61% of words and 20% of sentences correct on semantically unpredictable sentences with 10 listeners. An Indonesian-specific system got 62% and 24% [R, 2011].
- Expect "usable but robotic". This is unmeasured for Malay.
- An MBROLA Malay voice (mb-ma1) sounds more natural but may not be used in sold products [R].

**Effort:**
- GPU [P]: about 42 h on a 3090 (about $21) or about 12 h on an H100 (about $34) for 3 h of audio.
- Engineering [E]: 3–5 days once the data is settled. The listening test is 1 day.
- Data: (a) waiting on a reply, unknown; (b) 1–2 weeks including script preparation.
- **Risk: low technically, medium on data rights.**

## Dzongkha (dz)

**Data: no usable open single-speaker Dzongkha speech exists** [R]:
- Dzongkha is absent from OpenSLR, FLEURS, VoxLingua107, CMU Wilderness and OpenBibleTTS.
- On Common Voice the locale exists but cannot take recordings, so there are 0 h.
- The Hugging Face sets are tiny, unlicensed, or MMS-synthesised.
- What exists is held by institutions, none of it openly licensed:

| Source | Size | Speaker | Status |
|---|---|---|---|
| PAN Localization HTS corpus (DIT Bhutan + NECTEC, 2008–2010) | 943 utterances, about 0.5–0.7 h [P] | 1 female | Marked "internal, do not distribute". The 2008 part was recorded on a headset at 16 kHz (poor). |
| Wangchuk et al. 2021, Festival Dzongkha TTS (CST/RUB) | 3,000 sentences | 1 male | Unreleased. Possibly the best existing single-speaker set (paper unreachable; figure from a snippet). |
| DCDD speech behind the CST Tacotron2 | about 10 h | many (broadcasts, speeches) | Government-held; not single-speaker |
| CST speech-to-speech dataset (2026) | 1,530 TTS pairs (+ 240 h synthetic) | — | Release not stated; the article is CC BY-NC-SA |
| GovTech TTS (MMS fine-tuned on 2,665 DCDD pairs) | — | — | Inherits MMS's NC licence; "for testing only" |
| Open Tibetan data: NICT-Tib1 33.5 h (CC BY 4.0); TIBMD 84 h (CC BY-SA, "free to academic users") | as stated | many | Lhasa and other dialects, 16 kHz, recorded for speech recognition. Pretraining only; pronunciation differs from Dzongkha. |

**Phonemes.**
- There is no eSpeak Dzongkha or Tibetan voice. Epitran has no Tibetan, and Roman Dzongkha is not deterministic from the script [R].
- The route is Piper character input (Tibetan codepoints, as MMS does) or a hand-written rules table.
- Grapheme input from only 2–4 h is untested for Dzongkha, and that is the main quality unknown.

**Fallbacks, since eSpeak has no Dzongkha:**
1. **Text only** on dz nodes. This costs nothing and works today.
2. **MMS dzo on a stronger node** (4× A76, e.g. a Pi 5 or RK3588) for **non-commercial pilots only**. On the A7Z, MMS is projected not to keep up [P]. Each language has its own node, so one dz node can be different hardware.
3. **A data agreement.** Ask CST/RUB for the Wangchuk 2021 corpus (3,000 male sentences) and the 1,530 CST pairs. Ask GovTech/DCDD for the PAN-L10n corpus.
4. **A new recording.** Start with a 0.5–1 h pilot: a published low-resource study got intelligible single-speaker voices from about 25 min of curated audio [R]. Then record 2–4 h if the pilot is promising.
5. Pretraining on open Tibetan data before the Dzongkha fine-tune (optional; benefit unknown).

**Route: data first, then fine-tune with character input.**
- Ship text-only now.
- Send the data requests (3) now, because they take the longest.
- If nothing comes back within a few weeks, commission the pilot recording (4).
- Fine-tune Piper medium with character input, warm-starting the decoder from a licence-clean checkpoint.
- A native linguist must prepare the script and text normalisation (numbers, abbreviations, Latin-script names; MMS dz currently reads those with an English eSpeak voice).

**Expected quality.** Unknown until the pilot, so treat it as a research project. MMS dz itself is Bible-domain.

**Licence of the result.** Whatever the data agreement or recording contract grants. Commissioning lets you own it outright.

**Effort:**
- GPU [P]: pilot (0.5 h of audio) about 7 h on a 3090 (about $4); full (3 h) about 42 h on a 3090 (about $21).
- Engineering [E]: 2–4 weeks in total, including the front end and the pilot.
- Recording [P]: 4–8+ days for 2–4 h of net audio, plus 1–2 weeks of script preparation with a native speaker. Talent cost: no source found.
- **Risk: high.** Data rights, speaker availability, and untested character-input quality.

## Recommended order of work

1. **Benchmark one Cubie A7Z** with the existing node benchmark (`bench/node_mem.py sweep` on the A76 cores, 1 and 2 threads). Effort: about 1 day [E].
   - This replaces every A7Z projection here, including whether Piper medium keeps up for Swahili (0.76) and Burmese (0.79).
   - It also checks I2S or USB audio, power (5.4 W measured at full load [R], against a "5V/1A" rating) and heat.
2. **Start the slow requests the same day** (a few emails, no compute):
   - Malay: commercial permission for the 3 h News set.
   - Dzongkha: CST/RUB and GovTech/DCDD corpora.
   - Burmese (optional): UCSY corpora.
3. **Burmese voice.** It is the only one with licence-clean data in hand, it has a direct Piper precedent and a ready kit, and MMS can't keep up on the A7Z.
   - Cost: about $30–40 of GPU [P] and 5–8 engineering days [E].
   - The main risk is that character input sounds wrong. A native listener decides.
4. **Malay listening test** with one Malay speaker: MMS zlm vs eSpeak `ms` vs the Indonesian Piper voice (with `id` and with `ms` phonemes). About 1 day [E].
   - It tells us how much quality matters to Malay listeners before paying for data.
   - Then fine-tune once the data route (permission or recording) is settled: about $20–35 of GPU [P] and 3–5 days [E].
5. **Dzongkha.** Ship text-only, then follow up on the data requests or commission the pilot recording. Expect weeks, not days.

Until each voice exists: Burmese and Malay nodes can use eSpeak (but see the 2026-12-18 update: eSpeak `my` crashes on some Burmese sentences), which is commercially usable (GPL-3 source obligations apply) and real-time on any board; Dzongkha nodes show text. MMS stays available for non-commercial pilots on 4× A76 nodes.

## What I could not verify or reach

- **Unreachable pages:** Kaggle's own quota docs (JS-only); Geekbench result pages (HTTP 403); a Pi 5 Piper RTF blog (HTTP 402); the 2021 Dzongkha Festival paper (core.ac.uk, HTTP 403); tech.gov.bt PDFs (403 at the old paths; one copy was decoded from another path); several forum threads (Armbian, Radxa, ResearchGate, PARADISEC); Common Voice Malay dataset pages (JS-only or "removed"); Global Recordings Network licence (403); Azure TTS terms of service (not checked).
- **Unverified figures:** Common Voice Malay hours; DRC-TTS Malay size; the UCSY 3.59 h Burmese corpus; T4 vs 3090 training speed; the kit's "10–12 h on an H100" claim.
- **Never measured anywhere:**
  - Piper or VITS speed on any A733 board.
  - Intelligibility of eSpeak `my` or `ms`.
  - Whether character-input Piper works for Burmese or Dzongkha at 2–4 h.
- **Not legal advice:** whether a model trained on CC BY-SA data must itself be CC BY-SA; whether NC terms reach the outputs of an NC model.

## Sources

`research/voice_replacement/` holds the six reports from workflow run `wf_8e6650c0-bbf`:
- `vr_burmese-data.md`
- `vr_malay-data.md`
- `vr_dzongkha-data.md`
- `vr_training-route.md`
- `vr_espeak-fallback.md`
- `vr_target-board.md`

Each report gives every finding with its URL and a fetched/snippet flag, the verifier's verdict on each item, and what the verifier found missing.

An independent verifier re-checked each research report. Of 208 checked items, 167 were confirmed and the rest corrected, refuted or marked unverifiable. The figures used above are the verifier-corrected values.
