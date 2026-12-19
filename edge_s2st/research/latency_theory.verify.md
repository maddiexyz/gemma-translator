# latency_theory: adversarial verification notes

Verifier pass on 2026-12-16. I checked every critical finding (22) and 8 non-critical ones against primary sources I found myself. Where a PDF was available I downloaded it and searched the text with `pdftotext -layout`. Each number below was read from the paper's own table or text, not from a summary. Where the pdftotext layout scrambled a table, I rebuilt the rows by cross-checking them against the paper's prose or a second table. That cross-check is noted where it applies.

Status key: **verified** = an independent primary source supports it; **corrected** = the source shows a different value or meaning; **refuted** = false; **unverifiable** = no support found.

## Summary

| id | critical | status | one-line reason |
|---|---|---|---|
| human-evs-2to4s | yes | verified | Lee 2002 3 s, Barik 1973 2-3 s (cited by Lee), Doi 2021 Table 5 values exact. "814 sentences" = 407 EN + 407 KO |
| human-interpreter-streamlaal | yes | verified | IWSLT 2025 Table 18 exact |
| shadowing-floor-250ms | yes | corrected | 250-300 ms is the mean of a minority of "close shadowers" (25 % of women); everyone else > 500 ms |
| word-duration-tedrate | yes | verified | 270/271 ms (Ma, Pino, Koehn 2020); MuST-C 408 h / 4.3M words |
| conversation-speech-rate | yes | verified | Yuan, Liberman, Cieri 2006: every number exact |
| sentence-duration-ted | yes | verified | MuST-C Table 1; CUNI-KIT offline AL 5794 / 5119 ms |
| word-order-classes | yes | verified | WALS 81A/85A/87A/90A and Grambank GB074/075/131-133/327/328 checked per language |
| iwslt-latency-bands-ja | yes | verified | iwslt.org 2022 and 2025 pages exact; see interpretation caveat |
| cunikit-ende-sub1s | yes | verified | CUNI-KIT Table 2 exact; not computation-aware |
| cunikit-enja-floor | yes | corrected | 2452 ms is the lowest *reported* point (chosen to fit the ≤ 2500 ms band), not a floor; JA latency is per character |
| iwslt25-longform | yes | verified | IWSLT 2025 Tables 24 and 26 exact (H200) |
| stacl-anticipation | yes | verified | STACL Table 2 exact |
| ca-overhead | yes | verified | Table 24 exact; StreamAtt was on a K80. Other directions reach +4.13 s (see missed facts) |
| seamless-engx-latency | yes | verified | Seamless Tables 28 and 30 exact; speech-output coverage correct |
| direct-s2st-sota-latency | yes | corrected | Hibiki numbers are from arXiv v1; v2 (26 Feb 2025) gives LAAL 3.4 / 5.0 s and ablation reference 26.6 |
| nemotron-chunk-wer | yes | verified | HF model card table exact (release 03/13/2026) |
| eil-half-lookahead | yes | verified | Noroozi Table 2 latency labels 40/240/520 ms = half the look-ahead; WERs exact |
| endpointing-latency | yes | verified | all five sources checked |
| retranslation-text-only | yes | verified | NE < 0.2 definition (2004.03643); EN-DE table (1912.03393) exact |
| whisper-streaming-latency | yes | verified | Table 3 exact (A40, large-v2) |
| fleurs-duration-ratios | yes | verified | Re-computed from the FLEURS TSV metadata: same medians to ±0.01 |
| tts-keepup-speedup | yes | corrected | Lee 2002 gives a 4.5 s mean sentence, not 4.75 s. Speed-ups change by ~0.01x |
| fastemit-emission | no | verified | FastEmit Tables 1 and 3 exact |
| interpreter-compression | no | corrected | 1.11-1.61 / 1.34-1.73 / 1.18-1.35 are *group* means (EVS > 4 s vs < 2 s); "18-35 %" is an interpreter/speaker cross-language ratio |
| voxtral-delay-wer | no | verified | HF card exact; the "offline" figure is a different model |
| atd-best-for-audio | no | verified | Kano et al. Table 2 exact (small sample) |
| alignatt-streamatt | no | corrected | AlignAtt LAAL is **computation-aware** (K80), not non-CA; StreamAtt "24.3 @ 1.86/3.21" is an average over 4 latency settings |
| streamspeech | no | verified | appendix table exact |
| transport-floor | no | verified | RFC 6716 §2 "5 ms to 65.2 ms"; frames 2.5-60 ms |
| speech-rate-crosslang | no | verified | Pellegrino 2011 Table 1; Coupé 2019 |

---

## Critical findings

### human-evs-2to4s: verified
- Lee (2002), Meta 47(4), https://www.erudit.org/fr/revue/meta/2002/v47/n4/008039ar.pdf, Sections 4-5. The data are "30 audiotapes of English speeches and 30 Korean SI by professional conference interpreters ... mainly for live coverage on TV", with 555 English sentences, of which 407 were interpreted. In the paper's words, this "made the total number of analyzed English and Korean sentences 814". So 814 = 407 source sentences + 407 renditions, not 814 sentence pairs. Result: "the average EVS in English into Korean SI is 3 seconds."
- Barik (1973) as cited by Lee (2002): "found that the average EVS is in the range of 2 to 3 seconds". This is a second-hand citation; I did not read Barik's original.
- Doi, Sudoh, Nakamura (2021), https://aclanthology.org/2021.iwslt-1.27. Table 5, EVS in seconds, start/end: S-rank 2.95/2.48, A-rank 3.57/3.89, B-rank 3.46/2.79. This is a "simplified EVS" (sentence start-to-start and end-to-end) over 14 TED talks. The text says "The amount of latency ranged from 2 to 4 seconds, which was consistent with the majority of previous studies".

### human-interpreter-streamlaal: verified
- IWSLT 2025 Findings, https://aclanthology.org/2025.iwslt-1.44/ (PDF text), Table 18, ParCzech. Interpreting-Professional: CR 3.51, BLEU 10.09, StreamLAAL 4.16. Interpreting-Student: CR 3.35, BLEU 11.31, StreamLAAL 4.34. CUNI: CR 3.36, BLEU 21.94, StreamLAAL 1.51. CR is a 1-4 Continuous Rating.
- Caveats from the paper: CUNI's 1.51 s was bucketed in the *high*-latency regime (dev 2.63 s) and has no computation-aware value (log submission). The interpreters worked remotely and audio-only, with limited preparation. The paper still says "the professional interpreting still delivers the highest overall quality and in the shortest time".

### shadowing-floor-250ms: corrected
- Wikipedia (https://en.wikipedia.org/wiki/Speech_shadowing) says "close speech shadowing would occur at the shortest delay of 250 ms" (Marslen-Wilson 1985). The same article also lists "a minimum delay of about 150 ms in left-hemisphere dominant brains" (Rinne et al. 1999), a claim I did not verify.
- The underlying data, quoted from Marslen-Wilson (1985, *Speech Communication*) by Language Log (https://languagelog.ldc.upenn.edu/nll/?p=28365, 2016-09-24): "Twenty-five percent of the women tested were able to accurately shadow connected prose at mean delays ranging from 250 to 300 msec. The other women, and all the men tested, were only able to do so at longer latencies, averaging over 500 msec."
- The 1973 Nature letter (https://dx.doi.org/10.1038/244522a0) shows that shadowers can begin repeating before they have heard the whole sentence. The claim that "a word cannot be reproduced before most of it has been heard" is the researcher's reading, not something the sources state.
- **Corrected value:** about 250-300 ms is the mean delay of a minority of exceptional close shadowers. Most subjects shadow at more than 500 ms. This is a human-performance reference point, not a physical floor for a machine.

### word-duration-tedrate: verified
- Ma, Pino, Koehn 2020 (https://arxiv.org/abs/2011.02048): "the average length of a word in our dataset is 270ms" (§3) and "average word length of 271ms" (§4), on MuST-C En-De with 408 h of training audio.
- MuST-C (https://aclanthology.org/N19-1202.pdf), Table 1, En-De: 2,093 talks, 234K sentences, 408 h, 4.3M source words, 4.0M target words.
- Arithmetic checked: 4.3e6 / (408 × 60) = 175.7 wpm, or 0.341 s per word including intra-segment pauses. 1 / 0.341 = 2.93 words.

### conversation-speech-rate: verified
- Yuan, Liberman, Cieri 2006 (https://www.ldc.upenn.edu/sites/default/files/interspeech2006-towards-integrated-understanding.pdf):
  - Switchboard, ICSI-aligned, 2,438 conversations: "overall average rate of 196 words per minute (WPM)", 111-291 per conversation; "net" 236 WPM (158-312); turn-wise 164 WPM.
  - Table 2: CallHome 214 ± 6.73 wpm with segments of 7.84 words; Fisher 193 ± 0.71 wpm with segments of 10.00 words.
  - By topic: "ranges from 152 words per minute to nearly 170".

### sentence-duration-ted: verified
- MuST-C Table 1 (above): 408 × 3600 / 234,000 = 6.28 s per segment and 4.3M / 234K = 18.4 words per segment. Both derived values check.
- CUNI-KIT (https://arxiv.org/abs/2204.06028), Table 2: offline AL 5794 ms for En-De (Models A and B) and 5119 ms for En-Ja and En-Zh, on MuST-C v2 tst-COMMON. An offline policy has AL equal to the source duration, consistent with the claim.

### word-order-classes: verified
- WALS (https://wals.info/valuesets/...; Dryer chapters), read today:
  - Nepali, Urdu, Sinhala, Burmese: 81A = SOV; 85A = Postpositions.
  - Burmese: 90A = Relative clause-Noun.
  - Sinhala: 90A = **Noun-Relative clause** (source Gair 1970). The researcher correctly flagged this as conflicting with descriptions of prenominal participial relatives.
  - Urdu: 90A = Correlative. The researcher did not mention this.
  - French, Swahili, Vietnamese: 81A = SVO; 85A = Prepositions; 87A = Noun-Adjective; 90A = Noun-Relative clause.
- Grambank (https://grambank.clld.org/values/<GB>-<glottocode>, app v2026.11):
  - Dzongkha (dzon1239): GB133 verb-final = 1, GB131 = 0, GB132 = 0, GB075 postpositions = 1, GB074 prepositions = 0, GB328 RC precedes noun = 1, GB327 RC follows noun = 0. Source: Watters 2018.
  - Standard Malay (stan1306): GB132 verb-medial = 1, GB133 = 0, GB074 = 1, GB075 = 0, GB327 = 1, GB328 = 0.
- Afrikaans (https://en.wikipedia.org/wiki/Afrikaans_grammar): the finite verb is in "second position" in main clauses; subordinate clauses "have subject–object–verb order"; infinitives and past participles go to final position.

### iwslt-latency-bands-ja: verified (numbers), with an interpretation caveat
- https://iwslt.org/2022/simultaneous: En-De AL ≤ 1000 / 2000 / 4000; En-Ja ≤ 2500 / 4000 / 5000; En-Zh ≤ 2000 / 3000 / 4000. All non-computation-aware AL.
- https://iwslt.org/2025/simultaneous: EN-DE and CS-EN 0-2 / 2-4 s; EN-ZH 0-2.5 / 2.5-4 s; EN-JA 0-3.5 / 3.5-5 s. Non-CA StreamLAAL, binned on the dev set.
- Caveat: the 2022 page says "The latency is calculated on word level for En-De systems and character level for En-Ja systems and En-Zh systems". EN-ZH, which is SVO, also gets a wider band. So the wider bands are not purely a verb-final effect; units and reordering both contribute.

### cunikit-ende-sub1s: verified
- CUNI-KIT Table 2, Model B, MuST-C v2 tst-COMMON, LA-2:
  - En-De Low (500 ms chunk): BLEU 26.93, AL 945. Medium (1000): 31.60, AL 1906. High (2500): 32.98, AL 3663. Offline: 33.14, AL 5794.
  - Best IWSLT21 system (USTC-NELSLIP), Low: BLEU 27.40, AL 920.
  - §6.1: "we do not report any computationally aware metrics".
- Arithmetic checked: (33.14 − 26.93) / 33.14 = 18.7 %; (33.14 − 31.60) / 33.14 = 4.6 %.

### cunikit-enja-floor: corrected
- Numbers confirmed: En-Ja Low (1000 ms chunk) BLEU 16.84 at AL 2452; Medium (2400) 16.99 at 3791; High (3000) 16.97 at 4140; Offline 16.88 at 5119.
- Correction: the authors say they used "various chunk sizes, depending on the language pair" to hit the IWSLT regimes. The En-Ja low band was AL ≤ 2500 ms. They report no En-Ja run with chunks below 1000 ms, so 2452 ms is the lowest *reported* operating point, not a measured minimum.
- IWSLT 2022 scored En-Ja latency per **character** and En-De per **word** (iwslt.org/2022 quote above). The +546 ms difference (2452 − 1906 at the same 1000 ms chunk) therefore mixes units and cannot be called a controlled measurement of reordering lag.

### iwslt25-longform: verified
- IWSLT 2025 Findings §4.1.3: Docker systems ran "in a controlled environment using a NVIDIA H200 GPU". The 2025 call-for-participation page had said A100 80 GB; the Findings paper reports what was actually used.
- Table 24, EN-DE. I rebuilt the rows by cross-checking against Table 19 and the ranking text:
  - Low regime: CMU 22.63 BLEU at 1.47 s (CA 1.81); OSU 22.04 at 1.73 (2.47); NAIST 20.85 at 1.82 (N/A); Baseline-VAD 17.81 at 1.99 (3.10); Baseline-Fixed 15.74 at 1.70 (2.61).
  - High regime: CUNI 35.25 at 3.32 (N/A); UPV 29.81 at 2.90 (3.37); OSU 25.80 at 3.21 (4.41); Baseline-Casc 24.89 at 3.20 (4.59); NAIST 24.58 at 3.71; Baseline-VAD 22.07 at 2.95 (3.82); Baseline-Fixed 19.15 at 3.54 (4.57).
- Table 26, EN-JA:
  - Low regime: Baseline-VAD 11.32 at 2.21 (3.25); NAIST 23.84 at 2.83 (N/A).
  - High regime: CUNI 33.44 at 4.23; NAIST 23.99 at 3.25; Baseline-VAD 13.76 at 3.54 (4.62); Baseline-Fixed 10.05 at 4.62 (5.89).
- "None under 1 s": the lowest non-CA value in any table is exactly 1.00 s (CS-EN non-native, Baseline-VAD, BLEU 12.84, CA 1.88). The lowest CA value is 1.81 s (CMU EN-DE).

### stacl-anticipation: verified
- STACL (https://ar5iv.labs.arxiv.org/html/1810.08398; ACL P19-1289), Table 2, 100 dev examples per direction:
  - en→zh: sentence-level 52 / 27 / 17 %, word-level 5.8 / 3.4 / 1.4 %, accuracy 18.6 / 20.9 / 22.2 % (k = 3 / 5 / 7).
  - en→de: 28 / 2 / 0 %; 1.4 / 0.1 / 0.0 %; accuracy 10.7 / 50.0 / n/a.
  - BLEU gaps, wait-9 vs full sentence: en→zh 2.7, de→en 1.1, zh→en 1.6, en→de 0.3. These are 4-reference BLEU for zh.
- Caveat on the decision-relevance text: STACL also says "SVO→SOV generally does not need prediction in our wait-k with a reasonable k, because V is often shorter than O". The low en→zh accuracy is attributed to "mandatory long-distance reorderings of English sentence-final temporal clauses". Applying the anticipation numbers to SOV targets is therefore an extrapolation. For SOV targets the cost is mostly *holding* output, not wrong guesses.

### ca-overhead: verified
- Table 24 EN-DE pairs confirmed: CMU 1.47 → 1.81, OSU 1.73 → 2.47, UPV 2.90 → 3.37, Baseline-Casc 3.20 → 4.59. That is +0.34 to +1.39 s on an H200.
- StreamAtt (https://arxiv.org/html/2406.06097v1), Table 6, en-de f = 2: BLEU 21.1, StreamLAAL NCA 1.50 / CA 3.03. This was measured on an **NVIDIA K80 with 12 GB** (2014-era hardware), not an H200.
- Ma, Pino, Koehn 2020: "We recommend future work on SimulST to make use of CA latency as it reflects a more realistic evaluation, especially in low-latency regimes".
- The range understates the worst case. In other IWSLT 2025 directions the cascaded baseline's overhead reaches +3.82 s and +4.13 s (CS-EN; see missed facts).

### seamless-engx-latency: verified
- Seamless (https://arxiv.org/html/2312.05187v1):
  - Table 28, text output, eng→X (n = 87): BLEU 19.5-19.8, AL 1.91-2.10, LAAL 2.07-2.24, vs SeamlessM4T v2 at 22.2.
  - Table 30, speech output, eng→X (n = 35): ASR-BLEU 20.8-21.6, Ending Offset 4.59-4.73 s, vs 26.1. X→eng Ending Offset 2.66-2.90 s.
  - Setup notes: "we removed the starting and ending silence in the source audio". AL and LAAL were computed "based on SentencePiece tokens".
- Speech-output coverage: the paper states "36 target languages in speech output". Among our ten, only fra, swh, urd and vie have speech output. npi, zsm and mya are text-only targets; afr, sin and dzo are not speech-output targets.

### direct-s2st-sota-latency: corrected
- Hibiki (https://arxiv.org/abs/2502.03382). **v1** (5 Feb 2025) Table 2: short-form CVSS-C LAAL 3.8 s (ASR-BLEU 35.5); long-form Audio-NTREX LAAL 5.6 s (ASR-BLEU 25.9). Ablation: constant 2 s lag gives 10.0 at LAAL 2.49, against Hibiki's 25.9 / 5.6. **These are the researcher's numbers.**
- **v2** (26 Feb 2025, current) Table 2: short-form LAAL **3.4** s (ASR-BLEU 35.5, End Offset 2.9); long-form LAAL **5.0** s (ASR-BLEU 26.6). Ablation: constant 2 s lag still gives 10.0 at 2.49, but the Hibiki reference row is now **26.6 at 5.0**.
- Hibiki-Zero (https://arxiv.org/abs/2602.11072, v2 dated 22 Jul 2026), Table 1. I rebuilt it from a scrambled layout by column counts, so treat this as moderately confident: short-form Europarl-ST LAAL 2.8-3.1 s, long-form Audio-NTREX-4L LAAL 5.6-6.3 s. This confirms the researcher's ranges.
- Seed LiveInterpret 2.0 (https://arxiv.org/abs/2507.17527, v3 27 Jul 2025), Table 1 RealSI long-form: speech-to-speech AL 5.18 (zh-en) and 4.75 (en-zh), with FLAL 2.71 / 2.34. Confirmed. The abstract's headline "near-real-time 3 seconds" refers to the average latency of cloned speech.
- The conclusion (no direct S2ST system under about 2.5 s) still holds.

### nemotron-chunk-wer: verified
- https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b. Release date "Hugging Face [03/13/2026]" ("March 12, 2026: ... updated checkpoint"; the older checkpoint was 01/05/2026). "ASR Performance (w/o PnC)" over 8 Open ASR sets:
  - Average: 6.93 / 7.07 / 7.67 / 8.43 at 1.12 / 0.56 / 0.16 / 0.08 s.
  - AMI: 11.73 / 11.88 / 14.71 / 18.29.
  - att_context_size [70,0] / [70,1] / [70,6] / [70,13] in 80 ms frames.
- Arithmetic checked: 8.43 / 6.93 − 1 = 21.6 %; 7.07 / 6.93 − 1 = 2.0 %.

### eil-half-lookahead: verified (derived)
- Noroozi et al. (https://arxiv.org/abs/2312.17279), Table 2, RNNT hybrid chunk-aware, LS test-other: 9.5 (0 ms), 9.0 (40), 7.8 (240), 7.5 (520), 7.3 (680), 6.3 (1360). Table 1: buffered RNNT 11.3 at 2000 ms.
- The latencies are "algorithmic latency induced by the encoder (EIL)". The paper does not state a "half the look-ahead" rule, but its 40 / 240 / 520 ms labels equal 80 ms × {1, 6, 13} / 2, so the derivation for Nemotron's right-context values is consistent. EIL excludes compute time and frame accumulation. This was a 114M model trained on LibriSpeech, not Nemotron 0.6B.

### endpointing-latency: verified
- Parakeet realtime EOU 120M (https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1): EOU latency p50 160 ms, p90 280 ms, p95 320 ms, measured on "TTS generated audios from DialogStudio" with 3 s of silence appended. The card adds: "The actual performance on real-world scenarios will vary".
- Li et al. 2020 (https://arxiv.org/abs/2004.11544): B1 RNN-T with external EOQ, EP50/EP90 540/910 ms. E8 (RNN-T EP + LAS + MWER), 370/550 ms. Voice Search utterances under 5.5 s.
- OpenAI: server_vad `silence_duration_ms` "Defaults to 500ms" (API reference; the VAD guide's example uses 500 / 300 / 0.5).
- Silero (https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py): `min_silence_duration_ms` = 100, `speech_pad_ms` = 30, window 512 samples at 16 kHz (32 ms).
- AssemblyAI (https://www.assemblyai.com/docs/speech-to-text/universal-streaming/turn-detection): `min_turn_silence` is 128 ms in min_latency and balanced modes and 512 ms in max_accuracy. `max_turn_silence` is 640 / 1280 / 1280 ms, and 2560 ms for max_accuracy on stt-3-7.

### retranslation-text-only: verified
- Arivazhagan et al. 2020 (https://arxiv.org/abs/2004.03643): "operational definition of low-revision re-translation as any configuration with a dev NE < 0.2, allowing on average less than 1 token to be [erased per 5 final tokens]".
- Arivazhagan et al. (https://arxiv.org/abs/1912.03393), Table 2, EN-DE TED with real ASR: Baseline BLEU 20.40, TL 4.13 s, NE 2.11; +Both (β 0.5, k 5): 20.17, 4.11 s, 0.12.

### whisper-streaming-latency: verified
- Macháček et al. 2023 (https://arxiv.org/abs/2307.14743), Table 3, ESIC dev, Whisper large-v2 on an A40, English:
  - Offline WER 7.9.
  - 0.5 s chunk: WER 9.7 unaware / 8.5 aware; latency 1.02 unaware / 3.27 s aware.
  - 1.0 s chunk: 1.91 / 3.62 s.
  - 2.0 s chunk: WER 8.0 aware at 3.73 / 5.45 s.
- German, computation-aware: 4.11 / 4.37 / 5.94 s.
- The prose says "with 1 second MinChunkSize, the average latency is 3.3 seconds for English", while Table 3 gives 3.62 at 1.0 s. The researcher's figures match the table.

### fleurs-duration-ratios: verified (independently recomputed)
- Method: I downloaded `data/<lang>/{train,dev,test}.tsv` from https://huggingface.co/datasets/google/fleurs. Column 6 is `num_samples` at 16 kHz. I averaged clip durations per FLoRes sentence id within each language, took the per-sentence ratio target / en_us over shared ids, and reported medians. My results:

| lang | n shared | median | IQR | ratio of totals | share < 0.7 |
|---|---|---|---|---|---|
| sw_ke | 1906 | 1.534 | 1.313-1.767 | 1.531 | 0.4 % |
| my_mm | 1954 | 1.465 | 1.258-1.732 | 1.448 | 0.4 % |
| ms_my | 1878 | 1.251 | 1.070-1.448 | 1.244 | 1.2 % |
| ne_np | 1960 | 1.194 | 1.020-1.375 | 1.190 | 1.6 % |
| fr_fr | 1939 | 1.150 | 1.007-1.304 | 1.121 | 2.4 % |
| ur_pk | 1615 | 1.140 | 0.966-1.344 | 1.140 | 2.9 % |
| vi_vn | 1945 | 1.126 | 0.975-1.292 | 1.121 | 3.2 % |
| af_za | 1206 | 0.980 | 0.594-1.337 | 0.974 | **37.0 %** |

- The English median clip is 9.78 s. `si_lk` and `dz_bt` return HTTP 404: Sinhala and Dzongkha are not in FLEURS.
- Pellegrino cross-check: 1.08 / 0.99 = 1.09 and 1.08 / 1.00 = 1.08 (see speech-rate-crosslang).

### tts-keepup-speedup: corrected (inputs mis-sourced; conclusion unchanged)
- Lee (2002) states: "the average length of 407 English sentences analyzed in this paper was 4.5 seconds, containing 13.3 words each". Between-sentence pauses appear only for subgroups: 0.63 s (EVS > 4 s) and 0.84 s (EVS < 2 s). The researcher's S ≈ 4.75 s equals the mean of the two subgroup speaking times (5.7 and 3.8 s), not the sample mean.
- Recomputed, derived: with S = 4.5 and P = 0.7, s = r × 4.5 / 5.2 = 0.865 r. That gives SW 1.32x, MY 1.27x, MS 1.08x, NE 1.03x, and FR / UR / VI ≤ 1.0x. Unaccelerated drift is (0.865 r − 1) × 60: SW +19.4 s/min, MY +16.3 s/min. With P = 0.63-0.84 s, SW needs 1.29-1.35x.
- Wikipedia (https://en.wikipedia.org/wiki/Time-compressed_speech): "Conversational speech (in English) takes place at a rate of around 150 wpm" and "the average person is able to comprehend speech presented at rates of up to 200-250 wpm without undue difficulty". These are English-listener data; transferring them to Swahili and Burmese listeners is an assumption.

---

## Non-critical findings checked

- **fastemit-emission: verified.** https://arxiv.org/abs/2010.11148.
  - Table 3, Voice Search: RNN-T PR50/PR90 190/330 → FastEmit −10/180, WER 6.0 → 6.2; Conformer-T 150/290 → −110/90, 5.6 → 5.8.
  - Table 1: Conformer-L 110/230 → −60/70, WER 4.5/9.5 → 3.5/9.1.
  - Endpointer latency (EP50/EP90) stays at 290-750 ms.
- **interpreter-compression: corrected.**
  - Confirmed: 310 syllables/min for 160 wpm (Lee 1999a); quality 66.8 % (EVS > 4 s) vs 82.6 % (< 2 s); 100-120 wpm (Seleskovitch 1978) and 100 wpm (Barik 1975).
  - The ranges are subgroup means, long-EVS vs short-EVS group: I/S speaking time 1.11 vs 1.61; I/S syllables 1.34 vs 1.73; I/S syllables per minute **1.35 vs 1.18**.
  - "18-35 %" is therefore the interpreter's syllable rate relative to the English speaker's, a cross-language ratio. It is not a measured within-interpreter speed-up, though Lee reads the long-EVS group's higher rate as catching up.
- **voxtral-delay-wer: verified.** https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602: 12.60 / 10.80 / 8.72 / 7.70 / 6.73 % at 160 / 240 / 480 / 960 / 2400 ms, across 13 languages. The 5.90 % "offline" row is a different model (Voxtral Mini Transcribe 2.0). The card also says it needs a "single GPU with >= 16GB".
- **atd-best-for-audio: verified.** https://ar5iv.labs.arxiv.org/html/2311.14353, Table 2 (one sentence), NCA/CA: Start Offset 0.632/0.374; End Offset 0.611/0.755; ATD 0.836/0.859. The sample is small: the first 30 tst-COMMON EN-JA sentences × 6 systems, with 148-149 evaluated.
- **alignatt-streamatt: corrected.**
  - AlignAtt (https://arxiv.org/abs/2305.11408): "we report the computational-aware version of LAAL", run on a "single NVIDIA TESLA K80". AlignAtt (with EDAtt) is the only policy "capable of reaching a latency lower or equal to 2s for all the 8 languages". The "less than 1.0 BLEU average drop" describes its closeness to offline overall, not specifically at ≤ 2 s. The LAAL reduction of up to 0.8 s vs LA and 0.5 s vs wait-k is confirmed.
  - StreamAtt: Table 2's 24.3 BLEU at 1.86 / 3.21 s is the **AVG column over f = 2, 4, 6, 8** (K80). At f = 2 it is 22.3 at 1.42 / 2.84 s.
- **streamspeech: verified.** https://arxiv.org/html/2406.03049, appendix, CVSS-C Fr→En:
  - 320 ms chunk: ASR-BLEU 22.89, AL 1269.84, StartOffset 1667.11, EndOffset 699.22, LAAL 1358.15, ATD 2290.69.
  - 1280 ms chunk: 25.20 at AL 3146.27.
  - Offline Fr→En: 27.58.
  - Computation-aware AL at 320 ms is 2195 ms (1 × RTX 3090).
- **transport-floor: verified.** RFC 6716 §2 (https://datatracker.ietf.org/doc/html/rfc6716): "algorithmic delays ranging from 5 ms to 65.2 ms"; frames of 2.5, 5, 10, 20, 40 or 60 ms. Caveat: the claim holds for push transports only (see missed facts on HLS).
- **speech-rate-crosslang: verified.**
  - Pellegrino et al. 2011 (https://www.gwern.net/doc/cs/algorithm/information/2011-pellegrino.pdf), Table 1, silences over 150 ms removed: SR EN 6.19, FR 7.18, VI 5.22, JA 7.84; IR EN 1.08, FR 0.99, VI 1 (reference).
  - Coupé et al. 2019 (https://pmc.ncbi.nlm.nih.gov/articles/PMC6984970/): 17 languages, SR 6.63 syllables/s (SD 1.15), IR 39.15 bits/s (SD 5.10), pauses over 150 ms excluded.

---

## Decision-critical facts the researcher missed

1. **The commercial state of the art is about 2 s, on datacenter hardware.**
   - Google Research, 19 Nov 2025 (https://research.google/blog/real-time-speech-to-speech-translation/): end-to-end S2ST "with only 2 second delay", for five Latin-script pairs (EN↔ES/DE/FR/IT/PT). "Prior cascaded systems had significant delays of 4–5 seconds". Inference time adds latency on top of the 2 s. Google lists dynamic lookahead for languages whose word order differs from English as future work.
   - Google Workspace, 3 Dec 2026 (https://workspaceupdates.googleblog.com/2026/12/faster-more-accurate-real-time-speech-translation-in-Google-Meet-with-Gemini-4-Live-Translate.html): Gemini 4 Live Translate "cuts the typical wait before translated speech begins from over three seconds to under two seconds". This is a vendor claim, not a measurement.
2. **Compute overhead can exceed algorithmic latency even on an H200.** In IWSLT 2025 (Tables 27-28, https://aclanthology.org/2025.iwslt-1.44/), the cascaded baseline (Whisper-Large-V3-Turbo + M2M100, both onlinized with Local Agreement) went from StreamLAAL 4.29 to 8.11 s computation-aware on CS-EN native (+3.82 s), and from 5.30 to 9.43 s on non-native (+4.13 s). Re-decoding cascades multiply compute.
3. **Small models pay large compute overhead too.** StreamSpeech (70M), on one RTX 3090, CVSS-C Fr→En: AL 1270 ms becomes 2195 ms computation-aware at a 320 ms chunk (https://arxiv.org/html/2406.03049, appendix).
4. **The local-agreement (LA-2) algorithmic floor is about twice the chunk.** Whisper-Streaming's computation-*unaware* latency is 1.02 s at a 0.5 s MinChunkSize for English. The paper says this "is approximately twice the chunk size ... because we use local agreement of two consecutive updates". On an A40, computation-aware latency was 3.27 s (https://arxiv.org/abs/2307.14743, Table 3).
5. **Latency units for scripts without word spaces.**
   - IWSLT measures "word level for En-De ... character level for En-Ja ... En-Zh" (https://iwslt.org/2022/simultaneous). Seamless computes AL and LAAL "based on SentencePiece tokens" to compare across languages (https://arxiv.org/html/2312.05187v1).
   - Burmese "requires no spaces between words" (https://en.wikipedia.org/wiki/Burmese_alphabet). In Tibetan script, used for Dzongkha, "Spaces are not used to divide words" (https://en.wikipedia.org/wiki/Tibetan_script).
   - Consequence: word-based wait-k / AL budgets are undefined for MY and DZ. A 10-language harness needs one shared token unit.
6. **Live-caption tolerance reference.** Ofcom recommends a maximum 3 s delay for live TV subtitles. Measured UK average latency was 5.7 s in Apr-May 2014 and 5.1 s in Oct-Nov 2014 (Ofcom third report press release, 20 May 2015: https://www.wired-gov.net/wg/news.nsf/articles/Ofcom%2Bpublishes%2Bthird%2Breport%2Bon%2Bquality%2Bof%2Blive%2BTV%2Bsubtitles%2B20052015151500).
7. **Choice of audio transport matters.** RFC 8216 §6.3.3 (https://datatracker.ietf.org/doc/html/rfc8216): an HLS client "SHOULD NOT choose a segment that starts less than three target durations from the end of the Playlist file". Derived: segment-based HLS adds at least 3 × segment length (≥ 3 s even with 1 s segments). The researcher's "tens of ms" transport floor only holds for push transports such as WebSocket PCM/Opus or WebRTC.

## Method notes
- I downloaded the PDFs into separate scratch folders and extracted text with `pdftotext -layout`. Numbers were read from the extracted tables.
- I re-derived the scrambled IWSLT 2025 tables using Table 18/19 cross-references and the ranking prose. Hibiki-Zero Table 1 was rebuilt by column counts.
- The FLEURS computation used only the TSV metadata (about 30 MB) and a 30-line Python script. No audio was downloaded and no heavy compute was run.
