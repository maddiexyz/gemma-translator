# mt_langs: adversarial verification notes

Date: 2026-12-16. Verifier: an independent fact-check pass over the `mt_langs` findings.

Method: for each finding I went back to a primary source myself: raw files from Meta, Hugging Face, Mozilla, GitHub and arXiv, downloaded and parsed locally. I recomputed derived numbers from those raw inputs rather than from the researcher's notes. Where a number is my own arithmetic it is labelled "derived". No Docker. Compute was light: tokenizing about 22k FLORES lines, parsing the 38.9 MB Mozilla registry SQLite, and running pypdf on three papers. Scratch files are in `<local scratch folder, not in the repo>\`, which is temporary.

## Verdict summary

| id | crit | verdict | one-line reason |
|---|---|---|---|
| coverage-all10 | Y | **corrected** | True for usable models. But a 241M multilingual Opus-MT model nominally lists all 10 targets (FLORES chrF: dzo 4.6, npi 1.0, sin 12.7, mya 15.0, so unusable). |
| nllb600m-chrfpp | Y | verified | All 10 values match the CSV exactly. Last-Modified 2022-08-02. Mean 50.47. |
| nllb-scaling | Y | verified | All 30 values, the means and the MoE spBLEU numbers match exactly. |
| bergamot-beats-nllb | Y | verified (caveat) | All numbers match the registry DB. On en-ms, MetricX24 favours NLLB (2.63 vs 2.74) and COMET is a tie. |
| firefox-coverage | Y | verified | Remote Settings lists exactly af/fr/ms(tiny)/ur/vi with those dates. The DB has 0 runs for dz/my/ne/si/sw. |
| bergamot-sizes | Y | verified (caveat) | Exact. Note that `decoder_parameters` excludes the tied 32k x emb output matrix, which affects the MAC/traffic comparison. |
| nllb-config | Y | verified | config.json values exact. MADLAD 2.94B confirmed by recount and file size. |
| nllb-param-split | Y | verified | Recomputed: 615,073,792 params. fp32 gap to the .bin is 162,759 B (0.0066%). |
| nllb-lmhead-macs | Y | verified | Arithmetic exact. Attention-score MACs, under 1%, are ignored. |
| nllb-fertility-published | Y | verified | Petrov CSV values exact. My re-tokenization reproduces all 11 dev+devtest totals within 0.08%. |
| nllb-decode-steps | Y | **corrected** | The Sinhala count is inflated about 3.3% because their BPE skipped the NLLB normalizer (which maps ZWJ to a space). Corrected: si 50.4, max-mean 53.7, lockstep about 55.7 steps, total 413.6. |
| nllb-vocab-usage | Y | **corrected** (immaterial) | Official tokenizer: 35,968 / 39,253 (15.32%). Latin-5 union 22,964 matches exactly. |
| mt-traffic-per-sentence | Y | **corrected** | NLLB numbers drop about 2% (24.4 / 12.1 / 6.0 GB). The Bergamot 3.4 GB figure holds only with a lexical shortlist; without one it is about 8.5 GB. Only 5 of the 10 students exist. |
| ct2-arm-no-encoder-reuse | Y | verified | The pybind Translator exposes only translate/score batch/file plus load/unload. AArch64 fp16/bf16 fall back to fp32 (Apple CPUs too). |
| android-nllb-speed | Y | verified | arXiv 2612.13263 Table 7 values exact. Single core on 4 phones. |
| madlad-quality | Y | verified | Table 17 (BLEU/chrF) and Table 5 values exact. |
| licenses | Y | verified (caveat) | Every license fact checked. The conclusion "MADLAD only" holds for usable quality. Bergamot model weights are MPL-2.0, which permits commercial use for 5 pairs. |
| fleurs-flores-map | Y | verified | 647 / 350 / 1660-2009. 350/350 exact matches. id 1660 maps to devtest line 487. dev 150; train 975+501. |
| nllb-metrics-devtest-check | N | verified | NLLB paper Table 41: "chrF++ scores on Flores-200 devtest", 41.8 / 44.0 / 43.5 (and 54B 45.3). |
| nllb-independent-reeval | N | verified | External-MT-leaderboard values exact. NTREX mya is 14.33-14.40 for all sizes. |
| ct2-vmap | N | verified | README table exact (860.2 to 1126.2, BLEU 26.78 to 26.64). Vocab size not stated in the README. |
| rtranslator-nllb | N | verified | README table: 2.5 GB to 1.3 GB, 8 s to 2 s for 75 tokens, device unstated. 3.0 beta 2 replaces NLLB. |
| translategemma-metricx | N | verified | Appendix Table 4 values exact. pypdf extraction showed no column shift. |
| hplt-coverage | N | verified | HF lists en->ne/ur/af/sw/ms/si/vi only. CC-BY-4.0. No scores published. |
| flores-access | N | verified | Tarball 25,585,843 B, HTTP 200. FLORES+ is gated=auto, CC-BY-SA-4.0, 243 configs, 2 checkboxes. |
| ntrex-coverage | N | verified | All 10 reference files exist. 1997 lines. CC-BY-SA-4.0. |
| voxnexus-quality | N | verified | Quality table and the 33-language list (fr, ur, vi, my, ms; no ne/dz/af/sw/si). |
| dzongkha-specific | N | verified | mms-tts-dzo and both community fine-tunes exist. google/smol has gatitos__en_dz and smolsent en_af/sw/ur/my/si/ne. CC-BY-4.0. |

## Details per finding

### coverage-all10: CORRECTED
Confirmed parts:
- NLLB-200 covers all 10. `special_tokens_map.json` has 202 codes, including all 10 targets plus eng_Latn. Source: https://huggingface.co/facebook/nllb-200-distilled-600M/raw/main/special_tokens_map.json
- MADLAD-400 MT covers all 10. Table 17 of arXiv 2309.04662 has rows en_af, en_dz, en_fr, en_ms, en_my, en_ne, en_si, en_sw, en_ur and en_vi for MT-3B, MT-7.2B and MT-10.7B. Source: https://arxiv.org/abs/2309.04662
- TranslateGemma covers all 10. Appendix C, Table 5 (both directions) has af, dz and ne. Table 6 (from English) has my, ms, si, sw-KE/TZ and ur. WMT24++ eval exists only for fr, sw, ur and vi. Source: https://arxiv.org/abs/2601.09012
- M2M-100 has no dz. Petrov `tokenization_unknown_fraction.csv` gives M2M100 Dzongkha 0.96110. The README defines this as "fraction of input characters mapped to UNK". Sources: https://huggingface.co/facebook/m2m100_418M, https://raw.githubusercontent.com/AleksandarPetrov/tokenization-fairness/main/assets/tokenization_unknown_fraction.csv
- SMaLL-100: no dz, MIT, 0.3B. Source: https://huggingface.co/alirezamsh/small100
- SeamlessM4T v2: neither dzo nor sin appears in the language table. Speech output exists only for fra, swh, urd and vie. Source: https://github.com/facebookresearch/seamless_communication/blob/main/docs/m4t/README.md
- Aya-101: no Dzongkha, 13B, Apache-2.0. Source: https://huggingface.co/CohereLabs/aya-101
- HY-MT1.5: fr, ur, vi, ms and my, so 5 of 10. It has Tibetan (bo) but not Dzongkha. Source: https://huggingface.co/tencent/HY-MT1.5-1.8B
- VoxNexus covers 5 of 10. Firefox covers 5 of 10 (see below). HPLT covers 7 of 10 (see below).
- IndicTrans2 has npi_Deva and urd_Arab, but no si or dz. Source: https://github.com/AI4Bharat/IndicTrans2

What is wrong: the claims "only these 3 families include all 10" and "in the sub-1B class only NLLB-600M covers all 10" are false at the coverage level.
- `Helsinki-NLP/opus-mt-tc-bible-big-deu_eng_fra_por_spa-mul` is a transformer-big with 240,890,351 F32 params, tagged apache-2.0 on HF (upstream CC-BY-4.0) and created 2024-10-09. Its target-language list includes afr, dzo, fra, zsm_Latn/msa, mya, npi/nep, sin, swh/swa, urd and vie.
- OPUS-MT-leaderboard FLORES-200 devtest chrF for this model: afr 63.4, dzo **4.6**, fra 65.1, mya **15.0**, npi **1.0**, sin **12.7**, swh 50.3, urd 37.7, vie 52.1 (zsm not scored).
- So coverage is nominal only. The practical conclusion stands: NLLB-600M is the only sub-1B model with usable quality on all 10.
- Sources: https://huggingface.co/Helsinki-NLP/opus-mt-tc-bible-big-deu_eng_fra_por_spa-mul and https://raw.githubusercontent.com/Helsinki-NLP/OPUS-MT-leaderboard/master/models/Tatoeba-MT-models/deu%2Beng%2Bfra%2Bpor%2Bspa-mul/opusTCv20230926max50%2Bbt%2Bjhubc_transformer-big_2024-05-30.chrf-scores.txt

Watch items, not counted as refutations:
- Meta Omnilingual MT (arXiv 2603.16309; v1 2026-03-17, v3 2026-05-07). OMT-NLLB is an encoder-decoder that "maintains the size of the original NLLB model". OMT-LLaMA comes in 1B-8B. It claims 1,600 languages. I found **no public weights** on HF (searched the facebook org and "omnilingual"; only omniASR models were found). Source: https://arxiv.org/abs/2603.16309
- Qwen3.5 small dense models (0.8B/2B/4B/9B) claim "201 languages and dialects". I did not find whether Dzongkha is included or any per-language MT quality. Source: https://huggingface.co/Qwen/Qwen3.5-0.8B

### nllb600m-chrfpp: VERIFIED
- Source file: https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_distill_600m/metrics.csv (HTTP 200, 13,755 B, `Last-Modified: Tue, 02 Aug 2022 22:01:15 GMT`).
- Values: eng_Latn-afr 62.4, dzo 30.1, fra 67, mya 29.3, npi 49, sin 42.4, swh 58, urd 46.6, vie 56.4, zsm 63.5.
- Mean over the 10 = 50.470 (derived).

### nllb-scaling: VERIFIED
- 1.3B-distilled (`nllb_200_dense_distill_1b`): 64.0 / 32.4 / 68.8 / 31.3 / 47.9 / 43.7 / 58.8 / 47.9 / 58.4 / 65.5, mean 51.870.
- 3.3B (`nllb_200_dense_3b`): 64.7 / 32.6 / 69.6 / 30.9 / 46.3 / 43.9 / 60.0 / 48.3 / 59.3 / 66.3, mean 52.190.
- MoE-54B: 64.3 / 34.7 / 69.7 / 32.0 / 45.5 / 43.8 / 58.6 / 48.9 / 59.5 / 66.5, mean 52.350.
- MoE spBLEU(spm-200): dz 13.3, my 17.7.
- Extra: the dense 1.3B (non-distilled) mean is 51.32.
- Deltas over 600M (derived): +1.40, +1.72, +1.88. Parameter ratios: 1.3706B/615M = 2.23x; 3.3B/615M = 5.4x.

### bergamot-beats-nllb: VERIFIED with caveat
Source: https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/db.sqlite (38,899,712 B, Last-Modified 2026-12-16 01:19 GMT). Tables used: `final_evals` and `final_eval_metrics`, dataset `flores200-plus`.

FLORES+ (chrF++ / COMET22 / MetricX24):

| pair | Bergamot model | Bergamot | NLLB-600M |
|---|---|---|---|
| en-ur | indictrans2 run | 50.68 / 0.8316 / 2.77 | 44.68 / 0.7961 / 4.05 |
| en-af | next26 | 67.00 / 0.8654 / 1.97 | 61.21 / 0.8552 / 2.41 |
| en-fr | retrain_hr | 68.82 / 0.8653 / 2.17 | 65.24 / 0.8587 / 2.51 |
| en-ms (tiny) | h1-2025 | 66.81 / 0.8813 / 2.74 | 62.86 / 0.8803 / 2.63 |
| en-vi | test_prompsit | 60.49 / 0.8712 / 2.61 | 55.13 / 0.8579 / 3.05 |

- WMT24++ chrF++: fr 58.23 vs 49.80, ur 51.27 vs 44.34, vi 52.26 vs 43.59. WMT24++ does include a speech domain ("literary, news, social, and speech"). Source: https://arxiv.org/abs/2502.12404
- The evaluated runs are the same runs that have `release_status = Release` in the `exports` table.
- Caveat on en-ms: MetricX24 favours NLLB (2.63 vs 2.74) and COMET22 is a tie (0.8813 vs 0.8803). On BOUQuET, en-ms MetricX is 2.22 for Bergamot vs 1.90 for NLLB. So "beats on all 5" holds for chrF++ (+3.58 to +6.00), not for every metric.
- Parameter ratio (derived): 615.07M / 31.25M = 19.7x; 615.07M / 16.91M = 36.4x.
- Commercial baselines from the same DB (FLORES+ chrF++), Google v2 vs Bergamot: ur 49.98 vs 50.68, af 68.00 vs 67.00, fr 69.28 vs 68.82, ms 68.48 vs 66.81, vi 61.22 vs 60.49.

### firefox-coverage: VERIFIED
- Source: https://firefox.settings.services.mozilla.com/v1/buckets/main/collections/translations-models-v2/records (404 records, fetched 2026-12-16).
- en->X targets present: af, ar, az, be, bg, bn, bs, ca, cs, da, de, el, es, et, eu, fa, fi, fr, gl, gu, he, hi, hr, hu, id, is, it, ja, kn, ko, lt, lv, ml, mr, ms, nb, nl, pl, pt, ro, ru, sk, sl, sq, sr, sv, ta, te, th, tl, tr, ug, uk, ur, vi, zh-Hans, zh-Hant. There is **no ne, dz, sw, my or si**.
- Record dates (last_modified): af base-memory 2026-09-01; fr base-memory 2025-10-03; ms tiny 2025-09-26; ur base-memory 2026-08-24; vi base-memory 2026-01-14.
- Registry DB `training_runs`: 0 runs in either direction for dz, my, ne, si and sw.

### bergamot-sizes: VERIFIED with caveat
DB `exports.model_statistics`:
- base-memory: parameters 31,248,966; encoder_parameters 10,646,820; decoder_parameters 8,314,144; embeddings_bytes 12,288,000 (= 32,000 x 384); byte_size 31,561,787.
- tiny: 16,907,062 / 6,314,532 / 2,400,528; embeddings 8,192,000 (= 32,000 x 256); byte_size 17,141,051.

Configs:
- base-memory: dim-emb 384, enc-depth 6, dec-depth 4, dec-cell ssru, transformer-dim-ffn 1536, heads 8, tied-embeddings-all true.
- tiny: dim-emb 256, enc 6, dec 2 ssru, FFN 1536.
- Remote Settings lexical shortlists decompress to 3,067,772-4,597,684 B.

Caveat on the "about 8.3M decoder MACs/token, about 50x less than NLLB" statement. My recount (derived) gives:
- per decoder layer: SSRU 2x384^2 + cross-attn q,o 2x384^2 + FFN 2x384x1536 = 1,769,472 MACs;
- times 4 layers = 7.08M per step;
- 8,314,144 = those weights + cross-attn K/V weights (computed once per sentence) + biases + the 32,000 output bias.

So `decoder_parameters` **excludes the tied 32,000 x 384 output projection**, which is 12.29M MACs per token at full vocabulary. Per-token decoder cost is therefore:
- about 7.2-7.9M MACs with Bergamot's lexical shortlist (output computed only over shortlisted rows), which is 56-61x below NLLB-600M at full vocabulary;
- about 19.4M MACs without a shortlist, which is 22.6x below.

### nllb-config: VERIFIED
- Sources: https://huggingface.co/facebook/nllb-200-distilled-600M/raw/main/config.json, https://huggingface.co/facebook/nllb-200-distilled-1.3B/raw/main/config.json, https://huggingface.co/facebook/nllb-200-1.3B/raw/main/config.json, https://huggingface.co/facebook/nllb-200-3.3B/raw/main/config.json, https://huggingface.co/google/madlad400-3b-mt/raw/main/config.json
- 600M: 12/12 layers, d_model 1024, FFN 4096, 16 heads, vocab 256,206, relu, scale_embedding true, max_length 200, M2M100 architecture (sinusoidal positions).
- 1.3B and 1.3B-distilled: 24/24, FFN 8192, d 1024.
- 3.3B: d 2048, 24/24, FFN 8192.
- MADLAD-3B: T5, num_layers 32 and num_decoder_layers 32, d_model 1024, d_ff 8192, gated-gelu, 16 heads, d_kv 128, vocab 256,000, tie_word_embeddings false.
- MADLAD recount (derived): 1,073,807,360 (encoder) + 1,342,242,816 (decoder) + 2 x 262,144,000 (untied embedding and lm_head) = 2,940,341,248. Safetensors file size 11,761,587,872 / 4 = 2,940,396,968.

### nllb-param-split: VERIFIED (independent recount, derived)
- Embedding: 256,206 x 1024 = 262,354,944.
- Encoder: 12 x (4x(1024^2+1024) + (1024x4096+4096) + (4096x1024+1024) + 2x2048) + final LN 2048 = 151,156,736.
- Decoder: 12 x (2 attn x 4,198,400 + 8,393,728 FFN + 3x2048 LN) + 2048 = 201,562,112.
- Total 615,073,792. In fp32 that is 2,460,295,168 B, against the pytorch_model.bin of 2,460,457,927 B (HF tree API: https://huggingface.co/api/models/facebook/nllb-200-distilled-600M/tree/main). Gap 162,759 B (0.0066%).
- 1.3B-distilled recount: 1,370,638,336. The file is 5,482,882,236 B, and 5,482,882,236 / 4 = 1,370,720,559.

### nllb-lmhead-macs: VERIFIED (derived)
- Decoder: 12 x 14 x 1024^2 = 176,160,768.
- lm_head: 262,354,944.
- Total 438,515,712; lm_head share 59.8%.
- Encoder: 12 x 12 x 1024^2 = 150,994,944 per source token.
- Trimmed lm_head: 39,232 x 1024 = 40,173,568, giving a 216.33M total (2.03x less).
- Attention score and context MACs (about 2x(t+S)x1024 per layer per step, under 1% at t, S about 30-50) are excluded, which is acceptable.

### nllb-fertility-published: VERIFIED
- Source: https://raw.githubusercontent.com/AleksandarPetrov/tokenization-fairness/main/assets/tokenization_lengths.csv (NLLB column).
- Counts: English 59,548; Sinhala 100,270 (1.684); Burmese 94,542 (1.588); Dzongkha 88,039 (1.478); French 80,419 (1.350); Urdu 77,541 (1.302); Afrikaans 72,721 (1.221); Vietnamese 70,310 (1.181); Nepali 70,172 (1.178); Swahili 67,337 (1.131); Standard Malay 57,306 (0.962).
- The repository README does not state the split. I confirmed it independently: tokenizing FLORES-200 dev+devtest (2,009 lines) with the official `tokenizer.json` reproduces **all 11** totals within 0.08% (en 59,547; si 100,269; my 94,541; dz 88,113; fr 80,468; ur 77,541; af 72,726; vi 70,310; ne 70,171; sw 67,339; ms 57,342).
- Paper: https://arxiv.org/abs/2305.15425

### nllb-decode-steps: CORRECTED
- Inputs: official tokenizer https://huggingface.co/facebook/nllb-200-distilled-600M/resolve/main/tokenizer.json (17,331,176 B, `tokenizers` 0.23.3, add_special_tokens=False) and https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz.
- Cross-check: `sentencepiece.bpe.model` (sentencepiece 0.2.3) gives an identical Sinhala count (100,269).

Devtest mean tokens per sentence (official tokenizer):

| lang | mean | lang | mean |
|---|---|---|---|
| en | 30.28 (21.64 words; 1.399 tok/word) | ur | 39.04 |
| **si** | **50.40** (claim 52.1) | af | 36.78 |
| my | 47.90 | vi | 35.74 |
| dz | 44.16 | ne | 35.49 |
| fr | 40.97 | sw | 34.18 |
| | | ms | 28.93 |

Per-sentence maximum over the 10 targets: mean **53.74**, p50 **52**, p90 **75-76**, max **168**. The claim was 54.7 / 53 / 77 / 175.

Which target is longest:
- Sinhala: strictly longest in 441 sentences (509 including ties);
- Burmese: 254 (307);
- Dzongkha: 175 (209).

Sum over the 10 targets: **393.59** tokens per English sentence, or **413.59** with a language tag and EOS per target. Lockstep steps are about **55.7**; the claim was 56.7.

Root cause: the NLLB normalizer (Precompiled charsmap) maps U+200D (ZWJ) to a space before BPE. The researcher's in-memory BPE evidently skipped it. If I count each ZWJ as one extra token, I reproduce their numbers exactly (p50 53, p90 77, max 175, sum 394.9, si 51.8).

### nllb-vocab-usage: CORRECTED (immaterial)
- Official tokenizer on FLORES dev+devtest: 35,968 distinct ids across the 10 targets; 39,253 including English. Out of 256,204 that is 15.32%.
- Latin-5 union: 22,964 (exact match).
- Non-Latin targets: dzo 2,016; mya 2,553; npi 4,939; sin 1,991; urd 4,314.
- The small difference again comes from Sinhala normalization.

### mt-traffic-per-sentence: CORRECTED (derived)
Same method as the researcher, with corrected step counts: 55.74 lockstep steps and 413.59 total token-steps.

NLLB-600M:
- int8, full vocabulary: 438.52 MB x 55.74 = **24.4 GB** of weight traffic; decoder compute 413.59 x 438.52M = **181.4 GMAC**.
- Trimmed to 39,253 tokens (216.36 MB per step): **12.06 GB** and **89.5 GMAC**.
- int4 trimmed: **6.0 GB**.

Bergamot students:
- base-memory: 413.6 x 8.31 MB = **3.44 GB**. This holds only if a lexical shortlist limits the tied output layer. Without a shortlist each step also reads the 12.29 MB int8 32k x 384 matrix, giving about **8.5 GB** and about 8 GMAC.
- tiny: about 0.99 GB with a shortlist, about 4.4 GB without.
- Only 5 such students exist (af, fr, ms (tiny), ur, vi). The other five would have to be trained.

KV-cache add-on: about 13% (fp32 KV, batch 10), consistent with the claimed 10-15%.

### ct2-arm-no-encoder-reuse: VERIFIED
- `python/cpp/translator.cc` binds only `translate_batch`, `translate_file`, `score_batch`, `score_file`, `unload_model` and `load_model`. Python-side helpers (translate_iterable, score_iterable, generate_tokens) also take source tokens, and there is no encode-only call. Source: https://github.com/OpenNMT/CTranslate2/blob/master/python/cpp/translator.cc
- Quantization docs: int8 runs on "AArch64/ARM64 CPU with the Ruy backend". The CPU fallback table maps float16 and bfloat16 to float32 for **both** "AArch64/ARM64 (Apple)" and "(other)". The claim said "non-Apple"; Apple GPUs have a separate MPS backend. Source: https://github.com/OpenNMT/CTranslate2/blob/master/docs/quantization.md
- The README lists "M2M-100, NLLB, ... MADLAD-400". Source: https://github.com/OpenNMT/CTranslate2
- Encoder waste (derived): 150.99M x 30.28 = 4.57 GMAC, plus cross-attention K/V 12 x 2 x 1024^2 x 30.28 = 0.76 GMAC. Repeated 10 times that is 53.4 GMAC, so about 48 GMAC is wasted.

### android-nllb-speed: VERIFIED
Source: https://arxiv.org/abs/2612.13263 ("VoxNexus-MT-0.6B", v1 2026-12-08), Table 7, HTML version.
- Devices: Galaxy S24, Z Flip4, Pixel 10, A34. One core each (CPU7 / CPU4 / CPU7 / CPU6).
- Inputs: six FLORES-200 inputs (short/medium/long, en->zh and zh->en). Greedy decoding, 512-token cap.

| model (as converted by the authors) | tok/s | first token | request | output tokens | peak PSS |
|---|---|---|---|---|---|
| NLLB-200-Distilled-600M, ORT int4 | 62.36 | 264.1 ms | 1,405.9 ms | 56.9 | 932.8 MiB |
| NLLB-200-1.3B (non-distilled), int4 | 32.20 | 754.6 ms | 3,251.4 ms | 65.2 | 1,527.7 MiB |
| Gemma-3-1B-IT QAT Q4_0 | 13.11 | | | | |
| VoxNexus SPT1 | 115.49 | | | | |
| VoxNexus Q4_0 | 97.77 | | | | |

The author is a vendor, and these are its own ONNX conversions of NLLB. The phone cores (X4, A710, A78) are not the Pi 5's A76 @ 2.4 GHz.

### madlad-quality: VERIFIED
arXiv 2309.04662. I extracted the PDF text with pypdf.
- Table 17 ("<bleu> / <chrf>", sacrebleu), chrF values for NLLB / MT-3B / 7.2B / 10.7B:
  - af 66.6 / 66.1 / 67.6 / 67.3
  - dz 45.4 / 42.5 / 41 / 45.1
  - fr 71.4 / 72.1 / 72.5 / 72.5
  - ms 68.5 / 64.8 / 66.2 / 65.7
  - my 40.1 / 40.5 / 39.1 / 38.3
  - ne 49.7 / 41.8 / 42.1 / 45.2
  - si 48 / 46 / 45.2 / 47.6
  - sw 61.2 / 57.6 / 58.1 / 58.5
  - ur 51.1 / 44 / 44.8 / 45.4
  - vi 59.6 / 57.2 / 58.2 / 58.6
- Table 5, en2xx: NLLB 20.7 / 50.1, MT-3B 17.3 / 44.1.
- Side note: NLLB's en_dz BLEU is 0.6 against 34.2 for MT-3B, while chrF is 45.4. This is a segmentation artifact in BLEU for Dzongkha.

### licenses: VERIFIED with caveat
| model / repo | license | source |
|---|---|---|
| NLLB-600M | cc-by-nc-4.0; card says "is a research model and is not released for production deployment" | https://huggingface.co/facebook/nllb-200-distilled-600M |
| seamless-m4t-v2-large | cc-by-nc-4.0 | HF API |
| MADLAD-400 3B | apache-2.0 | https://huggingface.co/google/madlad400-3b-mt |
| Opus-MT | README: "CC-BY 4.0 license"; HF opus-mt-en-ur tagged apache-2.0 | https://github.com/Helsinki-NLP/Opus-MT |
| HPLT | cc-by-4.0 | HF tag and v2.0 README |
| mozilla/translations | MPL-2.0 | LICENSE |
| **mozilla/firefox-translations-models (the model weights)** | MPL-2.0 | LICENSE |
| M2M-100, SMaLL-100, IndicTrans2 | MIT | |
| Aya-101 | Apache-2.0 | |
| translategemma-4b-it, gemma-3n-E2B-it, gemma-3-4b-it | license:gemma (manual gating) | HF tags |
| Gemma Terms | "Last modified: April 1, 2026"; §1.1(e) Model Derivatives include "methods based on the generation of synthetic data Outputs by Gemma"; §3.2 "restrict (remotely or otherwise)" | https://gemma.ai/resources/terms/ |
| Gemma 4 E2B | apache-2.0 | https://huggingface.co/google/gemma-4-E2B-it |
| HY-MT1.5 | License.txt: "THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA" | https://huggingface.co/tencent/HY-MT1.5-1.8B |

Caveats:
- The conclusion "commercially clean all-10 = MADLAD only" holds for usable quality only. The Apache-2.0 / CC-BY multilingual Opus-MT model nominally covers all 10 but is unusable for dz, ne, si and my.
- TranslateGemma permits commercial use under the restrictive Gemma Terms.
- The Bergamot students are MPL-2.0 and can be shipped commercially for 5 pairs.
- The MADLAD card says "these research models have not been assessed for production usecases".

### fleurs-flores-map: VERIFIED
Source: https://huggingface.co/datasets/google/fleurs/resolve/main/data/en_us/test.tsv (plus dev.tsv and train.tsv), matched against the FLORES-200 tarball.
- test: 647 utterances, 350 unique ids (1660-2009), no id with more than one text, 350/350 exact matches in devtest. id 1660 maps to devtest line 487 (1-based).
- dev: 394 utterances, 150 ids (1510-1659), all in devtest.
- train: 2,602 utterances, 1,476 ids (1-1509): 975 in FLORES dev and 501 in devtest.

### Non-critical findings checked
- **nllb-metrics-devtest-check**:
  - NLLB paper (https://arxiv.org/abs/2207.04672), Table 41 caption: "We report chrF++ scores on Flores-200 devtest set". eng_Latn-xx all-pairs values: 54B 45.3, dense 1.3B 43.5, distilled 1.3B 44.0, distilled 615M 41.8.
  - CSV means over 201 rows: 45.312 / 43.472 / 44.031 / 41.798. Match.
  - Section 8.6.2: "online word-level distillation (Hinton et al., 2015)".
- **nllb-independent-reeval**:
  - `models/huggingface/facebook/nllb-200-distilled-600M.chrf++-scores.txt` in https://github.com/Helsinki-NLP/External-MT-leaderboard: afr 0.60976, dzo 0.28767, fra 0.65194, mya 0.27924, npi 0.47193, sin 0.39024, swh 0.56059, urd 0.44951, vie 0.55138. eng-zsm is absent.
  - M2M100-1.2B: mya 0.13097, sin 0.3161.
  - NTREX mya for 600M / 1.3B-distilled / 1.3B / 3.3B: 0.14356 / 0.1433 / 0.14396 / 0.14403.
  - Sinhala has the largest gap to Meta's numbers (-3.4). This is plausibly linked to NLLB's inability to emit ZWJ (see missed fact 1), but that is not proven.
- **ct2-vmap**:
  - README CPU table (CT2 3.6.0, c5.2xlarge, Xeon Platinum 8275CL, 4 threads): fp32 658.8; int8 860.2 (BLEU 26.78); int8+vmap 1126.2 (BLEU 26.64), +30.9%.
  - OPUS-MT model under CT2 int8: 696.1 tok/s, 516 MB.
  - The README does not state the vocabulary size.
- **rtranslator-nllb**:
  - https://raw.githubusercontent.com/niedev/RTranslator/v2.00/README.md: "normal NLLB onnx model (full int8, no kv-cache)" uses 2.5 GB and takes 8 s for 75 tokens; RTranslator's partial-int8 model with KV cache and split parts uses 1.3 GB and takes 2 s. No device is named.
  - Release "RTranslator 3.0 beta 2" (12 Oct) offers Bergamot, MADLAD-400 3B or HY-MT 1.5 1.8B in place of NLLB.
- **translategemma-metricx**: Appendix A, Table 4 ("using MetricX"), with columns TG 27B/12B/4B and G3 27B/12B/4B:
  - fr_FR: 2.19 / 2.44 / 2.97 vs 2.78 / 3.01 / 3.90
  - sw_KE: 4.45 / 5.36 / 10.65 vs 5.92 / 7.90 / 14.05
  - ur_PK: 3.12 / 3.59 / 5.67 vs 3.86 / 4.86 / 7.80
  - vi_VN: 1.97 / 2.20 / 2.87 vs 2.56 / 2.88 / 3.62
  - pypdf extraction showed no column shift.
- **hplt-coverage**:
  - The HF API lists HPLT/translate-en-{ne,ur,af,ms,si,vi}-v2.0-hplt(_opus) plus en-sw v1.0 and v2.0. There are none for dz, fr or my. Model cards say "Transformer-base", Marian npz.
  - No evaluation scores in the cards or in https://github.com/hplt-project/HPLT-MT-Models/tree/main/v2.0.
- **flores-access**:
  - Tarball: HTTP 200, 25,585,843 B, Last-Modified 2022-07-14. dev 997 and devtest 1012 lines for all 11 files.
  - FLORES+ (HF API): gated "auto", cc-by-sa-4.0, 243 configs including all 11. Checkboxes: "I agree not to re-host FLORES+ in places where it could be picked up by web crawlers" and "If I evaluate using FLORES+, I will ensure that its contents are not in the training data".
- **ntrex-coverage**: https://github.com/MicrosoftTranslator/NTREX
  - LANGUAGES.tsv lists afr, dzo, fra, fra-CA, msa, mya, nep, sin, swa, urd and vie.
  - All `NTREX-128/newstest2019-ref.{afr,dzo,fra,mya,nep,sin,swa,urd,vie,msa}.txt` files return 200. The source has 1,997 lines. License: CC BY-SA 4.0.
- **voxnexus-quality**:
  - arXiv 2612.13263, FLORES C32 all pairs (992 directions, BF16), spBLEU / chrF++ / COMETKiwi-XXL / MetricX-24-XL: NLLB 20.47 / 39.09 / 62.48 / 5.559; VoxNexus 26.25 / 44.49 / 75.24 / 2.942.
  - Appendix A: of the 10 targets, the 33 languages include fr, ur, vi, my and Standard Malay only.
- **dzongkha-specific**:
  - HF API returns 200 for facebook/mms-tts-dzo, Tashi58/nllb-200-600M-Dzo-finetuned and achisingh06/nllb-200-distilled-600M-dzongkha-bhutan-ai.
  - google/smol (cc-by-4.0) has gatitos__en_dz and smolsent/smoldoc en_af, en_sw, en_ur, en_my, en_si and en_ne.
  - Side note for the TTS dimension: facebook/mms-tts-sin and facebook/mms-tts-npi return 401 (not found) from the public API.
- **opusmt-quality**: spot check only, not given a verdict. The tc-bible-big **inc** model (OPUS-MT-leaderboard, `deu+eng+fra+por+spa-inc/opusTCv20230926max50+bt+jhubc_transformer-big_2024-05-30`) scores flores200-devtest chrF eng-sin 0.46418 and eng-urd 0.48363, matching 46.4 and 48.4. Its eng-npi is 0. I did not re-derive the other per-pair maxima.

## Missed decision-critical facts

1. **NLLB cannot emit ZWJ in Sinhala.**
   - In both `tokenizer.json` (Precompiled normalizer) and `sentencepiece.bpe.model`, U+200D normalizes to U+0020, and the 256,204-entry vocabulary has no piece containing ZWJ. Example: "ශ්‍රී ලංකාව" becomes the pieces `▁ශ් ▁රී ▁ලංක ාව` and decodes to "ශ් රී ලංකාව", with a spurious space and no conjunct.
   - In FLORES-200 sin_Sinh, 682 of 1,012 devtest sentences (67%) contain ZWJ (1,370 occurrences), and 656/997 dev sentences do.
   - Consequence: Sinhala text displays incorrectly, and Sinhala TTS input is wrong, unless a post-processor re-inserts ZWJ (for example after al-lakuna before ර/ය) or a different model is used.
   - By contrast, sentencepiece 0.2.3's `nmt_nfkc` rule keeps ZWJ but maps ZWNJ to a space. This matters when training new students.
   - The same NLLB normalizer also sends typographic ‘ ’ “ ” « » and – to `<unk>` in the af/fr references.
2. **CTranslate2 cannot run Bergamot students.**
   - The CT2 Marian converter enforces `transformer-decoder-autoreg == 'self-attention'`. The Mozilla students have `transformer-decoder-autoreg: rnn` with `dec-cell: ssru` (registry `exports.model_config`).
   - CT2 also states "Models already converted with `marian-conv` are not supported", and Firefox ships `model.*.intgemm.alphas.bin`, which is marian-conv output.
   - Running the students on a Pi 5 therefore needs bergamot-translator/Marian with the ruy int8 backend on aarch64, or slimt. slimt supports "tiny" only; "base" is planned. Neither is an officially CI-tested Raspberry Pi path.
   - Sources: https://raw.githubusercontent.com/OpenNMT/CTranslate2/master/python/ctranslate2/converters/marian.py, https://github.com/OpenNMT/CTranslate2/blob/master/docs/guides/marian.md, https://github.com/jerinphilip/slimt
3. **The only small, commercially licensed all-10 model is unusable.** opus-mt-tc-bible-big-deu_eng_fra_por_spa-mul (241M, Apache-2.0/CC-BY-4.0) scores FLORES devtest chrF of dzo 4.6, npi 1.0, sin 12.7 and mya 15.0. There is no cheap licensing escape from NLLB for ne, dz, si and my.
4. **Official MADLAD-3B GGUF quantizations exist in google/madlad400-3b-mt.**
   - Files: model-q2k.gguf 965,486,240 B; model-q3k.gguf 1,264,101,024 B; model-q4k.gguf 1,654,597,280 B; fp32 safetensors 11,761,587,872 B. The card says "quantized model (1.65 GB vs the original 11.8 GB file)" (Candle).
   - So the Apache-2.0 all-10 model fits in Pi 5 RAM. Compute is the real barrier: per-token decoder about 1.34 GMAC plus a 262M lm_head, roughly 3.7x NLLB-600M (derived).
5. **Meta Omnilingual MT** (arXiv 2603.16309, March-May 2026: OMT-NLLB, OMT-LLaMA 1B-8B, 1,600 languages) is the announced successor family to NLLB. I found no public weights as of 2026-12-16. Watch it, because it could change Dzongkha, Sinhala and Burmese options.
6. **Bergamot students are near commercial-API quality on FLORES+.** In the Mozilla registry DB they score within 0-1.7 chrF++ of Google Translate v2 for the 5 covered pairs (ur 50.68 vs 49.98; af 67.00 vs 68.00; fr 68.82 vs 69.28; ms 66.81 vs 68.48; vi 60.49 vs 61.22). On COMET22, Google leads on af, fr, ms and vi by 0.016-0.036, and on ur Bergamot is ahead by 0.0007 (0.8316 vs 0.8309). Microsoft 3.0 is in the same range.

## Local artifacts (scratch, not part of the repo)
- Scripts: `<local scratch folder, not in the repo>\scripts\` (nllb_metrics.py, petrov.py, rs2.py, mozdb_*.py, tok_flores.py, tok_flores2.py, sin_check*.py, fleurs_map.py)
- Downloads: the `dl_*` directories in the same scratchpad.
