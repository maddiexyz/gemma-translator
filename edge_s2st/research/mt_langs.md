# Offline MT from English into the 10 target languages: research notes

Date: 2026-12-16. Dimension: text MT (English to npi_Deva, dzo_Tibt, urd_Arab, afr_Latn, swh_Latn, fra_Latn, zsm_Latn, mya_Mymr, sin_Sinh, vie_Latn).

Conventions:
- "published" = a number taken from a primary source (URL given).
- "DERIVED" = my own arithmetic or computation. The method is stated each time.
- "not found" = I looked for it and could not get a primary number. Note: the shared WebSearch budget ran out partway through this task. After that I used only direct fetches of known primary URLs (HF API, GitHub raw, arXiv PDFs, Mozilla Remote Settings). Some "not found" items could still turn up with more searching.
- chrF and chrF++ are different metrics. chrF++ adds word n-grams and is usually a few points lower. Do not compare across tables that use different metrics. For Burmese and Dzongkha, which are written without spaces between words, BLEU and the word part of chrF++ are hard to interpret. Use chrF, COMET or MetricX with care, and use humans.

---------------------------------------------------------------------------------------------------

## 0. Key points for the design

1. **Dzongkha decides the model family.** Only three public model families have all 10 targets:
   - NLLB-200 (600M / 1.3B / 3.3B / 54B MoE)
   - MADLAD-400 MT (3B / 7.2B / 10.7B)
   - TranslateGemma (4B / 12B / 27B). Dzongkha, Burmese, Sinhala, Malay, Nepali and Afrikaans are in its training data, but none of those six has a published eval.

   Everything else misses Dzongkha: M2M-100, SMaLL-100, SeamlessM4T v2 (also misses Sinhala), Aya-101, HY-MT1.5, VoxNexus-MT, Firefox/Bergamot, HPLT, IndicTrans2 and the Opus-MT bilingual models. In the class that can run on a Pi (under 1B parameters), **NLLB-200-distilled-600M is the only existing single model that covers all 10.**

2. **NLLB-600M quality is uneven.** Meta's FLORES-200 devtest chrF++ for eng->X:
   - fr 67.0, ms 63.5, af 62.4, sw 58.0, vi 56.4, ne 49.0, ur 46.6, si 42.4, dz 30.1, my 29.3. Mean over the 10 is 50.5 (DERIVED).
   - Going to 1.3B-distilled (2.2x the parameters) gives +1.4 mean. Going to 3.3B (5.4x) gives +1.7. Going to the 54B MoE gives +1.9.
   - Nepali gets *worse* with the bigger models (49.0, then 47.9 at 1.3B-distilled, 46.3 at 3.3B).
   - Burmese and Dzongkha stay around 30 chrF++ whatever the size.
   - An independent re-evaluation (Helsinki External-MT-leaderboard) measures NLLB-600M 1-3 chrF++ lower than Meta's own file.

3. **Small per-pair student models (Mozilla Bergamot) beat NLLB-600M where they exist.**
   - Mozilla's own evaluation on FLORES+ (dataset "flores200-plus"), chrF++ for Bergamot vs NLLB-600M: ur 50.7 vs 44.7, af 67.0 vs 61.2, fr 68.8 vs 65.2, ms 66.8 vs 62.9, vi 60.5 vs 55.1.
   - COMET22 is also higher for Bergamot in all 5. MetricX24 favours Bergamot in 4 of 5; Malay is the exception.
   - Size: a Bergamot "base-memory" model has **31.2M parameters**, NLLB-600M has 615M. A "tiny" model has 16.9M.
   - Bergamot covers only af, fr, ms, ur and vi. Mozilla's model registry has **no training runs** for ne, dz, sw, my or si.

4. **Where the compute goes in NLLB-600M.** The vocabulary is 256,206 tokens and the embeddings are tied. The output projection (lm_head) costs 262.4M MACs per generated token, against 176.2M for all 12 decoder layers together. That makes lm_head **about 60% of decoder compute** (DERIVED).
   - On FLORES dev+devtest, the 10 targets plus English use only 39,232 distinct token ids (15.3% of the vocabulary) (DERIVED, from my in-memory tokenization).
   - Trimming the vocabulary to that size would cut per-token decoder MACs about 2x.
   - I did not find any NLLB-specific vocabulary-trimming paper or quality result.

5. **The longest output sets the step count.** Measured in NLLB tokens per FLORES devtest sentence (DERIVED):
   - English source: 30.3
   - Sinhala 52.1, Burmese 47.9, Dzongkha 44.1, French 40.9, Urdu 39.0, Afrikaans 36.8, Vietnamese 35.7, Nepali 35.5, Swahili 34.2, Malay 28.9.
   - If the 10 decoders run in lockstep, the step count per sentence is the per-sentence maximum: mean 54.7, p90 77.
   - Total output tokens across all 10 languages: about 395 per English sentence.

6. **Weight traffic for NLLB-600M per English sentence, 10 targets** (DERIVED; full derivation in §3.5). The encoder runs once; the decoder is batched at 10 and weights are read once per step.
   - int8, full vocabulary: about **24.9 GB** of weight reads
   - int8 with the vocabulary trimmed to 39K: about 12.3 GB
   - int4 with the trimmed vocabulary: about 6.1 GB
   - 10 separate Bergamot base-memory students instead: about 3.5 GB
   - The latency floor is these bytes divided by the measured sustained DRAM bandwidth of the board. That bandwidth comes from the hardware dimension.

7. **CTranslate2 cannot share one encoder pass across targets.** It supports NLLB, M2M-100 and MADLAD, and runs int8 on ARM64 through the Ruy backend. Its Translator API has no "encode once" call. If you batch the same English sentence 10 times with 10 different `target_prefix` values, the encoder and the cross-attention K/V run 10 times: about 53 GMAC per sentence instead of about 5.3 (DERIVED). Getting one shared encoder pass needs a custom ONNX Runtime or ggml graph split. RTranslator shows that kind of split is practical.

8. **Licenses.**
   - NLLB, SeamlessM4T v2: CC-BY-NC-4.0 (non-commercial).
   - MADLAD-400: Apache-2.0.
   - Opus-MT: CC-BY 4.0 per the Helsinki README; the HF repos are tagged apache-2.0.
   - HPLT MT: CC-BY-4.0.
   - Bergamot code and the archived model repo: MPL-2.0.
   - Gemma 3, Gemma 3n, TranslateGemma: Gemma Terms. A model distilled from Gemma outputs counts as a "Model Derivative". Google may restrict use "remotely or otherwise".
   - **Gemma 4: Apache-2.0.**
   - HY-MT1.5: Tencent community license, which does not apply in the EU, UK or South Korea.

9. **Evaluation data for an end-to-end English-speech test.**
   - FLEURS en_us test has 350 sentences (647 utterances). All 350 are FLORES-200 *devtest* sentences: I verified 350/350 by exact text match.
   - The FLEURS `id` is **not** the FLORES line number. Map by exact English text, then take the same line from `{lang}.devtest` for all 10 targets, Dzongkha included.
   - FLEURS en_us *train* contains 501 FLORES devtest sentences, a contamination risk if you fine-tune on FLEURS train.
   - NTREX-128 covers all 10 targets.

---------------------------------------------------------------------------------------------------

## 1. Coverage matrix (English to X)

Y = supported for English to that language. "data-only" = in the training data, but no published eval for that language. Parameter counts come from HF safetensors metadata or file sizes unless noted otherwise.

| System (params) | ne | dz | ur | af | sw | fr | ms | my | si | vi | License | Notes / source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NLLB-200 distilled-600M (615.1M) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | CC-BY-NC-4.0 | All 10 language tokens are in special_tokens_map.json. The FLORES-200 tarball has all 10. |
| NLLB-200 distilled-1.3B (1.371B), 1.3B dense, 3.3B (3.34B DERIVED), MoE 54.5B | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | CC-BY-NC-4.0 | Metrics CSVs below |
| MADLAD-400 MT 3B (2.94B), 7.2B, 10.7B | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Apache-2.0 | dz and my confirmed by en_dz / en_my rows in paper Table 17. T5 architecture, 256k SPM. Target is set with a `<2xx>` prefix. |
| TranslateGemma 4B (4.30B), 12B, 27B | data-only | data-only | Y (WMT24++) | data-only | Y (WMT24++, KE/TZ) | Y (WMT24++) | data-only | data-only | data-only | Y (WMT24++) | Gemma Terms | Report Appendix C: af, dz, fr, ne, sw, vi are in both directions (Table 5). my, ms, si, ur are from English (Table 6). Synthetic data also covers si, my, ms (Appendix B). |
| M2M-100 418M / 1.2B | Y | **no** | Y | Y | Y | Y | Y | Y | Y | Y | MIT | Card lists 100 languages and no dz. Petrov's data: the M2M100 tokenizer maps 96.1% of Dzongkha characters to UNK. |
| SMaLL-100 (332.7M) | Y | no | Y | Y | Y | Y | Y | Y | Y | Y | MIT | Distilled M2M-100, so it has the M2M-100 language set (card not re-read; size and license from HF API) |
| SeamlessM4T v2 large (2.3B) | Y (text) | **no** | Y (text+speech) | Y (text) | Y (text+speech) | Y (text+speech) | Y (text) | Y (text) | **no** | Y (text+speech) | CC-BY-NC-4.0 | HF card and the seamless_communication README table both lack dzo and sin |
| Aya-101 (12.9B, mT5-xxl) | Y | no | Y | Y | Y | Y | Y | Y | Y | Y | Apache-2.0 | mT5's 101 languages, no Dzongkha |
| HY-MT1.5-1.8B (2.04B) / 7B (8.03B) | no | no (has Tibetan `bo`) | Y | no | no | Y | Y | Y | no | Y | Tencent HY Community (not EU/UK/KR) | Card language table |
| VoxNexus-MT-0.6B (631M), arXiv 2612.13263 (Dec 2026) | no | no | Y | no | no | Y | Y | Y | no | Y | not checked | 33-language list in the paper's Appendix A |
| Firefox Translations / Bergamot (Remote Settings 2026-12-16) | no | no | Y base-memory (2026-08-24) | Y base-memory (2026-09-01) | no | Y base-memory (2025-10-03) | Y tiny (2025-09-26) | no | no | Y base-memory (2026-01-14) | MPL-2.0 (repo) | `translations-models-v2` collection. Registry DB has no runs for ne/dz/sw/my/si. |
| HPLT MT v2.0 (Transformer-base, Marian) | Y | no | Y | Y | Y | no | Y | no | Y | Y | CC-BY-4.0 | HF `HPLT/translate-en-{ne,ur,af,sw,ms,si,vi}-v2.0-hplt` and `-hplt_opus`. sw also has v1.0. Marian format only ("transformers: working on this"). |
| Opus-MT bilingual (Marian, HF) | no | no | Y `opus-mt-en-ur` | Y `opus-mt-en-af` | Y `opus-mt-en-sw` (+`en-swc`) | Y `opus-mt-en-fr`, `opus-mt-tc-big-en-fr` | no | no | no | Y `opus-mt-en-vi` | CC-BY 4.0 (README); HF tag apache-2.0 | HF API search, author Helsinki-NLP |
| Opus-MT multilingual group models | Y `opus-mt-en-inc` (npi), tc-bible-big -inc | Y only in non-HF `deu+eng+fra+por+spa-sit` (leaderboard) | Y en-inc, bible-big-inc | Y bible-big-gmw | Y en-mul, bible-big-mul | Y | Y `opus-mt-en-map`/`en-poz` (zsm_Latn), bible-big-pqw | Y `opus-mt-en-sit` (mya) | Y en-inc, bible-big-inc | Y bible-big-mkh/aav | CC-BY 4.0 / apache tag | Quality is poor for ne, my and dz (see §2.6). The tc-bible-big models are about 240M parameters each. |
| IndicTrans2 en-indic 1B (1.12B) / dist-200M (274.6M) | Y | no | Y | no | no | no | no | no | no | no | MIT | 22 scheduled Indian languages |
| Gemma 3 / 3n / Gemma 4 (E2B 5.1B incl. PLE / 2.3B effective) | general LLM | general LLM | general LLM | general LLM | general LLM | general LLM | general LLM | general LLM | general LLM | general LLM | Gemma Terms; **Gemma 4 Apache-2.0** | Only aggregate WMT24++ chrF is published (see §2.8). Gemma 4 E2B/E4B do speech-to-translated-text (AST). No per-language numbers for these targets. |

Dzongkha-specific MT: I found no benchmarked model.
- The HF Hub has small community uploads with no published FLORES/NTREX results; I did not verify them: `Tashi58/nllb-200-600M-Dzo-finetuned`, `achisingh06/nllb-200-distilled-600M-dzongkha-bhutan-ai`, `Zeref02210217-cst/en_to_dzo_nllb_mul_mt_nlp_m4`, `Norphel/En_dzo_translation_transformer_model_n1`, `ngadamo/bhutan-dzongkha-translator`.
- Data: GATITOS en_dz lexicon (in `google/smol`). SMOL also has sentence/doc data for en_af, en_sw, en_ur, en_my, en_si, en_ne (CC-BY-4.0).
- MADLAD-400 lists Dzongkha with very little data.
- For the TTS team: `facebook/mms-tts-dzo` exists.

---------------------------------------------------------------------------------------------------

## 2. Quality numbers

### 2.1 Meta NLLB metrics, FLORES-200 devtest, eng_Latn to X (chrF++), plus MoE spBLEU

Source: metrics CSVs linked from the fairseq NLLB README. The tinyurls resolve to `https://dl.fbaipublicfiles.com/large_objects/nllb/models/<model>/metrics.csv`, last modified 2022-08-02.

Split check: the mean of all 201 eng->xx rows in the 600M CSV is 41.80. The mean over 1.3B-distilled is 44.03, and over 1.3B dense 43.47. These match NLLB paper Table 41 exactly ("chrF++ scores on Flores-200 devtest": 41.8 / 44.0 / 43.5). So these CSVs are **devtest** numbers.

| target | 600M distilled | 1.3B distilled | 1.3B dense | 3.3B dense | MoE 54B chrF++ | MoE spBLEU (spm-200) | MoE spBLEU (spm-100) |
|---|---|---|---|---|---|---|---|
| afr_Latn | 62.4 | 64.0 | 63.5 | 64.7 | 64.3 | 44.4 | 45.0 |
| dzo_Tibt | **30.1** | 32.4 | 31.1 | 32.6 | 34.7 | 13.3 | 4.5 |
| fra_Latn | 67.0 | 68.8 | 68.8 | 69.6 | 69.7 | 56.2 | 55.5 |
| mya_Mymr | **29.3** | 31.3 | 31.3 | 30.9 | 32.0 | 17.7 | 20.8 |
| npi_Deva | 49.0 | 47.9 | 45.8 | 46.3 | 45.5 | 28.7 | 29.5 |
| sin_Sinh | 42.4 | 43.7 | 42.9 | 43.9 | 43.8 | 36.0 | 32.4 |
| swh_Latn | 58.0 | 58.8 | 59.2 | 60.0 | 58.6 | 36.8 | 37.9 |
| urd_Arab | 46.6 | 47.9 | 47.1 | 48.3 | 48.9 | 30.5 | 30.0 |
| vie_Latn | 56.4 | 58.4 | 58.3 | 59.3 | 59.5 | 43.3 | 43.0 |
| zsm_Latn | 63.5 | 65.5 | 65.2 | 66.3 | 66.5 | 45.5 | 45.4 |
| **mean of 10 (DERIVED)** | **50.47** | 51.87 | — | 52.19 | 52.35 | | |

The dense models' CSVs contain only chrF++. spBLEU is published only for the MoE.

X to eng, for reference (600M / 1.3B-dist / 3.3B):
- af 72.9 / 74.9 / 75.8
- dz 36.3 / 39.7 / 40.1
- fr 65.4 / 67.2 / 68.1
- my 51.6 / 54.1 / 54.9
- ne 62.5 / 65.1 / 65.9
- si 56.5 / 59.8 / 60.5
- sw 60.7 / 63.5 / 65.0
- ur 57.8 / 60.9 / 61.7
- vi 58.1 / 60.4 / 61.5
- ms 64.3 / 66.2 / 67.8

NLLB paper Table 41 (devtest chrF++, eng->xx averages over all 201 pairs):
- NLLB-200 54B: 45.3
- dense distilled 1.3B: 44.0
- dense baseline 1.3B: 43.5
- dense distilled 615M: 41.8
- dense baseline 615M: 41.4

The 615M and 1.3B distilled models come from *online word-level* distillation from the 54B MoE (paper §8.6.3).

Model card caveats (published): "research model ... not released for production deployment"; "trained with input lengths not exceeding 512 tokens"; "not intended to be used for document translation"; tested on the Wikimedia domain.

### 2.2 Independent re-evaluation: Helsinki External-MT-leaderboard, FLORES-200 devtest

Source: `scores/chrf_scores.db`, `chrf++_scores.db`, `comet_scores.db` at https://github.com/Helsinki-NLP/External-MT-leaderboard. I queried the SQLite files in memory.

The COMET model is not stated in the files I read. Negative values occur, which suggests an unbounded older model such as wmt20-comet-da (not verified). Do not compare these COMET values with COMET22.

chrF++ / COMET:

| pair | nllb-600M | nllb-1.3B-dist | nllb-1.3B | nllb-3.3B | m2m100_418M | m2m100_1.2B |
|---|---|---|---|---|---|---|
| eng-afr | 61.0 / 0.601 | 62.7 / 0.640 | 62.0 / 0.639 | 62.7 / 0.636 | 53.9 / 0.312 | 61.4 / 0.585 |
| eng-dzo | 28.8 / 0.534 | 30.9 / 0.552 | 30.5 / 0.595 | 30.9 / 0.588 | – | – |
| eng-fra | 65.2 / 0.698 | 67.0 / 0.750 | 66.9 / 0.758 | 67.2 / 0.755 | 61.5 / 0.564 | 65.5 / 0.734 |
| eng-mya | 27.9 / 0.297 | 29.7 / 0.303 | 29.8 / 0.241 | 29.2 / 0.252 | 5.8 / -1.654 | 13.1 / -1.108 |
| eng-npi | 47.2 / 0.697 | 45.8 / 0.584 | 43.9 / 0.467 | 44.8 / 0.553 | – | – |
| eng-sin | 39.0 / 0.613 | 40.8 / 0.690 | 39.7 / 0.591 | 39.6 / 0.586 | 20.6 / -0.516 | 31.6 / 0.266 |
| eng-swh | 56.1 / 0.505 | 57.3 / 0.548 | 57.5 / 0.551 | 58.1 / 0.529 | – | – |
| eng-urd | 45.0 / 0.576 | 46.7 / 0.631 | 45.6 / 0.588 | 46.2 / 0.588 | 37.8 / 0.238 | 37.0 / 0.211 |
| eng-vie | 55.1 / 0.568 | 57.1 / 0.631 | 57.3 / 0.630 | 57.7 / 0.640 | 52.1 / 0.430 | 56.7 / 0.604 |

eng-zsm was not in the DB. Also listed:
- `mozilla/base-memory_enfr`: chrF 69.6, chrF++ 67.4. This beats NLLB-3.3B (chrF++ 67.2).
- `VietAI/envit5-translation` (en-vi): chrF++ 59.4.

NTREX-128 chrF++ in the same DB (600M / 1.3B-dist / 1.3B / 3.3B):
- afr 65.1 / 66.7 / 66.8 / 66.9
- dzo 24.7 / 27.3 / 25.9 / 26.8
- fra 57.6 / 58.8 / 58.4 / 58.4
- mya **14.4** / 14.3 / 14.4 / 14.4. This is flat across all sizes, which suggests a problem with the reference text or its encoding rather than with model quality. Treat it as suspect.
- sin 38.9 / 40.6 / 40.8 / 39.9
- urd 47.2 / 49.3 / 48.1 / 48.5
- vie 55.8 / 57.2 / 57.1 / 57.1
- msa 59.8 / 61.2 / 61.3 / 61.2

### 2.3 Mozilla final evaluations: Bergamot vs Google vs Microsoft vs NLLB-600M vs Opus-MT

Source: Mozilla translations model-registry SQLite (`final_evals`, `final_eval_metrics`) at `https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/db.sqlite`, last modified 2026-12-16. This is the database behind https://mozilla.github.io/translations/model-registry/. Dataset "flores200-plus" means FLORES+; the split was not stated in the rows I read, presumably devtest.

FLORES+ results: chrF++ / COMET22 / MetricX-24 (lower is better):

| pair | Bergamot (run) | Google v2 | Microsoft 3.0 | NLLB-600M | Opus-MT |
|---|---|---|---|---|---|
| en-ur | **50.68 / 0.8316 / 2.77** (base-memory, run "indictrans2") | 49.98 / 0.8309 / 2.81 | 47.88 / 0.8381 / 2.46 | 44.68 / 0.7961 / 4.05 | 26.36 / 0.5851 / 14.00 |
| en-af | **67.00 / 0.8654 / 1.97** (base-memory, "next26") | 68.00 / 0.8812 / 1.31 | 67.42 / 0.8778 / 1.40 | 61.21 / 0.8552 / 2.41 | 60.03 / 0.8220 / 3.85 |
| en-fr | **68.82 / 0.8653 / 2.17** (base-memory, "retrain_hr") | 69.28 / 0.8936 / 1.34 | 68.69 / 0.8844 / 1.61 | 65.24 / 0.8587 / 2.51 | 67.96 / 0.8617 / 2.19 |
| en-ms | **66.81 / 0.8813 / 2.74** (tiny, "h1-2025") | 68.48 / 0.9075 / 1.54 | 68.50 / 0.9017 / 1.88 | 62.86 / 0.8803 / 2.63 | – |
| en-vi | **60.49 / 0.8712 / 2.61** (base-memory, "test_prompsit") | 61.22 / 0.9070 / 1.42 | 62.32 / 0.8921 / 1.93 | 55.13 / 0.8579 / 3.05 | 45.62 / 0.7585 / 7.09 |

The same DB also has WMT24++ (which includes a speech domain) and BOUQuET results, as chrF++ / COMET22 / MetricX:
- en-ur WMT24++: Bergamot 51.27 / 0.7717 / 4.93 vs NLLB 44.34 / 0.7133 / 7.17. BOUQuET: 64.37 / 0.8851 / 1.82 vs 54.39 / 0.8415 / 3.19.
- en-fr WMT24++: 58.23 / 0.7565 / 5.14 vs 49.80 / 0.7196 / 6.04. BOUQuET: 65.64 / 0.8832 / 1.68 vs 62.72 / 0.8614 / 1.91.
- en-vi WMT24++: 52.26 / 0.7718 / 5.94 vs 43.59 / 0.7398 / 6.60. BOUQuET: 72.19 / 0.9115 / 1.84 vs 68.20 / 0.8961 / 2.08.
- en-af BOUQuET: 65.03 / 0.8713 / 1.65 vs 61.47 / 0.8608 / 1.87.
- en-ms BOUQuET: 60.76 / 0.8809 / 2.22 vs 59.76 / **0.8852 / 1.90**. NLLB is better here on the neural metrics.

Model sizes, from the same DB's `exports` table and from Remote Settings:
- base-memory: 31,248,966 params. Encoder 10,646,820; decoder 8,314,144; embeddings 12,288,000 bytes, which is 32,000 x 384 at int8 (DERIVED: 32k vocabulary, dim 384). The model file `model.en{xx}.intgemm.alphas.bin` is 31,561,787 bytes.
- tiny: 16,907,062 params. Encoder 6,314,532; decoder 2,400,528; embeddings 8,192,000 bytes (32,000 x 256). The file is 17,141,051 bytes.
- Lexical shortlist files (`lex.50.50.*.s2t.bin`): ur 3.07 MB, af 3.19 MB, fr 4.37 MB, vi 4.60 MB, ms 3.94 MB. Vocab .spm files are about 0.8 MB.

Architectures, from https://github.com/mozilla/translations/tree/main/pipeline/train/configs/model:
- tiny: emb 256, 6-layer Transformer encoder, FFN 1536, 2-layer SSRU (RNN) decoder.
- base-memory: emb 384, encoder 6, decoder 4 SSRU, FFN 1536.
- base: emb 512, encoder 6, decoder 2 SSRU, FFN 2048.
- The teacher is transformer-big.

### 2.4 MADLAD-400 paper, FLORES-200 en-centric (BLEU / chrF; not chrF++)

Source: arXiv 2309.04662, Table 17. I extracted it with `pdftotext -raw`; `-layout` mode scrambles this table. The en_af and en_si rows match in both modes, so confidence is medium-high.

| target | NLLB-54B | MADLAD MT-3B | MT-7.2B | MT-10.7B |
|---|---|---|---|---|
| af | 38.4 / 66.6 | 38.8 / 66.1 | 40.9 / 67.6 | 40.4 / 67.3 |
| dz | 0.6 / 45.4 | 34.2 / 42.5 | 32.3 / 41.0 | 37.0 / 45.1 |
| fr | 51.4 / 71.4 | 52.5 / 72.1 | 53.4 / 72.5 | 53.2 / 72.5 |
| ms | 42.2 / 68.5 | 37.3 / 64.8 | 39.3 / 66.2 | 38.1 / 65.7 |
| my | 2.9 / 40.1 | 3.3 / 40.5 | 3.1 / 39.1 | 3.5 / 38.3 |
| ne | 16.7 / 49.7 | 10.3 / 41.8 | 10.4 / 42.1 | 11.7 / 45.2 |
| si | 14.7 / 48.0 | 13.5 / 46.0 | 13.4 / 45.2 | 14.2 / 47.6 |
| sw | 32.6 / 61.2 | 29.3 / 57.6 | 30.4 / 58.1 | 30.4 / 58.5 |
| ur | 23.7 / 51.1 | 18.8 / 44.0 | 20.1 / 44.8 | 20.3 / 45.4 |
| vi | 42.3 / 59.6 | 39.1 / 57.2 | 40.5 / 58.2 | 40.5 / 58.6 |

BLEU for dz and my (scripts without spaces, 13a tokenizer) cannot be interpreted; use chrF.

Paper Table 5 averages (en2xx, BLEU / chrF): NLLB 20.7 / 50.1, MT-3B 17.3 / 44.1, MT-7.2B 17.8 / 44.7, MT-10.7B 18.6 / 45.7.

Conclusion: MADLAD-3B, with 2.94B params, a 32+32-layer T5, d_model 1024, d_ff 8192 gated-GELU and an untied 256k vocabulary, is **not better** than NLLB on these targets. It is clearly worse for ne and ur. As an edge model it costs about 5x NLLB-600M's parameters. Its value is the permissive license, for example as a distillation teacher.

### 2.5 TranslateGemma: WMT24++ MetricX-24 (lower is better), per language (Appendix A, Table 4)

Source: arXiv 2601.09012v3 (2026-01-19). pdftotext output, with a caveat: in the extracted text, the TranslateGemma-27B column is shifted down one row starting at `ensr_RS`. I realigned it using the body text, which says "English to Swahili: 5.92 down to 4.45". The realigned 27B values for sw_TZ, ur and vi are medium confidence.

| pair | TG-27B | TG-12B | TG-4B | Gemma3-27B | Gemma3-12B | Gemma3-4B |
|---|---|---|---|---|---|---|
| en-fr_FR | 2.19 | 2.44 | 2.97 | 2.78 | 3.01 | 3.90 |
| en-sw_KE | 4.45 | 5.36 | **10.65** | 5.92 | 7.90 | 14.05 |
| en-sw_TZ | 4.30 | 5.25 | 10.30 | 5.73 | 7.85 | 13.89 |
| en-ur_PK | 3.12 | 3.59 | 5.67 | 3.86 | 4.86 | 7.80 |
| en-vi_VN | 1.97 | 2.20 | 2.87 | 2.56 | 2.88 | 3.62 |

WMT24++ averages over 55 pairs, MetricX / COMET22 (Table 1):
- 27B: TranslateGemma 3.09 / 84.4 vs Gemma 3 4.04 / 83.1
- 12B: 3.60 / 83.5 vs 4.86 / 81.6
- 4B: 5.32 / 80.1 vs 6.97 / 77.2

ne, dz, af, ms, my and si are not in WMT24++. I found no per-language eval for them.

The models are 4B/12B/27B LLMs; the 4B has 4.30B params per HF. In this study, TranslateGemma is useful as a **teacher or offline reference**, not as an on-device 10-way real-time translator.

### 2.6 Opus-MT / Tatoeba: best released models on FLORES-200 devtest

Source: OPUS-MT-leaderboard `scores/chrf_scores.db` and `comet_scores.db` (SQLite, queried in memory). Same Helsinki pipeline as §2.2, so chrF is comparable with the §2.2 chrF values.

| pair | best Opus-MT model | chrF | COMET | NLLB-600M chrF (§2.2 DB) |
|---|---|---|---|---|
| eng-afr | gmw-gmw transformer-big 2022-08-11 | 68.4 | 0.670 | 63.2 |
| eng-dzo | deu+eng+fra+por+spa-sit bible-big 2024-05-30 | 24.4 | 0.785 | 37.7 |
| eng-fra | eng-fra opusTCv20210807+bt transformer-big | 72.5 | 0.818 | 67.0 |
| eng-mya | deu+eng+fra+por+spa-sit bible-big | 32.6 | 0.758 | 35.1 |
| eng-npi | eng-inc opus1m+bt 2021-04-13 | **21.2** | -0.473 | 51.9 |
| eng-sin | deu+eng+fra+por+spa-inc bible-big | 46.4 | 0.821 | 43.1 |
| eng-swh | eng-swa opus 2021-02-23 | 53.1 | 0.776 | 58.6 |
| eng-urd | deu+eng+fra+por+spa-iir bible-big | 48.4 | 0.775 | 47.2 |
| eng-vie | deu+eng+fra+por+spa-aav / -mkh bible-big | 60.0 | 0.868 / 0.870 | 55.2 |
| eng-zsm | eng-msa opus+bt 2021-04-16 | 53.0 | 0.835 | – |

From the model card of `opus-mt-tc-bible-big-deu_eng_fra_por_spa-inc` (239.8M params): FLORES-200 devtest eng-sin chrF 45.7 / BLEU 11.8; eng-urd chrF 48.2 / BLEU 20.6; NTREX eng-nep chrF 43.3; TICO19 eng-nep chrF 54.4.

The old bilingual `opus-mt-en-ur` is poor (Mozilla eval: chrF++ 26.4). HPLT v2 quality numbers: **not found** in this session. The repo README has no score tables; the models are in Marian format.

### 2.7 IndicTrans2, HY-MT, VoxNexus, Aya

- IndicTrans2: covers only npi and urd among the targets. HF repo is gated. I did not retrieve per-language FLORES numbers for npi/urd in this session (not found here).
- VoxNexus-MT-0.6B (arXiv 2612.13263, Table 4, FLORES "C32 all-pairs", 992 directions) vs NLLB-200-distilled-600M:
  - spBLEU 26.25 vs 20.47
  - chrF++ 44.49 vs 39.09
  - COMETKiwi-XXL 75.24 vs 62.48
  - MetricX-24-XL 2.942 vs 5.559
  - It covers only fr, ur, vi, ms and my among the targets.
- HY-MT1.5 and Aya-101: no per-language numbers retrieved for these targets.

### 2.8 Gemma LLMs (aggregate MT only)

- Gemma 3 PT, WMT24++ chrF: 1B 36.7, 4B 48.4, 12B 53.9, 27B 55.7. FLoRes: 29.5 / 39.2 / 46.0 / 48.8. Source: https://gemma.ai/models/gemma-3/
- Gemma 3n IT, WMT24++ chrF: **E2B 42.7, E4B 50.1**. Source: https://gemma.ai/models/gemma-3n/model-card/
- Gemma 4 (HF card for `google/gemma-4-E2B-it`, created 2026-03-02, Apache-2.0):
  - E2B is 2.3B effective, 5.1B with embeddings; 35 layers; 262K vocabulary; ~300M audio encoder.
  - Audio benchmarks: CoVoST E2B 33.47, E4B 35.54; FLEURS (lower is better) 0.09 / 0.08.
  - "Out-of-the-box support for 35+ languages, pre-trained on 140+".
  - No per-language MT numbers.

---------------------------------------------------------------------------------------------------

## 3. Roofline facts

### 3.1 Configs, published (HF config.json)

| model | enc L | dec L | d_model | FFN | heads | vocab | act | pos-emb | tied |
|---|---|---|---|---|---|---|---|---|---|
| nllb-200-distilled-600M | 12 | 12 | 1024 | 4096 | 16 | 256,206 | ReLU | sinusoidal (no params) | yes (see 3.2) |
| nllb-200-distilled-1.3B and nllb-200-1.3B | 24 | 24 | 1024 | 8192 | 16 | 256,206 | ReLU | sinusoidal | yes |
| nllb-200-3.3B | 24 | 24 | 2048 | 8192 | 16 | 256,206 | ReLU | sinusoidal | yes |
| madlad400-3b-mt (T5) | 32 | 32 | 1024 | 8192 gated-GELU | 16 (d_kv 128) | 256,000 | gated-GELU | relative buckets | **no** (`tie_word_embeddings: false`) |

All NLLB variants use `scale_embedding: true` and `max_position_embeddings: 1024`. The generation config sets `max_length: 200`.

### 3.2 Parameter split for NLLB-600M (DERIVED from the config; biases and LayerNorms included)

- Shared embedding: 256,206 x 1024 = **262,354,944**.
- Encoder layer: q/k/v/o 4 x (1024² + 1024) = 4,198,400; 2 LayerNorms 4,096; FFN (1024x4096 + 4096) + (4096x1024 + 1024) = 8,393,728. Layer total 12,596,224. x12 = 151,154,688, plus final LN 2,048 = **151,156,736**.
- Decoder layer: self-attention 4,198,400 + cross-attention 4,198,400 + FFN 8,393,728 + 3 LN 6,144 = 16,796,672. x12 = 201,560,064, plus final LN = **201,562,112**.
- Total **615,073,792**. At 4 bytes that is 2,460,295,168 B. The published `pytorch_model.bin` is 2,460,457,927 B, a gap of 0.007% (pickle overhead).
- This **confirms tied input/output embeddings**: an untied lm_head would add 262M params, about 1.05 GB in fp32.
- Split: embeddings 42.7%, encoder 24.6%, decoder 32.8%.

NLLB-1.3B-distilled (DERIVED):
- Embeddings 262.35M; encoder 24 x 20.99M = 503.7M; decoder 24 x 25.19M = 604.5M. Total about 1.3706B.
- Published fp32 file: 5,482,882,236 B / 4 = 1.3707B.

NLLB-3.3B (DERIVED): embeddings 524.7M + encoder 1.208B + decoder 1.611B = 3.344B.

### 3.3 MACs per token for NLLB-600M (DERIVED; attention-score MACs left out because they are under 1% at about 30 tokens)

- Encoder, per source token: 12 x (4 x 1024² + 8 x 1024²) = 12 x 12,582,912 = **151.0M**.
- Cross-attention K/V projection of the encoder output, once per sentence if shared across targets: 12 x 2 x 1024² = 25.2M per source token.
- Decoder, per generated token, per sequence:
  - layers: 12 x (self-attention 4 x 1024² + cross-attention Q,O 2 x 1024² + FFN 8 x 1024²) = 12 x 14,680,064 = **176.2M**
  - lm_head: 256,206 x 1024 = **262.4M**
  - total **438.5M**, of which lm_head is 59.8%.
- With the vocabulary trimmed to 39,232 (the FLORES-observed union, §3.4): lm_head 40.2M, total 216.3M per token (2.03x fewer).
- Compare the Bergamot base-memory decoder: 8.31M params, so about 8.3M MACs per token plus the shortlisted output rows. Without a shortlist the upper bound is 8.3M + 32,000 x 384 = 20.6M. NLLB-600M therefore needs 21-53x more MACs per generated token (DERIVED).

### 3.4 Tokenizer fertility (NLLB SentencePiece BPE, shared vocab with 256,204 entries plus specials)

Published: Petrov et al. (NeurIPS 2023), `assets/tokenization_lengths.csv`.
- They used the NLLB tokenizer `facebook/nllb-200-distilled-600M` (`tokenizer.tokenize`, no special tokens).
- Input: FLORES-200 dev+devtest, 2009 sentences, joined with spaces.

| language | NLLB tokens (dev+devtest) | ratio vs English | per sentence (DERIVED, /2009) | NLLB UNK char fraction |
|---|---|---|---|---|
| English | 59,548 | 1.00 | 29.6 | 0.00034 |
| Sinhala | 100,270 | **1.68** | 49.9 | 0.00097 |
| Burmese | 94,542 | **1.59** | 47.1 | 0.00034 |
| Dzongkha | 88,039 | **1.48** | 43.8 | 0.00053 |
| French | 80,419 | 1.35 | 40.0 | 0.0041 |
| Urdu | 77,541 | 1.30 | 38.6 | 0.00043 |
| Afrikaans | 72,721 | 1.22 | 36.2 | 0.0046 |
| Vietnamese | 70,310 | 1.18 | 35.0 | 0.00070 |
| Nepali | 70,172 | 1.18 | 34.9 | 0.0014 |
| Swahili | 67,337 | 1.13 | 33.5 | 0.00061 |
| Standard Malay | 57,306 | 0.96 | 28.5 | 0.0014 |

For comparison, the same file gives UTF-32 characters: Burmese 320,882 vs English 259,170.

**DERIVED, my own in-memory re-tokenization.**
- Method: pure-Python BPE using the merges in NLLB's HF `tokenizer.json`, with NFKC and whitespace collapse standing in for the precompiled charsmap, over the FLORES-200 tarball. No files were written.
- Validation: my dev+devtest totals match Petrov within 0.1% for 10 of the 11 languages. Sinhala is +3.3% because of normalization differences.
- Statistics on **devtest (1012 sentences)**, tokens per sentence excluding the language tag and EOS:

| lang | mean | p50 | p90 | max | mean per-sentence ratio vs English | distinct ids used (dev+devtest) |
|---|---|---|---|---|---|---|
| eng_Latn (source) | 30.3 | 29 | 44 | 84 | 1.00 | 8,852 |
| npi_Deva | 35.5 | 34 | 52 | 103 | 1.18 | 4,937 |
| dzo_Tibt | 44.1 | 42 | 65 | 133 | 1.49 | 2,015 |
| urd_Arab | 39.0 | 37 | 57 | 107 | 1.30 | 4,313 |
| afr_Latn | 36.8 | 35 | 53 | 104 | 1.22 | 7,869 |
| swh_Latn | 34.2 | 33 | 48 | 102 | 1.14 | 7,090 |
| fra_Latn | 40.9 | 39 | 59 | 116 | 1.36 | 8,137 |
| zsm_Latn | 28.9 | 28 | 41 | 76 | 0.96 | 8,148 |
| mya_Mymr | 47.9 | 45 | 69 | 132 | 1.60 | 2,543 |
| sin_Sinh | 52.1 (about 3% high) | 50 | 75 | 175 | 1.73 | 1,977 |
| vie_Latn | 35.7 | 34 | 52 | 86 | 1.19 | 4,837 |

- English: 21.64 words per devtest sentence, so 1.40 NLLB tokens per word (DERIVED).
- **Per-sentence maximum over the 10 targets**, which is the step count for a lockstep batched decoder: mean 54.7, p50 53, p90 77, max 175. The longest language is Sinhala in 519/1012 sentences, Burmese in 246, Dzongkha in 185, French in 33.
- Sum of output tokens across the 10 targets: **395.1 per English sentence** (sum of means). With the language tag and EOS for each target, that is **415.1 decoder token-steps**.
- Vocabulary actually used on FLORES dev+devtest: union of the 10 targets is **35,946** ids; with English, **39,232** of 256,204 (15.3%).
  - The 5 Latin-script targets together use 22,964.
  - The non-Latin targets use only 2.0k-4.9k ids each.
  - FLORES is small, so this is a *lower bound* for a trimmed vocabulary. Mine a larger corpus before trimming.

### 3.5 Workload per English sentence, all 10 targets (DERIVED; FLORES devtest means; weights int8 at 1 byte per param unless stated)

| design | compute | weight traffic (decoder weights re-read every step; Pi caches far smaller than the weights) |
|---|---|---|
| NLLB-600M, encoder once + cross-attention K/V once, 10 decoders batched in lockstep, full vocabulary | encoder 30.3 x 151.0M = 4.58 GMAC; K/V 0.76 GMAC; decoder 415.1 x 438.5M = **182.0 GMAC** | 438.5 MB per step x 56.7 steps = **24.9 GB** |
| same, vocabulary trimmed to 39,232 | decoder 415.1 x 216.3M = 89.8 GMAC | 216.3 MB x 56.7 = **12.3 GB** |
| same, int4 weights (trimmed / full) | same MACs | **6.1 GB / 12.4 GB** |
| NLLB-600M via CTranslate2 with the same source batched 10x (no encoder reuse) | encoder + K/V x10 = 53.4 GMAC, plus the decoder as above | as above |
| 10 Bergamot base-memory students (separate models), assuming the same token counts as NLLB | encoders 10 x 10.65M x about 30 = about 3.2 GMAC; decoders about 415 x 8.3M = about **3.5 GMAC** plus shortlist rows | about 415 x 8.3 MB = about **3.5 GB** (int8 intgemm) |
| 10 Bergamot tiny students | about 1.9 GMAC (encoders) + about 1.0 GMAC (decoders) | about **1.0 GB** |

Second-order traffic not included above: KV cache. At fp32 with batch 10, the self-attention KV cache is about 1 MB per decoded position per step summed over layers; at an average position of about 28 that is about 27 MB per step. Unshared cross-attention K/V adds about 30 MB per step; shared adds about 3 MB. Together this adds roughly 10-15% to NLLB's per-step traffic.

The latency floor for each design is weight traffic divided by the measured sustained DRAM bandwidth of the board, and compute divided by the measured sustained int8 GEMM rate. Both rates come from the hardware dimension. I did not put a Pi 5 number here.

---------------------------------------------------------------------------------------------------

## 4. Speed evidence and optimization tools

- **Raspberry Pi 4 or 5 measurements of NLLB (CTranslate2 or ONNX): not found.** My only general search before the budget ran out turned up int8 CT2 conversions on HF but no Pi benchmarks:
  - `JustFrederik/nllb-200-distilled-600M-ct2-int8`
  - `OpenNMT/nllb-200-3.3B-ct2-int8`
  - `entai2965/nllb-200-distilled-1.3B-ctranslate2`
- **Android phones, single thread, published** (VoxNexus paper arXiv 2612.13263 v1, Table 7, 8 Dec 2026):
  - Setup: Galaxy S24, Galaxy Z Flip4, Pixel 10, Galaxy A34. One CPU core pinned. Six FLORES inputs (en-zh and zh-en), greedy decoding, 2 warmups + 6 timed reps, averaged across devices. ORT version and int4 scheme not stated.

  | model | quantization | decode tok/s | first token | request time | peak PSS | mean output tokens |
  |---|---|---|---|---|---|---|
  | **NLLB-200-distilled-600M** | ORT int4 | 62.36 | 264.1 ms | 1,405.9 ms | 932.8 MiB | 56.9 |
  | NLLB-200-1.3B | ORT int4 | 32.20 | 754.6 ms | 3,251.4 ms | 1,527.7 MiB | – |
  | Gemma-3-1B-IT | QAT Q4_0 | 13.11 | 1,163 ms | – | 1,065 MiB | – |
  | Hy-MT2-1.8B | Q4_0 | 13.06 | – | – | – | – |
  | VoxNexus-0.6B | Q4_0 | 97.77 | – | – | – | – |

  Phone big cores are not Pi 5 Cortex-A76 cores. Use these only as a relative ranking.
- **RTranslator v2.x** (README, NLLB-distilled-600M ONNX, *device not stated*, anecdotal):
  - Stock "full int8, no kv-cache": 2.5 GB RAM, 8 s for 75 tokens.
  - RTranslator's "partial int8, with kv-cache, separated parts": 1.3 GB, 2 s for 75 tokens, which is about 27 ms per token (DERIVED).
  - RTranslator 3.0 (beta 2026-08/10; v3.00 branch pushed 2026-12-14) **dropped NLLB**. It now offers Bergamot, MADLAD-400 3B or HY-MT1.5-1.8B instead ("better translation quality than NLLB 54B", per the developer; no numbers).
- **CTranslate2** (README / docs, master branch):
  - Supports M2M-100, NLLB, MADLAD-400, T5, Whisper and others.
  - CPU backends: MKL and oneDNN on x86; "AArch64/ARM64 CPU with the Ruy backend" for int8.
  - On ARM64 that is not Apple, float16 and bfloat16 fall back to float32 (implicit conversion table), so the useful CPU type on a Pi is int8.
  - Benchmark on a 4-thread Xeon 8275CL with an OpenNMT-py Transformer-base en-de, target tokens per second:
    - CT2 fp32 658.8
    - int16 733.0
    - int8 860.2
    - **int8 + vmap 1126.2 (+31%)**, BLEU 26.78 -> 26.64
    - OPUS-MT model under CT2 int8: 696.1 tok/s, 516 MB
  - vmap is dynamic target-vocabulary reduction. You build a source-n-gram to target-token map, pass it to the converter with `--vocab_mapping`, and translate with `use_vmap=True`.
  - The Python Translator exposes only `translate_batch`, `translate_file`, `score_batch`, `score_file` and load/unload. **There is no encoder-only call**, so encoder reuse across the 10 targets is not available in CT2. I inferred this from the API surface (`python/cpp/translator.cc`).
- **Vocabulary trimming**:
  - `lm-vocab-trimmer` (Ushio et al., Findings EMNLP 2023, arXiv 2305.15020): tested on mT5, mBART and XLM-R. README: "in general around 50% of the original vocabulary size is enough"; it recommends 60k as the target. NLLB is not covered there.
  - **NLLB-specific trimming results: not found.**
  - Bergamot uses lexical shortlists (`lex.50.50`: top-50 translations per source token plus the 50 most frequent).
- **Smaller distillations covering these languages**:
  - None under 600M covers all 10.
  - Partial coverage: SMaLL-100 (332.7M, 9/10, no dz); IndicTrans2-dist-200M (ne, ur); Bergamot students (af, fr, ms, ur, vi); VoxNexus-0.6B (fr, ur, vi, ms, my).
  - The NLLB paper also describes a 515M offline-distilled Wikipedia student (25 languages, §8.6), which was not released as a general model as far as I found.

---------------------------------------------------------------------------------------------------

## 5. Licenses and what they mean in practice

| artifact | license (source) | practical effect |
|---|---|---|
| NLLB-200 (all sizes), metrics | CC-BY-NC-4.0 (HF license tag) | Non-commercial only. The card also calls it a research model "not released for production deployment". Students distilled from NLLB outputs are a legal grey zone; not resolved here. |
| SeamlessM4T v2 | CC-BY-NC-4.0 | Same non-commercial limit |
| MADLAD-400 MT models | Apache-2.0 | Permissive. The best legally clean all-10 teacher for distillation. |
| Opus-MT / Tatoeba models | CC-BY 4.0 per the Helsinki Opus-MT README; HF metadata for `opus-mt-en-*` says apache-2.0 | Commercial use allowed with attribution. Tatoeba-Challenge *training data* is CC-BY-NC-SA. |
| HPLT MT v2.0 | CC-BY-4.0 (HF card) | Permissive with attribution |
| Firefox / Bergamot | MPL-2.0 (mozilla/translations; firefox-translations-models archived) | Permissive (file-level copyleft for modified files) |
| M2M-100, SMaLL-100 | MIT | Permissive, but no Dzongkha |
| IndicTrans2 | MIT (checkpoints); HF repo gated (auto) | Permissive |
| Aya-101 | Apache-2.0 | Permissive; 12.9B params |
| Gemma 3 / 3n / TranslateGemma | Gemma Terms of Use (last modified 2026-04-01) | Downstream use restrictions must be passed on. A "Notice" file is required. Google "reserves the right to restrict (remotely or otherwise) usage". **Models trained on Gemma outputs are Model Derivatives**, while outputs themselves are not. |
| Gemma 4 (E2B/E4B/...) | Apache-2.0 (HF tag and card link `ai.google.dev/gemma/docs/gemma_4_license`) | Permissive |
| HY-MT1.5 | Tencent HY Community License | "does not apply in the European Union, United Kingdom and South Korea". A separate license is needed above 100M monthly active users. |
| FLORES-200 (original) / FLORES+ | FLORES+: CC-BY-SA-4.0, HF gated "auto" | FLORES+ gate checkboxes: "I agree not to re-host FLORES+ in places where it could be picked up by web crawlers" and "If I evaluate using FLORES+, I will ensure that its contents are not in the training data" |
| NTREX-128 | CC-BY-SA-4.0 | |
| FLEURS | CC-BY-4.0 | |
| SMOL / GATITOS (google/smol) | CC-BY-4.0 | Fine-tuning / distillation data for af, sw, ur, my, si, ne (sentences/docs) and dz (lexicon) |

---------------------------------------------------------------------------------------------------

## 6. Evaluation data

- **FLORES-200, original**: https://tinyurl.com/flores200dataset -> `https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz` (25,585,843 B, last modified 2022-07-14, HTTP 200 on 2026-12-16).
  - dev has 997 sentences, devtest 1012. The hidden test split is not public.
  - All 10 target files plus `eng_Latn` are present.
  - The metadata TSVs have URL / domain / topic and no id column.
  - The README points to FLORES+ / OLDI for newer versions and to HF `facebook/flores`.
- **FLORES+**: https://huggingface.co/datasets/openlanguagedata/flores_plus. HF API: gated "auto", 243 configs including all 11 needed. Card last modified 2026-12-14. License and terms are in §5. The GitHub repo `openlanguagedata/flores` is no longer maintained and points to HF.
- **FLEURS**: https://huggingface.co/datasets/google/fleurs. "2009 n-way parallel sentences from the FLoRes dev and devtest", with new splits of 1509 / 150 / 350 sentences. The `id` field is described as "ID of audio sample".
  - **DERIVED mapping check** (in memory, `data/en_us/*.tsv` against the FLORES-200 tarball):
    - en_us test: 647 utterances, 350 unique ids (1660-2009). **All 350 English texts are verbatim FLORES-200 devtest lines**, but the `id` is not `line_index` (for example id 1660 -> devtest line 487).
    - Map by exact English text match, then take the same line number from `{lang}.devtest` for each target.
    - en_us dev: 394 utterances, 150 ids, all devtest.
    - en_us train: 2602 utterances, 1476 ids. 975 are FLORES dev and **501 are FLORES devtest**.
    - Do not fine-tune ASR or MT on FLEURS train and then evaluate on FLORES devtest without filtering.
- **NTREX-128**: https://github.com/MicrosoftTranslator/NTREX. WMT19 English news source, 1997 sentences. References exist for **all 10**: `newstest2019-ref.{afr,dzo,fra,mya,nep,sin,swa,urd,vie,msa}.txt` (also `fra-CA`). License CC-BY-SA-4.0. The Burmese NTREX scores in §2.2 look anomalous.
- Other in-domain benchmarks in Mozilla's DB: WMT24++ (has a speech domain; covers fr, sw, ur and vi among the targets) and BOUQuET.

---------------------------------------------------------------------------------------------------

## 7. Design implications (my analysis, not published results)

1. **For all 10 languages on one Pi-class device, today's only off-the-shelf option is NLLB-200-distilled-600M**, with a custom runtime that:
   - runs the encoder and cross-attention K/V **once**
   - decodes the 10 targets as a batch, removing finished rows (otherwise the longest target, usually Sinhala, Burmese or Dzongkha, sets the cost)
   - trims or shortlists the 256k vocabulary
   - uses int4 or int8 weights

   At sentence granularity its weight traffic is about 6-25 GB per English sentence (DERIVED, §3.5). Compare that with the board's measured bandwidth before promising under 1 s.
2. **A hybrid is lighter by an order of magnitude** (DERIVED). Use Bergamot students where they exist: af, fr, ms, ur, vi, each better than NLLB-600M on chrF++ and COMET22 and about 31M params. Use NLLB-600M, ideally pruned or trimmed to only the remaining targets, for ne, dz, sw, my and si. NLLB's decode work then shrinks to 5 rows.
3. **Biggest open lever**: train Bergamot-style students for ne, sw, si, my and dz with Mozilla's open pipeline (MPL-2.0).
   - The teacher would be MADLAD (Apache-2.0) or NLLB-3.3B (non-commercial).
   - Data: OPUS, HPLT, SMOL, GATITOS.
   - Dzongkha and Burmese have the least data and the weakest teachers: NLLB-54B dz chrF++ 34.7, my 32.0. Expect low quality for them however much compute you add.
4. **Streaming**: NLLB was trained on full sentences. Getting under 1 s for live speech probably means re-translating growing prefixes, which multiplies decode work, or chunking at clause boundaries.
   - Arivazhagan et al. 2020 (https://arxiv.org/abs/2004.03643) found re-translation competitive with streaming systems "even when revisions are heavily limited". Their gains came from prefix-pair data augmentation plus wait-k inference, so plain NLLB would likely need prefix fine-tuning to behave well.
5. **Metric warning**: chrF++ of about 30 for my and dz does not compare to chrF++ of about 60 for fr or af. Scripts without spaces lower the word n-gram part. COMET-family encoders cover Dzongkha poorly. Plan a human check for dz, my and si.

---------------------------------------------------------------------------------------------------

## 8. Open questions

- Measured NLLB-600M int8 (CT2 Ruy) and int4 (ORT MatMulNBits / ggml) speed on a Pi 5 with 4 threads; no published number found.
- How large a vocabulary covering the 10 targets would be if mined from a large corpus. FLORES gives a lower bound of 39K ids. How much quality does trimming cost?
- Whether NLLB tolerates ASR-style input (no punctuation or casing, disfluencies, conversational register). No numbers found. WMT24++ has a speech domain; NLLB-600M does notably worse there than Bergamot (§2.3).
- Whether Mozilla plans ne, sw, si or my models. There are no registry runs as of 2026-12-16.
- HPLT v2 en->X quality numbers. Not retrieved.
- Per-language numbers for TranslateGemma, MADLAD and Gemma 3n/4 on ne, dz, af, ms, my and si under a common metric (MetricX / COMET22). Not found.
- Whether the HF community Dzongkha fine-tunes beat base NLLB on FLORES dzo. They are unbenchmarked.

---------------------------------------------------------------------------------------------------

## Sources (all fetched or queried 2026-12-16)

NLLB
- https://github.com/facebookresearch/fairseq/blob/nllb/examples/nllb/modeling/README.md
- https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_distill_600m/metrics.csv
- https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_distill_1b/metrics.csv
- https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_1b/metrics.csv
- https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_dense_3b/metrics.csv
- https://dl.fbaipublicfiles.com/large_objects/nllb/models/nllb_200_moe_54b/metrics.csv
- https://arxiv.org/abs/2207.04672 (NLLB paper; Table 41, §8.6)
- https://huggingface.co/facebook/nllb-200-distilled-600M (card; config.json; special_tokens_map.json; tokenizer.json; file sizes via https://huggingface.co/api/models/facebook/nllb-200-distilled-600M/tree/main)
- https://huggingface.co/facebook/nllb-200-distilled-1.3B , https://huggingface.co/facebook/nllb-200-1.3B , https://huggingface.co/facebook/nllb-200-3.3B

Tokenization
- https://arxiv.org/abs/2305.15425 ; https://github.com/AleksandarPetrov/tokenization-fairness (assets/tokenization_lengths.csv, assets/tokenization_unknown_fraction.csv, compute/compute_tokenizations.py, compute/tokenizer_interface.py)

Independent leaderboards
- https://github.com/Helsinki-NLP/External-MT-leaderboard (scores/*.db)
- https://github.com/Helsinki-NLP/OPUS-MT-leaderboard (scores/*.db)

Mozilla / Bergamot
- https://firefox.settings.services.mozilla.com/v1/buckets/main/collections/translations-models-v2/records
- https://firefox.settings.services.mozilla.com/v1/buckets/main/collections/translations-models/records (and main-preview)
- https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/db.sqlite
- https://mozilla.github.io/translations/model-registry/ ; https://mozilla.github.io/translations/firefox-models/
- https://github.com/mozilla/translations/tree/main/pipeline/train/configs/model
- https://github.com/mozilla/firefox-translations-models (archived)
- https://hacks.mozilla.org/2022/06/training-efficient-neural-network-models-for-firefox-translations/ (background, not re-read)

MADLAD-400
- https://huggingface.co/google/madlad400-3b-mt (card + config.json)
- https://arxiv.org/abs/2309.04662 (Tables 5, 17)

TranslateGemma / Gemma
- https://arxiv.org/abs/2601.09012 (v3; Tables 1, 4; Appendices B, C)
- https://blog.google/innovation-and-ai/technology/developers-tools/translategemma/
- https://huggingface.co/google/translategemma-4b-it
- https://gemma.ai/models/gemma-3/ ; https://gemma.ai/models/gemma-3n/model-card/
- https://huggingface.co/google/gemma-4-E2B-it ; https://ai.google.dev/gemma/docs/gemma_4_license
- https://gemma.ai/resources/terms/

Other models
- https://huggingface.co/facebook/m2m100_418M
- https://huggingface.co/facebook/seamless-m4t-v2-large ; https://github.com/facebookresearch/seamless_communication/blob/main/docs/m4t/README.md
- https://huggingface.co/alirezamsh/small100
- https://huggingface.co/CohereLabs/aya-101
- https://huggingface.co/tencent/HY-MT1.5-1.8B (README, License.txt)
- https://github.com/AI4Bharat/IndicTrans2 ; https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M
- https://arxiv.org/abs/2612.13263 (VoxNexus-MT-0.6B; HTML v1 Tables 4, 7; Appendix A)
- Opus-MT: https://github.com/Helsinki-NLP/Opus-MT ; https://github.com/Helsinki-NLP/Tatoeba-Challenge ; https://huggingface.co/Helsinki-NLP/opus-mt-en-af ; .../opus-mt-en-fr ; .../opus-mt-tc-big-en-fr ; .../opus-mt-en-sw ; .../opus-mt-en-swc ; .../opus-mt-en-ur ; .../opus-mt-en-vi ; .../opus-mt-en-inc ; .../opus-mt-en-map ; .../opus-mt-en-poz ; .../opus-mt-en-sit ; .../opus-mt-en-mul ; .../opus-mt-tc-bible-big-deu_eng_fra_por_spa-inc ; .../opus-mt-tc-bible-big-deu_eng_fra_por_spa-mul ; .../opus-mt-tc-bible-big-deu_eng_fra_por_spa-mkh
- HPLT: https://huggingface.co/HPLT/translate-en-si-v2.0-hplt_opus (and ne/ur/af/sw/ms/vi siblings) ; https://github.com/hplt-project/HPLT-MT-Models/tree/main/v2.0 ; https://arxiv.org/abs/2503.10267
- Dzongkha community (unverified): https://huggingface.co/Tashi58/nllb-200-600M-Dzo-finetuned ; https://huggingface.co/achisingh06/nllb-200-distilled-600M-dzongkha-bhutan-ai ; https://huggingface.co/facebook/mms-tts-dzo

Runtime / tools
- https://github.com/OpenNMT/CTranslate2 (README benchmarks; docs/translation.md vmap; docs/quantization.md; docs/hardware_support.md; python/cpp/translator.cc)
- https://github.com/niedev/RTranslator (README v2.00 and v3.00; releases 3.0.0-beta1/beta2)
- https://github.com/asahi417/lm-vocab-trimmer ; https://arxiv.org/abs/2305.15020
- https://arxiv.org/abs/2004.03643 (re-translation vs streaming)

Evaluation data
- https://github.com/facebookresearch/flores/blob/main/flores200/README.md ; https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
- https://huggingface.co/datasets/openlanguagedata/flores_plus ; https://github.com/openlanguagedata/flores
- https://huggingface.co/datasets/google/fleurs ; https://arxiv.org/abs/2205.12446 ; https://huggingface.co/datasets/google/fleurs/resolve/main/data/en_us/test.tsv
- https://github.com/MicrosoftTranslator/NTREX
- https://huggingface.co/datasets/google/smol
