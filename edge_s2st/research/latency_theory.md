# Latency fundamentals of live English -> 10-language speech translation

What "under 1 second" can physically mean, independent of hardware.

- Compiled: 2026-12-16. Scope: metrics, word order, policies, streaming-ASR floors, speech-rate facts, TTS timing.
- Targets: Nepali (npi_Deva), Dzongkha (dzo_Tibt), Urdu (urd_Arab), Afrikaans (afr_Latn), Swahili (swh_Latn), French (fra_Latn), Malay (zsm_Latn), Burmese (mya_Mymr), Sinhala (sin_Sinh), Vietnamese (vie_Latn).
- Conventions: **DERIVED** = number I computed (arithmetic shown). **NCA** = non-computation-aware (ideal, zero compute time). **CA** = computation-aware (includes real compute time). "Not found" = searched or fetched, but no primary number obtained.
- Limitation: this session's shared WebSearch budget ran out partway through. After that, sources came from direct fetches of known primary URLs (arXiv/ar5iv, ACL Anthology PDFs read with `pdftotext`, Hugging Face model cards, GitHub raw files, CLDF datasets). Items I could not reach are listed in section 10.
- One small, light computation was done, with nothing written to disk: speech-duration ratios from FLEURS TSV metadata (section 6.1). WALS and Grambank CLDF tables were also queried for word order (section 2.1).

---

## 0. Bottom line

| Meaning of "< 1 s" | Feasible? | Why (numbers in sections below) |
|---|---|---|
| **Per-word lag** (AL / LAAL / StreamLAAL / ATD < 1 s) for **SVO targets** (FR, VI, MS, SW; AF roughly) | Marginal. Only NCA, and only with about 20% BLEU loss. CA on an edge CPU will exceed it. | Best published EN->DE AL is 0.92-0.95 s (BLEU 26.9-27.4 vs 33.1 offline). Long-form EN->DE: best StreamLAAL 1.47 s NCA / 1.81 s CA (on an H200). English runs about 0.34 s/word, so AL < 1 s means lagging by no more than about 2-3 words. |
| **Per-word lag < 1 s** for **verb-final / head-final targets** (NE, UR, SI, MY, DZ) | **No.** No published system comes close. It would need verb/head anticipation, which is mostly wrong. | IWSLT's "low latency" band for EN->JA is 2.5 s (2022) and 3.5 s (2025), against 1 s and 2 s for EN->DE. Best EN->JA results: AL 2.45 s at offline quality (2022); StreamLAAL 2.2-2.8 s (2025). Humans EN->KO: EVS 3 s. STACL: only 18.6-22.2% of anticipated en->zh words were correct. |
| **Commit latency**: time from the END of a spoken word/phrase/segment to translated text appearing | **Yes.** Physically feasible. | ASR algorithmic delay averages about 0-520 ms (cache-aware chunk 80-1120 ms). Transducer emission is about 0-200 ms. An end-of-utterance token is detected at p50 160 ms / p90 280 ms. The remaining budget goes to MT and TTS first audio. |
| **Per-sentence latency from sentence START** | **No.** It is bounded below by sentence length. | AL of a wait-for-sentence policy equals the source length. TED mean sentence is about 6.3 s / 18.4 words (DERIVED); measured offline AL is 5.79 s. |
| **Audio stream lag** for all 10 languages | Bounded lag is possible only with rate control or condensed output. | Target speech is 1.12-1.53x the English duration (DERIVED from FLEURS; Swahili 1.53, Burmese 1.47). Audio cannot be retracted. Best published direct S2ST (Seamless, Hibiki, Seed LiveInterpret) sits at LAAL/AL 2.8-5.6 s. |
| Reference: professional human interpreter | 2-4 s | EVS 2-3 s (Barik 1973), 3 s (Lee 2002 EN->KO), 2.95-3.57 s (Doi 2021 EN->JA). Measured interpreter StreamLAAL is 4.16 s (IWSLT 2025, CS->EN). Close shadowing in the same language (no translation) runs at about 250 ms. |

**Proposed engineering definition.** Report two numbers per language:
1. CA StreamLAAL (or ATD for audio). Targets: about 1.5-2 s for the SVO group and about 2.5-3.5 s for the SOV group.
2. CA "commit latency" (end of an English word or phrase to its committed translated text), target ≤ 1 s, with audio lag bounded rather than growing.

This is the strongest honest reading of "under 1 second".

---

## 1. Latency metrics

### 1.1 Definitions

- **AL, Average Lagging** (Ma et al., STACL, ACL 2019). AL_g(x,y) = (1/τ) Σ_{t=1..τ} [ g(t) − (t−1)/r ], where τ = min{t | g(t) = |x|} and r = |y|/|x|. For an ideal wait-k system with equal source and target lengths, AL = k (in source words). Language pairs evaluated: zh<->en and de<->en.
  Source: https://aclanthology.org/P19-1289/ ; https://ar5iv.labs.arxiv.org/html/1810.08398
- **AL for speech input, in ms** (Ma, Pino, Koehn, AACL 2020): AL = (1/τ(|X|)) Σ_i [ d(y_i) − (|X|/|Y*|)·Ts·(i−1) ].
  - NCA delay is d_NCA(y_i) = Ts·n(y_i), the amount of source audio read.
  - CA delay is "the time that elapses ... from the beginning of the process to the prediction of y_i".
  - The authors recommend CA "especially in low-latency regimes". They note the CA-NCA gap shrinks as step size grows.
  - The same paper gives the average English word as **271 ms** (also written 270 ms) and the average phoneme as **77 ms** (MuST-C).
  Source: https://ar5iv.labs.arxiv.org/html/2011.02048
- **DAL, Differentiable AL** (Cherry & Foster 2019). g'(1) = g(1); g'(t) = max[g(t), g'(t−1) + 1/γ]; DAL = (1/|y|) Σ_t [ g'(t) − (t−1)/γ ], with γ = |y|/|x|.
  - It fixes AL's flaws. AL ignores lag after the source ends, can be gamed (example: wait-4 drops from AL 4 to 2.2 just by delaying the final read), and can be negative. DAL is ≥ 0.
  - DAL charges a cost for each write, which models speech output or a human reader.
  Source: https://ar5iv.labs.arxiv.org/html/1906.00048
- **LAAL, Length-Adaptive AL** (Papi, Gaido, Negri, Turchi, AutoSimTrans 2022). AL with r replaced by max(|y|, |y*|)/|x|, so systems that over-generate are no longer rewarded.
  Source: https://aclanthology.org/2022.autosimtrans-1.2 ; https://arxiv.org/abs/2206.05807
- **ATD, Average Token Delay** (Kano, Sudoh, Nakamura, Interspeech 2023; extended in J. NLP 31(3), 2024). ATD = (1/|y|) Σ_t [ T(y_t) − T(x_{a(t)}) ], with a(t) = min(t − d(t), g(t)) and d(t) = (t−1) − a(t−1).
  - It uses **end** times of output tokens, so a long output (for example, long TTS audio) accumulates lag through d(t).
  - In CA mode, computation time shows up as silence in the output speech.
  Sources: https://arxiv.org/abs/2211.13173 ; https://ar5iv.labs.arxiv.org/html/2311.14353 ; https://www.isca-archive.org/interspeech_2023/kano23_interspeech.pdf
- **StreamLAAL** (Papi, Gaido, Negri, Bentivogli, ACL 2024, StreamAtt paper). For long-form, unsegmented output: align the continuous output to the reference sentences with mWERSegmenter, compute LAAL per segment on that segment's own timeline, then average. It has NCA and CA variants. IWSLT 2025 ranks systems on NCA StreamLAAL.
  Source: https://arxiv.org/html/2406.06097v1
- **Start Offset / End Offset** (speech output). End offset is the time between the end of the source speech and the end of the translated speech (Seamless paper, section 5.2.3). Source: https://arxiv.org/html/2312.05187v1

### 1.2 Which metric tracks what a listener experiences

Kano et al. (2024) report Spearman ρ against mean ear-voice span (EVS) for cascaded **speech-to-speech** EN->JA systems (MuST-C tst-COMMON, first 30 sentences, 180 sentences in total). Columns are 1 sentence and 2 sentences, NCA / CA:

| Metric | 1 sent NCA | 1 sent CA | 2 sent NCA | 2 sent CA |
|---|---|---|---|---|
| Start Offset | 0.632 | 0.374 | 0.368 | 0.103 |
| End Offset | 0.611 | 0.755 | 0.541 | 0.755 |
| **ATD** | **0.836** | **0.859** | **0.779** | **0.832** |

For text-to-text: AL 0.568, LAAL 0.624, DAL 0.646, ATD 0.651 (1 sentence).

=> **For the audio streams, report ATD or End Offset as well as StreamLAAL.** StartOffset alone is misleading.
Source: https://ar5iv.labs.arxiv.org/html/2311.14353

### 1.3 Computation-aware vs non-computation-aware: measured gaps

- **IWSLT 2025, EN->DE long-form**: NCA StreamLAAL vs CA, with Docker systems run by the organisers on an NVIDIA H200. Source: https://aclanthology.org/2025.iwslt-1.44/ (Tables 24-26).

  | System | NCA (s) | CA (s) |
  |---|---|---|
  | CMU (direct, low regime) | 1.47 | 1.81 |
  | OSU (cascade, low regime) | 1.73 | 2.47 |
  | Baseline-Fixed (low) | 1.70 | 2.61 |
  | Baseline-VAD (low) | 1.99 | 3.10 |
  | UPV (cascade, high regime) | 2.90 | 3.37 |
  | OSU (high regime) | 3.21 | 4.41 |
  | Baseline cascade | 3.20 | 4.59 |

  **DERIVED:** CA − NCA = **+0.34 to +1.39 s, even on an H200.**
- **StreamAtt, EN->DE** (f=2): NCA 1.50 s, CA 3.03 s (DERIVED: +1.53 s). Averaged over 8 languages: 1.86 vs 3.21 s. Source: https://arxiv.org/html/2406.06097v1
- **Implication:** most published "~1-2 s" numbers are NCA. The device must be judged on CA, and on an ARM CPU the CA overhead will be larger than on an H200. Measuring that is another dimension's job.

### 1.4 Human reference points (ear-voice span, EVS)

| Study | Pair / setting | EVS |
|---|---|---|
| Barik (1973), cited in Lee 2002 | various | average 2-3 s |
| Lederer (1978), cited in Lee 2002 | various | 3-6 s |
| Schweda (1987), cited in Lee 2002 and Fantinuoli 2022 | various | 5-10 words |
| Oléron & Nanpon (1965/2001), cited in Fantinuoli & Montecchio 2022 | | peaks of 10 s. A secondary source says EVS is shorter for EN->FR (SVO->SVO) than for DE->FR (verb-final source). |
| Goldman-Eisler (1972), cited in Lee 2002 | | minimal EVS unit is NP+VP. German (verb after object) lengthens EVS. |
| **Lee (2002)**, Meta 47(4) | **EN->KO (SVO->SOV)**. 8 professional interpreters, live TV, 814 sentences. English rate > 200 wpm. | **mean 3 s**. Sentences with EVS > 4 s: quality 66.8%, vs 82.6% when EVS < 2 s. After a long-EVS sentence, the next sentence's EVS is 3.83 s vs 2.85 s, and its quality 38.6% vs 60.0%. |
| **Doi, Sudoh, Nakamura (IWSLT 2021)** | **EN->JA**, TED, by interpreter rank | EVS at sentence start: S-rank 2.95 s, A 3.57 s, B 3.46 s. At sentence end: 2.48 / 3.89 / 2.79 s. Overall range 2-4 s, with many > 5 s. |
| **IWSLT 2025 findings**, Table 18 | CS->EN, ParCzech | Professional interpreter **StreamLAAL 4.16 s** (BLEU 10.09; continuous rating 3.51). Student 4.34 s. CUNI machine system 1.51 s (BLEU 21.94; rating 3.36). |
| Close shadowing (Marslen-Wilson 1973, 1985), via Wikipedia | same-language repetition, no translation | shortest delay about **250 ms** |
| Fantinuoli & Montecchio (2022), 8 participants | interpreters using a delayed tool | Cope with 2 s of added latency without quality loss, and 3 s "without any major disruption". Number accuracy falls from 98.85% at 3 s to 93.14% at 4 s. |
| Ideal input rate for interpreting | | 100-120 wpm (Seleskovitch 1978); 100 wpm (Barik 1975), both cited in Lee 2002 |

Sources:
- Lee 2002: https://www.erudit.org/fr/revue/meta/2002/v47/n4/008039ar.pdf (doi:10.7202/008039ar)
- Doi 2021: https://aclanthology.org/2021.iwslt-1.27
- IWSLT 2025: https://aclanthology.org/2025.iwslt-1.44/
- Fantinuoli & Montecchio: https://arxiv.org/abs/2201.02792
- Shadowing: https://en.wikipedia.org/wiki/Speech_shadowing (cites Marslen-Wilson 1973, Nature 244:522, doi:10.1038/244522a0)

=> A per-word latency under 1 s is **3-4x below professional interpreters** and about 4x below the one measured interpreter StreamLAAL (4.16 s). About 0.25 s per word, even without translation, is the human sensorimotor floor.

---

## 2. Word order and reordering lag

### 2.1 Typology of the 10 targets

Data from WALS (CLDF `cldf-datasets/wals`) and Grambank (CLDF `grambank/grambank`), queried 2026-12-16.

| Language | Basic order | Adpositions | Gen-N | Adj-N | Relative clause | Adverbial subordinator | Source |
|---|---|---|---|---|---|---|---|
| English (source) | SVO | Prep | no dominant | Adj-N | N-Rel | initial word | WALS 81A/85A/86A/87A/90A/94A |
| French | SVO | Prep | N-Gen | N-Adj | N-Rel | initial | WALS |
| Swahili | SVO | Prep | N-Gen | N-Adj | N-Rel | initial | WALS |
| Vietnamese | SVO | Prep | N-Gen | N-Adj | N-Rel | initial | WALS |
| Malay (zsm) | verb-medial (SVO) | Prep | – | – | RelCl follows N | – | Grambank GB132=1, GB074=1, GB327=1, GB328=0. (WALS Indonesian: SVO, Prep, N-Gen, N-Adj, N-Rel, initial.) WALS has no Malay values for these features. |
| Afrikaans | **V2 in main clauses; SOV in subordinate clauses**. Participles and infinitives go clause-final ("Hy het 'n huis gekoop"). Clause-final second "nie" ("Hy sal nie kom nie"). | – | – | – | – | – | https://en.wikipedia.org/wiki/Afrikaans_grammar. Not coded in WALS or Grambank. WALS Dutch: "No dominant order", Prep, N-Gen, Adj-N, N-Rel, initial. |
| Nepali | **SOV** | Postp | Gen-N | Adj-N | WALS: no data; Grambank: "?" | **final** subordinator word | WALS; Grambank GB133=1 |
| Urdu | **SOV** | Postp | Gen-N | Adj-N | Correlative | initial | WALS |
| Sinhala | **SOV** | Postp | – | Adj-N | WALS 90A codes "Noun-Relative clause" (source Gair 1970). **Verify:** this conflicts with common descriptions of prenominal participial relatives. | Mixed | WALS |
| Burmese | **SOV** | Postp | Gen-N | N-Adj | **Rel-N** | subordinating suffix | WALS; Grambank GB328=1 |
| Dzongkha | **verb-final** (GB133=1) | **Postp** (GB075=1) | – | – | **RelCl precedes N, cannot follow** (GB328=1, GB327=0) | – | Grambank. Closest WALS relative, Standard Spoken Tibetan: SOV, Gen-N, N-Adj, Rel-N, final subordinator. |
| (ref) Japanese | SOV | Postp | Gen-N | Adj-N | Rel-N | final | WALS |
| (ref) German | no dominant (V2/SOV) | Prep | N-Gen | Adj-N | N-Rel | initial | WALS |

=> **5 of the 10 targets (NE, UR, SI, MY, DZ) are verb-final with postpositions.** MY and DZ are also Rel-N (head-final NPs), and NE has final subordinators. **4 are SVO with N-Adj/N-Gen** (FR, SW, VI, MS), which means only short local reorderings. **AF behaves like Dutch/German.**

### 2.2 Mechanism (analytical)

- **EN->SVO targets.** Reorderings are local: adjective/genitive after the noun ("the big red house" -> noun first). The policy must wait for the head noun, typically 1-3 words. A wait-k policy with k ≈ 2-3 covers most of these.
- **EN->verb-final targets.** The target verb must follow all of its dependents. English puts object, PPs, adverbials and many subordinate clauses *after* the verb. So the target verb cannot be committed until the English post-verbal material of that clause has been heard.
  - Lag at the verb ≥ duration of that material.
  - DERIVED illustration: 5 post-verbal words × 0.34 s/word ≈ 1.7 s after the English verb.
  - This is "holding", not anticipation. It is harmless for text quality but adds latency.
- **Real anticipation is needed** when the target needs early something English says late:
  - English sentence-final temporal or causal clauses, which must move early. STACL names "mandatory long-distance reorderings of English sentence-final temporal clauses" as the reason en->zh is hardest.
  - Post-nominal English relative clauses that must precede the head noun (Rel-N in MY, DZ; probably SI).
- **Afrikaans / Dutch / German** (V2 + clause-final participle/infinitive and subordinate verb): EN->AF holds the participle or verb to clause end. As with EN->DE, this is mostly holding, rarely anticipation (see STACL en->de in 2.3).

### 2.3 Quantitative evidence of reordering lag

1. **STACL human anticipation study** (100 dev sentences per direction; wait-k at k = 3 / 5 / 7). Source: https://ar5iv.labs.arxiv.org/html/1810.08398

   | Direction | Sentences with ≥ 1 anticipated word | Anticipated words | Accuracy of anticipated words |
   |---|---|---|---|
   | **en->zh** | 52 / 27 / 17 % | 5.8 / 3.4 / 1.4 % | **18.6 / 20.9 / 22.2 %** |
   | en->de | 28 / 2 / 0 % | 1.4 / 0.1 / 0.0 % | 10.7 / 50.0 / n/a |
   | de->en | 44 / 27 / 8 % | 4.5 / 1.5 / 0.6 % | 26.0 / 56.0 / 60.0 % |
   | zh->en | 33 / 21 / 9 % | 2.5 / 1.5 / 0.6 % | 55.4 / 56.3 / 66.7 % |

   BLEU gap between wait-9 and the full-sentence model: en->zh 2.7, de->en 1.1, zh->en 1.6 (4-reference), **en->de 0.3**.
   => EN->German-type (V2/verb-final) needs almost no anticipation at k ≥ 5. EN->head-final structures need far more, and **most anticipations are wrong**.
2. **Wait-k with a verb-final source** (Chen et al., EMNLP 2021, opposite direction but the same structural gap). Source: https://ar5iv.arxiv.org/html/2010.11247
   - Ja->En wait-k BLEU: k=3 **16.6**, k=5 19.0, k=7 20.8, k=9 21.7, vs full-sentence **28.4**. DERIVED: −41.5% at k=3.
   - Zh->En: k=3 32.1 vs 39.9. DERIVED: −19.5%.
   - Training on pseudo-references with fewer reorderings gains up to +2.7 BLEU (Zh->En). For Ja->En, top-40% pseudo-references give 17.9 / 19.2 / 21.5 / 22.5 at k = 3 / 5 / 7 / 9.
3. **IWSLT latency bands** reflect the organisers' judgement of the structural floor.
   - 2022, NCA AL: EN->DE low ≤ 1000 ms / medium ≤ 2000 / high ≤ 4000. **EN->JA low ≤ 2500** / 4000 / 5000. EN->ZH ≤ 2000 / 3000 / 4000.
   - 2025, NCA StreamLAAL: EN->DE 0-2 s low, 2-4 s high. EN->ZH 0-2.5 / 2.5-4. **EN->JA 0-3.5 / 3.5-5.**
   - Sources: https://iwslt.org/2022/simultaneous ; https://iwslt.org/2025/simultaneous
4. **Same system, same policy (LA-2), different target** (CUNI-KIT, IWSLT 2022, MuST-C tst-COMMON, NCA). Source: https://arxiv.org/abs/2204.06028

   | Pair | Chunk | BLEU | AL (ms) | Offline BLEU (AL) |
   |---|---|---|---|---|
   | EN-DE | 500 ms | 26.93 | **945** | 33.14 (5794) |
   | EN-DE | 1000 ms | 31.60 | 1906 | |
   | EN-DE | 2500 ms | 32.98 | 3663 | |
   | **EN-JA** | **1000 ms** | **16.84** | **2452** (lowest reported) | 16.88 (5119) |
   | EN-JA | 2400 ms | 16.99 | 3791 | |
   | EN-JA | 3000 ms | 16.97 | 4140 | |
   | EN-ZH | 800 ms | 23.69 | 1761 | 24.54 (5119) |
   | EN-ZH | 1500 ms | 24.29 | 2788 | |

   **DERIVED:** at the same 1000 ms chunk, EN-JA AL − EN-DE AL = 2452 − 1906 = **+546 ms of reordering lag**. EN-JA was never pushed below AL 2.45 s.
5. **IWSLT 2025 EN->JA, long-form** (StreamLAAL NCA, with CA in parentheses):
   - Low regime: baseline 2.21 s (3.25) at BLEU 11.32; NAIST 2.83 s at BLEU 23.84.
   - High regime: CUNI 4.23 s at BLEU 33.44 (best); NAIST 3.25 s at BLEU 23.99.
   Source: https://aclanthology.org/2025.iwslt-1.44/ (Table 26)
6. **Humans, SVO->SOV:** EN->KO EVS 3 s (Lee 2002); EN->JA 2.95-3.57 s (Doi 2021). See 1.4.
7. **Interpreters reduce reordering.** On a word-order synchronisation score (EN->JA, JNPC, all segments), SI scores 0.686 vs 0.455 for offline translation; for segments of ≥ 30 words, 0.885 vs 0.740. The paper says "Interpreters avoid word reordering and keep source language word order as much as possible."
   => A monotone, "interpretese" MT style is a real lever for the SOV targets, at some cost in naturalness. Source: https://arxiv.org/abs/2407.06650

### 2.4 Expected per-language latency classes

Inference from 2.1-2.3. There are no direct EN->Indic/Burmese/Dzongkha simultaneous-MT measurements (not found).

- **Class A (local reordering, SVO):** French, Vietnamese, Malay, Swahili. Expect EN->DE-like curves: NCA AL about 1 s at −15 to −20% BLEU; about 2 s at about −5%.
- **Class B (V2 + clause-final verbs):** Afrikaans. Expect EN->DE-like latency, with holding at clause ends.
- **Class C (verb-final, postpositions, head-final NPs):** Nepali, Urdu, Sinhala, Burmese, Dzongkha. Expect EN->JA/KO-like floors: NCA AL about 2-2.5 s at good quality; humans 3 s. Pushing below that requires anticipation, which is mostly wrong (STACL en->zh: 18.6-22.2% accuracy).

---

## 3. Policies and reported latency-quality

- **wait-k** (Ma et al. 2019). A fixed lag of k words: AL = k words. DERIVED: k × 0.34 s/word (section 5), so k=1 is 0.34 s, k=2 is 0.68 s, k=3 is 1.02 s, k=5 is 1.71 s, k=7 is 2.39 s.
  - zh->en (4-reference) BLEU at k = 1 / 3 / 5 / 7 / 9: 34.1 / 36.7 / 37.8 / 40.0 / 41.0, vs full-sentence 43.2.
  - Test-time-only wait-k (model trained on full sentences): 21.8 / 30.2 / 36.0 / 38.9 / 39.9. Prefix training matters.
- **Re-translation** (Arivazhagan, Cherry, Macherey, Foster, IWSLT 2020; https://arxiv.org/abs/2004.03643).
  - Normalized Erasure NE = (1/J) Σ_i [ |o_{i−1}| − |LCP(o_i, o_{i−1})| ]. "Low revision" is NE ≤ 0.2, which means fewer than 1 token revised per 5 output tokens.
  - Cost: O(n·x) re-decoding.
  - **Long-form EN->DE with real ASR** (https://arxiv.org/abs/1912.03393, Table 2):

    | Configuration | BLEU | Translation Lag (s) | NE |
    |---|---|---|---|
    | Baseline | 20.40 | 4.13 | 2.11 |
    | + bias | 20.03 | 3.00 | 0.72 |
    | + mask-10 | 20.40 | 5.98 | 0.53 |
    | + bias + mask-5 | 20.17 | 4.11 | **0.12** |

  - **Key constraint:** re-translation only works for **text**. Spoken audio cannot be erased, so the audio streams need commit-only policies (wait-k, LA-n, AlignAtt, clause commit).
- **Local agreement LA-n** (Liu, Spanakis, Niehues 2020; Polák et al. 2022). Emit the longest common prefix of the hypotheses for n consecutive chunks; nothing is emitted during the first chunk. Measured numbers are the CUNI-KIT table above. Also: USTC-NELSLIP (IWSLT 2021) EN-DE BLEU **27.40 at AL 920 ms** (via the CUNI-KIT paper).
- **Whisper + LA-2** (whisper_streaming, Macháček et al. 2023; https://arxiv.org/abs/2307.14743). CA latency on an A40, ESIC English:

  | Min chunk | Latency | WER |
  |---|---|---|
  | 0.5 s | 3.27 s | 8.5% |
  | 1.0 s | 3.62 s | 8.1% |
  | 2.0 s | 5.45 s | 8.0% |

  Headline figure: "3.3 seconds". German 4.11-5.94 s; Czech 4.69-6.29 s.
  => Whisper-style encoders with 30 s windows are a poor fit for sub-second commit latency.
- **EDAtt / AlignAtt** (Papi et al. 2023; https://arxiv.org/abs/2305.11408). AlignAtt stops emitting when a token's cross-attention points into the last f frames.
  - It is the only policy, with EDAtt, to reach LAAL ≤ 2 s on all 8 MuST-C targets.
  - Average drop from offline is < 1.0 BLEU (EDAtt: 1.8).
  - LAAL is up to 0.8 s lower than LA and up to 0.5 s lower than wait-k.
  - No points below 1 s are reported. CA was measured on a K80.
- **StreamAtt**, long-form (https://arxiv.org/html/2406.06097v1):
  - Average over 8 languages: BLEU 24.3 at StreamLAAL 1.86 s NCA / 3.21 s CA. Naive baseline: 19.4 at 3.06 / 4.90 s.
  - EN->DE, f=2: BLEU 21.1 at 1.50 s NCA / 3.03 s CA.
- **SeamlessStreaming** (Meta, Dec 2023; https://arxiv.org/html/2312.05187v1, Tables 28-32; Fleurs; AL in seconds):

  | Task, direction | Latency | Quality (streaming vs offline) |
  |---|---|---|
  | S2TT eng->X | AL 1.91-2.10 s, LAAL 2.07-2.24 s | BLEU 19.5-19.8 vs 22.2 offline (DERIVED: −11% at threshold 0.5) |
  | S2TT X->eng | AL 1.59-1.84 s | |
  | **S2ST eng->X** | **End Offset 4.59-4.73 s** | ASR-BLEU 20.8-21.6 vs 26.1 offline (DERIVED: −18%) |
  | S2ST X->eng | End Offset 2.66-2.90 s | |
  | Streaming ASR | AL 1.19-1.29 s | WER 30.9-31.3 vs 23.8 offline |

  Coverage note: speech output covers FR, SW, UR, VI. Nepali, Afrikaans and Burmese are text-output only. Malay (zsm) has text output only, with speech as input. Sinhala was not seen in the part of Table 1 that was read.
- **Kyutai Hibiki** (FR->EN, decoder-only multistream, 12.5 Hz; https://arxiv.org/html/2502.03382v1):

  | System, test set | ASR-BLEU | End Offset | LAAL |
  |---|---|---|---|
  | Hibiki, short-form (CVSS-C) | 35.5 | 2.8 s | **3.8 s** |
  | Hibiki, long-form (Audio-NTREX) | 25.9 | 2.8 s | **5.6 s** |
  | Seamless, short-form | 33.8 | 1.4 s | 2.8 s |
  | Seamless, long-form | 23.9 | 1.6 s | 4.2 s |

  - Ablation with a **constant 2 s lag: LAAL 2.49 s but ASR-BLEU 10.0**. A naive fixed lag fails even for SVO->SVO.
  - Hibiki-M "runs in real-time on a smartphone" (iPhone 16 Pro).
- **Kyutai Hibiki-Zero** (FR/ES/PT/DE->EN, 3B; https://arxiv.org/html/2602.11072):
  - Short-form (Europarl-ST): LAAL 2.8-3.1 s, End Offset 1.9-2.4 s.
  - Long-form: LAAL 5.6-6.3 s. Seamless long-form: 6.2-7.3 s.
- **Seed LiveInterpret 2.0** (ByteDance, zh<->en; https://arxiv.org/html/2507.17527):
  - Long-form S2S AL 5.18 s (zh-en) and 4.75 s (en-zh); first-letter latency (FLAL) 2.71 / 2.34 s.
  - Sentence-level S2S AL 3.56 / 2.81 s.
  - The abstract claims "~3 s"; that matches FLAL more than AL.
- **StreamSpeech** (ACL 2024; CVSS-C FR->EN Simul-S2ST; https://arxiv.org/html/2406.03049):
  - 320 ms chunk: ASR-BLEU 22.89 at AL **1270 ms**, StartOffset 1667 ms, EndOffset 699 ms, ATD 2291 ms.
  - 1280 ms chunk: 25.20 at AL 3146 ms.
  - Offline: 27.58 (greedy). DERIVED: −17% at AL 1.27 s.
- **Listening quality** (NaturalFlow, 2026; https://arxiv.org/abs/2606.13121): "pushing for low latency often results in fragmented chunk-wise speech ... frequent pauses". Low latency trades against audio fluency.

### 3.1 Quality at AL under 1 s and under 2 s (text output, NCA unless noted)

| Pair, system | Latency | BLEU | Offline / reference | DERIVED loss |
|---|---|---|---|---|
| EN-DE, CUNI-KIT 2022 (MuST-C) | AL 0.945 s | 26.93 | 33.14 | −18.7% |
| EN-DE, USTC-NELSLIP 2021 | AL 0.920 s | 27.40 | – | – |
| EN-DE, CUNI-KIT 2022 | AL 1.906 s | 31.60 | 33.14 | −4.6% |
| EN-DE long-form, IWSLT 2025 best low (CMU) | StreamLAAL 1.47 s (CA 1.81 s) | 22.63 | best high-regime system 35.25 @ 3.32 s | −35.8% (different systems) |
| EN-ZH, CUNI-KIT 2022 | AL 1.761 s | 23.69 | 24.54 | −3.5% |
| EN-JA, CUNI-KIT 2022 | AL 2.452 s (minimum) | 16.84 | 16.88 | −0.2% |
| EN-JA long-form, IWSLT 2025 low (NAIST) | StreamLAAL 2.83 s | 23.84 | best 33.44 @ 4.23 s | −28.7% (different systems) |
| X->EN S2ST, StreamSpeech FR->EN | AL 1.27 s | 22.89 (ASR-BLEU) | 27.58 | −17% |
| eng->X S2TT, SeamlessStreaming | AL 1.98 s | 19.7 | 22.2 | −11% |

---

## 4. Streaming-ASR latency floors

### 4.1 Chunk / right-context (algorithmic) latency

- **Cache-aware FastConformer** (Noroozi et al. 2023; https://arxiv.org/abs/2312.17279). Latency is the encoder-induced algorithmic latency (EIL): the average time for each word to be predicted, ignoring compute. For chunk-aware look-ahead, chunk C = M+1 frames and **average latency = half the look-ahead**.
  - RNNT chunk-aware WER on LibriSpeech test-other, by average latency: 0 ms **9.5**, 40 ms 9.0, 240 ms 7.8, 520 ms 7.5, 680 ms 7.3, 1360 ms **6.3**.
  - Buffered (non-cache) RNNT: 11.3 at 2000 ms.
  - Multi-look-ahead RNNT: 6.2 / 5.5 / 5.2 at 40 / 240 / 520 ms.
  - FastEmit is used during training to stop the model delaying its predictions.
- **NVIDIA Nemotron Speech Streaming EN 0.6B** (HF card dated 03/13/2026; FastConformer cache-aware RNNT, 24 layers, 80 ms frames; https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b). Chunk = current frame + right context, set by att_context_size [70,0] / [70,1] / [70,6] / [70,13]. Average WER without punctuation/casing, over 8 Open ASR Leaderboard sets:

  | Chunk | Average WER | AMI |
  |---|---|---|
  | 80 ms | **8.43%** | 18.29 |
  | 160 ms | 7.67% | 14.71 |
  | 560 ms | 7.07% | 11.88 |
  | 1120 ms | **6.93%** | 11.73 |

  **DERIVED:**
  - Relative to 1120 ms, WER rises +2.0% at 560 ms, +10.7% at 160 ms and +21.6% at 80 ms.
  - Applying the "half the look-ahead" rule with look-ahead = right-context frames × 80 ms, the chunks 80 / 160 / 560 / 1120 ms map to an average EIL of about 0 / 40 / 240 / 520 ms. Worst case for the first frame of a chunk is about the chunk length.
- **Voxtral Mini 4B Realtime** (Mistral, paper published Feb 11, 2026; https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602). FLEURS average WER over 13 languages, by transcription delay:

  | Delay | WER |
  |---|---|
  | 160 ms | 12.60% |
  | 240 ms | 10.80% |
  | 480 ms (recommended) | 8.72% |
  | 960 ms | 7.70% |
  | 2400 ms | 6.73% |
  | offline | 5.90% |

  DERIVED: 2.14x offline WER at 160 ms, 1.48x at 480 ms, 1.14x at 2.4 s.
- **Kyutai** (delayed-streams ASR):
  - stt-1b-en_fr has a fixed **0.5 s** delay (https://huggingface.co/kyutai/stt-1b-en_fr).
  - DSM-ASR 2.6B defaults to 2.5 s delay, with "~300 ms precision around its target delay" (https://arxiv.org/html/2509.08753).

### 4.2 Transducer emission delay

FastEmit (Yu et al. 2021; https://arxiv.org/abs/2010.11148). Partial-recognition latency = time of the last finalised token minus the end of speech (from forced alignment).

| Model, data | Baseline PR50 / PR90 | With FastEmit | WER change |
|---|---|---|---|
| RNN-T, Voice Search | 190 / 330 ms | −10 / 180 ms | +0.2 |
| Conformer-T, Voice Search | 150 / 290 ms | −110 / 90 ms | +0.2 |
| Conformer-L, LibriSpeech | 110 / 230 ms | −60 / 70 ms | improves |

=> A trained-for-speed transducer emits within about 0-0.2 s of the word's end.

### 4.3 Endpointing and VAD hangover

| Source | Value |
|---|---|
| Google E2E endpointer (Li et al. 2020; https://arxiv.org/abs/2004.11544). EP = end of user speech to final hypothesis. | RNN-T + external end-of-query detector: EP50 **540 ms**, EP90 **910 ms** (WER 7.2). RNN-T with built-in end-of-query: 410 / 710. Best system: **370 / 550 ms** (WER 6.1). |
| NVIDIA parakeet_realtime_eou_120m-v1 (cache-aware, 17 layers, [70,1], 80-160 ms; https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1) | `<EOU>` token detection latency **p50 160 ms, p90 280 ms, p95 320 ms** (TTS-generated audio with appended silence). WER 9.30% average at 160 ms. |
| Silero VAD source defaults (https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py) | threshold 0.5; window 512 samples at 16 kHz (32 ms); min_silence_duration_ms **100**; speech_pad_ms 30; min_speech_duration_ms 250 |
| OpenAI Realtime server_vad (https://developers.openai.com/api/docs/guides/realtime-vad) | silence_duration_ms default **500**; prefix_padding_ms 300 |
| AssemblyAI Universal-Streaming (https://www.assemblyai.com/docs/speech-to-text/universal-streaming/turn-detection) | min_turn_silence 128 ms (min_latency, balanced) / 512 ms (max_accuracy). max_turn_silence 640 / 1280 / 1280 ms (2560 ms on stt-3-7) |
| Deepgram (https://developers.deepgram.com/docs/endpointing) | endpointing default 10 ms; examples use 300 and 500 ms |

=> Segment-level finalisation costs **about 0.1-0.5 s after speech ends**: 0.16 s p50 with an EOU token, 0.5 s with a typical silence timeout, 0.37-0.54 s median in Google's production-style systems.

---

## 5. Speech-rate facts (to convert word, clause and sentence latency)

| Measure | Value | Source |
|---|---|---|
| Switchboard conversation, words / total elapsed time | **196 wpm** (per conversation 111-291) | Yuan, Liberman, Cieri 2006: https://www.ldc.upenn.edu/sites/default/files/interspeech2006-towards-integrated-understanding.pdf |
| Switchboard, "net" rate excluding silences | **236 wpm** (min 158, max 312) | same |
| Switchboard, turn-wise | 164 wpm | same |
| Fisher (strangers) / CallHome (intimates) | 193 / 214 wpm. Fisher segments (pause groups) about 10.00 words. Topic-dependent 152-170 wpm. | Yuan et al. slides: https://www.ldc.upenn.edu/sites/default/files/interspeech2006-towards-integrated-understanding-slides.pdf |
| TED (MuST-C En-De: 408 h, 234K segments, 4.3M English words) | **DERIVED: 175.7 wpm** (4.3M / 24,480 min) = 2.93 words/s = **0.341 s/word**. **6.28 s per segment** (408×3600/234,000). **18.4 words per segment**. En-Fr gives 176.2 wpm, 6.33 s, 18.6 words. | https://aclanthology.org/N19-1202.pdf |
| Mean English word duration (MuST-C) | **271 ms**. Mean phoneme 77 ms. | https://ar5iv.labs.arxiv.org/html/2011.02048 |
| Read-speech syllable rate, silences > 150 ms removed | English 6.19, French 7.18, Vietnamese 5.22, Japanese 7.84 syllables/s. Information rate relative to Vietnamese: EN 1.08, FR 0.99, VI 1. | Pellegrino, Coupé, Marsico 2011, Language 87(3): https://www.gwern.net/doc/cs/algorithm/information/2011-pellegrino.pdf |
| 17-language read speech | mean 6.63 syllables/s (SD 1.15; speakers 4.3-9.1); information rate 39.15 bits/s | Coupé et al. 2019: https://pmc.ncbi.nlm.nih.gov/articles/PMC6984970/ |
| "Typical" English | about 4 syllables/s (Cruttenden 2014). BBC radio bulletins 168 wpm (Rodero). | https://en.wikipedia.org/wiki/Speech_tempo |
| Live TV English (Lee 2002) | > 200 wpm. Speakers 280-303 syllables/min. Speech proportion inside sentences 0.88-0.92. Between-sentence pauses 0.63-0.84 s. Sentences of 16.5-24.1 syllables last 3.8-5.7 s. | Lee 2002 (section 1.4) |
| FLEURS read English (FLoRes sentences) | **DERIVED: 127 wpm including clip silence**; median clip 9.75 s (1976 sentence ids) | section 6.1 |

**DERIVED conversions:**
- 1 word ≈ 0.25-0.36 s: 60/236 = 0.254 s (net conversational); 60/176 = 0.341 s (TED); 60/164 = 0.366 s.
- **AL < 1 s ⇔ k ≤ about 2.9 words of lag (TED rate)**, before any ASR or compute time.
- A pause-group "clause" of about 10 words ≈ 10 × 60/193 = **3.1 s** (Fisher).
- A TED sentence ≈ **6.3 s / 18.4 words**.
- Words per syntactic clause: **not found** in a primary source this session.

---

## 6. TTS timing: can 10 target streams keep up at 1x?

### 6.1 DERIVED: target speech duration relative to English (FLEURS)

**Method.** FLEURS (google/fleurs, Hugging Face) has the same FLoRes sentences read in each language. Each TSV row has the sentence id and `num_samples` (16 kHz). I streamed train/dev/test TSVs for en_us and each target into memory (no files written). For each sentence id I took the median clip duration per language, computed the ratio target/English for ids present in both, and report the median ratio. Sinhala (si_lk) and Dzongkha are **not in FLEURS** (HTTP 404), so they are not measured.

| Target | Matched ids | **Median duration ratio vs English** | Mean | Ratio of totals | p10-p90 | Robustness (ids with ≥ 2 recordings in both) |
|---|---|---|---|---|---|---|
| Swahili (sw_ke) | 1906 | **1.530** | 1.557 | 1.528 | 1.14-2.03 | 1.522 (n=1144) |
| Burmese (my_mm) | 1954 | **1.469** | 1.506 | 1.450 | 1.05-2.02 | 1.466 (n=1294) |
| Malay (ms_my) | 1878 | **1.249** | 1.272 | 1.242 | 0.93-1.64 | – |
| Nepali (ne_np) | 1960 | **1.193** | 1.213 | 1.189 | 0.88-1.54 | – |
| French (fr_fr) | 1939 | **1.149** | 1.157 | 1.121 | 0.85-1.46 | 1.148 (n=1260) |
| Urdu (ur_pk) | 1615 | **1.141** | 1.164 | 1.139 | 0.80-1.53 | – |
| Vietnamese (vi_vn) | 1945 | **1.120** | 1.147 | 1.120 | 0.84-1.48 | – |
| Afrikaans (af_za) | 1206 | 0.986 (**unreliable**) | 0.999 | 0.974 | 0.50-1.56 | 0.940 (n=169). 37.4% of ids have ratio < 0.7, a bimodal distribution, so treat it as a data artefact. |
| Sinhala, Dzongkha | – | **not found** (not in FLEURS) | | | | |

**Caveats.**
- Clips include leading and trailing silence. That biases ratios toward 1, so the true ratios for speech alone are probably further from 1.
- These are non-professional readers, and reading speed varies by speaker. This is natural read speech, not TTS output.
- Cross-check from Pellegrino 2011 (silence removed): the time for equal content scales as 1/information rate. DERIVED: French/English = 1.08/0.99 = **1.09**; Vietnamese/English = 1.08/1.00 = **1.08**. That is consistent with FLEURS (1.15, 1.12), which includes silence.

### 6.2 Human interpreters face the same expansion and compensate

Lee (2002), EN->KO:
- "Korean interpreters would have to utter 310 syllables per minute in order to interpret 160 wpm of English speech" (citing Lee 1999a).
- Measured interpreter/speaker ratios: speaking time 1.11-1.61; syllables 1.34-1.73.
- Interpreters **speed up by 18-35%** (syllables-per-minute ratio 1.18-1.35).

### 6.3 Limits of speeding up TTS

Time-compressed speech is comprehended "at rates of up to 200-250 wpm without undue difficulty", against about 150 wpm for conversational English (Barabasz 1968; Benz 1971, via https://en.wikipedia.org/wiki/Time-compressed_speech). Blind listeners manage 300-350 wpm. Comprehension falls with age and for non-native listeners.
**DERIVED:** maximum comfortable speed-up ≈ 200/150 to 250/150 = **1.33x-1.67x**.

### 6.4 Keep-up arithmetic for the 10 streams (DERIVED, illustrative)

Model: sentences of speaking time S followed by a pause P. Each stream's audio for a sentence lasts r × S at natural rate. To keep lag bounded, it needs a speed-up of s = r·S/(S+P).

Using Lee 2002's live-speech values S ≈ 4.75 s (mean of 3.8 and 5.7) and P ≈ 0.7 s: S/(S+P) = 4.75/5.45 = 0.872.

| Language | Required speed-up s = 0.872·r | Drift if not sped up, (s − 1)·60 s per minute |
|---|---|---|
| Swahili | 0.872 × 1.53 = **1.33x** | **+20 s per minute** |
| Burmese | 0.872 × 1.469 = **1.28x** | +16.8 s per minute |
| Malay | 1.09x | +5.3 s per minute |
| Nepali | 1.04x | +2.4 s per minute |
| French | 1.00x | about 0 |
| Urdu | 0.99x | about 0 |
| Vietnamese | 0.98x | about 0 |

=> At natural rate, **Swahili and Burmese drift without bound**. Even this rough estimate puts their required speed-up (about 1.3x) near the low edge of the comfortable range (1.33-1.67x). Condensed, isometric MT (Lakew et al., https://arxiv.org/abs/2112.08682: "within ±10% in character count", "Controlling MT output length comes at a cost to translation quality") or interpreter-style compression is needed. Each of the 10 streams also needs real-time factor < 1 **concurrently**; that compute is another dimension's job.

### 6.5 Measured effect on S2ST end offsets

SeamlessStreaming End Offset: **eng->X 4.59-4.73 s vs X->eng 2.66-2.90 s** (section 3). The audio leg into these languages is where latency piles up.

---

## 7. Non-model floors in the chain

- Sound in air is about 343 m/s (physics; DERIVED 1 m ≈ 2.9 ms). Negligible.
- Opus codec algorithmic delay **5-65.2 ms**; frames 2.5, 5, 10, 20, 40 or 60 ms (RFC 6716 §2: https://datatracker.ietf.org/doc/html/rfc6716; https://opus-codec.org/).
- Wi-Fi and jitter-buffer budgets are covered in a separate notes file (net_audio.md).
- => Transport is a few tens of ms. The **language-structure and segmentation floors (0.3-3 s) dominate**.

---

## 8. Minimum achievable latency, by definition

| Definition | Floor components (NCA) | Best published evidence | Can it be < 1 s? |
|---|---|---|---|
| **Per word, SVO targets** (FR, VI, MS, SW; AF similar) | Heard word (mean 0.27 s; 0.34 s at TED pace) + ASR average EIL 0-0.52 s (chunk 80-1120 ms) + emission about 0-0.2 s + policy wait k × 0.34 s (k ≈ 1-3) + TTS first phoneme. **DERIVED: about 0.4-1.6 s.** | EN-DE AL 0.92-0.95 s at −18.7% BLEU. Long-form StreamLAAL 1.47 s NCA / 1.81 s CA (H200). | Only NCA with about 20% quality loss. CA on edge hardware: very unlikely. |
| **Per word, SOV / head-final targets** (NE, UR, SI, MY, DZ) | Above, plus holding the target verb until English post-verbal dependents end, and RelN/clause fronting. DERIVED: often 1-3 s. | EN-JA minimum AL 2.45 s at offline quality. IWSLT 2025 EN-JA StreamLAAL 2.21 s (BLEU 11.3) to 2.83 s (BLEU 23.8). Humans 3 s (EN->KO), 2.95-3.57 s (EN->JA). | **No.** Below about 2 s requires anticipation, which is mostly wrong (STACL en->zh: 18.6-22.2% accuracy). |
| **Per word, human sensorimotor floor** | Must hear (most of) the word. | Close shadowing about 250 ms. | Under about 0.25-0.3 s is impossible without prediction, even with zero compute. |
| **Per clause / pause group, commit at clause end** | Clause duration (about 10 words ≈ 3.1 s, DERIVED) + EOU 0.16-0.28 s (p50-p90) + MT + TTS first audio. | – | From clause END: **yes**, if compute is small. From clause START: no (about 2-4 s). |
| **Per sentence** | Sentence duration (TED mean about 6.3 s) + endpoint (EP50 0.37-0.54 s; VAD 0.1-0.5 s) + compute. AL ≈ source length (CUNI-KIT offline AL 5.79 s EN-DE; 5.12 s EN-JA). | – | From sentence END: **yes**. As AL: no (about 6 s). |
| **Audio stream** | All of the above + target speech 1.12-1.53x longer + no retraction. | Seamless eng->X End Offset 4.6-4.7 s. Hibiki LAAL 3.8-5.6 s. Seed LiveInterpret S2S AL 2.8-5.2 s. | No per-word. Bounded lag is possible only with rate control or condensation. |

---

## 9. Design implications for the device

1. **Write the spec around two numbers per language:**
   - CA StreamLAAL (text) plus ATD or End Offset (audio).
   - CA commit latency from the end of an English word or phrase to committed target text: ≤ 1 s.
   Suggested StreamLAAL targets, matching the IWSLT bands: SVO group ≤ about 2 s (CA); SOV group ≤ about 3-3.5 s (CA). Sub-1 s StreamLAAL is not a credible promise for 5 of the 10 languages.
2. **ASR:** cache-aware transducer, chunk 160-560 ms. At 560 ms WER is only +2% relative vs 1120 ms; at 160 ms +11%. Use an `<EOU>`-token model (p50 160 ms) instead of 500 ms silence timeouts for segmentation. **Avoid Whisper-style re-decoding streaming** (about 3.3 s CA even on an A40).
3. **MT policy per language class:**
   - **A/B (FR, VI, MS, SW, AF):** wait-k or LA-2 with about 2-3 words of lag.
   - **C (NE, UR, SI, MY, DZ):** commit per clause or phrase. Train or prompt for monotone "interpretese" output (pseudo-references with fewer reorderings: +0.6 to +2.7 BLEU at low k). Do **not** speculate on verbs or heads for audio.
4. **Text vs audio:** on-screen text may use re-translation (biased beam + mask-k, NE ≤ 0.2) to show something within about 1 s even for SOV targets. Audio must use committed prefixes only.
5. **TTS:** per-language rate control. Swahili and Burmese need about 1.3x, or condensed MT. Use pauses (between-sentence gaps of about 0.6-0.8 s) to catch up. Enforce a maximum-lag rule (drop or condense) so lag cannot grow without bound.
6. **Measure CA on the target hardware.** Published GPU numbers already show +0.3-1.4 s of CA overhead on an H200.

---

## 10. Not found / open questions

- No EN->Nepali, Urdu, Sinhala, Burmese, Dzongkha, Swahili, Malay or Afrikaans **simultaneous** MT/ST latency-quality curves were found. Class predictions rely on EN->JA, KO, DE and ZH evidence.
- Sinhala and Dzongkha speech-duration ratios: not available in FLEURS. The Afrikaans FLEURS ratio is unreliable (bimodal).
- WALS codes the Sinhala relative clause as N-Rel (Gair 1970), which conflicts with common descriptions of prenominal relatives. Verify with a native speaker.
- Words per syntactic clause and intonation-unit durations: no primary source retrieved. The Inbar et al. 2020 Scientific Reports page was paywalled through redirect.
- Original Gerver 1969/1971, Oléron & Nanpon 1965, Tauroza & Allison 1990, Foulke & Sticht 1969 and Stivers et al. 2009 (turn-taking gaps) were not accessed (403 or paywall). Only secondary citations are used.
- SeamlessStreaming per-language latency for our targets was not found; only aggregate tables.
- The CA overhead of any of these policies on ARM CPUs has no published numbers. It must be measured.

---

## 11. Sources (all URLs used)

- STACL / AL: https://aclanthology.org/P19-1289/ ; https://ar5iv.labs.arxiv.org/html/1810.08398
- DAL: https://ar5iv.labs.arxiv.org/html/1906.00048
- LAAL: https://aclanthology.org/2022.autosimtrans-1.2 ; https://arxiv.org/abs/2206.05807
- ATD: https://arxiv.org/abs/2211.13173 ; https://ar5iv.labs.arxiv.org/html/2311.14353 ; https://www.isca-archive.org/interspeech_2023/kano23_interspeech.pdf
- CA vs NCA, SimulST AL: https://ar5iv.labs.arxiv.org/html/2011.02048
- StreamAtt / StreamLAAL: https://arxiv.org/html/2406.06097v1
- Pseudo-references and anticipation rate: https://ar5iv.arxiv.org/html/2010.11247
- Doi et al. 2021, EN-JA SI corpus: https://aclanthology.org/2021.iwslt-1.27
- Lee 2002, EN->KO EVS: https://www.erudit.org/fr/revue/meta/2002/v47/n4/008039ar.pdf
- Fantinuoli & Montecchio 2022: https://arxiv.org/abs/2201.02792
- Speech shadowing: https://en.wikipedia.org/wiki/Speech_shadowing ; https://dx.doi.org/10.1038/244522a0
- van Paridon, Roelofs, Meyer 2019 (abstract only): https://www.mpi.nl/publications/item3031598/lexical-bottleneck-shadowing-and-translating-narratives
- IWSLT 2025 findings: https://aclanthology.org/2025.iwslt-1.44/ ; task page: https://iwslt.org/2025/simultaneous
- IWSLT 2022 task page: https://iwslt.org/2022/simultaneous ; CUNI-KIT: https://arxiv.org/abs/2204.06028
- Word-order synchronisation: https://arxiv.org/abs/2407.06650
- Re-translation: https://arxiv.org/abs/2004.03643 ; https://arxiv.org/abs/1912.03393
- AlignAtt: https://arxiv.org/abs/2305.11408
- whisper_streaming: https://arxiv.org/abs/2307.14743
- Seamless: https://arxiv.org/abs/2312.05187 (HTML: https://arxiv.org/html/2312.05187v1)
- Hibiki: https://arxiv.org/html/2502.03382v1 ; Hibiki-Zero: https://arxiv.org/html/2602.11072
- Seed LiveInterpret 2.0: https://arxiv.org/html/2507.17527
- StreamSpeech: https://arxiv.org/html/2406.03049
- NaturalFlow: https://arxiv.org/abs/2606.13121
- Cache-aware FastConformer: https://arxiv.org/abs/2312.17279
- Nemotron Speech Streaming: https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
- Parakeet realtime EOU: https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1
- FastEmit: https://arxiv.org/abs/2010.11148
- Google endpointer: https://arxiv.org/abs/2004.11544
- Silero VAD source: https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py
- OpenAI Realtime VAD: https://developers.openai.com/api/docs/guides/realtime-vad
- Deepgram endpointing: https://developers.deepgram.com/docs/endpointing
- AssemblyAI turn detection: https://www.assemblyai.com/docs/speech-to-text/universal-streaming/turn-detection
- Voxtral Realtime: https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602
- Kyutai STT: https://huggingface.co/kyutai/stt-1b-en_fr ; DSM: https://arxiv.org/html/2509.08753
- Yuan et al. 2006: https://www.ldc.upenn.edu/sites/default/files/interspeech2006-towards-integrated-understanding.pdf (slides: https://www.ldc.upenn.edu/sites/default/files/interspeech2006-towards-integrated-understanding-slides.pdf)
- Pellegrino et al. 2011: https://www.gwern.net/doc/cs/algorithm/information/2011-pellegrino.pdf
- Coupé et al. 2019: https://pmc.ncbi.nlm.nih.gov/articles/PMC6984970/
- MuST-C: https://aclanthology.org/N19-1202.pdf
- Speech tempo: https://en.wikipedia.org/wiki/Speech_tempo ; time-compressed speech: https://en.wikipedia.org/wiki/Time-compressed_speech
- FLEURS: https://huggingface.co/datasets/google/fleurs (data/{lang}/{train,dev,test}.tsv)
- WALS CLDF: https://github.com/cldf-datasets/wals ; Grambank CLDF: https://github.com/grambank/grambank
- Afrikaans grammar: https://en.wikipedia.org/wiki/Afrikaans_grammar ; Dzongkha: https://en.wikipedia.org/wiki/Dzongkha
- Isometric MT: https://arxiv.org/abs/2112.08682
- Opus: https://datatracker.ietf.org/doc/html/rfc6716 ; https://opus-codec.org/

### Appendix: FLEURS ratio script

Inline Python, run with `python -I`. Nothing was written to disk.

```python
import sys, urllib.request, statistics as st
base = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{}/{}.tsv"
def load(L):
    d = {}
    for S in ("train","dev","test"):
        for line in urllib.request.urlopen(base.format(L,S)).read().decode().splitlines():
            p = line.split("\t")
            if len(p) >= 6 and p[0].isdigit() and p[5].isdigit():
                d.setdefault(int(p[0]), []).append(int(p[5])/16000)
    return d
en = load("en_us")
for L in ["ne_np","ur_pk","af_za","sw_ke","fr_fr","ms_my","my_mm","vi_vn"]:
    d = load(L); ids = set(d) & set(en)
    print(L, st.median(st.median(d[k])/st.median(en[k]) for k in ids))
```
