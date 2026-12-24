# Context-aware NLLB-200 decoding: design, fixes, and benchmarks

Date: 2026-12-24. Branch `edge-s2st`.

**Labels:**
- **simulated:** measured in Docker (`edge-s2st:sim`) on the x86 development PC (i7-11800H, 2 ORT threads, boost on).
- **measured:** taken on the real Raspberry Pi 5 (8 GB, cores 2–3, 2 ORT threads, `ondemand` governor unchanged, logged with `deploy/pi/pi_monitor.py`).

## Problem

Translating each committed ASR segment independently (`n = 0`) creates two failure modes in live speech:

1. **Mid-sentence context loss (especially SOV languages: `ne, dz, ur, my, si`):** Clause cuts and short pauses split one sentence across multiple segments (80 FLEURS sentences became 163 segments in the Pi 5 hub run). Half 1 is translated with an assumed frame, and half 2 is translated blind to half 1 — dropping verbs, flipping active/passive voice, losing ergative markers, or inventing pronouns.
2. **Cross-sentence lexical drift:** Ambiguous words or phrasing established in sentence 1 (e.g., *"the metal spring"* vs *"the season Spring"*, *"river bank"* vs *"financial bank"*, Malay *Musim bunga* vs *Musim semi*) are not carried into sentence 2.

Solving both requires feeding **both** the previous English source into the encoder **and** the exact target tokens already emitted for each language as a forced decoder prefix.

## What was built

### 1. Unified `T >= 1` masked ONNX step graph (`tools/build_nllb_step_v3.py --context`)
- Dynamic sequence input `x[B, T, d]` plus additive self-attention mask `attn_bias[B, 1, T, t1]` into `com.microsoft.MultiHeadAttention`. The **same single ONNX session** runs both 1-pass prefix prefill (`T > 1`) and `T = 1` decode steps — **zero duplicate model weights in RAM**.
- `Gather(-1)` slices `x` to the last position **before** `final_ln` and the 67,796-token `lm_head`, avoiding wasted projection compute across prefix positions.
- Replaces separate `ArgMax` + `ReduceMax` scans with one **`TopK(k=4)`** node (`ids` and `best` taken from rank 0, `topk_ids[B, 1, 4]` returned for step-0 filtering). Even at `n = 0`, this is slightly faster than the original `ArgMax` + `ReduceMax` graph on both PC and Pi 5.
- Built into `/data/models/nllb600m-v3k3x-ctx` (`step.int8.onnx` quantized via `tools/quantize_nllb_onnx.py ... int8 --graphs step`). Existing `nllb600m-v3k3x` directories remain fully compatible.

### 2. Batched left-padded context engine (`s2st/mt_nllb_ort3.py`)
- Keeps all 10 target languages in one `B = 10` batch despite different prefix lengths by **left-padding** shorter rows, supplying causal + left-pad `attn_bias`, and computing per-row sinusoidal positions.
- **Step-0 `</s>` and punctuation skipping (`ban_eos_step0=True`):** Stock NLLB-200 is sentence-trained and frequently predicts `</s>` or stray punctuation immediately after a forced prefix. Using `TopK(k=4)`, step 0 skips `</s>`, special tokens, bare spaces, and pure-punctuation tokens (Unicode-safe across all 10 scripts via `unicodedata.category`), falling back to `n = 0` only if a row still produces no letter/digit content.
- **Mid-sentence hallucinated-period stripping (`strip_mid_punct=True`):** When `prev_src` did not end with sentence punctuation (`. ? ! …`), strips any trailing sentence-ending mark (`.!?…।॥။།༎۔`) that NLLB hallucinated on `prev_tgt` before prefilling.

### 3. Pipeline context lifecycle (`s2st/pipeline.py`)
Opt-in `Config` fields (`mt_context_n = 0` by default, so existing configs are unchanged):

| Field | Default | Purpose |
|---|---|---|
| `mt_context_n` | `0` | Previous segments carried (`0` = off, `1` = previous segment) |
| `mt_context_mode` | `"all"` | `"all"` (mid-sentence + cross-sentence) or `"midonly"` (reset on `. ? ! …`) |
| `mt_context_max_tokens` | `32` | Unified-batch cap for cross-sentence prefix tokens (skips whole batch if max > cap, avoiding slow split-batch retries and long prefill tails) |
| `mt_context_mid_max_tokens` | `48` | Unified-batch cap for mid-sentence clause prefix tokens |
| `mt_context_reset_s` | `3.5` | Audio-clock silence gap above which context resets (prevents cross-topic drag) |
| `mt_context_ban_eos` | `True` | Step-0 `</s>` + punctuation skip using `TopK(k=4)` |
| `mt_context_strip_mid_punct` | `True` | Strip hallucinated trailing sentence punctuation on mid-sentence clauses |

Clean-only storage: segments where any language stopped on `loop` or `cap` are not stored in context.

## Approaches ruled out (offline PC evaluation, `results/mt_context/context_mt_results.json`)

- **Cached decoder KV (`cached_kv_n1`):** Reusing `pk/pv` from segment `k` under the new encoder output `encode(prev + cur)` caused **56.5%** premature `</s>` on mid-sentence splits (469/830), **95.9%** on cross-sentence FLORES (189/197), and dropped mid-sentence chrF++ by **−2.43** (44.76 → 42.33) [simulated]. Ruled out; exact prefill is required.
- **`n = 2` previous segments (`exact_prefill_n2`):** Doubled prefill length for negligible cross-sentence chrF++ change over `n = 1` (51.93 vs 51.82) and increased start-duplications (2 → 7) [simulated].

## Benchmarks

### Equivalence checks [simulated, x86 PC, `results/mt_context/bench_ctx_v4_results.json`]
- `orig_v3` vs `ctx_v4` at `n = 0`: **30 / 30** exact token-identical outputs across all 10 languages.
- `B = 10` left-padded prefill vs `B = 1` unpadded prefill: **9 / 10** exact match (1 whitespace difference before `।` in Nepali from per-batch dynamic int8 activation scaling).

### PC quality and batched speed [simulated, x86 PC, 2 threads, `B = 10`]

**Bench 1 — Real Pi 5 FLEURS mid-sentence splits (54 shuffled multi-segment sentences, 137 segments, `results/mt_context/bench_ctx_v4_results.json` & `bench_topk4_results.json`):**

| Mode | chrF++ All | chrF++ SOV | chrF++ SVO | Context used | Wall p50 / p90 (s) | Prefill mean / p90 (ms) | Fallbacks (`fb`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `orig_v3_n0` | 44.67 | 35.33 | 54.01 | 0 / 137 | 0.738 / 1.451 | 0 / 0 | 0 |
| `ctx_v4_n0` (`k=4`) | 44.67 | 35.33 | 54.01 | 0 / 137 | **0.692 / 1.387** | 0 / 0 | 0 |
| `ctx_n1_raw` (`k=2`, no ban) | **44.97** | **35.69** | **54.24** | 83 / 137 | 1.023 / 1.813 | 286 / — | 151 |
| `ctx_n1_full` (`k=2`, cap 64) | 44.81 | 35.59 | 54.04 | 83 / 137 | 0.996 / 1.767 | 284 / — | 62 |
| **`midonly_cap48` (`k=4`)** | **44.73** | **35.52** | 53.94 | 55 / 137 | **0.807 / 1.458** | **246 / 413** | **11** |
| `all_cap32` (`k=4`)\* | 44.37 | 35.26 | 53.49 | 108 / 137 | 0.964 / 1.640 | 241 / 364 | **14** |

*\*FLEURS stream utterances are randomly shuffled (`seed=5`), so `all_cap32` without a silence timer carried context across unrelated sentences.*

**Bench 2 — Cross-sentence FLORES-200 devtest (first 60 contiguous sentences, `results/mt_context/bench_ctx_v4_results.json` & `bench_topk4_results.json`):**

| Mode | chrF++ All | chrF++ SOV | chrF++ SVO | Context used | Wall p50 / p90 (s) | Prefill mean (ms) | Fallbacks (`fb`) | Loops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `n0_k4` | 51.21 | 39.84 | 62.58 | 0 / 60 | 1.763 / 3.016 | 0 | 0 | 13 |
| `ctx_n1_raw` (`k=2`, cap 64) | 51.08 | 39.84 | 62.32 | 59 / 60 | 3.300 / — | 472 | 147 | **5** |
| `ctx_n1_full` (`k=2`, cap 64) | 50.69 | 39.82 | 61.56 | 59 / 60 | 3.129 / — | 468 | 23 | 6 |
| `all_cap32` (`k=4`) | 51.08 | 39.53 | **62.63** | 7 / 60 | **1.749 / 3.014** | **300** | **0** | 11 |
| **`all_cap48` (`k=4`)** | **51.25** | **39.96** | 62.54 | 19 / 60 | **1.876 / 3.177** | **380** | **0** | 11 |

**Bench 3 — Targeted qualitative diagnostics (`k=4`, `fb = 0` on all 60 language-pairs):**
- **Mid-sentence SOV/agreement:**
  - *"Although the doctor who examined the patient | recommended surgery immediately."*: French fixed dropped verb to exact subjunctive (*"ait recommandé..."*); Malay switched passive → active (*"mengesyorkan..."*); Nepali matched active past (*"तत्काल शल्यक्रियाको सिफारिस गरे।"*).
  - *"The committee that reviewed the budget yesterday | rejected the proposal."*: French dropped invented pronoun (*"a rejeté la proposition."*), Urdu inserted the missing ergative *"نے"*, Nepali matched active past.
- **Cross-sentence lexical carry-through:**
  - *"The metal spring inside the old watch broke. | The spring must be replaced carefully."*: Nepali carried **स्प्रिङलाई** (vs `n=0` season **वसन्तलाई**); Urdu carried **spring** (vs `n=0` season **بہار**).
  - *"The bank near the river was flooded last night. | The bank will take weeks to repair."*: with `TopK(k=4)` (`fb=0`), Malay carried **Pantai** (*"Pantai akan mengambil masa berminggu-minggu untuk diperbaiki."*) instead of `n=0` financial **Bank**.
  - *"Spring is my favorite season... | Spring always brings warm weather here."*: Malay kept **Musim bunga** (vs `n=0` *Musim semi*); Urdu kept **موسم بہار**.

### Real Raspberry Pi 5 benchmark [measured, `pi.local`, cores 2–3, 2 threads, `B = 10`]

12 real multi-segment FLEURS sentences (33 segments, all 10 languages batched), raw logs in `results/pi5/ctx_bench/`:

| Mode | Context used | Wall p50 / p90 (s) | Wall mean (s) | Enc mean (ms) | Prefill mean / p90 (ms) | Decode step (ms) | `eos_ban` / `fb` | Peak HWM (MB) | Thermal state |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `orig_v3_n0` | 0 / 33 | 0.897 / 2.017 | 1.087 | 45 | 0 / 0 | 41.1 | 0 / 0 | 832.7 | clean (`results.json`) |
| `ctx_v4_n0` (`k=2`) | 0 / 33 | 0.821 / 1.779 | 0.946 | 35 | 0 / 0 | 36.3 | 0 / 0 | 832.7 | clean (`results.json`) |
| `ctx_mid` (`k=2`, cap 64) | 17 / 33 | 1.297 / 2.344 | 1.575 | 53 | 542 / 1015 | 43.5 | 20 / 16 | 1027.2 | clean (`results.json`) |
| `ctx_all` (`k=2`, cap 64)\* | 32 / 33 | 1.792 / 3.061 | 1.949 | 63 | 545 / 850 | 47.5 | 25 / 26 | 1037.9 | **throttled** (8/199 @ 83.4 °C) |
| **`ctx_v4_n0` (`k=4`)** | 0 / 33 | **0.849 / 1.799** | **0.968** | **35** | 0 / 0 | **37.3** | 0 / 0 | 1001.8 | **clean** (0/146, `results_k4.json`) |
| **`ctx_mid_k4_cap48`** | 15 / 33 | **1.103 / 2.148** | **1.272** | 43 | **454 / 704** | **39.5** | 26 / **1** | 1001.8 | **clean** (0/146, `results_k4.json`) |
| **`ctx_all_k4_cap32`** | 25 / 33 | **1.479 / 2.253** | **1.446** | 49 | **451 / 670** | **41.9** | 33 / **5** | **929.9** | **clean** (0/146, `results_k4.json`) |

- Clean `k=4` monitor summary (`results/pi5/ctx_bench/monitor_k4.jsonl`): 146 samples, `throttled_now = 0`, `5.097 V` min / `5.136 V` median, `48.3 → 78.5 °C`, PMIC `4.52 W` median / `5.55 W` max.

## How to build and enable

1. **Build and quantize the context-capable step graph** (inside `edge-s2st:sim`):
   ```bash
   python tools/build_nllb_step_v3.py HF_DIR V2_DIR /data/models/nllb600m-v3k3x-ctx \
     --keep /data/models/keep_topk8_min3.json --extra_rows --context
   python tools/quantize_nllb_onnx.py /data/models/nllb600m-v3k3x-ctx int8 --graphs step
   ```
   *(Only `step.int8.onnx`, `step.int8.onnx.data`, and `meta.json` differ from `nllb600m-v3k3x`; the encoder, embeddings, and tokenizer files can be symlinked or reused.)*
2. **Enable in a hub config JSON:**
   ```json
   {
     "mt_dir": "/data/models/nllb600m-v3k3x-ctx",
     "mt_context_n": 1,
     "mt_context_mode": "midonly",
     "mt_context_max_tokens": 32,
     "mt_context_mid_max_tokens": 48,
     "mt_context_reset_s": 3.5
   }
   ```
   Use `"mt_context_mode": "midonly"` for lowest latency (+0.21 s p50 over `orig_v3_n0` on Pi 5, fixes mid-sentence SOV splits) or `"all"` for both mid-sentence and cross-sentence carry-through (+0.58 s p50, p90 2.25 s on Pi 5).
