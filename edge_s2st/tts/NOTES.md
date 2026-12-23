# TTS stage: what is built, what was verified, what limits it

Date: 2026-12-16. All numbers below come from the files named next to them. No speed was measured;
`bench/tts_speed.py` is ready for the serialized measurement phase. Written for the earlier
single-box design (see HISTORY.md); in the hub-and-node design each node runs one of these voices
and the hub runs none.

## Files

| Path | What it does |
|---|---|
| `s2st/tts.py` | Runtime: `Voice`, `PRIMARY` / `FAST` / `ESPEAK_VOICE` tables, `VOICES` (48 voice ids), `split_sentences`, `MMSFrontend`, `noise_buffers` |
| `tools/fetch_tts.py` | Downloads the Piper and MMS models (pinned revisions, md5/sha256 checked) and writes `tts/MANIFEST.json` (`--manifest` only rebuilds it) |
| `tools/export_mms_onnx.py` | MMS VitsModel to ONNX (enc + dec, plus int8), verified against PyTorch |
| `tts/prepare_piper.py` | Piper voices: seeded-noise graph surgery, encoder/decoder split, int8, checks |
| `tts/functional_test.py` | NLLB int8 to TTS on 3 sentences x 10 languages x {primary, fast, espeak}, plus coverage. Writes `tts/coverage.json` and `/data/tts_samples/` |
| `tts/count_macs.py` | Multiply-accumulates per audio second, from real graph shapes. Writes `tts/compute.json` |
| `bench/tts_speed.py` | RTF, TTFA (per sentence and streamed), CPU-s per audio-s, peak RSS; threads 1 and 4 |

Models are in `/data/models/tts/<nllb_lang>/`. WAVs and reports are in `/data/tts_samples/`.
No extra packages were needed beyond `edge-s2st:dev`.

## Voice tables (s2st/tts.py)

| lang | PRIMARY | FAST | espeak | licence (primary) |
|---|---|---|---|---|
| npi_Deva | piper ne_NP-chitwan-medium (22.05k) | piper ne_NP-google-x_low (16k, 18 spk) | ne | CC0 data |
| dzo_Tibt | mms-dzo fp32 (16k) | mms-dzo int8 decoder | none (espeak-ng has no Dzongkha) | CC-BY-NC-4.0 |
| urd_Arab | piper ur_PK-fasih-medium v2 | same | ur | MIT (card) |
| afr_Latn | piper af_ZA-google-medium (9 spk) | same | af | CC-BY-SA-4.0 data |
| swh_Latn | piper sw_CD-lanfrica-medium | same | sw | "See URL" (piper1-gpl lists lanfrica as non-commercial) |
| fra_Latn | piper fr_FR-siwis-medium | piper fr_FR-siwis-low (16k) | fr-fr | CC-BY-4.0 data |
| zsm_Latn | mms-zlm fp32 | mms-zlm int8 decoder | ms | CC-BY-NC-4.0 |
| mya_Mymr | mms-mya fp32 | mms-mya int8 decoder | my | CC-BY-NC-4.0 |
| sin_Sinh | piper si_LK-google-medium (11 spk) | same | si | CC-BY-SA-4.0 data |
| vie_Latn | piper vi_VN-vais1000-medium | piper vi_VN-25hours_single-low (16k) | vi | CC-BY-4.0 data |

- FAST is the smallest neural voice per language, as specified.
- For MMS, FAST uses the int8 decoder with the fp32 encoder. The fully int8 encoder changed 5.6-15.4% of token durations.
- Three FAST Piper voices have hard input-symbol gaps; see the coverage section.
- Extra ids:
  - `mms:<iso>-int8`
  - `piper:<voice>-int8` and `piper:<voice>-int8dec`
- Multi-speaker Piper voices use the config's `default_speaker_id`.

## How the neural voices run

- Every neural voice (Piper or MMS) is two ONNX graphs:
  - `enc`: inputs `(input ids, scales=[noise_scale, length_scale, noise_w], [sid], noise_dp, noise_z)`, output latent `z`.
  - `dec`: HiFi-GAN, `z -> audio`.
- Noise:
  - The RandomNormalLike ops of the Piper graphs were replaced by slices of two input buffers. MMS was exported that way.
  - `noise_buffers(seed, C, n)` makes seeded standard-normal buffers whose prefix does not depend on `n`.
  - Result: same text + seed gives the same audio.
- Streaming: `synth_stream` decodes `z` in growing windows (32 frames first, then 64, then 128; `STREAM_FIRST` / `STREAM_CHUNK` / `STREAM_GROW`) with 16 frames of overlap. This is the node's default (NODE_MEMORY.md, 2026-12-18 update); it was fixed 32-frame windows when this file was written.
- Text frontends:
  - Piper uses piper-tts 1.9.2's phonemizer (bundled espeak-ng).
  - MMS uses `MMSFrontend`, an exact port of transformers' VitsTokenizer. In MMS the blank (id 0) is a real character that is also a special token: `་` for dzo, `်` for mya, `y` for zlm.

## Verification (files: /data/models/tts/mms_export.json, piper_prepare.json)

- **MMS tokenizer:** 0 mismatches against `VitsTokenizer` on all 997 FLORES dev references, for each of dzo, mya and zlm.
- **MMS ONNX fp32 vs PyTorch VitsModel** (3 sentences x 3 languages x {noise off, same seeded noise fed to torch}):
  - Same frame count in 18/18 cases.
  - Waveform corr >= 0.9999999991; SNR 87.4-101.0 dB.
  - Repeated ORT runs are bit-identical.
- **MMS int8 decoder only, vs fp32:**
  - Same frames.
  - Corr 0.9893-0.9982; SNR 16.7-24.5 dB.
- **MMS fully int8:** frame count changed in 18/18 cases; 84.6-94.4% of token durations were unchanged.
- **Piper after surgery + split, noise off, vs the original graph:** max abs diff 0.0 for all 10 voices x 3 sentences.
- **Piper determinism and streaming:**
  - Seeded runs repeat exactly.
  - Chunked vs whole decode: max diff <= 4.8e-6.
- **Piper int8:**
  - int8 decoder: corr 0.9940-0.9991.
  - Fully int8: length changed in 29/30 cases.
  - The ur_PK-fasih graph (dynamo export, weight norm left as nodes) was constant-folded with ORT basic optimizations before quantization.
- **int8 and streaming:** with dynamic quantization, a chunked decode differs from a whole decode (max 0.11 seen), because activation scales are per window.

## Coverage problems found and what tts.py does about them (tts/coverage.json)

### MMS vocabularies

Columns are letters, marks and digits silently dropped by the plain VitsTokenizer, then after `mms_prenormalize` and the Latin fallback.

| | FLORES dev refs (997 lines) | NLLB int8 output, FLORES dev 0-99 |
|---|---|---|
| dzo | 1209 of 152,539 chars -> 8 | 1070 of 15,610 -> 11 |
| mya | 2745 of 146,616 -> 14 | 1681 of 13,105 -> 5 |
| zlm | 692 of 122,162 -> 0 | 127 of 12,374 -> 0 |

**Causes, and the fix for each:**

1. **Latin-script names.** NLLB copies them into Dzongkha and Burmese; the dzo/mya vocabularies have no Latin letters.
   - Scale: 45/100 (dzo) and 76/100 (mya) NLLB lines; 855 and 1497 letters.
   - Fix: these runs are spoken by espeak-ng `en-us`, resampled to 16 kHz (`mms_latin='espeak'`, the default; `'drop'` restores transformers' behaviour).
2. **Digits.**
   - The vocabularies have none, except zlm, which has only 0 3 4 5 6.
   - Fix:
     - Malay numbers are spelled as cardinals.
     - Burmese numbers are read as cardinals, with the creaky ဆယ့်/ရာ့/ထောင့် forms (2500 -> နှစ်ထောင့်ငါးရာ).
     - Dzongkha is read digit by digit; its cardinal grammar is not implemented.
3. **Characters missing from the vocabularies, mapped in `MMS_CHAR_MAP`:**
   - Tibetan retroflex ཊ (226 in refs) and similar, mapped to dental letters.
   - ༌ (non-breaking tsheg) mapped to ་.
   - Myanmar symbol-words ၏ (423), ၎ (204), ၍ (127), ၌ are expanded to their spoken spellings.
   - Malay v (197) mapped to f, and x mapped to ks.
4. **What is still dropped:** a few characters (Tibetan halanta, rare subjoined letters, Myanmar ဠ, stray Oriya/Devanagari letters that NLLB hallucinated). Punctuation is dropped by design; sentence splitting uses it first.

### Piper (espeak-ng phonemes vs each voice's phoneme_id_map)

- All 10 espeak voices exist in piper-tts's bundled espeak-ng. Dzongkha has none.
- The 7 voices with `piper_version` 1.5.0 configs: 0 missing phonemes.
- **The three 2023 voices (`piper_version` 0.2.0, 130 input symbols) cannot receive some phonemes.** Their embedding tables stop at id 129, so this cannot be fixed by remapping:
  - **vi_VN-25hours_single-low (FAST vi):** has no tone digits 1 2 4 5 6 7 and no ̪. 19,015 phonemes dropped = 10.0% of FLORES-ref phonemes, i.e. every tone. **Not usable for a tonal language;** use vais1000-medium.
  - **fr_FR-siwis-low (FAST fr):** has no ̃. 6,550 = 4.5% dropped; nasal vowels are rendered oral.
  - **ne_NP-google-x_low (FAST ne):** has no ʰ or ̃. 5,549 = 2.9% dropped; aspiration is lost.
- espeak-ng switches to English rules for Latin-script words in some FLORES lines:
  - 11 (sw) to 449 (vi) of 997 lines.
  - Piper speaks these through the target voice; nothing is dropped.

## Compute floor: physics (tts/compute.json)

MACs are counted from graph node shapes for the first benchmark sentence. Elementwise ops are not counted.

| voice | GMAC per audio second | decoder share | floor at 100% of one A76 core's FP32 peak (19.2 GMAC/s, research/pi5_hw.md) |
|---|---|---|---|
| MMS dzo / mya / zlm | 19.34 / 19.29 / 19.35 | 96.3-96.6% | 1.005-1.008 core-s per audio-s |
| Piper medium (7 voices) | 2.71-3.03 | 57-64% | 0.141-0.158 |
| ne_NP-google-x_low / fr_FR-siwis-low (16k) | 1.52 / 1.46 | 82-85% | 0.079 / 0.076 |
| vi_VN-25hours_single-low (16k, medium net) | 2.13 | 59% | 0.111 |

- **Earlier single-box design (one Pi 5 voicing all 10 languages):** all-PRIMARY, 10 languages speaking continuously, is 77.8 GMAC per second (19.9 Piper + 58.0 MMS).
  - The Pi 5 CPU's FP32 peak is 76.8 GMAC/s (4 cores x 19.2).
  - So fp32 MMS + Piper for 10 continuous streams needs about 101% of the CPU's theoretical peak, before ASR and MT. At real kernel efficiency it is several times over, so it is impossible on one Pi.
  - This is why the current design keeps the hub text-only and gives each listener a node that runs a single voice (about 2.7–3.0 GMAC per audio second for Piper medium, about 19.3 for MMS).
- **Each MMS voice** needs about 1.0 Pi 5 core (A76 at 2.4 GHz, 19.2 GMAC/s FP32 peak) at 100% FP32 efficiency (3.0 cores for all three on one box, as in the single-box design), because the HiFi-GAN-V1 decoder (512 channels) is about 300 M MAC per 16 ms frame. On a node this is at or above one core's peak; see VOICE_PLAN.md.
- **If the MMS decoders run int8 SDOT:**
  - 18.6 G of each voice's 19.3 GMAC/s are decoder MACs.
  - At 38.4-76.8 GMAC/s per core int8 peak (1 or 2 SDOT per cycle; unverified on the A76), the floor is 0.24-0.48 core each plus about 0.04 for the fp32 encoder.
  - Measured ORT ConvInteger efficiency on ARM is unknown until the benchmark runs.
- **Levers, in order:**
  1. Text-only transport. Done since: the hub sends text only (`s2st/net.py`) and each listener's node synthesizes its own language (`sim/node.py`), so no board runs more than one voice. (This lever was first written as phone-side TTS.)
  2. Replace MMS with Piper-architecture voices for dz/my/ms: about 7x fewer MACs (19.3 vs 2.7-3.0 G per audio-s); needs training data.
  3. int8 decoders.
  4. 16 kHz Piper voices: about 0.5x a medium voice.

## Open items for the measurement phase

- Run `bench/board_bench.sh <board>` on a candidate node board (for example the Cubie A7Z on its two A76 cores, 1 and 2 threads) to measure every voice; `bench/tts_speed.py` remains for quick per-voice checks on pinned cores.
- Compare fp32, int8 and int8dec per voice on ARM.
- Check the TTFA gain of `synth_stream` (chunk and overlap are parameters). Done on the PC since: NODE_MEMORY.md (2026-12-18 update); still to be measured on a board.
