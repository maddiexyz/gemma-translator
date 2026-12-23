# ASR stage: models, interface, sanity check (2026-12-16)

Streaming English ASR for the edge speech translator. In the hub-and-node design ASR runs only on the
hub. Nothing here is a speed measurement: timing runs happened later, serialized on pinned cores, with
`bench/asr_eval.py` (removed on 2026-12-19; the results that still describe the hub are in HISTORY.md,
"Speech recognition").

## Files

| Path | What |
|---|---|
| `s2st/asr.py` | `StreamingASR(name, threads)`: one streaming interface over sherpa-onnx, the incumbent Nemotron INT4 ONNX and Moonshine; endpointing; optional causal AGC |
| `tools/fetch_asr.py` | downloads everything into `/data/models/asr`, writes `asr/MANIFEST.json` |
| `asr/MANIFEST.json` | per model: asset, URL, upload date, tarball sha256 + GitHub digest check, every file's size and sha256, upstream model and licence, ONNX metadata/inputs/ops, vocabulary facts, and a `settings` block (chunk, lookahead, latency, punctuation/casing, streaming kind) |
| `asr/svarah300_ids.json` | the fixed 300-clip Svarah subset (seed 20261216, from `/gd/bench/svarah/sample.jsonl`, sha256 recorded) |
| `asr/sanity/sanity_<model>[_agc].json` | the 20-utterance functional check (hypotheses, references, WER) |
| `bench/asr_eval.py` | evaluation harness (written and smoke-tested at the time; since removed) |
| `docker/Dockerfile.asr` | image `edge-s2st:asr` = `edge-s2st:dev` + `moonshine-voice==0.1.6` + `lbzip2`/`bzip2` |

Extra packages, image `edge-s2st:asr` (built 2026-12-16): pip `moonshine-voice 0.1.6`, plus its dependencies
`google-crc32c 1.9.1`, `platformdirs 4.15.1` and `sounddevice 0.5.6`; apt `lbzip2 2.5-4` and `bzip2 1.0.8-6`.
`numpy` 2.4.6 and `onnxruntime` 1.32.0 are unchanged.

## Models in `/data/models/asr`

The sizes are on-disk MiB, from MANIFEST. Each sherpa tarball's sha256 matched GitHub's asset digest,
except the 2024 Zipformer asset, which has no digest on GitHub. That tarball's sha256 is recorded anyway.

| name | model / export | MiB | streaming kind (from export metadata) | chunk / lookahead (algo latency) | punct / case | licence |
|---|---|---|---|---|---|---|
| `nemotron-560` | Nemotron Speech Streaming EN 0.6B, `sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25` | 632.0 | cache-aware | 0.56 / 0 s (0.56) | yes / yes | NVIDIA Open Model License |
| `nemotron-160` | same, `...-160ms-int8-2026-04-25` | 632.0 | cache-aware | 0.16 / 0 s (0.16) | yes / yes | NVIDIA Open Model License |
| `parakeet-unified-560` | parakeet-unified-en-0.6b, `sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms` | 632.6 | **buffered**: left 5.6 s + chunk 0.16 + right 0.40 re-encoded every step | 0.16 / 0.40 s (0.56) | yes / yes | NVIDIA Open Model License |
| `parakeet-unified-240` | same, `...-streaming-240ms` | 632.6 | **buffered**: left 5.6 + chunk 0.08 + right 0.16 | 0.08 / 0.16 s (0.24) | yes / yes | NVIDIA Open Model License |
| `fastconformer-80` | FastConformer hybrid large streaming, RNNT head, `sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8` | 131.3 | cache-aware; "80 ms" is the lookahead inside a 160 ms chunk | 0.16 / 0 s (0.16) | no / no (lower case) | NGC Terms of Use |
| `fastconformer-ctc-80` | same 80 ms checkpoint, CTC head, `sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-80ms-int8` | 126.7 | cache-aware | 0.16 / 0 s (0.16) | no / no | NGC Terms of Use |
| `fastconformer-480` | same, `...-480ms-int8` | 131.3 | cache-aware; 480 ms lookahead inside a 560 ms chunk | 0.56 / 0 s (0.56) | no / no | NGC Terms of Use |
| `zipformer-20m` | icefall streaming Zipformer 20M (LibriSpeech), `sherpa-onnx-streaming-zipformer-en-20M-2023-02-17` (int8 and fp32 files) | 130.1 | cache-aware | 0.32 / 0.07 s (0.39) | no / no (upper case) | Apache-2.0 |
| `moonshine-tiny` | Moonshine v2 Tiny Streaming, moonshine-voice catalog `tiny-streaming-en/quantized_26_11_02` | 43.3 | sliding-window encoder; decoder re-decodes the open line every update | update 0.5 / 0.08 s (0.58) | yes / yes | MIT |
| `moonshine-small` | Moonshine v2 Small Streaming, `small-streaming-en/quantized_26_11_02` | 135.9 | same | update 0.5 / 0.08 s (0.58) | yes / yes | MIT |
| `nemotron-int4` | incumbent: Garnet-Owl/nemo-voice-typing-asr @ c5d3f9b1 (INT4 ONNX of the same Nemotron 0.6B), read in place from `/gd` | 694.3 | cache-aware, 560 ms | 0.56 / 0.0025 s (0.5625) | yes / yes | NVIDIA Open Model License (weights), MIT (packaging), Silero VAD MIT |

`algo latency` is chunk + lookahead: how long a word at the start of a chunk waits for audio before it can
be decoded. Compute time is not included. For Moonshine, the "chunk" is the re-decode interval set in
`s2st/asr.py` (`update_s`, 0.5 s = the library default). Its 0.08 s lookahead is the paper's algorithmic
value; the paper's conservative bound for final encoder states is 0.32 s.

Asked for, not available:
- **Moonshine v2 streaming in sherpa-onnx.** sherpa-onnx 2.0.4's `OnlineModelConfig` has only transducer,
  paraformer, wenet_ctc, zipformer2_ctc, nemo_ctc, t_one_ctc and kaldi. The release's Moonshine assets
  are the v1 non-streaming tiny/base. So Moonshine runs on the official runtime, moonshine-voice 0.1.6
  (MIT; PyPI wheel sha256s, including aarch64, are in `MANIFEST.json` → `runtimes`).

The FastConformer CTC 80 ms export was added so the sherpa NeMo-CTC code path is exercised. Its graph
metadata says "Only the CTC branch is exported" and names the same NGC 80 ms checkpoint.

## What the exports turned out to be (read from the files)

1. **parakeet-unified streaming is buffered, not cache-aware.**
   - The export metadata says `buffered_streaming=1`, with left/chunk/right =
     560/16/40 feature frames (560 ms export) and 560/8/16 (240 ms export).
   - The encoder input has no cache tensors.
   - So every step re-encodes 6.16 s of audio for 0.16 s of new audio (38.5x), or 5.84 s per 0.08 s (73x).
     That is derived from the metadata, not measured.
2. **The FastConformer exports are NGC single-latency checkpoints, not the HF `..._multi` model.**
   - The ONNX metadata URL points to `stt_en_fastconformer_hybrid_large_streaming_80ms` /
     `_480ms` on NGC, version 1.20.0.
   - Their NGC card's licence section is the NGC Terms of Use, not CC-BY-4.0.
   - They are 17 layers, d_model 512, 80-dim fbank. The vocabulary is lower case with no punctuation.
3. **Every sherpa NeMo int8 export uses ONNX Runtime dynamic quantization, including convolutions.**
   - The graphs contain `ConvInteger`, `MatMulInteger` and `DynamicQuantizeLinear`.
   - `MatMulNBits` is absent, so the `accuracy_level=4` trick (research/asr_edge.md §1.8) does not apply.
   - The Microsoft paper cited in research/asr_edge.md §3.4 reports +1.94 WER from quantizing the
     convolutions (ConvInteger) on Nemotron int4.
4. **The incumbent INT4 already has `accuracy_level=4` on all 217 `MatMulNBits` nodes.**
   - They are 4-bit, block 32, and keep their 77 `Conv`s in float.
   - Its weights are asymmetric: every node has zero points.
   - research/optim_tricks.md §3.2 recommends symmetric int4. It quotes ORT PR #27751, whose motivation
     is that asymmetric int4 models were "23-72 % slower on ARM64" than symmetric ones. The
     optim_tricks.verify.md file confirms that ORT uses the KleidiAI DotProd kernels for 4-bit
     `MatMulNBits` with accuracy_level 4 on the A76.
   - Candidate for the optimization phase: re-quantize symmetric (not done).
5. **sherpa `reset()` clears NeMo encoder caches unless the stream option `keep_encoder_states=1` is set.**
   The adapter sets it. hub_nemotron found that fresh state per segment drops short words.
6. **sherpa-onnx leaves ORT intra-op spin-waiting at ORT's default (on).**
   - It only sets the thread counts (csrc/session.cc).
   - Its provider string `cpu:<file>` forwards `SessionConfig.<key>=<value>` lines to ORT's
     `AddConfigEntry`. The 2.0.4 debug log shows the entry parsed.
   - The adapter uses this to set `session.intra_op.allow_spinning=0` by default (`spin=False`).
7. **Moonshine thread control on Linux is all-or-one.**
   - The library only honours `MOONSHINE_ORT_SINGLE_THREAD` (1 thread); otherwise ORT's default applies
     (core/ort-utils/ort-utils.cpp).
   - Its Python `Stream.add_audio` re-decodes on a wall-clock-adaptive schedule. The adapter calls the C
     API instead, at a fixed audio-time interval, so emission times are reproducible.
8. **Input level matters, and FLEURS en_us is very quiet.**
   - Clip peak levels over all 647 FLEURS en_us test clips, p10/p50/p90: -47.7 / -41.0 / -5.2 dBFS.
     64.9% peak below 0.02 (-34 dBFS).
   - The same over the 300 Svarah clips: -17.9 / -6.3 / -0.4 dBFS, with 0.3% below 0.02.
   - `fastconformer-480` and `zipformer-20m` lose most words on the quiet clips.
   - `fastconformer-480` decoded three such clips (peaks 0.004-0.010) nearly word for word once they
     were scaled to peak 0.5, so this is an input-level problem, not an adapter bug.
   - `zipformer-20m` improves with AGC but still drops utterance onsets (point 9).
   - `s2st.asr.AGC` (causal, boost-only, +30 dB max, 10 ms blocks) fixes it (table below).
   - In the sanity set, AGC also lowered the FLEURS errors of Moonshine and of the Nemotron exports,
     which looked level-robust.
   - The benchmark should report FLEURS with and without `--agc`, and the hub should have AGC or
     enough mic gain.
9. **Zipformer-20M drops the first word or two of many FLEURS/Svarah utterances.**
   - This also happens through the raw sherpa API (whole-file decode, int8 and fp32), so it is the model.
   - The checkpoint is LibriSpeech-only (desh2608/icefall-...-streaming-small, per the export README).
   - It stays as the speed floor only.

## Sanity check: 20 utterances, NOT a benchmark

The 20 utterances are 10 FLEURS en_us test clips (the first 10 of a seed-0 shuffle of the 647) and the
first 10 clips of svarah300. Together they hold 394 normalised reference words: 286 FLEURS + 108 Svarah.
- **Normalization:** `whisper_normalizer` EnglishTextNormalizer on both sides; jiwer per utterance.
- **Feeding:** 0.5 s of zeros, then the clip, then 1.0 s of zeros, in 100 ms chunks; then `finish()`.
- **Settings:** endpoint rules 2.4 / 0.8 / 20 s; x86 proxy (threads below the table).

The hypothesis is all finals joined. With 20 utterances the confidence intervals are very wide: the table
only shows that each adapter works, and where something is grossly wrong.

| model | WER all 20 (errors/394) | FLEURS 10 (/286) | Svarah 10 (/108) | with `--agc`: all 20 | hyps with any . , ? ! (of 20) |
|---|---|---|---|---|---|
| `nemotron-int4` | 6.09% (24) | 4.20% (12) | 11.11% (12) | 5.33% (21); FLEURS 3.15%, Svarah 11.11% | 12 |
| `nemotron-560` | 7.11% (28) | 4.90% (14) | 12.96% (14) | 6.60% (26); FLEURS 3.85%, Svarah 13.89% | 8 |
| `nemotron-160` | 7.61% (30) | 5.59% (16) | 12.96% (14) | 6.60% (26); FLEURS 3.85%, Svarah 13.89% | 6 |
| `parakeet-unified-560` | 6.35% (25) | 4.20% (12) | 12.04% (13) | not run | 10 |
| `parakeet-unified-240` | 8.38% (33) | 4.55% (13) | 18.52% (20) | not run | 9 |
| `fastconformer-80` | 14.47% (57) | 7.69% (22) | 32.41% (35) | 12.44% (49); FLEURS 5.59%, Svarah 30.56% | 0 |
| `fastconformer-ctc-80` | 13.20% (52) | 7.34% (21) | 28.70% (31) | 11.93% (47); FLEURS 5.59%, Svarah 28.70% | 0 |
| `fastconformer-480` | 32.49% (128); 1 empty hyps | 33.92% (97) | 28.70% (31) | 13.20% (52); FLEURS 6.99%, Svarah 29.63% | 0 |
| `zipformer-20m` | 70.81% (279); 3 empty hyps | 69.23% (198) | 75.00% (81) | 37.82% (149); FLEURS 22.03%, Svarah 79.63% | 0 |
| `moonshine-tiny` | 17.77% (70) | 15.73% (45) | 23.15% (25) | 13.20% (52); FLEURS 8.04%, Svarah 26.85% | 17 |
| `moonshine-small` | 10.41% (41) | 6.99% (20) | 19.44% (21) | 6.60% (26); FLEURS 2.80%, Svarah 16.67% | 15 |

Run settings: the raw runs used 6 threads, the `--agc` runs 1 thread. The AGC column was not run for the
two parakeet-unified models, because their buffered exports are the slowest to decode.

Notes on the table:
- `fastconformer-480` without AGC deleted 87 words.
  - 86 of them fall on the 7 sanity FLEURS clips whose peak is below 0.02 (peaks 0.0041-0.0105).
  - The 3 loud FLEURS clips (peaks 0.32-0.80) gave 1 error in total.
- With AGC, every model's FLEURS-10 error count dropped; Svarah-10 (normal levels) moved by a few words
  either way.
- Moonshine partials are revised, and transducer partials never were. In the sanity files, `rewrites`
  counts partials that do not extend the previous one: Moonshine tiny 70 and small 54; every transducer
  and CTC model 0.
- The incumbent INT4 and the sherpa int8 export are the same Nemotron 0.6B with different quantization
  (point 3). On these 20 utterances INT4 has 24 errors and sherpa int8 560 ms has 28. INT4 also put
  punctuation in 12 hypotheses against 6-8. Both gaps are well inside the noise of 20 utterances; the
  300- and 647-utterance runs decide them.
- `zipformer-20m` is the speed floor only. Even with AGC it drops utterance onsets (point 9) and fails
  on Indian-accented speech.

## Interface (`s2st/asr.py`)

```python
from s2st.asr import StreamingASR, MODELS
asr = StreamingASR("nemotron-560", threads=2)           # rule1_s=2.4, rule2_s=0.8, rule3_s=20, agc=False
for ev in asr.accept(pcm_f32_16k):                       # any chunk length; events as they happen
    ev["type"]      # 'partial' (full current utterance text, when it changes) | 'final'
    ev["text"], ev["t_audio"], ev["utt"], ev["words"]   # words: [{w, t_start, t_end}] or None
for ev in asr.finish(): ...                              # tail padding + last final
asr.reset()                                              # new session, model stays loaded
asr.chunk_s, asr.lookahead_s, asr.algo_latency_s, asr.has_punct, asr.cased, asr.info()
```

- **`t_audio`** is the stream time, in seconds of audio handed to `accept()`, when the event was
  produced. That is the audio clock.
- **`words`:** from token emission frames (sherpa, int4); `t_end` is the end of the last non-punctuation
  piece's frame. Moonshine gives `None` unless `word_timestamps=True`, and that option needs an extra
  decoder download, which was not fetched.
- **Endpointing:**
  - The sherpa rules apply to sherpa and int4 models, with the int4 adapter implementing the same rule
    on trailing blank frames.
  - Moonshine finals come from its own VAD line segmentation.
  - Encoder state is kept across endpoints.
- **Adapter kwargs:**
  - sherpa: `keep_state`, `int8`, `tail_s`, `spin`, `ort_config` (extra ORT session config entries)
  - int4: `flush_s`, `spin`, `model_path`
  - moonshine: `update_s`, `vad_threshold`, `word_timestamps`, `options`
  - all: `agc=True` or a dict of `AGC` kwargs

## Evaluation harness (`bench/asr_eval.py`, since removed)

Kept as a record of what the harness did. The script was removed on 2026-12-19, so the commands below
no longer run on this branch.

- **One model per process; datasets:** `--dataset fleurs` (647) and `svarah300`; `--sanity`; `--n N`
  for smoke tests.
- **Per `accept()`/`finish()` call:** wall time, process CPU time (all threads), audio clock and events.
  They are stored per utterance under `calls`. One untimed warm-up pass over the first utterance runs
  first (`--warmup 1`).
- **Per utterance:** events, hypothesis, each word's emission time and the model's own word end times.
- **Summary:**
  - corpus WER with a 1000-resample bootstrap 95% CI; S/D/I; empty hypotheses
  - CPU-seconds per audio-second, both per fed audio and per clip audio
  - per-call wall/CPU p50/p90; load time; peak RSS
- **Emission latency on the audio clock (p50/p90/mean):**
  - `word_self`: against the model's own word ends.
  - `word_ref`: against a common reference made once with `--save-ref-align` and used with
    `--ref-align`. Needed for Moonshine, which has no timestamps.
  - `last_word` and `final`: against Silero VAD end of speech.
  - `first_text`: against VAD start of speech.
- **`realtime_sim`:** the same latencies, but each event becomes available when its producing call
  would finish in a real-time queue, using the measured per-call wall times. It is only meaningful on
  the target hardware.
- **Also reported:** punctuation presence and partial rewrites.

Smoke tests (2-3 utterances each; their timing fields are not measurements, and the outputs stay out of
the repo). Final harness version:
- `nemotron-int4` on svarah300 with `--save-ref-align`.
- `moonshine-small` on svarah300 with `--agc --ref-align` from the int4 run.
- `nemotron-160` on fleurs.
- `fastconformer-ctc-80` on fleurs with `--agc`.

Earlier versions also ran `zipformer-20m` (fleurs, svarah300) and `moonshine-tiny`.

Example for the timing phase (pin cores with `--cpuset-cpus`, one run at a time):

```
MSYS_NO_PATHCONV=1 docker run --rm --name es2-asr-eval --cpuset-cpus=0-3 --memory=6g \
  -v edge-s2st:/data -v gemma-data:/gd:ro -v "D:/gemma-translator/edge_s2st:/work" -w /work edge-s2st:asr \
  python bench/asr_eval.py --model nemotron-560 --dataset svarah300 --threads 4 [--agc] --out results/asr
```

## Open items

- At the time of writing nothing had been timed. The later proxy timings are in HISTORY.md ("Speech
  recognition"); RTF, CPU-s per audio-s and emission latency on real Pi-class cores are still open.
- parakeet-unified: time it once. If the 38-73x buffered recompute shows up as expected, drop it from
  the edge candidates.
- Candidate tricks, not done:
  - symmetric re-quantization of the INT4 encoder (KleidiAI path);
  - an int8 Nemotron export that keeps the convolutions in float (needs an fp32 export from the NeMo
    checkpoint; sherpa ships int8 only for these chunk sizes);
  - tuning `rule2_s` for MT segmentation;
  - Moonshine `update_s` below 0.5 s, which means more re-decodes.
- Moonshine thread count cannot be pinned except to 1 thread. For the timing phase, use one thread or
  restrict the container's CPU set.
