# Lecture-like stream: 7 min (37 clips, 366 s speech, one speaker), real-time through the hub

| Config | WER % (95% CI) | Δ vs c1 (pt, 95% CI) | S/D/I | Stuck words | Words in pauses | Segments (p50 words) | Release p50/p90 s | FR lag p50/p90 s | DE lag p50/p90 s | TTS skipped | Resets |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c1_v2_baseline | 13.75 (9.42–19.33) | – | 33/13/31 | 10 | 0 | 76 (8.0) | 1.06/1.67 | 1.64/2.38 | 1.65/2.57 | 0 | 4 |
| c2_gated_reset_flush15 | 14.82 (10.13–20.30) | +1.07 (-0.58 to +2.87) | 39/17/27 | 13 | 0 | 76 (7.0) | 1.36/1.94 | 1.93/2.63 | 1.88/2.61 | 0 | 4 |
| c3_gated_ctx_flush075 | 12.86 (8.38–18.40) | -0.89 (-1.89 to -0.18) | 33/13/26 | 9 | 0 | 75 (8) | 1.07/1.68 | 1.58/2.4 | 1.62/2.56 | 0 | 0 |
| c4_gated_ctx_flush15 | 15.00 (10.26–20.46) | +1.25 (-0.34 to +3.04) | 35/18/31 | 12 | 0 | 77 (7) | 1.36/1.93 | 1.96/2.72 | 1.95/2.56 | 0 | 0 |
| c5_continuous | 12.86 (8.26–18.02) | -0.89 (-2.55 to +0.38) | 33/10/29 | 10 | 0 | 61 (11) | 1.59/2.21 | 2.33/3.08 | 2.26/2.91 | 9 | 0 |
| c5b_continuous_fixed | 12.86 (8.26–18.02) | -0.89 (-2.55 to +0.38) | 33/10/29 | 10 | 0 | 84 (7.0) | 1.18/1.66 | 1.69/3.08 | 1.71/2.9 | 2 | 0 |
| c6_continuous_silero | 12.86 (8.26–18.02) | -0.89 (-2.55 to +0.38) | 33/10/29 | 10 | 0 | 62 (11.0) | 1.68/2.2 | 2.21/2.82 | 2.26/2.91 | 9 | 0 |
| c7_gated_ctx_silero | 15.89 (12.52–19.75) | +2.14 (-1.43 to +5.68) | 41/18/30 | 10 | 0 | 70 (8.0) | 1.64/2.18 | 2.19/2.81 | 2.25/2.84 | 3 | 0 |

Configs:
- c1_v2_baseline: `flush=0.75s reset=5.0s words<=12 age<=4.0s punct=True`; release reasons {'pause': 56, 'long_pause': 5, 'punct': 2, 'soft_boundary': 12, 'hard_age': 1}; encoder 237 ms/step; backlog warnings 0
- c2_gated_reset_flush15: `flush=1.5s reset=5.0s feed=gated gate=energy words<=12 age<=4.0s punct=True`; release reasons {'pause': 57, 'long_pause': 4, 'punct': 1, 'soft_boundary': 13, 'hard_age': 1}; encoder 235 ms/step; backlog warnings 10
- c3_gated_ctx_flush075: `flush=0.75s reset=never feed=gated gate=energy words<=12 age<=4.0s punct=True`; release reasons {'pause': 53, 'long_pause': 6, 'soft_boundary': 14, 'hard_age': 2}; encoder 236 ms/step; backlog warnings 0
- c4_gated_ctx_flush15: `flush=1.5s reset=never feed=gated gate=energy words<=12 age<=4.0s punct=True`; release reasons {'pause': 56, 'long_pause': 5, 'soft_boundary': 14, 'hard_age': 2}; encoder 235 ms/step; backlog warnings 8
- c5_continuous: `flush=1.5s reset=never feed=continuous gate=energy words<=12 age<=4.0s punct=True`; release reasons {'hard_age': 31, 'long_pause': 9, 'soft_boundary': 16, 'pause': 5}; encoder 238 ms/step; backlog warnings 0
- c5b_continuous_fixed: `flush=0.75s reset=never feed=continuous gate=energy words<=12 age<=4.0s punct=True`; release reasons {'pause': 50, 'long_pause': 24, 'soft_boundary': 8, 'hard_age': 2}; encoder 242 ms/step; backlog warnings 0
- c6_continuous_silero: `flush=1.5s reset=never feed=continuous gate=silero(thr 0.5) words<=12 age<=4.0s punct=True`; release reasons {'hard_age': 31, 'long_pause': 11, 'soft_boundary': 16, 'pause': 4}; encoder 238 ms/step; backlog warnings 0
- c7_gated_ctx_silero: `flush=1.5s reset=never feed=gated gate=silero(thr 0.5) words<=12 age<=4.0s punct=True`; release reasons {'pause': 40, 'long_pause': 8, 'punct': 2, 'soft_boundary': 15, 'hard_age': 5}; encoder 236 ms/step; backlog warnings 5
