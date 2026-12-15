# Whisper live path vs Nemotron hub: same 7-min lecture stream, real time

| Run | Config | WER % (95% CI) | Δ vs Nemotron c3 (pt, 95% CI) | S/D/I | Lines | Forced 8 s cuts | First text p50/p90 s | To MT after clip end p50/p90 s | Words in pauses | Dropped by filter | Decode s per audio s | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wa_live_default | pause 0.45 s, context off, filter off, 2 threads | 23.57 (18.29–29.08) | +10.71 (+6.38 to +14.80) | 74/19/39 | 149 | 1 | 27.99/37.36 | 26.58/36.73 | 0 | 0 | 1.03 | 1251 |
| wb_pause07_context | pause 0.7 s, context on, filter off, 2 threads | 22.68 (17.18–29.36) | +9.82 (+4.52 to +15.81) | 63/20/44 | 105 | 6 | 7.96/14.33 | 6.48/12.01 | 0 | 0 | 0.79 | 1248 |
| wc_pause07_context_filter | pause 0.7 s, context on, filter on, 2 threads | 22.14 (16.82–28.21) | +9.29 (+4.17 to +14.71) | 59/22/43 | 105 | 6 | 7.52/13.9 | 5.89/11.79 | 0 | 1 | 0.75 | 1251 |
| nemotron_c3_gated_ctx_flush075 | c3_gated_ctx_flush075 | 12.86 (8.38–18.40) | – | 33/13/26 | 75 | – | 1.33/1.61 | 1.33/5.95 | – | – | – | – |
| nemotron_c1_v2_baseline | c1_v2_baseline | 13.75 (9.42–19.33) | +0.89 (+0.18 to +1.89) | 33/13/31 | 76 | – | 1.33/1.61 | 1.16/5.1 | – | – | – | – |

Nemotron rows: the hub's ASR on 2 cores (2 threads), whole hub pinned to 0,2,4,6. Whisper rows: cpuset 0,2 with 2 threads (the same ASR budget), no MT/TTS running.
