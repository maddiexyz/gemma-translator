## Memory (MB, measured, x86; cap 1400 MB, 1 core)

| Voice | Lang | Model files loaded, steady RSS | Peak, long whole | Peak, long streamed | Peak, short whole | Peak, short streamed | Long sentence audio (s) |
|---|---|---|---|---|---|---|---|
| piper:ne_NP-chitwan-medium | ne | 178 | 570 | 252 | 203 | 178 | 15.7 |
| mms:dzo | dz | 221 | 676 | 258 | 274 | 223 | 26.9 |
| piper:ur_PK-fasih-medium | ur | 202 | 718 | 357 | 230 | 203 | 19.5 |
| piper:af_ZA-google-medium | af | 191 | 557 | 225 | 243 | 192 | 17.9 |
| piper:sw_CD-lanfrica-medium | sw | 178 | 585 | 216 | 237 | 179 | 19.8 |
| piper:fr_FR-siwis-medium | fr | 178 | 541 | 212 | 232 | 179 | 17.7 |
| mms:zlm | ms | 219 | 561 | 254 | 255 | 222 | 22.1 |
| mms:mya | my | 221 | 732 | 248 | 277 | 223 | 31.4 |
| piper:si_LK-google-medium | si | 191 | 656 | 231 | 246 | 192 | 22.8 |
| piper:vi_VN-vais1000-medium | vi | 178 | 489 | 213 | 198 | 178 | 13.7 |
| mms:dzo-int8dec | dz | 187 | 632 | 224 | 246 | 188 | 26.9 |
| mms:zlm-int8dec | ms | 186 | 598 | 220 | 246 | 185 | 22.1 |
| mms:mya-int8dec | my | 187 | 684 | 214 | 247 | 189 | 31.4 |

## Fit without swap (both core counts; ok / KILLED)

| Voice | 380 MB long whole | 380 MB long streamed | 380 MB short (both modes) | 600 MB long whole | 600 MB rest | 1400 MB all |
|---|---|---|---|---|---|---|
| piper:ne_NP-chitwan-medium | KILLED | ok | ok | ok | ok | ok |
| mms:dzo | KILLED | ok | ok | KILLED | ok | ok |
| piper:ur_PK-fasih-medium | KILLED | ok | ok | KILLED | ok | ok |
| piper:af_ZA-google-medium | KILLED | ok | ok | ok | ok | ok |
| piper:sw_CD-lanfrica-medium | KILLED | ok | ok | ok | ok | ok |
| piper:fr_FR-siwis-medium | KILLED | ok | ok | ok | ok | ok |
| mms:zlm | KILLED | ok | ok | ok | ok | ok |
| mms:mya | KILLED | ok | ok | KILLED | ok | ok |
| piper:si_LK-google-medium | KILLED | ok | ok | KILLED | ok | ok |
| piper:vi_VN-vais1000-medium | KILLED | ok | ok | ok | ok | ok |
| mms:dzo-int8dec | KILLED | ok | ok | KILLED | ok | ok |
| mms:zlm-int8dec | KILLED | ok | ok | ok | ok | ok |
| mms:mya-int8dec | KILLED | ok | ok | KILLED | ok | ok |

## Speed (measured on the x86 proxy, cap 1400 MB): RTF and first-audio time (s)

| Voice | Cores | RTF long whole | RTF long streamed | First audio long whole | First audio long streamed | First audio short whole | First audio short streamed |
|---|---|---|---|---|---|---|---|
| piper:ne_NP-chitwan-medium | 1 | 0.188 | 0.263 | 2.95 | 1.20 | 0.40 | 0.16 |
| piper:ne_NP-chitwan-medium | 2 | 0.110 | 0.151 | 1.72 | 0.73 | 0.22 | 0.11 |
| mms:dzo | 1 | 0.784 | 1.473 | 21.08 | 1.49 | 2.82 | 0.65 |
| mms:dzo | 2 | 0.426 | 0.754 | 11.46 | 0.84 | 1.53 | 0.35 |
| piper:ur_PK-fasih-medium | 1 | 0.185 | 0.260 | 3.61 | 1.40 | 0.44 | 0.18 |
| piper:ur_PK-fasih-medium | 2 | 0.109 | 0.148 | 2.12 | 0.87 | 0.25 | 0.12 |
| piper:af_ZA-google-medium | 1 | 0.165 | 0.239 | 2.95 | 0.99 | 0.54 | 0.20 |
| piper:af_ZA-google-medium | 2 | 0.096 | 0.132 | 1.71 | 0.56 | 0.30 | 0.12 |
| piper:sw_CD-lanfrica-medium | 1 | 0.168 | 0.237 | 3.32 | 1.12 | 0.54 | 0.18 |
| piper:sw_CD-lanfrica-medium | 2 | 0.100 | 0.135 | 1.97 | 0.65 | 0.32 | 0.12 |
| piper:fr_FR-siwis-medium | 1 | 0.177 | 0.242 | 3.14 | 0.98 | 0.52 | 0.18 |
| piper:fr_FR-siwis-medium | 2 | 0.097 | 0.130 | 1.71 | 0.53 | 0.30 | 0.12 |
| mms:zlm | 1 | 0.791 | 1.493 | 17.49 | 1.35 | 3.14 | 0.65 |
| mms:zlm | 2 | 0.421 | 0.753 | 9.30 | 0.74 | 1.56 | 0.36 |
| mms:mya | 1 | 0.789 | 1.486 | 24.74 | 1.53 | 3.00 | 0.64 |
| mms:mya | 2 | 0.433 | 0.753 | 13.59 | 0.83 | 1.63 | 0.36 |
| piper:si_LK-google-medium | 1 | 0.174 | 0.242 | 3.98 | 1.31 | 0.52 | 0.19 |
| piper:si_LK-google-medium | 2 | 0.099 | 0.136 | 2.25 | 0.76 | 0.31 | 0.13 |
| piper:vi_VN-vais1000-medium | 1 | 0.181 | 0.249 | 2.47 | 0.97 | 0.33 | 0.16 |
| piper:vi_VN-vais1000-medium | 2 | 0.112 | 0.144 | 1.53 | 0.62 | 0.22 | 0.11 |
| mms:dzo-int8dec | 1 | 0.627 | 1.062 | 16.86 | 1.37 | 2.14 | 0.49 |
| mms:dzo-int8dec | 2 | 0.382 | 0.601 | 10.26 | 0.77 | 1.18 | 0.30 |
| mms:zlm-int8dec | 1 | 0.642 | 1.049 | 14.20 | 1.15 | 2.25 | 0.49 |
| mms:zlm-int8dec | 2 | 0.393 | 0.602 | 8.68 | 0.69 | 1.27 | 0.30 |
| mms:mya-int8dec | 1 | 0.636 | 1.059 | 19.95 | 1.25 | 2.30 | 0.49 |
| mms:mya-int8dec | 2 | 0.383 | 0.599 | 12.03 | 0.75 | 1.28 | 0.30 |

## Streamed runs under the caps: did RTF change? (long streamed, RTF at 380 / 600 / 1400 MB)

piper:ne_NP-chitwan-medium     1c  rtf [0.2496, 0.2545, 0.2631]  swap [0.0, 0.0, 0.0]
piper:ne_NP-chitwan-medium     2c  rtf [0.1442, 0.1472, 0.1512]  swap [0.0, 0.0, 0.0]
mms:dzo                        1c  rtf [1.4409, 1.4367, 1.473]  swap [0.0, 0.0, 0.0]
mms:dzo                        2c  rtf [0.7575, 0.7582, 0.7538]  swap [0.0, 0.0, 0.0]
piper:ur_PK-fasih-medium       1c  rtf [0.2484, 0.2527, 0.2595]  swap [0.0, 0.0, 0.0]
piper:ur_PK-fasih-medium       2c  rtf [0.1436, 0.146, 0.1484]  swap [0.0, 0.0, 0.0]
piper:af_ZA-google-medium      1c  rtf [0.2331, 0.236, 0.2388]  swap [0.0, 0.0, 0.0]
piper:af_ZA-google-medium      2c  rtf [0.1308, 0.1348, 0.1323]  swap [0.0, 0.0, 0.0]
piper:sw_CD-lanfrica-medium    1c  rtf [0.2312, 0.2377, 0.237]  swap [0.0, 0.0, 0.0]
piper:sw_CD-lanfrica-medium    2c  rtf [0.1311, 0.132, 0.1349]  swap [0.0, 0.0, 0.0]
piper:fr_FR-siwis-medium       1c  rtf [0.2322, 0.2348, 0.2418]  swap [0.0, 0.0, 0.0]
piper:fr_FR-siwis-medium       2c  rtf [0.1299, 0.1321, 0.1304]  swap [0.0, 0.0, 0.0]
mms:zlm                        1c  rtf [1.4453, 1.4405, 1.4929]  swap [0.0, 0.0, 0.0]
mms:zlm                        2c  rtf [0.7518, 0.7609, 0.7529]  swap [0.0, 0.0, 0.0]
mms:mya                        1c  rtf [1.4415, 1.4353, 1.4857]  swap [0.0, 0.0, 0.0]
mms:mya                        2c  rtf [0.7594, 0.7543, 0.7535]  swap [0.0, 0.0, 0.0]
piper:si_LK-google-medium      1c  rtf [0.2325, 0.2398, 0.2419]  swap [0.0, 0.0, 0.0]
piper:si_LK-google-medium      2c  rtf [0.134, 0.1336, 0.1355]  swap [0.0, 0.0, 0.0]
piper:vi_VN-vais1000-medium    1c  rtf [0.2483, 0.2511, 0.2487]  swap [0.0, 0.0, 0.0]
piper:vi_VN-vais1000-medium    2c  rtf [0.1408, 0.1419, 0.1437]  swap [0.0, 0.0, 0.0]
mms:dzo-int8dec                1c  rtf [1.055, 1.0582, 1.0615]  swap [0.0, 0.0, 0.0]
mms:dzo-int8dec                2c  rtf [0.6017, 0.5982, 0.6007]  swap [0.0, 0.0, 0.0]
mms:zlm-int8dec                1c  rtf [1.0525, 1.0515, 1.0486]  swap [0.0, 0.0, 0.0]
mms:zlm-int8dec                2c  rtf [0.601, 0.6025, 0.6017]  swap [0.0, 0.0, 0.0]
mms:mya-int8dec                1c  rtf [1.0485, 1.0393, 1.0592]  swap [0.0, 0.0, 0.0]
mms:mya-int8dec                2c  rtf [0.5982, 0.6041, 0.5987]  swap [0.0, 0.0, 0.0]

## Swap rescue of killed long-whole runs (cap, cores: RTF with swap vs RTF at 1400 MB; process swap MB)

cap380_1c  piper:ne_NP-chitwan-medium     ok rtf 0.2067 vs 0.1884  slowdown 1.10x  swap 156.0 MB
cap380_1c  mms:dzo                        ok rtf 0.8491 vs 0.7844  slowdown 1.08x  swap 259.9 MB
cap380_1c  piper:ur_PK-fasih-medium       ok rtf 0.2117 vs 0.1855  slowdown 1.14x  swap 303.4 MB
cap380_1c  piper:af_ZA-google-medium      ok rtf 0.181 vs 0.1648  slowdown 1.10x  swap 142.6 MB
cap380_1c  piper:sw_CD-lanfrica-medium    ok rtf 0.188 vs 0.1677  slowdown 1.12x  swap 172.9 MB
cap380_1c  piper:fr_FR-siwis-medium       ok rtf 0.1842 vs 0.177  slowdown 1.04x  swap 125.4 MB
cap380_1c  mms:zlm                        ok rtf 0.7919 vs 0.7911  slowdown 1.00x  swap 147.6 MB
cap380_1c  mms:mya                        ok rtf 1.5718 vs 0.7886  slowdown 1.99x  swap 318.1 MB
cap380_1c  piper:si_LK-google-medium      ok rtf 0.3548 vs 0.1744  slowdown 2.03x  swap 241.0 MB
cap380_1c  piper:vi_VN-vais1000-medium    ok rtf 0.1988 vs 0.1808  slowdown 1.10x  swap 73.9 MB
cap380_1c  mms:dzo-int8dec                ok rtf 0.8524 vs 0.6272  slowdown 1.36x  swap 216.6 MB
cap380_1c  mms:zlm-int8dec                ok rtf 0.6723 vs 0.6421  slowdown 1.05x  swap 183.9 MB
cap380_1c  mms:mya-int8dec                ok rtf 1.2261 vs 0.6359  slowdown 1.93x  swap 269.0 MB
cap380_2c  piper:ne_NP-chitwan-medium     ok rtf 0.131 vs 0.1098  slowdown 1.19x  swap 155.9 MB
cap380_2c  mms:dzo                        ok rtf 0.4772 vs 0.4263  slowdown 1.12x  swap 260.8 MB
cap380_2c  piper:ur_PK-fasih-medium       ok rtf 0.1348 vs 0.1087  slowdown 1.24x  swap 301.5 MB
cap380_2c  piper:af_ZA-google-medium      ok rtf 0.1148 vs 0.0956  slowdown 1.20x  swap 143.0 MB
cap380_2c  piper:sw_CD-lanfrica-medium    ok rtf 0.1168 vs 0.0995  slowdown 1.17x  swap 171.1 MB
cap380_2c  piper:fr_FR-siwis-medium       ok rtf 0.1158 vs 0.0966  slowdown 1.20x  swap 126.9 MB
cap380_2c  mms:zlm                        ok rtf 0.4546 vs 0.4206  slowdown 1.08x  swap 147.9 MB
cap380_2c  mms:mya                        ok rtf 0.7975 vs 0.433  slowdown 1.84x  swap 317.9 MB
cap380_2c  piper:si_LK-google-medium      ok rtf 0.1906 vs 0.0985  slowdown 1.94x  swap 242.4 MB
cap380_2c  piper:vi_VN-vais1000-medium    ok rtf 0.1215 vs 0.1115  slowdown 1.09x  swap 74.2 MB
cap380_2c  mms:dzo-int8dec                ok rtf 0.5321 vs 0.3816  slowdown 1.39x  swap 216.5 MB
cap380_2c  mms:zlm-int8dec                ok rtf 0.413 vs 0.3925  slowdown 1.05x  swap 183.5 MB
cap380_2c  mms:mya-int8dec                ok rtf 0.8746 vs 0.3833  slowdown 2.28x  swap 269.5 MB
cap600_1c  mms:dzo                        ok rtf 0.7834 vs 0.7844  slowdown 1.00x  swap 40.0 MB
cap600_1c  piper:ur_PK-fasih-medium       ok rtf 0.2005 vs 0.1855  slowdown 1.08x  swap 81.9 MB
cap600_1c  mms:mya                        ok rtf 0.7833 vs 0.7886  slowdown 0.99x  swap 98.5 MB
cap600_1c  piper:si_LK-google-medium      ok rtf 0.1775 vs 0.1744  slowdown 1.02x  swap 20.4 MB
cap600_1c  mms:dzo-int8dec                ok rtf 0.6367 vs 0.6272  slowdown 1.02x  swap 0.0 MB
cap600_1c  mms:mya-int8dec                ok rtf 0.6593 vs 0.6359  slowdown 1.04x  swap 48.4 MB
cap600_2c  mms:dzo                        ok rtf 0.4379 vs 0.4263  slowdown 1.03x  swap 41.1 MB
cap600_2c  piper:ur_PK-fasih-medium       ok rtf 0.1234 vs 0.1087  slowdown 1.14x  swap 83.6 MB
cap600_2c  mms:mya                        ok rtf 0.4438 vs 0.433  slowdown 1.02x  swap 98.5 MB
cap600_2c  piper:si_LK-google-medium      ok rtf 0.1089 vs 0.0985  slowdown 1.11x  swap 20.9 MB
cap600_2c  mms:dzo-int8dec                ok rtf 0.3773 vs 0.3816  slowdown 0.99x  swap 0.0 MB
cap600_2c  mms:mya-int8dec                ok rtf 0.3948 vs 0.3833  slowdown 1.03x  swap 48.6 MB

## Stream decoder window (1 core, cap 380 MB; overlap 16 frames): RTF / peak MB / first audio s

| Voice | Text | 32 frames | 64 frames | 128 frames | Whole (cap 1400) |
|---|---|---|---|---|---|
| mms:dzo | long | 1.441 / 259 / 1.45 | 1.111 / 281 / 1.84 | 0.936 / 294 / 2.61 | 0.784 / 676 / 21.08 |
| mms:dzo | short | 1.400 / 222 / 0.64 | 1.046 / 246 / 1.03 | 0.851 / 252 / 1.78 | 0.751 / 274 / 2.82 |
| mms:mya | long | 1.442 / 247 / 1.42 | 1.104 / 271 / 1.80 | 0.928 / 283 / 2.56 | 0.789 / 732 / 24.74 |
| mms:mya | short | 1.357 / 223 / 0.64 | 1.018 / 246 / 1.02 | 0.835 / 253 / 1.77 | 0.741 / 277 / 3.00 |
| mms:mya-int8dec | long | 1.048 / 214 / 1.25 | 0.823 / 236 / 1.57 | 0.707 / 248 / 2.15 | 0.636 / 684 / 19.95 |
| mms:mya-int8dec | short | 0.991 / 189 / 0.48 | 0.754 / 210 / 0.77 | 0.634 / 218 / 1.34 | 0.568 / 247 / 2.30 |
| piper:ur_PK-fasih-medium | long | 0.248 / 357 / 1.32 | 0.211 / 378 / 1.46 | 0.191 / 389 / 1.55 | 0.185 / 718 / 3.61 |
| piper:ur_PK-fasih-medium | short | 0.216 / 203 / 0.17 | 0.178 / 224 / 0.22 | 0.151 / 212 / 0.28 | 0.153 / 230 / 0.44 |
| piper:ne_NP-chitwan-medium | long | 0.250 / 252 / 1.15 | 0.219 / 273 / 1.28 | 0.191 / 285 / 1.30 | 0.188 / 570 / 2.95 |
| piper:ne_NP-chitwan-medium | short | 0.217 / 178 / 0.16 | 0.192 / 199 / 0.20 | 0.161 / 206 / 0.28 | 0.148 / 203 / 0.40 |
