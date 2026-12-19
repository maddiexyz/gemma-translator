# Measuring on a real Raspberry Pi 5

Every speed number in `REPORT.md` comes from an x86 proxy (Intel i7-11800H, 4 pinned cores, boost
on) or is a projection. These commands produce the real Pi 5 numbers with the same scripts, so the
projections can be checked. They take about 2 hours.

## 0. Setup

- Use a Pi 5 (8 or 16 GB) with the official Active Cooler and a 5 V / 5 A supply. Without cooling the
  CPU throttles to 1.5 GHz within a minute of load, and every number below becomes meaningless.
- Install with `install.sh`, extract the models (`tools/package_models.py` output) to
  `/data/models`, and stop the service so nothing else runs:
  `sudo systemctl stop s2st`.
- Record the conditions:
  `vcgencmd measure_clock arm; vcgencmd measure_temp; vcgencmd get_throttled; cat /proc/cpuinfo | grep Features | head -1`
  - `get_throttled` must be `0x0` before and after every run.
- Use the stock clock (2.4 GHz). The optional overclock in `perf_optional.sh` is a separate
  experiment. Report it separately and never mix it with stock numbers.

All commands run from `/opt/s2st/app` with the venv: `source /opt/s2st/venv/bin/activate`.
The model and data locations are the same as on the build machine: models in `/data/models`, and
the FLORES/FLEURS files in `/data/eval` (copy them from the build machine's `edge-s2st` volume).

## 1. Memory bandwidth and int8 matmul ceilings (the roofline inputs)

```bash
gcc -O3 -mcpu=cortex-a76 -fopenmp -DSTREAM_ARRAY_SIZE=50000000 -DNTIMES=20 stream.c -o stream   # stream.c from cs.virginia.edu
OMP_NUM_THREADS=4 ./stream | grep -E "Copy|Triad";  OMP_NUM_THREADS=1 ./stream | grep -E "Copy|Triad"
python bench/proxy_gemm.py results/pi5/gemm_t4.json --threads 4
python bench/proxy_gemm.py results/pi5/gemm_t2.json --threads 2
```

## 2. Translation, all 10 languages per call (the decisive number)

```bash
for th in 4 3 2; do
  python bench/mt_speed.py ort3 /data/models/nllb results/pi5/mt_k3x_t$th.json --variant .int8 --threads $th --spin 1
done
python bench/mt_speed.py ort3 /data/models/nllb results/pi5/mt_k3x_t2_nospin.json --variant .int8 --threads 2 --spin 0
```

Compare `ms_per_step` with the projection in REPORT.md: 78-100 ms per step at 4 threads, and a floor
of 22.5-27.3 ms. If you also packaged the int4 variant, time it as well. On the A76, int4 MatMulNBits
runs through KleidiAI's dot-product kernels, so it may behave differently from x86, where int8 was
faster.

Quality on ARM: dynamic int8 is not bit-identical across machines (see arm/NOTES.md). To check it,
run `python eval/flores_multi.py /data/models/nllb results/pi5/flores_k3x.json --workers 1 --threads 4 --n 200`
and compare with `eval/compare_quality.py`. This takes about 1 hour on the Pi.

## 3. Speech recognition and voices

```bash
python bench/asr_eval.py --model nemotron-560 --dataset svarah300 --threads 2 --agc --out results/pi5
python bench/asr_eval.py --model nemotron-560 --dataset fleurs --n 200 --threads 2 --agc --out results/pi5
python bench/tts_speed.py --voices primary,fast,espeak --threads 1 --sentences 10 --out results/pi5/tts_speed.json
```

## 4. End to end, real time (15.7 min of speech)

```bash
python -m s2st.device --input wav:/data/eval/streams/fleurs80/stream.wav \
    --config deploy/pi/pi5_config.json --log results/pi5/e2e.events.jsonl --no-server
python eval/e2e_score.py results/pi5/e2e.events.jsonl /data/eval/streams/fleurs80/stream.json results/pi5/e2e.score.json
```

Run this a second time with the broadcast server enabled (omit `--no-server`) and 8-50 phones or
`bench/listen_client.py` listeners connected through the access point. That adds the Wi-Fi delivery
time, and the onboard radio's limit of 8 clients.

## 5. What to send back

The `results/pi5/` folder plus the `vcgencmd` lines. Every REPORT.md projection has a matching
measurement among these.
