"""Projected board files from a PC (container) board file: every time-based number is multiplied by a
slowdown range k = [k_lo, k_hi] (rates divided), underruns are recomputed from the stored chunk timelines
with times scaled by k, and memory is copied from the PC (x86 memory; arm64 not measured). Each projected
board becomes results/boards/projected-<name>.json with kind "projected" and every value a [lo, hi] range.

The factors (PC core -> board core) and their basis:
  pi5          2.36-3.88   report: CTranslate2 research ratio (3.88) and ORT int8 bound (2.36)          [projected]
  cubie-a7z    2.83-5.17   Pi 5 range x 1.20 (2.4 vs 2.0 GHz) .. x 1.33 (sbc-bench 7-zip single, A7S)  [projected]
  radxa-zero3w 5.3-9.7     A7Z range x 1.87 (A55 @1.8 vs A76 @2.0 GHz 7-zip single 1494/2478, x 1.6/1.8 GHz
                           clock for RK3566 @1.6 GHz); NEON GEMM throughput of A55 not measured           [rough]
  pi-zero2w    22.7-37.2   Pi 5 range x 9.6 (peak FP32 MAC/cycle x clock, A76 @2.4 vs A53 @1.0 GHz)      [rough]
The scorecard uses the 2-thread PC rows (every candidate has at least 2 cores for the voice).

    python bench/project_board.py [results/boards/pc-container-2c.json]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from board_bench import underruns  # noqa: E402

BOARDS = {
    "pi5": {"title": "Raspberry Pi 5 (projected)", "k": [2.36, 3.88], "ram_budget_mb": 1400, "ram_note": "Pi 5 2 GB minus OS (assumed 600 MB)",
            "cores": "4x Cortex-A76 @2.4 GHz", "basis": "report sec. 6: PC/Pi core ratio 2.36-3.88"},
    "cubie-a7z": {"title": "Radxa Cubie A7Z 1 GB (projected)", "k": [2.83, 5.17], "ram_budget_mb": 600,
                  "ram_note": "1 GB minus OS (assumed 424 MB)", "cores": "2x Cortex-A76 @2.0 GHz + 6x A55",
                  "basis": "Pi 5 range x 1.20 (clock) .. x 1.33 (sbc-bench 7-zip single, Cubie A7S)"},
    "radxa-zero3w": {"title": "Radxa Zero 3W 1 GB (projected, rough)", "k": [5.3, 9.7], "ram_budget_mb": 600,
                     "ram_note": "1 GB variant minus OS (assumed)", "cores": "4x Cortex-A55 @1.6 GHz",
                     "basis": "A7Z range x 1.87 (A55 vs A76 7-zip single, clock-scaled); NEON GEMM not measured"},
    "pi-zero2w": {"title": "Raspberry Pi Zero 2 W (projected, rough)", "k": [22.7, 37.2], "ram_budget_mb": 380,
                  "ram_note": "512 MB minus OS (assumed)", "cores": "4x Cortex-A53 @1.0 GHz",
                  "basis": "Pi 5 range x 9.6 (peak FP32 MAC/s per core, derived assumption)"},
}
TIME_KEYS = ["rtf_p50", "rtf_p90", "first_audio_p50_s", "first_audio_p90_s", "full_audio_p50_s", "full_audio_p90_s",
             "cpu_s_per_audio_s", "load_cold_s", "load_warm_s"]
MEM_KEYS = ["rss_import_mb", "rss_after_load_mb", "rss_steady_mb", "rss_peak_synth_mb", "hwm_mb", "hwm_after_load_mb"]


def project(src_path):
    src = json.load(open(src_path, encoding="utf-8"))
    for name, b in BOARDS.items():
        lo, hi = b["k"]
        rows = []
        for r in src["voice"]:
            if "error" in r or r.get("threads") != 2 and not str(r.get("voice", "")).startswith("espeak:"):
                continue
            o = {k: r.get(k) for k in ("voice", "lang", "engine", "length", "mode", "sentences", "audio_s_mean", "cores_used")}
            o["threads"] = r.get("threads")
            for k in TIME_KEYS:
                if r.get(k) is not None:
                    o[k] = [round(r[k] * lo, 4), round(r[k] * hi, 4)]
            if r.get("max_sentences_per_min"):
                o["max_sentences_per_min"] = [round(r["max_sentences_per_min"] / hi, 3), round(r["max_sentences_per_min"] / lo, 3)]
            for k in MEM_KEYS:
                o[k] = r.get(k)
            un = []
            for kk in (lo, hi):
                n = g = 0
                for p in r.get("per_sentence", []):
                    if p.get("timeline"):
                        a, b2 = underruns([(t * kk, d) for t, d in p["timeline"]], 1.0)
                        n, g = n + a, g + b2
                un.append([n, round(g, 3)])
            o["underruns"], o["underrun_s"] = [un[0][0], un[1][0]], [un[0][1], un[1][1]]
            rows.append(o)
        out = {"board": f"projected-{name}", "kind": "projected", "title": b["title"], "basis_file": os.path.basename(src_path),
               "k": b["k"], "k_basis": b["basis"], "cores": b["cores"], "ram_budget_mb": b["ram_budget_mb"],
               "ram_note": b["ram_note"], "memory_note": "memory copied from the x86 PC run; arm64 memory not measured",
               "voice": rows, "node": [], "sys_before": None}
        p = os.path.join(PROJECT, "results", "boards", f"projected-{name}.json")
        json.dump(out, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(p, len(rows), "rows")


if __name__ == "__main__":
    project(sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJECT, "results", "boards", "pc-container-2c.json"))
