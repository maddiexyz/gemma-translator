"""Per-language text traces from a recorded hub run, for nodes without a hub (sim/node.py --trace,
bench/board_bench.py node part): [{"t": seconds after the first published segment, "seg": id, "x": text,
"e": source end (same time base)}] per language. Writes results/sim/traces.json."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "results", "sim")


def main(src):
    ev = [json.loads(l) for l in open(src, encoding="utf-8")]
    fin = [e for e in ev if e.get("ev") == "mt_final"]
    t_first = min(e["wall"] for e in fin)
    langs = {}
    for e in sorted(fin, key=lambda e: e["wall"]):
        langs.setdefault(e["lang"], []).append({"t": round(e["wall"] - t_first, 3), "seg": e["seg"], "x": e["text"],
                                               "e": round(e["t_src_end"] - t_first, 3)})
    d = {"source": src, "duration_s": round(max(e["wall"] for e in fin) - t_first, 1), "langs": langs}
    json.dump(d, open(os.path.join(R, "traces.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print({l: len(v) for l, v in langs.items()}, d["duration_s"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "stage1_hub4g", "hub.events.jsonl"))
