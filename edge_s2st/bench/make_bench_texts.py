"""Benchmark texts for bench/board_bench.py: English sentences in three length classes (short 5-9 words,
medium 15-24 words = up to the hub segmenter's 24-word cap, long 54-59 words = worst case) plus a warm-up
clause, translated with the shipped MT (NLLB-600M v3k3x int8, greedy) and post-processed exactly like the
hub output. Writes results/boards/bench_texts.json. Run inside the image (needs the MT model)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
EN = {
    "short": ["Please sit down, the meeting will start soon.",
              "The doctor will see you in ten minutes.",
              "Thank you for waiting so patiently.",
              "Our next speaker comes from the health ministry.",
              "Lunch will be served in the main hall."],
    "medium": ["The water committee met last week to decide which villages should receive the new pumps before the rainy season.",
               "Children who finish primary school should be able to read, write and solve simple problems with numbers.",
               "If you have any questions about the vaccination programme, please speak to one of the nurses after this session.",
               "The road to the district hospital will be closed for repairs until the end of next month.",
               "Farmers in the valley have started using new seeds that need less water and grow faster."],
    "long": ["When the morning session ends and everyone has returned from the short break, the speaker will explain how the "
             "new water project will bring clean drinking water to the villages in the hills, why the local farmers were asked "
             "to help plan it, and what each family should do to keep the pumps working during the long dry season.",
             "Before we close today's meeting, I would like to thank the volunteers who travelled from the mountain villages, "
             "the teachers who prepared the materials for the children, and the health workers who stayed late every evening "
             "to make sure that every family in the district received the information they needed about the new clinic."],
    "warm": ["Thank you all for coming today."],
}


def main():
    from s2st.mt_nllb_ort3 import NLLBMultiORT3
    from s2st.postproc import postprocess
    from s2st.tts import TARGETS
    mt = NLLBMultiORT3("/data/models/nllb600m-v3k3x", threads=4, variant=".int8", spin=False)
    hyp = {l: {k: [] for k in EN} for l in TARGETS}
    for k, sents in EN.items():
        for s in sents:
            out = mt.translate(s, langs=TARGETS)
            for l in TARGETS:
                hyp[l][k].append(postprocess(l, out[l]))
    d = {"what": "board benchmark texts", "mt": "NLLBMultiORT3 nllb600m-v3k3x .int8 greedy + postprocess", "en": EN,
         "en_words": {k: [len(s.split()) for s in v] for k, v in EN.items()}, "hyp": hyp}
    p = os.path.join(PROJECT, "results", "boards", "bench_texts.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(d, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(p, d["en_words"])


if __name__ == "__main__":
    main()
