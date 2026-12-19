"""Per-language output fixes applied after MT, before display and TTS.

Sinhala zero-width joiner (ZWJ, U+200D)
---------------------------------------
NLLB's training normalisation turned ZWJ into a space, so the model cannot emit it. Sinhala needs
ZWJ for the rakaransaya and yansaya conjuncts (consonant + al-lakuna U+0DCA + ZWJ + ra/ya): FLORES
dev references contain 1302 such conjuncts against 203 genuine "word ending in al-lakuna, space,
word starting with ra/ya" boundaries. NLLB writes e.g. "ප් රවේශ" where the reference has
"ප්‍රවේශ"; phones then render broken letters and the TTS phonemiser sees two words.

Fix: join "<word ending in U+0DCA> <word starting with ra/ya>" with ZWJ, unless the second word is
a known standalone word and the joined form is not a known conjunct word (lexicons built from FLORES
*dev* references only; the devtest evaluation split is never used to build them).
"""
import json
import os
import re

AL = "්"
ZWJ = "‍"
RA_YA = ("ර", "ය")
_LEX = os.path.join(os.path.dirname(__file__), "data", "sinhala_zwj_lexicon.json")


def build_sinhala_lexicon(dev_ref_path, out_path=_LEX):
    joined, standalone = set(), set()
    for line in open(dev_ref_path, encoding="utf-8"):
        words = line.split()
        for i, w in enumerate(words):
            if AL + ZWJ in w:
                joined.add(w.strip(".,;:!?\"'()"))
            if w.startswith(RA_YA) and i > 0 and words[i - 1].endswith(AL):
                standalone.add(w.strip(".,;:!?\"'()"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"joined": sorted(joined), "standalone": sorted(standalone)},
              open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    return len(joined), len(standalone)


class SinhalaZWJ:
    def __init__(self, lexicon_path=_LEX):
        d = json.load(open(lexicon_path, encoding="utf-8")) if os.path.exists(lexicon_path) else {}
        self.joined = set(d.get("joined", []))
        # one-character entries (a bare consonant such as U+0DBA) would block every unseen
        # yansaya/rakaransaya word ending in that letter; only real words may block a join
        self.standalone = {w for w in d.get("standalone", []) if len(w) > 1}

    def __call__(self, text):
        toks = text.split(" ")
        out = []
        i = 0
        while i < len(toks):
            t = toks[i]
            while i + 1 < len(toks) and t.endswith(AL) and toks[i + 1].startswith(RA_YA):
                nxt = toks[i + 1]
                merged = t + ZWJ + nxt
                core = lambda s: s.strip(".,;:!?\"'()")  # noqa: E731
                if core(nxt) in self.standalone and core(merged) not in self.joined:
                    break
                t = merged
                i += 1
            out.append(t)
            i += 1
        return " ".join(out)


_FIXERS = {}


def postprocess(lang, text):
    if lang == "sin_Sinh":
        if "sin" not in _FIXERS:
            _FIXERS["sin"] = SinhalaZWJ()
        return _FIXERS["sin"](text)
    return text


if __name__ == "__main__":
    import sys
    n = build_sinhala_lexicon(sys.argv[1])
    print("lexicon: joined words %d, standalone ra/ya words %d" % n)
