"""Word error rate helpers (no external dependencies).

normalize(): lowercase, keep letters/digits/apostrophes inside words, every
other character becomes a space. It is checked against the earlier Svarah
benchmark's stored per-clip word counts and error counts (see
scripts/check_wer_scorer.py) so whole-clip numbers are comparable to 9.41%.
"""

import re

_TOK = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def normalize(text):
    return _TOK.findall(text.lower())


def edit_counts(ref, hyp):
    """(substitutions, deletions, insertions) for word lists, Levenshtein."""
    n, m = len(ref), len(hyp)
    prev = [(j, 0, 0, j) for j in range(m + 1)]  # (cost, S, D, I)
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            c_sub = prev[j - 1]
            if ref[i - 1] == hyp[j - 1]:
                best = c_sub
            else:
                best = (c_sub[0] + 1, c_sub[1] + 1, c_sub[2], c_sub[3])
            d = prev[j]
            if d[0] + 1 < best[0]:
                best = (d[0] + 1, d[1], d[2] + 1, d[3])
            ins = cur[j - 1]
            if ins[0] + 1 < best[0]:
                best = (ins[0] + 1, ins[1], ins[2], ins[3] + 1)
            cur.append(best)
        prev = cur
    _, s, d, i = prev[m]
    return s, d, i


def wer(ref_text, hyp_text):
    r, h = normalize(ref_text), normalize(hyp_text)
    s, d, i = edit_counts(r, h)
    return {"n": len(r), "errs": s + d + i, "sub": s, "del": d, "ins": i}
