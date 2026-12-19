"""Segmenter: turns an append-only stream of ASR words into translation units.

Why it matters for latency: NLLB decodes all 10 languages in one batch, so a segment's
translation time is (encoder) + (decode steps of its slowest language) x (step time), and the
number of steps grows with segment length. Committing a segment as soon as it is complete, and
keeping segments short, is the only way to shorten the wait after the speaker stops: decoding
work cannot start before the words exist.

Policies (combinable):
  sentence   commit right after a word ending in . ? ! (cache-aware transducer ASR emits
             punctuation with the word, and never revises emitted text)
  endpoint   commit the open segment when the ASR reports an endpoint (trailing silence counted in
             DECODED frames, so it is in step with word emission)
  pause      (off by default) commit once no new word arrived for pause_s seconds of audio. With a
             chunked ASR words are emitted 0.6-1.8 s after they end (measured: nemotron-560 p50
             0.73 s, p99 1.78 s), so an audio-clock pause fires inside continuous speech; prefer
             the ASR endpoint
  clause     commit at , ; : once the open segment has >= clause_min words
  max_words  force a cut when the open segment exceeds max_words: at its last clause mark if
             it has one, else at the word boundary
Times are stream seconds (audio clock), so results do not depend on compute speed.
"""
import re
from dataclasses import dataclass, field

_SENT_END = re.compile(r"[.?!…]+[\"')\]]*$")
_CLAUSE_END = re.compile(r"[,;:]+[\"')\]]*$")
_ABBREV = {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "sr.", "jr.", "vs.", "etc.", "e.g.", "i.e.",
           "no.", "u.s.", "u.k.", "u.n.", "a.m.", "p.m.", "inc.", "ltd.", "co.", "dept.", "approx."}


def _is_abbrev(tok):
    """Initials ("J.") and common abbreviations end in '.' without ending the sentence."""
    t = tok.lower()
    return t in _ABBREV or re.fullmatch(r"(?:[a-z]\.)+", t) is not None


@dataclass
class Word:
    text: str
    t_end: float            # stream time the word ends (model timestamp, else emission time)
    t_start: float = None


@dataclass
class Segment:
    id: int
    words: list
    reason: str              # sentence | pause | clause | max_words | flush
    t_commit: float          # stream time of the commit decision
    meta: dict = field(default_factory=dict)

    def _replace_reason(self, reason):
        self.reason = reason
        return self

    @property
    def text(self):
        return " ".join(w.text for w in self.words).strip()

    @property
    def t_last_end(self):
        return self.words[-1].t_end if self.words else self.t_commit

    @property
    def t_first(self):
        w = self.words[0] if self.words else None
        return (w.t_start if w and w.t_start is not None else (w.t_end if w else self.t_commit))


class Segmenter:
    def __init__(self, sentence=True, pause_s=None, clause_min=None, max_words=30):
        self.sentence, self.pause_s, self.clause_min, self.max_words = sentence, pause_s, clause_min, max_words
        self.open = []
        self.next_id = 0
        self.last_word_t = None

    def _commit(self, n, reason, t):
        words, self.open = self.open[:n], self.open[n:]
        seg = Segment(self.next_id, words, reason, t)
        self.next_id += 1
        return seg

    def add_words(self, words, t_now):
        """words: iterable of Word (new words only, in order). Returns committed segments."""
        out = []
        for w in words:
            if not w.text.strip():
                continue
            if not self.open and not any(ch.isalnum() for ch in w.text):
                continue   # a stray "." / "," at a segment start (late punctuation of the previous one)
            if not self.open:
                w = Word(w.text.lstrip(".,;:!?… "), w.t_end, w.t_start)
            self.open.append(w)
            self.last_word_t = w.t_end
            if self.sentence and _SENT_END.search(w.text) and not _is_abbrev(w.text):
                out.append(self._commit(len(self.open), "sentence", t_now))
                continue
            if self.clause_min and _CLAUSE_END.search(w.text) and len(self.open) >= self.clause_min:
                out.append(self._commit(len(self.open), "clause", t_now))
                continue
            if self.max_words and len(self.open) >= self.max_words:
                cut = max((i + 1 for i, x in enumerate(self.open) if _CLAUSE_END.search(x.text)),
                          default=len(self.open))
                if cut < 3:
                    cut = len(self.open)
                out.append(self._commit(cut, "max_words", t_now))
        return out

    def tick(self, t_now):
        """Call regularly with the audio clock: commits the open segment after a pause."""
        if self.open and self.pause_s is not None and self.last_word_t is not None \
                and t_now - self.last_word_t >= self.pause_s:
            return [self._commit(len(self.open), "pause", t_now)]
        return []

    def endpoint(self, t_now):
        """The ASR finalized an utterance (trailing silence): commit what is open."""
        return [self._commit(len(self.open), "endpoint", t_now)] if self.open else []

    def flush(self, t_now):
        return [self._commit(len(self.open), "flush", t_now)] if self.open else []
