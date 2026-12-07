"""Word statistics used by the abbreviation / sentence-starter features.

Interface (what the hybrid module must provide to plug in):
    stats.abbrev(key)  -> (p, n)   p = P(period after `key` is NOT a boundary)
                                   n = evidence count (0 = unseen)
    stats.starter(key) -> (p, n)   p = P(`key` starts a sentence)
`key` is a lower-cased word with surrounding punctuation stripped
(e.g. "mr", "u.s", "inc", "the").

LabeledStats learns counts from gold boundaries (WSJ).  When training the
classifier we use leave-one-document-out counts so the feature is not a
leaked copy of the label.  Unsupervised stats (from raw domain text)
can be swapped in with SentenceSplitter.set_stats(...).
"""
from collections import Counter, defaultdict
from typing import Dict, List, Tuple


def _pair():
    return [0, 0]


class WordStats:
    def abbrev(self, key: str) -> Tuple[float, int]:
        raise NotImplementedError

    def starter(self, key: str) -> Tuple[float, int]:
        raise NotImplementedError


class LabeledStats(WordStats):
    def __init__(self):
        # key -> [n_not_boundary, n_boundary] for '.' candidates
        self.abbr: Dict[str, List[int]] = defaultdict(_pair)
        # key -> [n_after_boundary, n_after_non_boundary]
        self.start: Dict[str, List[int]] = defaultdict(_pair)
        self._sub = None  # optional LabeledStats to subtract (leave-one-out)

    def add(self, abbr_key, start_key, is_boundary: bool):
        if abbr_key:
            self.abbr[abbr_key][1 if is_boundary else 0] += 1
        if start_key:
            self.start[start_key][0 if is_boundary else 1] += 1

    def merge(self, other: "LabeledStats"):
        for k, (a, b) in other.abbr.items():
            self.abbr[k][0] += a
            self.abbr[k][1] += b
        for k, (a, b) in other.start.items():
            self.start[k][0] += a
            self.start[k][1] += b

    def excluding(self, other: "LabeledStats") -> "LabeledStats":
        view = LabeledStats()
        view.abbr, view.start, view._sub = self.abbr, self.start, other
        return view

    def _get(self, table, sub_table, key):
        a, b = table.get(key, (0, 0))
        if self._sub is not None:
            sa, sb = sub_table.get(key, (0, 0))
            a, b = a - sa, b - sb
        return a, b

    def abbrev(self, key):
        nb, b = self._get(self.abbr, self._sub.abbr if self._sub else None, key)
        n = nb + b
        return ((nb + 0.5) / (n + 1.0), n)

    def starter(self, key):
        ab, anb = self._get(self.start, self._sub.start if self._sub else None, key)
        n = ab + anb
        return ((ab + 0.5) / (n + 1.0), n)


class UnsupervisedStats(WordStats):
    """Tiny label-free placeholder (type-based, Punkt-flavoured) so the
    'swap in domain statistics' path can be tested before hybrid module exists.

    abbrev  : a word that is ALMOST ALWAYS written with a trailing period and
              is short is likely an abbreviation.
    starter : a word that is capitalised after a period-ended token and also
              appears lower-case elsewhere is likely an ordinary sentence starter.

    Calibration note (System D, dev results): the classifier's bucket weights
    (R_starter_score=N, L_abbr_score=N in features.py) were fit against
    LabeledStats p-values, which condition on "this word immediately follows
    a boundary CANDIDATE". starter() mirrors that conditioning (count
    capitalisation only among occurrences right after a period), rather than
    among all occurrences of the word anywhere in the corpus -- the earlier
    version used the latter, which crushed common words like "the" to a
    near-zero score (most of their occurrences are unrelated, lower-case,
    mid-sentence uses) and made System D strictly worse than System C on
    every dev set. With the matching conditioning, System D is roughly on
    par with System C on UD EWT/GUM dev, trading a little precision for
    better recall on GUM. abbrev() still conflates "almost always written
    with a period" (true abbreviations) with "often stands alone as a whole
    one-word utterance ending in a period" (common in casual text, e.g.
    "no."), which real Punkt separates with a proper collocation test this
    placeholder does not implement.
    """

    def __init__(self, texts: List[str]):
        import re
        tok = re.compile(r"[A-Za-z][A-Za-z.\-']*\.?")
        with_p, total, lower_seen = Counter(), Counter(), Counter()
        after_period, cap_after_p = Counter(), Counter()
        for text in texts:
            prev_period = False
            for t in tok.findall(text):
                w = t.lower().rstrip(".")
                total[w] += 1
                if t.endswith("."):
                    with_p[w] += 1
                if prev_period:
                    # P(capitalised | follows a period) -- conditioned on the
                    # same event LabeledStats.starter conditions on, not on
                    # all occurrences of the word anywhere in the corpus
                    # (that denominator crushes common words like "the" to
                    # near zero, since most of their occurrences are
                    # unrelated mid-sentence, lower-case uses).
                    after_period[w] += 1
                    if t[0].isupper():
                        cap_after_p[w] += 1
                if t[0].islower():
                    lower_seen[w] += 1
                prev_period = t.endswith(".")
        self.with_p, self.total = with_p, total
        self.after_period, self.cap_after_p, self.lower_seen = after_period, cap_after_p, lower_seen

    def abbrev(self, key):
        n = self.total.get(key, 0)
        if n == 0:
            return 0.5, 0
        frac = self.with_p[key] / n
        short = 1.0 if len(key) <= 4 else 0.5
        # an abbreviation is (nearly) always followed by a period
        return min(0.99, frac * short), n

    def starter(self, key):
        n = self.after_period.get(key, 0)
        if n == 0:
            return 0.5, 0
        return (self.cap_after_p[key] + 0.5) / (n + 1.0), n
