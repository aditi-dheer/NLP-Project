"""System C: supervised maximum-entropy (logistic regression) boundary classifier."""
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .candidates import CLOSERS, Candidate, final_offset, generate_candidates
from .evaluate import score
from .features import ALL_GROUPS, chunk_before, chunks_after, extract, word_key
from .stats import LabeledStats, WordStats


def _doc_counts(text: str, gold: Sequence[int], cands: List[Candidate]) -> LabeledStats:
    st = LabeledStats()
    gs = set(gold)
    for c in cands:
        if c.kind != "punct":
            continue
        punct = text[c.start:c.offset]
        term = re.sub("[" + re.escape(CLOSERS) + "]", "", punct)
        abbr_key = word_key(chunk_before(text, c.offset)) if term == "." else None
        _, (R, _) = chunks_after(text, c.offset, 2)
        st.add(abbr_key, word_key(R) if R else None, c.offset in gs)
    return st


class SentenceSplitter:
    def __init__(self, groups: Iterable[str] = ALL_GROUPS, include_colon: bool = False,
                 C: float = 10.0, threshold: float = 0.5):
        self.groups = tuple(groups)
        self.include_colon = include_colon
        self.C = C
        self.threshold = threshold
        self.vec = DictVectorizer()
        self.clf: Optional[LogisticRegression] = None
        self.stats: Optional[WordStats] = None

    # ------------------------------------------------------------ training
    def fit(self, docs: Dict[str, str], gold: Dict[str, List[int]],
            stats: Optional[WordStats] = None) -> "SentenceSplitter":
        """Train on labelled docs.  If `stats` is given it is used as-is for the
        abbrev/starter features (e.g. the hybrid's unsupervised stats computed on the
        same WSJ text); otherwise label-derived counts with leave-one-doc-out."""
        cand_cache = {d: generate_candidates(t, self.include_colon) for d, t in docs.items()}
        per_doc = None
        if stats is None:
            total = LabeledStats()
            per_doc = {d: _doc_counts(docs[d], gold.get(d, []), cand_cache[d]) for d in docs}
            for s in per_doc.values():
                total.merge(s)
            self.stats = total
        else:
            self.stats = stats
        X, y = [], []
        for d, text in docs.items():
            view = self.stats.excluding(per_doc[d]) if per_doc is not None else self.stats
            gs = set(gold.get(d, []))
            for c in cand_cache[d]:
                X.append(extract(text, c, view, self.groups))
                y.append(int(c.offset in gs))
        if len(set(y)) < 2:
            raise ValueError("training data needs both boundary and non-boundary candidates")
        Xv = self.vec.fit_transform(X)
        self.clf = LogisticRegression(C=self.C, max_iter=2000, solver="lbfgs")
        self.clf.fit(Xv, y)
        return self

    def set_stats(self, stats: WordStats) -> None:
        """Swap word statistics at test time (hybrid / System D). Weights unchanged."""
        self.stats = stats

    # ----------------------------------------------------------- inference
    def candidate_probs(self, text: str) -> List[Tuple[Candidate, float]]:
        cands = generate_candidates(text, self.include_colon)
        if not cands:
            return []
        Xv = self.vec.transform([extract(text, c, self.stats, self.groups) for c in cands])
        probs = self.clf.predict_proba(Xv)[:, 1]
        return list(zip(cands, probs))

    def split(self, text: str, threshold: Optional[float] = None) -> List[int]:
        """Sorted sentence-end offsets (includes the document-final end)."""
        th = self.threshold if threshold is None else threshold
        # WSJ training text has its layout collapsed to single spaces (see
        # project_raw_text), so no "para" candidate ever occurs during fit():
        # DictVectorizer has no column for kind=para and the model is blind
        # to it. A blank line ending a line of text is a boundary regardless
        # of domain, so treat it the same deterministic way System B does
        # rather than asking an untrained feature to generalize.
        ends = [c.offset for c, p in self.candidate_probs(text) if p >= th or c.kind == "para"]
        end = final_offset(text)
        if end > 0:
            ends.append(end)
        return sorted(set(ends))

    def predict(self, docs: Dict[str, str], threshold: Optional[float] = None) -> Dict[str, List[int]]:
        return {d: self.split(t, threshold) for d, t in docs.items()}

    def tune_threshold(self, docs, gold, grid=None) -> float:
        """Pick the decision threshold with best F1 on DEV data only."""
        grid = grid or [x / 20 for x in range(2, 19)]
        probs = {d: self.candidate_probs(t) for d, t in docs.items()}
        scores = []
        for th in grid:
            pred = {}
            for d, t in docs.items():
                ends = {c.offset for c, p in probs[d] if p >= th}
                if final_offset(t) > 0:
                    ends.add(final_offset(t))
                pred[d] = sorted(ends)
            scores.append((score(gold, pred)["f1"], th))
        top = max(f for f, _ in scores)
        ties = sorted(th for f, th in scores if f >= top - 1e-12)
        best = ties[len(ties) // 2]  # middle of the plateau, not its edge
        self.threshold = best
        return best

    # ------------------------------------------------------------- persist
    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "SentenceSplitter":
        return joblib.load(path)

    def top_features(self, k: int = 20):
        names = self.vec.get_feature_names_out()
        w = self.clf.coef_[0]
        order = w.argsort()
        return ([(names[i], float(w[i])) for i in order[::-1][:k]],
                [(names[i], float(w[i])) for i in order[:k]])
