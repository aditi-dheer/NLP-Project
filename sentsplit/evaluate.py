"""Local scorer (only for own testing).  For the official scorer:
the numbers from both MUST agree on the shared fixtures (see README step 6).
"""
from typing import Dict, List

from .candidates import final_offset, generate_candidates


def prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score(gold: Dict[str, List[int]], pred: Dict[str, List[int]]) -> Dict[str, float]:
    """Boundary P/R/F1 over exact character offsets, micro-averaged over docs."""
    tp = fp = fn = 0
    for doc_id, g in gold.items():
        gs, ps = set(g), set(pred.get(doc_id, []))
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
    p, r, f = prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def candidate_recall(docs: Dict[str, str], gold: Dict[str, List[int]],
                     include_colon: bool = False) -> float:
    """Fraction of gold boundaries (excluding the trivial document-final one)
    that are in the candidate set."""
    hit = tot = 0
    for doc_id, text in docs.items():
        cands = {c.offset for c in generate_candidates(text, include_colon)}
        end = final_offset(text)
        for o in gold.get(doc_id, []):
            if o == end:
                continue
            tot += 1
            hit += o in cands
    return hit / tot if tot else 1.0


def punct_candidate_error_rate(docs, gold, pred, include_colon=False) -> float:
    """Historical metric: fraction of punctuation candidates classified wrongly."""
    wrong = n = 0
    for doc_id, text in docs.items():
        gs, ps = set(gold.get(doc_id, [])), set(pred.get(doc_id, []))
        for c in generate_candidates(text, include_colon):
            if c.kind != "punct":
                continue
            n += 1
            wrong += (c.offset in gs) != (c.offset in ps)
    return wrong / n if n else 0.0


def errors(docs, gold, pred, width: int = 40):
    """Yield (doc_id, 'FP'|'FN', offset, context) for dev error inspection."""
    for doc_id, text in docs.items():
        gs, ps = set(gold.get(doc_id, [])), set(pred.get(doc_id, []))
        for kind, offs in (("FP", ps - gs), ("FN", gs - ps)):
            for o in sorted(offs):
                left = text[max(0, o - width):o].replace("\n", "\\n")
                right = text[o:o + width].replace("\n", "\\n")
                yield doc_id, kind, o, "%s[[|]]%s" % (left, right)
