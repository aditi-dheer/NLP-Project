"""Error analysis (proposal Section 5).

Finds every false positive (predicted boundary that is not gold) and false
negative (missed gold boundary), assigns each to one category, counts them,
and writes a random sample (default 100 per system) with context to a TSV
file for manual inspection.

Categories, checked in this order:
  alignment          offset falls inside a word: a data / offset problem
  unpunctuated       boundary not preceded by . ? ! (headings, lists, lines)
  sentence-final-abbrev
                     FN after an abbreviation: "based in the U.S.| The ..."
  abbreviation       FP after an abbreviation: "Mr.| Smith", "e.g.| by"
  quotation          quote mark at or right after the boundary
  number             digit next to the boundary ("No. 5", "$4.")
  other

Only run this on DEVELOPMENT data when the results will drive changes.
Test-set errors may be described only after configurations are frozen.

Command line:
    python -m sentsplit.error_analysis --docs DOCS --gold gold.json \\
        --pred B=predB.json C=predC.json --out errors.tsv [--sample 100]
"""
import argparse
import csv
import random
from collections import Counter, OrderedDict
from typing import Dict, Iterator, List, NamedTuple

from .baselines import is_abbreviation
from .features import chunk_before, chunks_after, word_key
from .io import read_docs, read_offsets
from .scorer import _parse_preds, normalize

CATEGORIES = ("alignment", "unpunctuated", "sentence-final-abbrev", "abbreviation",
              "quotation", "number", "other")
_TERMINAL = ".?!…"
_QUOTES = "\"'“”‘’«»"


class Error(NamedTuple):
    system: str
    doc_id: str
    kind: str        # "FP" or "FN"
    offset: int
    category: str
    token: str       # whitespace-delimited chunk ending at the offset
    left: str
    right: str


def categorize(text: str, offset: int, kind: str) -> str:
    n = len(text)
    if offset <= 0 or offset > n:
        return "alignment"
    if offset < n and text[offset - 1].isalnum() and text[offset].isalnum():
        return "alignment"                                 # inside a word
    token = chunk_before(text, offset)
    core = token.rstrip(_QUOTES + ")]}")
    if not core or core[-1] not in _TERMINAL:
        return "unpunctuated"
    key = word_key(token)
    if core.endswith(".") and not core.endswith("..") and is_abbreviation(key):
        return "sentence-final-abbrev" if kind == "FN" else "abbreviation"
    _, (nxt, _) = chunks_after(text, offset, 2)
    if any(q in token for q in _QUOTES) or (nxt[:1] and nxt[0] in _QUOTES):
        return "quotation"
    if any(ch.isdigit() for ch in token) or (nxt[:1].isdigit()):
        return "number"
    return "other"


def find_errors(docs: Dict[str, str], gold: Dict[str, List[int]],
                pred: Dict[str, List[int]], system: str = "sys",
                width: int = 40) -> Iterator[Error]:
    for doc_id, text in docs.items():
        g = set(normalize(text, gold.get(doc_id, [])))
        p = set(normalize(text, pred.get(doc_id, [])))
        for kind, offs in (("FP", p - g), ("FN", g - p)):
            for o in sorted(offs):
                yield Error(system, doc_id, kind, o, categorize(text, o, kind),
                            chunk_before(text, o),
                            text[max(0, o - width):o].replace("\n", "\\n"),
                            text[o:o + width].replace("\n", "\\n"))


def count_table(errors: List[Error]) -> "OrderedDict":
    """{category: {"FP": n, "FN": n, "total": n}} in CATEGORIES order."""
    c = Counter((e.category, e.kind) for e in errors)
    out = OrderedDict()
    for cat in CATEGORIES:
        fp, fn = c[(cat, "FP")], c[(cat, "FN")]
        if fp or fn:
            out[cat] = {"FP": fp, "FN": fn, "total": fp + fn}
    return out


def sample(errors: List[Error], k: int, seed: int = 0) -> List[Error]:
    if len(errors) <= k:
        return list(errors)
    return sorted(random.Random(seed).sample(errors, k), key=lambda e: (e.doc_id, e.offset))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sentsplit.error_analysis",
                                 description="Categorise and sample boundary errors.")
    ap.add_argument("--docs", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True, nargs="+", help="NAME=pred.json ...")
    ap.add_argument("--out", help="TSV file for the sampled errors (with context)")
    ap.add_argument("--sample", type=int, default=100, help="errors sampled per system")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    docs, gold = read_docs(a.docs), read_offsets(a.gold)
    rows = []
    for name, path in _parse_preds(a.pred).items():
        errs = list(find_errors(docs, gold, read_offsets(path), name))
        print("\n%s: %d errors (%d FP, %d FN)" % (
            name, len(errs), sum(e.kind == "FP" for e in errs), sum(e.kind == "FN" for e in errs)))
        print("  %-22s %6s %6s %6s" % ("category", "FP", "FN", "total"))
        for cat, c in count_table(errs).items():
            print("  %-22s %6d %6d %6d" % (cat, c["FP"], c["FN"], c["total"]))
        rows.extend(sample(errs, a.sample, a.seed))

    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(Error._fields + ("note",))
            for e in rows:
                w.writerow(list(e) + [""])
        print("\nwrote %d sampled errors to %s (fill in the 'note' column by hand)"
              % (len(rows), a.out))


if __name__ == "__main__":
    main()
