"""Official scorer (proposal Section 5).

Compares predicted and gold sentence-end character offsets (convention in
``sentsplit/io.py``) and reports, micro-averaged over documents:

  * boundary precision / recall / F1 (primary metric, Read et al. 2012);
  * the same, excluding the trivial document-final boundary ("no-final");
  * candidate-generation recall: share of gold boundaries the candidate
    generator proposes at all (a boundary outside it can never be found);
  * punctuation-candidate error rate (the older metric of Reynar and
    Ratnaparkhi 1997, Kiss and Strunk 2006, Gillick 2009);
  * optional per-group breakdown (e.g. per genre), keyed by doc-ID prefix.

Whitespace differences are ignored: any offset that lands on trailing
whitespace is moved back to the end of the preceding non-whitespace text
before matching, so a tool that returns "sentence + space" is not penalised.
Problems found in the files (unknown documents, out-of-range offsets ...)
are reported as warnings, never silently dropped.

Command line:
    python -m sentsplit.scorer --docs DOCS --gold gold.json \\
        --pred A=predA.json B=predB.json C=predC.json \\
        [--group-by prefix|dir] [--json results.json]
"""
import argparse
import json
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .candidates import final_offset, generate_candidates
from .io import read_docs, read_offsets

Offsets = Dict[str, List[int]]


# ---------------------------------------------------------------- helpers ---
def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def normalize(text: str, offsets: Iterable[int]) -> List[int]:
    """Snap offsets back over trailing whitespace, clip to the text, dedupe."""
    out = set()
    n = len(text)
    for o in offsets:
        o = min(max(int(o), 0), n)
        while o > 0 and text[o - 1].isspace():
            o -= 1
        if o > 0:
            out.add(o)
    return sorted(out)


def validate(docs: Dict[str, str], offsets: Offsets, name: str = "pred") -> List[str]:
    """Human-readable problems with an offsets file (empty list = clean)."""
    problems = []
    unknown = sorted(set(offsets) - set(docs))
    missing = sorted(set(docs) - set(offsets))
    if unknown:
        problems.append("%s: %d doc ids not in --docs (ignored), e.g. %s"
                        % (name, len(unknown), unknown[:3]))
    if missing:
        problems.append("%s: %d docs have no entry (scored as no boundaries), e.g. %s"
                        % (name, len(missing), missing[:3]))
    bad_range = off_conv = no_final = 0
    for doc_id, offs in offsets.items():
        text = docs.get(doc_id)
        if text is None:
            continue
        for o in offs:
            if o <= 0 or o > len(text):
                bad_range += 1
            elif text[o - 1].isspace():
                off_conv += 1
        if final_offset(text) > 0 and final_offset(text) not in normalize(text, offs):
            no_final += 1
    if bad_range:
        problems.append("%s: %d offsets outside 1..len(text) (clipped)" % (name, bad_range))
    if off_conv:
        problems.append("%s: %d offsets point after whitespace instead of after the "
                        "last character (snapped back; check the offset convention)"
                        % (name, off_conv))
    if no_final:
        problems.append("%s: %d docs lack the document-final boundary" % (name, no_final))
    return problems


def group_key(mode: Optional[str]) -> Callable[[str], str]:
    if mode in (None, "none"):
        return lambda d: "all"
    if mode == "prefix":                       # "ewt_0001" -> "ewt"
        return lambda d: d.replace("\\", "/").split("/")[-1].split("_")[0]
    if mode == "dir":                          # "gentle/legal/doc1" -> "gentle/legal"
        return lambda d: d.replace("\\", "/").rsplit("/", 1)[0] if "/" in d.replace("\\", "/") else "."
    raise ValueError("unknown group mode %r" % mode)


# ---------------------------------------------------------------- scoring ---
def doc_counts(text: str, gold: List[int], pred: List[int], ignore_final: bool = False):
    g, p = set(normalize(text, gold)), set(normalize(text, pred))
    if ignore_final:
        end = final_offset(text)
        g.discard(end)
        p.discard(end)
    return len(g & p), len(p - g), len(g - p)


def score(docs: Dict[str, str], gold: Offsets, pred: Offsets,
          ignore_final: bool = False, group_by: Optional[str] = None) -> "OrderedDict":
    """Micro-averaged boundary P/R/F1, overall and per group.

    Returns {group: {tp, fp, fn, precision, recall, f1, docs}}; group "ALL"
    is always present and first.
    """
    key = group_key(group_by)
    counts: Dict[str, List[int]] = {}
    for doc_id, text in docs.items():
        tp, fp, fn = doc_counts(text, gold.get(doc_id, []), pred.get(doc_id, []), ignore_final)
        for k in ("ALL", key(doc_id)) if group_by not in (None, "none") else ("ALL",):
            c = counts.setdefault(k, [0, 0, 0, 0])
            c[0] += tp; c[1] += fp; c[2] += fn; c[3] += 1
    out = OrderedDict()
    for k in ["ALL"] + sorted(x for x in counts if x != "ALL"):
        tp, fp, fn, nd = counts.get(k, [0, 0, 0, 0])
        p, r, f = prf(tp, fp, fn)
        out[k] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
                  "f1": f, "docs": nd}
    return out


def candidate_recall(docs: Dict[str, str], gold: Offsets, include_colon: bool = False) -> float:
    """Share of non-final gold boundaries that are candidates at all."""
    hit = tot = 0
    for doc_id, text in docs.items():
        cands = {c.offset for c in generate_candidates(text, include_colon)}
        end = final_offset(text)
        for o in normalize(text, gold.get(doc_id, [])):
            if o != end:
                tot += 1
                hit += o in cands
    return hit / tot if tot else 1.0


def punct_error_rate(docs: Dict[str, str], gold: Offsets, pred: Offsets) -> Tuple[float, int]:
    """(error rate, n) over ". ? !" candidates, as in pre-2012 SBD work."""
    wrong = n = 0
    for doc_id, text in docs.items():
        g = set(normalize(text, gold.get(doc_id, [])))
        p = set(normalize(text, pred.get(doc_id, [])))
        for c in generate_candidates(text):
            if c.kind == "punct":
                n += 1
                wrong += (c.offset in g) != (c.offset in p)
    return (wrong / n if n else 0.0), n


def evaluate(docs, gold, pred, group_by=None) -> Dict:
    """Everything the results tables need for one system."""
    err, n = punct_error_rate(docs, gold, pred)
    return {
        "boundary": score(docs, gold, pred, group_by=group_by),
        "boundary_no_final": score(docs, gold, pred, ignore_final=True, group_by=group_by),
        "punct_error_rate": err,
        "punct_candidates": n,
    }


# ------------------------------------------------------------------- CLI ----
def _parse_preds(items: List[str]) -> "OrderedDict":
    out = OrderedDict()
    for i, item in enumerate(items):
        name, sep, path = item.partition("=")
        if not sep:
            name, path = "sys%d" % (i + 1), item
        out[name] = path
    return out


def format_table(results: Dict[str, Dict], key: str = "boundary") -> str:
    lines = ["%-12s %-10s %7s %7s %7s %7s %7s %7s"
             % ("system", "group", "P", "R", "F1", "tp", "fp", "fn")]
    for name, res in results.items():
        for grp, s in res[key].items():
            lines.append("%-12s %-10s %7.4f %7.4f %7.4f %7d %7d %7d"
                         % (name, grp, s["precision"], s["recall"], s["f1"],
                            s["tp"], s["fp"], s["fn"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sentsplit.scorer",
                                 description="Official boundary scorer.")
    ap.add_argument("--docs", required=True, help="directory of .txt files or .jsonl")
    ap.add_argument("--gold", required=True, help="gold offsets JSON")
    ap.add_argument("--pred", required=True, nargs="+",
                    help="one or more NAME=pred.json (or just pred.json)")
    ap.add_argument("--group-by", default="none", choices=["none", "prefix", "dir"],
                    help="breakdown by doc-id prefix before '_' or by directory")
    ap.add_argument("--json", help="also write all numbers to this JSON file")
    a = ap.parse_args(argv)

    docs = read_docs(a.docs)
    gold = read_offsets(a.gold)
    for w in validate(docs, gold, "gold"):
        print("WARNING", w)
    cr = candidate_recall(docs, gold)

    results = OrderedDict()
    for name, path in _parse_preds(a.pred).items():
        pred = read_offsets(path)
        for w in validate(docs, pred, name):
            print("WARNING", w)
        results[name] = evaluate(docs, gold, pred, a.group_by)

    print("\nBoundary P/R/F1 (all boundaries, micro-averaged over %d docs)" % len(docs))
    print(format_table(results, "boundary"))
    print("\nExcluding the document-final boundary")
    print(format_table(results, "boundary_no_final"))
    print("\nPunctuation-candidate error rate")
    for name, res in results.items():
        print("  %-12s %.4f  (n=%d)" % (name, res["punct_error_rate"], res["punct_candidates"]))
    print("\nCandidate-generation recall (gold, non-final boundaries): %.4f" % cr)

    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"candidate_recall": cr, "systems": results}, fh, indent=2)
        print("wrote", a.json)


if __name__ == "__main__":
    main()
