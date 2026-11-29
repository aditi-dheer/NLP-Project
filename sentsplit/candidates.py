"""Candidate boundary generation.

A candidate is a character offset (exclusive end of a possible sentence).
Kinds:
  punct   : run of . ? ! … + closing quotes/brackets, followed by whitespace/EOF
  colon   : (optional) : or ; + closers, followed by whitespace
  newline : a line break after non-space text with no terminal punctuation
            (headings, list items, hard-wrapped lines)
  para    : same, but followed by a blank line (paragraph break)

Gold boundaries that are not candidates are "missed" boundaries; use
``candidate_recall`` in evaluate.py to measure that.
"""
import re
from dataclasses import dataclass
from typing import List

CLOSERS = "\"'”’»)]}"
_PUNCT_RE = re.compile(r"[.?!…]+[" + re.escape(CLOSERS) + r"]*(?=\s|\Z)")
_COLON_RE = re.compile(r"[:;][" + re.escape(CLOSERS) + r"]*(?=\s)")
_WS_RE = re.compile(r"\s*")


@dataclass(frozen=True)
class Candidate:
    offset: int   # exclusive end of the sentence if this is a boundary
    kind: str     # punct | colon | newline | para
    start: int    # start of the punctuation cluster (== offset for newline/para)


def final_offset(text: str) -> int:
    """End of the last sentence in the document (always a boundary)."""
    return len(text.rstrip())


def generate_candidates(text: str, include_colon: bool = False) -> List[Candidate]:
    end = final_offset(text)
    found = {}
    for m in _PUNCT_RE.finditer(text):
        found[m.end()] = Candidate(m.end(), "punct", m.start())
    if include_colon:
        for m in _COLON_RE.finditer(text):
            found.setdefault(m.end(), Candidate(m.end(), "colon", m.start()))
    # line / paragraph breaks
    for m in re.finditer(r"\n", text):
        e = m.start()
        while e > 0 and text[e - 1] in " \t\r":
            e -= 1
        if e == 0 or text[e - 1].isspace():
            continue  # blank line: handled by the earlier newline
        n_nl = _WS_RE.match(text, e).group().count("\n")
        kind = "para" if n_nl >= 2 else "newline"
        found.setdefault(e, Candidate(e, kind, e))
    return [found[o] for o in sorted(found) if 0 < o < end]
